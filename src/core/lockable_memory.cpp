#include "core/lockable_memory.h"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#ifdef SD_USE_CUDA
#include <cuda_runtime.h>

#include "core/util.h"
#endif

static void* map_pages(size_t size) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data == MAP_FAILED) {
        return nullptr;
    }
#if defined(__linux__)
    // Searching fragmented RAM for 2 MiB pages made the fill three times slower. A forked child must not turn locked
    // pages into copies.
    madvise(data, size, MADV_NOHUGEPAGE);
    madvise(data, size, MADV_DONTFORK);
#endif
    return data;
#endif
}

static void unmap_pages(void* data, size_t size) {
#if defined(_WIN32)
    (void)size;
    VirtualFree(data, 0, MEM_RELEASE);
#else
    munmap(data, size);
#endif
}

std::unique_ptr<SDLockableMemory> SDLockableMemory::create(const Api& api, size_t size) {
    if (size == 0 || api.lock == nullptr || api.unlock == nullptr) {
        return nullptr;
    }
    void* data = map_pages(size);
    if (data == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<SDLockableMemory>(new SDLockableMemory(api, data, size));
}

SDLockableMemory::~SDLockableMemory() {
    if (locked_) {
        api_.unlock(data_);
    }
    unmap_pages(data_, size_);
}

bool SDLockableMemory::lock() {
    if (!locked_) {
        locked_ = api_.lock(data_, size_, api_.device) == 0;
    }
    return locked_;
}

#ifdef SD_USE_CUDA
static int cuda_lock(void* data, size_t size, int device) {
    // A read thread starts on card 0: a lock from there would take VRAM on a card that is not in use. No switch back:
    // cudaSetDevice sets a card up, which takes that VRAM too.
    int current       = device;
    cudaError_t error = cudaGetDevice(&current);
    if (error == cudaSuccess && current != device) {
        error = cudaSetDevice(device);
    }
    if (error == cudaSuccess) {
        // Not read only: a LoRA may be written back into the weights.
        error = cudaHostRegister(data, size, cudaHostRegisterPortable);
    }
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return static_cast<int>(error);
}

static int cuda_unlock(void* data) {
    const cudaError_t error = cudaHostUnregister(data);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return static_cast<int>(error);
}

static bool env_flag(const char* name, bool unset) {
    const char* value = std::getenv(name);
    return value == nullptr ? unset : std::atoi(value) != 0;
}
#endif

std::unique_ptr<SDLockableMemory> SDLockableMemory::create(ggml_backend_buffer_type_t type, size_t size) {
#ifdef SD_USE_CUDA
    if (type == nullptr || size < MIN_BYTES || std::strcmp(ggml_backend_buft_name(type), "CUDA_Host") != 0) {
        return nullptr;
    }
    Api api = {cuda_lock, cuda_unlock};
    if (cudaGetDevice(&api.device) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static const bool enabled = [&api] {
        if (!env_flag("SD_CUDA_LOCK_AFTER_READ", true) || env_flag("GGML_CUDA_NO_PINNED", false)) {
            return false;
        }
        auto probe = create(api, 64 * 1024);
        if (probe != nullptr && probe->lock()) {
            return true;
        }
        LOG_INFO("weights in RAM: this driver cannot lock filled memory, locking it before the read");
        return false;
    }();
    return enabled ? create(api, size) : nullptr;
#else
    (void)type;
    (void)size;
    return nullptr;
#endif
}
