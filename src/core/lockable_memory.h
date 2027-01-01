#ifndef __SD_CORE_LOCKABLE_MEMORY_H__
#define __SD_CORE_LOCKABLE_MEMORY_H__

#include <cstddef>
#include <memory>

#include "ggml-backend.h"

// RAM for weights that an NVIDIA card copies from. cudaMallocHost locks every page on one thread before a reader can
// start (0.47 s per GiB on a Ryzen 5900X). These pages are ordinary until their readers have filled them, on all their
// threads, and are locked afterwards (0.06 s per GiB).
class SDLockableMemory {
public:
    struct Api {
        int (*lock)(void* data, size_t size, int device);
        int (*unlock)(void* data);
        int device = 0;
    };
    static constexpr size_t MIN_BYTES = 32ULL * 1024ULL * 1024ULL;

    // nullptr: use the buffer type itself (not CUDA's host buffer, a small piece, SD_CUDA_LOCK_AFTER_READ=0, or memory
    // of our own cannot be locked here).
    static std::unique_ptr<SDLockableMemory> create(ggml_backend_buffer_type_t type, size_t size);
    static std::unique_ptr<SDLockableMemory> create(const Api& api, size_t size);
    ~SDLockableMemory();
    SDLockableMemory(const SDLockableMemory&)            = delete;
    SDLockableMemory& operator=(const SDLockableMemory&) = delete;

    // Call once the contents are there. False: the memory stays usable, copies to the card are slower.
    bool lock();
    bool locked() const { return locked_; }
    void* data() const { return data_; }
    size_t size() const { return size_; }

private:
    SDLockableMemory(const Api& api, void* data, size_t size)
        : api_(api), data_(data), size_(size) {}

    Api api_;
    void* data_  = nullptr;
    size_t size_ = 0;
    bool locked_ = false;
};

#endif  // __SD_CORE_LOCKABLE_MEMORY_H__
