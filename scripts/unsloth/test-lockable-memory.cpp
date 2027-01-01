// SDLockableMemory with a stand-in for the driver: pages are locked only when asked, once, with their contents, and
// are unlocked before they are given back; a refused lock leaves usable memory. No model, no GPU.
#include <cstdio>
#include <cstring>

#include "core/lockable_memory.h"

static int locks = 0, unlocks = 0, refuse = 0, failures = 0;
static unsigned char seen      = 0;
static const void* last_locked = nullptr;
static int locked_on           = -1;

static int lock(void* data, size_t size, int device) {
    ++locks;
    locked_on   = device;
    seen        = static_cast<unsigned char*>(data)[size - 1];
    last_locked = data;
    return refuse;
}
static int unlock(void* data) {
    ++unlocks;
    // Given back too early, this read would crash.
    return data == last_locked && static_cast<unsigned char*>(data)[0] == 7 ? 0 : 1;
}
static void check(bool ok, const char* what) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

int main() {
    const SDLockableMemory::Api api = {lock, unlock, 1};
    const size_t size               = (5 << 20) + 123;
    {
        auto memory = SDLockableMemory::create(api, size);
        check(memory != nullptr && locks == 0 && !memory->locked(), "new memory is not locked");
        memset(memory->data(), 7, size);
        check(memory->lock() && locks == 1 && seen == 7, "locked after the fill, contents in place");
        check(locked_on == 1, "locked for the card that was current when the memory was made");
        check(memory->lock() && locks == 1, "a second lock does nothing");
        check(unlocks == 0, "still locked while in use");
    }
    check(unlocks == 1, "unlocked before it is given back");
    {
        auto memory = SDLockableMemory::create(api, size);
        memset(memory->data(), 7, size);
    }
    check(locks == 1 && unlocks == 1, "a load that stops before the lock unlocks nothing");
    refuse = 1;
    {
        auto memory = SDLockableMemory::create(api, size);
        memset(memory->data(), 7, size);
        check(!memory->lock() && !memory->locked(), "a refused lock is reported");
        check(static_cast<unsigned char*>(memory->data())[size - 1] == 7, "and leaves the contents");
    }
    check(locks == 2 && unlocks == 1, "what was not locked is not unlocked");
    check(SDLockableMemory::create(api, 0) == nullptr, "no memory of size 0");
    check(SDLockableMemory::create(nullptr, size) == nullptr, "without CUDA's host buffer type: its own allocation");
    return failures != 0;
}
