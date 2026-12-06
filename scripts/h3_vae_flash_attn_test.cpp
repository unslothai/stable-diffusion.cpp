// Standalone check of the MiniMax-H3 VAE flash attention default: g++ -std=c++17 -I src scripts/h3_vae_flash_attn_test.cpp && ./a.out
#include <cstdio>

#include "core/h3_vae_flash_attn.h"

static int failures = 0;
#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                         \
        }                                                                       \
    } while (0)

int main() {
    // Default on where the ViT decode was measured faster with flash attention.
    CHECK(h3_vae_flash_attn_enabled("CUDA0", nullptr));
    CHECK(h3_vae_flash_attn_enabled("ROCm0", nullptr));
    // Apple M5 Max, 864x480 x 124 frames: decode 59.2 s -> 41.9 s, VAE compute buffer 633 -> 337 MB.
    CHECK(h3_vae_flash_attn_enabled("MTL0", nullptr));
#if defined(__x86_64__) || defined(_M_X64)
    // x86-64 CPU (EPYC 7B12, 8 vCPUs), 56 frames: decode 266.7 s -> 213.6 s.
    CHECK(h3_vae_flash_attn_enabled("CPU", nullptr));
#else
    // Not measured on other CPUs: keep the old path.
    CHECK(!h3_vae_flash_attn_enabled("CPU", nullptr));
#endif
    // Vulkan decoded slower with it: keep the old path.
    CHECK(!h3_vae_flash_attn_enabled("Vulkan0", nullptr));
    CHECK(!h3_vae_flash_attn_enabled("", nullptr));
    // The env var wins everywhere.
    CHECK(!h3_vae_flash_attn_enabled("MTL0", "0"));
    CHECK(!h3_vae_flash_attn_enabled("CPU", "0"));
    CHECK(!h3_vae_flash_attn_enabled("CUDA0", "0"));
    CHECK(h3_vae_flash_attn_enabled("Vulkan0", "1"));
    if (failures == 0) {
        std::printf("h3_vae_flash_attn_test: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
