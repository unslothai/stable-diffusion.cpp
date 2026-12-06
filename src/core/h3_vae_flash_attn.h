#ifndef __SD_CORE_H3_VAE_FLASH_ATTN_H__
#define __SD_CORE_H3_VAE_FLASH_ATTN_H__

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

// Whether the MiniMax-H3 ViT video VAE decoder runs flash attention when --diffusion-fa is on and vae= is not
// assigned. device_name is the VAE backend's ggml device name (CUDA0, ROCm0, MTL0, CPU, Vulkan0, ...); env is
// SD_H3_VAE_FLASH_ATTN (nullptr when unset): "0" turns it off everywhere, any other value turns it on everywhere.
inline bool h3_vae_flash_attn_enabled(const std::string& device_name, const char* env) {
    if (env != nullptr) {
        return std::strcmp(env, "0") != 0;
    }
    std::string name = device_name;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    // CUDA / ROCm, and Apple Metal (MTL0): an M5 Max decoded 864x480 x 124 frames in 41.9 s instead of 59.2 s, with
    // a 337 MB VAE compute buffer instead of 633 MB. Vulkan decoded slower, so it keeps the old path.
    for (const char* backend : {"cuda", "rocm", "mtl"}) {
        if (name.find(backend) != std::string::npos) {
            return true;
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    // x86-64 CPU: 20% faster decode at 56 frames on an EPYC 7B12. Other CPUs are not measured yet.
    if (name.find("cpu") != std::string::npos) {
        return true;
    }
#endif
    return false;
}

#endif  // __SD_CORE_H3_VAE_FLASH_ATTN_H__
