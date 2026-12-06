#ifndef __SD_CORE_H3_VAE_FLASH_ATTN_H__
#define __SD_CORE_H3_VAE_FLASH_ATTN_H__

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

// device_name: VAE backend's ggml device name (CUDA0, ROCm0, MTL0, CPU, ...). env: SD_H3_VAE_FLASH_ATTN, nullptr if
// unset; "0" forces off, any other value forces on.
inline bool h3_vae_flash_attn_enabled(const std::string& device_name, const char* env) {
    if (env != nullptr) {
        return std::strcmp(env, "0") != 0;
    }
    std::string name = device_name;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    // Not Vulkan: it decoded slower.
    for (const char* backend : {"cuda", "rocm", "mtl"}) {
        if (name.find(backend) != std::string::npos) {
            return true;
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    // Other CPUs not measured yet.
    if (name.find("cpu") != std::string::npos) {
        return true;
    }
#endif
    return false;
}

#endif  // __SD_CORE_H3_VAE_FLASH_ATTN_H__
