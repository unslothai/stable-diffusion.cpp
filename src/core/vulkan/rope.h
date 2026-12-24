#ifndef __SD_CORE_VULKAN_ROPE_H__
#define __SD_CORE_VULKAN_ROPE_H__

#include "ggml-ext-vulkan.h"

namespace sd_vulkan_rope {
    // The tensor fits one storage buffer binding and has 4-byte strides.
    bool bounded(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info);
    // An F32 RMS norm, weight product and rotation of 128 channel heads that one shader can run. sized: the caller
    // asks for 32 lanes itself, so the device default may differ.
    bool fused_supports(ggml_backend_dev_t device, const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* rope, bool sized = false);
}

#endif
