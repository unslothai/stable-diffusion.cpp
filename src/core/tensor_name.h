#ifndef __SD_CORE_TENSOR_NAME_H__
#define __SD_CORE_TENSOR_NAME_H__

#include <string>

#include "ggml.h"

// ggml keeps GGML_MAX_NAME - 1 characters of a tensor's name. llama.cpp's libraries are built with 64, and many names of
// SDXL, Qwen-Image or LTX are longer and equal in their first 63 characters.

// Gives the tensor a name that fits. One that is too long becomes its beginning plus a hash of the whole name.
void sd_set_tensor_name(ggml_tensor* tensor, const std::string& name);

// "~" and 16 hex digits.
std::string sd_name_hash(const std::string& name);

// The whole name for a name given by sd_set_tensor_name; every other name comes back unchanged.
std::string sd_full_tensor_name(const std::string& name);

#endif  // __SD_CORE_TENSOR_NAME_H__
