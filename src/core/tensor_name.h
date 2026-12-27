#ifndef __SD_CORE_TENSOR_NAME_H__
#define __SD_CORE_TENSOR_NAME_H__

#include <string>

#include "ggml.h"

// ggml keeps only GGML_MAX_NAME - 1 chars of a name: longer ones are stored short, and sd_full_tensor_name restores them.

void sd_set_tensor_name(ggml_tensor* tensor, const std::string& name);

std::string sd_name_hash(const std::string& name);

std::string sd_full_tensor_name(const std::string& name);

#endif  // __SD_CORE_TENSOR_NAME_H__
