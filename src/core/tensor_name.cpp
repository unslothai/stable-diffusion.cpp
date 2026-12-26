#include "core/tensor_name.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

// The scheduler names its copies "CUDA0#name#0" within the same limit, so the short form leaves room for that.
static constexpr size_t SHORT_NAME_PREFIX = 24;

static std::mutex names_mutex;
static std::unordered_map<std::string, std::string> full_names;

void sd_set_tensor_name(ggml_tensor* tensor, const std::string& name) {
    if (name.size() < GGML_MAX_NAME) {
        ggml_set_name(tensor, name.c_str());
        return;
    }
    uint64_t hash = 14695981039346656037ull;  // FNV-1a
    for (unsigned char c : name) {
        hash = (hash ^ c) * 1099511628211ull;
    }
    char digits[20];
    snprintf(digits, sizeof(digits), "~%016" PRIx64, hash);
    const std::string short_name = name.substr(0, SHORT_NAME_PREFIX) + digits;
    ggml_set_name(tensor, short_name.c_str());
    std::lock_guard<std::mutex> lock(names_mutex);
    full_names[short_name] = name;
}

std::string sd_full_tensor_name(const std::string& name) {
    if (name.size() != SHORT_NAME_PREFIX + 17 || name[SHORT_NAME_PREFIX] != '~') {
        return name;
    }
    std::lock_guard<std::mutex> lock(names_mutex);
    auto it = full_names.find(name);
    return it == full_names.end() ? name : it->second;
}
