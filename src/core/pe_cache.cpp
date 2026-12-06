#include "core/pe_cache.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sd {
    PECacheKey& PECacheKey::add_shape(const ggml_tensor* tensor) {
        add(tensor != nullptr);
        if (tensor != nullptr) {
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                add(tensor->ne[i]);
            }
        }
        return *this;
    }

    PECacheKey& PECacheKey::add_shapes(const std::vector<ggml_tensor*>& tensors) {
        add(tensors.size());
        for (const auto* tensor : tensors) {
            add_shape(tensor);
        }
        return *this;
    }

    const Tensor<float>& PECache::get_or_create(const PECacheKey& key, const std::function<Tensor<float>()>& build) {
        auto entry = entries_.find(key.name());
        if (entry != entries_.end() && entry->second.key == key) {
            return entry->second.value;
        }
        auto value = build();
        return entries_.insert_or_assign(key.name(), Entry{key, std::move(value)}).first->second.value;
    }

    bool text_branch_cache_enabled() {
        const char* value = std::getenv("SD_CACHE_TEXT_REFINER");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }

    std::string text_branch_cache_name(const std::string& prefix, const Tensor<float>& context, const std::vector<int64_t>& extra) {
        // Four independent multiply-xorshift lanes over 64-bit words, then the tail bytes: a few ms for tens of MB.
        const auto* bytes  = reinterpret_cast<const unsigned char*>(context.data());
        const size_t total = static_cast<size_t>(context.numel()) * sizeof(float);
        uint64_t lanes[4]  = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
        auto mix           = [](uint64_t h, uint64_t v) {
            h ^= v * 0xFF51AFD7ED558CCDull;
            h = (h << 31) | (h >> 33);
            return h * 0x9E3779B97F4A7C15ull;
        };
        size_t i = 0;
        for (; i + 32 <= total; i += 32) {
            for (int lane = 0; lane < 4; ++lane) {
                uint64_t v;
                std::memcpy(&v, bytes + i + 8 * lane, sizeof(v));
                lanes[lane] = mix(lanes[lane], v);
            }
        }
        uint64_t hash = static_cast<uint64_t>(total);
        for (; i < total; ++i) {
            hash = mix(hash, bytes[i]);
        }
        for (uint64_t lane : lanes) {
            hash = mix(hash, lane);
        }
        std::string name = prefix;
        for (int64_t dim : context.shape()) {
            name += "." + std::to_string(dim);
        }
        for (int64_t field : extra) {
            name += ".e" + std::to_string(field);
        }
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));
        return name + "." + hex;
    }
}
