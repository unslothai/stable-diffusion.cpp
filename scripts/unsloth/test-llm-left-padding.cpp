// A text encoder with a prompt padded on the left, as LTX does it: the first rows of the attention mask have no visible
// key. With flash attention CUDA made NaN of them and then of every token, so LTX-2.5 gave a white clip with loud noise.
// A tiny Gemma 4 with random weights, no model file. Argument: folder for the weights (30 MB). Exit code 0: on every
// device the tokens of the prompt are finite and within 2% of the processor without flash attention.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "core/ggml_extensions.h"
#include "model/te/llm.hpp"
#include "model_manager.h"

constexpr int64_t HIDDEN = 256, WORDS = 96, LAYERS = 6, PADDING = 40, TOKENS = 64;

static void write_weights(const std::string& path, const String2TensorStorage& storage) {
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::map<std::string, ggml_tensor*> tensors;
    LLM::LLMRunner shapes(LLM::LLMArch::GEMMA4_12B, cpu, storage, "llm", false, nullptr);
    shapes.get_param_tensors(tensors, "llm");
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::string head = "{", data;
    for (const auto& [name, tensor] : tensors) {
        const bool matrix = tensor->ne[1] > 1;
        std::vector<float> values(ggml_nelements(tensor));
        for (float& value : values) value = matrix ? normal(rng) / std::sqrt(float(tensor->ne[0])) : 1.f;
        const size_t start = data.size();
        data.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        const std::string shape = (matrix ? std::to_string(tensor->ne[1]) + "," : "") + std::to_string(tensor->ne[0]);
        head += std::string(head.size() > 1 ? "," : "") + "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    }
    head += "}";
    head.resize((head.size() + 7) / 8 * 8, ' ');
    const uint64_t length = head.size();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), 8);
    file << head << data;
    ggml_backend_free(cpu);
}

// The hidden states of the prompt's own tokens.
static std::vector<float> encode(const std::string& path, ggml_backend_t backend, bool flash) {
    auto files = std::make_shared<ModelManager>();
    if (!files->add_file(path, "")) return {};
    LLM::LLMRunner llm(LLM::LLMArch::GEMMA4_12B, backend, files->loader().get_tensor_storage_map(), "llm", false, files);
    std::map<std::string, ggml_tensor*> tensors;
    llm.get_param_tensors(tensors, "llm");
    if (!files->register_param_tensors(ModelComponent::Conditioner, tensors, ModelManager::ResidencyMode::ParamBackend, backend, backend)) return {};
    llm.set_flash_attention_enabled(flash);

    std::vector<int32_t> ids(TOKENS, 0);
    for (int64_t i = PADDING; i < TOKENS; ++i) ids[i] = int32_t(1 + i * 7 % (WORDS - 1));
    // The mask of LTXAVEmbedder::encode_prompt.
    const float masked = std::numeric_limits<float>::lowest() / 4.0f;
    sd::Tensor<float> mask({TOKENS, TOKENS});
    for (int64_t row = 0; row < TOKENS; ++row) {
        for (int64_t key = 0; key < TOKENS; ++key) mask[key + TOKENS * row] = (key < PADDING ? masked : 0.f) + (key > row ? masked : 0.f);
    }
    const auto states = llm.compute(4, sd::Tensor<int32_t>({TOKENS}, ids), mask, {}, {}, true);
    llm.runner_end();
    std::vector<float> result;
    if (!states.empty()) result.assign(states.data() + states.numel() / TOKENS * PADDING, states.data() + states.numel());
    // The runner owns the tensors and ends first, so the files must let go of them here.
    files->unregister_param_tensors(ModelComponent::Conditioner);
    return result;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) { if (level >= SD_LOG_WARN) std::fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    String2TensorStorage storage;
    auto add = [&](const std::string& name, int64_t width, int64_t rows) {
        const int64_t ne[] = {width, rows};
        storage[name]      = TensorStorage(name, GGML_TYPE_F32, ne, 2, 0);
    };
    add("llm.model.embed_tokens.weight", HIDDEN, WORDS);
    for (int64_t i = 0; i < LAYERS; ++i) add("llm.model.layers." + std::to_string(i) + ".mlp.gate_proj.weight", HIDDEN, 2 * HIDDEN);
    const std::string path = std::string(argv[1]) + "/llm_left_padding.safetensors";
    write_weights(path, storage);

    auto cpu        = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const auto want = encode(path, cpu, false);
    double size = 0;
    uint64_t hash = 14695981039346656037ull;
    for (float value : want) {
        size += double(value) * value;
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    const bool usable = !want.empty() && std::isfinite(size) && size > 0;
    bool ok           = usable;
    std::printf("RESULT reference: %zu values, hash %016llx, %s\n", want.size(), (unsigned long long)hash, usable ? "finite" : "FAIL");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto device  = ggml_backend_dev_get(i);
        auto backend = ggml_backend_dev_init(device, nullptr);
        if (backend == nullptr) continue;
        sd_ggml_register_extensions(backend);
        for (bool flash : {false, true}) {
            const auto got = encode(path, backend, flash);
            double error   = 0;
            size_t broken  = 0;
            for (size_t n = 0; n < got.size() && got.size() == want.size(); ++n) {
                if (std::isfinite(got[n])) error += double(got[n] - want[n]) * (got[n] - want[n]);
                else ++broken;
            }
            error           = std::sqrt(error / size);
            const bool pass = usable && got.size() == want.size() && broken == 0 && error < 0.02;
            std::printf("RESULT %-8s flash attention %-3s error=%.2e not finite=%zu of %zu %s\n", ggml_backend_dev_name(device), flash ? "on" : "off", error, broken, got.size(), pass ? "PASS" : "FAIL");
            std::fflush(stdout);
            ok &= pass;
        }
        ggml_backend_free(backend);
    }
    ggml_backend_free(cpu);
    std::remove(path.c_str());
    return ok ? 0 : 1;
}
