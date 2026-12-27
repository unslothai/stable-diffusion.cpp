// The encoder of MiniMax-H3's video VAE (reference videos) on Metal: the whole graph with 3D convolutions as 2D ones
// (default) against the same graph with ggml's 3D kernel (SD_CONV3D_AS_2D=0). Random weights, no model file.
// Arguments: file for the weights (360 MB), then width height frames, several times. Exit code 0: every size gives the same latents within 45 dB.
#include "ggml-backend.h"
#include "model/vae/minimax_h3_vae.hpp"
#include "model_manager.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        return 2;
    }
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) { if (level >= SD_LOG_WARN) std::fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("MTL", 0) == 0) {
            backend = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (backend == nullptr) {
        std::printf("no Metal device\n");
        return 2;
    }
    const std::string path = argv[1];
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    {
        // The encoder's weights as a file, so that they are loaded after the graph was measured, as in the engine.
        MiniMaxH3VAE::MiniMaxH3VideoVAERunner shapes(backend, {}, "vae");
        std::map<std::string, ggml_tensor*> tensors;
        shapes.get_param_tensors(tensors);
        std::string head = "{", data;
        for (const auto& [name, tensor] : tensors) {
            if (name.find("vae.encoder.") != 0 && name.find("vae.quant_conv.") != 0) {
                continue;
            }
            const bool bias = name.rfind(".bias") == name.size() - 5, half = tensor->type == GGML_TYPE_F16;
            GGML_ASSERT(half || tensor->type == GGML_TYPE_F32);
            // [kw, kh, kd, in * out]; the bias of the same layer knows the outputs
            const int64_t out = half ? tensors.at(name.substr(0, name.size() - 6) + "bias")->ne[0] : 0;
            std::vector<float> values(ggml_nelements(tensor));
            for (auto& v : values) {
                v = half ? normal(rng) / float(std::sqrt(double(values.size()) / out)) : bias ? 0.f : 1.f;
            }
            const size_t start = data.size();
            if (half) {
                std::vector<ggml_fp16_t> packed(values.size());
                ggml_fp32_to_fp16_row(values.data(), packed.data(), values.size());
                data.append(reinterpret_cast<const char*>(packed.data()), packed.size() * 2);
            } else {
                data.append(reinterpret_cast<const char*>(values.data()), values.size() * 4);
            }
            const std::string shape = half ? std::to_string(out) + "," + std::to_string(tensor->ne[3] / out) + "," + std::to_string(tensor->ne[2]) + "," +
                                                 std::to_string(tensor->ne[1]) + "," + std::to_string(tensor->ne[0])
                                           : std::to_string(tensor->ne[0]);
            head += std::string(head.size() > 1 ? "," : "") + "\"" + name + "\":{\"dtype\":\"" + (half ? "F16" : "F32") + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                    std::to_string(start) + "," + std::to_string(data.size()) + "]}";
        }
        head += "}";
        head.resize((head.size() + 7) / 8 * 8, ' ');
        const uint64_t length = head.size();
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&length), 8);
        file << head << data;
    }
    auto files = std::make_shared<ModelManager>();
    if (!files->add_file(path, "")) {
        return 2;
    }
    MiniMaxH3VAE::MiniMaxH3VideoVAERunner vae(backend, files->loader().get_tensor_storage_map(), "vae", files);
    std::map<std::string, ggml_tensor*> tensors, params;
    vae.get_param_tensors(tensors);
    for (const auto& entry : tensors) {
        if (entry.first.find("vae.encoder.") == 0 || entry.first.find("vae.quant_conv.") == 0) {
            params.insert(entry);
        }
    }
    if (!files->register_param_tensors(ModelComponent::VAE, params, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
        return 2;
    }
    std::printf("encoder: %zu tensors\n", params.size());
    bool ok = !params.empty();
    for (int i = 2; i + 2 < argc; i += 3) {
        const int64_t w = std::atoi(argv[i]), h = std::atoi(argv[i + 1]), d = std::atoi(argv[i + 2]);
        sd::Tensor<float> pixels({w, h, d, 3, 1});
        for (int64_t p = 0; p < pixels.numel(); ++p) pixels.data()[p] = 0.5f + 0.4f * std::sin(0.01f * p) + 0.05f * normal(rng);
        std::vector<float> got[2];
        double seconds[2] = {};
        for (int old : {0, 1}) {
            old ? setenv("SD_CONV3D_AS_2D", "0", 1) : unsetenv("SD_CONV3D_AS_2D");
            std::fflush(stdout);
            const auto start = std::chrono::steady_clock::now();
            auto out         = vae._compute(4, pixels, false);
            seconds[old]     = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            vae.runner_end();
            if (!out.empty()) got[old].assign(out.data(), out.data() + out.numel());
        }
        double error = 0, low = 1e30, high = -1e30;
        for (size_t p = 0; p < got[1].size() && got[0].size() == got[1].size(); ++p) {
            error += (got[0][p] - got[1][p]) * (got[0][p] - got[1][p]);
            low  = std::min<double>(low, got[1][p]);
            high = std::max<double>(high, got[1][p]);
        }
        const double db = got[1].empty() || got[0].size() != got[1].size() ? -1 : 10 * std::log10((high - low) * (high - low) / std::max(1e-30, error / got[1].size()));
        const bool good = db >= 45;
        std::printf("RESULT %lldx%lldx%lld values=%zu range=%.3g..%.3g PSNR=%.1f dB seconds 3d=%.2f 2d=%.2f %s\n", (long long)w, (long long)h, (long long)d,
                    got[1].size(), low, high, db, seconds[1], seconds[0], good ? "PASS" : "FAIL");
        std::fflush(stdout);
        ok &= good;
    }
    // The runner owns the tensors and ends first, so the files must let go of them here.
    files->unregister_param_tensors(ModelComponent::VAE);
    return ok ? 0 : 1;
}
