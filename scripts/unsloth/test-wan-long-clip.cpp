// A Wan clip of 417 frames and more is decoded: its graph used to outgrow the memory made for it, which ends the process.
// The decoder looks back only, so a long clip starts with the frames of a short one. Weights of a small random file.
// Argument: folder for that file. Exit code 0: passed.
#include "model/vae/wan_vae.hpp"

#include <cstdio>
#include <fstream>
#include <random>

struct Vae : WAN::WanVAERunner {
    using WanVAERunner::WanVAERunner;
    // Only the graph, as the decoder builds it for a picture of this size.
    int nodes(int64_t w, int64_t h, int64_t frames, bool decode) {
        sd::Tensor<float> x(decode ? std::vector<int64_t>{w / 8, h / 8, frames, 16, 1} : std::vector<int64_t>{w, h, frames, 3, 1});
        alloc_compute_ctx();
        const int n = ggml_graph_n_nodes(get_compute_graph([&] { return build_graph(x, decode); }));
        free_compute_ctx();
        return n;
    }
};

int main(int argc, char** argv) {
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) { if (level >= SD_LOG_WARN) std::fputs(text, stdout); }, nullptr);
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto files   = std::make_shared<ModelManager>();
    Vae vae(backend, {}, "vae", false, VERSION_WAN2, files);
    for (const char* split : {"0", "1"}) {
#ifdef _WIN32
        _putenv_s("SD_CONV3D_AS_2D", split);
#else
        setenv("SD_CONV3D_AS_2D", split, 1);
#endif
        for (bool decode : {true, false}) {
            std::printf("nodes for 5 latent frames of 1280x720, %s, split %s: %d\n", decode ? "decode" : "encode", split, vae.nodes(1280, 720, decode ? 5 : 17, decode));
            std::fflush(stdout);
        }
    }
#ifdef _WIN32
    _putenv_s("SD_CONV3D_AS_2D", "");
#else
    unsetenv("SD_CONV3D_AS_2D");
#endif

    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/wan_long.safetensors";
    std::map<std::string, ggml_tensor*> params;
    vae.get_param_tensors(params);
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::string head = "{", data;
        for (const auto& [name, tensor] : params) {
            const size_t start = data.size();
            const float scale  = ggml_n_dims(tensor) > 1 ? 1.f / std::sqrt(float(ggml_nelements(tensor) / tensor->ne[ggml_n_dims(tensor) - 1])) : 0.1f;
            const bool gamma   = name.find("gamma") != std::string::npos;
            for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
                const float v = gamma ? 1.f : scale * normal(rng);
                data.append(reinterpret_cast<const char*>(&v), 4);
            }
            std::string shape;
            for (int d = ggml_n_dims(tensor) - 1; d >= 0; --d) {
                shape += std::to_string(tensor->ne[d]) + (d ? "," : "");
            }
            head += (head.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
        }
        head += "}";
        head.resize((head.size() + 7) / 8 * 8, ' ');
        const uint64_t length = head.size();
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&length), 8);
        file << head << data;
    }
    if (!files->add_file(path, "") ||
        !files->register_param_tensors(ModelComponent::VAE, params, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
        return 2;
    }

    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    auto clip = [&](int64_t frames) {
        rng.seed(3);
        sd::Tensor<float> z({2, 2, 161, 16, 1}), part({2, 2, frames, 16, 1});
        for (int64_t i = 0; i < z.numel(); ++i) {
            z.data()[i] = normal(rng);
        }
        for (int64_t c = 0; c < 16; ++c) {
            std::copy_n(z.data() + c * 161 * 4, frames * 4, part.data() + c * frames * 4);
        }
        return vae._compute(2, part, true);
    };
    int failed       = 0;
    const auto start = clip(5);
    for (int64_t latent : {81, 105, 161}) {
        const auto out       = clip(latent);
        const int64_t frames = 4 * latent - 3;
        bool good            = out.numel() == 16 * 16 * 3 * frames && start.numel() == 16 * 16 * 3 * 17;
        double worst         = 0;
        for (int64_t c = 0; good && c < 3; ++c) {
            for (int64_t i = 0; i < 16 * 16 * 17; ++i) {
                worst = std::max<double>(worst, std::abs(out.data()[c * 16 * 16 * frames + i] - start.data()[c * 16 * 16 * 17 + i]));
            }
        }
        good = good && worst < 1e-5;
        failed += !good;
        std::printf("RESULT clip of %lld frames, %zu values, difference to the short clip %.1e %s\n", (long long)frames, (size_t)out.numel(), worst, good ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    files->unregister_param_tensors(ModelComponent::VAE);
    std::printf("%d failed\n", failed);
    return failed != 0;
}
