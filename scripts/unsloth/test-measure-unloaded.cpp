// The engine measures a graph before its weights are loaded. A graph that reads every weight through a reshape and starts
// with work on its inputs, like a video encoder with 3D convolutions as 2D ones, must be measured on the GPU that runs it.
// Before, it was measured on the CPU and ggml ended the process. Random weights, compared with ggml's 3D kernel.
// Argument: folder for a small file. Exit code 0: passed, or no Metal device.
#include "core/ggml_runner.h"
#include "model/common/ggml_block.hpp"
#include "model_manager.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct Net : GGMLBlock {
    Net() {
        blocks["first"]  = std::make_shared<Conv3d>(3, 16, std::tuple{3, 3, 3});
        blocks["second"] = std::make_shared<Conv3d>(16, 8, std::tuple{3, 3, 3});
    }
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        x = std::dynamic_pointer_cast<Conv3d>(blocks["first"])->forward(ctx, x);
        return std::dynamic_pointer_cast<Conv3d>(blocks["second"])->forward(ctx, ggml_silu(ctx->ggml_ctx, x));
    }
};

struct Runner : GGMLRunner {
    Net net;
    Runner(ggml_backend_t backend, std::shared_ptr<ModelManager> files) : GGMLRunner(backend, files) {
        net.init(params_ctx, {}, "net");
    }
    std::string get_desc() override { return "test"; }
    std::optional<sd::Tensor<float>> run(const sd::Tensor<float>& x, const sd::Tensor<float>& mean) {
        return compute([&] {
            auto graph              = new_graph_custom(1024);
            auto ctx                = get_context(graph);
            ctx.conv3d_as_2d        = true;
            auto pixels             = make_input(x);
            auto centre             = make_input(mean);
            ggml_build_forward_expand(graph, net.forward(&ctx, ggml_sub(ctx.ggml_ctx, pixels, centre)));
            return graph;
        }, 4, true);
    }
};

int main(int argc, char** argv) {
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
        std::printf("SKIP no Metal device\n");
        return 0;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/measure_unloaded.safetensors";
    std::string head = "{", data;
    auto add = [&](const std::string& name, const std::string& shape, size_t n, float scale) {
        const size_t start = data.size();
        for (size_t i = 0; i < n; ++i) {
            const float v = scale * normal(rng);
            data.append(reinterpret_cast<const char*>(&v), 4);
        }
        head += (head.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    };
    add("net.first.weight", "16,3,3,3,3", 16 * 81, 1.f / 9);
    add("net.first.bias", "16", 16, 0.1f);
    add("net.second.weight", "8,16,3,3,3", 8 * 16 * 27, 1.f / 20.8f);
    add("net.second.bias", "8", 8, 0.1f);
    head += "}";
    head.resize((head.size() + 7) / 8 * 8, ' ');
    const uint64_t length = head.size();
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&length), 8);
        file << head << data;
    }

    sd::Tensor<float> x({40, 32, 9, 3, 1}), mean({1, 1, 1, 3}, {0.5f, 0.4f, 0.3f});
    for (int64_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = 0.5f + 0.3f * normal(rng);
    }
    std::vector<float> got[2];
    for (int old : {1, 0}) {
#ifdef _WIN32
        _putenv_s("SD_CONV3D_AS_2D", old ? "0" : "");
#else
        old ? setenv("SD_CONV3D_AS_2D", "0", 1) : unsetenv("SD_CONV3D_AS_2D");
#endif
        // New files and a new runner: the weights are not loaded when the graph is measured.
        auto files = std::make_shared<ModelManager>();
        Runner runner(backend, files);
        std::map<std::string, ggml_tensor*> params;
        runner.net.get_param_tensors(params, "net");
        if (!files->add_file(path, "") ||
            !files->register_param_tensors(ModelComponent::VAE, params, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
            return 2;
        }
        auto out = runner.run(x, mean);
        if (out) {
            got[old].assign(out->data(), out->data() + out->numel());
        }
        std::printf("ran %s: %zu values\n", old ? "3D" : "2D", got[old].size());
        std::fflush(stdout);
        // The runner owns the tensors and ends first, so the files must let go of them here.
        files->unregister_param_tensors(ModelComponent::VAE);
    }
    double error = 0, sum = 0;
    for (size_t i = 0; i < got[1].size() && got[0].size() == got[1].size(); ++i) {
        error += std::pow(got[0][i] - got[1][i], 2);
        sum += std::pow(got[1][i], 2);
    }
    const double relative = std::sqrt(error / sum);
    const bool good       = got[1].size() == 36 * 28 * 5 * 8 && relative < 2e-3;
    std::printf("RESULT measured on the GPU, values=%zu relative error=%.2e %s\n", got[0].size(), relative, good ? "PASS" : "FAIL");
    return good ? 0 : 1;
}
