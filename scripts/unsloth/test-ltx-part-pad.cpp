// The last stage of LTX's video decoder pads every convolution with one frame at each end. With SD_LTX_PART_PAD only the
// first and the last part of a convolution get their frame, and the whole clip is not copied: the same bytes, less memory.
// Two residual blocks with random weights are computed, and the memory of the whole LTX-2.5 decoder is planned.
// No model file. On Metal, or on the processor when there is none.
// Arguments: file for the weights (5 MB), then width height frames, several times. Exit code 0: passed.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model/vae/ltx_vae.hpp"
#include "model_manager.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

static double workspace = 0;  // of the video decoder on the tested backend, in MB, from the engine's log

// What ggml would ask for to decode a clip, in MiB. The weights are elsewhere, nothing is computed.
static double plan(ggml_backend_t backend, const String2TensorStorage& layers, int width, int height, int frames) {
    auto ctx = ggml_init({size_t(256) << 20, nullptr, true});
    LTXVAE::VideoVAE vae(2, true, false, 4, layers, "vae");
    vae.init(ctx);
    std::map<std::string, ggml_tensor*> tensors;
    vae.get_param_tensors(tensors);
    for (auto& entry : tensors) entry.second->data = reinterpret_cast<void*>(4096);
    GGMLRunnerContext runner{};
    runner.ggml_ctx     = ctx;
    runner.backend      = backend;
    runner.conv3d_as_2d = true;
    runner.graph        = ggml_new_graph_custom(ctx, 65536, false);
    auto z              = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width / 32, height / 32, (frames - 1) / 8 + 1, 128);
    ggml_set_input(z);
    ggml_build_forward_expand(runner.graph, vae.decode(&runner, z, nullptr));
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    size_t size    = 0;
    ggml_gallocr_reserve_n_size(allocator, runner.graph, nullptr, nullptr, &size);
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    return size / 1048576.0;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        return 2;
    }
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) {
        if (const char* size = std::strstr(text, "compute buffer size: ")) workspace = std::max(workspace, std::atof(size + 21));
        if (level >= SD_LOG_WARN) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("MTL", 0) == 0) {
            backend = ggml_backend_dev_init(dev, nullptr);
        }
    }
    const bool metal = backend != nullptr;
    if (!metal) {
        setenv("SD_CONV3D_AS_2D", "1", 1);
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    const size_t largest = ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
    std::printf("%s, largest buffer %.0f MiB\n", ggml_backend_name(backend), largest / 1048576.0);

    // The decoder reads its layers from the names.
    auto decoder = [](std::vector<std::pair<std::string, int>> names) {
        String2TensorStorage layers;
        for (const auto& [name, channels] : names) layers["vae.decoder." + name + ".conv.bias"].ne[0] = channels;
        return layers;
    };
    const auto layers = decoder({{"conv_in", 128}, {"up_blocks.0.res_blocks.0.conv1", 128}, {"up_blocks.0.res_blocks.1.conv1", 128}});
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    const std::string path = argv[1];
    {
        LTXVideoVAE shapes(backend, layers, "vae");
        std::map<std::string, ggml_tensor*> tensors;
        shapes.get_param_tensors(tensors);
        std::string head = "{", data;
        for (const auto& [name, tensor] : tensors) {
            const bool half   = tensor->type == GGML_TYPE_F16;
            const int64_t out = half ? tensors.at(name.substr(0, name.size() - 6) + "bias")->ne[0] : 0;
            GGML_ASSERT(half || tensor->type == GGML_TYPE_F32);
            const size_t start = data.size();
            for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
                const float value       = half ? normal(rng) / float(std::sqrt(double(ggml_nelements(tensor)) / out)) : name.find("std") != std::string::npos ? 1.f : 0.05f * normal(rng);
                const ggml_fp16_t small = ggml_fp32_to_fp16(value);
                data.append(half ? reinterpret_cast<const char*>(&small) : reinterpret_cast<const char*>(&value), half ? 2 : 4);
            }
            const std::string shape = half ? std::to_string(out) + "," + std::to_string(tensor->ne[3] / out) + ",3,3,3" : std::to_string(tensor->ne[0]);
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

    bool ok = true;
    if (metal) {
        std::vector<std::pair<std::string, int>> names = {{"conv_in", 1024}, {"up_blocks.1.conv", 4096}, {"up_blocks.3.conv", 4096}, {"up_blocks.5.conv", 512}, {"up_blocks.7.conv", 512}};
        const int blocks[][3]                          = {{0, 2, 1024}, {2, 2, 512}, {4, 4, 512}, {6, 6, 256}, {8, 4, 128}};
        for (const auto& block : blocks) {
            for (int i = 0; i < block[1]; ++i) names.push_back({"up_blocks." + std::to_string(block[0]) + ".res_blocks." + std::to_string(i) + ".conv1", block[2]});
        }
        const auto ltx25 = decoder(names);
        for (int frames : {9, 25, 49, 121, 193}) {
            const double clip = 320.0 * 176 * frames * 128 * 4 / 1048576;
            setenv("SD_LTX_PART_PAD", "0", 1);
            const double off = plan(backend, ltx25, 1280, 704, frames);
            unsetenv("SD_LTX_PART_PAD");
            const double now     = plan(backend, ltx25, 1280, 704, frames);
            const bool automatic = clip >= 512 && clip <= largest / 1048576.0 / 4;
            // 25 frames: 495 MiB less, 121 frames: 3135 MiB
            const bool good = automatic ? off - now > 0.7 * clip : now == off;
            std::printf("PLAN 1280x704x%d off=%.2f default=%.2f MiB automatic=%d %s\n", frames, off, now, automatic, good ? "PASS" : "FAIL");
            ok &= good;
        }
    }
    for (int i = 2; i + 2 < argc; i += 3) {
        const int64_t w = std::atoi(argv[i]), h = std::atoi(argv[i + 1]), d = std::atoi(argv[i + 2]);
        const size_t clip = w * h * d * 128 * 4;
        sd::Tensor<float> latents({w, h, d, 128, 1});
        for (int64_t p = 0; p < latents.numel(); ++p) latents.data()[p] = normal(rng);
        std::vector<float> got[3];
        double size[3] = {}, seconds[3] = {};
        const char* modes[] = {"0", nullptr, "1"};
        for (int m = 0; m < 3; ++m) {
            modes[m] ? setenv("SD_LTX_PART_PAD", modes[m], 1) : unsetenv("SD_LTX_PART_PAD");
            auto files = std::make_shared<ModelManager>();
            if (!files->add_file(path, "")) {
                return 2;
            }
            {
                LTXVideoVAE vae(backend, files->loader().get_tensor_storage_map(), "vae", true, VERSION_LTXAV, files);
                std::map<std::string, ggml_tensor*> tensors;
                vae.get_param_tensors(tensors);
                if (!files->register_param_tensors(ModelComponent::VAE, tensors, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
                    return 2;
                }
                workspace        = 0;
                const auto start = std::chrono::steady_clock::now();
                auto out         = vae._compute(4, latents, true);
                seconds[m]       = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                size[m]          = workspace;
                vae.runner_end();
                if (!out.empty()) got[m].assign(out.data(), out.data() + out.numel());
                files->unregister_param_tensors(ModelComponent::VAE);
            }
        }
        double low = 1e30, high = -1e30;
        bool finite = !got[0].empty();
        for (float v : got[0]) {
            finite &= std::isfinite(v);
            low  = std::min<double>(low, v);
            high = std::max<double>(high, v);
        }
        auto same = [&](int m) { return got[m].size() == got[0].size() && std::memcmp(got[m].data(), got[0].data(), got[0].size() * 4) == 0; };
        // By itself only on Metal, for a long clip in one buffer. Then it has to take less memory.
        const bool automatic = metal && clip >= (512ULL << 20) && clip <= largest / 4;
        const bool good      = finite && high > low && same(1) && same(2) && size[0] > 0 && size[1] == size[automatic ? 2 : 0] &&
                          (!automatic || size[1] < size[0]);
        std::printf("RESULT %lldx%lldx%lld clip=%.0f MiB values=%zu range=%.3g..%.3g same=%d,%d workspace off=%.2f default=%.2f on=%.2f MB seconds %.1f %.1f %.1f automatic=%d %s\n",
                    (long long)w, (long long)h, (long long)d, clip / 1048576.0, got[0].size(), low, high, same(1), same(2), size[0], size[1], size[2], seconds[0], seconds[1], seconds[2],
                    automatic, good ? "PASS" : "FAIL");
        std::fflush(stdout);
        ok &= good;
    }
    return ok ? 0 : 1;
}
