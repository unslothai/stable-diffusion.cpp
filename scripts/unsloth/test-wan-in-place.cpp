// A Wan clip decoded frame by frame, with the past frames updated in place, has the values of the clip decoded at once.
// Weights of small random files, Wan 2.1 and Wan 2.2 5B. Argument: folder for them. Exit code 0: passed.
// "--plan W H": only the memory that both ways ask for with the real layers, nothing is computed.
#include "model/vae/wan_vae.hpp"

#include <cstdio>
#include <fstream>
#include <random>

static void set(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// The layers of the real decoder with an eighth of its channels.
struct SmallVAE : WAN::WanVAE {
    explicit SmallVAE(SDVersion version)
        : WanVAE(true, version) {
        blocks["decoder"] = std::make_shared<WAN::Decoder3d>(dec_dim / 8, z_dim, input_channels, dim_mult, num_res_blocks, temperal_upsample, wan2_2);
    }
};

struct Vae : WAN::WanVAERunner {
    using WanVAERunner::WanVAERunner;
    void shrink() {
        ae = SmallVAE(version);
        ae.init(params_ctx, {}, "vae");
    }
    bool five_b() const { return version == VERSION_WAN2_2_TI2V; }

    sd::Tensor<float> noise(int64_t w, int64_t h, int64_t frames) {
        std::mt19937 rng(3);
        std::normal_distribution<float> normal(0.f, 1.f);
        sd::Tensor<float> z({w, h, frames, five_b() ? 48 : 16, 1});
        for (int64_t i = 0; i < z.numel(); ++i) {
            z.data()[i] = normal(rng);
        }
        return z;
    }

    sd::Tensor<float> run(const sd::Tensor<float>& z, bool in_place) {
        set("SD_WAN_VAE_IN_PLACE", in_place ? "1" : "0");
        return in_place ? _compute_temporal_tiled(2, z, VAETemporalDirection::DECODE, {}) : _compute(2, z, true);
    }

    // MB of the compute buffer, and of the past frames in *past_mb.
    double plan(int64_t w, int64_t h, int64_t frames, bool in_place, double* past_mb) {
        sd::Tensor<float> z({w, h, in_place ? 1 : frames, five_b() ? 48 : 16, 1});
        ggml_cgraph* graph     = nullptr;
        *past_mb               = 0;
        compute_graph_reserve_ = in_place ? in_place_graph_size : graph_size(z, true);
        alloc_compute_ctx();
        graph = get_compute_graph([&] { return in_place ? build_temporal_tile_graph(z, 2, 1, true) : build_graph(z, true); });
        if (in_place) {
            // The engine keeps the past frames outside the compute buffer.
            for (auto tensor : ae._feat_map) {
                if (tensor != nullptr) {
                    tensor       = tensor->view_src != nullptr ? tensor->view_src : tensor;
                    tensor->data = reinterpret_cast<void*>(64);
                    *past_mb += ggml_nbytes(tensor) / 1048576.0;
                }
            }
        }
        for (ggml_tensor* t = ggml_get_first_tensor(params_ctx); t != nullptr; t = ggml_get_next_tensor(params_ctx, t)) {
            t->data = reinterpret_cast<void*>(64);
        }
        if (std::getenv("TEST_NODES")) {
            std::map<std::string, int> seen;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto t = ggml_graph_node(graph, i);
                if (ggml_nbytes(t) >= std::atof(std::getenv("TEST_NODES")) * 1048576 && t->view_src == nullptr) {
                    char line[200];
                    std::snprintf(line, sizeof(line), "%6.0f MB %-12s %-4s [%lld %lld %lld %lld]", ggml_nbytes(t) / 1048576.0, ggml_op_name(t->op), ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
                    seen[line]++;
                }
            }
            for (const auto& [line, count] : seen) std::printf("    %s x%d\n", line.c_str(), count);
        }
        auto galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        size_t size = 0;
        ggml_gallocr_reserve_n_size(galloc, graph, nullptr, nullptr, &size);
        ggml_gallocr_free(galloc);
        const int nodes = ggml_graph_n_nodes(graph);
        free_compute_ctx();
        for (ggml_tensor* t = ggml_get_first_tensor(params_ctx); t != nullptr; t = ggml_get_next_tensor(params_ctx, t)) {
            t->data = nullptr;
        }
        std::printf("  %s: %d nodes, compute %.0f MB, past frames %.0f MB\n", in_place ? "frame by frame" : "at once", nodes, size / 1048576.0, *past_mb);
        std::fflush(stdout);
        return size / 1048576.0;
    }
};

static bool write_weights(const std::string& path, const std::map<std::string, ggml_tensor*>& params) {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::string head = "{";
    size_t size      = 0;
    for (const auto& [name, tensor] : params) {
        std::string shape;
        for (int d = ggml_n_dims(tensor) - 1; d >= 0; --d) {
            shape += std::to_string(tensor->ne[d]) + (d ? "," : "");
        }
        const size_t bytes = 4 * ggml_nelements(tensor);
        head += (head.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(size) + "," + std::to_string(size + bytes) + "]}";
        size += bytes;
    }
    head += "}";
    head.resize((head.size() + 7) / 8 * 8, ' ');
    const uint64_t length = head.size();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), 8);
    file << head;
    for (const auto& [name, tensor] : params) {
        // Values stay near 1 through all layers: larger ones overflow F16 and leave only NaN to compare.
        const auto bias   = name.size() > 6 && name.compare(name.size() - 6, 6, "weight") == 0 ? params.find(name.substr(0, name.size() - 6) + "bias") : params.end();
        const float scale = bias != params.end() ? 1.f / std::sqrt(float(ggml_nelements(tensor) / ggml_nelements(bias->second))) : 0.1f;
        const bool gamma  = name.find("gamma") != std::string::npos;
        std::vector<float> values(ggml_nelements(tensor));
        for (auto& v : values) {
            v = gamma ? 1.f : scale * normal(rng);
        }
        file.write(reinterpret_cast<const char*>(values.data()), 4 * values.size());
    }
    return file.good();
}

int main(int argc, char** argv) {
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) { if (level >= SD_LOG_WARN || std::getenv("TEST_VERBOSE")) std::fputs(text, stdout); }, nullptr);
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (argc > 3 && std::string(argv[1]) == "--plan") {
        for (auto version : {VERSION_WAN2_2_TI2V, VERSION_WAN2}) {
            const int scale = version == VERSION_WAN2 ? 8 : 16;
            Vae vae(backend, {}, "vae", true, version, std::make_shared<ModelManager>());
            const int direct = std::getenv("TEST_DIRECT") ? std::atoi(std::getenv("TEST_DIRECT")) : 0;  // 1: 2D, 2: 3D, 3: both
            vae.set_conv2d_direct_enabled(direct & 1);
            vae.set_conv3d_direct_enabled(direct & 2);
            for (int64_t frames : {13, 21, 31}) {
                std::printf("%s %sx%s, %d frames\n", version == VERSION_WAN2 ? "Wan 2.1" : "Wan 2.2 5B", argv[2], argv[3], int(4 * frames - 3));
                double past;
                vae.plan(std::atoi(argv[2]) / scale, std::atoi(argv[3]) / scale, frames, false, &past);
                vae.plan(std::atoi(argv[2]) / scale, std::atoi(argv[3]) / scale, frames, true, &past);
            }
        }
        return 0;
    }

    int failed = 0;
    for (auto version : {VERSION_WAN2_2_TI2V, VERSION_WAN2}) {
        const std::string name = version == VERSION_WAN2 ? "wan21" : "wan22";
        const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/" + name + "_random.safetensors";
        auto files             = std::make_shared<ModelManager>();
        Vae vae(backend, {}, "vae", true, version, files);
        vae.shrink();
        std::map<std::string, ggml_tensor*> params;
        vae.get_param_tensors(params);
        if (!write_weights(path, params) || !files->add_file(path, "") ||
            !files->register_param_tensors(ModelComponent::VAE, params, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
            return 2;
        }
        const auto z     = vae.noise(6, 5, 5);
        const auto whole = vae.run(z, false);
        double largest   = 0;
        bool finite      = true;
        for (int64_t i = 0; i < whole.numel(); ++i) {
            largest = std::max<double>(largest, std::abs(whole.data()[i]));
            finite  = finite && std::isfinite(whole.data()[i]);
        }
        for (const char* mb : {"512", "1", "0"}) {
            set("SD_ROWS_MB", mb);
            const auto frames = vae.run(z, true);
            bool good         = !whole.empty() && finite && frames.shape() == whole.shape() && largest > 0.01;
            double worst      = 0;
            for (int64_t i = 0; good && i < whole.numel(); ++i) {
                worst = std::max<double>(worst, std::abs(frames.data()[i] - whole.data()[i]));
                good  = std::isfinite(frames.data()[i]);
            }
            good = good && worst <= 1e-5 * largest;
            failed += !good;
            std::printf("RESULT %s, %lld frames, parts of %s MB: difference %.1e, largest value %.2f %s\n", name.c_str(), (long long)whole.shape()[2], mb, worst, largest, good ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
        files->unregister_param_tensors(ModelComponent::VAE);
        std::remove(path.c_str());
    }
    std::printf("%d failed\n", failed);
    return failed != 0;
}
