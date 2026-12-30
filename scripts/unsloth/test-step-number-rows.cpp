// Wan2.2 TI2V 5B, S2V and LTX clips with a start picture have one step number per latent frame. The modulation of every frame has
// to be what the same step number gives alone. From nine rows on ggml's Vulkan kernel for F16 weights sums in 16 bits, and TI2V 5B
// clips of 33 frames and more came out too bright. LTX keeps these layers in FP32. Real layer sizes, made-up weights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "model/diffusion/ltxv.hpp"
#include "model/diffusion/wan.hpp"

struct WanSteps : GGMLBlock {
    WanSteps() {
        blocks["time_embedding.0"]  = std::make_shared<Linear>(256, 3072);
        blocks["time_embedding.2"]  = std::make_shared<Linear>(3072, 3072);
        blocks["time_projection.1"] = std::make_shared<Linear>(3072, 6 * 3072);
    }
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* steps) {
        auto layer = [&](const char* name) -> Linear& { return *std::dynamic_pointer_cast<Linear>(blocks[name]); };
        return WAN::embed_step_numbers(ctx, steps, 256, layer("time_embedding.0"), layer("time_embedding.2"), layer("time_projection.1")).second;
    }
};

struct LtxSteps : LTXV::AdaLayerNormSingle {
    LtxSteps() : LTXV::AdaLayerNormSingle(4096, 9) {}
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* steps) { return LTXV::AdaLayerNormSingle::forward(ctx, steps).first; }
};

template <typename Block>
static std::vector<float> run(ggml_backend_t backend, ggml_type type, int64_t rows, bool& supported) {
    Block block;
    String2TensorStorage storage;
    ggml_context* weights = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    for (const char* name : {"time_embedding.0.weight", "time_embedding.2.weight", "time_projection.1.weight"}) {
        const int64_t ne[] = {256, 3072};
        storage[name]      = TensorStorage(name, type, ne, 2, 0);
    }
    block.init(weights, storage);
    auto steps  = ggml_new_tensor_1d(weights, GGML_TYPE_F32, rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(weights, backend);
    const std::vector<float> step(rows, 960.f);
    ggml_backend_tensor_set(steps, step.data(), 0, ggml_nbytes(steps));
    std::map<std::string, ggml_tensor*> tensors;
    block.get_param_tensors(tensors);
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.5f, 0.1f);
    for (auto& [name, t] : tensors) {
        // Every output of a layer is the sum of many small numbers of one sign.
        std::vector<float> v(ggml_nelements(t), 0.f);
        for (size_t i = 0; t->ne[1] > 1 && i < v.size(); i++) v[i] = normal(rng) * ((i / t->ne[0]) % 2 ? -4.f : 4.f) / t->ne[0];
        std::vector<char> data(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, v.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    ggml_context* ctx = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true});
    auto graph        = ggml_new_graph_custom(ctx, 256, false);
    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    runner.graph    = graph;
    auto out        = block.forward(&runner, steps);
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) supported &= ggml_backend_supports_op(backend, ggml_graph_node(graph, i));
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> result;
    if (supported && ggml_gallocr_alloc_graph(alloc, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
        result.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_free(weights);
    return result;
}

template <typename Block>
static bool check(ggml_backend_t backend, const char* model, ggml_type type) {
    bool ok = true, supported = true;
    const auto alone = run<Block>(backend, type, 1, supported);
    if (!supported) {
        // GitHub's virtual Macs have no kernel for matrix products.
        std::printf("RESULT %s %s: not on this device\n", model, ggml_type_name(type));
        return true;
    }
    for (const int64_t frames : {8, 9, 31}) {
        const auto rows = run<Block>(backend, type, frames, supported);
        double worst    = alone.empty() || rows.size() != alone.size() * frames ? INFINITY : 0;
        for (int64_t f = 0; std::isfinite(worst) && f < frames; f++) {
            double num = 0, den = 0;
            for (size_t i = 0; i < alone.size(); i++) {
                const double d = double(rows[f * alone.size() + i]) - alone[i];
                num += d * d;
                den += double(alone[i]) * alone[i];
            }
            worst = std::max(worst, std::sqrt(num / den));
        }
        const bool pass = worst < 1e-3;
        ok              = ok && pass;
        std::printf("RESULT %-9s %-3s %-4s %2d latent frames: difference %.1e %s\n", sd_backend_is_cpu(backend) ? "processor" : "GPU", model, ggml_type_name(type),
                    static_cast<int>(frames), worst, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    return ok;
}

int main(int argc, char** argv) {
    if (argc > 1) ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (gpu) {
        sd_ggml_register_extensions(gpu);
        std::printf("RESULT device %s\n", ggml_backend_dev_description(ggml_backend_get_device(gpu)));
    } else {
        std::printf("RESULT no Vulkan or Metal device\n");
    }
    bool ok = true;
    for (auto backend : {cpu, gpu}) {
        if (!backend) continue;
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0}) ok &= check<WanSteps>(backend, "Wan", type);
        ok &= check<LtxSteps>(backend, "LTX", GGML_TYPE_F32);
        ggml_backend_free(backend);
    }
    std::printf("RESULT all %s\n", ok ? "PASS" : "FAIL");
    return !ok ? 1 : gpu ? 0 : 3;
}
