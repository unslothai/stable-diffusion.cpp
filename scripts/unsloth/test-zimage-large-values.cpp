// One Z-Image transformer block with made-up weights whose layers give values far above the FP16 range (65504), as the
// undistilled model does: Vulkan, Metal, and the processor with Q4_1 and Q5_1 weights, have to stay finite and agree with
// the same weights in FP32 on the CPU. No model file. GGML_METAL_TENSOR_DISABLE=1 gives an M5 the kernels of older Macs.
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "model/diffusion/z_image.hpp"

constexpr int64_t HIDDEN = 1024, HEAD = 128, HEADS = HIDDEN / HEAD, TOKENS = 1024;

struct Case {
    const char* name;
    std::map<std::string, float> gain;  // by layer
};

static bool ends(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// exact: the values of the quantized weights, but in FP32.
static std::vector<float> run(ggml_backend_t backend, ggml_type type, const Case& c, bool exact, bool& supported) {
    const ggml_type stored = exact ? GGML_TYPE_F32 : type;
    String2TensorStorage storage;
    for (const char* layer : {"attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"}) {
        const std::string name = std::string(layer) + ".weight";
        const int64_t ne[]     = {HIDDEN, HIDDEN};
        storage[name]          = TensorStorage(name, stored, ne, 2, 0);
    }
    ZImage::JointTransformerBlock block(0, HIDDEN, HEAD, HEADS, HEADS, 256, 8.f / 3.f, 1e-5f, true);
    block.expect_large_values(true, true);
    ggml_context* weights = ggml_init({256 * ggml_tensor_overhead(), nullptr, true});
    block.init(weights, storage);
    auto x      = ggml_new_tensor_3d(weights, GGML_TYPE_F32, HIDDEN, TOKENS, 1);
    auto pe     = ggml_new_tensor_4d(weights, GGML_TYPE_F32, 2, 2, HEAD / 2, TOKENS);
    auto time   = ggml_new_tensor_2d(weights, GGML_TYPE_F32, 256, 1);
    auto buffer = ggml_backend_alloc_ctx_tensors(weights, backend);
    std::map<std::string, ggml_tensor*> tensors;
    block.get_param_tensors(tensors);
    tensors["x"]    = x;
    tensors["time"] = time;
    unsigned seed   = 1;
    for (auto& [name, t] : tensors) {
        std::mt19937 rng(seed++);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> v(ggml_nelements(t));
        float scale = t->ne[1] > 1 && name != "x" ? 1.f / std::sqrt(float(t->ne[0])) : name == "x" || name == "time" ? 1.f : 0.f;
        for (const auto& [layer, gain] : c.gain) scale *= name == layer + ".weight" ? gain : 1.f;
        for (float& f : v) f = ends(name, "norm.weight") || ends(name, "norm1.weight") || ends(name, "norm2.weight") ? 1.f : scale * normal(rng);
        // The modulation gives four groups of rows: scale and gate of the attention, scale and gate of the feed forward layers.
        for (const auto& [layer, gain] : c.gain) {
            const size_t first = layer == "scale_msa" ? 0 : 2 * HIDDEN * t->ne[0];
            if (name == "adaLN_modulation.0.weight" && layer.rfind("scale_", 0) == 0) {
                for (size_t i = first; i < first + HIDDEN * t->ne[0]; i++) v[i] *= gain;
            }
        }
        if (storage.count(name) == 0 || type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            continue;
        }
        std::vector<char> packed(ggml_row_size(type, t->ne[0]) * t->ne[1]);
        ggml_quantize_chunk(type, v.data(), packed.data(), 0, t->ne[1], t->ne[0], nullptr);
        if (!exact) {
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
            continue;
        }
        if (type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<ggml_bf16_t*>(packed.data()), v.data(), v.size());
        else ggml_get_type_traits(type)->to_float(packed.data(), v.data(), v.size());
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    std::vector<float> still(ggml_nelements(pe));
    for (size_t i = 0; i < still.size(); i += 4) still[i] = still[i + 3] = 1.f;
    ggml_backend_tensor_set(pe, still.data(), 0, ggml_nbytes(pe));

    ggml_context* ctx = ggml_init({4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    auto graph        = ggml_new_graph_custom(ctx, 4096, false);
    GGMLRunnerContext runner;
    runner.backend            = backend;
    runner.ggml_ctx           = ctx;
    runner.graph              = graph;
    runner.flash_attn_enabled = !exact;
    auto out                  = block.forward(&runner, x, pe, nullptr, time);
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

static bool check(ggml_backend_t backend, ggml_backend_t cpu, ggml_type type, const Case& c) {
    const char* where = backend == cpu ? "processor" : sd_backend_is(backend, "MTL") ? "Metal" : "Vulkan";
    bool supported    = true;
    const auto want   = run(cpu, type, c, true, supported);
    const auto got    = run(backend, type, c, false, supported);
    if (!supported) {
        std::printf("RESULT %-9s %-5s %-20s not on this device\n", where, ggml_type_name(type), c.name);
        return true;
    }
    double num = 0, den = 0;
    bool bad = want.empty() || got.size() != want.size();
    for (size_t i = 0; !bad && i < want.size(); i++) {
        bad = !std::isfinite(got[i]);
        num += double(got[i] - want[i]) * (got[i] - want[i]);
        den += double(want[i]) * want[i];
    }
    const double error = bad ? INFINITY : std::sqrt(num / den);
    const bool pass    = error < 0.02;
    std::printf("RESULT %-9s %-5s %-20s error=%.2e %s\n", where, ggml_type_name(type), c.name, error, pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass;
}

int main() {
    const std::vector<Case> cases = {
        {"ordinary", {}},
        {"attention input", {{"scale_msa", 2e4f}}},
        {"attention output", {{"attention.qkv", 8e4f}, {"attention.out", 4.f}}},
        {"feed forward input", {{"scale_mlp", 300.f}}},
        {"feed forward output", {{"feed_forward.w1", 6e2f}, {"feed_forward.w3", 6e2f}}},
    };
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    bool ok  = true;
    for (ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_Q5_1}) {
        for (const auto& c : cases) ok &= check(cpu, cpu, type, c);
    }
    auto gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (gpu) {
        sd_ggml_register_extensions(gpu);
        std::printf("device %s\n", ggml_backend_dev_description(ggml_backend_get_device(gpu)));
        std::vector<ggml_type> types = {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_BF16};
        if (sd_backend_is(gpu, "MTL")) types.push_back(GGML_TYPE_F16);
        for (ggml_type type : types) {
            for (const auto& c : cases) ok &= check(gpu, cpu, type, c);
        }
        ggml_backend_free(gpu);
    } else {
        std::printf("RESULT no Vulkan or Metal device\n");
    }
    ggml_backend_free(cpu);
    std::printf("RESULT all %s\n", ok ? "PASS" : "FAIL");
    return !ok ? 1 : gpu ? 0 : 3;
}
