// The attention of a MiniMax-H3 block (chunked QKV projection -> RMS norm -> RoPE -> attention) on a Vulkan device.
// No model. Small shapes are compared with double precision; every shape prints time, compute buffer and a dump.
//   test-vulkan-sage [--attn flash|sage] [--tokens 60,40,900,300] [--heads 4] [--reps 5] [--dump FILE] [--exact 0|1]
// SD_VK_SAGE_MODE, SD_VK_SAGE_SPLIT and SD_VK_SAGE_JOIN=1 (one packed projection) choose the path.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 128;

int main(int argc, char** argv) {
    std::string attn = "sage", dump;
    std::vector<int> pieces = {60, 40, 900, 300};
    int heads = 4, reps = 5, exact = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--attn") attn = value;
        else if (key == "--heads") heads = std::atoi(value.c_str());
        else if (key == "--reps") reps = std::atoi(value.c_str());
        else if (key == "--dump") dump = value;
        else if (key == "--exact") exact = std::atoi(value.c_str());
        else if (key == "--tokens") {
            pieces.clear();
            for (size_t p = 0; p < value.size();) {
                pieces.push_back(std::atoi(value.c_str() + p));
                const size_t comma = value.find(',', p);
                p = comma == std::string::npos ? value.size() : comma + 1;
            }
        } else return 2;
    }
    ggml_backend_load_all();
    ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("Vulkan", 0) == 0) {
            std::printf("device %s\n", ggml_backend_dev_description(dev));
            gpu = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (!gpu) {
        std::printf("RESULT no Vulkan device\n");
        return 3;
    }
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    sd_ggml_register_extensions(gpu);
    const bool sage = attn == "sage";
    if (sage && !sd_ggml_register_vulkan_sage(gpu)) {
        std::printf("RESULT no SageAttention on this device\n");
        return 4;
    }
    int tokens = 0;
    for (int t : pieces) tokens += t;
    if (exact < 0) exact = double(tokens) * tokens * heads <= 3e7;

    // Inputs: a few shared directions, a common offset and noise, so keys have a mean and scores a spread.
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    const int width = 3 * heads * D, rot = D * 3 / 8;
    std::vector<float> basis(size_t(8) * width), offset(width), data(size_t(tokens) * width), wq(D), wk(D), pe(size_t(tokens) * rot * 4);
    for (auto& x : basis) x = normal(rng);
    for (auto& x : offset) x = normal(rng) * 0.7f;
    for (int t = 0; t < tokens; ++t) {
        float mix[8];
        for (auto& m : mix) m = normal(rng);
        for (int c = 0; c < width; ++c) {
            float x = offset[c] + 0.6f * normal(rng);
            for (int b = 0; b < 8; ++b) x += 0.5f * mix[b] * basis[size_t(b) * width + c];
            data[size_t(t) * width + c] = c >= 2 * heads * D ? 40.f * x : x;
        }
        for (int j = 0; j < rot; ++j) {
            const double a = t * std::pow(10000.0, -double(j) / rot);
            float* m = &pe[(size_t(t) * rot + j) * 4];
            m[0] = float(std::cos(a)), m[1] = float(-std::sin(a)), m[2] = float(std::sin(a)), m[3] = float(std::cos(a));
        }
    }
    for (auto& x : wq) x = 1.2f + 0.3f * normal(rng);
    for (auto& x : wk) x = 1.2f + 0.3f * normal(rng);

    ggml_context* ctx = ggml_init({512 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_context* in  = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    std::vector<ggml_tensor*> inputs;
    for (int t : pieces) inputs.push_back(ggml_new_tensor_2d(in, GGML_TYPE_F32, width, t));
    auto tq = ggml_new_tensor_1d(in, GGML_TYPE_F32, D), tk = ggml_new_tensor_1d(in, GGML_TYPE_F32, D);
    auto tpe    = ggml_new_tensor_4d(in, GGML_TYPE_F32, 2, 2, rot, tokens);
    auto buffer = ggml_backend_alloc_ctx_tensors(in, gpu);
    if (!buffer) return 1;
    size_t start = 0;
    for (auto t : inputs) {
        ggml_backend_tensor_set(t, data.data() + start, 0, ggml_nbytes(t));
        start += ggml_nelements(t);
    }
    ggml_backend_tensor_set(tq, wq.data(), 0, D * 4);
    ggml_backend_tensor_set(tk, wk.data(), 0, D * 4);
    ggml_backend_tensor_set(tpe, pe.data(), 0, pe.size() * 4);

    GGMLRunnerContext rc;
    rc.ggml_ctx           = ctx;
    rc.backend            = gpu;
    rc.flash_attn_enabled = true;
    rc.sage_attn_enabled  = sage;
    // The projections are graph nodes, as in a block, so their memory and copies count.
    ggml_tensor* qkv[3];
    std::vector<ggml_tensor*> chunks[3];
    ggml_tensor* packed = nullptr;
    const bool join     = std::getenv("SD_VK_SAGE_JOIN") != nullptr;
    auto view = [&](ggml_tensor* p, int j) {
        return ggml_view_4d(ctx, p, D, heads, p->ne[1], 1, D * 4, p->nb[1], p->nb[1] * p->ne[1], size_t(j) * heads * D * 4);
    };
    for (auto t : inputs) {
        auto p = ggml_scale(ctx, t, 1.f);
        if (join) {
            packed = packed ? ggml_concat(ctx, packed, p, 1) : p;
        } else {
            for (int j = 0; j < 3; ++j) chunks[j].push_back(ggml_cont(ctx, view(p, j)));
        }
    }
    for (int j = 0; j < 3; ++j) qkv[j] = join ? view(packed, j) : ggml_ext_vec_concat(&rc, chunks[j], 2);
    // In place, as in RMSNorm::forward.
    auto q   = ggml_ext_rope_apply(&rc, ggml_mul_inplace(ctx, ggml_rms_norm(ctx, qkv[0], 1e-6f), tq), tpe, false);
    auto k   = ggml_ext_rope_apply(&rc, ggml_mul_inplace(ctx, ggml_rms_norm(ctx, qkv[1], 1e-6f), tk), tpe, false);
    auto out = ggml_ext_attention_ext(&rc, q, k, qkv[2], heads, nullptr, true, true, 1.f / 128.f);
    int sage_nodes = 0;
    auto graph     = ggml_new_graph(ctx);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
        sage_nodes += ggml_ext_op_get(ggml_graph_node(graph, i)) == sd_ggml_sage_attn_op();
    if (sage && sage_nodes != 1) {
        std::printf("RESULT the graph has no SageAttention node\n");
        return 5;
    }
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched                = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) return 1;
    std::vector<double> ms;
    for (int r = 0; r <= reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS) {
            std::printf("RESULT compute failed\n");
            return 1;
        }
        ggml_backend_sched_synchronize(sched);
        if (r) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * 4);
    int bad = 0;
    for (float x : got) bad += !std::isfinite(x);
    double error = -1;
    if (exact) {
        double num = 0, den = 0;
        std::vector<double> Q(size_t(tokens) * D), K(size_t(tokens) * D), p(tokens);
        for (int h = 0; h < heads; ++h) {
            for (int part = 0; part < 2; ++part)
                for (int t = 0; t < tokens; ++t) {
                    const float* x = &data[size_t(t) * width + (size_t(part) * heads + h) * D];
                    double ss = 0, v[D];
                    for (int c = 0; c < D; ++c) ss += double(x[c]) * x[c];
                    for (int c = 0; c < D; ++c) v[c] = x[c] / std::sqrt(ss / D + 1e-6) * (part ? wk[c] : wq[c]);
                    double* o = &(part ? K : Q)[size_t(t) * D];
                    for (int c = 2 * rot; c < D; ++c) o[c] = v[c];
                    for (int j = 0; j < rot; ++j) {
                        const float* m = &pe[(size_t(t) * rot + j) * 4];
                        o[j]       = v[j] * m[0] - v[j + rot] * m[2];
                        o[j + rot] = v[j] * m[2] + v[j + rot] * m[0];
                    }
                }
            for (int i = 0; i < tokens; ++i) {
                double top = -1e300, total = 0, y[D] = {};
                for (int j = 0; j < tokens; ++j) {
                    double s = 0;
                    for (int c = 0; c < D; ++c) s += Q[size_t(i) * D + c] * K[size_t(j) * D + c];
                    p[j] = s / std::sqrt(double(D));
                    top  = std::max(top, p[j]);
                }
                for (int j = 0; j < tokens; ++j) {
                    const double w = std::exp(p[j] - top);
                    const float* v = &data[size_t(j) * width + (size_t(2) * heads + h) * D];
                    total += w;
                    for (int c = 0; c < D; ++c) y[c] += w * v[c];
                }
                const float* g = &got[(size_t(i) * heads + h) * D];
                for (int c = 0; c < D; ++c) {
                    const double e = y[c] / total;
                    num += (g[c] - e) * (g[c] - e);
                    den += e * e;
                }
            }
        }
        error = std::sqrt(num / den);
    }
    if (!dump.empty()) {
        if (FILE* f = std::fopen(dump.c_str(), "wb")) {
            std::fwrite(got.data(), 4, got.size(), f);
            std::fclose(f);
        }
    }
    std::printf("RESULT attn=%s mode=%s pieces=%d%s tokens=%d heads=%d ms=%.2f min=%.2f max=%.2f buffer_mib=%.1f nonfinite=%d error=%.3e\n", attn.c_str(),
                std::getenv("SD_VK_SAGE_MODE") ? std::getenv("SD_VK_SAGE_MODE") : "auto", int(pieces.size()), join ? "joined" : "", tokens, heads,
                ms[ms.size() / 2], ms.front(), ms.back(), ggml_backend_sched_get_buffer_size(sched, gpu) / 1048576.0, bad, error);
    ggml_backend_sched_free(sched);
    return bad ? 1 : 0;
}
