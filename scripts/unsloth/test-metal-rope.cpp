// Error of sd.rope_apply (alone, and fused with RMS norm) on the GPU against double precision. No model.
// Only a missing RMS norm kernel (GitHub's virtual Macs) skips a case; any other unsupported op fails.
#include "core/ggml_extensions.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Case {
    const char* name;
    int d, heads, tokens, batch, rot_half, interleaved;
    int norm;      // 1: rms_norm -> mul(weight) -> rope
    int tail;      // 0 none, 1 cast f16, 2 scale + cast f16, 3 cpy into f16 view
    int rope_out;  // also mark the f32 rope result as a graph output
    int permuted;  // x is a permuted (non-contiguous) view
    int fused;     // the norm has to run inside the fused kernel
};

static ggml_backend_t g_metal, g_cpu;
static int g_fail = 0;

struct Built {
    ggml_context *leafs, *ctx;
    ggml_cgraph* gf;
    ggml_tensor *in, *w, *pe, *norm, *rope, *out, *dst_holder;
};

static Built build(const Case& c) {
    ggml_init_params p = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    Built b{};
    b.leafs = ggml_init(p);
    b.ctx   = ggml_init(p);
    auto ctx = b.ctx;
    if (c.permuted)
        b.in = ggml_new_tensor_4d(b.leafs, GGML_TYPE_F32, c.d, c.tokens, c.heads, c.batch);
    else
        b.in = ggml_new_tensor_4d(b.leafs, GGML_TYPE_F32, c.d, c.heads, c.tokens, c.batch);
    ggml_set_input(b.in);
    b.pe = ggml_new_tensor_4d(b.leafs, GGML_TYPE_F32, 2, 2, c.rot_half, c.tokens);
    ggml_set_input(b.pe);
    ggml_tensor* x = c.permuted ? ggml_permute(ctx, b.in, 0, 2, 1, 3) : b.in;
    if (c.norm) {
        b.w = ggml_new_tensor_1d(b.leafs, GGML_TYPE_F32, c.d);
        ggml_set_input(b.w);
        b.norm = ggml_rms_norm(ctx, x, 1e-6f);
        x      = ggml_mul(ctx, b.norm, b.w);
    }
    ggml_tensor* inputs[] = {x, b.pe};
    int32_t il = c.interleaved;
    b.rope = ggml_ext_op_create(ctx, sd_ggml_rope_op(), inputs, 2, &il);
    if (!b.rope) {
        std::printf("%-28s op_create failed\n", c.name);
        std::exit(2);
    }
    ggml_tensor* out = b.rope;
    if (c.tail == 1)
        out = ggml_cast(ctx, out, GGML_TYPE_F16);
    else if (c.tail == 2)
        out = ggml_cast(ctx, ggml_scale(ctx, out, 0.125f), GGML_TYPE_F16);
    else if (c.tail == 3) {
        b.dst_holder = ggml_new_tensor_1d(b.leafs, GGML_TYPE_F16, ggml_nelements(out) + 64);
        ggml_set_input(b.dst_holder);
        auto view = ggml_view_3d(ctx, b.dst_holder, out->ne[0], out->ne[1], out->ne[2], out->ne[0] * 2,
                                 out->ne[0] * out->ne[1] * 2, 64 * 2);
        out = ggml_cpy(ctx, out, view);
    }
    if (c.rope_out)
        ggml_set_output(b.rope);
    ggml_set_output(out);
    b.out = out;
    b.gf = ggml_new_graph(ctx);
    if (b.dst_holder)
        ggml_build_forward_expand(b.gf, b.dst_holder);
    if (c.rope_out)
        ggml_build_forward_expand(b.gf, b.rope);
    ggml_build_forward_expand(b.gf, out);
    return b;
}

static std::vector<float> read_f32(ggml_tensor* t) {
    const size_t n = ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, v.data(), 0, n * 4);
    } else {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, n * 2);
        for (size_t i = 0; i < n; ++i)
            v[i] = ggml_fp16_to_fp32(h[i]);
    }
    return v;
}

// Through the scheduler, as sd.cpp does: ggml_backend_graph_compute never fuses.
static bool run(const Case& c, const std::vector<float>& in, const std::vector<float>& w, const std::vector<float>& pe, std::vector<float>& out) {
    Built b = build(c);
    for (int i = 0; i < ggml_graph_n_nodes(b.gf); ++i) {
        auto* n = ggml_graph_node(b.gf, i);
        if (!ggml_backend_supports_op(g_metal, n)) {
            const bool skip = n->op == GGML_OP_RMS_NORM;
            std::printf("%-28s %s: this GPU cannot run %s\n", c.name, skip ? "SKIP" : "FAIL", ggml_op_name(n->op));
            g_fail += !skip;
            ggml_free(b.ctx);
            ggml_free(b.leafs);
            return false;
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(b.leafs, g_metal);
    ggml_backend_tensor_set(b.in, in.data(), 0, in.size() * 4);
    ggml_backend_tensor_set(b.pe, pe.data(), 0, pe.size() * 4);
    if (b.w)
        ggml_backend_tensor_set(b.w, w.data(), 0, w.size() * 4);
    if (b.dst_holder) {
        std::vector<uint8_t> z(ggml_nbytes(b.dst_holder), 0);
        ggml_backend_tensor_set(b.dst_holder, z.data(), 0, z.size());
    }
    ggml_backend_t backends[] = {g_metal, g_cpu};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);
    if (ggml_backend_sched_graph_compute(sched, b.gf) != GGML_STATUS_SUCCESS || ggml_backend_sched_get_n_splits(sched) != 1) {
        std::printf("%-28s FAIL: did not run on the GPU alone\n", c.name);
        std::exit(1);
    }
    // Only a fused norm gets no memory of its own.
    const bool fused = b.norm && !b.norm->data, want_fused = c.fused && !std::getenv("GGML_METAL_FUSION_DISABLE");
    if (fused != want_fused) {
        std::printf("%-28s FAIL: %s\n", c.name, fused ? "fused" : "not fused");
        g_fail++;
    }
    out = read_f32(b.out);
    if (c.rope_out) {  // the F32 result is an output too: it follows the scaled / cast one
        auto r = read_f32(b.rope);
        out.insert(out.end(), r.begin(), r.end());
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(b.ctx);
    ggml_free(b.leafs);
    return true;
}

static std::vector<double> exact(const Case& c, const std::vector<float>& in, const std::vector<float>& w, const std::vector<float>& pe, std::vector<double>& len) {
    const size_t d = c.d, H = c.heads, T = c.tokens;
    std::vector<double> out(d * H * T * c.batch), v(d);
    len.assign(out.size(), 0);
    for (size_t b = 0; b < (size_t)c.batch; ++b)
        for (size_t h = 0; h < H; ++h)
            for (size_t t = 0; t < T; ++t) {
                const float* x = &in[(c.permuted ? (b * H + h) * T + t : (b * T + t) * H + h) * d];
                double ss = 0;
                for (size_t i = 0; i < d; ++i) ss += double(x[i]) * x[i];
                const double sc = c.norm ? 1.0 / std::sqrt(ss / d + double(1e-6f)) : 1.0;
                for (size_t i = 0; i < d; ++i) v[i] = x[i] * sc * (c.norm ? double(w[i]) : 1.0);
                double* o = &out[((b * H + h) * T + t) * d];
                double* l = &len[((b * H + h) * T + t) * d];
                for (size_t j = 0; j < d / 2; ++j) {
                    const bool rot = j < (size_t)c.rot_half, split = !c.interleaved && rot;
                    const size_t p = split ? j : 2 * j, q = split ? j + c.rot_half : 2 * j + 1;
                    const float* m = rot ? &pe[(t * c.rot_half + j) * 4] : nullptr;
                    o[p] = rot ? v[p] * m[0] + v[q] * m[1] : v[p];
                    o[q] = rot ? v[p] * m[2] + v[q] * m[3] : v[q];
                    l[p] = l[q] = std::hypot(v[p], v[q]);
                }
            }
    return out;
}

int main() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count() && !g_metal; ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)
            g_metal = ggml_backend_dev_init(dev, nullptr);
    }
    if (!g_metal) {
        std::printf("no GPU backend\n");
        return 2;
    }
    g_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::printf("gpu backend: %s, fusion_disable=%s\n", ggml_backend_name(g_metal), std::getenv("GGML_METAL_FUSION_DISABLE") ? "1" : "0");
    sd_ggml_register_extensions(g_metal);

    const Case cases[] = {
        {"plain_d128", 128, 4, 8, 1, 64, 0, 0, 0, 0, 0, 0},
        {"plain_d128_interleaved", 128, 4, 8, 1, 64, 1, 0, 0, 0, 0, 0},
        {"partial_rot24", 128, 4, 8, 1, 24, 0, 0, 0, 0, 0, 0},
        {"partial_rot24_interleaved", 128, 4, 8, 1, 24, 1, 0, 0, 0, 0, 0},
        {"batch2_permuted", 64, 3, 17, 2, 32, 0, 0, 0, 0, 1, 0},
        {"d66_odd_quads", 66, 2, 5, 1, 33, 0, 0, 0, 0, 0, 0},
        {"plain_d2048", 2048, 2, 4, 1, 1024, 0, 0, 0, 0, 0, 0},
        {"fused_norm", 128, 24, 64, 1, 64, 0, 1, 0, 0, 0, 1},
        {"fused_norm_interleaved", 128, 24, 64, 1, 64, 1, 1, 0, 0, 0, 1},
        {"fused_norm_cast_f16", 128, 24, 64, 1, 64, 0, 1, 1, 0, 0, 1},
        {"fused_norm_scale_cast", 128, 24, 64, 1, 64, 1, 1, 2, 0, 0, 1},
        {"fused_norm_cpy_view", 128, 8, 16, 1, 64, 0, 1, 3, 0, 0, 1},
        {"unfused_rope_out_scale_cast", 128, 8, 16, 1, 64, 0, 1, 2, 1, 0, 0},
        {"unfused_rope_out_cast", 128, 8, 16, 1, 64, 0, 1, 1, 1, 0, 0},
        {"fused_partial_batch2", 128, 6, 33, 2, 40, 0, 1, 1, 0, 0, 1},
        {"fused_permuted", 128, 6, 9, 1, 64, 0, 1, 0, 0, 1, 1},
        {"fused_d1024", 1024, 2, 8, 1, 512, 0, 1, 1, 0, 0, 1},
        {"unfused_d2048_too_wide", 2048, 2, 4, 1, 1024, 0, 1, 1, 0, 0, 0},
        {"unfused_d66_not_quad", 66, 2, 5, 1, 33, 0, 1, 0, 0, 0, 0},
    };
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    int ran = 0;
    for (const auto& c : cases) {
        std::vector<float> in((size_t)c.d * c.heads * c.tokens * c.batch), w(c.d), pe((size_t)4 * c.rot_half * c.tokens), got;
        for (auto& v : in) v = nd(rng) * 3.f;
        for (auto& v : w) v = 1.f + 0.1f * nd(rng);
        for (int t = 0; t < c.tokens; ++t)
            for (int i = 0; i < c.rot_half; ++i) {
                const float th = t * std::pow(10000.f, -float(i) / c.rot_half), co = std::cos(th), si = std::sin(th);
                float* q = &pe[((size_t)t * c.rot_half + i) * 4];
                q[0] = co; q[1] = -si; q[2] = si; q[3] = co;
            }
        if (!run(c, in, w, pe, got))
            continue;
        ++ran;
        std::vector<double> len;
        const auto want = exact(c, in, w, pe, len);
        double worst[2] = {0, 0}, sum[2] = {0, 0};  // F16 or F32 output, then the F32 result kept beside it
        for (size_t i = 0; i < got.size(); ++i) {
            const size_t n = i % want.size(), part = i / want.size();
            const double s = part == 0 && c.tail == 2 ? 0.125 : 1.0;
            double e = std::fabs(got[i] - want[n] * s) / (len[n] * s + 1e-30);  // relative to the length of the rotated pair
            if (!std::isfinite(got[i])) e = 1e9;
            worst[part] = std::max(worst[part], e);
            sum[part] += e * e;
        }
        const bool ok = worst[0] <= (c.tail ? 6e-4 : 1e-6) && worst[1] <= 1e-6;  // half a unit of F16 is 4.9e-4
        if (!ok) g_fail++;
        std::printf("%-28s worst %.2e rms %.2e  second output %.2e  %s\n", c.name, worst[0], std::sqrt(sum[0] / want.size()), worst[1], ok ? "OK" : "FAIL");
    }
    std::printf("RESULT %s (%d failures, %d cases ran)\n", g_fail || !ran ? "FAIL" : "PASS", g_fail, ran);
    ggml_backend_free(g_cpu);
    ggml_backend_free(g_metal);
    return g_fail || !ran ? 1 : 0;
}
