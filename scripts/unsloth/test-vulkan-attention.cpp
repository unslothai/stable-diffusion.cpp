// ggml_flash_attn_ext on a Vulkan device against double precision: head sizes, masks, grouped heads, short inputs.
// Only devices that use the CM1 kernel decide the exit code; 3 means that none does.
// --time prints milliseconds per call for short and medium inputs instead.
// SD_VULKAN_DISABLE_CM1_ATTN=1 runs ggml's kernel, SD_VULKAN_CM1_ATTN_WORKSPACE_MB changes the heads per pass.
#include "core/ggml_extensions.h"
#include "core/probe/flash_attn.h"
#include "core/util.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

struct Case {
    int dim, queries, keys, heads, ratio, mask;  // mask: 0 none, 1 one for all heads, 2 one per head
};

static bool run(ggml_backend_t gpu, const Case& c, bool timing = false) {
    const int kv_heads = c.heads / c.ratio, mask_heads = c.mask == 2 ? c.heads : 1;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> q(size_t(c.dim) * c.queries * c.heads), k(size_t(c.dim) * c.keys * kv_heads), v(k.size());
    for (auto& x : q) x = 1.5f * normal(rng);
    for (auto& x : k) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(1.5f * normal(rng)));
    for (auto& x : v) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(3.f + normal(rng)));
    std::vector<float> mask(c.mask ? size_t(c.keys) * c.queries * mask_heads : 0);
    for (size_t i = 0; i < mask.size(); ++i) {
        const size_t key = i % c.keys, row = i / c.keys + i / (size_t(c.keys) * c.queries);
        // The first 100 keys and a quarter of the others are hidden, the rest carries a bias.
        mask[i] = key < 100 || (key * 7 + row) % 4 == 0 ? -std::numeric_limits<float>::infinity() : ((key + row) % 3) * 0.5f;
    }
    auto half = [](const std::vector<float>& x) {
        std::vector<ggml_fp16_t> y(x.size());
        ggml_fp32_to_fp16_row(x.data(), y.data(), int64_t(x.size()));
        return y;
    };

    ggml_context* ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_context* in  = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    auto tq           = ggml_new_tensor_3d(in, GGML_TYPE_F32, c.dim, c.queries, c.heads);
    auto tk           = ggml_new_tensor_3d(in, GGML_TYPE_F16, c.dim, c.keys, kv_heads);
    auto tv           = ggml_new_tensor_3d(in, GGML_TYPE_F16, c.dim, c.keys, kv_heads);
    auto tm           = c.mask ? ggml_new_tensor_3d(in, GGML_TYPE_F16, c.keys, c.queries, mask_heads) : nullptr;
    auto buffer       = ggml_backend_alloc_ctx_tensors(in, gpu);
    if (!buffer) return false;
    ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
    ggml_backend_tensor_set(tk, half(k).data(), 0, ggml_nbytes(tk));
    ggml_backend_tensor_set(tv, half(v).data(), 0, ggml_nbytes(tv));
    if (tm) ggml_backend_tensor_set(tm, half(mask).data(), 0, ggml_nbytes(tm));

    const float scale = 1.f / std::sqrt(float(c.dim));
    auto out          = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, 0.f, 0.f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out = ggml_scale(ctx, out, 128.f);
    ggml_set_output(out);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto cpu                  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched                = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
    std::vector<float> got(ggml_nelements(out));
    bool ok = ggml_backend_sched_alloc_graph(sched, graph) && ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    if (ok && timing) {
        std::vector<double> ms;
        for (int r = 0; r < 41; ++r) {
            const auto start = std::chrono::steady_clock::now();
            ok &= ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
            ggml_backend_sched_synchronize(sched);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("RESULT time dim=%d queries=%d keys=%d heads=%d ms=%.3f min=%.3f\n", c.dim, c.queries, c.keys, c.heads, ms[20], ms[0]);
    }

    double num = 0, den = 0;
    int bad = 0;
    std::vector<double> s(c.keys), y(c.dim);
    for (int h = 0; ok && !timing && h < c.heads; ++h) {
        const size_t kv = size_t(h / c.ratio) * c.keys * c.dim;
        for (int i = 0; i < c.queries; ++i) {
            const float* a = &q[(size_t(h) * c.queries + i) * c.dim];
            double top = -1e300, total = 0;
            for (int j = 0; j < c.keys; ++j) {
                const float* b = &k[kv + size_t(j) * c.dim];
                s[j]           = 0;
                for (int d = 0; d < c.dim; ++d) s[j] += double(a[d]) * b[d];
                s[j] = s[j] * scale + (c.mask ? mask[(size_t(h % mask_heads) * c.queries + i) * c.keys + j] : 0.f);
                top  = std::max(top, s[j]);
            }
            std::fill(y.begin(), y.end(), 0.0);
            for (int j = 0; j < c.keys; ++j) {
                const double w = std::exp(s[j] - top);
                total += w;
                for (int d = 0; d < c.dim; ++d) y[d] += w * v[kv + size_t(j) * c.dim + d];
            }
            const float* g = &got[(size_t(i) * c.heads + h) * c.dim];
            for (int d = 0; d < c.dim; ++d) {
                const double e = 128 * y[d] / total;
                bad += !std::isfinite(g[d]);
                num += (g[d] - e) * (g[d] - e);
                den += e * e;
            }
        }
    }
    const double error = ok && !timing ? std::sqrt(num / den) : 0;
    ok                 = ok && !bad && error < 5e-3;
    if (!timing) std::printf("RESULT dim=%d queries=%d keys=%d heads=%d ratio=%d mask=%d error=%.3e nonfinite=%d %s\n", c.dim, c.queries, c.keys,
                c.heads, c.ratio, c.mask, error, bad, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_backend_buffer_free(buffer);
    ggml_free(in);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char** argv) {
    const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    bool cm1 = false;
    sd_set_log_callback([](sd_log_level_t, const char* text, void* used) {
        std::fputs(text, stdout);
        *static_cast<bool*>(used) |= std::strstr(text, "CM1 attention Wave32") != nullptr;
    }, &cm1);
    ggml_backend_load_all();
    bool ok = true, found = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("Vulkan", 0) != 0) continue;
        std::printf("device %s\n", ggml_backend_dev_description(dev));
        auto gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) continue;
        cm1 = false;
        sd_ggml_register_extensions(gpu);
        const bool counts = cm1, before = ok;
        found |= counts;
        std::printf("RESULT auto=%s\n", sd_probe_flash_attention(gpu, 4) ? "on" : "off");
        if (timing) {
            for (int dim : {64, 128})
                for (int heads : {4, 10, 24})
                    for (int tokens : {512, 768, 1024, 1536, 2048, 4096}) ok &= run(gpu, {dim, tokens, tokens, heads, 1, 0}, true);
            ggml_backend_free(gpu);
            continue;
        }
        for (int dim : {40, 64, 128, 160, 320})
            for (int m : {0, 1, 2})
                ok &= run(gpu, {dim, 600, 1301, 6, 1, m});
        for (int dim : {64, 128})
            for (int m : {0, 2}) {
                ok &= run(gpu, {dim, 1300, 577, 15, 3, m});
                ok &= run(gpu, {dim, 512, 512, 7, 1, m});
                ok &= run(gpu, {dim, 511, 600, 4, 1, m});
            }
        // More than one pass with the default workspace: 9 heads of 4 MB (2 passes), then grouped heads.
        ok &= run(gpu, {128, 520, 16390, 9, 1, 0});
        ok &= run(gpu, {128, 520, 16390, 18, 2, 1});
        if (!counts) {
            std::printf("RESULT device uses ggml's kernel, not counted\n");
            ok = before;
        }
        ggml_backend_free(gpu);
    }
    std::printf("RESULT all %s\n", !found ? "no device uses the CM1 kernel" : ok ? "PASS" : "FAIL");
    return !found ? 3 : ok ? 0 : 1;
}
