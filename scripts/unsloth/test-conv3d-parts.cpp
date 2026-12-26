// 3D convolutions cut into parts of a few frames on Vulkan (SD_VULKAN_CONV3D_GFLOP) against the uncut ones.
// Exit code 0: Vulkan cuts and gives the same values, every other backend never cuts. "--time" adds layers of a real
// decoder on Vulkan: the longest step, uncut and cut.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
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

struct Case {
    const char* name;
    int64_t w, h, d, ic, oc;
    int kw, kd, s, sd, pad;
};

static const Case cases[] = {
    {"causal", 34, 26, 7, 48, 40, 3, 3, 1, 1, 0},
    {"padded", 32, 25, 6, 48, 32, 3, 3, 1, 1, 1},
    {"one-output-frame", 32, 24, 3, 64, 64, 3, 3, 1, 1, 1},
    {"stride", 33, 33, 9, 32, 48, 3, 3, 2, 2, 0},
    {"time-only", 24, 20, 6, 64, 128, 1, 3, 1, 1, 0},
    {"shortcut", 24, 20, 4, 128, 64, 1, 1, 1, 1, 0},
};
// LTX-2.5 at 1280x704, a quarter of the frames.
static const Case layers[] = {
    {"ltx-512", 160, 88, 17, 512, 512, 3, 3, 1, 1, 1},
    {"ltx-128", 320, 176, 32, 128, 128, 3, 3, 1, 1, 1},
};

static void most_work(const char* value) {
#ifdef _WIN32
    _putenv_s("SD_VULKAN_CONV3D_GFLOP", value ? value : "");
#else
    value ? setenv("SD_VULKAN_CONV3D_GFLOP", value, 1) : unsetenv("SD_VULKAN_CONV3D_GFLOP");
#endif
}

static std::vector<float> run(ggml_backend_t backend, const Case& c, bool direct, int repeats, int* parts, double* ms) {
    auto ctx = ggml_init({4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    auto x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.w, c.h, c.d, c.ic);
    auto w   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.kw, c.kw, c.kd, c.ic * c.oc);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> values;
    if (buf == nullptr) {
        ggml_free(ctx);
        return values;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> some(1 << 20), data(ggml_nelements(x));
    for (auto& v : some) v = normal(rng);
    for (size_t i = 0; i < data.size(); ++i) data[i] = some[(i * 7 + i / 1048573) & (some.size() - 1)];
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    std::vector<ggml_fp16_t> half(ggml_nelements(w));
    for (size_t i = 0; i < half.size(); ++i) half[i] = ggml_fp32_to_fp16(some[(i * 5 + i / 1048571) & (some.size() - 1)]);
    ggml_backend_tensor_set(w, half.data(), 0, ggml_nbytes(w));

    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    auto out        = ggml_ext_conv_3d(&runner, x, w, nullptr, c.ic, c.s, c.s, c.sd, c.pad, c.pad, 0, 1, 1, 1, false, direct);
    auto graph      = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(graph, out);
    *parts = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto op = ggml_graph_node(graph, i)->op;
        *parts += op == GGML_OP_CONV_3D || op == GGML_OP_IM2COL_3D;
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (ggml_gallocr_alloc_graph(alloc, graph)) {
        bool ok = true;
        *ms     = 1e30;
        for (int i = 0; ok && i < repeats; ++i) {
            const auto start = std::chrono::steady_clock::now();
            ok               = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            *ms              = std::min(*ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        if (ok) {
            values.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        }
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return values;
}

static double difference(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        den += double(a[i]) * a[i];
    }
    return std::sqrt(num / den);
}

int main(int argc, char** argv) {
    const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
    ggml_backend_load_all();
    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev          = ggml_backend_dev_get(i);
        auto backend      = ggml_backend_dev_init(dev, nullptr);
        const bool vulkan = backend && sd_backend_is(backend, "Vulkan");
        if (!backend || (!vulkan && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU)) {
            continue;
        }
        std::printf("device %s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        for (const auto& c : cases) {
            for (bool direct : {false, true}) {
                int whole_parts = 0, parts = 0;
                double whole_ms = 0, ms = 0;
                most_work("0");
                const auto whole = run(backend, c, direct, 3, &whole_parts, &whole_ms);
                most_work("0.000001");  // one output frame per part
                const auto cut    = run(backend, c, direct, 3, &parts, &ms);
                const auto frames = (c.d - c.kd) / c.sd + 1;
                const double e    = whole.empty() || whole.size() != cut.size() ? 1 : difference(whole, cut);
                const bool good   = whole_parts == 1 && parts == (vulkan ? frames : 1) && e < 1e-6;
                std::printf("RESULT %s %s parts=%d difference=%.2e ms whole=%.2f cut=%.2f %s\n", c.name, direct ? "direct" : "im2col", parts, e, whole_ms, ms, good ? "PASS" : "FAIL");
                ok &= good;
            }
        }
        for (const auto& c : layers) {
            for (bool direct : {false, true}) {
                if (!timing || !vulkan) break;
                int parts = 0;
                double whole_ms = 0, ms = 0;
                most_work("0");
                const auto whole = run(backend, c, direct, 3, &parts, &whole_ms);
                most_work(nullptr);
                const auto cut = run(backend, c, direct, 3, &parts, &ms);
                const double e = whole.empty() || whole.size() != cut.size() ? 1 : difference(whole, cut);
                std::printf("RESULT %s %s parts=%d difference=%.2e ms whole=%.1f cut=%.1f longest step=%.1f\n", c.name, direct ? "direct" : "im2col", parts, e, whole_ms, ms, ms / std::max(1, parts));
            }
        }
        most_work(nullptr);
        ggml_backend_free(backend);
    }
    return ok ? 0 : 1;
}
