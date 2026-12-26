// 3D convolutions that run as 2D convolutions with the frames as channels (SD_CONV3D_AS_2D), against double precision.
// The limit is the larger of two errors that are already there: the 3D kernel's and that of 16-bit input. Both times 1.2.
// Exit code 0: every device passed. "--time" adds milliseconds for a decoder layer with this off and on (Metal only: the
// layers are cut down to a few seconds of the old kernel).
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
    int64_t w, h, d, ic, oc;  // d counts the frames that the causal padding adds
    int kw, kd, s, sd, pad;
    int time_pad = 0;  // zero frames on both ends
};

static const Case cases[] = {
    {"causal", 34, 26, 7, 48, 40, 3, 3, 1, 1, 0},
    {"padded", 32, 25, 6, 48, 32, 3, 3, 1, 1, 1},
    {"one-output-frame", 32, 24, 3, 64, 64, 3, 3, 1, 1, 1},
    {"stride", 33, 33, 9, 32, 48, 3, 3, 2, 2, 0},
    {"time-only", 24, 20, 6, 64, 128, 1, 3, 1, 1, 0},
    {"shortcut", 24, 20, 4, 128, 64, 1, 1, 1, 1, 0},
    {"winograd-size", 98, 82, 6, 32, 32, 3, 3, 1, 1, 0},
    {"padded-in-time", 30, 16, 7, 64, 64, 3, 3, 1, 1, 1, 1},
    {"one-frame-padded-in-time", 30, 16, 1, 64, 64, 3, 3, 1, 1, 1, 1},
};
// LTX-2.5 at 512x320 with 25 frames: one layer of each of the two widest stages, and one of its latent upscaler.
static const Case layers[] = {
    {"ltx-512", 64, 40, 15, 512, 512, 3, 3, 1, 1, 1},
    {"ltx-128", 128, 80, 27, 128, 128, 3, 3, 1, 1, 1},
    {"upscaler-1024", 40, 22, 6, 1024, 1024, 3, 3, 1, 1, 1, 1},
};

static void as_2d(const char* value) {
#ifdef _WIN32
    _putenv_s("SD_CONV3D_AS_2D", value ? value : "");
#else
    value ? setenv("SD_CONV3D_AS_2D", value, 1) : unsetenv("SD_CONV3D_AS_2D");
#endif
}

struct Result {
    bool ok = false;
    int conv2d = 0, conv3d = 0;
    double ms = 0;
    std::vector<float> values;
};

static Result run(ggml_backend_t backend, ggml_backend_t cpu, const Case& c, bool f32, const std::vector<float>& x, const std::vector<float>& w, int repeats, bool decoder = true) {
    Result r;
    auto ctx = ggml_init({512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false), nullptr, true});
    auto tx  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.w, c.h, c.d, c.ic);
    auto tw  = ggml_new_tensor_4d(ctx, f32 ? GGML_TYPE_F32 : GGML_TYPE_F16, c.kw, c.kw, c.kd, c.ic * c.oc);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) return r;
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    std::vector<ggml_fp16_t> half(w.size());
    ggml_fp32_to_fp16_row(w.data(), half.data(), w.size());
    ggml_backend_tensor_set(tw, f32 ? (const void*)w.data() : half.data(), 0, ggml_nbytes(tw));
    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    runner.conv3d_as_2d = decoder;
    auto out = ggml_ext_conv_3d(&runner, tx, tw, nullptr, c.ic, c.s, c.s, c.sd, c.pad, c.pad, c.time_pad, 1, 1, 1, false, false);
    ggml_set_output(out);
    auto graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        r.conv2d += ggml_graph_node(graph, i)->op == GGML_OP_CONV_2D;
        r.conv3d += ggml_graph_node(graph, i)->op == GGML_OP_CONV_3D;
    }
    ggml_backend_t backends[] = {backend, cpu};
    auto sched                = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2, 512, false, true);
    r.ok                      = ggml_backend_sched_alloc_graph(sched, graph);
    r.ms                      = 1e30;
    for (int i = 0; r.ok && i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        r.ok             = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_sched_synchronize(sched);
        r.ms = std::min(r.ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    if (r.ok) {
        r.values.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, r.values.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static void inputs(const Case& c, std::vector<float>& x, std::vector<float>& w) {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    x.resize(c.w * c.h * c.d * c.ic);
    w.resize(c.kw * c.kw * c.kd * c.ic * c.oc);
    for (auto& v : x) v = normal(rng);
    const float scale = 1.f / std::sqrt(float(c.kw * c.kw * c.kd * c.ic));
    for (auto& v : w) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale * normal(rng)));
}

// Relative error of got. rounded: the error that exact arithmetic makes when only the input is rounded to 16 bits, which
// is what the matrix kernels do.
static double error(const Case& c, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& got, double* rounded = nullptr) {
    const int64_t OW = (c.w + 2 * c.pad - c.kw) / c.s + 1, OH = (c.h + 2 * c.pad - c.kw) / c.s + 1, OD = (c.d + 2 * c.time_pad - c.kd) / c.sd + 1;
    if ((int64_t)got.size() != OW * OH * OD * c.oc) return 1e9;
    double num = 0, den = 0, half = 0;
    for (int64_t i = 0; i < (int64_t)got.size(); i += 13) {
        const int64_t ow = i % OW, oh = i / OW % OH, od = i / (OW * OH) % OD, oc = i / (OW * OH * OD);
        double sum = 0, sum16 = 0;
        for (int64_t ic = 0; ic < c.ic; ++ic)
            for (int64_t z = 0; z < c.kd; ++z)
                for (int64_t y = 0; y < c.kw; ++y)
                    for (int64_t v = 0; v < c.kw; ++v) {
                        const int64_t iw = ow * c.s + v - c.pad, ih = oh * c.s + y - c.pad, id = od * c.sd + z - c.time_pad;
                        if (iw < 0 || ih < 0 || id < 0 || iw >= c.w || ih >= c.h || id >= c.d) continue;
                        const float value = x[((ic * c.d + id) * c.h + ih) * c.w + iw], weight = w[(((oc * c.ic + ic) * c.kd + z) * c.kw + y) * c.kw + v];
                        sum += double(value) * weight;
                        sum16 += double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(value))) * weight;
                    }
        num += (got[i] - sum) * (got[i] - sum);
        half += (sum16 - sum) * (sum16 - sum);
        den += sum * sum;
    }
    if (rounded) *rounded = std::sqrt(half / den);
    return std::sqrt(num / den);
}

int main(int argc, char** argv) {
    const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    bool ok  = true;
    std::vector<float> x, w;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev         = ggml_backend_dev_get(i);
        const bool metal = std::string(ggml_backend_dev_name(dev)).rfind("MTL", 0) == 0;
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!metal && !is_cpu) continue;
        auto backend = is_cpu ? cpu : ggml_backend_dev_init(dev, nullptr);
        if (!backend) continue;
        std::printf("device %s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        for (const auto& c : cases) {
            inputs(c, x, w);
            for (bool f32 : {false, true}) {
                as_2d("0");
                const auto before = run(backend, cpu, c, f32, x, w, 3);
                as_2d(metal ? nullptr : "1");
                const auto after = run(backend, cpu, c, f32, x, w, 3);
                as_2d(nullptr);
                // Without the switch only a video decoder on Metal takes the new path.
                const auto plain = run(backend, cpu, c, f32, x, w, 0);
                const auto other = run(backend, cpu, c, f32, x, w, 0, false);
                double e16       = 0;
                const double e0 = before.ok ? error(c, x, w, before.values, &e16) : -1, e1 = after.ok ? error(c, x, w, after.values) : -1;
                const bool good = before.ok && after.ok && after.conv2d > 0 && after.conv3d == 0 && (plain.conv2d > 0) == metal && other.conv2d == 0 && e1 < 1.2 * std::max(e0, e16);
                std::printf("RESULT %s %s conv2d=%d conv3d=%d error 3d=%.2e 2d=%.2e 16-bit-input=%.2e ms 3d=%.2f 2d=%.2f %s\n", c.name, f32 ? "f32" : "f16", after.conv2d, after.conv3d, e0, e1, e16,
                            before.ms, after.ms, good ? "PASS" : "FAIL");
                ok &= good;
            }
        }
        for (const auto& c : layers) {
            if (!timing) break;
            inputs(c, x, w);
            as_2d(metal ? nullptr : "1");
            const auto after = run(backend, cpu, c, false, x, w, 5);
            as_2d("0");
            const auto before = run(backend, cpu, c, false, x, w, 1);
            as_2d(nullptr);
            const double tflop = 2.0 * after.values.size() * c.ic * c.kw * c.kw * c.kd / 1e12;
            std::printf("TIME %s tflop=%.2f ms 3d=%.1f 2d=%.1f tflops 3d=%.3f 2d=%.3f %s\n", c.name, tflop, before.ms, after.ms, tflop / before.ms * 1e3, tflop / after.ms * 1e3, after.ok && before.ok ? "" : "FAIL");
        }
        if (!is_cpu) ggml_backend_free(backend);
    }
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
