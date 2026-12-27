// The kernels for video decoders on AMD cards (src/core/vulkan/video_vae.cpp) against double precision, next to the path
// without them. Exit code 0: every case that should takes its kernel, the error is at most 1.2 times that of the path
// without it, and no other device or runner takes one. SD_VULKAN_VIDEO_VAE=0 must make an AMD card fail.
// "--time" adds layers of real decoders. On every machine the arithmetic of the convolution kernel (its own constants, FP16
// where the kernel has FP16) is checked on the shapes of real decoders, without a graphics card.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using vec4 = float;  // the shaders work on four channels at once
#include "core/vulkan/shaders/wino_points.glsl"

struct Case {
    const char* name;
    int64_t w, h, d, ic, oc;
    int kd, pad;
    bool takes;  // whether an AMD card should take the kernel
};

static const Case cases[] = {
    {"padded", 64, 48, 6, 64, 128, 3, 1, true},
    {"odd-size", 61, 47, 5, 96, 96, 3, 1, true},
    {"no-padding", 66, 50, 6, 128, 256, 3, 0, true},
    {"few-outputs", 64, 48, 4, 256, 12, 3, 1, true},
    {"three-outputs", 63, 50, 4, 96, 3, 3, 1, false},
    {"one-frame", 80, 44, 1, 256, 128, 1, 1, true},
    {"frames-alone", 48, 32, 4, 128, 256, 1, 1, true},
    {"small", 16, 16, 4, 64, 64, 3, 1, false},
    {"odd-inputs", 64, 48, 4, 48, 64, 3, 1, false},
};
// Wan 2.2 5B and LTX-2.5 at 1280x704, in pieces of the clip.
static const Case layers[] = {
    {"wan-512-256", 640, 352, 4, 512, 256, 3, 1, true},
    {"wan-256", 640, 352, 4, 256, 256, 3, 1, true},
    {"wan-256-12", 640, 352, 4, 256, 12, 3, 1, true},
    {"wan-1024-512", 320, 176, 4, 1024, 512, 3, 1, true},
    {"wan-512", 320, 176, 4, 512, 512, 3, 1, true},
    {"wan-1024-large", 160, 88, 6, 1024, 1024, 3, 1, true},
    {"wan-1024-mid", 80, 44, 4, 1024, 1024, 3, 1, true},
    {"wan-1024-small", 80, 44, 3, 1024, 1024, 3, 1, true},
    {"wan-up-512", 640, 352, 2, 512, 512, 1, 1, true},
    {"wan-up-1024", 320, 176, 4, 1024, 1024, 1, 1, true},
    {"ltx-1024-4096", 40, 22, 18, 1024, 4096, 3, 1, true},
    {"ltx-512", 160, 88, 18, 512, 512, 3, 1, true},
    {"ltx-256", 160, 88, 34, 256, 256, 3, 1, true},
    {"ltx-128", 320, 176, 34, 128, 128, 3, 1, true},
};

static std::vector<float> some;
static float input(const Case& c, int64_t i) {  // every channel has its own level, like activations
    const int64_t channel = i / (c.w * c.h * c.d);
    return 1.5f * some[channel * 31 % some.size()] + 0.5f * some[(i * 7 + i / 1048573) & (some.size() - 1)];
}
static ggml_fp16_t weight(const Case& c, int64_t i) {
    return ggml_fp32_to_fp16(some[(i * 5 + i / 1048571) & (some.size() - 1)] / std::sqrt(9.f * c.kd * c.ic));
}

struct Result {
    std::vector<float> values;
    double ms = 0;
    bool took = false;
    size_t memory = 0;
};

static Result run(ggml_backend_t backend, const Case& c, bool winograd, int repeats) {
    Result r;
    auto ctx = ggml_init({4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    auto x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.w, c.h, c.d, c.ic);
    auto w   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, c.kd, c.ic * c.oc);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_free(ctx);
        return r;
    }
    std::vector<float> data(ggml_nelements(x));
    for (size_t i = 0; i < data.size(); ++i) data[i] = input(c, i);
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    std::vector<ggml_fp16_t> half(ggml_nelements(w));
    for (size_t i = 0; i < half.size(); ++i) half[i] = weight(c, i);
    ggml_backend_tensor_set(w, half.data(), 0, ggml_nbytes(w));

    GGMLRunnerContext runner;
    runner.backend           = backend;
    runner.ggml_ctx          = ctx;
    runner.video_vae_kernels = winograd;
    ggml_tensor* out         = nullptr;
    if (c.d > 2) {  // the first and the last frame as tensors of their own, as the decoders pass them
        auto part = [&](int64_t from, int64_t frames) { return ggml_ext_slice(&runner, x, 2, from, from + frames); };
        out       = ggml_ext_vae_conv_3d(&runner, part(1, c.d - 2), w, nullptr, part(0, 1), part(c.d - 1, 1), c.pad, c.pad);
    }
    if (out == nullptr) {
        out = ggml_ext_conv_3d(&runner, x, w, nullptr, c.ic, 1, 1, 1, c.pad, c.pad, 0, 1, 1, 1);
    }
    r.took     = out->op == GGML_OP_CUSTOM;
    auto graph = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (ggml_gallocr_alloc_graph(alloc, graph)) {
        r.memory = ggml_gallocr_get_buffer_size(alloc, 0);
        bool ok  = true;
        r.ms     = 1e30;
        for (int i = 0; ok && i < repeats; ++i) {
            const auto start = std::chrono::steady_clock::now();
            ok               = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            r.ms             = std::min(r.ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        if (ok) {
            r.values.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, r.values.data(), 0, ggml_nbytes(out));
        }
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

// Relative error of 4,000 outputs, the last row, column, frame and channel among them.
static double error(const Case& c, const std::vector<float>& values) {
    const int64_t ow = c.w + 2 * c.pad - 2, oh = c.h + 2 * c.pad - 2, od = c.d - c.kd + 1;
    if (int64_t(values.size()) != ow * oh * od * c.oc) {
        return 1;
    }
    std::mt19937 rng(5);
    double num = 0, den = 0;
    for (int n = 0; n < 4000; ++n) {
        const int64_t x = n % 8 == 0 ? ow - 1 : rng() % ow, y = n % 8 == 1 ? oh - 1 : rng() % oh, t = rng() % od, o = n % 8 == 2 ? c.oc - 1 : rng() % c.oc;
        double sum = 0;
        for (int64_t i = 0; i < c.ic; ++i)
            for (int64_t k = 0; k < 9 * c.kd; ++k) {
                const int64_t px = x + k % 3 - c.pad, py = y + k / 3 % 3 - c.pad, pt = t + k / 9;
                if (px >= 0 && py >= 0 && px < c.w && py < c.h)
                    sum += double(input(c, ((i * c.d + pt) * c.h + py) * c.w + px)) * ggml_fp16_to_fp32(weight(c, (o * c.ic + i) * 9 * c.kd + k));
            }
        const double e = values[((o * od + t) * oh + y) * ow + x] - sum;
        num += e * e;
        den += sum * sum;
    }
    return std::isfinite(num) ? std::sqrt(num / den) : 1;
}

// Channel norm and channels to space: the kernel against ggml's operations, which are exact enough.
static bool check_layer(ggml_backend_t backend, bool amd, bool norm, int64_t w, int64_t h, int64_t d, int64_t ic, int64_t oc, int time, int space, int skip, int repeats) {
    std::vector<float> values[2];
    double ms[2] = {};
    bool took    = false;
    for (bool kernels : {false, true}) {
        auto ctx   = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        auto x     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, d, ic);
        auto extra = norm ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ic) : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w * space, h * space, d * time - skip, oc);
        auto buf   = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buf == nullptr) {
            ggml_free(ctx);
            return false;
        }
        for (auto t : {x, extra}) {
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) data[i] = some[(i * 7 + i / 1048573) & (some.size() - 1)];
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        GGMLRunnerContext runner;
        runner.backend           = backend;
        runner.ggml_ctx          = ctx;
        runner.video_vae_kernels = kernels;
        auto out                 = norm ? ggml_ext_vae_channel_norm(&runner, x, extra, 1e-6f, true) : ggml_ext_vae_shuffle(&runner, x, extra, oc, time, space, skip);
        if (kernels) took = out != nullptr;
        if (out == nullptr && norm) {
            out = ggml_rms_norm(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0)), 1e-6f);
            out = ggml_silu(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul(ctx, out, extra), 3, 0, 1, 2)));
        } else if (out == nullptr) {  // as DupUp3D in wan_vae.hpp
            auto joined = x;
            for (int64_t i = 1; i < oc * time * space * space / ic; ++i) joined = ggml_concat(ctx, joined, x, 2);
            out = ggml_reshape_4d(ctx, joined, w, h * d, space, space * time * oc);
            out = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 1, 2, 0, 3)), space * w, h * d, space, time * oc);
            out = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3)), space * w * space * h, d, time, oc);
            out = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3)), space * w, space * h, time * d, oc);
            out = ggml_add(ctx, ggml_ext_slice(&runner, out, 2, skip, out->ne[2]), extra);
        }
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ms[kernels] = 1e30;
        if (ggml_gallocr_alloc_graph(alloc, graph)) {
            for (int i = 0; i < repeats; ++i) {
                const auto start = std::chrono::steady_clock::now();
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
                ms[kernels] = std::min(ms[kernels], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            }
            values[kernels].resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, values[kernels].data(), 0, ggml_nbytes(out));
        }
        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    double worst = values[0].size() == values[1].size() && !values[0].empty() ? 0 : 1;
    for (size_t i = 0; worst < 1 && i < values[0].size(); ++i) worst = std::max(worst, double(std::fabs(values[0][i] - values[1][i])) / (1e-3 + std::fabs(values[0][i])));
    const bool good = took == amd && worst <= (norm ? 1e-4 : 0);
    std::printf("RESULT %s %dx%dx%dx%d %s ms %.2f -> %.2f worst difference %.2e %s\n", norm ? "norm" : "shuffle", int(w), int(h), int(d), int(ic), took ? "kernel" : "as before", ms[0], ms[1], worst, good ? "PASS" : "FAIL");
    std::fflush(stdout);
    return good;
}

static float half(double v) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(v)));
}

// The kernel's arithmetic on the processor, for a few windows of 4x4 pixels, next to a plain sum in FP16 as ggml's
// matrix product has it. scale: size of the inputs, to see whether large activations leave the range of FP16.
static bool check_arithmetic(const Case& c, float scale) {
    const int64_t ow = c.w + 2 * c.pad - 2, oh = c.h + 2 * c.pad - 2, od = c.d - c.kd + 1, depth = c.kd * c.ic;
    std::mt19937 rng(11);
    double plain = 0, kernel = 0, exact = 0, largest_out = 0, largest_product = 0;
    for (int n = 0; n < 12; ++n) {
        const int64_t tx = n == 0 ? (ow - 1) / 4 : rng() % (ow / 4), ty = n == 0 ? (oh - 1) / 4 : rng() % (oh / 4), t = rng() % od, o = rng() % c.oc;
        std::vector<float> x(36 * depth), w(9 * depth);
        for (int64_t k = 0; k < depth; ++k) {
            const int64_t i = k % c.ic, f = k / c.ic;
            for (int p = 0; p < 36; ++p) {
                const int64_t px = tx * 4 + p % 6 - c.pad, py = ty * 4 + p / 6 - c.pad;
                x[k * 36 + p] = px >= 0 && py >= 0 && px < c.w && py < c.h ? scale * input(c, ((i * c.d + t + f) * c.h + py) * c.w + px) : 0.f;
            }
            for (int p = 0; p < 9; ++p) w[k * 9 + p] = ggml_fp16_to_fp32(weight(c, ((o * c.ic + i) * c.kd + f) * 9 + p));
        }
        float m[6][6] = {};
        for (int64_t k = 0; k < depth; ++k) {
            float d[6][6], g[3][3], h[6][3], u[6][6];
            for (int p = 0; p < 36; ++p) d[p / 6][p % 6] = x[k * 36 + p];
            for (int p = 0; p < 9; ++p) g[p / 3][p % 3] = w[k * 9 + p];
            for (auto& r : d) WINO_INPUT(r[0], r[1], r[2], r[3], r[4], r[5])
            for (int j = 0; j < 6; ++j) WINO_INPUT(d[0][j], d[1][j], d[2][j], d[3][j], d[4][j], d[5][j])
            for (int j = 0; j < 3; ++j) WINO_KERNEL(g[0][j], g[1][j], g[2][j], h[0][j], h[1][j], h[2][j], h[3][j], h[4][j], h[5][j])
            for (int i = 0; i < 6; ++i) WINO_KERNEL(h[i][0], h[i][1], h[i][2], u[i][0], u[i][1], u[i][2], u[i][3], u[i][4], u[i][5])
            for (int p = 0; p < 36; ++p) {
                float& sum = m[p / 6][p % 6];
                sum        = half(double(sum) + double(half(d[p / 6][p % 6])) * half(u[p / 6][p % 6]));
                largest_product = std::max(largest_product, double(std::fabs(sum)));
            }
        }
        for (auto& r : m) WINO_OUTPUT(r[0], r[1], r[2], r[3], r[4], r[5])
        for (int j = 0; j < 4; ++j) WINO_OUTPUT(m[0][j], m[1][j], m[2][j], m[3][j], m[4][j], m[5][j])
        for (int p = 0; p < 16; ++p) {
            if (tx * 4 + p % 4 >= ow || ty * 4 + p / 4 >= oh) continue;
            double sum = 0;
            float sum16 = 0;
            for (int64_t k = 0; k < depth; ++k)
                for (int q = 0; q < 9; ++q) {
                    const float a = x[k * 36 + (p / 4 + q / 3) * 6 + p % 4 + q % 3], b = w[k * 9 + q];
                    sum += double(a) * b;
                    sum16 = half(double(sum16) + double(half(a)) * b);
                }
            exact += sum * sum;
            plain += (sum16 - sum) * (sum16 - sum);
            kernel += (m[p / 4][p % 4] - sum) * (m[p / 4][p % 4] - sum);
            largest_out = std::max(largest_out, std::fabs(sum));
        }
    }
    const double e0 = std::sqrt(plain / exact), e1 = std::sqrt(kernel / exact);
    const bool good = std::isfinite(e1) && (!std::isfinite(e0) || e1 <= 1.2 * e0);  // the plain sum leaves the range first
    std::printf("RESULT arithmetic %s inputs x%.0f error plain FP16 %.2e, kernel %.2e; largest output %.0f, largest product %.0f %s\n", c.name, scale, e0, e1, largest_out, largest_product, good ? "PASS" : "FAIL");
    std::fflush(stdout);
    return good;
}

int main(int argc, char** argv) {
    const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    some.resize(1 << 20);
    for (auto& v : some) v = normal(rng);
    bool ok = true;
    for (const auto& c : layers)
        for (float scale : {1.f, 1000.f, 10000.f}) ok &= check_arithmetic(c, scale);
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev     = ggml_backend_dev_get(i);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend || (!sd_backend_is(backend, "Vulkan") && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU)) {
            continue;
        }
        sd_ggml_register_extensions(backend);
        const bool amd = sd_backend_is(backend, "Vulkan") && std::strstr(ggml_backend_dev_description(dev), "8060S") != nullptr;
        std::printf("device %s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        auto check = [&](const Case& c, int repeats) {
            const auto before = run(backend, c, false, repeats);
            const auto after  = run(backend, c, true, repeats);
            const double e0 = error(c, before.values), e1 = error(c, after.values);
            const bool good = !before.took && after.took == (amd && c.takes) && e1 <= 1.2 * e0 && e0 < 0.1;
            std::printf("RESULT %s %s ms %.2f -> %.2f error %.2e -> %.2e memory %.0f -> %.0f MiB %s\n", c.name, after.took ? "winograd" : "as before",
                        before.ms, after.ms, e0, e1, before.memory / 1048576., after.memory / 1048576., good ? "PASS" : "FAIL");
            std::fflush(stdout);
            ok &= good;
        };
        for (const auto& c : cases) check(c, 2);
        ok &= check_layer(backend, amd, true, 33, 21, 3, 96, 0, 1, 1, 0, 2);
        ok &= check_layer(backend, amd, false, 33, 21, 3, 64, 64, 1, 2, 0, 2);
        ok &= check_layer(backend, amd, false, 16, 24, 2, 64, 32, 2, 2, 1, 2);
        ok &= check_layer(backend, amd, false, 20, 12, 3, 128, 16, 2, 2, 1, 2);
        if (timing && sd_backend_is(backend, "Vulkan")) {
            ok &= check_layer(backend, amd, true, 640, 352, 2, 256, 0, 1, 1, 0, 4);
            ok &= check_layer(backend, amd, true, 640, 352, 2, 512, 0, 1, 1, 0, 4);
            ok &= check_layer(backend, amd, true, 160, 88, 2, 1024, 0, 1, 1, 0, 4);
            ok &= check_layer(backend, amd, false, 320, 176, 2, 1024, 512, 1, 2, 0, 4);
            for (const auto& c : layers) check(c, 4);
        }
        ggml_backend_free(backend);
    }
    return ok ? 0 : 1;
}
