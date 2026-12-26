// ggml-patches/0094: 3x3 CONV_2D on the CPU through the Winograd kernel, against a float64 convolution.
// GGML_CPU_CONV_WINOGRAD=0 (or no patch) must fail: the patch GEMM rounds the activations to F16.
//   test-winograd-conv [CPU backend library]                 the check, on the linked or the given CPU backend
//   test-winograd-conv [CPU backend library] bench THREADS   milliseconds per convolution
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Case { int ic, oc, w, h, px, py, n, threads; bool f16; };

struct Conv {
    ggml_context *        ctx;
    ggml_tensor *         k, * s, * d;
    ggml_cgraph *         g;
    ggml_backend_buffer_t buf;
    Conv(ggml_backend_t be, const Case & c) {
        ctx = ggml_init({ 1 << 20, nullptr, true });
        k   = ggml_new_tensor_4d(ctx, c.f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, 3, 3, c.ic, c.oc);
        s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.w, c.h, c.ic, c.n);
        d   = ggml_conv_2d_direct(ctx, k, s, 1, 1, c.px, c.py, 1, 1);
        g   = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, d);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        auto set = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(be)), "ggml_backend_set_n_threads");
        set(be, c.threads);
    }
    ~Conv() { ggml_backend_buffer_free(buf); ggml_free(ctx); }
};

static bool check(ggml_backend_t be, const Case & c, std::mt19937 & rng) {
    Conv t(be, c);
    std::normal_distribution<float> nd;
    std::vector<float> kf(ggml_nelements(t.k));
    for (float & x : kf) { x = 0.05f * nd(rng); }
    if (c.f16) {
        ggml_fp32_to_fp16_row(kf.data(), (ggml_fp16_t *) t.k->data, kf.size());
        ggml_fp16_to_fp32_row((ggml_fp16_t *) t.k->data, kf.data(), kf.size());
    } else {
        memcpy(t.k->data, kf.data(), kf.size() * sizeof(float));
    }
    float * sf = (float *) t.s->data;
    for (int64_t i = 0; i < ggml_nelements(t.s); ++i) { sf[i] = nd(rng); }
    if (ggml_backend_graph_compute(be, t.g) != GGML_STATUS_SUCCESS) { return false; }
    const float * df = (const float *) t.d->data;
    double err = 0, ref = 0;
    const size_t step = c.ic * c.oc > 100000 ? 31 : 1;  // every 31st pixel of the wide one: the float64 loop is slow
    size_t i = 0;
    for (int b = 0; b < c.n; ++b) for (int o = 0; o < c.oc; ++o) for (int y = 0; y < t.d->ne[1]; ++y) for (int x = 0; x < t.d->ne[0]; ++x, ++i) {
        if (i % step) { continue; }
        double z = 0;
        for (int ch = 0; ch < c.ic; ++ch) for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
            const int sy = y + ky - c.py, sx = x + kx - c.px;
            if (sy < 0 || sx < 0 || sy >= c.h || sx >= c.w) { continue; }
            z += (double) sf[(((size_t) b * c.ic + ch) * c.h + sy) * c.w + sx] * kf[((size_t) o * c.ic + ch) * 9 + ky * 3 + kx];
        }
        err += (df[i] - z) * (df[i] - z);
        ref += z * z;
    }
    const double rel = std::sqrt(err / ref);
    const bool ok = rel < 2e-5;  // F16 activations: about 2e-4
    printf("%-4s ic %3d oc %3d %3dx%-3d pad %d,%d n %d threads %d %s: relative error %.2e\n", ok ? "ok" : "FAIL", c.ic, c.oc, c.w, c.h,
           c.px, c.py, c.n, c.threads, c.f16 ? "F16" : "F32", rel);
    return ok;
}

static void bench(ggml_backend_t be, int threads) {
    // decoders, small decoder / upscaler, UNets and ControlNet
    for (const auto & s : std::vector<std::vector<int>>{
             { 128, 128, 512 }, { 256, 256, 256 }, { 512, 512, 64 }, { 512, 512, 128 }, { 512, 512, 256 }, { 1152, 1152, 32 }, { 1152, 1152, 64 }, { 64, 64, 512 },
             { 64, 32, 256 }, { 320, 320, 64 }, { 640, 640, 64 }, { 640, 640, 32 }, { 1280, 1280, 32 }, { 1920, 640, 32 }, { 16, 512, 64 } }) {
        Conv t(be, { s[0], s[1], s[2], s[2], 1, 1, 1, threads, true });
        ggml_fp16_t * k = (ggml_fp16_t *) t.k->data;
        for (int64_t i = 0; i < ggml_nelements(t.k); ++i) { k[i] = ggml_fp32_to_fp16(0.01f * (i % 7)); }
        for (int64_t i = 0; i < ggml_nelements(t.s); ++i) { ((float *) t.s->data)[i] = 0.1f * (i % 11); }
        std::vector<double> ms;
        double all = 0;
        while (ms.size() < 3 || (all < 400 && ms.size() < 50)) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_graph_compute(be, t.g);
            ms.push_back((ggml_time_us() - t0) / 1e3);
            all += ms.back();
        }
        std::sort(ms.begin(), ms.end());
        printf("BENCH %d threads %4d -> %4d %3dx%-3d best %9.2f median %9.2f ms\n", threads, s[0], s[1], s[2], s[2], ms[0], ms[ms.size() / 2]);
        fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    ggml_time_init();
    const bool timing = argc > 2 && !strcmp(argv[argc - 2], "bench");
    if (argc > (timing ? 3 : 1) && !ggml_backend_load(argv[1])) { return 2; }
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) { return 2; }
    if (timing) {
        bench(be, atoi(argv[argc - 1]));
        return 0;
    }
    std::mt19937 rng(7);
    int bad = 0;
    for (const Case & c : std::vector<Case>{
             { 32, 32, 64, 64, 1, 1, 1, 1, true }, { 16, 128, 65, 67, 1, 1, 1, 4, true }, { 130, 70, 81, 55, 1, 1, 1, 3, true },
             { 300, 17, 66, 66, 0, 0, 1, 2, true }, { 8, 16, 200, 9, 0, 1, 3, 3, true }, { 48, 64, 57, 43, 2, 1, 2, 4, true },
             { 700, 1200, 65, 64, 1, 1, 1, 3, true },  // wider than one transformed kernel block
             { 64, 96, 65, 65, 1, 1, 1, 5, false },
             { 16, 3, 70, 70, 1, 1, 1, 2, false }, { 32, 32, 33, 32, 1, 1, 1, 4, false } }) {  // the last two keep the patch GEMM
        bad += !check(be, c, rng);
    }
    ggml_backend_free(be);
    return bad != 0;
}
