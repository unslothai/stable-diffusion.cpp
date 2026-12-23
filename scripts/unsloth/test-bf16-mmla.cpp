// BF16 weights x F32 activations on an aarch64 CPU with BFMMLA (ggml-patches/0089): the kernel is used, and its error
// against a double precision product stays at the level of the F32 kernel it replaces. --time prints its speed.
// Link it against a ggml built with -DGGML_LLAMAFILE=ON, as the release is: without it mode 0 is ggml's one-row BF16
// loop, not the tinyBLAS kernel that ships.
//   GGML_CPU_ARM_BF16_MMLA=0 / 1 / 2: tinyBLAS / activations rounded to BF16 / activations split in two (default)
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_WIN32)
extern "C" int64_t ggml_cpu_bf16_mmla_count(void);
#else
extern "C" int64_t ggml_cpu_bf16_mmla_count(void) __attribute__((weak));
#endif

static bool cpu_has_bf16() {
#if defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) >> 14) & 1;
#elif defined(__APPLE__) && defined(__aarch64__)
    int    v = 0;
    size_t n = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &n, nullptr, 0) == 0 && v != 0;
#elif defined(_WIN32) && defined(_M_ARM64)
    return IsProcessorFeaturePresent(68) != 0;  // PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE
#else
    return false;
#endif
}

static int64_t used() {
    return &ggml_cpu_bf16_mmla_count != nullptr ? ggml_cpu_bf16_mmla_count() : -1;
}

struct result {
    double rms, worst, seconds;
};

static result run(int64_t k, int64_t n0, int64_t n1, int threads, int repeat, bool check) {
    std::mt19937 rng(1234 + (unsigned) (k*31 + n0*7 + n1));
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<ggml_bf16_t> a(k*n0);
    std::vector<float>       b(k*n1), row(k);
    for (int64_t i = 0; i < n0; ++i) {
        for (auto & v : row) { v = 0.02f*gauss(rng); }
        ggml_fp32_to_bf16_row(row.data(), a.data() + i*k, k);
    }
    for (auto & v : b) { v = gauss(rng); }
    for (int64_t j = 0; j < n1; ++j) { b[j*k + (j*7) % k] *= 300.0f; }  // text encoders carry a few huge activations

    ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_tensor *    ta  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, n0);
    ggml_tensor *    tb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n1);
    ggml_tensor *    tc  = ggml_mul_mat(ctx, ta, tb);
    ggml_backend_t   be  = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, threads);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(ta, a.data(), 0, ggml_nbytes(ta));
    ggml_backend_tensor_set(tb, b.data(), 0, ggml_nbytes(tb));
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, tc);
    result r = { 0, 0, 1e30 };
    for (int i = 0; i < repeat; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, g);
        r.seconds = std::min(r.seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    if (check) {
        std::vector<float> c(n0*n1);
        ggml_backend_tensor_get(tc, c.data(), 0, ggml_nbytes(tc));
        std::vector<double> aa(k);
        double sum = 0;
        for (int64_t i = 0; i < n0; ++i) {
            double na = 0;
            for (int64_t x = 0; x < k; ++x) { aa[x] = ggml_bf16_to_fp32(a[i*k + x]); na += aa[x]*aa[x]; }
            for (int64_t j = 0; j < n1; ++j) {
                double ref = 0, nb = 0;
                for (int64_t x = 0; x < k; ++x) { ref += aa[x]*b[j*k + x]; nb += (double) b[j*k + x]*b[j*k + x]; }
                const double e = std::fabs(c[j*n0 + i] - ref)/std::sqrt(na*nb);  // relative to |a| |b|
                sum += e*e;
                r.worst = std::isfinite(e) ? std::max(r.worst, e) : 1e30;
            }
        }
        r.rms = std::sqrt(sum/(n0*n1));
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return r;
}

int main(int argc, char ** argv) {
    const bool   has = cpu_has_bf16();
    const char * env = getenv("GGML_CPU_ARM_BF16_MMLA");
#if defined(__APPLE__)
    const int mode = env ? atoi(env) : 0;  // off on Macs unless the variable is set
#else
    const int mode = env ? atoi(env) : 2;
#endif
    if (argc > 1 && !strcmp(argv[1], "--time")) {
        const int threads = argc > 2 ? atoi(argv[2]) : 4;
        const int64_t shapes[][3] = { { 2560, 9728, 512 }, { 9728, 2560, 512 }, { 2560, 4096, 512 }, { 2560, 9728, 32 } };
        for (const auto & s : shapes) {
            const result r = run(s[0], s[1], s[2], threads, 7, false);
            printf("mode %d threads %d  %5d x %5d x %4d  %8.2f ms  %7.1f GMAC/s\n", mode, threads, (int) s[0], (int) s[1],
                   (int) s[2], r.seconds*1e3, s[0]*(double) s[1]*s[2]/r.seconds*1e-9);
        }
        return 0;
    }
    // Largest error of one output, relative to |a| |b|: the two-part split (2^-17 per value), or BF16 activations. Those
    // are also what mode 0 and CPUs without BF16 use for the shapes tinyBLAS does not take.
    const double limit = has && mode == 2 ? 8e-6 : 4e-3;
    int bad = 0;
    double rms = 0, worst = 0;
    for (int64_t k : { 32, 37, 510, 512, 515, 2560 }) {
        for (int64_t n0 : { 8, 9, 77, 200 }) {
            for (int64_t n1 : { 4, 8, 13, 70 }) {
                const int     threads = 1 + (int) ((k + n0 + n1) % 3);
                const int64_t before  = used();
                const result  r       = run(k, n0, n1, threads, 1, true);
                rms   = std::max(rms, r.rms);
                worst = std::max(worst, r.worst);
                const bool want = has && mode != 0;
                const bool ran  = used() > before;
                if (r.worst > limit || ran != want) {
                    ++bad;
                    if (bad <= 5) {
                        printf("FAIL k %d rows %d x %d: error %.2e (limit %.0e), BFMMLA kernel %s\n", (int) k, (int) n0,
                               (int) n1, r.worst, limit, ran ? "ran" : used() < 0 ? "missing" : "not used");
                    }
                }
            }
        }
    }
    printf("mode %d, CPU %s BF16: largest rms error %.2e, worst %.2e, %d of 96 cases failed\n", mode, has ? "has" : "has no",
           rms, worst, bad);
    return bad != 0;
}
