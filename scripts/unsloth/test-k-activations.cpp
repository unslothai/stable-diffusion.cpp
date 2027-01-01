// Q4_K / Q5_K / Q6_K weights on an x86 processor (ggml-patches/0099): the activations are rounded per 32 values, so a
// product is as near to the exact one as that rounding allows. Channels of very different size, as in a picture model, and even ones.
// Control: GGML_CPU_KQ32=0 (rounding per 256 values) must fail.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" int64_t ggml_cpu_kq32_count(void);

typedef std::vector<float> Vec;

static double distance(const Vec & got, const std::vector<double> & want) {
    double e = 0, s = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        e += (got[i] - want[i]) * (got[i] - want[i]);
        s += want[i] * want[i];
    }
    return std::sqrt(e / s);
}

static std::vector<double> product(const Vec & w, const Vec & x, int64_t k, int64_t m, int64_t n) {
    std::vector<double> r(m * n);
    for (int64_t j = 0; j < n; ++j) for (int64_t i = 0; i < m; ++i) {
        double s = 0;
        for (int64_t e = 0; e < k; ++e) s += (double) w[i*k + e] * x[j*k + e];
        r[j*m + i] = s;
    }
    return r;
}

static Vec run(ggml_backend_t cpu, ggml_type t, const std::vector<char> & packed, const Vec & x, int64_t k, int64_t m, int64_t n, int64_t batch) {
    ggml_context * ctx = ggml_init({ 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * a = ggml_new_tensor_2d(ctx, t, k, m), * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, batch);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(a, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
    ggml_backend_graph_compute(cpu, g);
    Vec got(m * n * batch);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return got;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    std::mt19937 rng(1);
    std::normal_distribution<float> N(0, 1);
    struct { int64_t k, m, n, batch; bool even; } shapes[] = { { 256, 16, 72, 1 }, { 2560, 48, 77, 1 }, { 3840, 80, 100, 1 }, { 1024, 32, 36, 2 }, { 1024, 32, 5, 1 }, { 1024, 50, 72, 1 },
        { 2560, 48, 77, 1, true }, { 3840, 128, 100, 1, true } };
    int failed = 0;
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) for (auto s : shapes) {
        const int64_t rows = s.n * s.batch;
        Vec w(s.k * s.m), x(s.k * rows), c(s.k), x32(x.size());
        for (float & f : w) f = N(rng) / std::sqrt((float) s.k);
        for (float & f : c) f = s.even ? 1.0f : std::exp(N(rng));
        for (size_t i = 0; i < x.size(); ++i) x[i] = c[i % s.k] * N(rng);
        for (size_t b = 0; b < x.size(); b += 32) {  // the yardstick: 8 bits per 32 values
            float top = 0;
            for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(x[b + i]));
            for (int i = 0; i < 32; ++i) x32[b + i] = std::nearbyint(x[b + i] / top * 127) * top / 127;
        }
        std::vector<char> packed(ggml_row_size(t, s.k) * s.m);
        ggml_quantize_chunk(t, w.data(), packed.data(), 0, s.m, s.k, nullptr);
        ggml_get_type_traits(t)->to_float(packed.data(), w.data(), w.size());
        const auto want = product(w, x, s.k, s.m, rows);
        const auto r32  = product(w, x32, s.k, s.m, rows);

        const int64_t before = ggml_cpu_kq32_count();
        const Vec got = run(cpu, t, packed, x, s.k, s.m, s.n, s.batch);
        const double e = distance(got, want), e32 = distance(Vec(r32.begin(), r32.end()), want);
        const bool other = rows < 32 || s.m % 16 != 0;  // few activation rows, odd weight rows: the kernels they had
        const bool ok = other ? e < 4 * e32 : e < 1.05 * e32 && ggml_cpu_kq32_count() > before;
        std::printf("%s %s %5lld x %3lld x %3lld x %lld%s: error %.2e, rounding per 32 values %.2e\n", ok ? "ok    " : "FAILED", ggml_type_name(t),
                    (long long) s.k, (long long) s.m, (long long) s.n, (long long) s.batch, s.even ? " even" : "", e, e32);
        failed += !ok;
    }
    // the largest codes on both sides: no sum may overflow
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) for (float sign : { 1.0f, -1.0f }) {
        const int64_t k = 512, m = 16, n = 72;
        Vec w(k * m), x(k * n, sign);
        for (int64_t i = 0; i < k * m; ++i) w[i] = i % 32 == 0 ? -0.01f : 1.0f;
        std::vector<char> packed(ggml_row_size(t, k) * m);
        ggml_quantize_chunk(t, w.data(), packed.data(), 0, m, k, nullptr);
        ggml_get_type_traits(t)->to_float(packed.data(), w.data(), w.size());
        const double e = distance(run(cpu, t, packed, x, k, m, n, 1), product(w, x, k, m, n));
        std::printf("%s %s largest codes: error %.2e\n", e < 1e-3 ? "ok    " : "FAILED", ggml_type_name(t), e);
        failed += !(e < 1e-3);
    }
    ggml_backend_free(cpu);
    return failed != 0;
}
