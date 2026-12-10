// Standalone check of the CPU custom-op vector kernels against the scalar loops
// they replace (bytewise), plus a single-thread timing mode:
//   g++ -std=c++17 -O3 -ffp-contract=off -I src scripts/cpu_simd_test.cpp src/core/cpu/simd.cpp && ./a.out [--bench]
// (-ffp-contract=off matches the CMake build of these files; Clang also gets it from a pragma.)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/cpu/simd.h"

using sd_cpu::simd::TileGrid;

static int failures = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL %s:%d %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                             \
            std::fprintf(stderr, "\n");                                    \
            failures++;                                                    \
        }                                                                  \
    } while (0)

static std::mt19937 rng(1234);
static int nan_payload_diffs = 0;

// Bytewise float comparison. Lanes where both sides are NaN but the payloads differ are
// counted separately (which NaN operand propagates is not fixed by the scalar code either:
// a compiler may commute the operands of a multiply), every other difference is a failure.
static bool same_floats(const float* a, const float* b, size_t n, const char* what) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x == y)
            continue;
        if (std::isnan(a[i]) && std::isnan(b[i])) {
            nan_payload_diffs++;
            continue;
        }
        if (ok)
            std::fprintf(stderr, "%s: index %zu expected %08x got %08x\n", what, i, x, y);
        ok = false;
    }
    return ok;
}

// Scalar loops copied from the pre-vector sources.
static void modulate_reference(float* out, const float* x, const float* scale, bool sb, const float* shift, bool hb, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float value      = x[i];
        volatile float product = value * scale[sb ? 0 : i];
        volatile float scaled  = value + product;
        out[i]                 = shift ? scaled + shift[hb ? 0 : i] : scaled;
    }
}

static uint32_t i8_reference(const int8_t* a, const int8_t* w, int64_t k) {
    uint32_t sum = 0;
    for (int64_t i = 0; i < k; ++i)
        sum += uint32_t(int32_t(a[i]) * int32_t(w[i]));
    return sum;
}

static float w4a8_reference(const float* weights, const int8_t* x, int64_t k) {
    float sum = 0.f;
    for (int64_t i = 0; i < k; ++i)
        sum += weights[i] * float(x[i]);
    return sum;
}

static float special_float() {
    static const float values[] = {0.f, -0.f, 1.f, -1.f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                   std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min(), -1e-40f, 3.4e38f, -3.4e38f, 1e-30f};
    return values[rng() % (sizeof(values) / sizeof(values[0]))];
}

static float random_float(bool specials) {
    if (specials && rng() % 8 == 0)
        return special_float();
    std::uniform_real_distribution<float> dist(-4.f, 4.f);
    return dist(rng);
}

static void test_modulate() {
    const int64_t widths[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 129, 3072, 3840};
    for (int64_t n : widths)
        for (int specials = 0; specials < 2; ++specials)
            for (int sb = 0; sb < 2; ++sb)
                for (int shift_mode = 0; shift_mode < 3; ++shift_mode) {
                    std::vector<float> x(n), scale(n), shift(n), a(n + 1, 7.f), b(n + 1, 7.f);
                    for (int64_t i = 0; i < n; ++i) {
                        x[i]     = random_float(specials);
                        scale[i] = random_float(specials);
                        shift[i] = random_float(specials);
                    }
                    const float* sh = shift_mode ? shift.data() : nullptr;
                    const bool hb   = shift_mode == 2;
                    modulate_reference(a.data(), x.data(), scale.data(), sb, sh, hb, n);
                    sd_cpu::simd::modulate_row(b.data(), x.data(), scale.data(), sb, sh, hb, n);
                    CHECK(same_floats(a.data(), b.data(), n + 1, "modulate"), "modulate n=%lld sb=%d shift=%d specials=%d",
                          (long long)n, sb, shift_mode, specials);
                }
}

static void fill_i8(std::vector<int8_t>& v, bool extremes) {
    for (auto& value : v) {
        const uint32_t r = rng();
        value            = extremes && r % 4 == 0 ? (r % 8 < 4 ? int8_t(-128) : int8_t(127)) : int8_t(r >> 8);
    }
}

static void test_i8() {
    const int64_t ks[]   = {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 255, 256, 1000, 3072};
    const int64_t dims[] = {1, 2, 3, 4, 5, 7, 9};
    for (int64_t k : ks)
        for (int64_t rows : dims)
            for (int64_t cols : dims)
                for (int extremes = 0; extremes < 2; ++extremes) {
                    const int64_t lda = k + 3, ldw = k + 5, lds = cols + 2;
                    std::vector<int8_t> a(rows * lda), w(cols * ldw);
                    fill_i8(a, extremes);
                    fill_i8(w, extremes);
                    std::vector<uint32_t> sums(rows * lds, 0xdeadbeefu);
                    sd_cpu::simd::i8_dot_block(a.data(), lda, rows, w.data(), ldw, cols, k, sums.data(), lds);
                    for (int64_t r = 0; r < rows; ++r)
                        for (int64_t c = 0; c < lds; ++c) {
                            const uint32_t expected = c < cols ? i8_reference(&a[r * lda], &w[c * ldw], k) : 0xdeadbeefu;
                            CHECK(sums[r * lds + c] == expected, "i8 k=%lld rows=%lld cols=%lld r=%lld c=%lld", (long long)k, (long long)rows,
                                  (long long)cols, (long long)r, (long long)c);
                        }
                }
    // All -128: every product is 16384, so sums overflow int16 pair limits and wrap int32 for large k.
    const int64_t k = 1 << 18;
    std::vector<int8_t> a(k, int8_t(-128)), w(k, int8_t(-128));
    uint32_t sum = 0;
    sd_cpu::simd::i8_dot_block(a.data(), k, 1, w.data(), k, 1, k, &sum, 1);
    CHECK(sum == i8_reference(a.data(), w.data(), k), "i8 wraparound");
}

static void test_w4a8() {
    if (!sd_cpu::simd::has_w4a8_panel()) {
        std::printf("w4a8 panel: no vector path in this build (scalar loop kept)\n");
        return;
    }
    const int64_t ks[] = {16, 32, 48, 256, 3072};
    for (int64_t k : ks)
        for (int64_t rows : {1, 2, 3, 4, 5, 9, 64})
            for (int specials = 0; specials < 2; ++specials) {
                std::vector<float> weights(8 * k), panel(8 * k);
                for (int64_t c = 0; c < 8; ++c)
                    for (int64_t i = 0; i < k; ++i)
                        panel[i * 8 + c] = weights[c * k + i] = random_float(specials);
                const int64_t ldx = k + 1;
                std::vector<int8_t> x(rows * ldx);
                fill_i8(x, true);
                std::vector<float> sums(rows * 8);
                sd_cpu::simd::w4a8_dot_panel(panel.data(), x.data(), ldx, rows, k, sums.data(), 8);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < 8; ++c) {
                        const float expected = w4a8_reference(&weights[c * k], &x[r * ldx], k);
                        CHECK(same_floats(&expected, &sums[r * 8 + c], 1, "w4a8"), "w4a8 k=%lld rows=%lld r=%lld c=%lld",
                              (long long)k, (long long)rows, (long long)r, (long long)c);
                    }
            }
}

static void test_grid() {
    for (int64_t rows : {1, 7, 32, 33, 4096})
        for (int64_t n : {1, 2, 3, 63, 64, 65, 3072})
            for (int64_t k : {16, 3072, 12288, 1 << 20})
                for (int64_t align : {2, 8})
                    for (int nth : {1, 3, 8, 48}) {
                        const TileGrid grid(rows, n, k, 32, nth, align);
                        std::vector<int> seen(rows * n, 0);
                        for (int ith = 0; ith < nth; ++ith) {
                            int64_t begin, end;
                            grid.range(ith, nth, &begin, &end);
                            for (int64_t t = begin; t < end; ++t) {
                                int64_t r0, rr, c0, cc;
                                grid.tile(t, &r0, &rr, &c0, &cc);
                                CHECK(grid.col_block <= 64 && grid.col_block % align == 0, "col_block %lld", (long long)grid.col_block);
                                for (int64_t r = r0; r < r0 + rr; ++r)
                                    for (int64_t c = c0; c < c0 + cc; ++c)
                                        seen[r * n + c]++;
                            }
                        }
                        bool once = true;
                        for (int v : seen)
                            once &= v == 1;
                        CHECK(once, "grid rows=%lld n=%lld k=%lld nth=%d", (long long)rows, (long long)n, (long long)k, nth);
                    }
}

template <class F>
static double seconds(F fn, int repeat) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
        fn();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeat;
}

static void bench() {
    // One linear: 256 activation rows x 3072 in x 3072 out, one thread.
    const int64_t rows = 256, k = 3072, n = 3072;
    std::vector<int8_t> a(rows * k), w(n * k);
    fill_i8(a, false);
    fill_i8(w, false);
    std::vector<uint32_t> ref(rows * n), got(rows * n);
    const double scalar = seconds([&] {
        for (int64_t index = 0; index < rows * n; ++index)
            ref[index] = i8_reference(&a[(index / n) * k], &w[(index % n) * k], k);
    }, 1);
    const TileGrid grid(rows, n, k, 32, 1);
    const double vec = seconds([&] {
        uint32_t sums[32 * 64];
        for (int64_t t = 0; t < grid.tiles; ++t) {
            int64_t r0, rr, c0, cc;
            grid.tile(t, &r0, &rr, &c0, &cc);
            sd_cpu::simd::i8_dot_block(&a[r0 * k], k, rr, &w[c0 * k], k, cc, k, sums, cc);
            for (int64_t r = 0; r < rr; ++r)
                std::memcpy(&got[(r0 + r) * n + c0], &sums[r * cc], cc * sizeof(uint32_t));
        }
    }, 3);
    CHECK(ref == got, "bench i8 mismatch");
    std::printf("bench i8 linear %lldx%lldx%lld: scalar %.3f s, %s %.4f s, %.1fx\n", (long long)rows, (long long)k, (long long)n, scalar,
                sd_cpu::simd::isa_name(), vec, scalar / vec);
    if (sd_cpu::simd::has_w4a8_panel()) {
        // W4A8: 64 rows x 3072 in x 64 out, float weights already dequantized in both arms.
        const int64_t wr = 64, wn = 64;
        std::vector<float> weights(wn * k), panel(wn * k), r1(wr * wn), r2(wr * wn);
        for (auto& v : weights)
            v = random_float(false);
        for (int64_t c = 0; c < wn; ++c)
            for (int64_t i = 0; i < k; ++i)
                panel[(c / 8) * k * 8 + i * 8 + c % 8] = weights[c * k + i];
        const double ws = seconds([&] { for (int64_t r = 0; r < wr; ++r) for (int64_t c = 0; c < wn; ++c) r1[r * wn + c] = w4a8_reference(&weights[c * k], &a[r * k], k); }, 3);
        const double wv = seconds([&] {
            float sums[64 * 8];
            for (int64_t p = 0; p < wn; p += 8) {
                sd_cpu::simd::w4a8_dot_panel(&panel[p * k], a.data(), k, wr, k, sums, 8);
                for (int64_t r = 0; r < wr; ++r)
                    std::memcpy(&r2[r * wn + p], &sums[r * 8], 8 * sizeof(float));
            }
        }, 3);
        CHECK(std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) == 0, "bench w4a8 mismatch");
        std::printf("bench w4a8 dot %lldx%lldx%lld: scalar %.4f s, %s %.5f s, %.1fx\n", (long long)wr, (long long)k, (long long)wn, ws,
                    sd_cpu::simd::isa_name(), wv, ws / wv);
    }
    const int64_t width = 3072, mrows = 4096;
    std::vector<float> x(mrows * width), scale(width), shift(width), o1(mrows * width), o2(mrows * width);
    for (auto& v : x)
        v = random_float(false);
    for (int64_t i = 0; i < width; ++i) {
        scale[i] = random_float(false);
        shift[i] = random_float(false);
    }
    const double ms = seconds([&] { for (int64_t r = 0; r < mrows; ++r) modulate_reference(&o1[r * width], &x[r * width], scale.data(), false, shift.data(), false, width); }, 3);
    const double mv = seconds([&] { for (int64_t r = 0; r < mrows; ++r) sd_cpu::simd::modulate_row(&o2[r * width], &x[r * width], scale.data(), false, shift.data(), false, width); }, 3);
    CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0, "bench modulate mismatch");
    std::printf("bench modulate row kernel %lldx%lld: volatile scalar %.4f s, %s %.4f s, %.1fx (the old op also paid 12 integer modulos per element)\n",
                (long long)mrows, (long long)width, ms, sd_cpu::simd::isa_name(), mv, ms / mv);
}

int main(int argc, char** argv) {
    std::printf("isa: %s\n", sd_cpu::simd::isa_name());
    test_modulate();
    test_i8();
    test_w4a8();
    test_grid();
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        bench();
    if (nan_payload_diffs)
        std::printf("NaN payload differences (both sides NaN, not counted as failures): %d\n", nan_payload_diffs);
    if (failures) {
        std::printf("FAILED: %d\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
