#include "core/cpu/simd.h"

// Vector multiply and add must stay separate instructions to match the scalar
// rounding. Clang honours this pragma; GCC builds get -ffp-contract=off from
// CMakeLists.txt (GCC may otherwise fuse even intrinsic mul + add); MSVC does
// not contract unless /fp:contract is given.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define SD_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && defined(__clang__)
// clang-cl before 19 declares AVX / AVX2 intrinsics in <immintrin.h> only when the
// whole translation unit targets them; the target attributes below need them anyway.
#include <avxintrin.h>
#include <avx2intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define SD_TARGET_AVX2
#define SD_TARGET_AVX
#else
#include <cpuid.h>
#define SD_TARGET_AVX2 __attribute__((target("avx2")))
#define SD_TARGET_AVX __attribute__((target("avx")))
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SD_SIMD_NEON 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

namespace sd_cpu::simd {
    namespace {
        // ---- scalar references (the loops the vector code must match) ----

        void modulate_scalar(float* out, const float* x, const float* scale, bool scale_broadcast,
                             const float* shift, bool shift_broadcast, int64_t begin, int64_t n) {
            for (int64_t i = begin; i < n; ++i) {
                const float value      = x[i];
                volatile float product = value * scale[scale_broadcast ? 0 : i];
                volatile float scaled  = value + product;
                out[i]                 = shift ? scaled + shift[shift_broadcast ? 0 : i] : scaled;
            }
        }

        uint32_t i8_dot_tail(const int8_t* a, const int8_t* w, int64_t begin, int64_t k) {
            uint32_t sum = 0;
            for (int64_t i = begin; i < k; ++i) {
                sum += uint32_t(int32_t(a[i]) * int32_t(w[i]));
            }
            return sum;
        }

        void i8_dot_block_scalar(const int8_t* a, int64_t lda, int64_t rows, const int8_t* w, int64_t ldw, int64_t cols,
                                 int64_t k, uint32_t* sums, int64_t lds) {
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    sums[r * lds + c] = i8_dot_tail(a + r * lda, w + c * ldw, 0, k);
                }
            }
        }

#if defined(SD_SIMD_X86)
        bool cpu_has_avx2() {
            unsigned regs[4] = {};
            auto cpuid       = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER) && !defined(__clang__)
                int info[4];
                __cpuidex(info, int(leaf), int(sub));
                for (int i = 0; i < 4; ++i)
                    regs[i] = unsigned(info[i]);
#else
                __cpuid_count(leaf, sub, regs[0], regs[1], regs[2], regs[3]);
#endif
            };
            cpuid(0, 0);
            if (regs[0] < 7) {
                return false;
            }
            cpuid(1, 0);
            const bool osxsave = (regs[2] & (1u << 27)) != 0;
            const bool avx     = (regs[2] & (1u << 28)) != 0;
            if (!osxsave || !avx) {
                return false;
            }
#if defined(_MSC_VER) && !defined(__clang__)
            const unsigned long long xcr0 = _xgetbv(0);
#else
            unsigned xcr0_lo, xcr0_hi;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            const unsigned long long xcr0 = (static_cast<unsigned long long>(xcr0_hi) << 32) | xcr0_lo;
#endif
            if ((xcr0 & 6) != 6) {
                return false;
            }
            cpuid(7, 0);
            return (regs[1] & (1u << 5)) != 0;
        }

        // ---- SSE2 (x86-64 baseline) ----

        void modulate_sse2(float* out, const float* x, const float* scale, bool scale_broadcast,
                           const float* shift, bool shift_broadcast, int64_t n) {
            const int64_t end  = n - n % 4;
            const __m128 sb    = _mm_set1_ps(scale[0]);
            const __m128 hb    = shift ? _mm_set1_ps(shift[0]) : _mm_setzero_ps();
            for (int64_t i = 0; i < end; i += 4) {
                const __m128 v = _mm_loadu_ps(x + i);
                const __m128 s = scale_broadcast ? sb : _mm_loadu_ps(scale + i);
                __m128 y       = _mm_add_ps(v, _mm_mul_ps(v, s));
                if (shift) {
                    y = _mm_add_ps(y, shift_broadcast ? hb : _mm_loadu_ps(shift + i));
                }
                _mm_storeu_ps(out + i, y);
            }
            modulate_scalar(out, x, scale, scale_broadcast, shift, shift_broadcast, end, n);
        }

        inline __m128i sse2_widen8(const int8_t* p) {
            const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8);
        }

        inline uint32_t sse2_hsum(__m128i v) {
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
            return uint32_t(_mm_cvtsi128_si32(v));
        }

        template <int R, int C>
        void i8_tile_sse2(const int8_t* a, int64_t lda, const int8_t* w, int64_t ldw, int64_t k, uint32_t* sums, int64_t lds) {
            __m128i acc[R][C];
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c)
                    acc[r][c] = _mm_setzero_si128();
            int64_t i = 0;
            for (; i + 8 <= k; i += 8) {
                __m128i av[R];
                for (int r = 0; r < R; ++r)
                    av[r] = sse2_widen8(a + r * lda + i);
                for (int c = 0; c < C; ++c) {
                    const __m128i wv = sse2_widen8(w + c * ldw + i);
                    for (int r = 0; r < R; ++r)
                        acc[r][c] = _mm_add_epi32(acc[r][c], _mm_madd_epi16(av[r], wv));
                }
            }
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c)
                    sums[r * lds + c] = sse2_hsum(acc[r][c]) + i8_dot_tail(a + r * lda, w + c * ldw, i, k);
        }

        // ---- AVX2 ----

        SD_TARGET_AVX2 inline __m256i avx2_widen16(const int8_t* p) {
            return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        }

        SD_TARGET_AVX2 inline uint32_t avx2_hsum(__m256i v) {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return uint32_t(_mm_cvtsi128_si32(s));
        }

        template <int R, int C>
        SD_TARGET_AVX2 void i8_tile_avx2(const int8_t* a, int64_t lda, const int8_t* w, int64_t ldw, int64_t k, uint32_t* sums, int64_t lds) {
            __m256i acc[R][C];
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c)
                    acc[r][c] = _mm256_setzero_si256();
            int64_t i = 0;
            for (; i + 16 <= k; i += 16) {
                __m256i av[R];
                for (int r = 0; r < R; ++r)
                    av[r] = avx2_widen16(a + r * lda + i);
                for (int c = 0; c < C; ++c) {
                    const __m256i wv = avx2_widen16(w + c * ldw + i);
                    for (int r = 0; r < R; ++r)
                        acc[r][c] = _mm256_add_epi32(acc[r][c], _mm256_madd_epi16(av[r], wv));
                }
            }
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c)
                    sums[r * lds + c] = avx2_hsum(acc[r][c]) + i8_dot_tail(a + r * lda, w + c * ldw, i, k);
        }

        SD_TARGET_AVX void modulate_avx(float* out, const float* x, const float* scale, bool scale_broadcast,
                                        const float* shift, bool shift_broadcast, int64_t n) {
            const int64_t end = n - n % 8;
            const __m256 sb   = _mm256_set1_ps(scale[0]);
            const __m256 hb   = shift ? _mm256_set1_ps(shift[0]) : _mm256_setzero_ps();
            for (int64_t i = 0; i < end; i += 8) {
                const __m256 v = _mm256_loadu_ps(x + i);
                const __m256 s = scale_broadcast ? sb : _mm256_loadu_ps(scale + i);
                __m256 y       = _mm256_add_ps(v, _mm256_mul_ps(v, s));
                if (shift) {
                    y = _mm256_add_ps(y, shift_broadcast ? hb : _mm256_loadu_ps(shift + i));
                }
                _mm256_storeu_ps(out + i, y);
            }
            modulate_scalar(out, x, scale, scale_broadcast, shift, shift_broadcast, end, n);
        }

        // Four independent rows keep four add chains in flight; each lane adds the
        // products in the scalar order, with a separate multiply and add.
        template <int R>
        SD_TARGET_AVX2 void w4a8_rows_avx2(const float* panel, const int8_t* x, int64_t ldx, int64_t k, float* sums, int64_t lds) {
            __m256 acc[R];
            for (int r = 0; r < R; ++r)
                acc[r] = _mm256_setzero_ps();
            for (int64_t i = 0; i < k; ++i) {
                const __m256 wv = _mm256_loadu_ps(panel + i * 8);
                for (int r = 0; r < R; ++r)
                    acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(wv, _mm256_set1_ps(float(x[r * ldx + i]))));
            }
            for (int r = 0; r < R; ++r)
                _mm256_storeu_ps(sums + r * lds, acc[r]);
        }

        SD_TARGET_AVX2 void w4a8_panel_avx2(const float* panel, const int8_t* x, int64_t ldx, int64_t rows, int64_t k, float* sums, int64_t lds) {
            int64_t r = 0;
            for (; r + 4 <= rows; r += 4)
                w4a8_rows_avx2<4>(panel, x + r * ldx, ldx, k, sums + r * lds, lds);
            for (; r < rows; ++r)
                w4a8_rows_avx2<1>(panel, x + r * ldx, ldx, k, sums + r * lds, lds);
        }
#endif

#if defined(SD_SIMD_NEON)
        void modulate_neon(float* out, const float* x, const float* scale, bool scale_broadcast,
                           const float* shift, bool shift_broadcast, int64_t n) {
            const int64_t end    = n - n % 4;
            const float32x4_t sb = vdupq_n_f32(scale[0]);
            const float32x4_t hb = vdupq_n_f32(shift ? shift[0] : 0.0f);
            for (int64_t i = 0; i < end; i += 4) {
                const float32x4_t v = vld1q_f32(x + i);
                const float32x4_t s = scale_broadcast ? sb : vld1q_f32(scale + i);
                float32x4_t y       = vaddq_f32(v, vmulq_f32(v, s));
                if (shift) {
                    y = vaddq_f32(y, shift_broadcast ? hb : vld1q_f32(shift + i));
                }
                vst1q_f32(out + i, y);
            }
            modulate_scalar(out, x, scale, scale_broadcast, shift, shift_broadcast, end, n);
        }

        template <int R, int C>
        void i8_tile_neon(const int8_t* a, int64_t lda, const int8_t* w, int64_t ldw, int64_t k, uint32_t* sums, int64_t lds) {
            int32x4_t acc[R][C];
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c)
                    acc[r][c] = vdupq_n_s32(0);
            int64_t i = 0;
            for (; i + 16 <= k; i += 16) {
                int8x16_t av[R];
                for (int r = 0; r < R; ++r)
                    av[r] = vld1q_s8(a + r * lda + i);
                for (int c = 0; c < C; ++c) {
                    const int8x16_t wv = vld1q_s8(w + c * ldw + i);
                    for (int r = 0; r < R; ++r) {
                        // int8 * int8 fits int16 exactly (|p| <= 16384); pairs widen to int32.
                        acc[r][c] = vpadalq_s16(acc[r][c], vmull_s8(vget_low_s8(av[r]), vget_low_s8(wv)));
                        acc[r][c] = vpadalq_s16(acc[r][c], vmull_high_s8(av[r], wv));
                    }
                }
            }
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) {
                    const uint32x4_t u = vreinterpretq_u32_s32(acc[r][c]);
                    const uint32_t s   = vgetq_lane_u32(u, 0) + vgetq_lane_u32(u, 1) + vgetq_lane_u32(u, 2) + vgetq_lane_u32(u, 3);
                    sums[r * lds + c]  = s + i8_dot_tail(a + r * lda, w + c * ldw, i, k);
                }
        }
#endif

        using tile_fn = void (*)(const int8_t*, int64_t, const int8_t*, int64_t, int64_t, uint32_t*, int64_t);

        // tiles[R - 1][C - 1] for R in 1..4, C in 1..2.
        struct Kernels {
            const char* name = "scalar";
            void (*modulate)(float*, const float*, const float*, bool, const float*, bool, int64_t) = nullptr;
            tile_fn tiles[4][2] = {};
            void (*w4a8)(const float*, const int8_t*, int64_t, int64_t, int64_t, float*, int64_t) = nullptr;
        };

#define SD_SIMD_FILL_TILES(k, fn)        \
    (k).tiles[0][0] = fn<1, 1>;          \
    (k).tiles[0][1] = fn<1, 2>;          \
    (k).tiles[1][0] = fn<2, 1>;          \
    (k).tiles[1][1] = fn<2, 2>;          \
    (k).tiles[2][0] = fn<3, 1>;          \
    (k).tiles[2][1] = fn<3, 2>;          \
    (k).tiles[3][0] = fn<4, 1>;          \
    (k).tiles[3][1] = fn<4, 2>

        // SD_CPU_SIMD=scalar | sse2 caps the ISA (tests and A/B runs); unset picks the best.
        Kernels pick() {
            Kernels k;
            const char* cap    = std::getenv("SD_CPU_SIMD");
            const bool scalar  = cap && std::strcmp(cap, "scalar") == 0;
            const bool no_avx2 = cap && std::strcmp(cap, "sse2") == 0;
            if (scalar) {
                return k;
            }
            (void)no_avx2;
#if defined(SD_SIMD_X86)
            if (!no_avx2 && cpu_has_avx2()) {
                k.name     = "avx2";
                k.modulate = modulate_avx;
                SD_SIMD_FILL_TILES(k, i8_tile_avx2);
#if !defined(__FMA__)
                // Without FMA in the build's ISA the scalar W4A8 loop cannot be
                // contracted, so this kernel's separate multiply + add match it.
                // FMA builds keep that loop (it is the unchanged base code).
                k.w4a8 = w4a8_panel_avx2;
#endif
            } else {
                k.name     = "sse2";
                k.modulate = modulate_sse2;
                SD_SIMD_FILL_TILES(k, i8_tile_sse2);
            }
#elif defined(SD_SIMD_NEON)
            k.name     = "neon";
            k.modulate = modulate_neon;
            SD_SIMD_FILL_TILES(k, i8_tile_neon);
#endif
            return k;
        }

        const Kernels& kernels() {
            static const Kernels k = pick();
            return k;
        }
    }

    const char* isa_name() {
        return kernels().name;
    }

    void modulate_row(float* out, const float* x, const float* scale, bool scale_broadcast,
                      const float* shift, bool shift_broadcast, int64_t n) {
        const auto& k = kernels();
        if (k.modulate) {
            k.modulate(out, x, scale, scale_broadcast, shift, shift_broadcast, n);
        } else {
            modulate_scalar(out, x, scale, scale_broadcast, shift, shift_broadcast, 0, n);
        }
    }

    void i8_dot_block(const int8_t* a, int64_t lda, int64_t rows, const int8_t* w, int64_t ldw, int64_t cols,
                      int64_t k, uint32_t* sums, int64_t lds) {
        const auto& kern = kernels();
        if (!kern.tiles[0][0]) {
            i8_dot_block_scalar(a, lda, rows, w, ldw, cols, k, sums, lds);
            return;
        }
        for (int64_t r = 0; r < rows; r += 4) {
            const int64_t rr = rows - r < 4 ? rows - r : 4;
            for (int64_t c = 0; c < cols; c += 2) {
                const int64_t cc = cols - c < 2 ? cols - c : 2;
                kern.tiles[rr - 1][cc - 1](a + r * lda, lda, w + c * ldw, ldw, k, sums + r * lds + c, lds);
            }
        }
    }

    bool has_w4a8_panel() {
        return kernels().w4a8 != nullptr;
    }

    void w4a8_dot_panel(const float* panel, const int8_t* x, int64_t ldx, int64_t rows, int64_t k, float* sums, int64_t lds) {
        kernels().w4a8(panel, x, ldx, rows, k, sums, lds);
    }
}
