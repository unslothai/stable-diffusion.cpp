// Build with tiled-kernel.cpp and the CPU variant flags. Run in fresh processes
// with GGML_CPU_AVX2_K_PAIRS unset (on) and set to 0 (off).
#include "tiled-kernel.h"
#include <cstdint>
#include <cstdio>
#include <random>

template<int bits>
static bool check() {
    constexpr bool centered = bits == 6;
    constexpr int width = centered ? 16 : 32;
    constexpr int bias = centered ? 32 : 0;
    constexpr int blocks = 256 / width;
    static tiled_tile_src0 a{};
    static tiled_tile_src1 b{};
    static uint8_t weights[16][256];
    static int8_t acts[16][256], scales[16][blocks], mins[16][blocks];
    alignas(64) float out[32][32]{};
    std::mt19937 rng(1968 + bits);
    for (int trial = 0; trial < 128; ++trial) {
        const int i0 = trial & 1 ? 16 : 0;
        const int j0 = trial & 2 ? 16 : 0;
        for (int r = 0; r < i0; ++r) {
            for (int k = 0; k < 256; ++k) a.q[r*256+k] = bias;
            for (int s = 0; s < blocks; ++s) {
                a.scales[r*blocks+s] = a.mins[r*blocks+s] = 0;
            }
        }
        for (int r = 0; r < 16; ++r) {
            a.d[i0+r] = a.dmin[i0+r] = b.d[j0+r] = 1.0f;
            for (int s = 0; s < blocks; ++s) {
                int scale = centered ? int(rng() % 256) - 128 : int(rng() % 64);
                int minimum = int(rng() % 64);
                if (trial < 16) {
                    scale = centered ? (trial & 4 ? 127 : -128) : (trial & 4 ? 63 : 0);
                    minimum = trial & 8 ? 63 : 0;
                }
                a.scales[(i0+r)*blocks+s] = scales[r][s] = scale;
                a.mins[(i0+r)*blocks+s] = mins[r][s] = centered ? 0 : minimum;
            }
            for (int s = 0; s < 16; ++s) {
                int sum = 0;
                for (int t = 0; t < 16; ++t) {
                    const int k = 16*s + t;
                    const int w = trial < 16 ? (trial & 1 ? (1 << bits)-1 : 0) : int(rng() % (1 << bits));
                    const int x = trial < 16 ? (trial & 2 ? 127 : -128) : int(rng() % 256) - 128;
                    a.q[(i0+r)*256+k] = weights[r][k] = w;
                    b.q[(j0+r)*256+k] = acts[r][k] = x;
                    sum += x;
                }
                b.bsums[s*TILED_TILE_ROWS+j0+r] = sum;
                out[i0+r][j0+s] = 0;
            }
        }
        tiled_repack_src0<width>(&a, i0+16, 1, bias, centered);
        tiled_repack_src1(&b, j0, 1, centered, tiled_pair_width(width, bias));
        tiled_run_microtile<width, !centered, bias, centered>(a, b, i0, j0, 1, 0, &out[0][0], 32);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                int64_t raw = 0, correction = 0;
                for (int k = 0; k < 256; ++k) {
                    raw += (int(weights[i][k]) - bias) * acts[j][k] * scales[i][k/width];
                    correction += acts[j][k] * mins[i][k/width];
                }
                if (out[i0+i][j0+j] != float(raw) - float(correction)) {
                    std::fprintf(stderr, "Q%d_K trial %d row %d column %d failed\n", bits, trial, i, j);
                    return false;
                }
            }
        }
    }
    std::printf("Q%d_K matched 32768 scalar outputs\n", bits);
    return true;
}

int main() {
    return check<4>() && check<5>() && check<6>() ? 0 : 1;
}
