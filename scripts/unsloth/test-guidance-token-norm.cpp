// keep_token_norm: every 2x2 token of the guided prediction gets the length it has in the prompt's prediction, and
// keeps its direction. No model file and no device needed.
#include "runtime/guidance.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    bool ok = sd::guidance::parse_token_norm_arg("cfg_token_norm=true") && !sd::guidance::parse_token_norm_arg("") &&
              !sd::guidance::parse_token_norm_arg(nullptr) && !sd::guidance::parse_token_norm_arg("cfg_token_norm=maybe");
    std::printf("RESULT option %s\n", ok ? "PASS" : "FAIL");
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    for (const std::vector<int64_t>& shape : {std::vector<int64_t>{10, 6, 16, 1}, {7, 5, 16, 2}}) {
        sd::Tensor<float> cond(shape), guided(shape);
        for (int64_t i = 0; i < cond.numel(); i++) {
            cond.data()[i]   = normal(rng);
            guided.data()[i] = cond.data()[i] * 2.f + normal(rng);
        }
        const sd::Tensor<float> before = guided;
        sd::guidance::keep_token_norm(guided, cond);
        const int64_t w = shape[0], h = shape[1], c = shape[2];
        double worst = 0;
        for (int64_t n = 0; n < shape[3]; n++) {
            for (int64_t y = 0; y < h; y += 2) {
                for (int64_t x = 0; x < w; x += 2) {
                    double want = 0, length = 0, old_length = 0, dot = 0;
                    for (int64_t k = 0; k < c; k++) {
                        for (int64_t row = y; row < std::min(y + 2, h); row++) {
                            for (int64_t col = x; col < std::min(x + 2, w); col++) {
                                const int64_t i = ((n * c + k) * h + row) * w + col;
                                want += double(cond.data()[i]) * cond.data()[i];
                                length += double(guided.data()[i]) * guided.data()[i];
                                old_length += double(before.data()[i]) * before.data()[i];
                                dot += double(before.data()[i]) * guided.data()[i];
                            }
                        }
                    }
                    worst = std::max(worst, std::abs(std::sqrt(length / want) - 1));
                    worst = std::max(worst, std::abs(dot / std::sqrt(length * old_length) - 1));
                }
            }
        }
        const bool pass = worst < 1e-5;
        ok &= pass;
        std::printf("RESULT %d x %d, %d pictures: worst error %.1e %s\n", int(w), int(h), int(shape[3]), worst, pass ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}
