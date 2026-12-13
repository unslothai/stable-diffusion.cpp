// Link against the built Haswell CPU plugin and ggml-base. On Intel use
// GGML_CPU_SGEMM_TYPES=q8_0 to exercise the fallback used by AMD family 23.
// Run a second process with GGML_CPU_F16_4X3=0 to check the original path.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool check(int k, int m, int n, int threads) {
    auto * ctx = ggml_init({8u << 20, nullptr, false});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx, w, x);
    const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    std::mt19937 rng(42);
    std::vector<float> row(k);
    auto random_value = [&]() { return (int(rng() % 2001) - 1000) * 0.001f; };
    auto * weights = static_cast<ggml_fp16_t *>(w->data);
    for (int r = 0; r < m; ++r) {
        for (auto & v : row) v = random_value();
        row[r % k] = r % 2 ? -65504.f : 65504.f;
        traits->from_float(row.data(), weights + r*k, k);
    }
    auto * input = static_cast<float *>(x->data);
    for (int i = 0; i < k*n; ++i) input[i] = i < k ? 0.f : random_value();
    std::memset(y->data, 0xff, ggml_nbytes(y));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    bool ok = ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS;
    std::vector<ggml_fp16_t> packed(k);
    for (int c = 0; ok && c < n; ++c) {
        traits->from_float(input + c*k, packed.data(), k);
        for (int r = 0; r < m; ++r) {
            float ref;
            traits->vec_dot(k, &ref, 0, weights + r*k, 0, packed.data(), 0, 1);
            if (std::memcmp(&ref, static_cast<float *>(y->data) + c*m + r, sizeof(float))) {
                std::fprintf(stderr, "mismatch K=%d row=%d col=%d\n", k, r, c);
                ok = false;
                break;
            }
        }
    }
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_cpu_init();
    for (int k : {2048, 2080, 8192}) {
        if (!check(k, 16, 16, 1) || !check(k, 35, 19, 2) || !check(k, 4, 3, 1)) return 1;
    }
    std::puts("F16 graph matches vec_dot");
}
