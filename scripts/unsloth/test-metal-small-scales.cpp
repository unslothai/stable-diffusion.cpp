// Weights with small block scales, as language models and picture models have them: Metal must unpack them as the processor does. No model.
// Rows are read back (the same unpacking as in the matrix kernel, and GitHub's virtual Macs can run it); the matrix product is tested where the GPU has one.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::vector<float> run(ggml_backend_t backend, ggml_type type, const std::vector<char>& weights, int64_t k, int64_t rows, const std::vector<float>* x) {
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* w    = ggml_new_tensor_2d(ctx, type, k, rows);
    ggml_tensor* in   = x ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, x->size() / k) : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    ggml_tensor* out  = x ? ggml_mul_mat(ctx, w, in) : ggml_get_rows(ctx, w, in);
    std::vector<float> result;
    if (ggml_backend_supports_op(backend, out)) {
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
        std::vector<int32_t> ids(rows);
        for (int64_t i = 0; i < rows; i++) ids[i] = i;
        ggml_backend_tensor_set(in, x ? static_cast<const void*>(x->data()) : ids.data(), 0, ggml_nbytes(in));
        if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
            result.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        }
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(ctx);
    return result;
}

static double error(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); i++) num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
    return std::sqrt(num / den);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (!gpu) {
        std::printf("FAIL no Metal device\n");
        return 1;
    }
    const int64_t k = 1024, rows = 128, n = 64;
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.f, 1.f);
    int failed = 0;
    for (float size : {0.02f, 0.002f}) {
        for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
                               GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            std::vector<float> values(k * rows), x(k * n);
            for (float& v : values) v = size * normal(rng);
            for (float& v : x) v = normal(rng);
            std::vector<char> packed(ggml_row_size(type, k) * rows);
            ggml_quantize_chunk(type, values.data(), packed.data(), 0, rows, k, nullptr);
            ggml_get_type_traits(type)->to_float(packed.data(), values.data(), values.size());

            const std::vector<float> read = run(gpu, type, packed, k, rows, nullptr);
            const double unpacked         = read.empty() ? INFINITY : error(read, std::vector<double>(values.begin(), values.end()));
            failed += !(unpacked < 1e-6);
            std::printf("%-4s weights %.3f  rows %.1e %s", ggml_type_name(type), size, unpacked, unpacked < 1e-6 ? "ok" : "FAIL");

            const std::vector<float> product = run(gpu, type, packed, k, rows, &x);
            if (product.empty()) {
                std::printf("  product: no kernel on this GPU\n");
                continue;
            }
            std::vector<double> want(rows * n);
            for (int64_t j = 0; j < n; j++)
                for (int64_t i = 0; i < rows; i++)
                    for (int64_t l = 0; l < k; l++) want[j * rows + i] += double(values[i * k + l]) * x[j * k + l];
            const double e = error(product, want);  // both factors in 16 bits: 3e-4, more for weights below 6e-5
            failed += !(e < 1e-3);
            std::printf("  product %.1e %s\n", e, e < 1e-3 ? "ok" : "FAIL");
        }
    }
    ggml_backend_free(gpu);
    std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
