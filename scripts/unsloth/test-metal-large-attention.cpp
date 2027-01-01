// Attention with more than 65535 query rows (the VAE of a 2048 x 2048 picture has 65536) or heads: Metal must give what the processor gives. No model.
// Apple M5: run it a second time with GGML_METAL_TENSOR_DISABLE=1, which takes the kernels of the older chips.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Scene {
    const char* name;
    int64_t size, rows, kv, heads;
    bool mask;
};

static std::vector<float> run(ggml_backend_t backend, const Scene& s, const std::vector<std::vector<char>>& data) {
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* in[4] = {
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.size, s.rows, s.heads),
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, s.size, s.kv, s.heads),
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, s.size, s.kv, s.heads),
        s.mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.kv, s.rows) : nullptr,
    };
    ggml_tensor* out = ggml_flash_attn_ext(ctx, in[0], in[1], in[2], in[3], 1.f / std::sqrt(float(s.size)), 0.f, 0.f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    std::vector<float> result;
    if (ggml_backend_supports_op(backend, out)) {
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        for (int i = 0; i < 4; i++) {
            if (in[i]) ggml_backend_tensor_set(in[i], data[i].data(), 0, ggml_nbytes(in[i]));
        }
        if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
            result.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        }
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(ctx);
    return result;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = argc > 1 && !strcmp(argv[1], "cpu") ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)
                                                             : ggml_backend_init_by_name("MTL0", nullptr);
    if (!cpu || !gpu) {
        std::printf("FAIL no Metal device\n");
        return 1;
    }
    const Scene scenes[] = {
        {"short rows, 70000 heads", 32, 16, 16, 70000, false},
        {"32 rows, 70000 heads", 32, 32, 32, 70000, false},
        {"70000 rows with a mask", 64, 70000, 96, 1, true},
        {"65536 rows, as in a VAE", 512, 65536, 64, 1, false},
        {"70000 rows, as in a VAE", 512, 70000, 100, 1, false},
    };
    int failed = 0, tested = 0;
    for (const Scene& s : scenes) {
        std::printf("%-24s ", s.name);
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> value(-2.f, 2.f);
        std::vector<std::vector<char>> data(4);
        data[0].resize(s.size * s.rows * s.heads * sizeof(float));
        for (float* v = reinterpret_cast<float*>(data[0].data()); v < reinterpret_cast<float*>(data[0].data() + data[0].size()); v++) *v = value(rng);
        for (int i = 1; i < (s.mask ? 4 : 3); i++) {
            data[i].resize((i < 3 ? s.size * s.heads : s.rows) * s.kv * sizeof(ggml_fp16_t));
            ggml_fp16_t* v = reinterpret_cast<ggml_fp16_t*>(data[i].data());
            for (size_t j = 0; j < data[i].size() / sizeof(ggml_fp16_t); j++) {
                const float x = value(rng);
                v[j]          = ggml_fp32_to_fp16(i < 3 ? x : x < 0.f ? -INFINITY : 0.f);
            }
        }
        const std::vector<float> want = run(cpu, s, data), got = run(gpu, s, data);
        if (want.empty()) {
            std::printf("FAIL no result on the processor\n");
            failed++;
            continue;
        }
        if (got.empty()) {
            std::printf("no kernel on this GPU\n");
            continue;
        }
        tested++;
        double worst = 0;
        int64_t wrong = 0, first = -1;
        const int64_t n = s.heads * s.rows;
        for (int64_t i = 0; i < n; i++) {
            double num = 0, den = 0;
            for (int64_t j = i * s.size; j < (i + 1) * s.size; j++) num += (got[j] - want[j]) * (got[j] - want[j]), den += want[j] * want[j];
            const double e = std::sqrt(num / den);
            if (!(e < 0.02)) {
                wrong++;
                if (first < 0) first = i;
            }
            worst = std::isnan(e) ? INFINITY : std::max(worst, e);
        }
        failed += wrong != 0;
        std::printf("worst %.1e, %lld of %lld wrong%s", worst, (long long)wrong, (long long)n, wrong ? "" : "  ok\n");
        if (wrong) std::printf(", first row %lld head %lld  FAIL\n", (long long)(first / s.heads), (long long)(first % s.heads));
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    if (failed) std::printf("%d FAILED\n", failed);
    else std::printf(tested ? "all passed\n" : "nothing tested: GitHub's virtual Macs have no attention kernel\n");
    return failed != 0;
}
