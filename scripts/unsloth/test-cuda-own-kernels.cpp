// The kernels of src/core/cuda that replace ggml-patches on an NVIDIA card, inside ggml's scheduler, against ggml's steps.
// Positions, copies, casts and joins must give the same bits, group norms and additions 3e-6, products 5e-3 and be closer
// to double precision than ggml's. Only for a build with SD_USE_SYSTEM_GGML=ON or without ggml-patches.
// It starts itself once more with the kernels switched off. Exit code 3: no NVIDIA card, or a build that has these
// kernels in ggml. Arguments: [folder of the ggml libraries]
// g++ -std=c++17 -O2 -Isrc -I<ggml>/include scripts/unsloth/test-cuda-own-kernels.cpp -L<build>/bin -lstable-diffusion -lggml -lggml-base
#include "core/ggml_extensions.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace sd_cuda {
    __attribute__((weak)) void register_group_norm(ggml_backend_dev_t);
}

struct Input {
    ggml_tensor* tensor;
    std::vector<char> data;
};

struct Graph {
    ggml_context* ctx;
    ggml_backend_t gpu;
    std::vector<Input> inputs;
    unsigned state = 7;

    ggml_tensor* input(ggml_type type, std::array<int64_t, 4> ne, float gain = 1.f) {
        auto x = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_input(x);
        std::vector<char> data(ggml_nbytes(x));
        for (int64_t i = 0; i < ggml_nelements(x); ++i) {
            state         = state * 1664525u + 1013904223u;
            const float v = (float(state >> 8) / 16777216.f - (type == GGML_TYPE_F32 ? 0.2f : 0.5f)) * gain;
            if (type == GGML_TYPE_F32)
                reinterpret_cast<float*>(data.data())[i] = v;
            else
                reinterpret_cast<ggml_fp16_t*>(data.data())[i] = ggml_fp32_to_fp16(v);
        }
        inputs.push_back({x, std::move(data)});
        return x;
    }
    // As ggml_ext_group_norm builds it: one operation where the own kernel has announced the card.
    ggml_tensor* norm(ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias, int groups) {
        if (sd_ggml_group_norm_on_device(gpu)) {
            const SDGroupNormParams params = {groups, 1e-6f};
            ggml_tensor* sources[]         = {x, weight, bias};
            auto fused                     = ggml_ext_op_create(ctx, sd_ggml_group_norm_op(), sources, weight ? 3 : 1, &params);
            GGML_ASSERT(fused && ggml_backend_supports_op(gpu, fused));
            return fused;
        }
        x = ggml_group_norm(ctx, x, groups, 1e-6f);
        return weight ? ggml_add_inplace(ctx, ggml_mul_inplace(ctx, x, channels(weight)), channels(bias)) : x;
    }
    ggml_tensor* channels(ggml_tensor* v) { return ggml_reshape_4d(ctx, v, 1, 1, v->ne[0], 1); }
    ggml_tensor* rope(ggml_tensor* x, ggml_tensor* pe) {
        ggml_tensor* sources[]    = {x, pe};
        const int32_t interleaved = 1;
        return ggml_ext_op_create(ctx, sd_ggml_rope_op(), sources, 2, &interleaved);
    }
    ggml_tensor* half(ggml_tensor* x) { return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_F16), GGML_TYPE_F32); }
    // Every graph starts from a computed tensor: the scheduler treats inputs differently.
    ggml_tensor* start(std::array<int64_t, 4> ne, float gain = 1.f) { return ggml_scale(ctx, input(GGML_TYPE_F32, ne, gain), 1.01f); }
};

struct Case {
    std::string name;
    double limit;
    std::function<ggml_tensor*(Graph&)> build;
};

static std::vector<Case> all_cases() {
    std::vector<Case> cases;
    auto add = [&](double limit, const char* name, std::array<int64_t, 4> s, const char* what, std::function<ggml_tensor*(Graph&)> build) {
        char text[128];
        std::snprintf(text, sizeof(text), "%s %dx%dx%dx%d%s", name, int(s[0]), int(s[1]), int(s[2]), int(s[3]), what);
        cases.push_back({text, limit, std::move(build)});
    };
    for (auto s : std::vector<std::array<int64_t, 4>>{{64, 64, 320, 1}, {8, 8, 1280, 1}, {256, 256, 32, 1}, {37, 23, 96, 2}, {1, 5, 64, 3}}) {
        for (bool affine : {false, true})
            for (bool silu : {false, true})
                add(3e-6, "group norm", s, affine ? silu ? " scale shift silu" : " scale shift" : silu ? " silu" : "", [=](Graph& g) {
                    auto x = g.start(s, 3.f);
                    auto w = affine ? g.input(GGML_TYPE_F32, {s[2], 1, 1, 1}) : nullptr, b = affine ? g.input(GGML_TYPE_F32, {s[2], 1, 1, 1}) : nullptr;
                    for (int i = 0; i < 3; ++i) {
                        x = g.norm(x, w, b, 32);
                        if (silu) x = ggml_silu_inplace(g.ctx, x);
                    }
                    return x;
                });
        static const char* blocks[] = {" bias before the norm", " bias and time step before the norm", " sum used again", " residual"};
        for (int mode = 0; mode < 4; ++mode)
            add(5e-5, "group norm", s, blocks[mode], [=](Graph& g) {
                auto x = g.start(s, 3.f);
                auto w = g.input(GGML_TYPE_F32, {s[2], 1, 1, 1}), b = g.input(GGML_TYPE_F32, {s[2], 1, 1, 1}), t = g.input(GGML_TYPE_F32, {s[2], 1, 1, 1});
                for (int i = 0; i < 3; ++i) {
                    auto y = ggml_add(g.ctx, ggml_scale(g.ctx, x, 0.7f), g.channels(b)), sum = y;
                    if (mode == 3) {
                        x = ggml_add(g.ctx, y, x);
                        continue;
                    }
                    if (mode == 1) y = ggml_add(g.ctx, y, g.channels(t));
                    x = ggml_silu_inplace(g.ctx, g.norm(y, w, b, 32));
                    if (mode == 2) x = ggml_add(g.ctx, x, sum);
                }
                return x;
            });
    }
    for (auto s : std::vector<std::array<int64_t, 4>>{{320, 320, 4096, 1}, {1280, 320, 1024, 2}, {640, 640, 64, 1}, {770, 333, 77, 1}, {512, 40, 32, 1}, {1280, 1280, 8, 1}}) {
        static const char* products[] = {"", " bias", " bias in place", " F16 input", " F16 input at an odd offset"};
        for (int mode = 0; mode < 5; ++mode)
            add(5e-3, "product", s, products[mode], [=](Graph& g) {
                auto w = g.input(GGML_TYPE_F16, {s[0], s[1], 1, 1}, 0.1f), b = g.input(GGML_TYPE_F32, {s[1], 1, 1, 1});
                ggml_tensor* x;
                if (mode < 3) {
                    x = g.start({s[0], s[2], s[3], 1});
                } else {
                    // Four values into a longer row: contiguous, but only on an 8-byte border.
                    x = ggml_cast(g.ctx, g.start({s[0] * s[2] * s[3] + 8, 1, 1, 1}), GGML_TYPE_F16);
                    // One product there: cublasGemmBatchedEx, which ggml calls for more, faults on such a border.
                    x = mode == 3 ? ggml_view_3d(g.ctx, x, s[0], s[2], s[3], s[0] * 2, s[0] * s[2] * 2, 0) : ggml_view_2d(g.ctx, x, s[0], s[2] * s[3], s[0] * 2, 8);
                }
                auto y = ggml_mul_mat(g.ctx, w, x);
                return mode == 1 ? ggml_add(g.ctx, y, b) : mode == 2 ? ggml_add_inplace(g.ctx, y, b) : y;
            });
    }
    for (auto s : std::vector<std::array<int64_t, 4>>{{40, 8, 4096, 1}, {128, 24, 512, 1}, {80, 8, 1024, 2}, {64, 5, 77, 3}, {6, 8, 100, 1}}) {
        static const char* copies[] = {"", " to F16", " scaled to F16", " last dimension", " contiguous to F16"};
        for (int mode = 0; mode < 5; ++mode)
            add(0, "copy", s, copies[mode], [=](Graph& g) {
                auto x = g.start(s);
                if (mode == 2) x = ggml_scale(g.ctx, x, 0.0078125f);
                if (mode == 4) return g.half(x);
                x = mode == 3 ? ggml_permute(g.ctx, x, 0, 3, 1, 2) : ggml_permute(g.ctx, x, 0, 2, 1, 3);
                return mode == 1 || mode == 2 ? g.half(x) : ggml_cont(g.ctx, x);
            });
        static const char* positions[] = {"", " to F16", " scaled to F16", " view"};
        for (int mode = 0; mode < 4 && s[0] % 4 == 0; ++mode)
            add(0, "positions", s, positions[mode], [=](Graph& g) {
                auto x = g.start({mode == 3 ? 2 * s[0] : s[0], s[1], s[2], s[3]});
                if (mode == 3) x = ggml_view_4d(g.ctx, x, s[0], s[1], s[2], s[3], x->nb[1], x->nb[2], x->nb[3], 16);
                x = g.rope(x, g.input(GGML_TYPE_F32, {2, 2, s[0] / 2, s[2]}));
                if (mode == 2) x = ggml_scale(g.ctx, x, 0.125f);
                return mode == 1 || mode == 2 ? g.half(x) : x;
            });
        for (int dim = 0; dim < 3; ++dim)
            add(0, "join", s, dim == 0 ? " along 0" : dim == 1 ? " along 1" : " along 2", [=](Graph& g) {
                auto t = s;
                t[dim] = s[dim] * 2 + 4;
                return ggml_concat(g.ctx, g.start(s), g.start(t), dim);
            });
    }
    return cases;
}

static bool compute(ggml_backend_t gpu, ggml_backend_t cpu, const Case& test, std::vector<float>& result) {
    Graph g    = {ggml_init({size_t(4) << 20, nullptr, true}), gpu, {}};
    auto out   = test.build(g);
    auto graph = ggml_new_graph(g.ctx);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched                = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), gpu);
    for (auto& input : g.inputs) ggml_backend_sched_set_tensor_backend(sched, input.tensor, gpu);
    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (ok) {
        for (auto& input : g.inputs)
            if (input.tensor->buffer) ggml_backend_tensor_set(input.tensor, input.data.data(), 0, input.data.size());
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        result.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_sched_free(sched);
    ggml_free(g.ctx);
    return ok;
}

// The error of one product against double precision: ggml sums it in F16, the own kernel in F32.
static double product_error(ggml_backend_t gpu, ggml_backend_t cpu) {
    const int k = 320, n = 64, rows = 256;
    std::vector<char> w, x;
    std::vector<float> got;
    const Case test = {"", 0, [&](Graph& g) {
                           auto weight = g.input(GGML_TYPE_F16, {k, n, 1, 1}, 0.1f), input = g.input(GGML_TYPE_F16, {k, rows, 1, 1});
                           w = g.inputs[0].data;
                           x = g.inputs[1].data;
                           return ggml_mul_mat(g.ctx, weight, input);
                       }};
    if (!compute(gpu, cpu, test, got)) return 1;
    double error = 0, total = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int j = 0; j < k; ++j)
                sum += double(ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t*>(w.data())[i * k + j])) * ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t*>(x.data())[r * k + j]);
            error += (got[r * n + i] - sum) * (got[r * n + i] - sum);
            total += sum * sum;
        }
    return std::sqrt(error / total);
}

int main(int argc, char** argv) {
    const bool steps         = argc > 2 && std::strcmp(argv[1], "--steps") == 0;
    const std::string folder = steps ? argc > 3 ? argv[3] : "" : argc > 1 ? argv[1] : "";
    const std::string file   = steps ? argv[2] : std::string(argv[0]) + ".steps";
    if (!steps) {
        std::string command = "GGML_CUDA_GROUP_NORM_PAR=0 GGML_CUDA_CUBLAS_EPILOGUE_FUSION=0 GGML_CUDA_CPY_ROWS=0 GGML_CUDA_CONCAT_ROWS=0 '";
        command += std::string(argv[0]) + "' --steps '" + file + "'" + (folder.empty() ? "" : " '" + folder + "'");
        const int code = std::system(command.c_str()) / 256;
        if (code) return code;
    }
    if (folder.empty())
        ggml_backend_load_all();
    else
        ggml_backend_load_all_from_path(folder.c_str());
    ggml_backend_dev_t device = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !device; ++i)
        if (std::string(ggml_backend_dev_name(ggml_backend_dev_get(i))).rfind("CUDA", 0) == 0) device = ggml_backend_dev_get(i);
    if (!device || !sd_cuda::register_group_norm) {
        std::puts(device ? "this build has the kernels in ggml" : "no NVIDIA card");
        return 3;
    }
    auto gpu = ggml_backend_dev_init(device, nullptr), cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    sd_ggml_register_extensions(gpu);
    const auto cases  = all_cases();
    double own        = product_error(gpu, cpu), before = 0;
    const bool norm   = sd_ggml_group_norm_on_device(gpu);
    std::FILE* stream = std::fopen(file.c_str(), steps ? "wb" : "rb");
    if (!stream) return 1;
    std::vector<float> got, expected;
    int failed = 0;
    if (steps) {
        failed += norm || std::fwrite(&own, sizeof(own), 1, stream) != 1;
        for (auto& test : cases) failed += !compute(gpu, cpu, test, got) || std::fwrite(got.data(), 4, got.size(), stream) != got.size();
        return std::fclose(stream) || failed;
    }
    std::printf("device %s\n", ggml_backend_dev_description(device));
    bool ok = std::fread(&before, sizeof(before), 1, stream) == 1 && norm && own < 0.5 * before;
    std::printf("RESULT error of a product %.2e, ggml %.2e, group norm %s: %s\n", own, before, norm ? "runs" : "is missing", ok ? "PASS" : "FAIL");
    failed += !ok;
    for (auto& test : cases) {
        ok = compute(gpu, cpu, test, got);
        expected.resize(got.size());
        ok           = ok && std::fread(expected.data(), 4, expected.size(), stream) == expected.size();
        double error = 0, total = 0;
        for (size_t j = 0; ok && j < got.size(); ++j) {
            const double d = double(got[j]) - expected[j];
            error += d * d;
            total += double(expected[j]) * expected[j];
        }
        error = ok && total > 0 ? std::sqrt(error / total) : 1;
        ok    = ok && error <= test.limit;  // false for a value that is not a number
        std::printf("RESULT %s difference %.1e %s\n", test.name.c_str(), error, ok ? "PASS" : "FAIL");
        failed += !ok;
    }
    std::fclose(stream);
    std::remove(file.c_str());
    std::printf("%zu cases, %d failed\n", cases.size() + 1, failed);
    return failed ? 1 : 0;
}
