// The channel norm of the video decoders moves the channels to the front and back (ggml_ext_channels_last).
// Every device: the same bytes as the 4D permute. Vulkan must take the copy that ggml does in tiles, every other backend
// the 4D permute itself.
// Exit code 0: every device passed. "--time" adds milliseconds of both ways on Vulkan.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct Shape {
    int64_t c, w, h, t;
};

static std::vector<float> run(ggml_backend_t backend, const Shape& s, bool permute, const std::vector<float>& x, bool* tiled, double* ms) {
    auto ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.c, s.w, s.h, s.t);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    auto out        = permute ? ggml_cont(ctx, ggml_ext_torch_permute(&runner, in, 1, 2, 3, 0)) : ggml_ext_channels_last(&runner, in);
    auto graph      = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    *tiled = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        *tiled |= node->op == GGML_OP_CONT && node->src[0]->nb[1] == sizeof(float);
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> values;
    if (ggml_gallocr_alloc_graph(alloc, graph)) {
        bool ok = true;
        *ms     = 1e30;
        for (int i = 0; ok && i < 3; ++i) {
            const auto start = std::chrono::steady_clock::now();
            ok               = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            *ms              = std::min(*ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        if (ok) {
            values.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        }
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return values;
}

int main(int argc, char** argv) {
    const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
    ggml_backend_load_all();
    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev          = ggml_backend_dev_get(i);
        auto backend      = ggml_backend_dev_init(dev, nullptr);
        const bool vulkan = backend && sd_backend_is(backend, "Vulkan");
        if (!backend || (!vulkan && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL)) {
            continue;
        }
        std::printf("device %s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        std::vector<Shape> shapes = {{48, 34, 18, 5}, {33, 31, 7, 3}, {1, 16, 9, 2}, {64, 1, 1, 1}, {128, 65, 33, 1}};
        if (timing && vulkan) {
            shapes.push_back({512, 120, 64, 25});
        }
        for (const auto& s : shapes) {
            std::vector<float> x(s.c * s.w * s.h * s.t);
            for (size_t k = 0; k < x.size(); ++k) {
                x[k] = float(k);
            }
            bool tiled = false, ignored = false;
            double ms_permute = 0, ms = 0;
            const auto want = run(backend, s, true, x, &ignored, &ms_permute);
            const auto got  = run(backend, s, false, x, &tiled, &ms);
            const bool good = !want.empty() && got == want && tiled == vulkan;
            std::printf("RESULT %lldx%lldx%lldx%lld tiled=%d permute=%.2f ms channels_last=%.2f ms %s\n", (long long)s.c, (long long)s.w, (long long)s.h, (long long)s.t, int(tiled), ms_permute, ms, good ? "PASS" : "FAIL");
            ok &= good;
        }
        ggml_backend_free(backend);
    }
    return ok ? 0 : 1;
}
