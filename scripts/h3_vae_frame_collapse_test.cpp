// MiniMax-H3 VAE encoder: a one-frame input runs its causal convs as 2D convs over the last temporal tap.
//
// Standalone CPU check, built against sd.cpp and its ggml libraries with the same include flags as sd.cpp, e.g.
//   g++ -std=c++17 -O1 -DGGML_MAX_NAME=160 -Iggml/include -Isrc -Isrc/core -Iinclude -Ithirdparty \
//       scripts/h3_vae_frame_collapse_test.cpp -L<build>/bin -lstable-diffusion -lggml -lggml-base -o h3_collapse
//   ./h3_collapse
//
// 1. Plans one 256x256 encoder tile (no weights allocated) and checks that no CONV_3D / IM2COL_3D node is left for a
//    single frame on either conv path (direct, as CPU / CUDA run it, and im2col, the only 2D path Metal has), with a
//    third of the multiply-accumulates; SD_VAE_FRAME_COLLAPSE=0 restores the 3D graph.
// 2. Runs small CausalConv3d cases (plain, end padding + spatial stride 2, temporal stride 2, 1x1x1 shortcut) on the
//    CPU and compares one-frame outputs with the full 3D conv; three-frame inputs must stay bit-identical.
#include "model/vae/minimax_h3_vae.hpp"

#include <cstdio>
#include <map>
#include <random>

#include "ggml-cpu.h"

static void set_collapse(bool on) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s("SD_VAE_FRAME_COLLAPSE", on ? "1" : "0") == 0);
#else
    GGML_ASSERT(setenv("SD_VAE_FRAME_COLLAPSE", on ? "1" : "0", 1) == 0);
#endif
}

static int count_op(ggml_cgraph* graph, ggml_op op) {
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        count += ggml_graph_node(graph, i)->op == op;
    }
    return count;
}

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// Weight elements x output pixels of every conv node: one output frame, so this is the MAC count.
static int64_t conv_macs(ggml_cgraph* graph) {
    int64_t macs = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_CONV_2D || node->op == GGML_OP_CONV_3D) {
            macs += ggml_nelements(node->src[0]) * node->ne[0] * node->ne[1];
        } else if (node->op == GGML_OP_MUL_MAT && node->src[1]->op != GGML_OP_NONE) {
            // im2col path: [K, OC] weight x [K, OW * OH] patches
            macs += node->src[0]->ne[0] * node->src[0]->ne[1] * node->src[1]->ne[1];
        }
    }
    return macs;
}

static void check_encoder(ggml_backend_t cpu, bool collapse, bool direct) {
    set_collapse(collapse);
    auto c = ggml_init({32u << 20, nullptr, true});
    GGMLRunnerContext rc{};
    rc.ggml_ctx              = c;
    rc.backend               = cpu;
    rc.conv2d_direct_enabled = rc.conv3d_direct_enabled = direct;
    MiniMaxH3VAE::Encoder encoder;
    encoder.init(c);
    auto input = ggml_new_tensor_4d(c, GGML_TYPE_F32, 256, 256, 1, 3);
    auto out   = encoder.forward(&rc, input);
    auto graph = ggml_new_graph_custom(c, 16384, false);
    ggml_build_forward_expand(graph, out);
    const int n3  = count_op(graph, GGML_OP_CONV_3D) + count_op(graph, GGML_OP_IM2COL_3D);
    const int n2  = count_op(graph, GGML_OP_CONV_2D) + count_op(graph, GGML_OP_IM2COL);
    const int64_t macs = conv_macs(graph);
    std::printf("encoder collapse=%d direct=%d 3d_nodes=%d 2d_nodes=%d MACs=%lld\n", collapse, direct, n3, n2,
                static_cast<long long>(macs));
    CHECK(out->ne[0] == 16 && out->ne[1] == 16 && out->ne[2] == 1 && out->ne[3] == 48);
    // 33 causal convs per tile: conv_in, 24 resnet convs, 3 1x1x1 shortcuts, 4 downsamples, conv_out.
    CHECK(n3 == (collapse ? 0 : 33));
    CHECK(n2 == (collapse ? 33 : 0));
    CHECK(macs == (collapse ? 108653445120LL : 324349722624LL));
    ggml_free(c);
}

struct Case {
    int frames;
    int t_stride;
    bool end;    // end padding + spatial stride 2, as Downsample3D
    bool point;  // 1x1x1 shortcut, no padding
};

static std::vector<float> run(ggml_backend_t cpu, bool collapse, bool direct, const Case& k, int* conv3d_nodes) {
    set_collapse(collapse);
    auto c = ggml_init({16u << 20, nullptr, false});
    GGMLRunnerContext rc{};
    rc.ggml_ctx              = c;
    rc.backend               = cpu;
    rc.conv2d_direct_enabled = rc.conv3d_direct_enabled = direct;
    const int p = (k.end || k.point) ? 0 : 1;
    const int s = k.end ? 2 : 1;
    std::shared_ptr<MiniMaxH3VAE::CausalConv3d> conv;
    if (k.point) {
        conv = std::make_shared<MiniMaxH3VAE::CausalConv3d>(8, 16, std::tuple{1, 1, 1});
    } else {
        conv = std::make_shared<MiniMaxH3VAE::CausalConv3d>(8, 16, std::tuple{3, 3, 3}, std::tuple{k.t_stride, s, s},
                                                            std::tuple{1, p, p}, k.end);
    }
    conv->init(c);
    auto x = ggml_new_tensor_4d(c, GGML_TYPE_F32, 18, 12, k.frames, 8);
    std::map<std::string, ggml_tensor*> tensors;
    conv->get_param_tensors(tensors);
    tensors["input"] = x;
    std::mt19937 rng(123);
    for (const auto& pair : tensors) {
        auto t = pair.second;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ggml_set_f32_1d(t, static_cast<int>(i), (int(rng() % 2001) - 1000) * 0.0005f);
        }
    }
    auto y = conv->forward(&rc, x);
    CHECK(y->ne[0] == (k.end ? 9 : 18) && y->ne[1] == (k.end ? 6 : 12) && y->ne[3] == 16);
    CHECK(y->ne[2] == (k.point ? k.frames : 1 + (k.frames - 1) / k.t_stride));
    auto graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, y);
    *conv3d_nodes = count_op(graph, GGML_OP_CONV_3D) + count_op(graph, GGML_OP_IM2COL_3D);
    auto plan = ggml_graph_plan(graph, 2, nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    auto data = ggml_get_data_f32(y);
    std::vector<float> result(data, data + ggml_nelements(y));
    ggml_free(c);
    return result;
}

int main() {
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    for (bool direct : {true, false}) {
        check_encoder(cpu, false, direct);
        check_encoder(cpu, true, direct);
    }
    const Case cases[] = {{1, 1, false, false}, {1, 1, true, false}, {1, 2, true, false}, {1, 1, false, true},
                          {3, 1, false, false}, {3, 1, true, false}, {3, 2, true, false}, {3, 1, false, true}};
    for (bool direct : {true, false}) {
        for (const auto& k : cases) {
            int full_3d = 0, fast_3d = 0;
            auto a      = run(cpu, false, direct, k, &full_3d);
            auto b      = run(cpu, true, direct, k, &fast_3d);
            float error = 0.f, scale = 0.f;
            CHECK(a.size() == b.size());
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
                error = std::max(error, std::abs(a[i] - b[i]));
                scale = std::max(scale, std::abs(a[i]));
            }
            std::printf("direct=%d frames=%d t_stride=%d end=%d point=%d 3d_nodes %d -> %d max_abs=%g (max |y| %g)\n",
                        direct, k.frames, k.t_stride, k.end, k.point, full_3d, fast_3d, error, scale);
            if (k.frames == 1) {
                CHECK(full_3d == 1 && fast_3d == 0);
                // Dropped terms are exact zeros; only the reduction order (and im2col's F16 patch rounding on both
                // paths) differs.
                CHECK(error <= 2e-5f * std::max(1.f, scale));
            } else {
                CHECK(full_3d == 1 && fast_3d == 1);
                CHECK(error == 0.f);
            }
        }
    }
    ggml_backend_free(cpu);
    std::printf(failures ? "FAILED: %d check(s)\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
