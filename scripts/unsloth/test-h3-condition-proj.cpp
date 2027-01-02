// MiniMax-H3 condition_proj precision regression test (FP16 weights, LoRA, LoKr, CPU/GPU).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "model/adapter/lora.hpp"
#include "model/diffusion/minimax_h3.hpp"

namespace {

constexpr int64_t TEXT_DIM = 2048;
constexpr int64_t HIDDEN   = 256;
constexpr int64_t TOKENS   = 32;
constexpr int64_t RANK     = 16;

MiniMaxH3::Config small_h3_config(bool with_audio, int64_t adaln_grid) {
    MiniMaxH3::Config cfg;
    cfg.text_dim                 = TEXT_DIM;
    cfg.hidden_size              = HIDDEN;
    cfg.num_layers               = 0;
    cfg.token_refiner_num_layers = 1;
    cfg.num_attention_heads      = 4;
    cfg.attention_head_dim       = 64;
    cfg.ffn_hidden_size          = 512;
    cfg.video_latent_channels    = 4;
    cfg.audio_latent_channels    = with_audio ? 4 : 0;
    cfg.timestep_input_dim       = 32;
    cfg.time_embed_hidden_size   = 64;
    cfg.time_embed_dim           = 64;
    cfg.rope_inv_freq_len        = 8;
    cfg.adaln_curve_grid         = adaln_grid;
    return cfg;
}

TensorStorage make_storage(const std::string& name, ggml_type file_type, ggml_type expected_type, int64_t ne0, int64_t ne1) {
    const int64_t ne[] = {ne0, ne1};
    TensorStorage ts(name, file_type, ne, 2, 0);
    ts.expected_type = expected_type;
    return ts;
}

void write_tensor(ggml_tensor* t, const std::vector<float>& src) {
    GGML_ASSERT(static_cast<int64_t>(src.size()) == ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src.data(), 0, ggml_nbytes(t));
        return;
    }
    const int64_t nrows = ggml_nrows(t);
    std::vector<char> packed(ggml_row_size(t->type, t->ne[0]) * nrows);
    ggml_quantize_chunk(t->type, src.data(), packed.data(), 0, nrows, t->ne[0], nullptr);
    ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
}

std::vector<float> roundtrip_type(const std::vector<float>& src, ggml_type type, int64_t ne0, int64_t ne1) {
    if (type == GGML_TYPE_F32) {
        return src;
    }
    std::vector<char> packed(ggml_row_size(type, ne0) * ne1);
    ggml_quantize_chunk(type, src.data(), packed.data(), 0, ne1, ne0, nullptr);
    std::vector<float> out(src.size());
    if (type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(packed.data()), out.data(), out.size());
    } else {
        ggml_get_type_traits(type)->to_float(packed.data(), out.data(), out.size());
    }
    return out;
}

struct GraphStats {
    int total_mul_mat = 0;
    int f32_prec_mm   = 0;
    int default_mm    = 0;
    int cpu_cast_f16  = 0;
    int f16_src0_mm   = 0;
};

GraphStats inspect_graph(ggml_cgraph* graph) {
    GraphStats st;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor* n = ggml_graph_node(graph, i);
        if (n->op == GGML_OP_CPY && n->src[0] && n->src[0]->type == GGML_TYPE_F16 && n->type == GGML_TYPE_F32) {
            st.cpu_cast_f16++;
        }
        if (n->op == GGML_OP_MUL_MAT) {
            st.total_mul_mat++;
            if (n->src[0]->type == GGML_TYPE_F16) {
                st.f16_src0_mm++;
            }
            const int32_t prec = n->op_params[0];
            if (prec == GGML_PREC_F32) {
                st.f32_prec_mm++;
            } else if (prec == GGML_PREC_DEFAULT) {
                st.default_mm++;
            }
        }
    }
    return st;
}

enum class AdapterKind {
    NONE,
    LORA,
    LORA_SCALED,
    LOKR_DENSE,
    LOKR_FACTORED,
};

struct RunResult {
    GraphStats graph;
    std::vector<float> output;
    bool ok      = false;
    bool skipped = false;
};

RunResult run_condition_proj(ggml_backend_t backend,
                             ggml_backend_t runner_owner,
                             ggml_type file_type,
                             ggml_type expected_type,
                             AdapterKind adapter_kind,
                             ggml_type adapter_type,
                             const std::vector<float>& input_data,
                             bool force_f32_weights,
                             bool run_refiner,
                             bool compute_values,
                             bool with_audio    = true,
                             int64_t adaln_grid = 0) {
    RunResult res;
    const ggml_type eff_file     = force_f32_weights ? GGML_TYPE_F32 : file_type;
    const ggml_type eff_expected = force_f32_weights ? GGML_TYPE_COUNT : expected_type;
    const ggml_type eff_adapter  = force_f32_weights ? GGML_TYPE_F32 : adapter_type;

    String2TensorStorage storage;
    storage["condition_proj.weight"] = make_storage("condition_proj.weight", eff_file, eff_expected, TEXT_DIM, HIDDEN);
    if (adapter_kind == AdapterKind::LORA_SCALED) {
        const int64_t sne[] = {1};
        storage["condition_proj.weight_scale"] = TensorStorage("condition_proj.weight_scale", GGML_TYPE_F32, sne, 1, 0);
    }
    MiniMaxH3::MiniMaxH3Transformer3DModel model(small_h3_config(with_audio, adaln_grid));

    ggml_context* wctx = ggml_init({1024 * ggml_tensor_overhead(), nullptr, true});
    model.init(wctx, storage);
    auto* x = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, TEXT_DIM, TOKENS);

    std::shared_ptr<LoraModel> lora;
    std::shared_ptr<MultiLoraAdapter> adapter;
    ggml_tensor* lora_down = nullptr;
    ggml_tensor* lora_up   = nullptr;
    ggml_tensor* lokr_w1   = nullptr;
    ggml_tensor* lokr_w1a  = nullptr;
    ggml_tensor* lokr_w1b  = nullptr;
    ggml_tensor* lokr_w2   = nullptr;
    ggml_tensor* lokr_w2a  = nullptr;
    ggml_tensor* lokr_w2b  = nullptr;

    if (adapter_kind != AdapterKind::NONE) {
        lora = std::make_shared<LoraModel>("test_lora", runner_owner, runner_owner, nullptr, 0, VERSION_MINIMAX_H3);
        const std::string key = "lora.condition_proj.weight";
        if (adapter_kind == AdapterKind::LORA || adapter_kind == AdapterKind::LORA_SCALED) {
            lora_down                               = ggml_new_tensor_2d(wctx, eff_adapter, TEXT_DIM, RANK);
            lora_up                                 = ggml_new_tensor_2d(wctx, eff_adapter, RANK, HIDDEN);
            lora->lora_tensors[key + ".lora_down"]  = lora_down;
            lora->lora_tensors[key + ".lora_up"]    = lora_up;
        } else if (adapter_kind == AdapterKind::LOKR_DENSE) {
            // uq=32, vq=64 (32*64=2048), up=16, vp=16 (16*16=256)
            lokr_w1                             = ggml_new_tensor_2d(wctx, eff_adapter, 32, 16);
            lokr_w2                             = ggml_new_tensor_2d(wctx, eff_adapter, 64, 16);
            lora->lora_tensors[key + ".lokr_w1"] = lokr_w1;
            lora->lora_tensors[key + ".lokr_w2"] = lokr_w2;
        } else if (adapter_kind == AdapterKind::LOKR_FACTORED) {
            // w1 = w1a @ w1b: w1b [32, 4], w1a [4, 16]; w2 = w2a @ w2b: w2b [64, 4], w2a [4, 16]
            lokr_w1b                              = ggml_new_tensor_2d(wctx, eff_adapter, 32, 4);
            lokr_w1a                              = ggml_new_tensor_2d(wctx, eff_adapter, 4, 16);
            lokr_w2b                              = ggml_new_tensor_2d(wctx, eff_adapter, 64, 4);
            lokr_w2a                              = ggml_new_tensor_2d(wctx, eff_adapter, 4, 16);
            lora->lora_tensors[key + ".lokr_w1_a"] = lokr_w1a;
            lora->lora_tensors[key + ".lokr_w1_b"] = lokr_w1b;
            lora->lora_tensors[key + ".lokr_w2_a"] = lokr_w2a;
            lora->lora_tensors[key + ".lokr_w2_b"] = lokr_w2b;
        }
        adapter = std::make_shared<MultiLoraAdapter>(std::vector<std::shared_ptr<LoraModel>>{lora});
    }

    ggml_backend_buffer_t buffer = nullptr;
    if (compute_values && backend != nullptr) {
        buffer = ggml_backend_alloc_ctx_tensors(wctx, backend);
        std::map<std::string, ggml_tensor*> params;
        model.get_param_tensors(params);
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.f, 1.f);
        const ggml_type orig_weight_type = (expected_type != GGML_TYPE_COUNT) ? expected_type : file_type;

        for (auto& [name, t] : params) {
            std::vector<float> v(ggml_nelements(t), 0.f);
            if (name == "condition_proj.weight") {
                for (int64_t r = 0; r < HIDDEN; ++r) {
                    for (int64_t c = 0; c < TEXT_DIM; ++c) {
                        const float base = (c == 0) ? 0.001f : (c < TEXT_DIM / 2 ? 0.125f : -0.124f);
                        v[r * TEXT_DIM + c] = base + 0.002f * dist(rng);
                    }
                }
                if (force_f32_weights) {
                    v = roundtrip_type(v, orig_weight_type, TEXT_DIM, HIDDEN);
                }
            } else if (name == "condition_proj.weight_scale") {
                std::fill(v.begin(), v.end(), 1.f);
            } else if (name.find("norm") != std::string::npos && name.find("weight") != std::string::npos) {
                std::fill(v.begin(), v.end(), 1.f);
            } else if (name.find("weight") != std::string::npos) {
                const float s = 0.02f / std::sqrt(static_cast<float>(std::max<int64_t>(1, t->ne[0])));
                for (float& f : v) f = s * dist(rng);
            }
            write_tensor(t, v);
        }

        auto fill_adapter = [&](ggml_tensor* t, float pos_val, float neg_val, unsigned seed) {
            if (!t) return;
            std::mt19937 arng(seed);
            std::normal_distribution<float> adist(0.f, 1.f);
            std::vector<float> v(ggml_nelements(t));
            const int64_t ne0 = t->ne[0];
            const int64_t ne1 = t->ne[1];
            for (int64_t r = 0; r < ne1; ++r) {
                for (int64_t c = 0; c < ne0; ++c) {
                    const bool is_in = (ne0 == TEXT_DIM || ne0 == 64);
                    const float base = (c == 0 && is_in) ? 0.0005f : (c < ne0 / 2 ? pos_val : neg_val);
                    v[r * ne0 + c]   = base + 0.001f * adist(arng);
                }
            }
            if (force_f32_weights) {
                v = roundtrip_type(v, adapter_type, ne0, ne1);
            }
            write_tensor(t, v);
        };
        fill_adapter(lora_down, 0.125f, -0.124f, 101);
        fill_adapter(lora_up, 0.05f, -0.049f, 102);
        fill_adapter(lokr_w1, 0.08f, -0.079f, 103);
        fill_adapter(lokr_w2, 2.0f, -1.99f, 104);
        fill_adapter(lokr_w1a, 0.1f, -0.095f, 105);
        fill_adapter(lokr_w1b, 0.1f, -0.095f, 106);
        fill_adapter(lokr_w2a, 0.1f, -0.095f, 107);
        fill_adapter(lokr_w2b, 2.0f, -1.99f, 108);
        write_tensor(x, input_data);
    }

    ggml_context* gctx = ggml_init({4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    auto* graph        = ggml_new_graph_custom(gctx, 4096, false);
    GGMLRunnerContext runner;
    runner.backend        = backend;
    runner.ggml_ctx       = gctx;
    runner.graph          = graph;
    runner.weight_adapter = adapter;

    ggml_tensor* out = nullptr;
    if (run_refiner) {
        out = model.refine_context(&runner, x);
    } else {
        std::vector<GGMLBlock*> all_blocks;
        model.get_all_blocks(all_blocks);
        // condition_proj is the Linear with in=TEXT_DIM, out=HIDDEN.
        std::map<std::string, ggml_tensor*> pmap;
        model.get_param_tensors(pmap);
        ggml_tensor* cp_w = pmap["condition_proj.weight"];
        for (GGMLBlock* b : all_blocks) {
            if (auto* lin = dynamic_cast<Linear*>(b)) {
                std::map<std::string, ggml_tensor*> lp;
                lin->get_param_tensors(lp);
                if (lp.count("weight") && lp["weight"] == cp_w) {
                    out = lin->forward(&runner, x);
                    break;
                }
            }
        }
    }
    GGML_ASSERT(out != nullptr);
    ggml_build_forward_expand(graph, out);
    res.graph = inspect_graph(graph);
    res.ok    = true;

    if (compute_values && backend != nullptr) {
        if (!sd_backend_is_cpu(backend)) {
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) {
                    res.skipped = true;
                    break;
                }
            }
        }
        if (!res.skipped) {
            auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            bool ok    = ggml_gallocr_alloc_graph(alloc, graph) &&
                      ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            if (ok) {
                res.output.resize(ggml_nelements(out));
                ggml_backend_tensor_get(out, res.output.data(), 0, ggml_nbytes(out));
            }
            res.ok = ok;
            ggml_gallocr_free(alloc);
        }
    }

    if (buffer) {
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(gctx);
    ggml_free(wctx);
    return res;
}

uint64_t fnv1a_floats(const std::vector<float>& v) {
    uint64_t h = 14695981039346656037ULL;
    for (float f : v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        for (int s = 0; s < 32; s += 8) {
            h ^= (bits >> s) & 0xffu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

bool check_close(const char* label, const std::vector<float>& got, const std::vector<float>& want, double tol = 1e-3, bool print_hash = false) {
    if (got.empty() || got.size() != want.size()) {
        std::printf("FAIL %-42s empty/size mismatch (%zu vs %zu)\n", label, got.size(), want.size());
        return false;
    }
    double num = 0.0, den = 0.0;
    size_t non_finite = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) {
            non_finite++;
            continue;
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        num += d * d;
        den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    }
    const double rel = (non_finite > 0 || den == 0.0) ? std::numeric_limits<double>::infinity() : std::sqrt(num / den);
    const bool pass  = non_finite == 0 && rel < tol;
    if (print_hash) {
        std::printf("%s %-42s rel_err=%.2e non_finite=%zu hash=%016llx\n",
                    pass ? "PASS" : "FAIL", label, rel, non_finite, static_cast<unsigned long long>(fnv1a_floats(got)));
    } else {
        std::printf("%s %-42s rel_err=%.2e non_finite=%zu\n", pass ? "PASS" : "FAIL", label, rel, non_finite);
    }
    return pass;
}

bool check_graph_expect(const char* label, const GraphStats& st, int want_total, int want_f32, int want_def, int want_casts, int want_f16_src0) {
    const bool pass = st.total_mul_mat == want_total &&
                      st.f32_prec_mm == want_f32 &&
                      st.default_mm == want_def &&
                      st.cpu_cast_f16 == want_casts &&
                      st.f16_src0_mm == want_f16_src0;
    std::printf("%s %-42s mm=%d(f32=%d,def=%d,f16_src0=%d) casts=%d\n",
                pass ? "PASS" : "FAIL", label, st.total_mul_mat, st.f32_prec_mm, st.default_mm, st.f16_src0_mm, st.cpu_cast_f16);
    if (!pass) {
        std::printf("     expected mm=%d(f32=%d,def=%d,f16_src0=%d) casts=%d\n",
                    want_total, want_f32, want_def, want_f16_src0, want_casts);
    }
    return pass;
}

}  // namespace

int main() {
    ggml_backend_load_all();
    auto* cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    sd_ggml_register_extensions(cpu);

    bool ok = true;
    const std::vector<float> dummy_in;

    // 1. Graph-level checks (non-CPU backend=nullptr tests GPU graph flags; cpu tests CPU F16->F32 cast).
    ok &= check_graph_expect("graph gpu native F16",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 1, 0, 0, 1);
    ok &= check_graph_expect("graph gpu --type/--rules F16",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_F16, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 1, 0, 0, 1);
    ok &= check_graph_expect("graph gpu native BF16 untouched",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 0, 1, 0, 0);
    ok &= check_graph_expect("graph gpu F16 overridden to BF16",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_BF16, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 0, 1, 0, 0);
    ok &= check_graph_expect("graph gpu Q4_K untouched",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_Q4_K, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 0, 1, 0, 0);
    ok &= check_graph_expect("graph gpu F32 untouched",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F32, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 0, 1, 0, 0);
    ok &= check_graph_expect("graph gpu BF16 + F16 LoRA",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             3, 2, 1, 0, 2);
    ok &= check_graph_expect("graph gpu BF16 + BF16 LoRA untouched",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA, GGML_TYPE_BF16, dummy_in, false, false, false).graph,
                             3, 0, 3, 0, 0);
    ok &= check_graph_expect("graph gpu F16 + BF16 LoRA",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::LORA, GGML_TYPE_BF16, dummy_in, false, false, false).graph,
                             3, 1, 2, 0, 1);
    ok &= check_graph_expect("graph gpu F16 + F16 LoKr dense",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::LOKR_DENSE, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             3, 3, 0, 0, 3);
    ok &= check_graph_expect("graph gpu BF16 + F16 LoKr factored",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LOKR_FACTORED, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             5, 4, 1, 0, 4);
    ok &= check_graph_expect("graph gpu BF16+scale + F16 LoRA",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA_SCALED, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             3, 2, 1, 0, 2);
    ok &= check_graph_expect("graph gpu H3-Image F16",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false, false, 0).graph,
                             1, 1, 0, 0, 1);
    ok &= check_graph_expect("graph gpu P-H3-Image F16",
                             run_condition_proj(nullptr, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false, false, 8).graph,
                             1, 1, 0, 0, 1);

    // CPU graph checks: F16 weights cast to F32, BF16 untouched.
    ok &= check_graph_expect("graph cpu native F16 casts to F32",
                             run_condition_proj(cpu, cpu, GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 1, 0, 1, 0);
    ok &= check_graph_expect("graph cpu native BF16 untouched",
                             run_condition_proj(cpu, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, dummy_in, false, false, false).graph,
                             1, 0, 1, 0, 0);
    ok &= check_graph_expect("graph cpu BF16 + F16 LoRA casts adapter",
                             run_condition_proj(cpu, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             3, 2, 1, 2, 0);
    ok &= check_graph_expect("graph cpu BF16 + F16 LoKr casts adapter",
                             run_condition_proj(cpu, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LOKR_FACTORED, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             5, 4, 1, 4, 0);
    ok &= check_graph_expect("graph cpu BF16+scale + F16 LoRA",
                             run_condition_proj(cpu, cpu, GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA_SCALED, GGML_TYPE_F16, dummy_in, false, false, false).graph,
                             3, 2, 1, 2, 0);

    // 2. Numerical execution: large unnormalized hidden states.
    // Case A: individual elements <= 2000 (fit in FP16), partial dot product ~ 1.6e5 (overflows FP16 acc).
    std::vector<float> input_dot_overflow(TEXT_DIM * TOKENS);
    std::vector<float> input_outlier(TEXT_DIM * TOKENS);
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(1200.f, 1800.f);
        for (int64_t t = 0; t < TOKENS; ++t) {
            for (int64_t c = 0; c < TEXT_DIM; ++c) {
                const float val                   = u(rng);
                input_dot_overflow[t * TEXT_DIM + c] = val;
                input_outlier[t * TEXT_DIM + c]      = (c == 0) ? 100000.f : (val * 0.001f);
            }
        }
    }

    auto run_backend_suite = [&](ggml_backend_t dev, const char* dev_label) {
        std::printf("--- numerical checks on %s ---\n", dev_label);
        const bool check_outlier = !sd_backend_is(dev, "MTL");

        struct CaseSpec {
            const char* name;
            ggml_type file_type;
            ggml_type exp_type;
            AdapterKind adapter;
            ggml_type adapter_type;
            bool refiner;
        };
        const std::vector<CaseSpec> specs = {
            {"native F16 refine_context", GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, true},
            {"native F16 condition_proj", GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, false},
            {"override F16 condition_proj", GGML_TYPE_BF16, GGML_TYPE_F16, AdapterKind::NONE, GGML_TYPE_F32, false},
            {"native BF16 condition_proj", GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::NONE, GGML_TYPE_F32, false},
            {"BF16 + F16 LoRA", GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA, GGML_TYPE_F16, false},
            {"F16 + F16 LoKr dense", GGML_TYPE_F16, GGML_TYPE_COUNT, AdapterKind::LOKR_DENSE, GGML_TYPE_F16, false},
            {"BF16 + F16 LoKr factored", GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LOKR_FACTORED, GGML_TYPE_F16, false},
            {"BF16+scale + F16 LoRA", GGML_TYPE_BF16, GGML_TYPE_COUNT, AdapterKind::LORA_SCALED, GGML_TYPE_F16, false},
        };

        for (const auto& sp : specs) {
            const bool bf16_base = (sp.file_type == GGML_TYPE_BF16 && sp.exp_type != GGML_TYPE_F16);
            const double tol     = bf16_base ? 2e-2 : 2e-3;
            const bool log_hash  = bf16_base && sp.adapter == AdapterKind::NONE;

            const auto got_a  = run_condition_proj(dev, dev, sp.file_type, sp.exp_type, sp.adapter, sp.adapter_type, input_dot_overflow, false, sp.refiner, true);
            std::string lbl_a = std::string(dev_label) + " dot " + sp.name;
            if (got_a.skipped) {
                std::printf("SKIP %-42s (backend lacks graph op)\n", lbl_a.c_str());
            } else {
                const auto want_a = run_condition_proj(cpu, cpu, sp.file_type, sp.exp_type, sp.adapter, sp.adapter_type, input_dot_overflow, true, sp.refiner, true);
                ok &= want_a.ok && got_a.ok && check_close(lbl_a.c_str(), got_a.output, want_a.output, tol, log_hash);
            }

            if (check_outlier && !sp.refiner) {
                const auto got_b  = run_condition_proj(dev, dev, sp.file_type, sp.exp_type, sp.adapter, sp.adapter_type, input_outlier, false, false, true);
                std::string lbl_b = std::string(dev_label) + " outlier " + sp.name;
                if (got_b.skipped) {
                    std::printf("SKIP %-42s (backend lacks graph op)\n", lbl_b.c_str());
                } else {
                    const auto want_b = run_condition_proj(cpu, cpu, sp.file_type, sp.exp_type, sp.adapter, sp.adapter_type, input_outlier, true, false, true);
                    ok &= want_b.ok && got_b.ok && check_close(lbl_b.c_str(), got_b.output, want_b.output, tol, log_hash);
                }
            }
        }
    };

    run_backend_suite(cpu, "CPU");

    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (gpu) {
        sd_ggml_register_extensions(gpu);
        const char* desc = ggml_backend_dev_description(ggml_backend_get_device(gpu));
        std::printf("GPU device: %s\n", desc ? desc : "unknown");
        run_backend_suite(gpu, desc ? desc : "GPU");
        ggml_backend_free(gpu);
    } else {
        std::printf("INFO no GPU backend present; ran CPU + graph checks only\n");
    }

    ggml_backend_free(cpu);
    std::printf("RESULT all %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
