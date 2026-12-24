#include "core/ggml_extensions.h"
#include "core/util.h"
#include "ggml-cpp.h"
#include "ggml-ext-vulkan.h"
#include "rms_rope_sage_k.h"
#include "rms_rope_sage_k_split.h"
#include "rms_rope_sage_q.h"
#include "rms_rope_sage_sums.h"
#include "rms_rope_sage_sums_split.h"
#include "rope.h"
#include "sage_cm1_k16.h"
#include "sage_cm1_k16_fp8.h"
#include "sage_cm1_k16_fp8_half.h"
#include "sage_cm1_k16_int8.h"
#include "sage_cm1_k32.h"
#include "sage_cm1_k32_fp8.h"
#include "sage_cm1_k32_fp8_direct.h"
#include "sage_cm1_k32_fp8_half.h"
#include "sage_cm1_k32_fp8_half_direct.h"
#include "sage_cm1_k32_int8.h"
#include "sage_cm1_probe.h"
#include "sage_fp8_probe_k16.h"
#include "sage_fp8_probe_k32.h"
#include "sage_mean.h"
#include "sage_pack_qk.h"
#include "sage_pack_v.h"
#include "sage_pack_v_fp8.h"
#include "sage_pack_v_fp8_split.h"
#include "sage_stats.h"
#include "sage_stats_split.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Port of leejet/stable-diffusion.cpp #2698 and #2701 (src/core/vulkan/attention.cpp), SageAttention part.
namespace sd_vulkan_sage {
    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static uint32_t probe(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline) {
        const uint32_t wave = pipeline.required_subgroup_size;
        if (wave != 32 && wave != 64)
            return 0;
        const auto* service = api(ggml_backend_get_device(backend));
        ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!ctx)
            return 0;
        auto* result = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, wave);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer)
            return 0;

        const ggml_ext_vulkan_binding binding = {result};
        const uint32_t groups[]               = {1, 1, 1};
        if (service->dispatch(backend, &pipeline, &binding, nullptr, groups) != GGML_STATUS_SUCCESS)
            return 0;
        ggml_backend_synchronize(backend);
        uint32_t lanes[64];
        ggml_backend_tensor_get(result, lanes, 0, wave * sizeof(uint32_t));
        for (uint32_t i = 1; i < wave; ++i)
            if (lanes[i] != lanes[0])
                return 0;
        return lanes[0];
    }

    static void destroy(void*, void*) {}

    static std::atomic<int> runs{0}, split_runs{0};

    static uint32_t padded_dim(int64_t dim) {
        // A subgroup packs 32 channels and each workgroup copies 128 vectors per pass.
        return uint32_t(GGML_PAD(dim, 32));
    }

    // SD_VK_SAGE_MODE=sage1, sage2, sage2++ or int8 replaces the automatic choice.
    static ggml_sage_attn_mode forced_mode() {
        static const ggml_sage_attn_mode mode = [] {
            const char* value = std::getenv("SD_VK_SAGE_MODE");
            const std::string name(value ? value : "");
            return name == "sage1" ? GGML_SAGE_ATTN_1 : name == "sage2" ? GGML_SAGE_ATTN_2
                                                    : name == "sage2++" ? GGML_SAGE_ATTN_2_PLUS_PLUS
                                                    : name == "int8"    ? GGML_SAGE_ATTN_INT8
                                                                        : GGML_SAGE_ATTN_AUTO;
        }();
        return mode;
    }

    // SD_VK_SAGE_SPLIT=0 copies the pieces of a chunked QKV projection together first.
    static bool split_enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("SD_VK_SAGE_SPLIT");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        return enabled;
    }

    struct Kernel {
        uint32_t depth;
        bool interleaved, fp8, fp8_half, register_p, register_kv;

        ggml_sage_attn_mode select(ggml_sage_attn_mode mode) const {
            if (mode == GGML_SAGE_ATTN_AUTO)
                mode = forced_mode();
            if (mode != GGML_SAGE_ATTN_AUTO)
                return mode;
            return fp8_half ? GGML_SAGE_ATTN_2_PLUS_PLUS : fp8 ? GGML_SAGE_ATTN_2
                                                               : GGML_SAGE_ATTN_1;
        }

        bool supports(ggml_sage_attn_mode mode) const {
            if (mode == GGML_SAGE_ATTN_AUTO)
                mode = forced_mode();
            switch (mode) {
                case GGML_SAGE_ATTN_AUTO:
                case GGML_SAGE_ATTN_1:
                case GGML_SAGE_ATTN_INT8:
                    return true;
                case GGML_SAGE_ATTN_2:
                    return fp8;
                case GGML_SAGE_ATTN_2_PLUS_PLUS:
                    return fp8_half;
                default:
                    return false;
            }
        }
    };

    struct Workspace {
        ggml_ext_vulkan_binding q, k, v, qs, ks, km, vs, correction;
        size_t bytes = 0;

        Workspace(const ggml_tensor* dst, const Kernel& kernel, ggml_sage_attn_mode mode, ggml_backend_buffer_t buffer = nullptr) {
            mode               = kernel.select(mode);
            const bool int8    = mode == GGML_SAGE_ATTN_INT8;
            const bool quant_v = int8 || mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS;
            const auto* query  = dst->src[0];
            const auto* key    = dst->src[1];
            const size_t dim   = padded_dim(query->ne[0]);
            const size_t nq    = GGML_PAD(query->ne[1], 16) * query->ne[2] * query->ne[3];
            const size_t nk    = GGML_PAD(key->ne[1], 64) * key->ne[2] * key->ne[3];
            const size_t nc    = dim * key->ne[2] * key->ne[3];
            auto reserve       = [&](size_t size) {
                ggml_ext_vulkan_binding binding = {nullptr, buffer, bytes, size};
                bytes += GGML_PAD(size, 256);
                return binding;
            };
            q          = reserve(nq * dim);
            k          = reserve(nk * dim);
            v          = reserve(nk * dim * (quant_v ? 1 : 2));
            qs         = reserve(nq * sizeof(float));
            ks         = reserve(nk * sizeof(float));
            km         = reserve(nc * sizeof(float));
            vs         = quant_v ? reserve(2 * nc * sizeof(float)) : km;
            correction = int8 ? reserve(nk / 64 * dim * sizeof(int32_t)) : km;
        }
    };

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* data) {
        const auto& kernel = *static_cast<const Kernel*>(data);
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe_views(dst, &params) || dst->src[3] || dst->view_src || dst->ne[0] > 128 ||
            !kernel.supports(params.mode))
            return false;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || ggml_nbytes(dst) > info.max_buffer_range)
            return false;
        for (int i = 0; i < 3; ++i) {
            const auto* t = dst->src[i];
            if (t->view_offs % t->nb[0] || ggml_nbytes(t) > info.max_buffer_range - (info.buffer_alignment - 1) ||
                t->ne[2] * t->ne[3] > info.max_group_count[1])
                return false;
        }
        const auto* q = dst->src[0];
        const auto* k = dst->src[1];
        // Packing handles eight tokens per group, or 64 tokens and 16 channels for V.
        if (GGML_PAD(q->ne[1], 16) / 8 > info.max_group_count[0] ||
            GGML_PAD(k->ne[1], 64) / 8 > info.max_group_count[0])
            return false;
        return Workspace(dst, kernel, params.mode).bytes <= info.max_buffer_range;
    }

    static bool rope_chain(ggml_backend_dev_t dev, const ggml_tensor* const* nodes, const ggml_tensor* input) {
        const auto* rope = nodes[2];
        return nodes[3] == input && input->op == GGML_OP_VIEW && input->src[0] == rope && input->type == rope->type &&
               !input->view_offs && ggml_is_contiguous(input) && input->ne[0] == rope->ne[0] && input->ne[1] == rope->ne[1] &&
               ggml_nelements(input) == ggml_nelements(rope) && sd_vulkan_rope::fused_supports(dev, nodes[0], nodes[1], rope, true);
    }

    static bool use_direct_kv(const Kernel& kernel, const ggml_tensor* dst, ggml_sage_attn_mode mode) {
        // Packing B fragments for direct loads only pays off on long attention sequences.
        return kernel.depth == 32 && kernel.register_kv && (mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS) &&
               dst->src[0]->ne[1] >= 8192 && dst->src[1]->ne[1] >= 8192;
    }

    static bool use_paired_kv(const Kernel& kernel, ggml_sage_attn_mode mode) {
        return kernel.depth == 16 && kernel.register_kv && mode == GGML_SAGE_ATTN_2;
    }

    static bool pack_keys(const ggml_tensor* dst, void* data) {
        const auto& kernel = *static_cast<const Kernel*>(data);
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe_views(dst, &params) || !use_direct_kv(kernel, dst, kernel.select(params.mode)))
            return false;
        // The mean pass has only eight workgroups per KV plane. With too few
        // planes the extra rotation is slower than rereading the FP32 keys.
        const auto* key = dst->src[1];
        return key->ne[2] * key->ne[3] >= 24;
    }

    // A chunked QKV projection joins strided views of its pieces: CONT nodes under a tree of token
    // concatenations. The packing shaders read up to SAGE_PIECES (sage_pieces.glsl) of them in place.
    struct Pieces {
        static constexpr int limit = 6;
        const ggml_tensor* nodes[2 * limit - 1];
        const ggml_tensor* views[limit];
        int count = 0, pieces = 0;

        bool collect(const ggml_tensor* t, const ggml_ext_vulkan_device_info& info, int depth = 0) {
            if (!t || depth >= limit || t->type != GGML_TYPE_F32 || t->ne[0] != 128 || t->ne[3] != 1 || t->view_src)
                return false;
            if (t->op == GGML_OP_CONCAT && t->op_params[0] == 2) {
                if (!collect(t->src[0], info, depth + 1) || !collect(t->src[1], info, depth + 1))
                    return false;
            } else if (t->op == GGML_OP_CONT) {
                const auto* x = t->src[0];
                if (pieces == limit || !ggml_are_same_shape(x, t) || x->type != GGML_TYPE_F32 || x->nb[0] != 4 ||
                    x->nb[1] != 128 * 4 || x->nb[2] != 3 * x->nb[1] * x->ne[1] || !sd_vulkan_rope::bounded(x, info))
                    return false;
                views[pieces++] = x;
            } else {
                return false;
            }
            if (count == 2 * limit - 1)
                return false;
            nodes[count++] = t;
            return true;
        }
    };

    struct PieceInputs {
        ggml_ext_vulkan_binding bindings[Pieces::limit - 1];
        uint32_t ends[Pieces::limit - 1], offsets[Pieces::limit - 1];

        bool resolve(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, const Pieces& input) {
            uint32_t start = 0;
            for (int i = 0; i < Pieces::limit - 1; ++i) {
                const bool used  = i + 1 < input.pieces;
                const auto* next = input.views[used ? i + 1 : input.pieces - 1];
                bindings[i]      = {next};
                ends[i]          = UINT32_MAX;
                offsets[i]       = 0;
                if (!used)
                    continue;
                start += uint32_t(input.views[i]->ne[2]);
                ggml_ext_vulkan_buffer_info info;
                if (!service->buffer_info(e->backend, bindings + i, &info))
                    return false;
                ends[i]    = start;
                offsets[i] = info.shader_offset / 4 - start * uint32_t(next->nb[2] / 4);
            }
            return true;
        }
    };

    // The CONT and CONCAT nodes of Q, K and V, the V view, then K and Q normalization, weighting,
    // rotation and views. Only the attention output survives.
    struct SplitInputs {
        static constexpr int tail  = 2 * 4 + 1;
        static constexpr int limit = 3 * (2 * Pieces::limit - 1) + 1 + tail;
        std::vector<const ggml_tensor*> nodes;
        Pieces inputs[3];

        int count() const {
            return int(nodes.size()) + 1;
        }

        bool collect(ggml_backend_dev_t dev, const ggml_tensor* dst, const Kernel& kernel) {
            SDSageAttentionParams params;
            if (!split_enabled() || !sd_ggml_sage_attn_describe_views(dst, &params) || !use_paired_kv(kernel, kernel.select(params.mode)))
                return false;
            const auto* v = dst->src[2];
            if (v->op != GGML_OP_VIEW || v->view_offs || v->ne[3] != 1 || v->type != GGML_TYPE_F32)
                return false;
            ggml_ext_vulkan_device_info info;
            if (!api(dev)->device_info(dev, &info))
                return false;
            const ggml_tensor* chains[2][4];
            for (int i = 0; i < 3; ++i) {
                const auto* view = dst->src[i];
                const auto* join = view->src[0];
                if (i < 2) {
                    for (int j = 3; j >= 0; --j) {
                        if (!view)
                            return false;
                        chains[i][j] = view;
                        view         = view->src[0];
                    }
                    if (!rope_chain(dev, chains[i], dst->src[i]))
                        return false;
                    join = view;
                }
                if (!inputs[i].collect(join, info) || inputs[i].pieces < 2 || !ggml_is_contiguous(join))
                    return false;
                nodes.insert(nodes.end(), inputs[i].nodes, inputs[i].nodes + inputs[i].count);
            }
            const auto* values = v->src[0];
            if (v->ne[1] != values->ne[2] || v->ne[2] != values->ne[1] ||
                v->nb[0] != values->nb[0] || v->nb[1] != values->nb[2] || v->nb[2] != values->nb[1])
                return false;
            nodes.push_back(v);
            for (int i : {1, 0})
                nodes.insert(nodes.end(), chains[i], chains[i] + 4);
            return true;
        }

        bool group(ggml_cgraph* graph, int before, const std::unordered_map<const ggml_tensor*, int>& uses) const {
            for (const auto* node : nodes) {
                const auto it = uses.find(node);
                if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || it == uses.end() || it->second != 1)
                    return false;
            }
            auto** all = ggml_graph_nodes(graph);
            const std::vector<ggml_tensor*> order(all, all + before);
            for (int last = int(nodes.size()); last > 0;) {
                // RMSNorm multiplies its weight in place, so a norm, product, rotation and view move together.
                const int size = last > int(nodes.size()) - 8 ? 4 : 1;
                int i          = before - size;
                while (i >= 0 && all[i] != nodes[last - size])
                    --i;
                if (i < 0 || !std::equal(all + i, all + i + size, nodes.begin() + (last - size)) ||
                    (i + size != before && !ggml_ext_graph_delay(graph, i, size, before))) {
                    // A half moved projection would only keep more memory alive.
                    LOG_VERBOSE("SageAttention joins the chunked QKV projection: %s %s cannot move next to it",
                                ggml_op_name(nodes[last - size]->op), nodes[last - size]->name);
                    std::copy(order.begin(), order.end(), all);
                    return false;
                }
                before -= size;
                last -= size;
            }
            return true;
        }
    };

    static int match_split(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
        auto* g              = const_cast<ggml_cgraph*>(graph);
        auto** nodes         = ggml_graph_nodes(g) + first;
        const int nodes_left = ggml_graph_n_nodes(g) - first;
        int last             = 0;
        while (last < std::min(nodes_left, SplitInputs::limit) && ggml_ext_op_get(nodes[last]) != sd_ggml_sage_attn_op())
            ++last;
        if (last >= std::min(nodes_left, SplitInputs::limit) || !supports(dev, nodes[last], data))
            return 0;
        SplitInputs split;
        if (!split.collect(dev, nodes[last], *static_cast<const Kernel*>(data)) || split.count() != last + 1 ||
            !std::equal(split.nodes.begin(), split.nodes.end(), nodes))
            return 0;
        // Projection views, normalization weights and rotation matrices are read directly.
        for (const auto* node : split.nodes) {
            if (node->op != GGML_OP_CONT && node->op != GGML_OP_MUL && node->op != GGML_OP_CUSTOM)
                continue;
            for (const auto* x = node->src[node->op == GGML_OP_CONT ? 0 : 1]; x; x = x->view_src)
                if (std::find(split.nodes.begin(), split.nodes.end(), x) != split.nodes.end())
                    return 0;
        }
        return split.count();
    }

    static void optimize_rope(ggml_backend_dev_t dev, ggml_cgraph* graph, void* data) {
        auto** nodes = ggml_graph_nodes(graph);
        int total = 0, split_total = 0;
        std::unordered_map<const ggml_tensor*, int> uses;
        for (int i = 4; i < ggml_graph_n_nodes(graph); ++i) {
            const auto* dst = nodes[i];
            if (ggml_ext_op_get(dst) != sd_ggml_sage_attn_op() || !supports(dev, dst, data))
                continue;
            if (!total++) {
                for (int j = 0; j < ggml_graph_n_nodes(graph); ++j)
                    for (const auto* src : nodes[j]->src)
                        if (src)
                            ++uses[src];
            }
            SplitInputs split;
            if (split.collect(dev, dst, *static_cast<const Kernel*>(data)) && split.group(graph, i, uses)) {
                ++split_total;
                continue;
            }
            int before       = i;
            const int inputs = pack_keys(dst, data) ? 2 : 1;
            for (int input = 0; input < inputs; ++input) {
                const auto* view = dst->src[input];
                if (view->op != GGML_OP_VIEW)
                    break;
                int j = before - 1;
                while (j >= 3 && nodes[j] != view)
                    --j;
                if (j < 3 || !rope_chain(dev, nodes + j - 3, view) ||
                    (j + 1 != before && !ggml_ext_graph_delay(graph, j - 3, 4, before)))
                    break;
                before -= 4;
            }
        }
        if (total)
            LOG_VERBOSE("%s: SageAttention in this graph: %d layers, %d read the chunked QKV projection in place; run so far: %d, %d",
                        ggml_backend_dev_name(dev), total, split_total, runs.load(), split_runs.load());
    }

    static int match_rope(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 4 >= ggml_graph_n_nodes(g))
            return 0;
        auto** nodes = ggml_graph_nodes(g) + first;
        // Neither chain materializes its FP32 output. Aliases used by the other inputs must survive.
        auto independent = [nodes](const ggml_tensor* input, int count) {
            for (auto* src = input; src; src = src->view_src)
                if (std::find(nodes, nodes + count, src) != nodes + count)
                    return false;
            return true;
        };
        if (first + 8 < ggml_graph_n_nodes(g)) {
            const auto* dst = nodes[8];
            if (dst->op == GGML_OP_CUSTOM && pack_keys(dst, data) && supports(dev, dst, data) &&
                rope_chain(dev, nodes, dst->src[1]) && rope_chain(dev, nodes + 4, dst->src[0]) &&
                independent(dst->src[2], 8) && independent(nodes[4]->src[0], 4) &&
                independent(nodes[5]->src[1], 4) && independent(nodes[6]->src[1], 4))
                return 9;
        }
        const auto* dst = nodes[4];
        if (dst->op != GGML_OP_CUSTOM || !supports(dev, dst, data) || !rope_chain(dev, nodes, dst->src[0]))
            return 0;
        return independent(dst->src[1], 4) && independent(dst->src[2], 4) ? 5 : 0;
    }

    // Push constants of rms_rope_sage.comp.
    struct RopeParameters {
        uint32_t half_dim, rot_half, heads, tokens, pairs;
        uint32_t x_stride[4], pe_stride[4];
        uint32_t x_offset, pe_offset, dst_offset, interleaved;
        float eps;
        uint32_t w_offset;
        float output_scale;
        uint32_t dst_tokens;
        uint32_t ends[Pieces::limit - 1], offsets[Pieces::limit - 1];
        static constexpr uint32_t base_size = 84;
    };
    static_assert(sizeof(RopeParameters) == RopeParameters::base_size + 40, "RoPE push constant layout mismatch");

    static bool rope_parameters(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, ggml_tensor* const* nodes, const ggml_tensor* x, RopeParameters* pc) {
        const auto* pe                           = nodes[2]->src[1];
        const auto* weight                       = nodes[1]->src[1];
        const ggml_ext_vulkan_binding bindings[] = {{x}, {pe}, {weight}};
        ggml_ext_vulkan_buffer_info info[3];
        for (int i = 0; i < 3; ++i)
            if (!service->buffer_info(e->backend, bindings + i, info + i))
                return false;
        *pc          = {};
        pc->half_dim = uint32_t(x->ne[0] / 2);
        pc->rot_half = uint32_t(pe->ne[2]);
        pc->heads    = uint32_t(x->ne[1]);
        pc->tokens   = uint32_t(x->ne[2]);
        pc->pairs    = uint32_t(ggml_nelements(x) / 2);
        for (int i = 0; i < 4; ++i) {
            pc->x_stride[i]  = uint32_t(x->nb[i] / 4);
            pc->pe_stride[i] = uint32_t(pe->nb[i] / 4);
        }
        pc->x_offset  = info[0].shader_offset / 4;
        pc->pe_offset = info[1].shader_offset / 4;
        pc->w_offset  = info[2].shader_offset / 4;
        std::memcpy(&pc->interleaved, ggml_ext_op_attributes(nodes[2]), 4);
        std::memcpy(&pc->eps, nodes[0]->op_params, sizeof(pc->eps));
        return true;
    }

    // nodes: RMS norm, weight product, rotation.
    static ggml_status pack_query(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, ggml_tensor* const* nodes, ggml_ext_vulkan_binding query, ggml_ext_vulkan_binding scales, const Pieces* split) {
        using namespace sd_vulkan_shaders;
        ggml_ext_vulkan_device_info info;
        if (!service->device_info(ggml_backend_get_device(e->backend), &info))
            return GGML_STATUS_FAILED;
        const uint32_t total = uint32_t(nodes[0]->ne[2]);
        uint32_t start       = 0;
        for (int i = 0; i < (split ? split->pieces : 1); ++i) {
            const auto* x = split ? split->views[i] : nodes[0]->src[0];
            RopeParameters pc;
            if (!rope_parameters(e, service, nodes, x, &pc))
                return GGML_STATUS_FAILED;
            pc.pe_offset += start * pc.pe_stride[3];
            pc.dst_offset                            = start;
            pc.dst_tokens                            = GGML_PAD(total, 16);
            const ggml_ext_vulkan_binding bindings[] = {{x}, {nodes[2]->src[1]}, query, {nodes[1]->src[1]}, scales};
            const ggml_ext_vulkan_pipeline pipeline  = {"sd.rms_rope_sage_q.vulkan", rms_rope_sage_q, sizeof(rms_rope_sage_q),
                                                        5, RopeParameters::base_size, nullptr, 0, 32, true};
            const uint32_t groups[]                  = {(pc.heads + 3) / 4, std::min(pc.tokens, info.max_group_count[1]),
                                                        std::min(uint32_t(x->ne[3]), info.max_group_count[2])};
            auto status                              = service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            start += pc.tokens;
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status pack_key(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, ggml_tensor* const* nodes, ggml_ext_vulkan_binding key, ggml_ext_vulkan_binding scales, ggml_ext_vulkan_binding mean, ggml_ext_vulkan_binding partial, const Pieces* split) {
        using namespace sd_vulkan_shaders;
        const auto* x = split ? split->views[0] : nodes[0]->src[0];
        RopeParameters pc;
        PieceInputs pieces = {};
        if (!rope_parameters(e, service, nodes, x, &pc) || (split && !pieces.resolve(e, service, *split)))
            return GGML_STATUS_FAILED;
        pc.tokens     = uint32_t(nodes[0]->ne[2]);
        pc.dst_tokens = GGML_PAD(pc.tokens, 64);
        std::memcpy(pc.ends, pieces.ends, sizeof(pc.ends));
        std::memcpy(pc.offsets, pieces.offsets, sizeof(pc.offsets));
        const uint32_t planes = uint32_t(x->ne[1] * x->ne[3]);
        const uint32_t size   = split ? uint32_t(sizeof(pc)) : RopeParameters::base_size;
        const uint32_t extra  = split ? Pieces::limit - 1 : 0;
        const auto dispatch   = [&](const char* name, const auto& plain, const auto& chunked, std::vector<ggml_ext_vulkan_binding> bindings, uint32_t width) {
            const ggml_ext_vulkan_pipeline pipeline = {name, split ? chunked : plain, split ? sizeof(chunked) : sizeof(plain),
                                                       uint32_t(bindings.size()) + extra, size, nullptr, 0, 32, true};
            bindings.insert(bindings.end(), pieces.bindings, pieces.bindings + extra);
            const uint32_t groups[] = {width, planes, 1};
            return service->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
        };
        const ggml_ext_vulkan_binding pe = {nodes[2]->src[1]}, weight = {nodes[1]->src[1]};
        auto status = dispatch("sd.rms_rope_sage_sums.vulkan", rms_rope_sage_sums, rms_rope_sage_sums_split, {{x}, pe, partial, weight}, 8);
        if (status != GGML_STATUS_SUCCESS)
            return status;
        const ggml_ext_vulkan_pipeline reduce = {"sd.sage_mean.vulkan", sage_mean, sizeof(sage_mean), 2, sizeof(pc.tokens), nullptr, 0, 32, true};
        const ggml_ext_vulkan_binding stats[] = {partial, mean};
        const uint32_t grid[]                 = {1, planes, 1};
        status                                = service->dispatch(e->backend, &reduce, stats, &pc.tokens, grid);
        if (status != GGML_STATUS_SUCCESS)
            return status;
        return dispatch("sd.rms_rope_sage_k.vulkan", rms_rope_sage_k, rms_rope_sage_k_split, {{x}, pe, key, weight, scales, mean}, pc.dst_tokens / 8);
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void* data) {
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe_views(nodes[count - 1], &params))
            return GGML_STATUS_FAILED;
        *bytes = Workspace(nodes[count - 1], *static_cast<const Kernel*>(data), params.mode).bytes;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* data) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[count - 1];
        SDSageAttentionParams params;
        if (!e->workspace || !sd_ggml_sage_attn_describe_views(dst, &params))
            return GGML_STATUS_FAILED;
        const auto* q         = dst->src[0];
        const auto* k         = dst->src[1];
        const auto& kernel    = *static_cast<const Kernel*>(data);
        const auto mode       = kernel.select(params.mode);
        const bool native_fp8 = mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS;
        const bool direct_kv  = use_direct_kv(kernel, dst, mode);
        const bool paired_kv  = use_paired_kv(kernel, mode);
        const float fp8_max   = mode == GGML_SAGE_ATTN_2 ? 448.f : mode == GGML_SAGE_ATTN_2_PLUS_PLUS ? 2.25f
                                                                                                      : 0.f;
        const bool quant_v    = fp8_max > 0.f || mode == GGML_SAGE_ATTN_INT8;
        const Workspace w(dst, kernel, mode, e->workspace);
        const uint32_t dim                     = uint32_t(dst->ne[0]);
        const uint32_t padded                  = padded_dim(dim);
        const ggml_ext_vulkan_binding packed[] = {w.q, w.k, w.v};
        const ggml_ext_vulkan_binding aux[]    = {w.qs, w.ks, w.correction};
        const bool split                       = nodes[0]->op == GGML_OP_CONT;
        SplitInputs pieces;
        if (split && !pieces.collect(ggml_backend_get_device(e->backend), dst, kernel))
            return GGML_STATUS_FAILED;
        ++runs;
        split_runs += split;
        if (count > 1) {
            auto status = pack_query(e, service, nodes + count - 5, w.q, w.qs, split ? pieces.inputs : nullptr);
            if (status != GGML_STATUS_SUCCESS)
                return status;
        }
        if (count >= 9) {
            // V is packed last. Its padded storage holds eight FP32 sums per key channel.
            auto status = pack_key(e, service, nodes + count - 9, w.k, w.ks, w.km, w.v, split ? pieces.inputs + 1 : nullptr);
            if (status != GGML_STATUS_SUCCESS)
                return status;
        }
        const int packed_inputs = count >= 9 ? 2 : (count - 1) / 4;
        for (int i = packed_inputs; i < 3; ++i) {
            const auto* t                       = dst->src[i];
            const auto* first                   = split ? pieces.inputs[i].views[0] : t;
            const ggml_ext_vulkan_binding input = {first};
            ggml_ext_vulkan_buffer_info info;
            if (!service->buffer_info(e->backend, &input, &info))
                return GGML_STATUS_FAILED;
            struct PackParams {
                uint32_t dim, tokens, heads, offset;
                uint32_t token_stride, head_stride, batch_stride;
                float v_scale, fp8_max;
                uint32_t ends[Pieces::limit - 1], offsets[Pieces::limit - 1];
            };
            PackParams pc = {dim, uint32_t(t->ne[1]), uint32_t(t->ne[2]), uint32_t(info.shader_offset / t->nb[0]), uint32_t(t->nb[1] / t->nb[0]), uint32_t(t->nb[2] / t->nb[0]), uint32_t(t->nb[3] / t->nb[0]), params.v_scale, fp8_max, {}, {}};
            PieceInputs extra;
            if (split) {
                if (!extra.resolve(e, service, pieces.inputs[i]))
                    return GGML_STATUS_FAILED;
                pc.token_stride = uint32_t(first->nb[2] / sizeof(float));
                std::memcpy(pc.ends, extra.ends, sizeof(pc.ends));
                std::memcpy(pc.offsets, extra.offsets, sizeof(pc.offsets));
            }
            const uint32_t pc_size     = split ? uint32_t(sizeof(pc)) : uint32_t(offsetof(PackParams, ends));
            const uint32_t extra_count = split ? Pieces::limit - 1 : 0;
            const bool key             = i == 1;
            const bool value           = i == 2;
            const uint32_t kv_depth    = (paired_kv || direct_kv) && i != 0 ? kernel.depth : 0;
            const uint32_t constants[] = {t->type == GGML_TYPE_F16, key || (value && quant_v), padded, kv_depth};
            const uint32_t planes      = uint32_t(t->ne[2] * t->ne[3]);
            const auto stats           = value ? w.vs : w.km;
            if (key || (value && quant_v)) {
                const uint32_t stats_constants[]              = {constants[0], value, padded};
                const ggml_ext_vulkan_pipeline pipeline       = {"sd.sage_stats.vulkan", split ? sage_stats_split : sage_stats, split ? sizeof(sage_stats_split) : sizeof(sage_stats),
                                                                 2 + extra_count, pc_size, stats_constants, 3, 0, false};
                std::vector<ggml_ext_vulkan_binding> bindings = {input, stats};
                bindings.insert(bindings.end(), extra.bindings, extra.bindings + extra_count);
                const uint32_t groups[] = {(dim + 31) / 32, planes, 1};
                auto status             = service->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }

            std::vector<ggml_ext_vulkan_binding> bindings = {input, stats, packed[i], aux[i]};
            bindings.insert(bindings.end(), extra.bindings, extra.bindings + extra_count);
            ggml_ext_vulkan_pipeline pipeline = {"sd.sage_pack_qk.vulkan", sage_pack_qk, sizeof(sage_pack_qk), 4, pc_size, constants, 4, 32, true};
            if (split) {
                pipeline = {"sd.sage_pack_v_fp8_split.vulkan", sage_pack_v_fp8_split, sizeof(sage_pack_v_fp8_split), 4 + extra_count, pc_size, constants, 4, 32, true};
            } else if (value) {
                pipeline.name       = native_fp8 ? "sd.sage_pack_v_fp8.vulkan" : "sd.sage_pack_v.vulkan";
                pipeline.spirv      = native_fp8 ? sage_pack_v_fp8 : sage_pack_v;
                pipeline.spirv_size = native_fp8 ? sizeof(sage_pack_v_fp8) : sizeof(sage_pack_v);
            }
            const uint32_t tokens   = GGML_PAD(pc.tokens, i == 0 ? 16 : 64);
            const uint32_t groups[] = {value ? tokens / 64 * (padded / 16) : tokens / 8, planes, 1};
            auto status             = service->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
            if (status != GGML_STATUS_SUCCESS)
                return status;
        }

        struct AttentionParams {
            uint32_t dim, queries, keys, heads, queries_per_kv;
            float scale, v_scale;
        };
        const AttentionParams pc                 = {dim, uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2]), uint32_t(q->ne[2] / k->ne[2]),
                                                    params.scale, params.v_scale};
        const uint32_t constants[]               = {padded, kernel.interleaved, kernel.register_p, paired_kv};
        const uint32_t constant_count            = native_fp8 ? (kernel.depth == 16 ? 4u : 3u) : 2u;
        const ggml_ext_vulkan_binding bindings[] = {w.q, w.k, w.v, w.qs, w.ks, w.vs, w.correction, {dst}};
        const uint32_t rows                      = direct_kv ? 128 : 64;
        const uint32_t groups[]                  = {(pc.queries + rows - 1) / rows, uint32_t(q->ne[2] * q->ne[3]), 1};
        auto dispatch                            = [&](const char* name, const auto& k16, const auto& k32) {
            const ggml_ext_vulkan_pipeline pipeline = {name, kernel.depth == 32 ? k32 : k16, kernel.depth == 32 ? sizeof(k32) : sizeof(k16),
                                                       8, sizeof(pc), constants, constant_count, 32, true};
            return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        };
        switch (mode) {
            case GGML_SAGE_ATTN_INT8:
                return dispatch("sd.sage_int8.vulkan", sage_cm1_k16_int8, sage_cm1_k32_int8);
            case GGML_SAGE_ATTN_1:
                return dispatch("sd.sage1.vulkan", sage_cm1_k16, sage_cm1_k32);
            case GGML_SAGE_ATTN_2:
                if (direct_kv)
                    return dispatch("sd.sage2_direct.vulkan", sage_cm1_k16_fp8, sage_cm1_k32_fp8_direct);
                return dispatch("sd.sage2.vulkan", sage_cm1_k16_fp8, sage_cm1_k32_fp8);
            case GGML_SAGE_ATTN_2_PLUS_PLUS:
                if (direct_kv)
                    return dispatch("sd.sage2pp_direct.vulkan", sage_cm1_k16_fp8_half, sage_cm1_k32_fp8_half_direct);
                return dispatch("sd.sage2pp.vulkan", sage_cm1_k16_fp8_half, sage_cm1_k32_fp8_half);
            default:
                return GGML_STATUS_FAILED;
        }
    }

    static std::mutex kernels_mutex;
    static std::map<ggml_backend_dev_t, Kernel> kernels;

    static void register_kernel(ggml_backend_t backend) {
        using namespace sd_vulkan_shaders;
        auto dev            = ggml_backend_get_device(backend);
        const auto* service = api(dev);
        ggml_ext_vulkan_device_info info;
        if (!service || sizeof(sage_cm1_probe) <= 4 || !service->device_info(dev, &info) ||
            !info.float16 || !info.full_subgroups || !info.subgroup_shuffle || !info.subgroup_size_control ||
            info.subgroup_min_size > 32 || info.subgroup_max_size < 32 || info.max_group_invocations < 256 ||
            info.max_group_size[0] < 256 || info.buffer_alignment > 256)
            return;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        constexpr uint32_t shared_bytes = 128 * (8 + 1) * 16 + 4 * 16 * 72 * sizeof(ggml_fp16_t);
        if (!compute || !compute->properties(dev, &properties) || !properties.subgroup_arithmetic || properties.shared_memory < shared_bytes)
            return;

        bool k16 = false, k32 = false, fp16 = false;
        uint32_t fp8 = 0, fp8_half = 0;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (prop.flexible || prop.workgroup_scope || prop.saturating || prop.m != 16 || prop.n != 16 ||
                prop.a != prop.b || prop.accumulator != prop.result)
                continue;
            if (prop.a == GGML_TYPE_I8 && prop.result == GGML_TYPE_I32) {
                k16 |= prop.k == 16;
                k32 |= prop.k == 32;
            }
            fp16 |= prop.a == GGML_TYPE_F16 && prop.result == GGML_TYPE_F32 && prop.k == 16;
            if (prop.a == GGML_TYPE_F8_E4M3 && sizeof(sage_pack_v_fp8) > 4 && (prop.k == 16 || prop.k == 32)) {
                if (prop.result == GGML_TYPE_F32)
                    fp8 |= prop.k;
                if (prop.result == GGML_TYPE_F16)
                    fp8_half |= prop.k;
            }
        }
        if ((!k16 && !k32) || !fp16)
            return;
        const auto bits = probe(backend, {"sd.sage_cm1_probe.vulkan", sage_cm1_probe, sizeof(sage_cm1_probe), 1, 0, nullptr, 0, 32, true});
        if (!(k32 && bits == 1) && !(k16 && (bits == 2 || bits == 4))) {
            LOG_VERBOSE("%s: unsupported cooperative matrix layout for SageAttention", ggml_backend_name(backend));
            return;
        }
        const uint32_t depth = bits == 1 ? 32 : 16;
        uint32_t fragments   = 0;
        if (((fp8 | fp8_half) & depth) && bits != 4) {
            const ggml_ext_vulkan_pipeline pipeline = {"sd.sage_fp8_probe.vulkan", depth == 32 ? sage_fp8_probe_k32 : sage_fp8_probe_k16,
                                                       depth == 32 ? sizeof(sage_fp8_probe_k32) : sizeof(sage_fp8_probe_k16),
                                                       1, 0, nullptr, 0, 32, true};
            fragments                               = probe(backend, pipeline);
        }
        auto* kernel = &kernels.emplace(dev, Kernel{depth, bits == 4, (fp8 & depth) != 0, (fp8_half & depth) != 0,
                                                    (fragments & 1) != 0, fragments == 3})
                            .first->second;
        if (kernel->register_p)
            LOG_VERBOSE("%s: SageAttention FP8 register layout matched, K and V %s", ggml_backend_name(backend), kernel->register_kv ? "too" : "not");
        LOG_VERBOSE("%s: SageAttention and INT8, cooperative matrix 16x16x%u, sage selects %s, native FP8 accumulation FP32=%d FP16=%d",
                    ggml_backend_name(backend), depth, kernel->fp8_half ? "sage2++" : kernel->fp8 ? "sage2"
                                                                                                  : "sage1",
                    kernel->fp8, kernel->fp8_half);
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sage_attn.vulkan.v3";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sage_attn_op();
        desc.priority             = 100;
        desc.user_data            = kernel;
        desc.supports             = supports;
        desc.prepare              = prepare;
        desc.execute              = execute;
        desc.destroy              = destroy;
        if (!info.fusion_disabled && !properties.graph_optimization_disabled)
            desc.optimize = optimize_rope;
        GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
        if (desc.optimize) {
            desc.name      = "sd.rms_rope_sage_attn.vulkan.v1";
            desc.op        = GGML_OP_RMS_NORM;
            desc.custom_op = nullptr;
            desc.priority  = 300;
            desc.supports  = nullptr;
            desc.optimize  = nullptr;
            desc.match     = match_rope;
            GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
            desc.name  = "sd.split_sage_attn.vulkan.v1";
            desc.op    = GGML_OP_CONT;
            desc.match = match_split;
            GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
        }
    }
}

bool sd_ggml_register_vulkan_sage(ggml_backend_t backend) {
    static std::map<ggml_backend_dev_t, bool> registered;
    std::lock_guard<std::mutex> lock(sd_vulkan_sage::kernels_mutex);
    auto device     = ggml_backend_get_device(backend);
    const auto done = registered.emplace(device, false);
    if (done.second) {
        sd_vulkan_sage::register_kernel(backend);
        done.first->second = sd_vulkan_sage::kernels.count(device) != 0;
    }
    return done.first->second;
}

bool sd_ggml_vulkan_sage_reads_chunks(ggml_backend_t backend) {
    using namespace sd_vulkan_sage;
    std::lock_guard<std::mutex> lock(kernels_mutex);
    const auto it = kernels.find(ggml_backend_get_device(backend));
    return it != kernels.end() && split_enabled() && use_paired_kv(it->second, it->second.select(GGML_SAGE_ATTN_AUTO));
}
