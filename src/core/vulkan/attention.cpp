#include "attention_cm1_amd.h"
#include "attention_cm1_probe.h"
#include "attention_cm1_unrolled_128.h"
#include "attention_cm1_unrolled_64.h"
#include "attention_cm1_wave64.h"
#include "attention_pack_v.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "ggml-cpp.h"
#include "ggml-ext-vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <optional>

// Port of leejet/stable-diffusion.cpp #2647 and #2692 (src/core/vulkan/attention.cpp), flash attention part.
namespace sd_vulkan_attention {
    struct Parameters {
        uint32_t queries, keys, queries_per_kv;
        float scale;
        uint32_t mask_stride, mask_heads;
        float output_scale;
        uint32_t heads, first_head;
    };

    static uint32_t key_tile(int64_t dim) {
        return dim > 128 ? 32 : 64;
    }

    static bool supported_dim(int64_t dim) {
        return dim == 40 || dim == 52 || dim == 64 || dim == 72 || dim == 80 || dim == 96 ||
               dim == 120 || dim == 128 || dim == 160 || dim == 256 || dim == 320;
    }

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool available(ggml_backend_dev_t dev, int64_t dim = 128) {
        const auto* service = api(dev);
        if (!service || sizeof(sd_vulkan_shaders::attention_cm1_amd) <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        ggml_ext_vulkan_device_info info;
        if (!service->device_info(dev, &info) || !info.float16 || !info.full_subgroups || !info.subgroup_shuffle ||
            !info.subgroup_size_control || info.subgroup_min_size > 32 || info.subgroup_max_size < 32 ||
            info.max_group_size[0] < 256 || info.max_group_size[1] < 8 || info.max_group_invocations < 256)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        if (!compute || !compute->properties(dev, &properties) || !properties.subgroup_arithmetic ||
            properties.shared_memory < key_tile(dim) * (GGML_PAD(dim, 16) / 8 + 1) * 16)
            return false;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F32 && prop.result == GGML_TYPE_F32 &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    // Bit assignments shared by the probe and the attention specialization constants.
    enum : uint32_t {
        packed_b      = 1,
        interleaved_b = 2,
        replicated_b  = 4,
        packed_c      = 8,
        interleaved_c = 16,
        packed_a      = 32,
        packed_wave64 = 64,
    };

    struct Layout {
        uint32_t input, accumulator;
        bool packed_keys = false;
        bool wave64      = false;
        // AMD's own driver crashes while it compiles cooperative matrix arrays (ggml-org/llama.cpp #32466).
        bool unrolled = false;
    };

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

    static uint32_t probe_wave(ggml_backend_t backend, uint32_t wave) {
        using namespace sd_vulkan_shaders;
        return probe(backend, {"sd.attention_cm1_probe.vulkan", attention_cm1_probe,
                               sizeof(attention_cm1_probe), 1, 0, &wave, 1, wave, true});
    }

    static std::optional<Layout> probe_layout(ggml_backend_t backend) {
        const auto bits = probe_wave(backend, 32);
        if (bits == (packed_a | packed_b | packed_c)) {
            const auto dev = ggml_backend_get_device(backend);
            ggml_ext_vulkan_device_info info;
            const bool paired = sizeof(sd_vulkan_shaders::attention_cm1_wave64) > 4 && api(dev)->device_info(dev, &info) &&
                                info.subgroup_max_size >= 64 && probe_wave(backend, 64) == packed_wave64;
            return Layout{packed_b, packed_c, true, paired};
        }
        const uint32_t input       = bits & (packed_b | interleaved_b | replicated_b);
        const uint32_t accumulator = bits & (packed_c | interleaved_c);
        if (!input || !accumulator)
            return std::nullopt;
        return Layout{input, accumulator};
    }

    static size_t packed_bytes(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) * GGML_PAD(size_t(v->ne[0]), 16) * v->ne[2] * sizeof(ggml_fp16_t);
    }

    static size_t pack_groups(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) / 32 * ((v->ne[0] + 31) / 32);
    }

    static bool pack_kv(ggml_backend_dev_t dev, const ggml_tensor* dst, const Layout& layout) {
        const auto dim = dst->src[0]->ne[0];
        // The packer writes full 32-channel tiles. Above 256 channels the direct
        // fragment path was slower than shared staging on Wave32.
        if (!layout.packed_keys || dst->src[3] || dim % 32 || dim > 256)
            return false;
        const auto bytes = packed_bytes(dst->src[2]);
        ggml_ext_vulkan_device_info info;
        return api(dev)->device_info(dev, &info) && bytes % info.buffer_alignment == 0 &&
               bytes <= info.max_buffer_range / 2 && bytes <= ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) / 2;
    }

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* user_data) {
        if (static_cast<const Layout*>(user_data)->unrolled && dst->src[0]->ne[0] != 64 && dst->src[0]->ne[0] != 128)
            return false;
        const auto* q    = dst->src[0];
        const auto* k    = dst->src[1];
        const auto* v    = dst->src[2];
        const auto* mask = dst->src[3];
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
                     mask->ne[2] <= 0 || q->ne[2] % mask->ne[2] != 0 || mask->ne[3] != 1))
            return false;
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        if (dst->src[4] || dst->src[5] || !std::isfinite(params[0]) || params[1] != 0.f || params[2] != 0.f ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            dst->type != GGML_TYPE_F32 || dst->view_src || !supported_dim(q->ne[0]) || k->ne[0] != q->ne[0] ||
            q->ne[1] < 512 || k->ne[1] < 512 || q->ne[3] != 1 || k->ne[3] != 1 ||
            !ggml_are_same_shape(k, v) || k->ne[2] <= 0 || q->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0)
            return false;
        ggml_ext_vulkan_device_info info;
        if ((q->ne[0] == 320 && !available(dev, 320)) || !api(dev)->device_info(dev, &info) ||
            (q->ne[1] + 127) / 128 > info.max_group_count[0] ||
            pack_groups(v) > info.max_group_count[0] || q->ne[2] > info.max_group_count[1] ||
            packed_bytes(v) > info.max_buffer_range)
            return false;
        for (const auto* t : {q, k, v, dst, mask}) {
            if (!t)
                continue;
            if (!ggml_is_contiguous(t) || ggml_nbytes(t) > info.max_buffer_range)
                return false;
            size_t offset = 0;
            while (!t->data && t->view_src) {
                offset += t->view_offs;
                t = t->view_src;
            }
            if ((reinterpret_cast<uintptr_t>(t->data) + offset) % info.buffer_alignment)
                return false;
        }
        return true;
    }

    static int match_scale(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* attn  = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (scale->op != GGML_OP_SCALE || scale->src[0] != attn || scale->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(scale, attn) || !ggml_is_contiguous(scale) || scale->view_src || scale->data || scale->buffer ||
            !supports(dev, attn, user_data) || !pack_kv(dev, attn, *static_cast<const Layout*>(user_data)))
            return 0;
        ggml_ext_vulkan_device_info info;
        float params[2];
        std::memcpy(params, scale->op_params, sizeof(params));
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            !std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        return 2;
    }

    // The packed copy of V (and K) is made for a few heads at a time, so that the workspace stays small next to the
    // tensors of a long sequence. SD_VULKAN_CM1_ATTN_WORKSPACE_MB sets the limit, 0 packs all heads at once.
    static int64_t kv_heads_per_pass(const ggml_tensor* v, bool tiled) {
        static const size_t limit = [] {
            const char* value = std::getenv("SD_VULKAN_CM1_ATTN_WORKSPACE_MB");
            return size_t(value ? std::max(0, std::atoi(value)) : 32) << 20;
        }();
        const size_t head = packed_bytes(v) / v->ne[2] * (tiled ? 2 : 1);
        return limit == 0 ? v->ne[2] : std::clamp<int64_t>(int64_t(limit / head), 1, v->ne[2]);
    }

    static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int, void**, size_t* bytes, void* user_data) {
        const auto& layout = *static_cast<const Layout*>(user_data);
        const auto* v      = nodes[0]->src[2];
        const bool tiled   = pack_kv(ggml_backend_get_device(backend), nodes[0], layout);
        *bytes             = packed_bytes(v) / v->ne[2] * kv_heads_per_pass(v, tiled) * (tiled ? 2 : 1);
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[0];
        const auto* q       = dst->src[0];
        const auto* k       = dst->src[1];
        const auto* v       = dst->src[2];
        const auto* mask    = dst->src[3];
        Parameters pc       = {uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2] / k->ne[2]), 0.f,
                         mask ? uint32_t(mask->ne[1]) : 0u, mask ? uint32_t(mask->ne[2]) : 1u, 1.f, uint32_t(q->ne[2]), 0u};
        if (count == 2)
            std::memcpy(&pc.output_scale, nodes[1]->op_params, sizeof(float));
        std::memcpy(&pc.scale, dst->op_params, sizeof(pc.scale));
        const auto& layout                            = *static_cast<const Layout*>(user_data);
        const bool tiled                              = pack_kv(ggml_backend_get_device(e->backend), dst, layout);
        const uint32_t constants[]                    = {uint32_t(q->ne[0]), key_tile(q->ne[0]), layout.input, layout.accumulator, mask ? 1u : 0u, tiled ? 1u : 0u};
        const uint32_t pack_constants[]               = {constants[0], constants[1], uint32_t(tiled)};
        const int64_t kv_heads                        = kv_heads_per_pass(v, tiled);
        const size_t packed_size                      = packed_bytes(v) / v->ne[2] * kv_heads;
        const ggml_ext_vulkan_binding keys            = tiled ? ggml_ext_vulkan_binding{nullptr, e->workspace, packed_size, packed_size}
                                                              : ggml_ext_vulkan_binding{k};
        const ggml_ext_vulkan_binding packed          = {nullptr, e->workspace, 0, packed_size};
        const ggml_ext_vulkan_binding pack_bindings[] = {{v}, packed, {k}, tiled ? keys : packed};
        const ggml_ext_vulkan_pipeline pack           = {"sd.attention_pack_v.vulkan", attention_pack_v, sizeof(attention_pack_v),
                                                         4, 2 * sizeof(uint32_t), pack_constants, 3, 0, false};
        const ggml_ext_vulkan_binding bindings[]      = {{q}, keys, packed, {nodes[count - 1]}, {mask ? mask : k}};
        ggml_ext_vulkan_pipeline pipeline             = tiled && layout.wave64
                                                            ? ggml_ext_vulkan_pipeline{"sd.attention_cm1_wave64.vulkan", attention_cm1_wave64, sizeof(attention_cm1_wave64),
                                                                           4, sizeof(pc), constants, 2, 64, true}
                                                            : ggml_ext_vulkan_pipeline{"sd.attention_cm1_amd.vulkan", attention_cm1_amd, sizeof(attention_cm1_amd),
                                                                           5, sizeof(pc), constants, 6, 32, true};
        if (layout.unrolled) {
            const bool wide     = q->ne[0] == 128;
            pipeline.name       = wide ? "sd.attention_cm1_unrolled_128.vulkan" : "sd.attention_cm1_unrolled_64.vulkan";
            pipeline.spirv      = wide ? attention_cm1_unrolled_128 : attention_cm1_unrolled_64;
            pipeline.spirv_size = wide ? sizeof(attention_cm1_unrolled_128) : sizeof(attention_cm1_unrolled_64);
        }
        for (int64_t first = 0; first < v->ne[2]; first += kv_heads) {
            const uint32_t heads     = uint32_t(std::min(kv_heads, v->ne[2] - first));
            const uint32_t pack_pc[] = {pc.keys, uint32_t(first)};
            const uint32_t grid[]    = {uint32_t(pack_groups(v)), heads, 1};
            const ggml_status status = service->dispatch(e->backend, &pack, pack_bindings, pack_pc, grid);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            pc.first_head              = uint32_t(first) * pc.queries_per_kv;
            const uint32_t groups[]    = {(pc.queries + 127) / 128, heads * pc.queries_per_kv, 1};
            const ggml_status attended = service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
            if (attended != GGML_STATUS_SUCCESS)
                return attended;
        }
        return GGML_STATUS_SUCCESS;
    }
}

static std::mutex attention_mutex;
static std::map<ggml_backend_dev_t, sd_vulkan_attention::Layout> attention_layouts;

bool sd_ggml_vulkan_attention_registered(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(attention_mutex);
    return attention_layouts.count(ggml_backend_get_device(backend)) != 0;
}

void sd_ggml_register_vulkan_attention(ggml_backend_t backend) {
    using namespace sd_vulkan_attention;
    auto device = ggml_backend_get_device(backend);
    if (!available(device) || std::getenv("SD_VULKAN_DISABLE_CM1_ATTN"))
        return;
    std::optional<Layout> probed;
    try {
        probed = probe_layout(backend);
    } catch (const std::exception& error) {
        LOG_WARN("%s: CM1 attention probe failed: %s", ggml_backend_name(backend), error.what());
    }
    if (!probed) {
        LOG_VERBOSE("%s: unsupported CM1 fragment layout, using native attention", ggml_backend_name(backend));
        return;
    }
    if (!sd_backend_is_radv(device)) {
        // Only the RDNA3 layout was run on that driver.
        if (probed->input != replicated_b || probed->accumulator != interleaved_c) {
            LOG_VERBOSE("%s: CM1 attention was not tested with this driver and card, using native attention", ggml_backend_name(backend));
            return;
        }
        probed->unrolled = true;
    }
    // One entry per device, kept for the registered kernel's user_data: fragment ordering is driver-defined, even for
    // the same physical GPU.
    std::lock_guard<std::mutex> lock(attention_mutex);
    auto* layout = &attention_layouts.insert_or_assign(device, *probed).first->second;
    LOG_VERBOSE("%s: CM1 attention Wave32, input=%s, accumulator=%s, paired Wave64=%s, matrix arrays=%s", ggml_backend_name(backend),
                layout->input == packed_b ? "packed" : layout->input == interleaved_b ? "interleaved"
                                                                                      : "replicated",
                layout->accumulator == packed_c ? "packed" : "interleaved", layout->wave64 ? "yes" : "no", layout->unrolled ? "no" : "yes");
    ggml_ext_kernel_desc desc = {};
    desc.user_data            = layout;
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.attention_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_FLASH_ATTN_EXT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.match                = match_scale;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
