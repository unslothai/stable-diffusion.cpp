#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "ggml-ext-vulkan.h"
#include "mul_mat_f16_cm1_amd.h"
#include "mul_mat_f16_cm1_unrolled.h"
#include "pack_f16.h"
#include "rms_pack_f16.h"
#include "shaders/rms_limits.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <numeric>
#include <unordered_set>

// Port of leejet/stable-diffusion.cpp #2711 (src/core/vulkan/bf16.cpp), the FP16 weights only.

namespace sd_vulkan_f16 {
    constexpr uint32_t tile_size = 128;

    static std::mutex devices_mutex;
    static std::unordered_set<ggml_backend_dev_t> devices;  // with the kernel registered

    struct Parameters {
        uint32_t cols, rows, k;
    };

    // How the shader is built for a device, the registered kernel's user_data.
    struct Config {
        bool large_tile = false, rms_pack = false;
        // Panels of 32 instead of 64 values of K, for drivers with 32 KiB of shared memory (AMD's own, Windows).
        bool small_panel = false;
        // AMD's own driver crashes while it compiles cooperative matrix arrays (ggml-org/llama.cpp #32466).
        bool unrolled = false;
    };

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool available(ggml_backend_dev_t dev, Config* config) {
        if (sizeof(sd_vulkan_shaders::mul_mat_f16_cm1_amd) <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        const auto* service = api(dev);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(dev, &info) || !info.full_subgroups || !info.subgroup_size_control ||
            info.subgroup_min_size > 64 || info.subgroup_max_size < 64 ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        // Two padded 128x32 panels plus two FP16 tiles per wave. 128x64 panels need 40 KiB.
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < 24 * 1024 ||
            !info.float16)
            return false;
        config->small_panel = properties.shared_memory < 40 * 1024;
        config->unrolled    = !sd_backend_is_radv(dev);
        config->rms_pack    = sizeof(sd_vulkan_shaders::rms_pack_f16) > 4 && properties.subgroup_arithmetic &&
                              info.subgroup_min_size >= 32 && info.subgroup_max_size <= 64 &&
                              info.max_group_size[0] >= SD_RMS_THREADS && info.max_group_invocations >= SD_RMS_THREADS;
        // 128x64 activation and 256x64 weight panels with row padding, plus 8 KiB of scratch.
        config->large_tile = info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 &&
                             properties.shared_memory >= 62 * 1024;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F16 && prop.result == GGML_TYPE_F16 &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        const auto* w = dst->src[0];
        const auto* x = dst->src[1];
        if (!w || !x || dst->src[2] || w->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] || x->ne[1] != dst->ne[1] ||
            w->ne[0] % 32 || w->ne[1] % tile_size)
            return false;
        // Written by ggml_prec_set_acc and ggml_prec_set_src(dst, prec, 1).
        const int32_t acc = dst->op_params[0], prec = dst->op_params[3];
        if ((prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F16) || (acc != GGML_PREC_UNDEFINED && acc != GGML_PREC_F16))
            return false;
        // Leave underfilled grids to native split-K to preserve the FP16 reduction order.
        constexpr int64_t min_full_tiles = 128;
        if ((dst->ne[0] / tile_size) * (dst->ne[1] / tile_size) < min_full_tiles)
            return false;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || w->ne[1] / tile_size > info.max_group_count[0] ||
            (w->ne[0] / 4 + 255) / 256 > info.max_group_count[0] || x->ne[1] > info.max_group_count[1])
            return false;
        for (const auto* t : {w, x, dst}) {
            if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_nbytes(t) > info.max_buffer_range)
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

    static bool can_extend(ggml_cgraph* g, int index) {
        const auto* node = ggml_graph_node(g, index);
        return index + 1 < ggml_graph_n_nodes(g) && (ggml_graph_node(g, index + 1)->flags & GGML_TENSOR_FLAG_COMPUTE) &&
               !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_graph_use_count(g, node) == 1;
    }

    static bool plain_swiglu(const ggml_tensor* glu, const ggml_tensor* input, const ggml_ext_vulkan_device_info& info) {
        return glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
               glu->src[0] == input && !glu->src[1] && !glu->op_params[1] && !glu->view_src &&
               glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_is_matrix(glu) &&
               glu->ne[0] == input->ne[0] / 2 && glu->ne[1] == input->ne[1] &&
               reinterpret_cast<uintptr_t>(glu->data) % info.buffer_alignment == 0;
    }

    // A projection can end at the matmul itself, a bias, a SwiGLU, or a scaled residual.
    static int projection_length(ggml_cgraph* g, int first, const ggml_ext_vulkan_device_info& info, bool allow_glu) {
        const auto* mat = ggml_graph_node(g, first);
        if (first + 1 >= ggml_graph_n_nodes(g) || ggml_graph_use_count(g, mat) != 1)
            return 1;
        const auto* out = ggml_graph_node(g, first + 1);
        if (out->src[0] != mat || !(out->flags & GGML_TENSOR_FLAG_COMPUTE))
            return 1;
        // An in-place final add propagates its output flag to the matmul.
        if ((mat->flags & GGML_TENSOR_FLAG_OUTPUT) && out->view_src != mat)
            return 1;
        if (allow_glu && plain_swiglu(out, mat, info))
            return 2;
        const auto* bias = out->src[1];
        if (!bias || bias->view_src || reinterpret_cast<uintptr_t>(bias->data) % info.buffer_alignment ||
            reinterpret_cast<uintptr_t>(out->data) % info.buffer_alignment)
            return 1;
        if (out->op != GGML_OP_ADD || (out->view_src && out->view_src != mat) || bias->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(bias) || bias->ne[0] != mat->ne[0] || ggml_nelements(bias) != mat->ne[0])
            return 1;
        if ((mat->flags & GGML_TENSOR_FLAG_OUTPUT) || !can_extend(g, first + 1))
            return 2;
        const auto* mul = ggml_graph_node(g, first + 2);
        if (allow_glu && plain_swiglu(mul, out, info))
            return 3;
        if (mul->op != GGML_OP_MUL || mul->src[0] != out || mul->view_src || !can_extend(g, first + 2))
            return 2;
        const auto* add = ggml_graph_node(g, first + 3);
        if (add->op != GGML_OP_ADD || add->src[1] != mul || add->view_src || !ggml_are_same_shape(mul->src[1], bias) ||
            !ggml_are_same_shape(add->src[0], mat) || !ggml_are_same_shape(add, mat))
            return 2;
        const ggml_tensor* tensors[] = {mul->src[1], add->src[0], add};
        for (const auto* t : tensors) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->view_src ||
                reinterpret_cast<uintptr_t>(t->data) % info.buffer_alignment)
                return 2;
        }
        return 4;
    }

    static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g         = const_cast<ggml_cgraph*>(graph);
        const auto* mat = ggml_graph_node(g, first);
        ggml_ext_vulkan_device_info info;
        if (!supports(dev, mat, nullptr) || !api(dev)->device_info(dev, &info) || info.fusion_disabled)
            return 0;
        const int count = projection_length(g, first, info, true);
        const int last  = first + count - 1;
        const auto* glu = ggml_graph_node(g, last);
        if (glu->op != GGML_OP_GLU || !can_extend(g, last))
            return count;
        const auto* down = ggml_graph_node(g, last + 1);
        if (down->op != GGML_OP_MUL_MAT || down->src[1] != glu || !supports(dev, down, nullptr))
            return count;
        const size_t packed = ggml_nbytes(mat->src[1]) / 2;
        if (packed % info.buffer_alignment || packed + ggml_nbytes(glu) / 2 > info.max_buffer_range)
            return count;
        const int tail = projection_length(g, last + 1, info, false);
        if (tail > 1 && (down->data || down->buffer || down->view_src) && ggml_graph_node(g, last + tail)->view_src != down)
            return count + 1;
        return count + tail;
    }

    static int match_rms(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 2 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* norm = ggml_graph_node(g, first);
        const auto* mul  = ggml_graph_node(g, first + 1);
        const auto* mat  = ggml_graph_node(g, first + 2);
        if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mat->op != GGML_OP_MUL_MAT || mat->src[1] != mul ||
            norm->view_src || mul->view_src || !ggml_are_same_shape(norm, mul) ||
            ggml_graph_use_count(g, norm) != 1 || ggml_graph_use_count(g, mul) != 1 ||
            ((norm->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT))
            return 0;
        // Smaller native reductions use a different summation order.
        const auto* x      = norm->src[0];
        const auto* weight = mul->src[1];
        ggml_ext_vulkan_device_info info;
        if (x->ne[0] <= SD_RMS_THREADS / 2 || x->ne[0] > SD_RMS_THREADS * SD_RMS_ITERATIONS ||
            ggml_nelements(weight) != x->ne[0] || weight->ne[0] != x->ne[0] ||
            !api(dev)->device_info(dev, &info) || x->ne[1] > info.max_group_count[0])
            return 0;
        for (const auto* t : {x, weight}) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->view_src ||
                reinterpret_cast<uintptr_t>(t->data) % info.buffer_alignment)
                return 0;
        }
        const int count = match(dev, graph, first + 2, nullptr);
        return count ? 2 + count : 0;
    }

    static int down_index(ggml_tensor* const* nodes, int count) {
        for (int i = 2; i < count; ++i) {
            if (nodes[i]->op == GGML_OP_MUL_MAT)
                return i;
        }
        return 0;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        if (nodes[0]->op == GGML_OP_RMS_NORM) {
            nodes += 2;
            count -= 2;
        }
        *bytes         = ggml_nbytes(nodes[0]->src[1]) / 2;
        const int down = down_index(nodes, count);
        if (down)
            *bytes += ggml_nbytes(nodes[down - 1]) / 2;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status pack_input(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, const ggml_tensor* x, ggml_ext_vulkan_binding packed, const ggml_tensor* norm) {
        using namespace sd_vulkan_shaders;
        const uint32_t cols = uint32_t(x->ne[0]);
        const uint32_t rows = uint32_t(x->ne[1]);
        if (norm) {
            struct {
                uint32_t cols;
                float eps;
            } pc = {cols, 0.f};
            std::memcpy(&pc.eps, norm->op_params, sizeof(pc.eps));
            const uint32_t iters                     = (cols + SD_RMS_THREADS - 1) / SD_RMS_THREADS;
            const ggml_ext_vulkan_binding bindings[] = {{norm->src[0]}, {x->src[1]}, packed};
            const ggml_ext_vulkan_pipeline pipeline  = {"sd.rms_pack_f16.vulkan", rms_pack_f16, sizeof(rms_pack_f16),
                                                        3, sizeof(pc), &iters, 1, 0, true};
            const uint32_t groups[]                  = {rows, 1, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        }
        const uint32_t stride                    = cols / 4;
        const ggml_ext_vulkan_binding bindings[] = {{x}, packed};
        const ggml_ext_vulkan_pipeline pipeline  = {"sd.pack_f16.vulkan", pack_f16, sizeof(pack_f16),
                                                    2, sizeof(stride), nullptr, 0, 0, false};
        const uint32_t groups[]                  = {(stride + 255) / 256, rows, 1};
        return service->dispatch(e->backend, &pipeline, bindings, &stride, groups);
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        using namespace sd_vulkan_shaders;
        const auto& config = *static_cast<const Config*>(user_data);
        const auto* norm   = nodes[0]->op == GGML_OP_RMS_NORM ? nodes[0] : nullptr;
        if (norm) {
            nodes += 2;
            count -= 2;
        }
        const auto* service                  = api(ggml_backend_get_device(e->backend));
        const auto* x                        = nodes[0]->src[1];
        const auto* dst                      = nodes[count - 1];
        const int down                       = down_index(nodes, count);
        const uint32_t rows                  = uint32_t(x->ne[1]);
        const ggml_ext_vulkan_binding packed = {nullptr, e->workspace, 0, ggml_nbytes(x) / 2};
        auto status                          = pack_input(e, service, x, packed, norm);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        const uint32_t row_groups = (rows + tile_size - 1) / tile_size;
        auto tile_columns         = [&](int i) {
            // Small grids need more independent workgroups to hide memory latency.
            constexpr uint32_t wide             = 2 * tile_size;
            constexpr uint32_t max_small_groups = 16;
            const auto cols                     = nodes[i]->ne[0];
            return config.large_tile && cols % wide == 0 && cols / wide * row_groups > max_small_groups ? wide : tile_size;
        };
        auto panel_vectors = [&](int i) {
            return nodes[i]->src[0]->ne[0] % 64 == 0 && !config.small_panel ? 8u : 4u;
        };
        auto project = [&](int i, ggml_ext_vulkan_binding input, ggml_ext_vulkan_binding output) {
            const auto* weight      = nodes[i]->src[0];
            const bool pack_output  = i == 0 && down != 0;
            const int end           = pack_output ? down : count;
            const auto* last        = nodes[end - 1];
            const bool glu          = last->op == GGML_OP_GLU;
            const bool scaled       = end == i + 4;
            const auto* bias        = end > i + 1 && nodes[i + 1]->op != GGML_OP_GLU ? nodes[i + 1]->src[1] : nullptr;
            const Parameters params = {uint32_t(weight->ne[1]) / (glu ? 2u : 1u), rows, uint32_t(weight->ne[0])};
            const uint32_t cols     = tile_columns(i);

            // Unroll complete panels only, keeping the original K reduction order.
            const uint32_t vectors        = panel_vectors(i);
            const uint32_t panels         = std::gcd(16u, params.k / (8 * vectors));
            const uint32_t output_vectors = pack_output ? panel_vectors(down) : 0;

            const uint32_t constants[]         = {vectors, uint32_t(glu), output_vectors, uint32_t(bias != nullptr),
                                                  2 * cols, panels, uint32_t(i != 0), uint32_t(scaled),
                                                  0, 0};
            ggml_ext_vulkan_binding bindings[] = {{weight}, input, output, {weight}, {weight}, {weight}};
            if (bias) {
                bindings[3] = {bias};
                if (scaled) {
                    bindings[4] = {nodes[i + 2]->src[1]};
                    bindings[5] = {nodes[i + 3]->src[0]};
                }
            }
            const ggml_ext_vulkan_pipeline pipeline = {config.unrolled ? "sd.matmul_f16_cm1_unrolled.vulkan" : "sd.matmul_f16_cm1_amd.vulkan",
                                                       config.unrolled ? mul_mat_f16_cm1_unrolled : mul_mat_f16_cm1_amd,
                                                       config.unrolled ? sizeof(mul_mat_f16_cm1_unrolled) : sizeof(mul_mat_f16_cm1_amd),
                                                       6, sizeof(params), constants, 10, 64, true};
            const uint32_t groups[]                 = {uint32_t(weight->ne[1] / cols), row_groups, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &params, groups);
        };
        if (!down)
            return project(0, packed, {dst});

        const ggml_ext_vulkan_binding hidden = {nullptr, e->workspace, packed.size, ggml_nbytes(nodes[down - 1]) / 2};
        status                               = project(0, packed, hidden);
        return status == GGML_STATUS_SUCCESS ? project(down, hidden, {dst}) : status;
    }
}

bool sd_ggml_vulkan_has_amd_kernels(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(sd_vulkan_f16::devices_mutex);
    return sd_vulkan_f16::devices.count(ggml_backend_get_device(backend)) != 0 && sd_ggml_vulkan_attention_registered(backend);
}

void sd_ggml_register_vulkan_f16_matmul(ggml_backend_dev_t device) {
    using namespace sd_vulkan_f16;
    if (std::getenv("SD_VULKAN_DISABLE_CM1_F16_MATMUL"))
        return;
    // Registered kernels live as long as the device.
    auto* config = new Config();
    if (!available(device, config)) {
        delete config;
        return;
    }
    LOG_VERBOSE("%s: CM1 FP16 matrix multiply, tile columns up to %d, panels of %d, matrix arrays=%s", ggml_backend_dev_name(device), config->large_tile ? 256 : 128,
                config->small_panel ? 32 : 64, config->unrolled ? "no" : "yes");
    ggml_ext_kernel_desc desc = {};
    desc.user_data            = config;
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.matmul_f16_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_MUL_MAT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.match                = match;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    {
        std::lock_guard<std::mutex> lock(devices_mutex);
        devices.insert(device);
    }
    if (config->rms_pack) {
        desc.name      = "sd.rms_matmul_f16_cm1_amd.vulkan.v1";
        desc.op        = GGML_OP_RMS_NORM;
        desc.supports  = nullptr;
        desc.preferred = nullptr;
        desc.match     = match_rms;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
}
