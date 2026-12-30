#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "core/cuda/runtime.h"

// Copies of permuted tensors whose rows stay whole (query, key and value of the attention), with or without a cast to
// F16, and casts of contiguous ones. ggml computes the position of every value with 64-bit divisions.
// GGML_CUDA_CPY_ROWS=0 turns it off.
namespace SD_CUDA_NAMESPACE {
    namespace sd_copy_rows {
        // The source in units of four floats: rows[0] x rows[1] x rows[2] rows, each `width` units.
        struct Layout {
            unsigned width;
            unsigned rows[2];
            size_t strides[3];
        };

        static bool enabled() {
            static const bool value = [] {
                const char* setting = std::getenv("GGML_CUDA_CPY_ROWS");
                return !setting || std::atoi(setting) != 0;
            }();
            return value;
        }

        static bool describe(const ggml_tensor* node, Layout* layout, int64_t* units) {
            const auto* src = node->src[0];
            if (!enabled() || !src || src->type != GGML_TYPE_F32 || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) ||
                (node->op == GGML_OP_CPY && node->src[1] != node) || !ggml_are_same_shape(node, src) || !ggml_is_contiguous(node) ||
                src->nb[0] != sizeof(float) || src->ne[0] % 4 != 0 || src->view_offs % 16 != 0)
                return false;
            // Join neighbouring dimensions that are already next to each other in the source.
            int64_t ne[4] = {src->ne[0], 1, 1, 1};
            size_t nb[4]  = {sizeof(float), 0, 0, 0};
            int last      = 0;
            for (int i = 1; i < 4; ++i) {
                if (src->ne[i] == 1)
                    continue;
                if (src->nb[i] == nb[last] * ne[last]) {
                    ne[last] *= src->ne[i];
                } else {
                    ne[++last] = src->ne[i];
                    nb[last]   = src->nb[i];
                }
            }
            // One or two dimensions of one type: ggml uses the copy engine.
            if ((last <= 1 && node->type == GGML_TYPE_F32) || (nb[1] | nb[2] | nb[3]) % 16 != 0)
                return false;
            *units = ggml_nelements(src) / 4;
            if (*units < (last == 0 ? 16384 : 8192) || *units > UINT_MAX / 2 || nb[1] / 16 > UINT_MAX || ne[0] / 4 > UINT_MAX)
                return false;
            *layout = {unsigned(ne[0] / 4), {unsigned(ne[1]), unsigned(ne[2])}, {nb[1] / 16, nb[2] / 16, nb[3] / 16}};
            return true;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            Layout layout;
            int64_t units;
            return describe(node, &layout, &units);
        }

        template <typename T>
        static __global__ void copy(const float4* src, T* dst, const Layout layout, const unsigned units, const float scale) {
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x) {
                const unsigned row = i / layout.width, column = i - row * layout.width;
                const unsigned plane = row / layout.rows[0], y = row - plane * layout.rows[0];
                const unsigned cube = plane / layout.rows[1], z = plane - cube * layout.rows[1];
                const float4 v = src[y * layout.strides[0] + z * layout.strides[1] + cube * layout.strides[2] + column];
                if constexpr (std::is_same_v<T, float4>) {
                    dst[i] = v;
                } else {
                    const half2 a = __floats2half2_rn(__fmul_rn(v.x, scale), __fmul_rn(v.y, scale)), b = __floats2half2_rn(__fmul_rn(v.z, scale), __fmul_rn(v.w, scale));
                    dst[2 * size_t(i)]     = a;
                    dst[2 * size_t(i) + 1] = b;
                }
            }
        }

        // [scale, permute, cast to F16]: the value of an attention whose keys and values are kept small enough for F16
        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 2 >= ggml_graph_n_nodes(g))
                return 0;
            const auto *scaled = ggml_graph_node(g, first), *permuted = ggml_graph_node(g, first + 1), *cast = ggml_graph_node(g, first + 2), *x = scaled->src[0];
            Layout layout;
            int64_t units;
            return scaled->op == GGML_OP_SCALE && !scaled->view_src && scaled->op_params[1] == 0 && x->type == GGML_TYPE_F32 && scaled->type == GGML_TYPE_F32 &&
                           ggml_is_contiguous(x) && ggml_is_contiguous(scaled) && x->view_offs % 16 == 0 && permuted->op == GGML_OP_PERMUTE && permuted->src[0] == scaled &&
                           permuted->view_offs == 0 && cast->op == GGML_OP_CPY && cast->src[0] == permuted && cast->type == GGML_TYPE_F16 && describe(cast, &layout, &units)
                       ? 3
                       : 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            const auto* dst = nodes[count - 1];
            *workspace      = count == 1 || (!dst->data && !dst->buffer && !dst->view_src) ? 0 : ggml_nbytes(dst);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* user_data) {
            ggml_ext_gpu_context context;
            Layout layout;
            int64_t units;
            auto* node      = nodes[count - 1];
            const auto* src = nodes[0]->src[0];
            if (!cuda_context(execution->backend, &context) || !describe(node, &layout, &units))
                return GGML_STATUS_FAILED;
            const bool alias = count > 1 && overlaps(node, src);
            if (alias && !execution->workspace)
                return GGML_STATUS_FAILED;
            void* output = alias ? ggml_backend_buffer_get_base(execution->workspace) : node->data;
            // ggml aligns every tensor to 128 bytes, and the offset of a view was checked above.
            if ((reinterpret_cast<uintptr_t>(src->data) | reinterpret_cast<uintptr_t>(output)) % 16 != 0)
                return GGML_STATUS_FAILED;
            float scale = 1.f;
            if (count > 1)
                std::memcpy(&scale, nodes[0]->op_params, sizeof(scale));
            const auto* values   = static_cast<const float4*>(src->data);
            const int64_t wanted = (units + 255) / 256, most = *static_cast<const int*>(user_data);
            const unsigned blocks = unsigned(wanted < most ? wanted : most);
            const auto stream     = static_cast<CUDAStream>(context.stream);
            if (node->type == GGML_TYPE_F32)
                copy<<<blocks, 256, 0, stream>>>(values, static_cast<float4*>(output), layout, unsigned(units), scale);
            else
                copy<<<blocks, 256, 0, stream>>>(values, static_cast<half2*>(output), layout, unsigned(units), scale);
            auto error = cuda_last_error();
            if (error == cuda_success && alias)
                error = cuda_copy_async(node->data, output, ggml_nbytes(node), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_copy_rows(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        cudaDeviceProp props;
        if (info.device < 0 || cudaGetDeviceProperties(&props, info.device) != cuda_success)
            return;
        static int most_blocks[64] = {};
        const int slot             = info.device % 64;
        most_blocks[slot]          = props.multiProcessorCount * 16;
        for (const auto op : {GGML_OP_CONT, GGML_OP_CPY}) {
            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.name                 = op == GGML_OP_CONT ? "sd.copy_rows." SD_CUDA_NAME ".v1" : "sd.cast_rows." SD_CUDA_NAME ".v1";
            desc.op                   = op;
            desc.priority             = 100;
            desc.supports             = sd_copy_rows::supports;
            desc.execute              = sd_copy_rows::execute;
            desc.user_data            = &most_blocks[slot];
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.scale_cast_rows." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_SCALE;
        desc.priority             = 100;
        desc.match                = sd_copy_rows::match;
        desc.prepare              = sd_copy_rows::prepare;
        desc.destroy              = sd_copy_rows::destroy;
        desc.execute              = sd_copy_rows::execute;
        desc.user_data            = &most_blocks[slot];
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
