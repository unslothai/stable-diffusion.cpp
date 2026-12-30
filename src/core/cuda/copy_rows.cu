#include <climits>
#include <cstdlib>
#include <type_traits>
#include "core/cuda/runtime.h"

// Copies of permuted tensors whose rows stay whole (query, key and value of the attention), with or without a cast to
// F16. ggml computes the position of every value with 64-bit divisions. GGML_CUDA_CPY_ROWS=0 turns it off.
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
                ggml_is_contiguous(src) || src->nb[0] != sizeof(float) || src->ne[0] % 4 != 0 || src->view_offs % 16 != 0)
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
            // Two dimensions of one type: ggml uses the copy engine's 2D copy.
            if (last == 0 || (last == 1 && node->type == GGML_TYPE_F32) || (nb[1] | nb[2] | nb[3]) % 16 != 0)
                return false;
            *units = ggml_nelements(src) / 4;
            if (*units > UINT_MAX / 2 || nb[1] / 16 > UINT_MAX || ne[0] / 4 > UINT_MAX)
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
        static __global__ void copy(const float4* src, T* dst, const Layout layout, const unsigned units) {
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x) {
                const unsigned row = i / layout.width, column = i - row * layout.width;
                const unsigned plane = row / layout.rows[0], y = row - plane * layout.rows[0];
                const unsigned cube = plane / layout.rows[1], z = plane - cube * layout.rows[1];
                const float4 v = src[y * layout.strides[0] + z * layout.strides[1] + cube * layout.strides[2] + column];
                if constexpr (std::is_same_v<T, float4>) {
                    dst[i] = v;
                } else {
                    const half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
                    dst[2 * size_t(i)]     = a;
                    dst[2 * size_t(i) + 1] = b;
                }
            }
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void* user_data) {
            ggml_ext_gpu_context context;
            Layout layout;
            int64_t units;
            auto* node = nodes[0];
            if (!cuda_context(execution->backend, &context) || !describe(node, &layout, &units))
                return GGML_STATUS_FAILED;
            // ggml aligns every tensor to 128 bytes, and the offset of a view was checked above.
            if ((reinterpret_cast<uintptr_t>(node->src[0]->data) | reinterpret_cast<uintptr_t>(node->data)) % 16 != 0)
                return GGML_STATUS_FAILED;
            const auto* src       = static_cast<const float4*>(node->src[0]->data);
            const int64_t wanted  = (units + 255) / 256, most = *static_cast<const int*>(user_data);
            const unsigned blocks = unsigned(wanted < most ? wanted : most);
            const auto stream     = static_cast<CUDAStream>(context.stream);
            if (node->type == GGML_TYPE_F32)
                copy<<<blocks, 256, 0, stream>>>(src, static_cast<float4*>(node->data), layout, unsigned(units));
            else
                copy<<<blocks, 256, 0, stream>>>(src, static_cast<half2*>(node->data), layout, unsigned(units));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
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
    }
}
