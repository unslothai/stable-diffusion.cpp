#include <climits>
#include <cstdlib>
#include "core/cuda/runtime.h"

// Joins two tensors along one of the first three dimensions (picture and text tokens, attention and feed-forward
// results). ggml moves four bytes per thread and finds each position with 64-bit divisions. GGML_CUDA_CONCAT_ROWS=0 turns
// it off.
namespace SD_CUDA_NAMESPACE {
    namespace sd_join_rows {
        constexpr int64_t min_units = 65536;  // 1 MiB: below, ggml's own step is as fast

        // One slab of the result is `first` units of the first source, then the rest from the second. A unit is four floats.
        struct Layout {
            unsigned first;
            unsigned slab;
        };

        static bool enabled() {
            static const bool value = [] {
                const char* setting = std::getenv("GGML_CUDA_CONCAT_ROWS");
                return !setting || std::atoi(setting) != 0;
            }();
            return value;
        }

        static bool describe(const ggml_tensor* node, Layout* layout, int64_t* units) {
            const auto *x = node->src[0], *y = node->src[1];
            const int dim = node->op_params[0];
            if (!enabled() || !x || !y || dim < 0 || dim > 2 || node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(node) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || (x->view_offs | y->view_offs) % 16 != 0)
                return false;
            int64_t first = 1, second = 1;
            for (int i = 0; i <= dim; ++i) {
                first *= x->ne[i];
                second *= y->ne[i];
            }
            *units = ggml_nelements(node) / 4;
            if (first % 4 != 0 || second % 4 != 0 || *units < min_units || *units > UINT_MAX / 2)
                return false;
            *layout = {unsigned(first / 4), unsigned((first + second) / 4)};
            return true;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            Layout layout;
            int64_t units;
            return describe(node, &layout, &units);
        }

        static __global__ void join(const float4* x, const float4* y, float4* dst, const Layout layout, const unsigned units) {
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x) {
                const unsigned slab = i / layout.slab, at = i - slab * layout.slab;
                dst[i] = at < layout.first ? x[slab * layout.first + at] : y[slab * (layout.slab - layout.first) + at - layout.first];
            }
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void* user_data) {
            ggml_ext_gpu_context context;
            Layout layout;
            int64_t units;
            auto* node = nodes[0];
            if (!cuda_context(execution->backend, &context) || !describe(node, &layout, &units))
                return GGML_STATUS_FAILED;
            const void *x = node->src[0]->data, *y = node->src[1]->data;
            if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(node->data)) % 16 != 0)
                return GGML_STATUS_FAILED;
            const int64_t wanted = (units + 255) / 256, most = *static_cast<const int*>(user_data);
            join<<<unsigned(wanted < most ? wanted : most), 256, 0, static_cast<CUDAStream>(context.stream)>>>(
                static_cast<const float4*>(x), static_cast<const float4*>(y), static_cast<float4*>(node->data), layout, unsigned(units));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_join_rows(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        cudaDeviceProp props;
        if (info.device < 0 || cudaGetDeviceProperties(&props, info.device) != cuda_success)
            return;
        static int most_blocks[64]    = {};
        most_blocks[info.device % 64] = props.multiProcessorCount * 16;
        ggml_ext_kernel_desc desc     = {};
        desc.abi_version              = GGML_EXT_ABI_VERSION;
        desc.name                     = "sd.join_rows." SD_CUDA_NAME ".v1";
        desc.op                       = GGML_OP_CONCAT;
        desc.priority                 = 100;
        desc.supports                 = sd_join_rows::supports;
        desc.execute                  = sd_join_rows::execute;
        desc.user_data                = &most_blocks[info.device % 64];
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
