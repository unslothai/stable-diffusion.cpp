#include <climits>
#include <cstdlib>
#include "core/cuda/runtime.h"

// The bias of a convolution and the picture it is added to in one pass: ADD(ADD(x, one value per channel), y), as at the
// end of every residual block. GGML_CUDA_GROUP_NORM_PAR=0 turns it off together with the norm before it.
namespace SD_CUDA_NAMESPACE {
    namespace sd_add_bias {
        struct Operation {
            const ggml_tensor* x;
            const ggml_tensor* bias;
            const ggml_tensor* y;
        };

        static bool plain(const ggml_tensor* tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->view_offs % 16 == 0;
        }

        static bool describe(const ggml_tensor* first, const ggml_tensor* second, Operation* op) {
            if (first->op != GGML_OP_ADD || second->op != GGML_OP_ADD || first->view_src || second->view_src)
                return false;
            const auto *x = first->src[0], *bias = first->src[1];
            const auto* y = second->src[0] == first ? second->src[1] : second->src[0];
            if ((second->src[0] != first && second->src[1] != first) || y == first || !plain(x) || !plain(y) || !plain(bias) || !plain(second) ||
                !ggml_are_same_shape(first, x) || !ggml_are_same_shape(first, y) || !ggml_are_same_shape(first, second) ||
                bias->ne[0] != 1 || bias->ne[1] != 1 || bias->ne[2] != x->ne[2] || bias->ne[3] != 1 ||
                x->ne[0] * x->ne[1] % 4 != 0 || ggml_nelements(x) / 4 > INT_MAX)
                return false;
            *op = {x, bias, y};
            return true;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            Operation op;
            return first + 1 < ggml_graph_n_nodes(g) && describe(ggml_graph_node(g, first), ggml_graph_node(g, first + 1), &op) ? 2 : 0;
        }

        static __global__ void add(const float4* x, const float* bias, const float4* y, float4* dst, const int count, const int plane, const int channels) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float b  = bias[(i / plane) % channels];
            const float4 u = x[i], v = y[i];
            dst[i] = make_float4(u.x + b + v.x, u.y + b + v.y, u.z + b + v.z, u.w + b + v.w);
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            Operation op;
            if (!cuda_context(execution->backend, &context) || !describe(nodes[0], nodes[1], &op))
                return GGML_STATUS_FAILED;
            const int count = int(ggml_nelements(op.x) / 4);
            add<<<unsigned((int64_t(count) + 255) / 256), 256, 0, static_cast<CUDAStream>(context.stream)>>>(
                static_cast<const float4*>(op.x->data), static_cast<const float*>(op.bias->data), static_cast<const float4*>(op.y->data),
                static_cast<float4*>(nodes[1]->data), count, int(op.x->ne[0] * op.x->ne[1] / 4), int(op.x->ne[2]));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_add_bias(ggml_backend_dev_t device) {
        const char* setting = std::getenv("GGML_CUDA_GROUP_NORM_PAR");
        if (setting && !std::atoi(setting))
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.add_bias." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_ADD;
        desc.priority             = 90;
        desc.match                = sd_add_bias::match;
        desc.execute              = sd_add_bias::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
