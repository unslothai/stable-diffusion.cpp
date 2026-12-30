#include <cublasLt.h>
#include <cublas_v2.h>
#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include "core/cuda/runtime.h"

// Products of F16 weights, with the bias of the layer. ggml converts the input, multiplies with F16 sums, converts the
// result back and adds the bias in a fourth pass. cuBLASLt sums in F32 and adds the bias while it writes the result.
// GGML_CUDA_CUBLAS_EPILOGUE_FUSION=0 turns it off.
namespace SD_CUDA_NAMESPACE {
    namespace sd_f16_matmul {
        constexpr int64_t min_rows = 32;  // ggml has better kernels for a few rows

        static bool enabled() {
            static const bool value = [] {
                const char* setting = std::getenv("GGML_CUDA_CUBLAS_EPILOGUE_FUSION");
                return !setting || std::atoi(setting) != 0;
            }();
            return value;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            const auto *weight = node->src[0], *input = node->src[1];
            // cuBLASLt chooses its kernel for aligned pointers; ggml aligns every tensor but not the offset of a view.
            return enabled() && weight && input && !node->src[2] && (weight->view_offs | input->view_offs | node->view_offs) % 16 == 0 && weight->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32 &&
                   (input->type == GGML_TYPE_F32 || input->type == GGML_TYPE_F16) && node->op_params[0] == 0 && node->op_params[1] == 0 &&
                   weight->ne[2] == 1 && weight->ne[3] == 1 && weight->ne[0] == input->ne[0] && weight->ne[0] >= 32 && weight->ne[1] >= 32 &&
                   ggml_is_contiguous(weight) && ggml_is_contiguous(input) && ggml_is_contiguous(node) && ggml_nrows(input) >= min_rows &&
                   weight->ne[0] <= INT_MAX && weight->ne[1] <= INT_MAX && ggml_nrows(input) <= INT_MAX && ggml_nelements(input) <= INT_MAX;
        }

        static const ggml_tensor* bias_of(const ggml_tensor* add, const ggml_tensor* product) {
            if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || add->view_offs % 16 != 0 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, product))
                return nullptr;
            const auto* bias = add->src[0] == product ? add->src[1] : add->src[1] == product ? add->src[0]
                                                                                             : nullptr;
            return bias && bias != product && bias->type == GGML_TYPE_F32 && bias->view_offs % 16 == 0 && ggml_is_contiguous(bias) && bias->ne[0] == product->ne[0] &&
                           ggml_nelements(bias) == product->ne[0]
                       ? bias
                       : nullptr;
        }

        static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* product = ggml_graph_node(g, first);
            return bias_of(ggml_graph_node(g, first + 1), product) && supports(device, product, nullptr) ? 2 : 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* input = nodes[0]->src[1];
            *workspace        = input->type == GGML_TYPE_F16 ? 0 : ggml_nelements(input) * sizeof(__half);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        static __global__ void pack(const float4* src, half2* dst, const int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float4 v = src[i];
            const half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
            dst[2 * int64_t(i)]     = a;
            dst[2 * int64_t(i) + 1] = b;
        }
        static __global__ void pack_one(const float* src, __half* dst, const int first, const int count) {
            const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                dst[i] = __float2half(src[i]);
        }

        // One product shape on one card: cuBLASLt chooses its kernel once.
        struct Product {
            cublasLtMatmulDesc_t desc             = nullptr;
            cublasLtMatrixLayout_t layouts[3]     = {};
            cublasLtMatmulHeuristicResult_t found = {};
            bool usable                           = false;
        };

        static bool create(cublasLtHandle_t handle, Product* p, int k, int n, int rows, const void* bias) {
            const auto transposed   = CUBLAS_OP_T;
            const auto epilogue     = CUBLASLT_EPILOGUE_BIAS;
            const size_t no_scratch = 0;
            cublasLtMatmulPreference_t preference;
            int results = 0;
            if (cublasLtMatmulDescCreate(&p->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &transposed, sizeof(transposed)) != CUBLAS_STATUS_SUCCESS ||
                (bias && (cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS ||
                          cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS)) ||
                cublasLtMatrixLayoutCreate(&p->layouts[0], CUDA_R_16F, k, n, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&p->layouts[1], CUDA_R_16F, k, rows, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&p->layouts[2], CUDA_R_32F, n, rows, n) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS)
                return false;
            const bool found = cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &no_scratch, sizeof(no_scratch)) == CUBLAS_STATUS_SUCCESS &&
                               cublasLtMatmulAlgoGetHeuristic(handle, p->desc, p->layouts[0], p->layouts[1], p->layouts[2], p->layouts[2], preference, 1, &p->found, &results) == CUBLAS_STATUS_SUCCESS;
            cublasLtMatmulPreferenceDestroy(preference);
            return found && results > 0;
        }

        static bool multiply(cublasHandle_t handle, CUDAStream stream, int device, int k, int n, int rows, const void* w, const void* x, const void* bias, void* dst) {
            static std::mutex mutex;
            static std::map<std::tuple<int, int, int, int, bool>, Product> products;
            const float alpha = 1.f, beta = 0.f;
            const auto lt = reinterpret_cast<cublasLtHandle_t>(handle);  // documented: a cuBLAS handle holds a cuBLASLt handle
            std::lock_guard<std::mutex> lock(mutex);
            auto entry = products.try_emplace({device, k, n, rows, bias != nullptr});
            auto& p    = entry.first->second;
            if (entry.second)
                p.usable = create(lt, &p, k, n, rows, bias);
            if (!p.usable || (bias && cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS))
                return false;
            return cublasLtMatmul(lt, p.desc, &alpha, w, p.layouts[0], x, p.layouts[1], &beta, dst, p.layouts[2], dst, p.layouts[2], &p.found.algo, nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            const auto* product = nodes[0];
            const auto *weight = product->src[0], *input = product->src[1];
            const auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(execution->backend));
            const auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
            const auto handle = query ? static_cast<cublasHandle_t>(query(execution->backend)) : nullptr;
            if (!cuda_context(execution->backend, &context) || !handle)
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            const void* x     = input->data;
            if (input->type == GGML_TYPE_F32) {
                if (!execution->workspace)
                    return GGML_STATUS_FAILED;
                auto* packed     = static_cast<__half*>(ggml_backend_buffer_get_base(execution->workspace));
                const auto* src  = static_cast<const float*>(input->data);
                const int values = int(ggml_nelements(input)), vectors = reinterpret_cast<uintptr_t>(src) % 16 == 0 ? values / 4 : 0;
                if (vectors)
                    pack<<<(vectors + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const float4*>(src), reinterpret_cast<half2*>(packed), vectors);
                if (vectors * 4 < values)
                    pack_one<<<(values - vectors * 4 + 255) / 256, 256, 0, stream>>>(src, packed, vectors * 4, values);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                x = packed;
            }
            const auto* bias = count > 1 ? bias_of(nodes[1], product) : nullptr;
            if (count > 1 && !bias)
                return GGML_STATUS_FAILED;
            return multiply(handle, stream, context.device, int(weight->ne[0]), int(weight->ne[1]), int(ggml_nrows(input)), weight->data, x,
                            bias ? bias->data : nullptr, nodes[count - 1]->data)
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
        }
    }

    void register_f16_matmul(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        cudaDeviceProp props;
        // Volta and older: ggml multiplies in F32 there.
        if (info.device < 0 || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1") ||
            cudaGetDeviceProperties(&props, info.device) != cuda_success || props.major * 10 + props.minor < 75)
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.f16_matmul." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 90;
        desc.supports             = sd_f16_matmul::supports;
        desc.match                = sd_f16_matmul::match;
        desc.prepare              = sd_f16_matmul::prepare;
        desc.destroy              = sd_f16_matmul::destroy;
        desc.execute              = sd_f16_matmul::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
