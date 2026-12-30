#include <cublas_v2.h>
#include <climits>
#include <cstdlib>
#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

// ggml's kernel turns the input into 8 bits: faster on most cards, but further from the unquantized model than BF16.
// Cards and rows as in ggml-patches/0063; GGML_CUDA_QUANT_CUBLAS_MIN_BATCH=<rows> sets the rows, 0 turns it off.
namespace SD_CUDA_NAMESPACE {
    namespace sd_q8_0_bf16 {
        struct Block {
            __half scale;
            int8_t values[32];
        };
        static_assert(sizeof(Block) == 34, "Q8_0 block layout");

        static int64_t min_rows(const int* arch) {
            static const int64_t setting = [] {
                const char* value = std::getenv("GGML_CUDA_QUANT_CUBLAS_MIN_BATCH");
                return value ? int64_t(std::atoll(value)) : int64_t(-1);
            }();
            if (setting >= 0)
                return setting;
            if (*arch == 80 || (*arch >= 90 && *arch < 110))
                return 1024;
            return *arch >= 120 && *arch < 130 ? 4096 : 0;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            const auto *weight = node->src[0], *input = node->src[1];
            return weight && input && weight->type == GGML_TYPE_Q8_0 && input->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   weight->ne[2] == 1 && weight->ne[3] == 1 && weight->ne[0] % 32 == 0 && weight->ne[0] == input->ne[0] &&
                   ggml_is_contiguous(weight) && ggml_is_contiguous(input) && ggml_is_contiguous(node) &&
                   weight->ne[0] <= INT_MAX && weight->ne[1] <= INT_MAX && ggml_nrows(input) <= INT_MAX &&
                   ggml_nelements(weight) / 32 <= int64_t(INT_MAX) * 128 && ggml_nelements(input) <= int64_t(INT_MAX) * 256;
        }

        static bool preferred(ggml_backend_dev_t, const ggml_tensor* node, void* arch) {
            const int64_t rows = min_rows(static_cast<const int*>(arch));
            // Blackwell datacenter cards (B200) multiply BF16 faster than 8 bits: every model takes it there.
            const bool wanted = *static_cast<const int*>(arch) == 100 || sd_ggml_q8_0_bf16(node->src[0]);
            return rows > 0 && wanted && ggml_nrows(node->src[1]) >= rows;
        }

        static size_t weight_bytes(const ggml_tensor* node) {
            return GGML_PAD(ggml_nelements(node->src[0]) * sizeof(__nv_bfloat16), 256);
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            *workspace = weight_bytes(nodes[0]) + ggml_nelements(nodes[0]->src[1]) * sizeof(__nv_bfloat16);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        static __global__ void unpack_weight(const Block* blocks, __nv_bfloat162* dst, int64_t count) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const Block block = blocks[i];
            const float scale = __half2float(block.scale);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                dst[16 * i + j] = __float22bfloat162_rn(make_float2(block.values[2 * j] * scale, block.values[2 * j + 1] * scale));
        }

        static __global__ void pack_input(const float2* src, __nv_bfloat162* dst, int64_t count) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                dst[i] = __float22bfloat162_rn(src[i]);
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context) || !execution->workspace)
                return GGML_STATUS_FAILED;
            const auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(execution->backend));
            const auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
            const auto handle = query ? query(execution->backend) : nullptr;
            if (!handle)
                return GGML_STATUS_FAILED;
            auto* output       = nodes[0];
            const auto *weight = output->src[0], *input = output->src[1];
            const auto stream    = static_cast<CUDAStream>(context.stream);
            auto* base           = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            auto* w              = reinterpret_cast<__nv_bfloat162*>(base);
            auto* x              = reinterpret_cast<__nv_bfloat162*>(base + weight_bytes(output));
            const int64_t blocks = ggml_nelements(weight) / 32, pairs = ggml_nelements(input) / 2;
            unpack_weight<<<unsigned((blocks + 127) / 128), 128, 0, stream>>>(static_cast<const Block*>(weight->data), w, blocks);
            pack_input<<<unsigned((pairs + 255) / 256), 256, 0, stream>>>(static_cast<const float2*>(input->data), x, pairs);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            const float alpha = 1.f, beta = 0.f;
            const int k = int(weight->ne[0]), n = int(weight->ne[1]), rows = int(ggml_nrows(input));
            return cublasGemmEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
                                &alpha, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, output->data, CUDA_R_32F, n,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
        }
    }

    void register_q8_0_bf16(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        cudaDeviceProp props;
        if (info.device < 0 || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1") ||
            cudaGetDeviceProperties(&props, info.device) != cuda_success || props.major < 8)
            return;
        static int archs[64] = {};
        const int slot       = info.device % 64;
        archs[slot]          = props.major * 10 + props.minor;

        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.q8_0_bf16_matmul." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 100;
        desc.supports             = sd_q8_0_bf16::supports;
        desc.preferred            = sd_q8_0_bf16::preferred;
        desc.prepare              = sd_q8_0_bf16::prepare;
        desc.destroy              = sd_q8_0_bf16::destroy;
        desc.execute              = sd_q8_0_bf16::execute;
        desc.user_data            = &archs[slot];
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
