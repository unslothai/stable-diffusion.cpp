#include <climits>
#include <cstdlib>
#include <cstring>
#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

// RMS norm over the channel axis of a video or image VAE (Wan, Qwen-Image): CONT(PERMUTE(x)), RMS_NORM, MUL by the
// gain, PERMUTE back, CONT in one kernel without the two copies. GGML_CUDA_NORM_CHANNEL=0 turns it off, =2 takes every
// size (tests). NVIDIA only: the reduction tree below is that of 32-lane warps.
namespace SD_CUDA_NAMESPACE {
    namespace sd_norm_channel {
        static int mode() {
            static const int value = [] {
                const char* fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
                if (fusion && std::atoi(fusion))
                    return 0;
                const char* setting = std::getenv("GGML_CUDA_NORM_CHANNEL");
                return setting ? std::atoi(setting) : 1;
            }();
            return value;
        }

        struct Operation {
            const ggml_tensor* x;
            const ggml_tensor* gain;
            int64_t channels;
            int64_t positions;
            int64_t inner;
            float eps;
        };

        // Nodes of the pattern that ends in `output`: copy, norm, scaled, permute back, output.
        static bool describe(const ggml_tensor* output, const ggml_tensor** nodes, Operation* op) {
            const auto* back = output->op == GGML_OP_CONT ? output->src[0] : nullptr;
            if (!back || back->op != GGML_OP_PERMUTE)
                return false;
            const auto* scaled = back->src[0];
            if (!scaled || scaled->op != GGML_OP_MUL || scaled->view_src)
                return false;
            const auto* norm = scaled->src[0];
            if (!norm || norm->op != GGML_OP_RMS_NORM || norm->view_src)
                return false;
            const auto* copy = norm->src[0];
            if (!copy || copy->op != GGML_OP_CONT)
                return false;
            const auto* view = copy->src[0];
            if (!view || view->op != GGML_OP_PERMUTE)
                return false;
            const auto* x    = view->src[0];
            const auto* gain = scaled->src[1];
            if (!x || !gain)
                return false;
            for (const auto* tensor : {output, back, scaled, norm, copy, view, x, gain}) {
                if (tensor->type != GGML_TYPE_F32)
                    return false;
            }
            const int64_t channels = view->ne[0];
            if (!ggml_is_contiguous(x) || !ggml_is_contiguous(gain) || !ggml_is_contiguous(scaled) || !ggml_is_contiguous(output) ||
                !ggml_are_same_shape(copy, view) || !ggml_are_same_shape(scaled, norm) || !ggml_are_same_shape(output, x) ||
                gain->ne[0] != channels || ggml_nelements(gain) != channels || channels < 1 || channels > INT_MAX)
                return false;

            // The normalized axis must be one axis of x; the others may come in any order.
            int from_x[GGML_MAX_DIMS] = {-1, -1, -1, -1};
            for (int m = 0; m < GGML_MAX_DIMS; ++m) {
                if (x->ne[m] == channels && x->nb[m] == view->nb[0] && (from_x[0] < 0 || channels > 1))
                    from_x[0] = m;
            }
            if (from_x[0] < 0)
                return false;
            for (int j = 1; j < GGML_MAX_DIMS; ++j) {
                if (view->ne[j] == 1)
                    continue;
                for (int m = 0; m < GGML_MAX_DIMS; ++m) {
                    if (m != from_x[0] && x->ne[m] == view->ne[j] && x->nb[m] == view->nb[j])
                        from_x[j] = m;
                }
                if (from_x[j] < 0)
                    return false;
            }
            for (int j = 0; j < GGML_MAX_DIMS; ++j) {
                const int m = from_x[j];
                if (m >= 0 && x->ne[m] > 1 && back->nb[m] != scaled->nb[j])
                    return false;
            }

            op->x         = x;
            op->gain      = gain;
            op->channels  = channels;
            op->positions = ggml_nelements(x) / channels;
            op->inner     = x->nb[from_x[0]] / int64_t(sizeof(float));
            std::memcpy(&op->eps, norm->op_params, sizeof(op->eps));
            // One thread owns one position, so few positions leave the GPU idle. Measured on B200 against the separate
            // operators: with less than 1024 channels it wins from 16384 positions, above from 65536.
            if (op->eps < 0.f || op->positions > int64_t(INT_MAX) * 64 ||
                (mode() != 2 && op->positions < (channels < 1024 ? 16384 : 65536)))
                return false;
            nodes[0] = copy;
            nodes[1] = norm;
            nodes[2] = scaled;
            nodes[3] = back;
            nodes[4] = output;
            return true;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (!mode() || first + 4 >= ggml_graph_n_nodes(g))
                return 0;
            const ggml_tensor* nodes[5];
            Operation op;
            if (!describe(ggml_graph_node(g, first + 4), nodes, &op))
                return 0;
            for (int i = 0; i < 5; ++i) {
                if (nodes[i] != ggml_graph_node(g, first + i))
                    return 0;
            }
            return 5;
        }

        // The view of the gain sits between the norm and its multiply: move copy and norm behind it.
        static void optimize(ggml_backend_dev_t, ggml_cgraph* graph, void*) {
            if (!mode())
                return;
            for (int i = 5; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor* nodes[5];
                Operation op;
                if (!describe(ggml_graph_node(graph, i), nodes, &op) || ggml_graph_node(graph, i - 2) != nodes[2])
                    continue;
                for (int j = i - 4; j >= 0 && j >= i - 32; --j) {
                    if (ggml_graph_node(graph, j) == nodes[0] && ggml_graph_node(graph, j + 1) == nodes[1]) {
                        if (j + 2 < i - 2)
                            ggml_ext_graph_delay(graph, j, 2, i - 2);
                        break;
                    }
                }
            }
        }

        static __device__ __forceinline__ float butterfly(float* v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int lane = 0; lane < offset; ++lane)
                    v[lane] = v[lane] + v[lane + offset];
            }
            return v[0];
        }

        // Evaluates the reduction tree of the native norm kernel in registers: Block threads sum every Block-th column,
        // each warp reduces its 32 sums, then the warp sums (32 slots, unused ones zero) are reduced the same way.
        template <int Block>
        static __global__ void kernel(const float* x, const float* gain, float* dst, const int channels, const int64_t positions, const int64_t inner, const float eps) {
            const int64_t position = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (position >= positions)
                return;
            const int64_t base = (position / inner) * inner * channels + position % inner;
            const float* xp    = x + base;
            float warps[32];
#pragma unroll
            for (int i = 0; i < 32; ++i)
                warps[i] = 0.f;
#pragma unroll 1
            for (int warp = 0; warp < Block / 32; ++warp) {
                float lanes[32];
#pragma unroll
                for (int lane = 0; lane < 32; ++lane) {
                    float sum = 0.f;
                    for (int col = warp * 32 + lane; col < channels; col += Block) {
                        const float value = xp[int64_t(col) * inner];
                        sum += value * value;
                    }
                    lanes[lane] = sum;
                }
                warps[warp] = butterfly(lanes);
            }
            const float mean  = butterfly(warps) / channels;
            const float scale = rsqrtf(mean + eps);
            for (int col = 0; col < channels; ++col)
                dst[base + int64_t(col) * inner] = scale * xp[int64_t(col) * inner] * gain[col];
        }

        static bool overlap(const ggml_tensor* a, const ggml_tensor* b) {
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x && y && x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
        }
        // Every thread reads all channels of its position before it writes them, so only the very same buffer is safe.
        static bool needs_scratch(const ggml_tensor* output, const Operation& op) {
            return (overlap(output, op.x) && output->data != op.x->data) || overlap(output, op.gain);
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            const ggml_tensor* pattern[5];
            Operation op;
            if (!describe(nodes[count - 1], pattern, &op))
                return GGML_STATUS_FAILED;
            *workspace = needs_scratch(nodes[count - 1], op) ? ggml_nbytes(nodes[count - 1]) : 0;
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            const ggml_tensor* pattern[5];
            Operation op;
            auto* output = nodes[count - 1];
            if (!cuda_context(execution->backend, &context) || !describe(output, pattern, &op))
                return GGML_STATUS_FAILED;
            const bool scratch = needs_scratch(output, op);
            if (scratch && !execution->workspace)
                return GGML_STATUS_FAILED;
            auto* dst         = static_cast<float*>(scratch ? ggml_backend_buffer_get_base(execution->workspace) : output->data);
            const auto stream = static_cast<CUDAStream>(context.stream);
            auto compute      = op.channels < 1024 ? kernel<256> : kernel<1024>;
            compute<<<unsigned((op.positions + 127) / 128), 128, 0, stream>>>(
                static_cast<const float*>(op.x->data), static_cast<const float*>(op.gain->data), dst, int(op.channels), op.positions, op.inner, op.eps);
            CUDAError error = cuda_last_error();
            if (error == cuda_success && scratch)
                error = cuda_copy_async(output->data, dst, ggml_nbytes(output), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_norm_channel(ggml_backend_dev_t device) {
#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.norm_channel." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CONT;
        desc.priority             = 250;
        desc.match                = sd_norm_channel::match;
        desc.optimize             = sd_norm_channel::optimize;
        desc.prepare              = sd_norm_channel::prepare;
        desc.destroy              = sd_norm_channel::destroy;
        desc.execute              = sd_norm_channel::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#else
        (void)device;
#endif
    }
}
