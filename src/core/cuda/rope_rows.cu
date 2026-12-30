#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "core/cuda/rope_rows.h"
#include "core/ggml_extensions.h"

// The rotary positions of query and key, with the cast to F16 that follows the key's. rope.cu computes the place of every
// pair with 64-bit divisions. The same bits as rope.cu and ggml's cast. GGML_CUDA_CPY_ROWS=0 turns it off, like the other
// copies of whole rows.
namespace SD_CUDA_NAMESPACE {
    namespace sd_rope_rows {
        struct Layout {
            unsigned width, tokens, heads;  // units of four floats per row, rows per head, heads per picture
            size_t head, token, batch;      // distances in the source, in units
        };

        static bool enabled() {
            static const bool value = [] {
                const char* setting = std::getenv("GGML_CUDA_CPY_ROWS");
                return !setting || std::atoi(setting) != 0;
            }();
            return value;
        }

        static float param_f32(const ggml_tensor* node, int index) {
            float value;
            std::memcpy(&value, node->op_params + index, sizeof(value));
            return value;
        }

        template <typename T>
        static __device__ __forceinline__ void put(T* dst, size_t unit, float4 v, float scale) {
            if constexpr (std::is_same_v<T, float4>) {
                dst[unit] = v;
            } else {
                const half2 a = __floats2half2_rn(__fmul_rn(v.x, scale), __fmul_rn(v.y, scale)), b = __floats2half2_rn(__fmul_rn(v.z, scale), __fmul_rn(v.w, scale));
                dst[2 * unit]     = a;
                dst[2 * unit + 1] = b;
            }
        }

        template <typename T>
        static __global__ void rotate(const float4* x, const float4* pe, T* dst, const Layout layout, const unsigned units, const float scale) {
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x) {
                const unsigned row = i / layout.width, column = i - row * layout.width;
                const unsigned group = row / layout.tokens, token = row - group * layout.tokens;
                const unsigned batch = group / layout.heads, head = group - batch * layout.heads;
                const float4 v  = x[head * layout.head + token * layout.token + batch * layout.batch + column];
                const float4 *m = pe + 2 * (size_t(token) * layout.width + column), a = m[0], b = m[1];
                put(dst, i, make_float4(__fadd_rn(__fmul_rn(v.x, a.x), __fmul_rn(v.y, a.y)), __fadd_rn(__fmul_rn(v.x, a.z), __fmul_rn(v.y, a.w)), __fadd_rn(__fmul_rn(v.z, b.x), __fmul_rn(v.w, b.y)), __fadd_rn(__fmul_rn(v.z, b.z), __fmul_rn(v.w, b.w))), scale);
            }
        }

        static __global__ void cast(const float4* x, half2* dst, const unsigned units, const float scale) {
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x)
                put(dst, i, x[i], scale);
        }

        static unsigned blocks(int64_t units) {
            static const int most = [] {
                int device;
                cudaDeviceProp props;
                return cudaGetDevice(&device) == cuda_success && cudaGetDeviceProperties(&props, device) == cuda_success ? props.multiProcessorCount * 16 : 256;
            }();
            const int64_t wanted = (units + 255) / 256;
            return unsigned(wanted < most ? wanted : most);
        }

        static bool match_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            return rope_rows_supports(node);
        }

        // [rope], [rope, cast to F16] or [rope, scale, cast to F16]
        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g          = const_cast<ggml_cgraph*>(graph);
            const auto* rope = ggml_graph_node(g, first);
            if (!rope_rows_supports(rope))
                return 0;
            const auto* last = rope;
            for (int count = 2; count < 4 && first + count <= ggml_graph_n_nodes(g); ++count) {
                const auto* node = ggml_graph_node(g, first + count - 1);
                if (node->src[0] != last || !ggml_are_same_shape(node, rope) || !ggml_is_contiguous(node))
                    return 0;
                if (node->op == GGML_OP_CPY && node->type == GGML_TYPE_F16 && node->src[1] == node)
                    return count;
                if (node->op != GGML_OP_SCALE || node->type != GGML_TYPE_F32 || param_f32(node, 1) != 0.f)
                    return 0;
                last = node;
            }
            return 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            const auto* dst = nodes[count - 1];
            *workspace      = !dst->data && !dst->buffer && !dst->view_src ? 0 : ggml_nbytes(dst);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            auto* dst         = nodes[count - 1];
            const bool alias  = overlaps(dst, nodes[0]->src[0]) || overlaps(dst, nodes[0]->src[1]);
            if (alias && !execution->workspace)
                return GGML_STATUS_FAILED;
            void* output = alias ? ggml_backend_buffer_get_base(execution->workspace) : dst->data;
            auto error   = rope_rows_launch(stream, nodes[0], output, count > 1, count > 2 ? param_f32(nodes[1], 0) : 1.f);
            if (error == cuda_success && alias)
                error = cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    bool rope_rows_supports(const ggml_tensor* rope) {
        if (!sd_rope_rows::enabled() || ggml_ext_op_get(rope) != sd_ggml_rope_op() || !sd_ggml_rope_describe(rope))
            return false;
        int32_t interleaved;
        std::memcpy(&interleaved, ggml_ext_op_attributes(rope), sizeof(interleaved));
        const auto *x = rope->src[0], *pe = rope->src[1];
        return interleaved && x->nb[0] == sizeof(float) && x->ne[0] % 4 == 0 && 2 * pe->ne[2] == x->ne[0] && ggml_is_contiguous(pe) &&
               (x->nb[1] | x->nb[2] | x->nb[3] | x->view_offs | pe->view_offs) % 16 == 0 && ggml_nelements(x) / 4 <= UINT_MAX / 2;
    }

    CUDAError rope_rows_launch(CUDAStream stream, const ggml_tensor* rope, void* output, bool fp16, float scale) {
        const auto *x = rope->src[0], *pe = rope->src[1];
        if ((reinterpret_cast<uintptr_t>(x->data) | reinterpret_cast<uintptr_t>(pe->data) | reinterpret_cast<uintptr_t>(output)) % 16 != 0)
            return cuda_invalid_value;
        const sd_rope_rows::Layout layout = {unsigned(x->ne[0] / 4), unsigned(x->ne[2]), unsigned(x->ne[1]), x->nb[1] / 16, x->nb[2] / 16, x->nb[3] / 16};
        const unsigned units              = unsigned(ggml_nelements(x) / 4);
        const auto *values = static_cast<const float4*>(x->data), *table = static_cast<const float4*>(pe->data);
        if (fp16)
            sd_rope_rows::rotate<<<sd_rope_rows::blocks(units), 256, 0, stream>>>(values, table, static_cast<half2*>(output), layout, units, scale);
        else
            sd_rope_rows::rotate<<<sd_rope_rows::blocks(units), 256, 0, stream>>>(values, table, static_cast<float4*>(output), layout, units, scale);
        return cuda_last_error();
    }

    bool half_rows_supports(const ggml_tensor* src) {
        return sd_rope_rows::enabled() && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && reinterpret_cast<uintptr_t>(src->data) % 16 == 0 &&
               ggml_nelements(src) % 4 == 0 && ggml_nelements(src) / 4 <= UINT_MAX / 2;
    }

    CUDAError half_rows_launch(CUDAStream stream, const ggml_tensor* src, half* output, float scale) {
        const unsigned units = unsigned(ggml_nelements(src) / 4);
        sd_rope_rows::cast<<<sd_rope_rows::blocks(units), 256, 0, stream>>>(static_cast<const float4*>(src->data), reinterpret_cast<half2*>(output), units, scale);
        return cuda_last_error();
    }

    void register_rope_rows(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.rope_rows." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_rope_op();
        desc.priority             = 110;
        desc.supports             = sd_rope_rows::match_supports;
        desc.match                = sd_rope_rows::match;
        desc.prepare              = sd_rope_rows::prepare;
        desc.destroy              = sd_rope_rows::destroy;
        desc.execute              = sd_rope_rows::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
