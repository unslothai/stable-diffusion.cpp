#include <climits>
#include <cstdlib>
#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

// Group norm with scale, shift and SiLU of the UNet and the picture decoders. ggml runs one block per group, which
// leaves large cards idle, and then three more passes. Here every channel is cut into segments: the first launch sums
// all of them, the second writes the result. One or two values per channel that were added before the norm (the bias of
// the convolution, the time step) cost nothing here: they move the mean. GGML_CUDA_GROUP_NORM_PAR=0 turns it off.
namespace SD_CUDA_NAMESPACE {
    namespace sd_group_norm {
        constexpr int segment_floats    = 8192;
        constexpr int segment_threads   = 256;
        constexpr int group_threads     = 1024;
        constexpr int64_t group_at_once = 40960;  // up to this many values per group one block per group is faster

        struct Shape {
            int channels;   // of one picture
            int per_group;  // channels
            int plane;      // vectors of V floats per channel
            int segments;   // per channel
            int segment;    // vectors
            float eps;
        };

        static bool enabled() {
            static const bool value = [] {
                const char* setting = std::getenv("GGML_CUDA_GROUP_NORM_PAR");
                return !setting || std::atoi(setting) != 0;
            }();
            return value;
        }

        template <int V>
        struct Vector {
            using type = float;
        };
        template <>
        struct Vector<4> {
            using type = float4;
        };

        // The sums are taken around one value of the group, so that a large mean does not cancel the variance.
        static __device__ __forceinline__ void accumulate(float value, float pivot, float2& sum) {
            const float d = value - pivot;
            sum.x += d;
            sum.y += d * d;
        }
        static __device__ __forceinline__ void accumulate(float4 value, float pivot, float2& sum) {
            const float a = value.x - pivot, b = value.y - pivot, c = value.z - pivot, d = value.w - pivot;
            sum.x += (a + b) + (c + d);
            sum.y += (a * a + b * b) + (c * c + d * d);
        }

        template <int Threads>
        static __device__ __forceinline__ float2 block_sum(float2 value, float2* warps) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value.x += cuda_shuffle_xor(value.x, offset);
                value.y += cuda_shuffle_xor(value.y, offset);
            }
            const int lane = threadIdx.x % 32;
            if (lane == 0)
                warps[threadIdx.x / 32] = value;
            __syncthreads();
            value = lane < Threads / 32 ? warps[lane] : make_float2(0.f, 0.f);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value.x += cuda_shuffle_xor(value.x, offset);
                value.y += cuda_shuffle_xor(value.y, offset);
            }
            return value;
        }

        // What is added to a channel before and after the norm.
        struct Vectors {
            const float* before[2];
            const float* weight;
            const float* bias;
        };
        static __device__ __forceinline__ float added(const Vectors& vectors, int channel) {
            float sum = vectors.before[0] ? vectors.before[0][channel] : 0.f;
            if (vectors.before[1])
                sum += vectors.before[1][channel];
            return sum;
        }

        struct Moments {
            float mean;
            float scale;
        };
        static __device__ __forceinline__ Moments moments(float2 sum, float pivot, float count, float eps) {
            const float mean = sum.x / count;
            return {pivot + mean, rsqrtf(fmaxf(sum.y / count - mean * mean, 0.f) + eps)};
        }

        template <bool Silu>
        static __device__ __forceinline__ float apply(float value, float mean, float scale, float shift) {
            const float y = (value - mean) * scale + shift;
            return Silu ? y / (1.f + expf(-y)) : y;
        }
        template <bool Silu>
        static __device__ __forceinline__ float4 apply(float4 value, float mean, float scale, float shift) {
            return make_float4(apply<Silu>(value.x, mean, scale, shift), apply<Silu>(value.y, mean, scale, shift),
                               apply<Silu>(value.z, mean, scale, shift), apply<Silu>(value.w, mean, scale, shift));
        }

        template <int V>
        static __global__ void sum_segment(const float* src, const Vectors vectors, float2* sums, float* pivots, const Shape shape) {
            using T           = typename Vector<V>::type;
            const int segment = blockIdx.x, channel = blockIdx.y, group = channel / shape.per_group;
            const float pivot  = src[int64_t(group) * shape.per_group * shape.plane * V];
            const float around = pivot - added(vectors, channel % shape.channels);
            const T* x         = reinterpret_cast<const T*>(src) + int64_t(channel) * shape.plane + int64_t(segment) * shape.segment;
            const int count    = min(shape.segment, shape.plane - segment * shape.segment);
            float2 sum         = make_float2(0.f, 0.f);
            for (int i = threadIdx.x; i < count; i += segment_threads)
                accumulate(x[i], around, sum);
            __shared__ float2 warps[segment_threads / 32];
            sum = block_sum<segment_threads>(sum, warps);
            if (threadIdx.x == 0) {
                sums[int64_t(channel) * shape.segments + segment] = sum;
                if (segment == 0 && channel % shape.per_group == 0)
                    pivots[group] = pivot;
            }
        }

        template <int V, bool Silu>
        static __global__ void write_segment(const float* src, const Vectors vectors, float* dst, const float2* sums, const float* pivots, const Shape shape) {
            using T           = typename Vector<V>::type;
            const int segment = blockIdx.x, channel = blockIdx.y, group = channel / shape.per_group;
            const int parts   = shape.per_group * shape.segments;
            const float2* own = sums + int64_t(group) * parts;
            float2 sum        = make_float2(0.f, 0.f);
            for (int i = threadIdx.x; i < parts; i += segment_threads) {
                sum.x += own[i].x;
                sum.y += own[i].y;
            }
            __shared__ float2 warps[segment_threads / 32];
            sum                   = block_sum<segment_threads>(sum, warps);
            const Moments norm    = moments(sum, pivots[group], float(shape.per_group) * float(shape.plane * V), shape.eps);
            const int own_channel = channel % shape.channels;
            const float mean      = norm.mean - added(vectors, own_channel);
            const float scale     = vectors.weight ? norm.scale * vectors.weight[own_channel] : norm.scale;
            const float shift     = vectors.bias ? vectors.bias[own_channel] : 0.f;
            const int64_t offset  = int64_t(channel) * shape.plane + int64_t(segment) * shape.segment;
            const T* x            = reinterpret_cast<const T*>(src) + offset;
            T* y                  = reinterpret_cast<T*>(dst) + offset;
            const int count       = min(shape.segment, shape.plane - segment * shape.segment);
            for (int i = threadIdx.x; i < count; i += segment_threads)
                y[i] = apply<Silu>(x[i], mean, scale, shift);
        }

        template <int V, bool Silu>
        static __global__ void whole_group(const float* src, const Vectors vectors, float* dst, const Shape shape) {
            using T              = typename Vector<V>::type;
            const int group      = blockIdx.x;
            const int count      = shape.per_group * shape.plane;
            const int64_t offset = int64_t(group) * count;
            const T* x           = reinterpret_cast<const T*>(src) + offset;
            T* y                 = reinterpret_cast<T*>(dst) + offset;
            const float pivot    = src[offset * V];
            float2 sum           = make_float2(0.f, 0.f);
            for (int i = threadIdx.x; i < count; i += group_threads)
                accumulate(x[i], pivot - added(vectors, (group * shape.per_group + i / shape.plane) % shape.channels), sum);
            __shared__ float2 warps[group_threads / 32];
            const Moments norm = moments(block_sum<group_threads>(sum, warps), pivot, float(count) * V, shape.eps);
            for (int i = threadIdx.x; i < count; i += group_threads) {
                const int channel = (group * shape.per_group + i / shape.plane) % shape.channels;
                y[i]              = apply<Silu>(x[i], norm.mean - added(vectors, channel), vectors.weight ? norm.scale * vectors.weight[channel] : norm.scale,
                                                vectors.bias ? vectors.bias[channel] : 0.f);
            }
        }

        static bool describe(const ggml_tensor* node, Shape* shape, int* vector, bool* at_once) {
            SDGroupNormParams params;
            if (!sd_ggml_group_norm_describe(node, &params))
                return false;
            const auto* x        = node->src[0];
            const int64_t plane  = x->ne[0] * x->ne[1];
            const int64_t blocks = x->ne[2] * x->ne[3];
            if (ggml_nelements(x) > INT_MAX || blocks > 65535)
                return false;
            *vector          = plane % 4 == 0 ? 4 : 1;
            shape->channels  = int(x->ne[2]);
            shape->per_group = int(x->ne[2] / params.groups);
            shape->plane     = int(plane / *vector);
            shape->segment   = shape->plane < segment_floats / *vector ? shape->plane : segment_floats / *vector;
            shape->segments  = (shape->plane + shape->segment - 1) / shape->segment;
            shape->eps       = params.eps;
            *at_once         = plane * shape->per_group <= group_at_once;
            return true;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            Shape shape;
            int vector;
            bool at_once;
            return describe(node, &shape, &vector, &at_once);
        }

        // The value per channel of an ADD that can be left to the norm.
        static const ggml_tensor* added_before(const ggml_tensor* add) {
            const auto *x = add->src[0], *value = add->src[1];
            return add->op == GGML_OP_ADD && !add->view_src && add->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                           ggml_are_same_shape(add, x) && value->type == GGML_TYPE_F32 && ggml_is_contiguous(value) && value->ne[0] == 1 &&
                           value->ne[1] == 1 && value->ne[2] == x->ne[2] && value->ne[3] == 1
                       ? value
                       : nullptr;
        }

        // [ADD [ADD]] norm [SiLU]
        struct Operation {
            const ggml_tensor* x;
            const ggml_tensor* before[2];
            const ggml_tensor* norm;
            bool silu;
            int count;
        };
        template <typename Node>
        static bool describe(Node&& node, int available, Operation* op) {
            *op   = {};
            int i = 0;
            for (; i < 2 && i < available; ++i) {
                op->before[i] = added_before(node(i));
                if (!op->before[i] || (i > 0 && node(i)->src[0] != node(i - 1)))
                    break;
            }
            if (i < 2)
                op->before[i] = nullptr;
            if (i >= available || (i > 0 && node(i)->src[0] != node(i - 1)))
                return false;
            op->norm = node(i);
            if (!supports(nullptr, op->norm, nullptr))
                return false;
            op->x            = i > 0 ? node(0)->src[0] : op->norm->src[0];
            op->count        = i + 1;
            const auto* silu = i + 1 < available ? node(i + 1) : nullptr;
            op->silu         = silu && silu->op == GGML_OP_UNARY && silu->src[0] == op->norm && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU &&
                               silu->type == GGML_TYPE_F32 && ggml_is_contiguous(silu);
            op->count += op->silu;
            return true;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            Operation op;
            return describe([&](int i) { return ggml_graph_node(g, first + i); }, ggml_graph_n_nodes(g) - first, &op) ? op.count : 0;
        }

        // The time step is computed between the two additions, and views may stand before the norm: move the additions there.
        static void optimize(ggml_backend_dev_t, ggml_cgraph* graph, void*) {
            for (int i = 1; i < ggml_graph_n_nodes(graph); ++i) {
                if (!supports(nullptr, ggml_graph_node(graph, i), nullptr))
                    continue;
                for (int next = i, step = 0; step < 2; ++step, --next) {
                    const auto* add = ggml_graph_node(graph, next)->src[0];
                    if (!added_before(add))
                        break;
                    int at = next - 1;
                    while (at >= 0 && at > next - 64 && ggml_graph_node(graph, at) != add)
                        --at;
                    if (at < 0 || ggml_graph_node(graph, at) != add || (at + 1 < next && !ggml_ext_graph_delay(graph, at, 1, next)))
                        break;
                }
            }
        }

        static size_t sums_bytes(const Shape& shape, int64_t batch) {
            return GGML_PAD(sizeof(float2) * shape.channels * batch * shape.segments, 256);
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            Operation op;
            Shape shape;
            int vector;
            bool at_once;
            if (!describe([&](int i) { return nodes[i]; }, count, &op) || !describe(op.norm, &shape, &vector, &at_once))
                return GGML_STATUS_FAILED;
            const int64_t batch = op.norm->ne[3];
            *workspace          = at_once ? 0 : sums_bytes(shape, batch) + sizeof(float) * (shape.channels / shape.per_group) * batch;
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        template <int V, bool Silu>
        static void launch(CUDAStream stream, const float* x, const Vectors& vectors, float* dst, char* work, const Shape& shape, int batch, bool at_once) {
            const int channels = shape.channels * batch;
            if (at_once) {
                whole_group<V, Silu><<<channels / shape.per_group, group_threads, 0, stream>>>(x, vectors, dst, shape);
                return;
            }
            auto* sums   = reinterpret_cast<float2*>(work);
            auto* pivots = reinterpret_cast<float*>(work + sums_bytes(shape, batch));
            const dim3 grid(shape.segments, channels);
            sum_segment<V><<<grid, segment_threads, 0, stream>>>(x, vectors, sums, pivots, shape);
            write_segment<V, Silu><<<grid, segment_threads, 0, stream>>>(x, vectors, dst, sums, pivots, shape);
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            Operation op;
            Shape shape;
            int vector;
            bool at_once;
            if (!cuda_context(execution->backend, &context) || !describe([&](int i) { return nodes[i]; }, count, &op) || op.count != count ||
                !describe(op.norm, &shape, &vector, &at_once) || (!at_once && !execution->workspace))
                return GGML_STATUS_FAILED;
            const auto data       = [](const ggml_tensor* tensor) { return tensor ? static_cast<const float*>(tensor->data) : nullptr; };
            const float* x        = data(op.x);
            auto* dst             = static_cast<float*>(nodes[count - 1]->data);
            auto* work            = at_once ? nullptr : static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            const auto stream     = static_cast<CUDAStream>(context.stream);
            const Vectors vectors = {{data(op.before[0]), data(op.before[1])}, data(op.norm->src[1]), data(op.norm->src[2])};
            if (vector == 4 && (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(dst)) % 16 != 0)
                return GGML_STATUS_FAILED;  // cannot happen: ggml aligns tensors to 128 bytes, and x is no view inside a row
            const int batch = int(op.norm->ne[3]);
            if (vector == 4)
                (op.silu ? launch<4, true> : launch<4, false>)(stream, x, vectors, dst, work, shape, batch, at_once);
            else
                (op.silu ? launch<1, true> : launch<1, false>)(stream, x, vectors, dst, work, shape, batch, at_once);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_group_norm(ggml_backend_dev_t device) {
        if (!sd_group_norm::enabled())
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.group_norm." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_group_norm_op();
        desc.priority             = 100;
        desc.supports             = sd_group_norm::supports;
        desc.match                = sd_group_norm::match;
        desc.prepare              = sd_group_norm::prepare;
        desc.destroy              = sd_group_norm::destroy;
        desc.execute              = sd_group_norm::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name      = "sd.shifted_group_norm." SD_CUDA_NAME ".v1";
        desc.op        = GGML_OP_ADD;
        desc.custom_op = nullptr;
        desc.supports  = nullptr;
        desc.optimize  = sd_group_norm::optimize;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        sd_ggml_group_norm_add_device(device);
    }
}
