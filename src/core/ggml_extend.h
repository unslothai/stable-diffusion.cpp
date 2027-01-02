#ifndef __SD_CORE_GGML_EXTEND_H__
#define __SD_CORE_GGML_EXTEND_H__

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/ggml_extensions.h"
#include "ggml-backend.h"
#include "ggml.h"

struct GGMLRunnerContext;

constexpr uint32_t GGML_PRECISION_F32_VULKAN = 1u << 0;
constexpr uint32_t GGML_PRECISION_F32_ROCM   = 1u << 1;

#define EPS 1e-05f

#ifdef SD_USE_SYSTEM_GGML
static_assert(GGML_MAX_NAME >= 64, "GGML_MAX_NAME must be at least 64");
#else
static_assert(GGML_MAX_NAME >= 160, "GGML_MAX_NAME must be at least 160");
#endif

#ifndef SD_USE_UPSTREAM_GGML
inline bool sd_ggml_type_is_fp8(ggml_type type) {
#ifndef SD_FP8_E5M2_AS_F16
    if (type == GGML_TYPE_F8_E5M2) {
        return true;
    }
#endif
    return type == GGML_TYPE_F8_E4M3;
}
#endif

ggml_tensor* ggml_ext_cont(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

// torch like permute
ggml_tensor* ggml_ext_torch_permute(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* x,
                                    int axis0,
                                    int axis1,
                                    int axis2,
                                    int axis3);

// [C, W, H, T] -> [W, H, T, C]. On Vulkan as a 2D transpose, which is copied in tiles. The 4D permute has its innermost
// axis in dimension 3, takes ggml's value by value copy, and that is 20 times slower on a Radeon.
ggml_tensor* ggml_ext_channels_last(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

ggml_tensor* ggml_ext_slice(GGMLRunnerContext* runner_ctx,
                            ggml_tensor* x,
                            int dim,
                            int64_t start,
                            int64_t end,
                            bool cont = true);

// Keep a producer and its tile-local consumers together up to their final write.
template <typename Visit>
void ggml_ext_for_each_token_tile(GGMLRunnerContext* ctx, ggml_tensor* input, int64_t begin, int64_t end, int64_t rows, bool contiguous, Visit&& visit) {
    GGML_ASSERT(rows > 0 && begin >= 0 && begin <= end && end <= input->ne[1]);
    for (int64_t start = begin; start < end;) {
        const int64_t stop = start + std::min(rows, end - start);
        visit(ggml_ext_slice(ctx, input, 1, start, stop, contiguous), start, stop);
        start = stop;
    }
}

// example: [N, 3*C, H, W] => ([N, C, H, W], [N, C, H, W], [N, C, H, W])
std::vector<ggml_tensor*> ggml_ext_chunk(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* x,
                                         int num,
                                         int64_t dim,
                                         bool cont = true);

ggml_tensor* ggml_ext_silu_act(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool gate_first = true);

// Without gate, hidden contains [hidden, gate] packed along ne[0].
ggml_tensor* ggml_ext_situ(GGMLRunnerContext* runner_ctx, ggml_tensor* hidden, ggml_tensor* gate = nullptr);

ggml_tensor* ggml_ext_scale(GGMLRunnerContext* runner_ctx, ggml_tensor* x, float factor, bool inplace = false);

// scale and optional shift must already be broadcastable to x in ggml layout.
// Computes (x + x * scale) + shift; F32 uses sd.modulate.v1 when supported by ctx->backend.
ggml_tensor* ggml_ext_modulate(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* x,
                               ggml_tensor* shift,
                               ggml_tensor* scale);

ggml_tensor* ggml_ext_gelu(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace = false);

ggml_tensor* ggml_ext_gelu_quick(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace = false);

// The matrix multiply of ggml_ext_linear without its input/output scaling and bias.
ggml_tensor* ggml_ext_linear_matmul(ggml_context* ctx,
                                    ggml_tensor* x,
                                    ggml_tensor* w,
                                    bool force_prec_f32);

ggml_tensor* ggml_ext_linear(GGMLRunnerContext* runner_ctx,
                             ggml_tensor* x,
                             ggml_tensor* w,
                             ggml_tensor* b,
                             bool force_prec_f32 = false,
                             float scale         = 1.f);

ggml_tensor* ggml_ext_linear_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                           ggml_tensor* x,
                                           ggml_tensor* w,
                                           ggml_tensor* weight_scale,
                                           ggml_tensor* b,
                                           int convrot_group_size,
                                           float scale = 1.f);

ggml_tensor* ggml_ext_pad_ext(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              int lp0,
                              int rp0,
                              int lp1,
                              int rp1,
                              int lp2,
                              int rp2,
                              int lp3,
                              int rp3,
                              bool circular_x = false,
                              bool circular_y = false);

ggml_tensor* ggml_ext_pad(GGMLRunnerContext* runner_ctx,
                          ggml_tensor* x,
                          int p0,
                          int p1,
                          int p2          = 0,
                          int p3          = 0,
                          bool circular_x = false,
                          bool circular_y = false);

// ggml layout: x [L, IC, N], w [K, IC/groups, OC], b [OC], result [OL, OC, N].
// force_prec_f32 keeps both input patches and weights in F32.
ggml_tensor* ggml_ext_conv_1d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0              = 1,
                              int p0              = 0,
                              int d0              = 1,
                              int64_t groups      = 1,
                              bool force_prec_f32 = false);

// w: [OC，IC, KH, KW]
// x: [N, IC, IH, IW]
// b: [OC,]
// result: [N, OC, OH, OW]
ggml_tensor* ggml_ext_conv_2d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0          = 1,
                              int s1          = 1,
                              int p0          = 0,
                              int p1          = 0,
                              int d0          = 1,
                              int d1          = 1,
                              bool direct     = false,
                              bool circular_x = false,
                              bool circular_y = false,
                              float scale     = 1.f);

// Kernels of vulkan/video_vae.cpp. The layers return nullptr where there is none: the caller builds them from ggml's operations.
bool ggml_ext_video_vae_kernels(GGMLRunnerContext* runner_ctx);
// 3x3 or 3x3x3 convolution without stride. before, after: frames that stand around x, or nullptr.
ggml_tensor* ggml_ext_vae_conv_3d(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, ggml_tensor* before, ggml_tensor* after, int p0, int p1);
ggml_tensor* ggml_ext_vae_channel_norm(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* weight, float eps, bool silu);
// [C, T, H, W] -> [channels, T * time - skip, H * space, W * space], plus add (or nullptr).
ggml_tensor* ggml_ext_vae_shuffle(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* add, int64_t channels, int time, int space, int skip);

// w: [OC，IC, KD, 1 * 1]
// x: [N, IC, IH, IW]
// b: [OC,]
// result: [N*OC, OD, OH, OW]
ggml_tensor* ggml_ext_conv_3d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int64_t IC,
                              int s0              = 1,
                              int s1              = 1,
                              int s2              = 1,
                              int p0              = 0,
                              int p1              = 0,
                              int p2              = 0,
                              int d0              = 1,
                              int d1              = 1,
                              int d2              = 1,
                              bool force_prec_f32 = false,
                              bool direct         = false,
                              float scale         = 1.f,
                              bool allow_conv2d   = false);

// A tensor of this type and shape from parts of a few rows (dimension 1), each one written to its place. row_bytes: memory
// that one row needs on the way. SD_ROWS_MB: most memory of one part.
ggml_tensor* ggml_ext_by_rows(GGMLRunnerContext* runner_ctx, ggml_type type, int64_t W, int64_t H, int64_t T, int64_t C, double row_bytes, const std::function<ggml_tensor*(int64_t, int64_t)>& part);

// 3D convolution without stride, computed a few rows at a time, so that its work memory stays small for any picture.
// x: [IC, T, H, W], w as for ggml_ext_conv_3d, with an odd kernel in space. past: [IC, KD - 1, H, W] in F16, the frames before x
// (nullptr for KD == 1). They are replaced by the last frames of x, which needs runner_ctx->graph. no_past: they are still zeros.
ggml_tensor* ggml_ext_conv_3d_rows(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, ggml_tensor** past, bool no_past, int p0, int p1);

// Constant and cast helpers require the built-in tensors initialized by GGMLRunner.
ggml_tensor* ggml_ext_full(GGMLRunnerContext* runner_ctx,
                           float value,
                           int64_t ne0,
                           int64_t ne1,
                           int64_t ne2,
                           int64_t ne3);

ggml_tensor* ggml_ext_zeros(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

ggml_tensor* ggml_ext_zeros_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

ggml_tensor* ggml_ext_ones(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

ggml_tensor* ggml_ext_ones_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

ggml_tensor* ggml_ext_cast_f32(GGMLRunnerContext* runner_ctx, ggml_tensor* a);

// q: [N, L_q, C(n_head*d_head)] or [N*n_head, L_q, d_head]
// k: [N, L_k, n_kv_head*d_head] or [N*n_kv_head, L_k, d_head]
// v: [N, L_k, n_kv_head*d_head] or [N, L_k, n_kv_head, d_head]
// mask: [N, L_q, L_k]
// return: [N, L_q, C]
ggml_tensor* ggml_ext_attention_ext(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* q,
                                    ggml_tensor* k,
                                    ggml_tensor* v,
                                    int64_t n_head,
                                    ggml_tensor* mask     = nullptr,
                                    bool skip_reshape     = false,
                                    bool flash_attn       = false,
                                    float kv_scale        = 1.0f,
                                    bool* used_flash_attn = nullptr);

// Flash attention on inputs that are already in the head-major layout the kernel reads:
// q: F32 [d_head, L_q, n_head * N], k/v: F16 [d_head, L_k, n_kv_head * N] with the kv_scale
// already applied. Builds the same flash_attn_ext + output scaling as ggml_ext_attention_ext
// (skip_reshape, unmasked), so the result is identical; returns nullptr when the backend lacks
// flash attention for these inputs (the caller then uses ggml_ext_attention_ext).
// mask (optional): as for ggml_ext_attention_ext's flash path (mask->ne[3] == 1).
// return: [N, L_q, n_head * d_head]
ggml_tensor* ggml_ext_attention_prepared(ggml_context* ctx,
                                         ggml_backend_t backend,
                                         ggml_tensor* q,
                                         ggml_tensor* k,
                                         ggml_tensor* v,
                                         int64_t n_head,
                                         int64_t N,
                                         float kv_scale,
                                         ggml_tensor* mask = nullptr);

struct GGMLAttentionTile {
    ggml_tensor* input;  // contiguous rows of inputs[input_index]
    size_t input_index;
    int64_t sequence_offset;
    ggml_tensor* indices;  // token_indices for these rows
};

struct GGMLAttentionKV {
    ggml_tensor* key;
    ggml_tensor* value;
};

// Probe the actual K/V storage and query tile shapes.
bool ggml_ext_supports_tiled_flash_attention(ggml_backend_t backend,
                                             int64_t head_dim,
                                             int64_t heads,
                                             int64_t tokens,
                                             int64_t batch,
                                             const std::vector<int64_t>& tile_lengths);

// Dense self-attention on backends where ggml_ext_supports_tiled_flash_attention holds.
// Input spans are consecutive [features, tokens, batch] tensors. token_indices
// is a vector of consecutive row indices starting at zero. In GGML dimension order, the
// projection callbacks return F32 Q/K as [head_dim, tokens, heads, batch] and V as
// [head_dim, heads, tokens, batch]. The consumer receives [head_dim * heads,
// tokens, batch] and returns its final node to schedule before the next tile.
void ggml_ext_flash_attention_tiled(
    GGMLRunnerContext* ctx,
    const std::vector<ggml_tensor*>& inputs,
    ggml_tensor* token_indices,
    int64_t head_dim,
    int64_t heads,
    int64_t tile_rows,
    float kv_scale,
    const std::function<GGMLAttentionKV(const GGMLAttentionTile&)>& project_kv,
    const std::function<ggml_tensor*(const GGMLAttentionTile&)>& project_query,
    const std::function<ggml_tensor*(const GGMLAttentionTile&, ggml_tensor*)>& consume_output);

ggml_tensor* ggml_ext_layer_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 float eps = EPS);

// Group norm that records its statistics, or applies the recorded ones (see GroupNormStats).
ggml_tensor* ggml_ext_group_norm_shared(GGMLRunnerContext* runner_ctx,
                                        ggml_tensor* x,
                                        ggml_tensor* w,
                                        ggml_tensor* b,
                                        int num_groups,
                                        float eps);

ggml_tensor* ggml_ext_group_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 int num_groups = 32,
                                 float eps      = 1e-6f);

// True when GROUP_NORM normalises every dim-3 slice, so frames / batch items may share one op. SYCL, OpenCL
// and unverified backends cover only slice 0.
bool ggml_ext_group_norm_batches_dim3(ggml_backend_t backend);

ggml_tensor* ggml_ext_timestep_embedding(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* timesteps,
                                         int dim,
                                         int max_period    = 10000,
                                         float time_factor = 1.0f);

ggml_tensor* ggml_ext_vec_concat(GGMLRunnerContext* runner_ctx, std::vector<ggml_tensor*>& tensors, int dim);

#ifndef SD_USE_UPSTREAM_GGML
ggml_tensor* ggml_ext_mul_mat_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* weight,
                                            ggml_tensor* input,
                                            ggml_tensor* weight_scale,
                                            ggml_tensor* bias,
                                            int group_size,
                                            ggml_tensor* input_scale = nullptr);

ggml_tensor* ggml_ext_quantize_i8_convrot(GGMLRunnerContext* runner_ctx, ggml_tensor* input, int group_size);

// Packed I8 [K/2, N], low nibble first. W4A8 uses a 16-entry F32 codebook
// and F8_E4M3 [K/16, N] relative scales. F32 inputs get an explicit quantize node.
ggml_tensor* ggml_ext_mul_mat_w4_convrot(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* weight,
                                         ggml_tensor* input,
                                         ggml_tensor* weight_scale,
                                         ggml_tensor* s_channel,
                                         ggml_tensor* s_rel,
                                         ggml_tensor* bias,
                                         SDW4Kind kind,
                                         int group_size);

// Q/K: contiguous F32 [D, tokens, heads, batch], V: contiguous F16 in the same layout.
// Output: F32 [D, query heads, query tokens, batch]. Unmasked inference. The Vulkan kernels also read F32 or F16
// views with contiguous rows and take v_scale, which multiplies V before an FP16 copy and divides the output.
ggml_tensor* ggml_ext_sage_attn(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* q,
                                ggml_tensor* k,
                                ggml_tensor* v,
                                float scale,
                                ggml_sage_attn_mode mode,
                                float v_scale = 1.f);

// Noncausal Sol-Attn: contiguous F32 Q/K/V [128, tokens, heads, batch], output [128, heads, tokens, batch].
ggml_tensor* ggml_ext_sol_attn(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* q,
                               ggml_tensor* k,
                               ggml_tensor* v,
                               float scale,
                               float tau);

// Contiguous F32 Q [D*heads, W*H], K/V [D*kv_heads, W*H*planes].
// Returns Q's layout, or nullptr when the backend has no compatible kernel.
ggml_tensor* ggml_ext_window_attn(GGMLRunnerContext* runner_ctx,
                                  ggml_tensor* q,
                                  ggml_tensor* k,
                                  ggml_tensor* v,
                                  const SDWindowAttentionParams& params);
#endif

bool ggml_ext_fused_rope_and_modulate(ggml_backend_t backend);

// x: F32 [head_dim, heads, tokens, batch], pe: F32 [2, 2, rot_dim/2, tokens].
// Returns [head_dim, tokens, heads*batch]; channels beyond rot_dim are unchanged.
ggml_tensor* ggml_ext_rope_apply(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* pe,
                                 bool interleaved = true);

ggml_tensor* ggml_ext_repeat_4d(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* x,
                                int64_t ne0,
                                int64_t ne1,
                                int64_t ne2,
                                int64_t ne3);

ggml_tensor* ggml_ext_repeat(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* shape);

ggml_tensor* ggml_ext_embedding(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* weight,
                                ggml_tensor* input_ids,
                                ggml_tensor* weight_scale = nullptr,
                                int group_size            = 0);

ggml_tensor* ggml_ext_prepare_linear_weight(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* w,
                                            ggml_tensor* x,
                                            bool force_prec_f32);

ggml_tensor* ggml_ext_prepare_i8_input(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

bool ggml_ext_force_prec_f32(GGMLRunnerContext* runner_ctx,
                             bool requested,
                             uint32_t flags);

#ifndef SD_USE_UPSTREAM_GGML
ggml_tensor* ggml_ext_linear_w4_convrot(GGMLRunnerContext* runner_ctx,
                                        ggml_tensor* x,
                                        ggml_tensor* w,
                                        ggml_tensor* ws,
                                        ggml_tensor* sc,
                                        ggml_tensor* sr,
                                        ggml_tensor* bias,
                                        SDW4Kind kind,
                                        int group,
                                        float scale = 1.f);
#endif

ggml_tensor* ggml_ext_conv_2d_grouped(GGMLRunnerContext* runner_ctx,
                                      ggml_tensor* x,
                                      ggml_tensor* w,
                                      ggml_tensor* b,
                                      int groups,
                                      int s0          = 1,
                                      int s1          = 1,
                                      int p0          = 0,
                                      int p1          = 0,
                                      int d0          = 1,
                                      int d1          = 1,
                                      bool direct     = false,
                                      bool circular_x = false,
                                      bool circular_y = false,
                                      float scale     = 1.f);

#endif  // __SD_CORE_GGML_EXTEND_H__
