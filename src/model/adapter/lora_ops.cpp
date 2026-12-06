#include "model/adapter/lora_ops.h"

#include <algorithm>
#include <cmath>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"

ggml_tensor* ggml_ext_mul_n_mode(GGMLRunnerContext* runner_ctx, ggml_tensor* a, ggml_tensor* b, int mode) {
    auto ctx = runner_ctx->ggml_ctx;
    // reshape A
    // swap 0th and nth axis
    a           = ggml_cont(ctx, ggml_permute(ctx, a, mode, mode != 1 ? 1 : 0, mode != 2 ? 2 : 0, mode != 3 ? 3 : 0));
    int64_t ne1 = a->ne[1];
    int64_t ne2 = a->ne[2];
    int64_t ne3 = a->ne[3];
    // make 2D
    a = ggml_cont(ctx, ggml_reshape_2d(ctx, a, a->ne[0], (ne3 * ne2 * ne1)));

    ggml_tensor* result = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, a, b)));

    // reshape output (same shape as a after permutation except first dim)
    result = ggml_reshape_4d(ctx, result, result->ne[0], ne1, ne2, ne3);
    // swap back 0th and nth axis
    result = ggml_permute(ctx, result, mode, mode != 1 ? 1 : 0, mode != 2 ? 2 : 0, mode != 3 ? 3 : 0);
    return result;
}

ggml_tensor* ggml_ext_kronecker(GGMLRunnerContext* runner_ctx, ggml_tensor* a, ggml_tensor* b) {
    auto ctx = runner_ctx->ggml_ctx;
    return ggml_mul(ctx,
                    ggml_interpolate(ctx,
                                     a,
                                     a->ne[0] * b->ne[0],
                                     a->ne[1] * b->ne[1],
                                     a->ne[2] * b->ne[2],
                                     a->ne[3] * b->ne[3],
                                     GGML_SCALE_MODE_NEAREST),
                    b);
}

ggml_tensor* ggml_ext_merge_lora(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* lora_down,
                                 ggml_tensor* lora_up,
                                 ggml_tensor* lora_mid) {
    auto ctx = runner_ctx->ggml_ctx;
    ggml_tensor* updown;
    // flat lora tensors to multiply it
    // ggml_n_dims drops the output dimension when a linear layer has one output.
    int lora_up_n_dims    = ggml_n_dims(lora_up);
    int64_t lora_up_rows  = lora_up_n_dims == 1 ? 1 : lora_up->ne[lora_up_n_dims - 1];
    lora_up               = ggml_reshape_2d(ctx, lora_up, ggml_nelements(lora_up) / lora_up_rows, lora_up_rows);
    auto lora_down_n_dims = ggml_n_dims(lora_down);
    // assume n_dims should always be a multiple of 2 (otherwise rank 1 doesn't work)
    lora_down_n_dims       = (lora_down_n_dims + lora_down_n_dims % 2);
    int64_t lora_down_rows = lora_down->ne[lora_down_n_dims - 1];
    lora_down              = ggml_reshape_2d(ctx, lora_down, ggml_nelements(lora_down) / lora_down_rows, lora_down_rows);

    // ggml_mul_mat requires tensor b transposed
    lora_down = ggml_cont(ctx, ggml_transpose(ctx, lora_down));
    if (lora_mid == nullptr) {
        updown = ggml_mul_mat(ctx, lora_up, lora_down);
        updown = ggml_cont(ctx, ggml_transpose(ctx, updown));
    } else {
        // undoing tucker decomposition for conv layers.
        // lora_mid  has shape (3,    3,   Rank, Rank)
        // lora_down has shape (Rank, In,  1,    1)
        // lora_up   has shape (Rank, Out, 1,    1)
        // conv layer shape is (3,    3,   Out,  In)
        updown = ggml_ext_mul_n_mode(runner_ctx, ggml_ext_mul_n_mode(runner_ctx, lora_mid, lora_down, 3), lora_up, 2);
        updown = ggml_cont(ctx, updown);
    }
    return updown;
}

ggml_tensor* ggml_ext_lokr_forward(GGMLRunnerContext* runner_ctx,
                                   ggml_tensor* h,    // Input: [q, ...] or [W, H, q, batch]
                                   ggml_tensor* w1,   // Outer C (Full rank)
                                   ggml_tensor* w1a,  // Outer A (Low rank part 1)
                                   ggml_tensor* w1b,  // Outer B (Low rank part 2)
                                   ggml_tensor* w2,   // Inner BA (Full rank)
                                   ggml_tensor* w2a,  // Inner A (Low rank part 1)
                                   ggml_tensor* w2b,  // Inner B (Low rank part 2)
                                   bool is_conv,
                                   WeightAdapter::ForwardParams::conv2d_params_t conv_params,
                                   float scale,
                                   const ggml_tensor* model_weight) {
    auto ctx     = runner_ctx->ggml_ctx;
    auto backend = runner_ctx->backend;
    GGML_ASSERT((w1 != nullptr || (w1a != nullptr && w1b != nullptr)));
    GGML_ASSERT((w2 != nullptr || (w2a != nullptr && w2b != nullptr)));

    // w1 = w1a @ w1b, w2 = w2a @ w2b: in ggml order w1b is [uq, r], w1a [r, up], w2b [vq*k*k, r], w2a [r, vp].
    int uq = (w1 != nullptr) ? (int)w1->ne[0] : (int)w1b->ne[0];
    int up = (w1 != nullptr) ? (int)w1->ne[1] : (int)w1a->ne[1];

    int q_actual = is_conv ? (int)h->ne[2] : (int)h->ne[0];
    int vq       = q_actual / uq;
    GGML_ASSERT(q_actual == (uq * vq) && "Input dimension mismatch for LoKR split");

    ggml_tensor* hb;

    if (!is_conv) {
        int vp                 = (w2 != nullptr) ? (int)w2->ne[1] : (int)w2a->ne[1];
        int64_t batch          = ggml_nrows(h);
        int64_t merge_batch_uq = batch;
        int64_t merge_batch_vp = batch;

        if (sd_backend_is(backend, "Vulkan")) {
            if (batch > 1) {
                int max_batch    = 65535;
                int max_batch_uq = max_batch / uq;
                merge_batch_uq   = 1;
                for (int i = max_batch_uq; i > 0; i--) {
                    if (batch % i == 0) {
                        merge_batch_uq = i;
                        break;
                    }
                }

                int max_batch_vp = max_batch / vp;
                merge_batch_vp   = 1;
                for (int i = max_batch_vp; i > 0; i--) {
                    if (batch % i == 0) {
                        merge_batch_vp = i;
                        break;
                    }
                }
            }
        }

        if (!ggml_is_contiguous(h)) {
            h = ggml_cont(ctx, h);
        }
        ggml_tensor* h_split = ggml_reshape_3d(ctx, h, vq, uq * merge_batch_uq, batch / merge_batch_uq);
        if (w2 != nullptr) {
            hb = ggml_mul_mat(ctx, w2, h_split);
        } else {
            hb = ggml_mul_mat(ctx, w2a, ggml_mul_mat(ctx, w2b, h_split));
        }

        if (batch > 1) {
            hb = ggml_reshape_3d(ctx, hb, vp, uq, batch);
        }
        ggml_tensor* hb_t = ggml_cont(ctx, ggml_transpose(ctx, hb));
        hb_t              = ggml_reshape_3d(ctx, hb_t, uq, vp * merge_batch_vp, batch / merge_batch_vp);

        ggml_tensor* hc_t;
        if (w1 != nullptr) {
            hc_t = ggml_mul_mat(ctx, w1, hb_t);
        } else {
            hc_t = ggml_mul_mat(ctx, w1a, ggml_mul_mat(ctx, w1b, hb_t));
        }

        if (batch > 1) {
            hc_t = ggml_reshape_3d(ctx, hc_t, up, vp, batch);
        }

        ggml_tensor* hc  = ggml_transpose(ctx, hc_t);
        ggml_tensor* out = ggml_reshape_4d(ctx, ggml_cont(ctx, hc), up * vp, h->ne[1], h->ne[2], h->ne[3]);
        return ggml_ext_scale(runner_ctx, out, scale);
    } else {
        if (!ggml_is_contiguous(h)) {
            h = ggml_cont(ctx, h);
        }
        int batch = (int)h->ne[3];
        // 1. Reshape input: [W, H, vq*uq, batch] -> [W, H, vq, uq * batch]
        ggml_tensor* h_split = ggml_reshape_4d(ctx, h, h->ne[0], h->ne[1], vq, uq * batch);

        // ggml_n_dims drops trailing singleton dims, so the kernel size comes from the model weight
        int64_t kw = 1, kh = 1;
        if (model_weight != nullptr) {
            if (model_weight->ne[2] == q_actual) {  // [kw, kh, in, out]; a 2D [in, out] weight is 1x1
                kw = model_weight->ne[0];
                kh = model_weight->ne[1];
            }
        } else if (w2 != nullptr) {
            if (w2->ne[2] == vq) {
                kw = w2->ne[0];
                kh = w2->ne[1];
            }
        } else {
            int64_t kk = ggml_nelements(w2b) / ((int64_t)vq * w2a->ne[0]);
            kw = kh = (int64_t)std::lround(std::sqrt((double)kk));
        }
        // conv factor -> [kw, kh, vq, n] from 4D, flat 2D [vq*kh*kw, n] or [1, 1, vq*kh*kw, n] storage
        auto as_conv_kernel = [&](ggml_tensor* t) -> ggml_tensor* {
            if (t->ne[0] == kw && t->ne[1] == kh && t->ne[2] == vq) {
                return t;
            }
            int64_t n;
            if (t->ne[0] == vq * kw * kh && t->ne[2] == 1 && t->ne[3] == 1) {
                n = t->ne[1];
            } else {
                GGML_ASSERT(t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == vq * kw * kh && "LoKR conv factor shape mismatch");
                n = t->ne[3];
            }
            return ggml_reshape_4d(ctx, t, kw, kh, vq, n);
        };

        if (w2 != nullptr) {
            w2 = as_conv_kernel(w2);
            hb = ggml_ext_conv_2d(runner_ctx, h_split, w2, nullptr,
                                  conv_params.s0,
                                  conv_params.s1,
                                  conv_params.p0,
                                  conv_params.p1,
                                  conv_params.d0,
                                  conv_params.d1,
                                  conv_params.direct,
                                  conv_params.circular_x,
                                  conv_params.circular_y,
                                  conv_params.scale);
        } else {
            // swap a and b order for conv lora
            ggml_tensor* a = w2b;
            ggml_tensor* b = w2a;

            a = as_conv_kernel(a);
            // w2a [vp, rank] is a 1x1 kernel; with rank 1 ggml_ext_conv_2d cannot tell it from a 4D one
            if (b->ne[2] == 1 && b->ne[3] == 1 && b->ne[0] == a->ne[3]) {
                b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], b->ne[1]);
            }
            ggml_tensor* ha = ggml_ext_conv_2d(runner_ctx, h_split, a, nullptr,
                                               conv_params.s0,
                                               conv_params.s1,
                                               conv_params.p0,
                                               conv_params.p1,
                                               conv_params.d0,
                                               conv_params.d1,
                                               conv_params.direct,
                                               conv_params.circular_x,
                                               conv_params.circular_y,
                                               conv_params.scale);

            // not supporting lora_mid here
            hb = ggml_ext_conv_2d(runner_ctx, ha,
                                  b,
                                  nullptr,
                                  1,
                                  1,
                                  0,
                                  0,
                                  1,
                                  1,
                                  conv_params.direct,
                                  conv_params.circular_x,
                                  conv_params.circular_y,
                                  conv_params.scale);
        }

        // Current hb shape: [W_out, H_out, vp, uq * batch]
        int w_out = (int)hb->ne[0];
        int h_out = (int)hb->ne[1];
        int vp    = (int)hb->ne[2];

        // ggml_tensor* hb_cat = ggml_reshape_4d(ctx, hb, w_out , h_out , vp * uq, batch);
        // [W_out, H_out, vp * uq,  batch]
        // Now left to compute (W1 kr Id) * hb_cat == (W1 kr W2) cv h

        // merge the uq groups of size vp*w_out*h_out, batch kept separate
        ggml_tensor* hb_merged = ggml_reshape_3d(ctx, hb, w_out * h_out * vp, uq, batch);
        ggml_tensor* hc_t;
        ggml_tensor* hb_merged_t = ggml_cont(ctx, ggml_transpose(ctx, hb_merged));
        if (w1 != nullptr) {
            // Would be great to be able to transpose w1 instead to avoid transposing both hb and hc
            hc_t = ggml_mul_mat(ctx, w1, hb_merged_t);
        } else {
            hc_t = ggml_mul_mat(ctx, w1a, ggml_mul_mat(ctx, w1b, hb_merged_t));
        }
        ggml_tensor* hc = ggml_transpose(ctx, hc_t);
        // ungroup
        ggml_tensor* out = ggml_reshape_4d(ctx, ggml_cont(ctx, hc), w_out, h_out, up * vp, batch);
        return ggml_ext_scale(runner_ctx, out, scale);
    }
}

ggml_tensor* ggml_ext_lokr_weight_diff(GGMLRunnerContext* runner_ctx,
                                       ggml_tensor* w1,
                                       ggml_tensor* w2,
                                       const ggml_tensor* model_weight) {
    auto ctx = runner_ctx->ggml_ctx;
    // kron(w1 unsqueezed over w2's kernel dims, w2) = kron([1, uq, up], [K, vq, vp]) in ggml order, the layout
    // of a linear, Conv1d or Conv2d weight. K comes from the model weight: ggml_n_dims(w2) drops singleton dims.
    if (model_weight != nullptr && ggml_n_dims(w1) <= 2) {
        const int64_t uq  = w1->ne[0];
        const int64_t up  = w1->ne[1];
        const int64_t nw2 = ggml_nelements(w2);
        int nd            = std::max(2, ggml_n_dims(model_weight));
        int natural       = std::min(nd - 2, 2);
        int order[3]      = {natural, natural == 0 ? 1 : 0, natural == 2 ? 1 : 2};
        // A single output channel also hides a kernel dim, so first take only the split w2 is laid out as
        // (flat [K*vq, vp] or [k..., vq, vp]), then any split the element counts allow.
        for (bool need_layout : {true, false}) {
            for (int kd : order) {
                int64_t in = model_weight->ne[kd];
                int64_t K  = 1;
                for (int d = 0; d < kd; d++) {
                    K *= model_weight->ne[d];
                }
                if (in % uq != 0 || nw2 % (K * (in / uq)) != 0) {
                    continue;
                }
                int64_t vq = in / uq;
                int64_t vp = nw2 / (K * vq);
                int64_t k2 = 1;
                for (int d = 0; d < kd; d++) {
                    k2 *= w2->ne[d];
                }
                bool flat = w2->ne[0] == K * vq && w2->ne[1] == vp;
                if (need_layout && !flat && !(k2 == K && w2->ne[kd] == vq && w2->ne[kd + 1] == vp)) {
                    continue;
                }
                if (kd == 0 && flat) {
                    return ggml_ext_kronecker(runner_ctx, w1, w2);  // linear: [uq, up] x [vq, vp]
                }
                return ggml_ext_kronecker(runner_ctx,
                                          ggml_reshape_4d(ctx, w1, 1, uq, up, 1),
                                          ggml_reshape_4d(ctx, w2, K, vq, vp, 1));
            }
        }
    }
    if (ggml_n_dims(w2) > 2 && ggml_n_dims(w1) <= 2) {
        w1 = ggml_reshape_4d(ctx, w1, 1, 1, w1->ne[0], w1->ne[1]);
    }
    return ggml_ext_kronecker(runner_ctx, w1, w2);
}
