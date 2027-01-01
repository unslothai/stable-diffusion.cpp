#ifndef __SD_CORE_CUDA_CONV_SCRATCH_H__
#define __SD_CORE_CUDA_CONV_SCRATCH_H__

#include <algorithm>
#include <climits>
#include <cstdint>

#include "ggml.h"

// Work memory ggml-cuda's direct convolutions take from their pool, outside the compute buffer: an F16 copy of the padded
// input, partial sums on small maps, an F16 copy of F32 weights. For the ggml of llama.cpp, which cannot be asked for it;
// our own answers through ggml-patches/0095, and test-conv-scratch compares the two. sms: shader modules of the card.
inline size_t cuda_conv_scratch_size(const ggml_tensor* node, int64_t sms) {
    const bool conv3d = node->op == GGML_OP_CONV_3D;
    if (!conv3d && node->op != GGML_OP_CONV_2D) {
        return 0;
    }
    const ggml_tensor* kernel = node->src[0];
    const ggml_tensor* input  = node->src[1];
    const int32_t* p          = reinterpret_cast<const int32_t*>(node->op_params);
    const int dims            = conv3d ? 3 : 2;
    const int64_t ic          = conv3d ? p[9] : input->ne[2];
    const int64_t n           = conv3d ? p[10] : input->ne[3];
    const int64_t oc          = conv3d ? p[11] : kernel->ne[3];
    if (kernel->type != GGML_TYPE_F16 && (conv3d || kernel->type != GGML_TYPE_F32)) {
        return 0;
    }
    // Beyond these limits the plain kernel runs, without work memory.
    const int64_t limit = INT_MAX - 256;
    int64_t padded = ic * n, positions = 1, reduction = ic;
    bool pointwise = true;
    for (int i = 0; i < dims; ++i) {
        const int64_t size = input->ne[i] + 2 * int64_t(p[dims + i]);
        if (size <= 0 || padded > limit / size) {
            return 0;
        }
        padded *= size;
        positions *= node->ne[i];
        reduction *= kernel->ne[i];
        pointwise = pointwise && kernel->ne[i] == 1 && p[i] == 1 && p[dims + i] == 0;
    }
    const int64_t total = positions * oc * n;
    if (total > limit || reduction * oc > limit) {
        return 0;
    }
    const auto aligned = [](int64_t bytes) { return static_cast<size_t>((bytes + 127) / 128 * 128); };
    size_t bytes       = aligned(padded * 2);
    if (kernel->type == GGML_TYPE_F32) {
        bytes += aligned(reduction * oc * 2);
    }
    if (!pointwise) {
        const int64_t blocks = (positions + 63) / 64 * ((oc + 63) / 64) * n;
        const int64_t parts  = std::min({int64_t(32), 65535 / n, (reduction + 63) / 64, std::max(int64_t(1), (8 * sms + blocks - 1) / blocks)});
        bytes += parts > 1 ? aligned(total * parts * 4) : 0;
    }
    return bytes;
}

#endif  // __SD_CORE_CUDA_CONV_SCRATCH_H__
