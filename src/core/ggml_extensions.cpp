#include "core/ggml_extensions.h"

// In the weight, so models loaded side by side stay independent. Unused in a leaf; sd_tag_matmul_only_weight() has the last slot.
static constexpr size_t Q8_0_BF16_SLOT = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2;
static constexpr int32_t NO_Q8_0_BF16  = 0x53444e42;

void sd_ggml_set_q8_0_bf16(ggml_tensor* weight, bool enabled) {
    if (weight->type == GGML_TYPE_Q8_0 && weight->op == GGML_OP_NONE) {
        weight->op_params[Q8_0_BF16_SLOT] = enabled ? 0 : NO_Q8_0_BF16;
    }
}

bool sd_ggml_q8_0_bf16(const ggml_tensor* weight) {
    while (weight->view_src) {
        weight = weight->view_src;
    }
    return weight->op != GGML_OP_NONE || weight->op_params[Q8_0_BF16_SLOT] != NO_Q8_0_BF16;
}

#ifndef SD_USE_UPSTREAM_GGML
#include "core/cpu/registration.h"
#include "ggml-ext.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <utility>

#ifdef SD_BACKEND_EXTENSIONS
#include "sd_backend_extensions.h"
#endif

static bool modulate_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2 && count != 3) {
        return false;
    }
    const auto* x = inputs[0];
    for (int i = 0; i < count; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] <= 0 || x->ne[d] % t->ne[d] != 0 || t->nb[d] % sizeof(float)) {
                return false;
            }
        }
    }
    out->type = GGML_TYPE_F32;
    std::memcpy(out->ne, x->ne, sizeof(out->ne));
    return true;
}

ggml_ext_op_t sd_ggml_modulate_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.modulate.v1", 0, modulate_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_modulate_describe(const ggml_tensor* node) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_modulate_op() || !ggml_is_contiguous(node) || node->src[3]) {
        return false;
    }
    ggml_ext_tensor_desc out;
    return modulate_infer(node->src, node->src[2] ? 3 : 2, nullptr, &out) &&
           node->type == out.type && std::memcmp(node->ne, out.ne, sizeof(out.ne)) == 0;
}

size_t sd_ggml_modulate_workspace_size(const ggml_tensor* node) {
    // Owning custom outputs cannot reuse live input storage. Segment outputs may
    // already be allocated, so reserve scratch only if their ranges can overlap.
    if (!node->data && !node->view_src) {
        return 0;
    }
    if (node->view_src || !node->buffer) {
        return ggml_nbytes(node);
    }
    for (const auto* input : node->src) {
        if (!input) {
            continue;
        }
        const size_t bytes = ggml_nbytes(input);
        size_t offset      = 0;
        while (!input->data && input->view_src) {
            offset += input->view_offs;
            input = input->view_src;
        }
        if (!input->data) {
            continue;
        }
        if (!input->buffer) {
            return ggml_nbytes(node);
        }
        if (node->buffer != input->buffer) {
            continue;
        }
        const auto dst = reinterpret_cast<uintptr_t>(node->data);
        const auto src = reinterpret_cast<uintptr_t>(input->data) + offset;
        if (dst < src + bytes && src < dst + ggml_nbytes(node)) {
            return ggml_nbytes(node);
        }
    }
    return 0;
}

static bool rope_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2) {
        return false;
    }
    const auto* x  = inputs[0];
    const auto* pe = inputs[1];
    if (x->type != GGML_TYPE_F32 || pe->type != GGML_TYPE_F32 || x->ne[0] % 2 != 0 ||
        pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] <= 0 || pe->ne[2] > x->ne[0] / 2 ||
        pe->ne[3] != x->ne[2]) {
        return false;
    }
    out->type  = GGML_TYPE_F32;
    out->ne[0] = x->ne[0];
    out->ne[1] = x->ne[2];
    out->ne[2] = x->ne[1] * x->ne[3];
    out->ne[3] = 1;
    return true;
}

ggml_ext_op_t sd_ggml_rope_op() {
    static const ggml_ext_op_t op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.rope_apply.v1", sizeof(int32_t), rope_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_rope_describe(const ggml_tensor* node) {
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || !node->src[0] || !node->src[1]) {
        return false;
    }
    ggml_tensor* inputs[] = {node->src[0], node->src[1]};
    ggml_ext_tensor_desc output;
    return rope_infer(inputs, 2, nullptr, &output) &&
           std::memcmp(output.ne, node->ne, sizeof(output.ne)) == 0;
}

static bool vae_pad_3d_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 1 || !attributes || !inputs[0] || inputs[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[0]))
        return false;
    SDVAEPad3DParams pad;
    std::memcpy(&pad, attributes, sizeof(pad));
    const auto* x = inputs[0];
    for (auto p : {pad.left, pad.right, pad.top, pad.bottom}) {
        if (p < 0 || p > 1)
            return false;
    }
    if (pad.front < 0 || x->ne[0] <= std::max(pad.left, pad.right) || x->ne[1] <= std::max(pad.top, pad.bottom) ||
        x->ne[2] <= 0 || x->ne[3] <= 0)
        return false;
    *out = {GGML_TYPE_F32, {x->ne[0] + pad.left + pad.right, x->ne[1] + pad.top + pad.bottom, x->ne[2] + pad.front, x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_vae_pad_3d_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.vae_pad_3d.v1", sizeof(SDVAEPad3DParams), vae_pad_3d_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_vae_pad_3d_describe(const ggml_tensor* node, SDVAEPad3DParams* params) {
    if (ggml_ext_op_get(node) != sd_ggml_vae_pad_3d_op() || !ggml_is_contiguous(node) || node->src[1])
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!vae_pad_3d_infer(node->src, 1, attributes, &out) || node->type != out.type || std::memcmp(out.ne, node->ne, sizeof(out.ne)) != 0)
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool vae_frame_norm_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    for (int i = 0; i < count; ++i) {
        if (!inputs[i] || inputs[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[i]))
            return false;
    }
    SDVAEFrameNormParams params;
    std::memcpy(&params, attributes, sizeof(params));
    const auto* x          = inputs[0];
    const int64_t channels = inputs[1]->ne[0];
    if (params.groups <= 0 || !(params.eps > 0.f) || channels <= 0 || channels % params.groups != 0 ||
        ggml_nelements(inputs[1]) != channels || inputs[2]->ne[0] != channels || ggml_nelements(inputs[2]) != channels ||
        ggml_nelements(x) == 0 || x->ne[3] % channels != 0)
        return false;
    *out = {x->type, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_vae_frame_norm_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.vae_frame_norm.v1", sizeof(SDVAEFrameNormParams), vae_frame_norm_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_vae_frame_norm_describe(const ggml_tensor* node, SDVAEFrameNormParams* params) {
    if (ggml_ext_op_get(node) != sd_ggml_vae_frame_norm_op() || !ggml_is_contiguous(node) || node->src[3])
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!vae_frame_norm_infer(node->src, 3, attributes, &out) || node->type != out.type || !ggml_are_same_shape(node, node->src[0]))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool group_norm_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if ((count != 1 && count != 3) || !attributes)
        return false;
    for (int i = 0; i < count; ++i) {
        if (!inputs[i] || inputs[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[i]))
            return false;
    }
    SDGroupNormParams params;
    std::memcpy(&params, attributes, sizeof(params));
    const auto* x = inputs[0];
    if (params.groups <= 0 || !(params.eps >= 0.f) || ggml_nelements(x) == 0 || x->ne[2] % params.groups != 0)
        return false;
    for (int i = 1; i < count; ++i) {
        if (inputs[i]->ne[0] != x->ne[2] || ggml_nelements(inputs[i]) != x->ne[2])
            return false;
    }
    *out = {x->type, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_group_norm_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.group_norm.v1", sizeof(SDGroupNormParams), group_norm_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_group_norm_describe(const ggml_tensor* node, SDGroupNormParams* params) {
    if (ggml_ext_op_get(node) != sd_ggml_group_norm_op() || !ggml_is_contiguous(node) || node->src[3])
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!group_norm_infer(node->src, node->src[1] ? 3 : 1, attributes, &out) || node->type != out.type || !ggml_are_same_shape(node, node->src[0]))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static std::mutex group_norm_mutex;
static std::unordered_set<ggml_backend_dev_t> group_norm_devices;

void sd_ggml_group_norm_add_device(ggml_backend_dev_t device) {
    std::lock_guard<std::mutex> lock(group_norm_mutex);
    group_norm_devices.insert(device);
}

bool sd_ggml_group_norm_on_device(ggml_backend_t backend) {
    if (!backend)
        return false;
    sd_ggml_register_extensions(backend);
    std::lock_guard<std::mutex> lock(group_norm_mutex);
    return group_norm_devices.count(ggml_backend_get_device(backend)) != 0;
}

static bool plain_f32(const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

const ggml_tensor* sd_ggml_vae_conv_3d_part(ggml_tensor* const* inputs, int parts, int part) {
    if (!(parts & part))
        return nullptr;
    int index = 2;
    for (int other = 1; other < part; other *= 2)
        index += (parts & other) != 0;
    return inputs[index];
}

static bool vae_conv_3d_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count < 2 || !attributes)
        return false;
    SDVAEConv3DParams params;
    std::memcpy(&params, attributes, sizeof(params));
    const auto* x  = inputs[0];
    const auto* w  = inputs[1];
    int64_t frames = x->ne[2];
    if (params.parts < 0 || params.parts > 7 || count != 2 + (params.parts & 1) + (params.parts >> 1 & 1) + (params.parts >> 2))
        return false;
    const auto* bias = sd_ggml_vae_conv_3d_part(inputs, params.parts, SD_VAE_CONV_BIAS);
    if (!plain_f32(x) || w->type != GGML_TYPE_F16 || !ggml_is_contiguous(w) || w->ne[0] != 3 || w->ne[1] != 3 || w->ne[3] % x->ne[3] != 0 ||
        params.pad_x < 0 || params.pad_x > 1 || params.pad_y < 0 || params.pad_y > 1)
        return false;
    const int64_t outputs = w->ne[3] / x->ne[3];
    if (bias && (!plain_f32(bias) || ggml_nelements(bias) != outputs))
        return false;
    for (int part : {SD_VAE_CONV_BEFORE, SD_VAE_CONV_AFTER}) {
        const auto* more = sd_ggml_vae_conv_3d_part(inputs, params.parts, part);
        if (!more)
            continue;
        if (!plain_f32(more) || more->ne[0] != x->ne[0] || more->ne[1] != x->ne[1] || more->ne[3] != x->ne[3])
            return false;
        frames += more->ne[2];
    }
    *out = {GGML_TYPE_F32, {x->ne[0] + 2 * params.pad_x - 2, x->ne[1] + 2 * params.pad_y - 2, frames - w->ne[2] + 1, outputs}};
    return out->ne[0] > 0 && out->ne[1] > 0 && out->ne[2] > 0;
}

static bool vae_channel_norm_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count < 1 || count > 2 || !attributes || !plain_f32(inputs[0]) ||
        (count == 2 && (!plain_f32(inputs[1]) || ggml_nelements(inputs[1]) != inputs[0]->ne[3])))
        return false;
    const auto* x = inputs[0];
    *out          = {GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}};
    return true;
}

static bool vae_shuffle_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count < 1 || count > 2 || !attributes || !plain_f32(inputs[0]))
        return false;
    SDVAEShuffleParams params;
    std::memcpy(&params, attributes, sizeof(params));
    const auto* x = inputs[0];
    if (params.time <= 0 || params.space <= 0 || params.channels <= 0 || params.skip < 0 || params.skip >= params.time * x->ne[2] ||
        int64_t(params.channels) * params.time * params.space * params.space % x->ne[3] != 0)
        return false;
    *out = {GGML_TYPE_F32, {x->ne[0] * params.space, x->ne[1] * params.space, x->ne[2] * params.time - params.skip, params.channels}};
    return count == 1 || (plain_f32(inputs[1]) && std::memcmp(inputs[1]->ne, out->ne, sizeof(out->ne)) == 0);
}

template <typename Params>
static ggml_ext_op_t vae_op(const char* name, decltype(ggml_ext_op_desc::infer) infer) {
    const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, name, sizeof(Params), infer};
    auto result                 = ggml_ext_register_op(&desc);
    GGML_ASSERT(result);
    return result;
}

template <typename Params>
static bool vae_describe(const ggml_tensor* node, ggml_ext_op_t op, decltype(ggml_ext_op_desc::infer) infer, Params* params) {
    if (ggml_ext_op_get(node) != op || !ggml_is_contiguous(node))
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    int count = 0;
    while (count < GGML_MAX_SRC && node->src[count])
        ++count;
    if (!infer(node->src, count, attributes, &out) || node->type != out.type || std::memcmp(out.ne, node->ne, sizeof(out.ne)) != 0)
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

ggml_ext_op_t sd_ggml_vae_conv_3d_op() {
    static const auto op = vae_op<SDVAEConv3DParams>("sd.vae_conv_3d.v1", vae_conv_3d_infer);
    return op;
}

bool sd_ggml_vae_conv_3d_describe(const ggml_tensor* node, SDVAEConv3DParams* params) {
    return vae_describe(node, sd_ggml_vae_conv_3d_op(), vae_conv_3d_infer, params);
}

ggml_ext_op_t sd_ggml_vae_channel_norm_op() {
    static const auto op = vae_op<SDVAEChannelNormParams>("sd.vae_channel_norm.v1", vae_channel_norm_infer);
    return op;
}

bool sd_ggml_vae_channel_norm_describe(const ggml_tensor* node, SDVAEChannelNormParams* params) {
    return vae_describe(node, sd_ggml_vae_channel_norm_op(), vae_channel_norm_infer, params);
}

ggml_ext_op_t sd_ggml_vae_shuffle_op() {
    static const auto op = vae_op<SDVAEShuffleParams>("sd.vae_shuffle.v1", vae_shuffle_infer);
    return op;
}

bool sd_ggml_vae_shuffle_describe(const ggml_tensor* node, SDVAEShuffleParams* params) {
    return vae_describe(node, sd_ggml_vae_shuffle_op(), vae_shuffle_infer, params);
}

bool sd_ggml_valid_convrot_group(int group) {
    return group == 1 || group == 4 || group == 16 || group == 64 || group == 256;
}

static constexpr int64_t i8_size_limit = int64_t(std::min(uint64_t(INT64_MAX), uint64_t(SIZE_MAX)));

static bool packed_height(int64_t k, int64_t rows, int64_t* height) {
    if (k <= 0 || rows <= 0 || rows > i8_size_limit / 4)
        return false;
    const int64_t padded = (rows + 3) / 4 * 4;
    const int64_t scales = (rows * 4 - 1) / k + 1;
    if (padded > i8_size_limit / k || scales > i8_size_limit / k - padded)
        return false;
    *height = padded + scales;
    return true;
}

static bool scale_matches(const ggml_tensor* scale, int64_t count) {
    return !scale || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == count);
}

static bool i8_shape(const SDI8Operation& op, const int64_t* shape) {
    const auto* w = op.weight;
    const auto* x = op.input;
    if (!w || !x || w->type != GGML_TYPE_I8 || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || x->ne[0] != w->ne[0] ||
        (op.group_size != 0 && (!sd_ggml_valid_convrot_group(op.group_size) || w->ne[0] % op.group_size)))
        return false;
    int64_t rows = 1;
    for (int i = 0; i < 3; ++i) {
        if (shape[i] <= 0 || shape[i] > (INT64_MAX - 3) / rows)
            return false;
        rows *= shape[i];
    }
    const int64_t k = w->ne[0], n = w->ne[1];
    int64_t height;
    if (n <= 0 || n > (i8_size_limit - 4) / 4 || k <= 0 || k > i8_size_limit - 4 - n * 4 ||
        rows > (i8_size_limit - 3) / (k + 4 + n * 4) || !packed_height(k, rows, &height))
        return false;
    if (op.packed) {
        if (x->type != GGML_TYPE_I8 || !sd_ggml_valid_convrot_group(op.group_size) || op.input_scale ||
            x->ne[1] != height || x->ne[2] != 1 || x->ne[3] != 1)
            return false;
    } else {
        if (std::memcmp(shape, x->ne + 1, 3 * sizeof(int64_t)))
            return false;
        if (x->type == GGML_TYPE_I8) {
            if (!op.input_scale || op.group_size != 0)
                return false;
        } else if (x->type != GGML_TYPE_F32 || op.input_scale)
            return false;
    }
    return scale_matches(op.input_scale, rows) && scale_matches(op.weight_scale, w->ne[1]) && scale_matches(op.bias, w->ne[1]);
}

static bool i8_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* output) {
    SDI8Attributes attr;
    std::memcpy(&attr, attributes, sizeof(attr));
    if (count < 2 || (attr.flags & ~15))
        return false;
    SDI8Operation op = {inputs[0], inputs[1], nullptr, nullptr, nullptr, attr.group_size, (attr.flags & SD_I8_PACKED) != 0};
    int index        = 2;
    for (auto entry : {std::make_pair(SD_I8_INPUT_SCALE, &op.input_scale), std::make_pair(SD_I8_WEIGHT_SCALE, &op.weight_scale), std::make_pair(SD_I8_BIAS, &op.bias)}) {
        if (attr.flags & entry.first) {
            if (index >= count)
                return false;
            *entry.second = inputs[index++];
        }
    }
    if (index != count || !i8_shape(op, attr.shape))
        return false;
    output->type  = GGML_TYPE_F32;
    output->ne[0] = op.weight->ne[1];
    std::memcpy(output->ne + 1, attr.shape, sizeof(attr.shape));
    return true;
}

static bool convrot_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* output) {
    int32_t group;
    std::memcpy(&group, attributes, sizeof(group));
    if (count != 1 || inputs[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[0]) || !sd_ggml_valid_convrot_group(group) || inputs[0]->ne[0] <= 0 || inputs[0]->ne[0] % group)
        return false;
    const int64_t k = inputs[0]->ne[0], rows = ggml_nrows(inputs[0]);
    int64_t height;
    if (!packed_height(k, rows, &height))
        return false;
    output->type  = GGML_TYPE_I8;
    output->ne[0] = k;
    output->ne[1] = height;
    output->ne[2] = output->ne[3] = 1;
    return true;
}

ggml_ext_op_t sd_ggml_i8_op() {
    static const auto op = [] { ggml_ext_op_desc d = {GGML_EXT_ABI_VERSION, "sd.linear_i8.v1", sizeof(SDI8Attributes), i8_infer}; auto result = ggml_ext_register_op(&d); GGML_ASSERT(result); return result; }();
    return op;
}

ggml_ext_op_t sd_ggml_convrot_op() {
    static const auto op = [] { ggml_ext_op_desc d = {GGML_EXT_ABI_VERSION, "sd.quantize_i8_convrot.v1", sizeof(int32_t), convrot_infer}; auto result = ggml_ext_register_op(&d); GGML_ASSERT(result); return result; }();
    return op;
}

bool sd_ggml_i8_describe(const ggml_tensor* node, SDI8Operation* op) {
    if (!node || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node))
        return false;
    *op = {node->src[0], node->src[1], nullptr, nullptr, nullptr, 0, false};
    if (ggml_ext_op_get(node) == sd_ggml_i8_op()) {
        SDI8Attributes attr;
        std::memcpy(&attr, ggml_ext_op_attributes(node), sizeof(attr));
        if (attr.flags & ~15 || std::memcmp(attr.shape, node->ne + 1, sizeof(attr.shape)))
            return false;
        op->group_size = attr.group_size;
        op->packed     = (attr.flags & SD_I8_PACKED) != 0;
        int index      = 2;
        if (attr.flags & SD_I8_INPUT_SCALE)
            op->input_scale = node->src[index++];
        if (attr.flags & SD_I8_WEIGHT_SCALE)
            op->weight_scale = node->src[index++];
        if (attr.flags & SD_I8_BIAS)
            op->bias = node->src[index++];
        if (((attr.flags & SD_I8_INPUT_SCALE) && !op->input_scale) || ((attr.flags & SD_I8_WEIGHT_SCALE) && !op->weight_scale) || ((attr.flags & SD_I8_BIAS) && !op->bias))
            return false;
    } else
        return false;
    return i8_shape(*op, node->ne + 1) && node->ne[0] == op->weight->ne[1];
}

bool sd_ggml_convrot_describe(const ggml_tensor* node, int* group) {
    if (!node || !node->src[0] || !ggml_is_contiguous(node))
        return false;
    if (ggml_ext_op_get(node) == sd_ggml_convrot_op())
        std::memcpy(group, ggml_ext_op_attributes(node), sizeof(int32_t));
    else
        return false;
    ggml_ext_tensor_desc output;
    return convrot_infer(node->src, 1, group, &output) && output.type == node->type && !std::memcmp(output.ne, node->ne, sizeof(output.ne));
}

static bool w4_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (!attributes || count < 3)
        return false;
    SDW4Attributes attr;
    std::memcpy(&attr, attributes, sizeof(attr));
    const bool codebook = attr.kind == SDW4Kind::W4A8;
    if ((!codebook && attr.kind != SDW4Kind::W4A4) || (attr.has_bias != 0 && attr.has_bias != 1) ||
        count != (codebook ? 5 : 3) + attr.has_bias)
        return false;
    for (int i = 0; i < count; ++i)
        if (!inputs[i] || !ggml_is_contiguous(inputs[i]))
            return false;
    const auto* w = inputs[0];
    const auto* x = inputs[1];
    if (w->type != GGML_TYPE_I8 || w->ne[0] <= 0 || w->ne[0] > i8_size_limit / 2 ||
        w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1)
        return false;
    const int64_t k = 2 * w->ne[0], n = w->ne[1];
    int64_t rows = 1;
    for (auto dim : attr.shape) {
        if (dim <= 0 || dim > i8_size_limit / rows)
            return false;
        rows *= dim;
    }
    int64_t height;
    if (!packed_height(k, rows, &height) || n > i8_size_limit / 4 / rows ||
        x->type != GGML_TYPE_I8 || x->ne[0] != k || x->ne[1] != height || x->ne[2] != 1 || x->ne[3] != 1 ||
        !scale_matches(inputs[2], codebook ? 16 : n) ||
        (attr.has_bias && !scale_matches(inputs[count - 1], n)))
        return false;
    if (codebook && (k % 16 || !scale_matches(inputs[3], n) || inputs[4]->type != GGML_TYPE_F8_E4M3 ||
                     inputs[4]->ne[0] != k / 16 || inputs[4]->ne[1] != n || inputs[4]->ne[2] != 1 || inputs[4]->ne[3] != 1))
        return false;
    out->type  = GGML_TYPE_F32;
    out->ne[0] = n;
    std::memcpy(out->ne + 1, attr.shape, sizeof(attr.shape));
    return true;
}

ggml_ext_op_t sd_ggml_w4_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.linear_w4_convrot.v1", sizeof(SDW4Attributes), w4_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_w4_describe(const ggml_tensor* node, SDW4Operation* op) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_w4_op() || !ggml_is_contiguous(node))
        return false;
    SDW4Attributes attr;
    std::memcpy(&attr, ggml_ext_op_attributes(node), sizeof(attr));
    const bool codebook = attr.kind == SDW4Kind::W4A8;
    const int count     = (codebook ? 5 : 3) + (attr.has_bias != 0);
    ggml_ext_tensor_desc out;
    if (!w4_infer(node->src, count, &attr, &out) || node->type != out.type ||
        std::memcmp(node->ne, out.ne, sizeof(out.ne)))
        return false;
    *op = {node->src[0], node->src[1], node->src[2], codebook ? node->src[3] : nullptr,
           codebook ? node->src[4] : nullptr, attr.has_bias ? node->src[count - 1] : nullptr, attr.kind};
    return true;
}

static bool sage_attn_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDSageAttentionParams params;
    std::memcpy(&params, attributes, sizeof(params));
    if (!std::isfinite(params.scale) || params.scale <= 0.f || params.mode < GGML_SAGE_ATTN_AUTO || params.mode > GGML_SAGE_ATTN_1 ||
        !std::isfinite(params.v_scale) || params.v_scale <= 0.f)
        return false;
    for (int i = 0; i < count; ++i) {
        const auto* t = inputs[i];
        if (!t || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->nb[0] != ggml_type_size(t->type))
            return false;
        int64_t elements = 1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->nb[d] % t->nb[0] != 0 || t->ne[d] <= 0 || t->ne[d] > INT64_MAX / int64_t(sizeof(float)) / elements)
                return false;
            elements *= t->ne[d];
        }
    }
    const auto* q = inputs[0];
    const auto* k = inputs[1];
    if (q->ne[0] != k->ne[0] || !ggml_are_same_shape(k, inputs[2]) || q->ne[2] % k->ne[2] != 0 || q->ne[3] != k->ne[3])
        return false;
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[2], q->ne[1], q->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_sage_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.sage_attn.v1", sizeof(SDSageAttentionParams), sage_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_sage_attn_describe_views(const ggml_tensor* node, SDSageAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_sage_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!sage_attn_infer(node->src, 3, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

bool sd_ggml_sage_attn_describe(const ggml_tensor* node, SDSageAttentionParams* params) {
    if (!sd_ggml_sage_attn_describe_views(node, params) || params->mode > GGML_SAGE_ATTN_2_PLUS_PLUS || params->v_scale != 1.f)
        return false;
    for (int i = 0; i < 3; ++i) {
        if (!ggml_is_contiguous(node->src[i]) || node->src[i]->type != (i == 2 ? GGML_TYPE_F16 : GGML_TYPE_F32))
            return false;
    }
    return true;
}

static bool sol_attn_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDSolAttentionParams params;
    std::memcpy(&params, attributes, sizeof(params));
    if (!std::isfinite(params.scale) || params.scale <= 0.f || !std::isfinite(params.tau))
        return false;
    const auto* q = inputs[0];
    if (!q || q->ne[0] != 128)
        return false;
    for (int i = 0; i < count; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(q, t))
            return false;
    }
    int64_t elements = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (q->ne[d] <= 0 || q->ne[d] > INT64_MAX / int64_t(sizeof(float)) / elements)
            return false;
        elements *= q->ne[d];
    }
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[2], q->ne[1], q->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_sol_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.sol_attn.v1", sizeof(SDSolAttentionParams), sol_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_sol_attn_describe(const ggml_tensor* node, SDSolAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_sol_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!sol_attn_infer(node->src, 3, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

bool sd_ggml_window_attn_infer(ggml_tensor* const* inputs,
                               int count,
                               const void* attributes,
                               ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDWindowAttentionParams p;
    std::memcpy(&p, attributes, sizeof(p));
    if (p.width <= 0 || p.height <= 0 || int64_t(p.width) * p.height > INT32_MAX / 4 ||
        p.heads <= 0 || p.planes < 1 || p.planes > 4 || (p.preserve_boundary != 0 && p.preserve_boundary != 1))
        return false;
    for (int i = 0; i < p.planes; ++i)
        if (p.window_height[i] <= 0 || p.window_width[i] <= 0 ||
            (!p.preserve_boundary && (p.window_height[i] % 2 || p.window_width[i] % 2)))
            return false;
    for (int i = 0; i < 3; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->ne[1] != int64_t(p.width) * p.height * (i ? p.planes : 1))
            return false;
    }
    const auto* q = inputs[0];
    const auto* k = inputs[1];
    if (q->ne[0] % p.heads || (q->ne[0] / p.heads != 64 && q->ne[0] / p.heads != 128) ||
        k->ne[0] <= 0 || k->ne[0] > q->ne[0] || q->ne[0] % k->ne[0] ||
        k->ne[0] % (q->ne[0] / p.heads) || !ggml_are_same_shape(k, inputs[2]))
        return false;
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[1], 1, 1}};
    return true;
}

ggml_ext_op_t sd_ggml_window_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.window_attn.v1", sizeof(SDWindowAttentionParams), sd_ggml_window_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_window_attn_describe(const ggml_tensor* node, SDWindowAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_window_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!sd_ggml_window_attn_infer(node->src, 3, attributes, &out) || node->type != out.type || std::memcmp(node->ne, out.ne, sizeof(out.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

void sd_ggml_register_extensions(ggml_backend_t backend) {
    if (!backend) {
        return;
    }
    auto device    = ggml_backend_get_device(backend);
    auto reg       = ggml_backend_dev_backend_reg(device);
    const bool cpu = ggml_backend_reg_get_proc_address(reg, "ggml_ext_cpu_parallel_v1") != nullptr;
    static std::mutex mutex;
    static std::unordered_set<ggml_backend_dev_t> registered;
    std::lock_guard<std::mutex> lock(mutex);
    if (!registered.insert(device).second) {
        return;
    }
    if (!cpu) {
#ifdef SD_BACKEND_EXTENSIONS
        for (auto register_backend : sd_backend_extensions)
            register_backend(device);
#endif
#ifdef SD_VULKAN_SAGE
        if (std::strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0)
            sd_ggml_register_vulkan_attention(backend);
#endif
        return;
    }
    sd_cpu::register_extensions(device);
}

#else
void sd_ggml_register_extensions(ggml_backend_t) {}
#endif

#ifndef SD_VULKAN_SAGE
bool sd_ggml_vulkan_has_amd_kernels(ggml_backend_t) {
    return false;
}
bool sd_ggml_vulkan_video_vae_supports(ggml_backend_t, const ggml_tensor*) {
    return false;
}
bool sd_ggml_register_vulkan_sage(ggml_backend_t) {
    return false;
}
bool sd_ggml_vulkan_sage_reads_chunks(ggml_backend_t) {
    return false;
}
bool sd_ggml_vulkan_attention_registered(ggml_backend_t) {
    return false;
}
#endif
