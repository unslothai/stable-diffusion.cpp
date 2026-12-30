#ifndef __SD_CORE_GGML_EXTENSIONS_H__
#define __SD_CORE_GGML_EXTENSIONS_H__

#include "ggml-backend.h"

void sd_ggml_register_extensions(ggml_backend_t backend);

void sd_ggml_set_q8_0_bf16(ggml_tensor* weight, bool enabled);
bool sd_ggml_q8_0_bf16(const ggml_tensor* weight);

// Registers the Vulkan SageAttention kernels on first use, false when the device has no matching cooperative
// matrices. Called only when SageAttention is requested: it submits a small layout probe.
bool sd_ggml_register_vulkan_sage(ggml_backend_t backend);
// Flash attention kernel for AMD cards with 16x16x16 FP16 cooperative matrices; SD_VULKAN_DISABLE_CM1_ATTN=1 keeps ggml's.
void sd_ggml_register_vulkan_attention(ggml_backend_t backend);
bool sd_ggml_vulkan_attention_registered(ggml_backend_t backend);
// Whether a device got the attention kernel above and the FP16 matrix multiply for AMD cards.
bool sd_ggml_vulkan_has_amd_kernels(ggml_backend_t backend);

// Whether an AMD card has the kernels of vulkan/video_vae.cpp, and with a node whether they compute it.
// SD_VULKAN_VIDEO_VAE=0 leaves them out, 1 takes them on unmeasured cards too.
bool sd_ggml_vulkan_video_vae_supports(ggml_backend_t backend, const ggml_tensor* node);

// Whether those kernels read a chunked QKV projection without joining it first.
bool sd_ggml_vulkan_sage_reads_chunks(ggml_backend_t backend);

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-ext.h"

ggml_ext_op_t sd_ggml_modulate_op();

bool sd_ggml_modulate_describe(const ggml_tensor* node);

size_t sd_ggml_modulate_workspace_size(const ggml_tensor* node);

ggml_ext_op_t sd_ggml_rope_op();

bool sd_ggml_rope_describe(const ggml_tensor* node);

struct SDVAEPad3DParams {
    int32_t left;
    int32_t right;
    int32_t top;
    int32_t bottom;
    int32_t front;
};

ggml_ext_op_t sd_ggml_vae_pad_3d_op();
bool sd_ggml_vae_pad_3d_describe(const ggml_tensor* node, SDVAEPad3DParams* params);

struct SDVAEFrameNormParams {
    int32_t groups;
    float eps;
};

struct SDVAEConv3DParams {
    int32_t pad_x;
    int32_t pad_y;
    int32_t parts;
};
enum SDVAEConv3DParts { SD_VAE_CONV_BIAS   = 1,
                        SD_VAE_CONV_BEFORE = 2,
                        SD_VAE_CONV_AFTER  = 4 };
const ggml_tensor* sd_ggml_vae_conv_3d_part(ggml_tensor* const* inputs, int parts, int part);
ggml_ext_op_t sd_ggml_vae_conv_3d_op();
bool sd_ggml_vae_conv_3d_describe(const ggml_tensor* node, SDVAEConv3DParams* params);

struct SDVAEChannelNormParams {
    float eps;
    int32_t silu;
};
ggml_ext_op_t sd_ggml_vae_channel_norm_op();
bool sd_ggml_vae_channel_norm_describe(const ggml_tensor* node, SDVAEChannelNormParams* params);

struct SDVAEShuffleParams {
    int32_t time;
    int32_t space;
    int32_t channels;  // of the output; the input's channels are repeated until they suffice
    int32_t skip;      // frames left out at the start
};
ggml_ext_op_t sd_ggml_vae_shuffle_op();
bool sd_ggml_vae_shuffle_describe(const ggml_tensor* node, SDVAEShuffleParams* params);

ggml_ext_op_t sd_ggml_vae_frame_norm_op();
bool sd_ggml_vae_frame_norm_describe(const ggml_tensor* node, SDVAEFrameNormParams* params);

// GROUP_NORM over [width, height, channels, batch], then the scale and shift of each channel if it has both.
struct SDGroupNormParams {
    int32_t groups;
    float eps;
};
ggml_ext_op_t sd_ggml_group_norm_op();
bool sd_ggml_group_norm_describe(const ggml_tensor* node, SDGroupNormParams* params);
// Only a kernel that is faster than ggml's own steps announces its device; without one the graph keeps those steps.
void sd_ggml_group_norm_add_device(ggml_backend_dev_t device);
bool sd_ggml_group_norm_on_device(ggml_backend_t backend);

struct SDI8Attributes {
    int64_t shape[3];
    int32_t group_size;
    int32_t flags;
};
enum SDI8Flags { SD_I8_PACKED       = 1,
                 SD_I8_INPUT_SCALE  = 2,
                 SD_I8_WEIGHT_SCALE = 4,
                 SD_I8_BIAS         = 8 };

struct SDI8Operation {
    const ggml_tensor* weight;
    const ggml_tensor* input;
    const ggml_tensor* input_scale;
    const ggml_tensor* weight_scale;
    const ggml_tensor* bias;
    int group_size;
    bool packed;
};

bool sd_ggml_valid_convrot_group(int group);

ggml_ext_op_t sd_ggml_i8_op();

ggml_ext_op_t sd_ggml_convrot_op();

bool sd_ggml_i8_describe(const ggml_tensor* node, SDI8Operation* operation);

bool sd_ggml_convrot_describe(const ggml_tensor* node, int* group_size);

enum class SDW4Kind : int32_t { W4A4 = 1,
                                W4A8 = 2 };

struct SDW4Attributes {
    int64_t shape[3];
    SDW4Kind kind;
    int32_t has_bias;
};

struct SDW4Operation {
    const ggml_tensor* weight;
    const ggml_tensor* input;
    const ggml_tensor* weight_scale;
    const ggml_tensor* s_channel;
    const ggml_tensor* s_rel;
    const ggml_tensor* bias;
    SDW4Kind kind;
};

ggml_ext_op_t sd_ggml_w4_op();

bool sd_ggml_w4_describe(const ggml_tensor* node, SDW4Operation* operation);

enum ggml_sage_attn_mode {
    GGML_SAGE_ATTN_AUTO = 0,
    GGML_SAGE_ATTN_2,
    GGML_SAGE_ATTN_2_PLUS_PLUS,
    GGML_SAGE_ATTN_INT8,
    GGML_SAGE_ATTN_1,
};

struct SDSageAttentionParams {
    float scale;
    ggml_sage_attn_mode mode;
    // Vulkan only: multiplies V before an FP16 copy and divides the output again.
    float v_scale;
};

ggml_ext_op_t sd_ggml_sage_attn_op();

// Contiguous F32 Q/K and F16 V, as the CUDA kernels read them.
bool sd_ggml_sage_attn_describe(const ggml_tensor* node, SDSageAttentionParams* params);

// Also F32 or F16 views with contiguous rows and arbitrary higher strides, read by the Vulkan kernels.
bool sd_ggml_sage_attn_describe_views(const ggml_tensor* node, SDSageAttentionParams* params);

struct SDSolAttentionParams {
    float scale;
    float tau;
};

struct SDWindowAttentionParams {
    int32_t width, height, heads, planes;
    int16_t window_height[4], window_width[4];
    int32_t preserve_boundary;
};

bool sd_ggml_window_attn_infer(ggml_tensor* const* inputs,
                               int count,
                               const void* attributes,
                               ggml_ext_tensor_desc* out);

ggml_ext_op_t sd_ggml_window_attn_op();

bool sd_ggml_window_attn_describe(const ggml_tensor* node, SDWindowAttentionParams* params);

ggml_ext_op_t sd_ggml_sol_attn_op();

bool sd_ggml_sol_attn_describe(const ggml_tensor* node, SDSolAttentionParams* params);

#endif

#endif
