#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "ggml-ext-vulkan.h"
#include "vae_norm.h"
#include "vae_shuffle.h"
#include "wino_input.h"
#include "wino_kernel.h"
#include "wino_mul_cm1.h"
#include "wino_output.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>

// Kernels for the video decoders of Wan and LTX on AMD cards with 16x16x16 FP16 cooperative matrices. On by themselves only
// on the cards that were measured. SD_VULKAN_VIDEO_VAE=1 turns them on for every such card, 0 off.
// - 3x3 and Nx3x3 convolutions: Winograd F(4x4, 3x3) in space, the frames under the kernel stay a plain sum. Four times
//   fewer multiplications than ggml's CONV_3D, and no copy of every patch as im2col makes.
// - The channel norm and channels to space and time in one pass each. From ggml's operations they are three to five copies.

namespace sd_vulkan_video_vae {
    struct Config {
        // As in f16_matmul.cpp: 256 instead of 128 columns at once, panels of 32 instead of 64 values of K.
        bool large_tile = false, small_panel = false;
    };

    static std::mutex devices_mutex;
    static std::unordered_map<ggml_backend_dev_t, Config*> devices;  // with the kernels registered

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    // The cards that were measured: Radeon 8040S to 8060S (gfx1151, Ryzen AI Max), Linux and Windows.
    static bool measured(ggml_backend_dev_t dev) {
        std::string name = ggml_backend_dev_description(dev);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        for (const char* known : {"gfx1151", "strix_halo", "8060s", "8050s", "8040s"}) {
            if (name.find(known) != std::string::npos)
                return true;
        }
        return false;
    }

    static bool available(ggml_backend_dev_t dev, Config* config) {
        const char* env = std::getenv("SD_VULKAN_VIDEO_VAE");
        if (sizeof(sd_vulkan_shaders::wino_mul_cm1) <= 4 || !sd_backend_is_amd_vulkan(dev) ||
            (env != nullptr ? std::strcmp(env, "0") == 0 : !measured(dev)))
            return false;
        const auto* service = api(dev);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(dev, &info) || !info.full_subgroups || !info.subgroup_size_control ||
            info.subgroup_min_size > 64 || info.subgroup_max_size < 64 || !info.float16 ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256 || info.max_push_constants < 44)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < 24 * 1024)
            return false;
        config->small_panel = properties.shared_memory < 40 * 1024;
        config->large_tile  = info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 &&
                             properties.shared_memory >= 62 * 1024;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F16 && prop.result == GGML_TYPE_F16 &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    // Whether the shaders can bind the node and its inputs as they are.
    static bool bindable(const ggml_tensor* dst, const ggml_ext_vulkan_device_info& info) {
        auto fits = [&](const ggml_tensor* t) {
            if (!ggml_is_contiguous(t) || ggml_nbytes(t) > info.max_buffer_range)
                return false;
            size_t offset = 0;
            while (!t->data && t->view_src) {
                offset += t->view_offs;
                t = t->view_src;
            }
            return (reinterpret_cast<uintptr_t>(t->data) + offset) % info.buffer_alignment == 0;
        };
        for (const auto* t : dst->src) {
            if (t && !fits(t))
                return false;
        }
        return fits(dst);
    }

    static void destroy(void*, void*) {}

    static ggml_status dispatch(ggml_backend_t backend, const char* name, const uint32_t* spirv, size_t size, std::initializer_list<ggml_ext_vulkan_binding> bindings, std::initializer_list<uint32_t> params, uint32_t x, uint32_t y, uint32_t z, std::initializer_list<uint32_t> constants = {}, uint32_t subgroup = 0) {
        const ggml_ext_vulkan_pipeline pipeline = {name, spirv, size, uint32_t(bindings.size()), uint32_t(params.size() * 4),
                                                   constants.size() ? constants.begin() : nullptr, uint32_t(constants.size()), subgroup, subgroup != 0};
        const uint32_t groups[]                 = {x, y, z};
        return api(ggml_backend_get_device(backend))->dispatch(backend, &pipeline, bindings.begin(), params.begin(), groups);
    }

    namespace conv {
        // The picture is worked through in strips of whole rows of windows, so that the transformed input and output stay
        // small whatever the clip's size.
        struct Plan {
            const ggml_tensor *x, *w, *bias, *before, *after;
            uint32_t iw, ih, id, ic, ow, oh, od, oc, kd, pad_x, pad_y;
            uint32_t across, down, strip;    // windows in a row, rows of windows, rows of windows in one strip
            uint32_t tile, columns;          // columns of one matrix tile, outputs rounded up to whole tiles
            uint64_t kernel, input, output;  // bytes in the workspace

            uint64_t total() const { return kernel + input + output; }
        };

        static bool make_plan(const ggml_tensor* dst, const Config& config, Plan* p) {
            SDVAEConv3DParams params;
            if (!sd_ggml_vae_conv_3d_describe(dst, &params))
                return false;
            constexpr uint64_t strip_bytes = 64ull * 1024 * 1024;  // fastest on a Radeon 8060S: 512 MiB takes 1.4 times as long
            auto aligned                   = [](uint64_t bytes) { return (bytes + 4095) / 4096 * 4096; };
            p->x                           = dst->src[0];
            p->w                           = dst->src[1];
            p->bias                        = sd_ggml_vae_conv_3d_part(dst->src, params.parts, SD_VAE_CONV_BIAS);
            p->before                      = sd_ggml_vae_conv_3d_part(dst->src, params.parts, SD_VAE_CONV_BEFORE);
            p->after                       = sd_ggml_vae_conv_3d_part(dst->src, params.parts, SD_VAE_CONV_AFTER);
            p->iw                          = uint32_t(p->x->ne[0]);
            p->ih                          = uint32_t(p->x->ne[1]);
            p->id                          = uint32_t(p->x->ne[2] + (p->before ? p->before->ne[2] : 0) + (p->after ? p->after->ne[2] : 0));
            p->ic                          = uint32_t(p->x->ne[3]);
            p->ow                          = uint32_t(dst->ne[0]);
            p->oh                          = uint32_t(dst->ne[1]);
            p->od                          = uint32_t(dst->ne[2]);
            p->oc                          = uint32_t(dst->ne[3]);
            p->kd                          = uint32_t(p->w->ne[2]);
            p->pad_x                       = uint32_t(params.pad_x);
            p->pad_y                       = uint32_t(params.pad_y);
            p->across                      = (p->ow + 3) / 4;
            p->down                        = (p->oh + 3) / 4;
            p->tile                        = config.large_tile && p->oc % 256 == 0 ? 256 : 128;
            p->columns                     = (p->oc + p->tile - 1) / p->tile * p->tile;
            // 36 FP16 values for every 4x4 pixels.
            const uint64_t input_row  = 72ull * p->across * p->id * p->ic;
            const uint64_t output_row = 72ull * p->across * p->od * p->columns;
            p->strip                  = uint32_t(std::min<uint64_t>(p->down, std::max<uint64_t>(1, strip_bytes / (input_row + output_row))));
            // Strips of about equal height.
            const uint32_t strips = (p->down + p->strip - 1) / p->strip;
            p->strip              = (p->down + strips - 1) / strips;
            p->kernel             = aligned(72ull * p->columns * p->kd * p->ic);
            p->input              = aligned(input_row * p->strip);
            p->output             = aligned(output_row * p->strip);
            return true;
        }

        static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* user_data) {
            Plan p;
            ggml_ext_vulkan_device_info info;
            // Few outputs: ggml computes them in FP32. A small picture: the weights are transformed every time, which has to pay.
            if (!make_plan(dst, *static_cast<const Config*>(user_data), &p) || p.ic % 32 || p.oc < 12 ||
                uint64_t(p.ow) * p.oh * p.od < 2048 || !api(dev)->device_info(dev, &info) || !bindable(dst, info))
                return false;
            const uint64_t groups_y  = std::max<uint64_t>({uint64_t(p.id) * p.strip, p.columns, uint64_t(p.od) * p.strip * p.across / 128 + 1});
            const uint64_t groups_xz = std::max<uint64_t>({p.across, p.ic, p.columns, uint64_t(p.kd) * p.ic / 256 + 1});
            return p.total() <= info.max_buffer_range && groups_y <= info.max_group_count[1] &&
                   groups_xz <= std::min(info.max_group_count[0], info.max_group_count[2]);
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void* user_data) {
            Plan p;
            if (!make_plan(nodes[0], *static_cast<const Config*>(user_data), &p))
                return GGML_STATUS_FAILED;
            *bytes = size_t(p.total());
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void* user_data) {
            using namespace sd_vulkan_shaders;
            const auto& config = *static_cast<const Config*>(user_data);
            Plan p;
            if (!make_plan(nodes[0], config, &p))
                return GGML_STATUS_FAILED;
            const ggml_ext_vulkan_binding kernel = {nullptr, e->workspace, 0, size_t(p.kernel)};
            const ggml_ext_vulkan_binding input  = {nullptr, e->workspace, size_t(p.kernel), size_t(p.input)};
            const ggml_ext_vulkan_binding output = {nullptr, e->workspace, size_t(p.kernel + p.input), size_t(p.output)};

            auto status = dispatch(e->backend, "sd.wino_kernel.vulkan", wino_kernel, sizeof(wino_kernel), {{p.w}, kernel},
                                   {p.ic, p.oc, p.kd, p.columns}, (p.kd * p.ic / 4 + 63) / 64, p.columns, 1);

            const uint32_t vectors = p.ic % 64 == 0 && !config.small_panel ? 8 : 4;
            const uint32_t panels  = std::gcd(16u, p.kd * p.ic / (8 * vectors));
            for (uint32_t first = 0; first < p.down; first += p.strip) {
                const uint32_t down = std::min(p.strip, p.down - first);
                const uint32_t rows = p.od * down * p.across;
                uint32_t begin      = 0;
                for (const auto* x : {p.before, p.x, p.after}) {
                    if (!x || status != GGML_STATUS_SUCCESS)
                        continue;
                    const uint32_t frames = uint32_t(x->ne[2]);
                    status                = dispatch(e->backend, "sd.wino_input.vulkan", wino_input, sizeof(wino_input), {{x}, input},
                                                     {p.iw, p.ih, frames, p.ic, p.across, first, down, p.pad_x, p.pad_y, p.id, begin},
                                                     (p.across + 7) / 8, frames * down, p.ic / 32);
                    begin += frames;
                }
                if (status == GGML_STATUS_SUCCESS)
                    status = dispatch(e->backend, "sd.wino_mul_cm1.vulkan", wino_mul_cm1, sizeof(wino_mul_cm1), {kernel, input, output},
                                      {down * p.across, p.id, rows, p.ic, p.kd, p.columns},
                                      p.columns / p.tile, (rows + 127) / 128, 36, {2 * p.tile, vectors, panels}, 64);
                if (status == GGML_STATUS_SUCCESS)
                    status = dispatch(e->backend, "sd.wino_output.vulkan", wino_output, sizeof(wino_output), {output, {nodes[0]}, {p.bias ? p.bias : p.w}},
                                      {p.ow, p.oh, p.od, p.oc, p.across, first, down, p.columns},
                                      (p.across + 7) / 8, p.od * down, (p.oc + 31) / 32, {uint32_t(p.bias != nullptr)});
                if (status != GGML_STATUS_SUCCESS)
                    break;
            }
            return status;
        }
    }

    static ggml_status no_workspace(ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
        *bytes = 0;
        return GGML_STATUS_SUCCESS;
    }

    // Workgroups of 256 pixels.
    static uint32_t pixel_groups(const ggml_tensor* t) {
        return uint32_t((t->ne[0] * t->ne[1] * t->ne[2] + 255) / 256);
    }

    static bool supports_pixels(ggml_backend_dev_t dev, const ggml_tensor* dst) {
        ggml_ext_vulkan_device_info info;
        return api(dev)->device_info(dev, &info) && bindable(dst, info) && pixel_groups(dst) <= info.max_group_count[0] && dst->ne[3] <= info.max_group_count[1];
    }

    namespace norm {
        static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
            SDVAEChannelNormParams params;
            return sd_ggml_vae_channel_norm_describe(dst, &params) && supports_pixels(dev, dst);
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
            using namespace sd_vulkan_shaders;
            const auto* dst = nodes[0];
            SDVAEChannelNormParams params;
            if (!sd_ggml_vae_channel_norm_describe(dst, &params))
                return GGML_STATUS_FAILED;
            uint32_t eps;
            std::memcpy(&eps, &params.eps, sizeof(eps));
            const auto* weight = dst->src[1];
            return dispatch(e->backend, "sd.vae_norm.vulkan", vae_norm, sizeof(vae_norm), {{dst->src[0]}, {weight ? weight : dst->src[0]}, {dst}},
                            {uint32_t(dst->ne[0] * dst->ne[1] * dst->ne[2]), uint32_t(dst->ne[3]), eps}, pixel_groups(dst), 1, 1,
                            {uint32_t(weight != nullptr), uint32_t(params.silu != 0)});
        }
    }

    namespace shuffle {
        static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
            SDVAEShuffleParams params;
            return sd_ggml_vae_shuffle_describe(dst, &params) && supports_pixels(dev, dst);
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
            using namespace sd_vulkan_shaders;
            const auto* dst = nodes[0];
            const auto* x   = dst->src[0];
            SDVAEShuffleParams params;
            if (!sd_ggml_vae_shuffle_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const uint32_t time = uint32_t(params.time), space = uint32_t(params.space);
            const auto* add = dst->src[1];
            return dispatch(e->backend, "sd.vae_shuffle.vulkan", vae_shuffle, sizeof(vae_shuffle), {{x}, {add ? add : x}, {dst}},
                            {uint32_t(x->ne[0]), uint32_t(x->ne[1]), uint32_t(x->ne[2]), time, space,
                             uint32_t(params.channels) * time * space * space / uint32_t(x->ne[3]), uint32_t(params.skip), uint32_t(dst->ne[0] * dst->ne[1] * dst->ne[2])},
                            pixel_groups(dst), uint32_t(dst->ne[3]), 1, {uint32_t(add != nullptr)});
        }
    }
}

bool sd_ggml_vulkan_video_vae_supports(ggml_backend_t backend, const ggml_tensor* node) {
    using namespace sd_vulkan_video_vae;
    auto device    = ggml_backend_get_device(backend);
    Config* config = nullptr;
    {
        std::lock_guard<std::mutex> lock(devices_mutex);
        auto found = devices.find(device);
        if (found == devices.end())
            return false;
        config = found->second;
    }
    return node == nullptr || conv::supports(device, node, config) || norm::supports(device, node, config) || shuffle::supports(device, node, config);
}

void sd_ggml_register_vulkan_video_vae(ggml_backend_dev_t device) {
    using namespace sd_vulkan_video_vae;
    // Registered kernels live as long as the device.
    auto* config = new Config();
    if (!available(device, config)) {
        delete config;
        return;
    }
    LOG_VERBOSE("%s: kernels for video decoders, matrix tiles of %d columns, panels of %d", ggml_backend_dev_name(device), config->large_tile ? 256 : 128,
                config->small_panel ? 32 : 64);
    ggml_ext_kernel_desc desc = {};
    desc.user_data            = config;
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.op                   = GGML_OP_CUSTOM;
    desc.priority             = 100;
    desc.destroy              = destroy;
    desc.name                 = "sd.vae_conv_3d.vulkan.v1";
    desc.custom_op            = sd_ggml_vae_conv_3d_op();
    desc.supports             = conv::supports;
    desc.prepare              = conv::prepare;
    desc.execute              = conv::execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.prepare   = no_workspace;
    desc.name      = "sd.vae_channel_norm.vulkan.v1";
    desc.custom_op = sd_ggml_vae_channel_norm_op();
    desc.supports  = norm::supports;
    desc.execute   = norm::execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.vae_shuffle.vulkan.v1";
    desc.custom_op = sd_ggml_vae_shuffle_op();
    desc.supports  = shuffle::supports;
    desc.execute   = shuffle::execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    std::lock_guard<std::mutex> lock(devices_mutex);
    devices[device] = config;
}
