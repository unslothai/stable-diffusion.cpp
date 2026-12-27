#include "image_preprocess.h"
#include "core/parallel.h"
#include "core/util.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <set>

namespace sd {

    std::pair<int, int> select_image_size_bucket(int source_width, int source_height, int area, int factor, int fallback_width, int fallback_height) {
        int width               = fallback_width;
        int height              = fallback_height;
        double ratio            = static_cast<double>(source_width) / source_height;
        double best_crop        = INFINITY;
        int64_t best_area_error = INT64_MAX;
        int min_size            = 4 * factor;
        for (int w = min_size; w < 2LL * area / min_size; w += factor) {
            for (int h = min_size; h < 2LL * area / w; h += factor) {
                int64_t pixels = int64_t(w) * h;
                if (pixels < 0.9 * area || pixels > 1.1 * area) {
                    continue;
                }
                double candidate_ratio = static_cast<double>(w) / h;
                double crop            = std::round((1.0 - std::min(candidate_ratio / ratio, ratio / candidate_ratio)) * 1e9);
                int64_t area_error     = std::abs(pixels - area);
                if (crop < best_crop || (crop == best_crop && (area_error < best_area_error || (area_error == best_area_error && w > width)))) {
                    width           = w;
                    height          = h;
                    best_crop       = crop;
                    best_area_error = area_error;
                }
            }
        }
        return {width, height};
    }

    Tensor<float> resize_and_center_crop(const Tensor<float>& image, int width, int height, ops::InterpolateMode filter) {
        double scale = std::max(static_cast<double>(width) / image.shape()[0], static_cast<double>(height) / image.shape()[1]);
        int w        = static_cast<int>(std::ceil(image.shape()[0] * scale));
        int h        = static_cast<int>(std::ceil(image.shape()[1] * scale));
        auto resized = ops::interpolate(image, {w, h, image.shape()[2], image.shape()[3]}, filter);
        resized      = ops::slice(resized, 0, (w - width) / 2, (w - width) / 2 + width);
        return ops::slice(resized, 1, (h - height) / 2, (h - height) / 2 + height);
    }

    // Pillow's Resample.c: LANCZOS (a = 3) and 8-bit fixed point with PRECISION_BITS = 32 - 8 - 2.
    static constexpr int pillow_precision_bits = 32 - 8 - 2;

    static double pillow_sinc(double x) {
        if (x == 0.0) {
            return 1.0;
        }
        x = x * 3.14159265358979323846;
        return std::sin(x) / x;
    }

    static double pillow_lanczos(double x) {
        if (-3.0 <= x && x < 3.0) {
            return pillow_sinc(x) * pillow_sinc(x / 3);
        }
        return 0.0;
    }

    struct PillowAxisCoeffs {
        int ksize = 0;
        std::vector<int> bounds;      // (first input index, tap count) per output index
        std::vector<int32_t> coeffs;  // ksize fixed-point taps per output index
    };

    static PillowAxisCoeffs pillow_lanczos_coeffs(int in_size, int out_size) {
        PillowAxisCoeffs axis;
        const double scale       = static_cast<double>(in_size) / out_size;
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double support     = 3.0 * filterscale;
        axis.ksize               = static_cast<int>(std::ceil(support)) * 2 + 1;
        axis.bounds.assign(static_cast<size_t>(out_size) * 2, 0);
        axis.coeffs.assign(static_cast<size_t>(out_size) * axis.ksize, 0);
        std::vector<double> k(static_cast<size_t>(axis.ksize));
        for (int xx = 0; xx < out_size; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double ss     = 1.0 / filterscale;
            double ww           = 0.0;
            int xmin            = std::max(static_cast<int>(center - support + 0.5), 0);
            int xmax            = std::min(static_cast<int>(center + support + 0.5), in_size) - xmin;
            for (int x = 0; x < xmax; ++x) {
                k[x] = pillow_lanczos((x + xmin - center + 0.5) * ss);
                ww += k[x];
            }
            for (int x = 0; x < xmax; ++x) {
                const double w = ww != 0.0 ? k[x] / ww : k[x];
                // Rounded half away from zero, as normalize_coeffs_8bpc does.
                axis.coeffs[static_cast<size_t>(xx) * axis.ksize + x] =
                    static_cast<int32_t>(w < 0 ? -0.5 + w * (1 << pillow_precision_bits) : 0.5 + w * (1 << pillow_precision_bits));
            }
            axis.bounds[static_cast<size_t>(xx) * 2]     = xmin;
            axis.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
        }
        return axis;
    }

    static uint8_t pillow_clip8(int32_t value) {
        return static_cast<uint8_t>(std::clamp(value >> pillow_precision_bits, 0, 255));
    }

    Tensor<float> resize_lanczos_8bit(const Tensor<float>& image, int width, int height, CropWindow crop) {
        GGML_ASSERT(image.dim() >= 2 && width > 0 && height > 0);
        const int64_t stride      = image.shape()[0];
        const int64_t plane_size  = stride * image.shape()[1];
        const bool whole          = crop.width <= 0 || crop.height <= 0;
        const int in_width        = whole ? static_cast<int>(image.shape()[0]) : crop.width;
        const int in_height       = whole ? static_cast<int>(image.shape()[1]) : crop.height;
        const int64_t crop_offset = whole ? 0 : static_cast<int64_t>(crop.y) * stride + crop.x;
        GGML_ASSERT(whole || (crop.x >= 0 && crop.y >= 0 && crop.x + crop.width <= stride && crop.y + crop.height <= image.shape()[1]));
        const int64_t planes = image.numel() / plane_size;
        auto shape           = image.shape();
        shape[0]             = width;
        shape[1]             = height;
        Tensor<float> output(shape);
        const bool horizontal = width != in_width;
        const bool vertical   = height != in_height;
        const auto x_axis     = pillow_lanczos_coeffs(in_width, width);
        const auto y_axis     = pillow_lanczos_coeffs(in_height, height);
        const int mid_width   = horizontal ? width : in_width;
        const int32_t half    = 1 << (pillow_precision_bits - 1);
        // One 8-bit plane at a time: the horizontal pass (each input row quantized into a per-thread row first), or
        // the quantized input when only the height changes. The vertical pass writes the float output directly.
        std::vector<uint8_t> middle(static_cast<size_t>(mid_width) * in_height);
        // float32 scaling and truncation, as numpy's (255. * x).clip(0, 255).astype(uint8).
        auto quantize = [](const float* in, uint8_t* out, int64_t count) {
            for (int64_t i = 0; i < count; ++i) {
                out[i] = static_cast<uint8_t>(std::clamp(255.f * in[i], 0.f, 255.f));
            }
        };
        const int out_rows = vertical ? height : in_height;
        for (int64_t plane = 0; plane < planes; ++plane) {
            const float* src_plane = image.data() + plane * plane_size + crop_offset;
            float* dst_plane       = output.data() + plane * mid_width * out_rows;
            parallel_for(0, in_height, std::max<int64_t>(1, 4096 / in_width), [&](int64_t begin, int64_t end) {
                std::vector<uint8_t> row_pixels(horizontal ? static_cast<size_t>(in_width) : 0);
                for (int64_t row = begin; row < end; ++row) {
                    const float* src = src_plane + row * stride;
                    uint8_t* out     = middle.data() + row * mid_width;
                    if (!horizontal) {
                        quantize(src, out, in_width);
                        continue;
                    }
                    quantize(src, row_pixels.data(), in_width);
                    for (int xx = 0; xx < width; ++xx) {
                        const int xmin   = x_axis.bounds[static_cast<size_t>(xx) * 2];
                        const int xmax   = x_axis.bounds[static_cast<size_t>(xx) * 2 + 1];
                        const int32_t* k = x_axis.coeffs.data() + static_cast<size_t>(xx) * x_axis.ksize;
                        int32_t sum      = half;
                        for (int x = 0; x < xmax; ++x) {
                            sum += row_pixels[xmin + x] * k[x];
                        }
                        out[xx] = pillow_clip8(sum);
                    }
                }
            });
            parallel_for(0, out_rows, std::max<int64_t>(1, 4096 / mid_width), [&](int64_t begin, int64_t end) {
                std::vector<int32_t> sums(static_cast<size_t>(mid_width));
                for (int64_t yy = begin; yy < end; ++yy) {
                    float* dst = dst_plane + yy * mid_width;
                    if (!vertical) {
                        const uint8_t* line = middle.data() + yy * mid_width;
                        for (int xx = 0; xx < mid_width; ++xx) {
                            dst[xx] = static_cast<float>(line[xx]) / 255.f;
                        }
                        continue;
                    }
                    const int ymin   = y_axis.bounds[static_cast<size_t>(yy) * 2];
                    const int ymax   = y_axis.bounds[static_cast<size_t>(yy) * 2 + 1];
                    const int32_t* k = y_axis.coeffs.data() + static_cast<size_t>(yy) * y_axis.ksize;
                    std::fill(sums.begin(), sums.end(), half);
                    // Tap-major, so the inner loop runs along a contiguous row (vectorizes).
                    for (int y = 0; y < ymax; ++y) {
                        const uint8_t* line = middle.data() + static_cast<size_t>(ymin + y) * mid_width;
                        const int32_t tap   = k[y];
                        for (int xx = 0; xx < mid_width; ++xx) {
                            sums[xx] += line[xx] * tap;
                        }
                    }
                    for (int xx = 0; xx < mid_width; ++xx) {
                        dst[xx] = static_cast<float>(pillow_clip8(sums[xx])) / 255.f;
                    }
                }
            });
        }
        return output;
    }

    Tensor<float> resize_reference(const Tensor<float>& image, int width, int height) {
        if (image.shape()[0] == width && image.shape()[1] == height) {
            return image;
        }
        if (image.shape()[2] != 4) {
            return resize_lanczos_8bit(image, width, height);
        }
        auto scale_colors = [](Tensor<float> rgba, bool multiply) {
            const int64_t pixels = rgba.shape()[0] * rgba.shape()[1];
            for (int64_t i = 0; i < rgba.numel(); ++i) {
                const int64_t channel = i / pixels % 4;
                if (channel != 3) {
                    const float alpha = rgba[i + (3 - channel) * pixels];
                    rgba[i]           = multiply ? rgba[i] * alpha : (alpha > 0.f ? std::min(rgba[i] / alpha, 1.f) : 0.f);
                }
            }
            return rgba;
        };
        return scale_colors(resize_lanczos_8bit(scale_colors(image, true), width, height), false);
    }

    std::pair<int, int> fit_short_edge_size(int width, int height, int min_edge, int max_edge, int multiple) {
        const int short_edge = std::min(width, height);
        const double scale   = static_cast<double>(std::clamp(short_edge, min_edge, max_edge)) / short_edge;
        auto fit             = [&](int side) {
            return std::max(multiple, static_cast<int>(std::nearbyint(side * scale / multiple)) * multiple);
        };
        return {fit(width), fit(height)};
    }

    // The area resize to full_width x full_height, computing only the window at (x0, y0) of width x height.
    static Tensor<float> resize_area_window(const Tensor<float>& image,
                                            int64_t full_width,
                                            int64_t full_height,
                                            int64_t x0,
                                            int64_t y0,
                                            int64_t width,
                                            int64_t height) {
        GGML_ASSERT(image.dim() >= 2 && width > 0 && height > 0);
        const int64_t in_width  = image.shape()[0];
        const int64_t in_height = image.shape()[1];
        const int64_t planes    = image.numel() / (in_width * in_height);
        auto shape              = image.shape();
        shape[0]                = width;
        shape[1]                = height;
        Tensor<float> output(shape);
        if (full_width == in_width && full_height == in_height && x0 == 0 && y0 == 0 && width == in_width && height == in_height) {
            std::copy_n(image.data(), image.numel(), output.data());
            return output;
        }
        // start = floor(i * in / out), end = ceil((i + 1) * in / out), as adaptive average pooling does.
        auto box = [](int64_t index, int64_t in, int64_t out) {
            return std::pair<int64_t, int64_t>{index * in / out, ((index + 1) * in + out - 1) / out};
        };
        std::vector<std::pair<int64_t, int64_t>> x_boxes(static_cast<size_t>(width));
        for (int64_t x = 0; x < width; ++x) {
            x_boxes[static_cast<size_t>(x)] = box(x0 + x, in_width, full_width);
        }
        parallel_for(0, planes * height, std::max<int64_t>(1, 4096 / width), [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const int64_t plane = row / height;
                const float* src    = image.data() + plane * in_width * in_height;
                float* dst          = output.data() + row * width;
                const auto [ys, ye] = box(y0 + row % height, in_height, full_height);
                for (int64_t x = 0; x < width; ++x) {
                    const auto [xs, xe] = x_boxes[static_cast<size_t>(x)];
                    float sum           = 0.f;
                    for (int64_t iy = ys; iy < ye; ++iy) {
                        for (int64_t ix = xs; ix < xe; ++ix) {
                            sum += src[iy * in_width + ix];
                        }
                    }
                    dst[x] = sum / static_cast<float>(ye - ys) / static_cast<float>(xe - xs);
                }
            }
        });
        return output;
    }

    Tensor<float> resize_area(const Tensor<float>& image, int width, int height) {
        return resize_area_window(image, width, height, 0, 0, width, height);
    }

    // The total-pixel scale (halves of the rounded sides to even), then the cover size and the cropped multiple.
    struct TotalPixelsPlan {
        int scaled_width  = 0;
        int scaled_height = 0;
        int cover_width   = 0;
        int cover_height  = 0;
        int width         = 0;
        int height        = 0;
    };

    static TotalPixelsPlan plan_total_pixels_to_multiple(int width, int height, double megapixels, int multiple) {
        TotalPixelsPlan plan;
        const double total = static_cast<double>(static_cast<int64_t>(megapixels * 1024 * 1024));
        const double scale = std::sqrt(total / (static_cast<double>(width) * height));
        plan.scaled_width  = static_cast<int>(std::nearbyint(width * scale));
        plan.scaled_height = static_cast<int>(std::nearbyint(height * scale));
        plan.width         = plan.scaled_width / multiple * multiple;
        plan.height        = plan.scaled_height / multiple * multiple;
        plan.cover_width   = plan.scaled_width;
        plan.cover_height  = plan.scaled_height;
        if (multiple <= 1 || plan.width == 0 || plan.height == 0) {
            plan.width  = plan.scaled_width;
            plan.height = plan.scaled_height;
            return plan;
        }
        if (plan.width == plan.scaled_width && plan.height == plan.scaled_height) {
            return plan;
        }
        const double scale_w = static_cast<double>(plan.width) / plan.scaled_width;
        const double scale_h = static_cast<double>(plan.height) / plan.scaled_height;
        if (scale_w >= scale_h) {
            plan.cover_width  = plan.width;
            plan.cover_height = std::max(plan.height, static_cast<int>(std::ceil(plan.scaled_height * scale_w)));
        } else {
            plan.cover_height = plan.height;
            plan.cover_width  = std::max(plan.width, static_cast<int>(std::ceil(plan.scaled_width * scale_h)));
        }
        return plan;
    }

    std::pair<int, int> scale_total_pixels_to_multiple_size(int width, int height, double megapixels, int multiple) {
        const auto plan = plan_total_pixels_to_multiple(width, height, megapixels, multiple);
        return {plan.width, plan.height};
    }

    Tensor<float> scale_total_pixels_to_multiple(const Tensor<float>& image, double megapixels, int multiple) {
        const auto plan = plan_total_pixels_to_multiple(static_cast<int>(image.shape()[0]),
                                                        static_cast<int>(image.shape()[1]),
                                                        megapixels,
                                                        multiple);
        auto scaled     = resize_area(image, plan.scaled_width, plan.scaled_height);
        if (plan.cover_width == plan.width && plan.cover_height == plan.height && plan.width == plan.scaled_width &&
            plan.height == plan.scaled_height) {
            return scaled;
        }
        // The cover resize computes only the centred crop.
        return resize_area_window(scaled,
                                  plan.cover_width,
                                  plan.cover_height,
                                  (plan.cover_width - plan.width) / 2,
                                  (plan.cover_height - plan.height) / 2,
                                  plan.width,
                                  plan.height);
    }

    CropWindow center_crop_window(int image_width, int image_height, int width, int height) {
        const double old_aspect = static_cast<double>(image_width) / image_height;
        const double new_aspect = static_cast<double>(width) / height;
        int x                   = 0;
        int y                   = 0;
        // Halves round to even, as the reference's round() does.
        if (old_aspect > new_aspect) {
            x = static_cast<int>(std::nearbyint((image_width - image_width * (new_aspect / old_aspect)) / 2));
        } else if (old_aspect < new_aspect) {
            y = static_cast<int>(std::nearbyint((image_height - image_height * (old_aspect / new_aspect)) / 2));
        }
        return {x, y, image_width - 2 * x, image_height - 2 * y};
    }

    static constexpr std::pair<const char*, ImageTarget> image_targets[] = {
        {"init", ImageTarget::Init},
        {"end", ImageTarget::End},
        {"mask", ImageTarget::Mask},
        {"control", ImageTarget::Control},
        {"ref", ImageTarget::Ref},
        {"ip-adapter", ImageTarget::IPAdapter},
        {"id", ImageTarget::ID},
        {"control-frame", ImageTarget::ControlFrame},
    };

    static constexpr std::pair<const char*, ImageResizeMode> image_resize_modes[] = {
        {"auto", ImageResizeMode::Auto},
        {"none", ImageResizeMode::None},
        {"stretch", ImageResizeMode::Stretch},
        {"crop", ImageResizeMode::Crop},
        {"crop-resize", ImageResizeMode::CropResize},
        {"fit-pad", ImageResizeMode::FitPad},
    };

    template <typename T, size_t N>
    static bool parse_enum(const std::string& text, const std::pair<const char*, T> (&names)[N], T& value) {
        for (const auto& entry : names) {
            if (text == entry.first) {
                value = entry.second;
                return true;
            }
        }
        return false;
    }

    template <typename T, size_t N>
    static const char* enum_name(T value, const std::pair<const char*, T> (&names)[N]) {
        for (const auto& entry : names) {
            if (value == entry.second)
                return entry.first;
        }
        return "unknown";
    }

    template <typename T>
    static bool one_of(T value, std::initializer_list<T> choices) {
        return std::find(choices.begin(), choices.end(), value) != choices.end();
    }

    static bool one_of(const std::string& value, std::initializer_list<const char*> choices) {
        for (const char* choice : choices) {
            if (value == choice)
                return true;
        }
        return false;
    }

    static ImageResizeMode resolve_mode(const std::map<std::string, std::string>& options, ImageResizeMode default_mode) {
        auto it              = options.find("mode");
        ImageResizeMode mode = ImageResizeMode::Auto;
        if (it != options.end())
            parse_enum(it->second, image_resize_modes, mode);
        if (mode != ImageResizeMode::Auto)
            return mode;
        return options.count("width") && default_mode == ImageResizeMode::None ? ImageResizeMode::Stretch : default_mode;
    }

    bool ImagePreprocessor::fail(const std::string& message) const {
        LOG_ERROR("image preprocessing: %s", message.c_str());
        valid_ = false;
        return false;
    }

    ImagePreprocessor::ImagePreprocessor(const char* text) {
        if (text == nullptr || trim(text).empty())
            return;
        for (const auto& part : split_string(text, ';')) {
            ImagePreprocessRule rule;
            std::set<std::string> keys;
            if (trim(part).empty()) {
                fail("empty rule");
                return;
            }
            for (const auto& entry : split_string(part, ',')) {
                size_t equal = entry.find('=');
                if (equal == std::string::npos) {
                    fail("expected key=value: " + entry);
                    return;
                }
                std::string key   = trim(entry.substr(0, equal));
                std::string value = trim(entry.substr(equal + 1));
                bool ok           = !value.empty() && keys.insert(key).second;
                int number        = 0;
                if (key == "target") {
                    ok &= parse_enum(value, image_targets, rule.target);
                } else if (key == "index") {
                    ok &= parse_strict_int(value, rule.index) && rule.index >= 0;
                } else {
                    if (key == "mode") {
                        ImageResizeMode mode;
                        ok &= parse_enum(value, image_resize_modes, mode);
                    } else if (key == "filter") {
                        ok &= one_of(value, {"auto", "nearest", "nearest-exact", "bilinear", "bicubic", "lanczos"});
                    } else if (key == "antialias") {
                        ok &= one_of(value, {"auto", "true", "false"});
                    } else if (key == "canny") {
                        ok &= one_of(value, {"true", "false"});
                    } else if (key == "anchor") {
                        ok &= one_of(value, {"center", "top", "bottom", "left", "right"});
                    } else if (key == "width" || key == "height") {
                        ok &= parse_strict_int(value, number) && number > 0;
                    } else if (key == "pad_color") {
                        ok &= value.size() == 7 || value.size() == 9;
                        ok &= !value.empty() && value[0] == '#';
                        for (size_t i = 1; i < value.size(); ++i)
                            ok &= std::isxdigit(static_cast<unsigned char>(value[i])) != 0;
                    } else {
                        ok = false;
                    }
                    rule.options[key] = value;
                }
                if (!ok) {
                    fail("invalid or duplicate option: " + entry);
                    return;
                }
            }
            if (!keys.count("target") || rule.options.empty() ||
                rule.options.count("width") != rule.options.count("height") ||
                (rule.index >= 0 && !one_of(rule.target, {ImageTarget::Ref, ImageTarget::ID, ImageTarget::ControlFrame}))) {
                fail("invalid target, index, or incomplete dimensions: " + part);
                return;
            }
            rules_.push_back(std::move(rule));
        }
        for (const auto& rule : rules_) {
            const auto options = resolve_options(rule.target, std::max(0, rule.index));
            if (options.count("antialias") && options.at("antialias") == "true" && options.count("filter") &&
                one_of(options.at("filter"), {"nearest", "nearest-exact"})) {
                fail("antialias requires bilinear, bicubic, or lanczos");
                return;
            }
        }
    }

    std::map<std::string, std::string> ImagePreprocessor::resolve_options(ImageTarget target, int index) const {
        std::map<std::string, std::string> options;
        for (int specificity = 0; specificity < 2; ++specificity) {
            for (const auto& rule : rules_) {
                if (rule.target == target &&
                    rule.index == (specificity == 0 ? -1 : index)) {
                    for (const auto& entry : rule.options)
                        options[entry.first] = entry.second;
                }
            }
        }
        return options;
    }

    bool ImagePreprocessor::validate_inputs(const sd_img_gen_params_t& params) const {
        const std::map<ImageTarget, int> counts = {
            {ImageTarget::Init, params.init_image.data != nullptr},
            {ImageTarget::Mask, params.mask_image.data != nullptr},
            {ImageTarget::Control, params.control_image.data != nullptr},
            {ImageTarget::IPAdapter, params.ip_adapter_image.data != nullptr},
            {ImageTarget::Ref, params.ref_images != nullptr ? params.ref_images_count : 0},
            {ImageTarget::ID, params.pm_params.id_images != nullptr ? params.pm_params.id_images_count : 0},
        };
        for (const auto& rule : rules_) {
            auto it   = counts.find(rule.target);
            int count = it == counts.end() ? 0 : it->second;
            if (count <= 0 || rule.index >= count) {
                return fail(std::string("rule targets an unavailable image: ") + enum_name(rule.target, image_targets));
            }
        }
        return valid_;
    }

    bool ImagePreprocessor::validate_inputs(const sd_vid_gen_params_t& params) const {
        const std::map<ImageTarget, int> counts = {
            {ImageTarget::Init, params.init_image.data != nullptr},
            {ImageTarget::End, params.end_image.data != nullptr},
            {ImageTarget::Ref, params.ref_images != nullptr ? params.ref_images_count : 0},
            {ImageTarget::ControlFrame, params.control_frames != nullptr ? params.control_frames_size : 0},
        };
        for (const auto& rule : rules_) {
            auto it   = counts.find(rule.target);
            int count = it == counts.end() ? 0 : it->second;
            if (count <= 0 || rule.index >= count)
                return fail(std::string("rule targets an unavailable video input: ") + enum_name(rule.target, image_targets));
        }
        return valid_;
    }

    static int anchor_offset(int remaining, const std::string& anchor, bool horizontal) {
        if (anchor == (horizontal ? "left" : "top"))
            return 0;
        if (anchor == (horizontal ? "right" : "bottom"))
            return remaining;
        return remaining / 2;
    }

    Tensor<float> ImagePreprocessor::apply_transform(const Tensor<float>& image, const std::map<std::string, std::string>& options, ImageTransform p, const std::string& label, ops::InterpolateMode default_filter) const {
        auto value = [&](const char* key, const char* fallback) {
            auto it = options.find(key);
            return it == options.end() ? std::string(fallback) : it->second;
        };
        std::string filter        = value("filter", "auto");
        ops::InterpolateMode mode = default_filter;
        if (filter == "nearest")
            mode = ops::InterpolateMode::Nearest;
        if (filter == "nearest-exact")
            mode = ops::InterpolateMode::NearestExact;
        if (filter == "bilinear")
            mode = ops::InterpolateMode::Bilinear;
        if (filter == "bicubic")
            mode = ops::InterpolateMode::Bicubic;
        if (filter == "lanczos")
            mode = ops::InterpolateMode::Lanczos;
        bool filtered  = ops::is_2d_filter_interpolate_mode(mode);
        bool antialias = value("antialias", "auto") == "true" ||
                         (value("antialias", "auto") == "auto" && filtered &&
                          (p.resize_width < p.crop_width || p.resize_height < p.crop_height));
        if (antialias && !filtered) {
            fail(label + ": antialias requires bilinear, bicubic, or lanczos");
            return {};
        }
        auto cropped = ops::slice(ops::slice(image, 0, p.x, p.x + p.crop_width), 1, p.y, p.y + p.crop_height);
        int channels = static_cast<int>(image.shape()[2]);
        bool resize  = p.resize_width != p.crop_width || p.resize_height != p.crop_height;
        // Without rules a photo is resized to the bit as Pillow does it.
        const bool exact = filter == "auto" && mode == ops::InterpolateMode::Lanczos && value("antialias", "auto") == "auto";
        if (resize && channels == 4 && filtered && !exact) {
            for (int64_t i = 0, pixels = cropped.shape()[0] * cropped.shape()[1]; i < pixels; ++i) {
                for (int c = 0; c < 3; ++c)
                    cropped[i + c * pixels] *= cropped[i + 3 * pixels];
            }
        }
        auto resized = exact ? resize_reference(cropped, p.resize_width, p.resize_height)
                             : ops::interpolate(cropped, {p.resize_width, p.resize_height, channels, 1}, mode, false, antialias);
        if (resize && channels == 4 && filtered && !exact) {
            for (int64_t i = 0, pixels = resized.shape()[0] * resized.shape()[1]; i < pixels; ++i) {
                float alpha = std::clamp(resized[i + 3 * pixels], 0.f, 1.f);
                for (int c = 0; c < 3; ++c)
                    resized[i + c * pixels] = alpha > 1e-6f ? resized[i + c * pixels] / alpha : 0.f;
            }
        }
        resized = ops::clamp(resized, 0.f, 1.f);
        Tensor<float> output({p.width, p.height, channels, 1});
        std::string color = value("pad_color", "#000000ff");
        if (color.size() == 7)
            color += "ff";
        uint8_t rgba[4];
        for (int c = 0; c < 4; ++c)
            rgba[c] = static_cast<uint8_t>(std::strtoul(color.substr(1 + c * 2, 2).c_str(), nullptr, 16));
        for (int c = 0; c < channels; ++c) {
            float fill = rgba[channels == 1 ? 0 : c] / 255.f;
            for (int y = 0; y < p.height; ++y) {
                for (int x = 0; x < p.width; ++x) {
                    output.index(x, y, c, 0) = x >= p.pad_x && x < p.pad_x + p.resize_width && y >= p.pad_y && y < p.pad_y + p.resize_height
                                                   ? resized.index(x - p.pad_x, y - p.pad_y, c, 0)
                                                   : fill;
                }
            }
        }
        LOG_INFO("preprocess %s: %dx%d crop=(%d,%d,%d,%d) resize=%dx%d pad=(%d,%d) output=%dx%d filter=%s(%d) antialias=%s",
                 label.c_str(), p.source_width, p.source_height, p.x, p.y, p.crop_width, p.crop_height,
                 p.resize_width, p.resize_height, p.pad_x, p.pad_y, p.width, p.height, filter.c_str(), static_cast<int>(mode), BOOL_STR(antialias));
        return output;
    }

    Tensor<float> ImagePreprocessor::apply_geometry(const Tensor<float>& image, ImageTarget target, int index, int width, int height, ImageResizeMode default_mode, ops::InterpolateMode default_filter, ImageTransform* plan_out) const {
        if (!valid_ || image.empty())
            return {};
        const std::string label = std::string(enum_name(target, image_targets)) + "[" + std::to_string(index) + "]";
        auto options            = resolve_options(target, index);
        if (image.dim() != 4 || image.shape()[3] != 1 || image.shape()[2] < 1 || image.shape()[2] > 4) {
            fail(label + ": expected one image with 1 to 4 channels");
            return {};
        }
        ImageTransform p;
        p.source_width = p.crop_width = static_cast<int>(image.shape()[0]);
        p.source_height = p.crop_height = static_cast<int>(image.shape()[1]);
        int target_width                = width > 0 ? width : p.source_width;
        int target_height               = height > 0 ? height : p.source_height;
        if (options.count("width")) {
            parse_strict_int(options.at("width"), target_width);
            parse_strict_int(options.at("height"), target_height);
        }
        ImageResizeMode mode = resolve_mode(options, default_mode);
        std::string anchor   = options.count("anchor") ? options.at("anchor") : "center";
        p.width = p.resize_width = target_width;
        p.height = p.resize_height = target_height;
        if (mode == ImageResizeMode::None) {
            if (options.count("width") && (target_width != p.source_width || target_height != p.source_height)) {
                fail(label + ": mode=none conflicts with requested dimensions");
                return {};
            }
            p.width = p.resize_width = p.source_width;
            p.height = p.resize_height = p.source_height;
        } else if (mode == ImageResizeMode::Crop || mode == ImageResizeMode::CropResize) {
            if (mode == ImageResizeMode::Crop) {
                p.crop_width  = target_width;
                p.crop_height = target_height;
            } else if (int64_t(p.source_width) * target_height > int64_t(p.source_height) * target_width) {
                p.crop_width = std::max(1, static_cast<int>(int64_t(p.source_height) * target_width / target_height));
            } else {
                p.crop_height = std::max(1, static_cast<int>(int64_t(p.source_width) * target_height / target_width));
            }
            if (p.crop_width > p.source_width || p.crop_height > p.source_height) {
                fail(label + ": crop exceeds source dimensions");
                return {};
            }
            p.x = anchor_offset(p.source_width - p.crop_width, anchor, true);
            p.y = anchor_offset(p.source_height - p.crop_height, anchor, false);
        } else if (mode == ImageResizeMode::FitPad) {
            double scale    = std::min(double(target_width) / p.source_width, double(target_height) / p.source_height);
            p.resize_width  = std::max(1, std::min(target_width, static_cast<int>(std::round(p.source_width * scale))));
            p.resize_height = std::max(1, std::min(target_height, static_cast<int>(std::round(p.source_height * scale))));
            p.pad_x         = anchor_offset(target_width - p.resize_width, anchor, true);
            p.pad_y         = anchor_offset(target_height - p.resize_height, anchor, false);
        }
        if (p.width <= 0 || p.height <= 0) {
            fail(label + ": invalid output dimensions");
            return {};
        }
        uint64_t max_pixels = std::min<uint64_t>(INT64_MAX, SIZE_MAX / sizeof(float)) / static_cast<uint64_t>(image.shape()[2]);
        if (uint64_t(p.width) * p.height > max_pixels || uint64_t(p.resize_width) * p.resize_height > max_pixels) {
            fail(label + ": image allocation size overflows");
            return {};
        }
        if (plan_out != nullptr)
            *plan_out = p;
        return apply_transform(image, options, p, label, default_filter);
    }

    Tensor<float> ImagePreprocessor::preprocess_input(sd_image_t image, ImageTarget target, int index, int width, int height) {
        if (image.data == nullptr || image.width == 0 || image.height == 0 || image.width > INT_MAX || image.height > INT_MAX || image.channel < 1 || image.channel > 4) {
            fail(std::string(enum_name(target, image_targets)) + ": invalid input image");
            return {};
        }
        auto tensor = sd_image_to_tensor(image);
        if (target == ImageTarget::Mask && has_init_transform_) {
            auto options = resolve_options(target, index);
            if (image.width != init_transform_.source_width || image.height != init_transform_.source_height) {
                ImagePreprocessor alignment;
                tensor = alignment.apply_geometry(tensor, target, index, init_transform_.source_width, init_transform_.source_height,
                                                  ImageResizeMode::CropResize, ops::InterpolateMode::NearestExact);
                if (tensor.empty()) {
                    fail("could not align mask to init source dimensions");
                    return {};
                }
            }
            bool geometry_override = options.count("width") || options.count("anchor") ||
                                     (options.count("mode") && options.at("mode") != "auto");
            if (geometry_override) {
                ImageTransform p;
                auto init_options            = resolve_options(ImageTarget::Init, 0);
                ImageResizeMode default_mode = resolve_mode(init_options, ImageResizeMode::CropResize);
                auto result                  = apply_geometry(tensor, target, index, init_transform_.width, init_transform_.height, default_mode, ops::InterpolateMode::NearestExact, &p);
                if (result.empty())
                    return {};
                const auto& q = init_transform_;
                if (p.x != q.x || p.y != q.y || p.crop_width != q.crop_width || p.crop_height != q.crop_height ||
                    p.resize_width != q.resize_width || p.resize_height != q.resize_height || p.pad_x != q.pad_x || p.pad_y != q.pad_y || p.width != q.width || p.height != q.height) {
                    fail("mask geometry conflicts with init; configure geometry on init and filter on mask");
                    return {};
                }
                return result;
            }
            return apply_transform(tensor, options, init_transform_, "mask[0]", ops::InterpolateMode::NearestExact);
        }
        // Photos are filtered, so that no pixel of a larger one is dropped. Control pictures can be labels.
        const bool photo    = target == ImageTarget::Init || target == ImageTarget::End;
        auto default_filter = target == ImageTarget::Mask ? ops::InterpolateMode::NearestExact : (photo ? ops::InterpolateMode::Lanczos : ops::InterpolateMode::Nearest);
        auto result         = apply_geometry(tensor, target, index, width, height, width > 0 ? ImageResizeMode::CropResize : ImageResizeMode::None, default_filter,
                                     target == ImageTarget::Init ? &init_transform_ : nullptr);
        if (target == ImageTarget::Init)
            has_init_transform_ = !result.empty();
        return result;
    }

    ImagePreprocessor::~ImagePreprocessor() {
        for (const auto& image : owned_images_)
            std::free(image.data);
    }

    bool ImagePreprocessor::prepare_image(sd_image_t& image, ImageTarget target, int index, int width, int height) {
        if (image.data == nullptr)
            return true;
        auto options = resolve_options(target, index);
        bool canny   = options.count("canny") && options.at("canny") == "true";
        auto tensor  = preprocess_input(image, target, index, width, height);
        if (tensor.empty())
            return false;
        auto output = tensor_to_sd_image(tensor);
        if (output.data == nullptr)
            return fail("could not allocate input preprocessing buffer");
        owned_images_.push_back(output);
        if (canny && !preprocess_canny(output, 0.08f, 0.08f, 0.8f, 1.f, false))
            return fail("Canny preprocessing failed");
        image = output;
        return true;
    }

    bool ImagePreprocessor::prepare_array(sd_image_t*& images, int count, ImageTarget target, std::vector<sd_image_t>& storage, int width, int height) {
        if (count < 0 || (count > 0 && images == nullptr))
            return fail(std::string("invalid image array: ") + enum_name(target, image_targets));
        if (count == 0)
            return true;
        storage.assign(images, images + count);
        for (int i = 0; i < count; ++i) {
            if (storage[i].data == nullptr)
                return fail(std::string("empty image in array: ") + enum_name(target, image_targets));
            if (!prepare_image(storage[i], target, i, width, height))
                return false;
        }
        images = storage.data();
        return true;
    }

    bool ImagePreprocessor::prepare_inputs(sd_img_gen_params_t& params, int width, int height) {
        if (prepared_)
            return fail("inputs have already been prepared");
        prepared_ = true;
        if (!valid_ || !validate_inputs(params))
            return false;
        if (!prepare_image(params.init_image, ImageTarget::Init, 0, width, height) ||
            !prepare_image(params.mask_image, ImageTarget::Mask, 0, width, height) ||
            !prepare_image(params.control_image, ImageTarget::Control, 0, width, height) ||
            !prepare_image(params.ip_adapter_image, ImageTarget::IPAdapter, 0, -1, -1) ||
            !prepare_array(params.ref_images, params.ref_images_count, ImageTarget::Ref, ref_images_) ||
            !prepare_array(params.pm_params.id_images, params.pm_params.id_images_count, ImageTarget::ID, id_images_))
            return false;
        params.image_preprocess = {};
        return true;
    }

    bool ImagePreprocessor::prepare_keyframes(sd_vid_gen_params_t& params, int width, int height, int first_width, int first_height) {
        auto prepare = [&](sd_image_t& image, ImageTarget target) {
            const bool first = first_width > 0 && resolve_mode(resolve_options(target, 0), ImageResizeMode::CropResize) == ImageResizeMode::Crop;
            return prepare_image(image, target, 0, first ? first_width : width, first ? first_height : height);
        };
        return valid_ && validate_inputs(params) && prepare(params.init_image, ImageTarget::Init) && prepare(params.end_image, ImageTarget::End);
    }

    bool ImagePreprocessor::prepare_inputs(sd_vid_gen_params_t& params, int width, int height) {
        if (prepared_)
            return fail("inputs have already been prepared");
        prepared_ = true;
        if (!prepare_keyframes(params, width, height) ||
            !prepare_array(params.ref_images, params.ref_images_count, ImageTarget::Ref, ref_images_) ||
            !prepare_array(params.control_frames, params.control_frames_size, ImageTarget::ControlFrame, control_frames_, width, height))
            return false;
        params.image_preprocess = {};
        return true;
    }

}  // namespace sd
