// Reference pictures and the start picture of a clip are resized as Pillow does it for the reference pipelines, not by picking the nearest pixel.
// The expected numbers are Pillow 12 on the same made-up pictures. No model file, no GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "core/util.h"
#include "runtime/image_preprocess.h"

static sd::Tensor<float> picture(int width, int height, int channels, bool smooth) {
    sd::Tensor<float> out({width, height, channels, 1});
    int64_t i = 0;
    for (int c = 0; c < channels; c++) {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                const int value = smooth ? x * 9 + y * 5 + c * 40 + ((x / 4 + y / 3) % 2 ? 60 : 0) : x * 37 + y * 91 + c * 53 + x * y * 7;
                out[i++]        = (value % 256) / 255.f;
            }
        }
    }
    return out;
}

static int check(const char* name, const sd::Tensor<float>& got, const std::vector<int>& want, float allowed) {
    float worst = got.numel() == static_cast<int64_t>(want.size()) ? 0.f : 255.f;
    for (size_t i = 0; i < want.size() && worst < 255.f; i++) {
        worst = std::max(worst, std::fabs(got[i] * 255.f - want[i]));
    }
    printf("RESULT %s %s (largest difference %.2f of 255)\n", name, worst <= allowed ? "PASS" : "FAIL", worst);
    return worst > allowed;
}

int main() {
    int failures = 0;
    // What the VAE sees: Lanczos, to the last bit.
    failures += check("smaller", sd::resize_reference(picture(24, 18, 3, false), 4, 3), {127, 130, 132, 128, 130, 127, 133, 123, 116, 121, 134, 117, 134, 129, 138, 117, 128, 125, 121, 124, 132, 143, 121, 128, 133, 126, 129, 122, 123, 134, 131, 122, 116, 120, 123, 128}, 0.01f);
    failures += check("larger", sd::resize_reference(picture(4, 4, 3, false), 6, 5), {0, 11, 39, 59, 87, 104, 47, 60, 102, 152, 194, 208, 165, 207, 209, 115, 117, 159, 127, 178, 175, 58, 55, 106, 2, 26, 78, 128, 180, 204, 48, 62, 87, 109, 152, 178, 95, 128, 197, 233, 132, 41, 238, 166, 108, 158, 100, 28, 205, 120, 28, 72, 152, 189, 53, 90, 150, 185, 228, 252, 96, 110, 144, 181, 215, 229, 180, 224, 211, 88, 70, 110, 107, 149, 148, 53, 78, 140, 38, 56, 113, 176, 175, 150, 127, 148, 212, 255, 131, 9}, 0.01f);
    // A transparent picture: colors weighted by alpha, one rounding step apart from Pillow's.
    failures += check("transparent", sd::resize_reference(picture(24, 18, 4, false), 4, 3), {109, 112, 114, 110, 112, 107, 118, 104, 93, 100, 118, 97, 113, 108, 114, 103, 110, 103, 101, 106, 107, 119, 104, 107, 129, 126, 123, 130, 129, 129, 126, 125, 123, 129, 128, 127, 126, 125, 122, 141, 132, 126, 121, 132, 126, 134, 129, 128}, 2.5f);
    const auto same = picture(16, 16, 3, false);
    const auto kept = sd::resize_reference(same, 16, 16);
    float moved     = 0.f;
    for (int64_t i = 0; i < same.numel(); i++) {
        moved = std::max(moved, std::fabs(same[i] - kept[i]));
    }
    printf("RESULT same-size %s\n", moved == 0.f ? "PASS" : "FAIL");
    failures += moved != 0.f;
    // A clip's start picture, for the first pass and for a second one of twice the size: both from the picture that came in.
    const auto start = picture(24, 18, 3, true);
    std::vector<uint8_t> bytes(start.numel());
    for (int64_t i = 0; i < start.numel(); i++) {
        bytes[i % 432 * 3 + i / 432] = static_cast<uint8_t>(std::lround(start[i] * 255.f));
    }
    sd_vid_gen_params_t clip;
    sd_vid_gen_params_init(&clip);
    clip.init_image = {24, 18, 3, bytes.data()};
    sd::ImagePreprocessor first, second;
    auto low = clip, high = clip;
    const bool prepared = first.prepare_inputs(low, 4, 3) && second.prepare_keyframes(high, 8, 6);
    failures += check("first-pass", prepared ? sd_image_to_tensor(low.init_image) : sd::Tensor<float>(), {64, 115, 184, 166, 94, 152, 182, 131, 124, 187, 166, 79, 102, 162, 176, 110, 134, 196, 141, 82, 174, 161, 116, 62, 147, 193, 130, 79, 178, 164, 84, 69, 204, 125, 66, 109}, 0.01f);
    failures += check("second-pass", prepared ? sd_image_to_tensor(high.init_image) : sd::Tensor<float>(), {15, 82, 109, 99, 178, 167, 203, 93, 83, 76, 104, 162, 144, 206, 202, 178, 51, 110, 137, 133, 201, 209, 126, 61, 112, 106, 134, 187, 198, 129, 97, 187, 80, 140, 166, 171, 196, 161, 167, 62, 148, 134, 162, 226, 202, 94, 56, 31, 55, 122, 149, 138, 218, 209, 139, 51, 123, 116, 144, 200, 197, 76, 115, 126, 91, 150, 174, 191, 136, 137, 178, 57, 152, 146, 174, 233, 190, 117, 48, 37, 120, 179, 213, 173, 71, 117, 44, 101, 186, 183, 163, 45, 210, 115, 63, 66, 95, 162, 187, 191, 68, 160, 139, 66, 163, 154, 194, 199, 177, 129, 43, 50, 130, 190, 216, 170, 81, 50, 49, 112, 189, 203, 132, 62, 156, 48, 86, 78, 164, 203, 122, 198, 80, 49, 83, 141, 225, 225, 149, 57, 27, 89, 116, 103}, 0.01f);
    // A mode=crop rule keeps the part that the first pass cut out, also when the picture is smaller than the second pass.
    auto crop_low = clip, crop_high = clip;
    crop_low.image_preprocess.rules = crop_high.image_preprocess.rules = "target=init,mode=crop,anchor=left";
    sd::ImagePreprocessor crop_first(crop_low.image_preprocess.rules), crop_second(crop_high.image_preprocess.rules);
    const bool cropped = crop_first.prepare_inputs(crop_low, 16, 12) && crop_second.prepare_keyframes(crop_high, 32, 24, 16, 12);
    const bool framed  = cropped && crop_high.init_image.width == 16 && crop_high.init_image.height == 12 &&
                        std::equal(crop_low.init_image.data, crop_low.init_image.data + 16 * 12 * 3, crop_high.init_image.data);
    printf("RESULT second-pass-crop %s\n", framed ? "PASS" : "FAIL");
    failures += !framed;
    printf("%d failed\n", failures);
    return failures != 0;
}
