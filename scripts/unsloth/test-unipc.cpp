// sample_unipc against diffusers' UniPCMultistepScheduler (0.42.1) with the scheduler files of Wan2.2 TI2V 5B (shift 8) and
// Wan2.2 T2V A14B: the same start and the same stand-in model, compared after every step. The two experts are sampled one
// after the other, as for a clip. No model file and no device needed.
#include "runtime/denoiser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

struct Case {
    const char* name;
    int first_expert_steps;
    std::vector<float> sigmas;
    std::vector<std::vector<float>> after_step;
};

static float velocity(float x, float sigma, bool second_expert) {
    return second_expert ? std::tanh(0.7f * x - sigma) * 2.f + 0.5f * x + 0.2f
                         : std::tanh(1.3f * x + sigma) * (1.f + sigma) + 0.4f * x;
}

int main() {
    const std::vector<Case> cases = {
        {"one model", 6,
         {1.0f, 0.9757239f, 0.9412595f, 0.8888889f, 0.80047935f, 0.6159521f, 0.0f},
         {{-1.4495184f, -0.27613252f, 0.45004886f, 1.9321023f},
          {-1.3814675f, -0.30836648f, 0.38239712f, 1.8381793f},
          {-1.2858629f, -0.34692228f, 0.28730306f, 1.7009623f},
          {-1.1395475f, -0.39242968f, 0.14433905f, 1.4807682f},
          {-0.89060557f, -0.4172452f, -0.074543506f, 1.0680133f},
          {-0.17910093f, -0.38750365f, -0.53092206f, -0.15497446f}}},
        {"two experts", 3,
         {1.0f, 0.95454544f, 0.9f, 0.8333333f, 0.75f, 0.64285713f, 0.5f, 0.3f, 0.0f},
         {{-1.4054763f, -0.2989315f, 0.40646958f, 1.8728657f},
          {-1.3031512f, -0.34263426f, 0.30442077f, 1.7278438f},
          {-1.1925075f, -0.3771055f, 0.19557922f, 1.5612214f},
          {-0.97159165f, -0.105731025f, 0.4362335f, 1.5044603f},
          {-0.77450246f, -0.052261617f, 0.38823697f, 1.3135831f},
          {-0.53596f, 0.06211862f, 0.41450965f, 1.1247586f},
          {-0.30346492f, 0.121975355f, 0.36505827f, 0.87297297f},
          {-0.03484547f, 0.17050809f, 0.2769575f, 0.50117487f}}},
    };
    bool ok = str_to_sample_method("unipc") == UNIPC_SAMPLE_METHOD;
    std::printf("RESULT name %s\n", ok ? "PASS" : "FAIL");
    for (const Case& c : cases) {
        const int steps = static_cast<int>(c.sigmas.size()) - 1;
        int calls       = 0;
        double worst    = 0;
        auto compare    = [&](const sd::Tensor<float>& x, int after) {
            for (int64_t k = 0; k < x.numel(); k++) {
                worst = std::max(worst, std::fabs(double(x.data()[k]) - c.after_step[after - 1][k]));
            }
        };
        auto expert = [&](bool second) {
            return [&, second](const sd::Tensor<float>& x, float sigma, int) {
                if (calls > 0) {
                    compare(x, calls);
                }
                calls++;
                sd::guidance::GuiderOutput out;
                out.pred = x;
                for (int64_t k = 0; k < x.numel(); k++) {
                    out.pred.data()[k] -= sigma * velocity(x.data()[k], sigma, second);
                }
                return out;
            };
        };
        sd::Tensor<float> x({4, 1, 1, 1});
        const float start[] = {-1.5f, -0.25f, 0.5f, 2.f};
        std::copy(start, start + 4, x.data());
        const std::vector<float> first(c.sigmas.begin(), c.sigmas.begin() + c.first_expert_steps + 1);
        const std::vector<float> second(c.sigmas.begin() + c.first_expert_steps, c.sigmas.end());
        auto rng = std::make_shared<STDDefaultRNG>();
        UniPCHistory history;
        x = sample_k_diffusion(UNIPC_SAMPLE_METHOD, expert(false), x, first, rng, 0.f, true, "", nullptr, &history);
        if (second.size() > 1) {
            x = sample_k_diffusion(UNIPC_SAMPLE_METHOD, expert(true), x, second, rng, 0.f, true, "", nullptr, &history);
        }
        compare(x, steps);
        const bool pass = calls == steps && worst < 1e-5;
        ok              = ok && pass;
        std::printf("RESULT %s: %d calls for %d steps, largest difference %.1e %s\n", c.name, calls, steps, worst, pass ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}
