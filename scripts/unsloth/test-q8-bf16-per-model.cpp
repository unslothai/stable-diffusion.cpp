// Two models loaded side by side: whether one of them multiplies its Q8_0 weights in BF16 must not change the other one.
// No model file, no GPU.
#include <cstdio>
#include <memory>
#include "core/ggml_extensions.h"
#include "ggml-cpu.h"
#include "model_manager.h"

static int failures = 0;
static void check(bool ok, const char* what) {
    printf("RESULT %s %s\n", what, ok ? "PASS" : "FAIL");
    failures += !ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_context* ctx  = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    auto weight        = [&](ggml_type type) { return ggml_new_tensor_2d(ctx, type, 64, 32); };
    auto add           = [&](ModelManager& model, const char* name, ggml_tensor* tensor) {
        return model.register_param_tensors(ModelComponent::Diffusion, {{name, tensor}}, ModelManager::ResidencyMode::ParamBackend, cpu, cpu);
    };
    {
        ModelManager first, second;
        auto *a = weight(GGML_TYPE_Q8_0), *b = weight(GGML_TYPE_Q8_0), *late = weight(GGML_TYPE_Q8_0), *q4 = weight(GGML_TYPE_Q4_0);
        if (!add(first, "a", a) || !add(second, "b", b)) {
            return 2;
        }
        check(sd_ggml_q8_0_bf16(a) && sd_ggml_q8_0_bf16(b), "BF16 is the default");
        first.set_q8_0_bf16(true);
        second.set_q8_0_bf16(false);
        check(sd_ggml_q8_0_bf16(a), "the first model keeps BF16");
        check(!sd_ggml_q8_0_bf16(b) && !sd_ggml_q8_0_bf16(ggml_reshape_1d(ctx, b, 64 * 32)), "the second one does without");
        if (!add(second, "late", late) || !add(second, "q4", q4)) {
            return 2;
        }
        check(!sd_ggml_q8_0_bf16(late), "also for a weight added later");
        check(sd_ggml_q8_0_bf16(q4), "other types are left alone");
        second.set_q8_0_bf16(true);
        check(sd_ggml_q8_0_bf16(b) && sd_ggml_q8_0_bf16(late), "and back");
    }
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return failures != 0;
}
