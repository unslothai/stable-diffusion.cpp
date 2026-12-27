// Long tensor names inside a ggml with llama.cpp's limit of 64: every one must come back whole, also from the name of a
// scheduler copy. Build with -DGGML_MAX_NAME=64 and src/core/tensor_name.cpp. No ggml library, no model file.
#include <cstdio>
#include <set>
#include <string>
#include "core/tensor_name.h"

extern "C" ggml_tensor* ggml_set_name(ggml_tensor* tensor, const char* name) {
    snprintf(tensor->name, sizeof(tensor->name), "%s", name);
    return tensor;
}

int main() {
    const std::string start = "model.diffusion_model.double_blocks.0.img_attn.proj.weight.and.a.name.that.goes.on.for.much.longer.than.the.limit";
    std::set<std::string> seen;
    int failures = 0;
    for (size_t length = 1; length <= start.size(); length++) {
        for (const char* last : {"a", "b"}) {
            const std::string name = start.substr(0, length) + last;
            ggml_tensor tensor{};
            sd_set_tensor_name(&tensor, name);
            const std::string copy = ("Vulkan10#" + std::string(tensor.name) + "#0").substr(0, GGML_MAX_NAME - 1);
            const std::string cut  = copy.substr(9, copy.find('#', 9) - 9);
            if (sd_full_tensor_name(tensor.name) != name || sd_full_tensor_name(cut) != name || !seen.insert(tensor.name).second) {
                printf("FAIL %s -> %s -> %s\n", name.c_str(), tensor.name, cut.c_str());
                failures++;
            }
        }
    }
    printf("RESULT %s, %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
