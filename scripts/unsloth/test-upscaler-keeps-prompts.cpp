// A clip with a latent upscaler adds the upscaler's file to the catalog and takes it out again. The next request must
// still find its prompt encoded, and must still notice a model that really changed. No model file, no GPU.
// Argument: folder for four small files. SD_COND_CACHE_STRICT=1 = the old behaviour, which fails here.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include "conditioning/conditioning_cache.h"
#include "ggml-cpu.h"
#include "pipeline/diffusion_engine.h"

static int failures = 0;
static void check(bool ok, const char* what) {
    printf("RESULT %s %s\n", what, ok ? "PASS" : "FAIL");
    failures += !ok;
}

static void write_file(const std::string& path, const std::string& tensor, int n) {
    std::string head = "{\"" + tensor + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(n) + "],\"data_offsets\":[0," + std::to_string(n * 4) + "]}}";
    while (head.size() % 8) {
        head += " ";
    }
    const uint64_t length = head.size();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), 8);
    file << head << std::string(n * 4, '\0');
}

struct CountingConditioner : Conditioner {
    int encoded = 0;
    SDCondition get_learned_condition(int, const ConditionerParams&) override {
        ++encoded;
        return SDCondition(sd::Tensor<float>({1}, {1.f}), {}, {});
    }
    void get_param_tensors(std::map<std::string, ggml_tensor*>&) override {}
    void set_flash_attention_enabled(bool) override {}
};

int main(int argc, char** argv) {
    const std::string folder = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    const std::string model = folder + "/guest_model.safetensors", first = folder + "/guest_first.safetensors",
                      second = folder + "/guest_second.safetensors", lora = folder + "/guest_lora.safetensors";
    const std::string weight = "model.diffusion_model.joint_blocks.0.a";
    write_file(model, weight, 8);
    write_file(first, "b", 4);
    write_file(second, "c", 4);
    write_file(lora, "d", 4);

    ggml_backend_t cpu   = ggml_backend_cpu_init();
    ggml_context* ctx    = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
    ggml_tensor* runners = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);

    StableDiffusionGGML engine;
    engine.model_manager = std::make_shared<ModelManager>();
    ModelManager& files  = *engine.model_manager;
    if (!files.add_file(model, "") ||
        !files.register_param_tensors(ModelComponent::Diffusion, {{weight, runners}}, ModelManager::ResidencyMode::ParamBackend, cpu, cpu)) {
        return 2;
    }
    engine.version = files.loader().get_sd_version();
    engine.capture_runner_sources();
    CountingConditioner conditioner;
    ConditionerParams prompt;
    prompt.text = "a fox";

    // One request: is the model still the same, encode, then what the upscalers of LTX and H3 do to the catalog.
    auto clip = [&](const std::string& upscaler) {
        // Without this the update would build runners, which needs a real model.
        if (!engine.runners_current(files.loader()) || !engine.refresh_model_sources()) {
            return false;
        }
        engine.conditioning_cache_->get(conditioner, 1, prompt);
        ModelLoader::FileId id = 0;
        return upscaler.empty() || (files.add_file(upscaler, "ltx_latent_upsampler.", &id) && files.del_file(id));
    };
    bool ok = clip(first);
    ok      = ok && clip(first);
    check(ok && conditioner.encoded == 1, "same-upscaler-twice");
    ok = ok && clip(second);
    ok = ok && clip("");
    check(ok && conditioner.encoded == 1, "another-upscaler");

    ModelManager::LoraSpec spec;
    spec.path = lora;
    std::vector<ModelManager::LoraSpec> loras{spec};
    ok = files.prepare_lora_sources(loras) && ok && clip(first) && clip(second);
    check(ok && conditioner.encoded == 1 && loras.size() == 1 && files.loader().file_revision(loras[0].file_id) == loras[0].file_revision, "with-a-lora");

    // What must still count as a change: a file that takes over a weight of the model, and a replaced model file.
    ModelLoader other = files.loader();
    write_file(second, weight, 8);
    check(other.add_file(second, "") && !engine.runners_current(other), "a-file-that-replaces-a-weight-counts");
    write_file(model, weight, 16);
    bool changed      = false;
    ModelLoader fresh = files.loader();
    check(files.loader().files_changed(changed, false) && changed && fresh.refresh_files(false) && !engine.runners_current(fresh), "a-replaced-model-file-counts");

    // With --mmap a LoRA is merged into the mapped weight, so the mapping must be writable. The program crashes when it is not.
    if (!ConditioningCache::strict()) {
        write_file(model, weight, 8);
        ok = files.refresh_files();
        engine.capture_runner_sources();
        files.set_enable_mmap(true);
        files.set_writable_mmap(true);
        std::vector<float> values;
        ok = ok && clip(first) && engine.refresh_model_sources() && files.load_float_tensor(weight, values) && files.load_all_params_eagerly();
        if (ok) {
            static_cast<volatile float*>(runners->data)[0] = 1.f;
        }
        check(ok, "a-mapped-weight-stays-writable");
    }

    files.unregister_param_tensors(ModelComponent::Diffusion);
    engine.model_manager.reset();
    ggml_free(ctx);
    ggml_backend_free(cpu);
    for (const auto& path : {model, first, second, lora}) {
        std::filesystem::remove(path);
    }
    printf("%d failed\n", failures);
    return failures != 0;
}
