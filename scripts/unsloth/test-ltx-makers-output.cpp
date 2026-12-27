// The LTX-2.x transformer against Lightricks' own code: one small audio+video block with made-up weights, on the CPU.
// The expected numbers come from ltx_core (Lightricks/LTX-2, c3a7efb) with the same weights and inputs. No model file, no GPU.
// Arguments: folder for one small file; folder of the ggml backends when they are separate libraries.
// The hash covers every output value: it has to be the same with SD_LTX_FRAME_TIMESTEPS=0 (one time step per token).
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "model/diffusion/ltxv.hpp"
#include "model_manager.h"

static const std::string PREFIX = "model.diffusion_model";

// Same generator as on the Python side: FNV-1a of the name seeds splitmix64, values from -1 to 1.
static std::vector<float> noise(const std::string& name, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : name) {
        h = (h ^ c) * 0x100000001b3ull;
    }
    std::vector<float> out(n);
    for (size_t i = 0; i < n; i++) {
        uint64_t z = h + (i + 1) * 0x9e3779b97f4a7c15ull;
        z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        out[i] = static_cast<float>(static_cast<double>(z >> 40) / 8388608.0 - 1.0);
    }
    return out;
}

static std::vector<float> weight(const std::string& name, const ggml_tensor* t) {
    std::vector<float> w = noise(name, ggml_nelements(t));
    auto ends            = [&](const std::string& s) { return name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0; };
    float scale          = static_cast<float>(1.75 / std::sqrt(static_cast<float>(t->ne[0])));
    if (name.find("table") != std::string::npos || name.find("keyframes") != std::string::npos) {
        scale = 0.5f;
    } else if (ends("bias")) {
        scale = 0.125f;
    }
    for (float& v : w) {
        v = ends("norm.weight") ? 1.f : v * scale;
    }
    return w;
}

// Every weight the transformer asks for, so the test follows the model code.
static bool write_model(const std::string& path, ggml_backend_t cpu) {
    String2TensorStorage shapes;
    auto add = [&](const std::string& name, int64_t ne0, int64_t ne1 = 1) {
        const int64_t ne[] = {ne0, ne1};
        shapes[PREFIX + "." + name] = TensorStorage(PREFIX + "." + name, GGML_TYPE_F32, ne, 2, 0);
    };
    const std::string block = "transformer_blocks.0.";
    add("patchify_proj.weight", 128, 64);
    add("audio_patchify_proj.weight", 128, 32);
    add("proj_out.weight", 64, 128);
    add("audio_proj_out.weight", 32, 128);
    add("keyframes_abs_pos_embedding", 64);
    add(block + "prompt_scale_shift_table", 64, 2);
    add(block + "attn2.to_k.weight", 64, 64);
    add(block + "audio_attn2.to_k.weight", 32, 32);
    add(block + "audio_ff.net.0.proj.bias", 128);
    for (const char* attention : {"attn1", "attn2", "audio_attn1", "audio_attn2"}) {
        const bool audio = attention[1] == 'u';
        add(block + attention + ".to_gate_logits.weight", audio ? 32 : 64, 2);
        add(block + attention + ".to_gate_logits.bias", 2);
    }
    LTXV::LTXAVRunner runner(cpu, shapes, PREFIX);
    std::map<std::string, ggml_tensor*> tensors;
    runner.get_param_tensors(tensors, PREFIX);
    std::string head = "{", data;
    for (const auto& [name, tensor] : tensors) {
        const std::vector<float> w = weight(name.substr(PREFIX.size() + 1), tensor);
        std::string shape;
        for (int d = std::max(1, ggml_n_dims(tensor)) - 1; d >= 0; d--) {
            shape += std::to_string(tensor->ne[d]) + (d ? "," : "");
        }
        head += (head.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                std::to_string(data.size()) + "," + std::to_string(data.size() + w.size() * 4) + "]}";
        data.append(reinterpret_cast<const char*>(w.data()), w.size() * 4);
    }
    head += "}";
    head.resize((head.size() + 7) / 8 * 8, ' ');
    const uint64_t length = head.size();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), 8);
    file << head << data;
    return file.good();
}

struct Case {
    const char* name;
    float first_frame;  // how noisy the first latent frame is: 1 = like the rest, 0.25 = a start picture
    float video[6], audio[6];
};

int main(int argc, char** argv) {
    // audio+video, 3 latent frames of 3x2, 5 sound frames, sigma 0.725
    const Case cases[] = {
        {"text", 1.0f, {1.89024f, -2.27048f, 0.25338f, 0.30092f, -1.75388f, -0.77652f}, {-2.41817f, 1.48602f, 0.12488f, 1.95854f, 1.69652f, -2.13010f}},
        {"start-picture", 0.25f, {0.95107f, -2.04759f, 0.12370f, 1.32492f, -1.77967f, -0.62029f}, {-2.15799f, 1.42226f, 0.09186f, 1.87697f, 1.67484f, -2.33013f}},
    };
    const float sigma = 0.725f;
    const std::string model = std::string(argc > 1 ? argv[1] : ".") + "/ltx_small.safetensors";
    if (argc > 2) {
        ggml_backend_load_all_from_path(argv[2]);
    }
    ggml_backend_t cpu = sd_backend_cpu_init();
    if (cpu == nullptr || !write_model(model, cpu)) {
        return 2;
    }
    auto files = std::make_shared<ModelManager>();
    ModelLoader loader;
    if (!loader.init_from_file(model)) {
        return 2;
    }
    int failures = 0;
    {
        LTXV::LTXAVRunner runner(cpu, loader.get_tensor_storage_map(), PREFIX, files);
        if (!files->set_loader(loader) ||
            !files->register_runner_params(ModelComponent::Diffusion, runner, PREFIX, ModelManager::ResidencyMode::ParamBackend, cpu, cpu) ||
            !files->validate_registered_tensors()) {
            return 2;
        }
        const sd::Tensor<float> x({3, 2, 3, 128}, noise("x", 18 * 128)), audio({16, 5, 8, 1}, noise("a", 640)), context({96, 4}, noise("c", 384));
        for (const Case& c : cases) {
            // One value for a text clip, one per token as soon as a picture is given: diffusion_engine.cpp does the same.
            std::vector<float> times(c.first_frame == 1.f ? 1 : 18, sigma);
            for (size_t i = 0; i < 6 && times.size() > 1; i++) {
                times[i] = sigma * c.first_frame;
            }
            const sd::Tensor<float> t({static_cast<int64_t>(times.size())}, times), sound = times.size() > 1 ? sd::Tensor<float>({1}, {sigma}) : sd::Tensor<float>();
            const sd::Tensor<float> out = runner.compute(2, x, t, context, audio, sound, 5, 24.f);
            if (out.empty()) {
                return 2;
            }
            float worst = 0.f;
            for (int i = 0; i < 6; i++) {
                worst = std::max(worst, std::fabs(out.data()[i * 2304 / 6 + i] - c.video[i]));
                worst = std::max(worst, std::fabs(out.data()[2304 + i * 640 / 6 + i] - c.audio[i]));
            }
            uint64_t hash = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < static_cast<size_t>(out.numel()) * sizeof(float); i++) {
                hash = (hash ^ reinterpret_cast<const unsigned char*>(out.data())[i]) * 0x100000001b3ull;
            }
            const bool ok = worst < 0.005f;
            printf("RESULT %s %s (largest difference %.4f, hash %016llx)\n", c.name, ok ? "PASS" : "FAIL", worst, static_cast<unsigned long long>(hash));
            failures += !ok;
        }
        files->unregister_param_tensors(ModelComponent::Diffusion);
    }
    std::filesystem::remove(model);
    printf("%d failed\n", failures);
    return failures != 0;
}
