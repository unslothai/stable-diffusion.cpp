// The last convolution of a 2048x2048 FLUX VAE decode on a stand-in for an NVIDIA card whose ggml cannot be asked for the
// work memory of its convolutions (llama.cpp's, which the slim package runs on). The stand-in computes nothing: it counts
// memory as the card does, and notes where the real pool would end the process. Argument: folder for a small file.
#include "core/ggml_runner.h"
#include "ggml-backend-impl.h"
#include "model/common/ggml_block.hpp"
#include "model_manager.h"

#include <cstdio>
#include <fstream>
#include <string>

static constexpr size_t MiB = 1024 * 1024;

static struct {
    size_t total = 0, used = 0, pool = 0;
    int graphs = 0, aborts = 0;
} card;

static ggml_backend_device device;
static ggml_backend_reg registry;
static ggml_backend_buffer_type memory;
static ggml_guid guid = {0x53, 0x44, 0x43, 0x50, 1};

static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
    if (card.used + card.pool + size > card.total) {
        return nullptr;
    }
    ggml_backend_buffer_i calls = {};
    calls.free_buffer   = [](ggml_backend_buffer_t buffer) { card.used -= buffer->size; };
    calls.get_base      = [](ggml_backend_buffer_t) { return reinterpret_cast<void*>(uintptr_t(1) << 32); };
    calls.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor*, uint8_t, size_t, size_t) {};
    calls.set_tensor    = [](ggml_backend_buffer_t, ggml_tensor*, const void*, size_t, size_t) {};
    calls.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor*, void* data, size_t, size_t size) { std::memset(data, 0, size); };
    calls.clear         = [](ggml_backend_buffer_t, uint8_t) {};
    card.used += size;
    return ggml_backend_buffer_init(type, calls, nullptr, size);
}

// What ggml-cuda does: the pool grows to an F16 copy of the padded input and keeps it.
static ggml_status run(ggml_backend_t, ggml_cgraph* graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_CONV_2D) {
            continue;
        }
        auto x            = node->src[1];
        const size_t need = size_t(x->ne[0] + 2) * (x->ne[1] + 2) * x->ne[2] * 2;
        if (need > card.pool) {
            card.aborts += card.used + need > card.total;
            card.pool = need;
        }
        ++card.graphs;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_t start(ggml_backend_dev_t dev, const char*) {
    ggml_backend_i calls = {};
    calls.get_name      = [](ggml_backend_t) { return "CUDA0"; };
    calls.free          = [](ggml_backend_t backend) { delete backend; };
    calls.graph_compute = run;
    return new ggml_backend{&guid, calls, dev, nullptr};
}

static void make_device() {
    memory.iface.get_name      = [](ggml_backend_buffer_type_t) { return "CUDA0"; };
    memory.iface.alloc_buffer  = allocate;
    memory.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(128); };
    memory.device              = &device;

    device.reg                   = &registry;
    device.iface.get_name        = [](ggml_backend_dev_t) { return "CUDA0"; };
    device.iface.get_description = [](ggml_backend_dev_t) { return "stand-in"; };
    device.iface.get_memory      = [](ggml_backend_dev_t, size_t* free, size_t* total) {
        *free  = card.total - std::min(card.total, card.used + card.pool);
        *total = card.total;
    };
    device.iface.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    device.iface.get_props       = [](ggml_backend_dev_t, ggml_backend_dev_props* props) {
        *props             = {};
        props->name        = "CUDA0";
        props->description = "stand-in";
        props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    device.iface.init_backend    = start;
    device.iface.get_buffer_type = [](ggml_backend_dev_t) { return &memory; };
    device.iface.supports_op     = [](ggml_backend_dev_t, const ggml_tensor*) { return true; };
    device.iface.supports_buft   = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) { return type == &memory; };

    registry.api_version            = GGML_BACKEND_API_VERSION;
    registry.iface.get_name         = [](ggml_backend_reg_t) { return "CUDA"; };
    registry.iface.get_device_count = [](ggml_backend_reg_t) { return size_t(1); };
    registry.iface.get_device       = [](ggml_backend_reg_t, size_t) { return &device; };
    registry.iface.get_proc_address = [](ggml_backend_reg_t, const char*) -> void* { return nullptr; };
}

struct Runner : GGMLRunner {
    Conv2d conv{256, 128, {3, 3}, {1, 1}, {1, 1}};
    Runner(ggml_backend_t backend, std::shared_ptr<ModelManager> files) : GGMLRunner(backend, files) {
        conv.init(params_ctx, {}, "conv");
        set_conv2d_direct_enabled(true);
    }
    std::string get_desc() override { return "test"; }
    bool decode() {
        sd::Tensor<float> x({8, 8, 256, 1});
        return !take_or_empty(compute([&] {
            auto graph = new_graph_custom(64);
            auto ctx   = get_context(graph);
            auto large = ggml_upscale(ctx.ggml_ctx, make_input(x), 256, GGML_SCALE_MODE_NEAREST);
            ggml_build_forward_expand(graph, ggml_sum(ctx.ggml_ctx, conv.forward(&ctx, large)));
            return graph;
        }, 1, false)).empty();
    }
};

int main(int argc, char** argv) {
    sd_set_log_callback([](sd_log_level_t level, const char* text, void*) { if (level >= SD_LOG_WARN) std::fputs(text, stdout); }, nullptr);
    ggml_backend_load_all();
    make_device();
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/cuda_pool.safetensors";
    {
        const size_t weight = 128 * 256 * 9 * 2, bias = 128 * 4;
        std::string head = "{\"conv.weight\":{\"dtype\":\"F16\",\"shape\":[128,256,3,3],\"data_offsets\":[0," + std::to_string(weight) +
                           "]},\"conv.bias\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[" + std::to_string(weight) + "," + std::to_string(weight + bias) + "]}}";
        head.resize((head.size() + 7) / 8 * 8, ' ');
        const uint64_t length = head.size();
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&length), 8);
        file << head << std::string(weight + bias, '\0');
    }

    int failed = 0;
    auto check = [&](const char* name, bool good) {
        std::printf("RESULT %s %s\n", name, good ? "PASS" : "FAIL");
        failed += !good;
    };
    // Free memory once the decode's buffers are allocated. The convolution takes 2052 MiB of it.
    size_t buffers = 0;
    for (size_t left : {size_t(16384), size_t(3584), size_t(1536)}) {
        card       = {};
        card.total = left == 16384 ? 64 * 1024 * MiB : buffers + left * MiB;
        auto backend = ggml_backend_dev_init(&device, nullptr);
        {
            auto files = std::make_shared<ModelManager>();
            Runner runner(backend, files);
            std::map<std::string, ggml_tensor*> params;
            runner.conv.get_param_tensors(params, "conv");
            if (!files->add_file(path, "") ||
                !files->register_param_tensors(ModelComponent::VAE, params, ModelManager::ResidencyMode::ParamBackend, backend, backend)) {
                return 2;
            }
            const bool first = runner.decode();
            if (left == 16384) {
                buffers = card.used;
            }
            std::printf("%zu MiB left: decoded %d, buffers %zu MiB, pool %zu MiB, runs %d, process ends %d\n",
                        left, first, card.used / MiB, card.pool / MiB, card.graphs, card.aborts);
            if (left == 1536) {
                check("too little memory: refused before it runs", !first && card.graphs == 0 && card.aborts == 0);
                check("the caller is told to take tiles", runner.last_compute_status() == GGML_STATUS_ALLOC_FAILED);
            } else {
                check("enough memory: decoded whole", first && card.graphs == 1 && card.aborts == 0);
                // The pool holds its memory now, so the same decode needs no more.
                check("again: decoded whole", runner.decode() && card.graphs == 2 && card.aborts == 0);
            }
            files->unregister_param_tensors(ModelComponent::VAE);
        }
        ggml_backend_free(backend);
    }
    std::printf("%d failed\n", failed);
    return failed != 0;
}
