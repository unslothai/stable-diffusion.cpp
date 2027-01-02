// GGUF files with tensors stored under another shape, the true one in comfy.gguf.orig_shape.NAME. The
// engine ended the load with "wrong shape in model file". Argument: a folder for a 1 MB file. Exit code 0: every tensor
// has its true shape and its values.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "model_loader.h"

constexpr int64_t COLUMNS = 2688, ROWS = 64, COUNT = COLUMNS * ROWS;

int main(int argc, char** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/true-shape.gguf";
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 0.1f);
    std::vector<float> values(COUNT);
    for (float& value : values) value = normal(rng);

    struct Case {
        const char* name;
        ggml_type type;                // in the file
        std::vector<int64_t> stored;   // innermost first
        std::vector<int32_t> original; // outermost first, as in the file
        std::vector<int64_t> expected;
        ggml_type loaded;
        float error;  // largest relative error against the values in the file
    };
    const std::vector<Case> cases = {
        {"flat.weight", GGML_TYPE_F32, {COUNT}, {ROWS, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_F32, 0.f},
        {"q8.weight", GGML_TYPE_Q8_0, {256, COUNT / 256}, {ROWS, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_Q8_0, 0.f},
        {"q3k.weight", GGML_TYPE_Q3_K, {256, COUNT / 256}, {ROWS, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_Q4_0, 0.12f},
        {"q4k.weight", GGML_TYPE_Q4_K, {256, COUNT / 256}, {ROWS, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_Q5_0, 0.06f},
        {"q5k.weight", GGML_TYPE_Q5_K, {256, COUNT / 256}, {ROWS, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_Q8_0, 0.01f},
        {"video.weight", GGML_TYPE_F16, {2, 2, 48, COUNT / 192}, {896, 48, 1, 2, 2}, {2, 2, 1, 48 * 896}, GGML_TYPE_F16, 0.f},
        {"other.weight", GGML_TYPE_F32, {COLUMNS, ROWS}, {ROWS, COLUMNS + 1}, {COLUMNS, ROWS}, GGML_TYPE_F32, 0.f},
        {"zero.weight", GGML_TYPE_F32, {COLUMNS, ROWS}, {0, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_F32, 0.f},
        // Two negative sides, and five last sides whose product is ROWS once it wraps at 64 bits.
        {"negative.weight", GGML_TYPE_F32, {COLUMNS, ROWS}, {-ROWS, -1, 1, 1, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_F32, 0.f},
        {"huge.weight", GGML_TYPE_F32, {COLUMNS, ROWS}, {4323, 2731, 409891, 7623851, ROWS, 1, 1, COLUMNS}, {COLUMNS, ROWS}, GGML_TYPE_F32, 0.f},
    };

    ggml_context* ctx  = ggml_init({128 * COUNT, nullptr, false});
    gguf_context* gguf = gguf_init_empty();
    for (const auto& c : cases) {
        ggml_tensor* tensor = ggml_new_tensor(ctx, c.type, static_cast<int>(c.stored.size()), c.stored.data());
        ggml_set_name(tensor, c.name);
        convert_tensor(values.data(), GGML_TYPE_F32, tensor->data, c.type, static_cast<int>(COUNT / c.stored[0]), static_cast<int>(c.stored[0]));
        gguf_add_tensor(gguf, tensor);
        gguf_set_arr_data(gguf, (std::string("comfy.gguf.orig_shape.") + c.name).c_str(), GGUF_TYPE_INT32, c.original.data(), c.original.size());
    }
    // "flat.weighT" becomes a second key of flat.weight in the second round; no tensor has the other name.
    for (const char* key : {"comfy.gguf.orig_shape.flat.weighT", "comfy.gguf.orig_shape.missing.weight"}) {
        const int32_t swapped[] = {COLUMNS, ROWS};
        gguf_set_arr_data(gguf, key, GGUF_TYPE_INT32, swapped, 2);
    }
    if (!gguf_write_to_file(gguf, path.c_str(), false)) {
        printf("RESULT FAIL, cannot write %s\n", path.c_str());
        return 1;
    }

    int failures = 0;
    auto check   = [&](bool ok, const char* name, const std::string& what) {
        printf("%s %s: %s\n", ok ? "ok  " : "FAIL", name, what.c_str());
        failures += !ok;
    };
    // Round 1 repeats it with a repeated key, which ggml's own reader refuses, and with the file mapped.
    for (int round = 0; round < 2; round++) {
        if (round == 1) {
            std::ifstream in(path, std::ios::binary);
            std::string bytes((std::istreambuf_iterator<char>(in)), {});
            in.close();
            bytes[bytes.find("flat.weighT") + 10] = 't';
            std::ofstream(path, std::ios::binary) << bytes;
        }
        ModelLoader loader;
        if (!loader.init_from_file(path) || (loader.set_wtype_override(GGML_TYPE_COUNT), false)) {
            printf("RESULT FAIL, cannot read %s\n", path.c_str());
            return 1;
        }
        for (const auto& c : cases) {
            const TensorStorage storage = loader.get_tensor_storage_map().at(c.name);
            std::string shape;
            bool same = true;
            for (int i = 0; i < 4; i++) {
                same &= storage.ne[i] == (i < static_cast<int>(c.expected.size()) ? c.expected[i] : 1);
                shape += (i ? "," : "") + std::to_string(storage.ne[i]);
            }
            check(same, c.name, "shape " + shape);
            if (!same) continue;
            const ggml_type type = storage.expected_type != GGML_TYPE_COUNT ? storage.expected_type : storage.type;
            check(type == c.loaded, c.name, std::string("type ") + ggml_type_name(type));
            if (type != c.loaded) continue;
            ggml_tensor* loaded = ggml_new_tensor(ctx, type, 4, storage.ne);
            ggml_set_name(loaded, c.name);
            std::vector<MmapTensorStore> mapping;
            if (round == 1) {
                std::map<std::string, ggml_tensor*> wanted = {{c.name, loaded}};
                void* own = loaded->data;
                mapping   = loader.mmap_tensors(wanted);
                check((loaded->data != own) == (type == c.type), c.name, loaded->data != own ? "mapped" : "not mapped");
            }
            if (mapping.empty() && !loader.load_tensor(storage, loaded)) {
                check(false, c.name, "load");
                continue;
            }
            std::vector<float> got(COUNT), want(COUNT);
            convert_tensor(loaded->data, type, got.data(), GGML_TYPE_F32, static_cast<int>(COUNT / storage.ne[0]), static_cast<int>(storage.ne[0]));
            convert_tensor(ggml_get_tensor(ctx, c.name)->data, c.type, want.data(), GGML_TYPE_F32, static_cast<int>(COUNT / c.stored[0]), static_cast<int>(c.stored[0]));
            double off = 0, all = 0;
            for (int64_t i = 0; i < COUNT; i++) {
                off += std::pow(got[i] - want[i], 2);
                all += std::pow(want[i], 2);
            }
            const double error = std::sqrt(off / all);
            check(error <= c.error, c.name, "relative error " + std::to_string(error));
        }
    }
    gguf_free(gguf);
    ggml_free(ctx);
    std::remove(path.c_str());
    printf("RESULT %s, %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
