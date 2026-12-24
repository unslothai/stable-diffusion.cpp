// Times ModelLoader::load_tensors on a small file it writes itself. Fails when a load with nothing left to read
// sits out the 200 ms print interval (#162), or when a value is wrong. No model, no GPU.
// Arguments: folder for the file, limit in ms (GitHub Mac: up to 2000, without the fix up to 15000).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "ggml-backend.h"
#include "ggml.h"
#include "model_loader.h"
#include "stable-diffusion.h"

static int progress_calls = 0;
static void on_progress(int, int, float, void*) { ++progress_calls; }
static double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
static int failures = 0;
static void check(bool ok, const char* what, double value) {
    printf("%s  %-66s %8.1f\n", ok ? "PASS" : "FAIL", what, value);
    failures += !ok;
}

int main(int argc, char** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/loader_wait.safetensors";
    const double limit = argc > 2 ? atof(argv[2]) : 600;
    const int segments = 54, per_segment = 11, rows = 4096;
    const size_t n = segments * per_segment;
    {
        std::string head = "{";
        for (size_t i = 0; i < n; ++i) {
            head += (i ? "," : "") + std::string("\"t") + std::to_string(i) + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(rows) +
                    "],\"data_offsets\":[" + std::to_string(i * rows * 4) + "," + std::to_string((i + 1) * rows * 4) + "]}";
        }
        head += "}";
        while (head.size() % 8) head += " ";
        uint64_t len = head.size();
        std::ofstream f(path, std::ios::binary);
        f.write((char*)&len, 8);
        f << head;
        std::vector<float> v(rows);
        for (size_t i = 0; i < n; ++i) {
            for (int k = 0; k < rows; ++k) v[k] = float(i * 7 + k);
            f.write((char*)v.data(), rows * 4);
        }
    }
    sd_set_progress_callback(on_progress, nullptr);
    ggml_context* ctx = ggml_init({ggml_tensor_overhead() * (4 * n + 8), nullptr, true});

    for (int mapped = 1; mapped >= 0; --mapped) {
        for (int log = 1; log >= 0; --log) {
            ModelLoader loader;
            loader.set_n_threads(4);
            if (!loader.init_from_file(path)) return 2;
            std::map<std::string, ggml_tensor*> tensors;
            std::vector<std::vector<float>> own(n, std::vector<float>(mapped ? 0 : rows));
            for (size_t i = 0; i < n; ++i) {
                auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows);
                if (!mapped) t->data = own[i].data();
                tensors["t" + std::to_string(i)] = t;
            }
            std::vector<MmapTensorStore> stores;
            if (mapped) stores = loader.mmap_tensors(tensors, {}, false, nullptr);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = true;
            for (int s = 0; s < segments; ++s) {
                std::set<std::string> names;
                for (int k = 0; k < per_segment; ++k) names.insert("t" + std::to_string(s * per_segment + k));
                ok = loader.load_tensors([&](const TensorStorage& ts, ggml_tensor** dst) {
                    // One tensor per segment takes 5 ms, as a cached or mapped layer does.
                    if (ts.name == *names.begin()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    *dst = tensors.at(ts.name);
                    return true;
                },
                                         mapped, &names, log) && ok;
            }
            const double took = ms(t0);
            for (size_t i = 0; i < n && ok; ++i) {
                const float* d = (const float*)tensors["t" + std::to_string(i)]->data;
                for (int k = 0; k < rows; ++k) ok = ok && d[k] == float(i * 7 + k);
            }
            check(ok, mapped ? "mapped: every value right" : "read: every value right", 1);
            std::string what = std::string(mapped ? "mapped" : "read from the file cache") + ", 54 segments of 11 tensors, " + (log ? "logged" : "silent") + ", ms";
            check(took < limit, what.c_str(), took);
        }
    }
    {   // A slow load still reports about every 200 ms, and a failing one ends at once.
        ModelLoader loader;
        loader.set_n_threads(2);
        loader.init_from_file(path);
        std::set<std::string> names;
        for (int k = 0; k < 40; ++k) names.insert("t" + std::to_string(k));
        // A virtual machine may take twice as long for each sleep: measure what 20 of them take here.
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 20; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const double alone = ms(t0);
        progress_calls = 0;
        t0 = std::chrono::steady_clock::now();
        bool ok = loader.load_tensors([](const TensorStorage&, ggml_tensor** dst) { *dst = nullptr; std::this_thread::sleep_for(std::chrono::milliseconds(50)); return true; }, false, &names, true);
        double took = ms(t0);
        check(ok && took < 1.5 * alone + 300, "slow load, 40 x 50 ms on 2 threads, ms", took);
        check(progress_calls >= took / 500 && progress_calls <= took / 200 + 2, "slow load: progress reports", progress_calls);
        ok = false;
        took = 1e9;  // best of 3: a busy runner may delay one
        for (int i = 0; i < 3; ++i) {
            t0 = std::chrono::steady_clock::now();
            ok = loader.load_tensors([](const TensorStorage&, ggml_tensor** dst) { *dst = nullptr; std::this_thread::sleep_for(std::chrono::milliseconds(5)); return false; }, false, &names, true) || ok;
            took = std::min(took, ms(t0));
        }
        check(!ok, "failing load reports failure", 1);
        check(took < 100, "failing load, ms", took);
    }
    {   // One reader thread; then a file that can no longer be opened: both must end by themselves.
        ModelLoader loader;
        loader.set_n_threads(1);
        loader.init_from_file(path);
        std::vector<float> one(rows);
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows);
        t->data = one.data();
        bool ok = true;
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < segments; ++s) {
            std::set<std::string> names;
            for (int k = 0; k < per_segment; ++k) names.insert("t" + std::to_string(s * per_segment + k));
            ok = loader.load_tensors([&](const TensorStorage& ts, ggml_tensor** dst) { if (ts.name == *names.begin()) std::this_thread::sleep_for(std::chrono::milliseconds(5)); *dst = t; return true; }, false, &names, true) && ok;
        }
        double took = ms(t0);
        check(ok && took < limit, "one reader thread, 54 segments, ms", took);
#ifndef _WIN32
        std::filesystem::permissions(path, std::filesystem::perms::none);
        std::set<std::string> names;
        for (int k = 0; k < 40; ++k) names.insert("t" + std::to_string(k));
        ok = false;
        took = 1e9;
        for (int i = 0; i < 3; ++i) {
            t0 = std::chrono::steady_clock::now();
            ok = loader.load_tensors([&](const TensorStorage&, ggml_tensor** dst) { *dst = t; return true; }, false, &names, true) || ok;
            took = std::min(took, ms(t0));
        }
        check(!ok && took < 150, "file cannot be opened: fails at once, ms", took);
        std::filesystem::permissions(path, std::filesystem::perms::owner_all);
#endif
    }
    remove(path.c_str());
    printf("%d failed\n", failures);
    return failures != 0;
}
