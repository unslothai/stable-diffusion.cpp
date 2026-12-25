// FP16 weights times FP32 activations on a Vulkan device against double precision: shapes, fusions, and inputs that
// the CM1 kernel has to leave to ggml. Only devices that use that kernel decide the exit code; 3 means that none does.
// --time prints milliseconds per call instead. SD_VULKAN_DISABLE_CM1_F16_MATMUL=1 runs ggml's kernel: compare the hashes.
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

enum : unsigned {
    BIAS = 1, INPLACE = 2, RESIDUAL = 4, SWIGLU = 8, RMS = 16, DOWN = 32,                     // fusions
    SHARED = 64, OUTPUT = 128,                                                                // the product itself is needed too
    BATCH = 256, BROADCAST = 512, TRANSPOSED = 1024, STRIDED = 2048, HALF_X = 4096, ACC32 = 8192, SRC32 = 16384,
    HUGE_VALUES = 32768,  // beyond the FP16 range: hash only
};

struct Case {
    const char* name;
    int k, n, rows;
    unsigned flags;
    bool ours;  // whether the CM1 kernel takes every product
};

// A lower priority than the CM1 kernel's 200: called only for products that it refused.
static int refused = 0;
static bool count_refused(ggml_backend_dev_t, const ggml_tensor*, void*) {
    ++refused;
    return false;
}
static ggml_status never(const ggml_ext_execution_context*, ggml_tensor* const*, int, void*, void*) {
    return GGML_STATUS_FAILED;
}

static bool run(ggml_backend_t gpu, const Case& c, bool cm1, bool timing) {
    const auto has   = [&](unsigned f) { return (c.flags & f) != 0; };
    const int batch  = has(BATCH | BROADCAST) ? 2 : 1, w_batch = has(BATCH) ? 2 : 1;
    const int hidden = has(SWIGLU) ? c.n / 2 : c.n, last = has(DOWN) ? 1024 : hidden;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    const float range = has(HUGE_VALUES) ? 1000.f : 1.f;
    auto weights      = [&](int k, int n, int batches) {
        std::vector<ggml_fp16_t> w(size_t(k) * n * batches);
        for (auto& v : w) v = ggml_fp32_to_fp16(range * normal(rng) / std::sqrt(float(k)));
        return w;
    };
    auto values = [&](size_t count) {
        std::vector<float> x(count);
        for (auto& v : x) v = range * normal(rng);
        return x;
    };
    const auto w = weights(c.k, c.n, w_batch), w2 = has(DOWN) ? weights(hidden, last, 1) : std::vector<ggml_fp16_t>();
    const auto x = values(size_t(c.k) * c.rows * batch);
    const auto bias = values(c.n), norm = values(c.k), scale = values(last), skip = values(size_t(last) * c.rows);

    ggml_context* in  = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    // Strided weights skip every other row of a tensor twice as large.
    auto tw     = ggml_new_tensor_3d(in, GGML_TYPE_F16, c.k, has(STRIDED) ? 2 * c.n : c.n, w_batch);
    auto tw2    = ggml_new_tensor_2d(in, GGML_TYPE_F16, hidden, last);
    auto tx     = has(TRANSPOSED) ? ggml_new_tensor_2d(in, GGML_TYPE_F32, c.rows, c.k)
                                  : ggml_new_tensor_3d(in, GGML_TYPE_F32, c.k, c.rows, batch);
    auto tbias  = ggml_new_tensor_1d(in, GGML_TYPE_F32, c.n);
    auto tnorm  = ggml_new_tensor_1d(in, GGML_TYPE_F32, c.k);
    auto tscale = ggml_new_tensor_1d(in, GGML_TYPE_F32, last);
    auto tskip  = ggml_new_tensor_2d(in, GGML_TYPE_F32, last, c.rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(in, gpu);
    if (!buffer) return false;
    if (has(STRIDED)) {
        std::vector<ggml_fp16_t> wide(size_t(c.k) * c.n * 2);
        for (int i = 0; i < c.n; ++i) std::copy_n(&w[size_t(i) * c.k], c.k, &wide[size_t(i) * 2 * c.k]);
        ggml_backend_tensor_set(tw, wide.data(), 0, ggml_nbytes(tw));
    } else {
        ggml_backend_tensor_set(tw, w.data(), 0, ggml_nbytes(tw));
    }
    if (has(TRANSPOSED)) {
        std::vector<float> t(x.size());
        for (int r = 0; r < c.rows; ++r)
            for (int i = 0; i < c.k; ++i) t[size_t(i) * c.rows + r] = x[size_t(r) * c.k + i];
        ggml_backend_tensor_set(tx, t.data(), 0, ggml_nbytes(tx));
    } else {
        ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    }
    if (has(DOWN)) ggml_backend_tensor_set(tw2, w2.data(), 0, ggml_nbytes(tw2));
    ggml_backend_tensor_set(tbias, bias.data(), 0, ggml_nbytes(tbias));
    ggml_backend_tensor_set(tnorm, norm.data(), 0, ggml_nbytes(tnorm));
    ggml_backend_tensor_set(tscale, scale.data(), 0, ggml_nbytes(tscale));
    ggml_backend_tensor_set(tskip, skip.data(), 0, ggml_nbytes(tskip));

    // A computed input, so that the allocator may reuse its memory.
    auto a = has(TRANSPOSED) ? ggml_transpose(ctx, tx) : has(HALF_X) ? ggml_cast(ctx, tx, GGML_TYPE_F16) : ggml_scale(ctx, tx, 1.f);
    if (has(RMS)) a = ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), tnorm);
    auto weight = has(STRIDED) ? ggml_view_2d(ctx, tw, c.k, c.n, 2 * tw->nb[1], 0) : tw;
    auto mat    = ggml_mul_mat(ctx, weight, a);
    if (has(ACC32)) ggml_prec_set_acc(mat, GGML_PREC_F32);
    if (has(SRC32)) ggml_prec_set_src(mat, GGML_PREC_F32, 1);
    auto out = mat;
    if (has(BIAS)) out = has(INPLACE) ? ggml_add_inplace(ctx, out, tbias) : ggml_add(ctx, out, tbias);
    if (has(SWIGLU)) out = ggml_swiglu(ctx, out);
    if (has(DOWN)) out = ggml_mul_mat(ctx, tw2, out);
    if (has(RESIDUAL)) out = ggml_add(ctx, ggml_scale(ctx, tskip, 1.f), ggml_mul(ctx, out, tscale));
    if (has(OUTPUT)) ggml_set_output(mat);
    if (has(SHARED)) out = ggml_add(ctx, out, mat);
    ggml_set_output(out);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    auto cpu                  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched                = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
    std::vector<float> got(ggml_nelements(out)), product(has(OUTPUT) ? ggml_nelements(mat) : 0);
    refused = 0;
    bool ok = ggml_backend_sched_alloc_graph(sched, graph) && ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    const bool ours = cm1 && !refused;
    if (ok) ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    if (ok && has(OUTPUT)) ggml_backend_tensor_get(mat, product.data(), 0, ggml_nbytes(mat));
    double ms = 0;
    if (ok && timing) {
        std::vector<double> t;
        for (int r = 0; r < 21; ++r) {
            const auto start = std::chrono::steady_clock::now();
            ok &= ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
            ggml_backend_sched_synchronize(sched);
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(t.begin(), t.end());
        ms = t[t.size() / 2];
    }

    double num = 0, den = 0;
    size_t bad = 0;
    for (float v : got) bad += !std::isfinite(v);
    std::vector<double> xr(c.k), y(c.n), z(last);
    const auto dot = [](const ggml_fp16_t* v, const std::vector<double>& u) {
        double sum = 0;
        for (size_t i = 0; i < u.size(); ++i) sum += u[i] * ggml_fp16_to_fp32(v[i]);
        return sum;
    };
    for (int b = 0; ok && !timing && b < batch; ++b) {
        for (int r = 0; r < c.rows; r += r + 20 < c.rows ? 13 : 1) {
            const float* row = &x[(size_t(b) * c.rows + r) * c.k];
            double square    = 0;
            for (int i = 0; i < c.k; ++i) square += double(row[i]) * row[i];
            for (int i = 0; i < c.k; ++i) xr[i] = has(RMS) ? row[i] / std::sqrt(square / c.k + 1e-6) * norm[i] : row[i];
            for (int i = 0; i < c.n; ++i) y[i] = dot(&w[(size_t(b % w_batch) * c.n + i) * c.k], xr);
            const auto plain = y;
            if (has(BIAS))
                for (int i = 0; i < c.n; ++i) y[i] += bias[i];
            if (has(SWIGLU))
                for (int i = 0; i < hidden; ++i) y[i] = y[i] / (1 + std::exp(-y[i])) * y[hidden + i];
            y.resize(hidden);
            for (int i = 0; i < last; ++i) z[i] = has(DOWN) ? dot(&w2[size_t(i) * hidden], y) : y[i];
            y.resize(c.n);
            for (int i = 0; i < last; ++i) {
                const size_t at = (size_t(b) * c.rows + r) * last + i;
                double e        = z[i];
                if (has(RESIDUAL)) e = skip[size_t(r) * last + i] + e * scale[i];
                if (has(SHARED)) e += plain[i];
                num += (got[at] - e) * (got[at] - e);
                den += e * e;
                // An in-place bias replaces the product.
                if (has(OUTPUT)) {
                    const double p = has(INPLACE) ? e : plain[i];
                    num += (product[at] - p) * (product[at] - p);
                    den += p * p;
                }
            }
        }
    }
    uint64_t hash = 14695981039346656037ull;
    for (const auto* v : {&got, &product})
        for (float f : *v) {
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ull;
        }
    const double error = ok && !timing ? std::sqrt(num / den) : 0;
    ok                 = ok && (has(HUGE_VALUES) || timing || (!bad && error < 1e-2)) && (!cm1 || ours == c.ours);
    std::printf("RESULT %s k=%d n=%d rows=%d ours=%d", c.name, c.k, c.n, c.rows, int(ours));
    if (timing) std::printf(" ms=%.3f", ms);
    else std::printf(" error=%.3e nonfinite=%zu hash=%016llx", error, bad, (unsigned long long)hash);
    std::printf(" %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_backend_buffer_free(buffer);
    ggml_free(in);
    ggml_free(ctx);
    return ok;
}

static const Case cases[] = {
    {"plain", 1024, 2048, 1024, 0, true},
    {"one-panel", 32, 2048, 1024, 0, true},
    {"three-panels", 96, 2048, 1024, 0, true},
    {"k64", 64, 2048, 1024, 0, true},
    {"odd-groups", 1056, 1920, 1153, 0, true},
    {"partial-tile", 1024, 2048, 1151, 0, true},
    {"one-column-tile", 512, 128, 16384, 0, true},
    {"wide", 4096, 4096, 1030, 0, true},
    {"huge-values", 1024, 2048, 1024, HUGE_VALUES, true},
    {"bias", 1024, 2048, 1030, BIAS, true},
    {"bias-inplace", 1024, 2048, 1030, BIAS | INPLACE, true},
    {"bias-inplace-output", 1024, 2048, 1030, BIAS | INPLACE | OUTPUT, true},
    {"bias-output", 1024, 2048, 1030, BIAS | OUTPUT, true},
    {"bias-shared", 1024, 2048, 1030, BIAS | SHARED, true},
    {"residual", 1024, 2048, 1030, BIAS | RESIDUAL, true},
    {"swiglu", 1024, 4096, 1030, SWIGLU, true},
    {"bias-swiglu", 1024, 4096, 1030, BIAS | SWIGLU, true},
    {"swiglu-down", 1024, 4096, 2050, SWIGLU | DOWN, true},
    {"bias-swiglu-down", 1056, 4352, 2050, BIAS | SWIGLU | DOWN, true},
    {"swiglu-down-residual", 1024, 4096, 2050, SWIGLU | DOWN | RESIDUAL, true},
    {"rms", 1024, 2048, 1030, RMS, true},
    {"rms-swiglu-down", 1536, 4096, 2050, RMS | SWIGLU | DOWN, true},
    {"rms-short", 256, 2048, 1030, RMS, true},
    {"rms-long", 6176, 2048, 1030, RMS, true},
    {"few-tiles", 1024, 1024, 1024, 0, false},
    {"narrow", 1024, 100, 16384, 0, false},
    {"n-2112", 1024, 2112, 1024, 0, false},
    {"k-1040", 1040, 2048, 1024, 0, false},
    {"k-1000", 1000, 2048, 1024, BIAS, false},
    {"batch", 512, 2048, 1024, BATCH, false},
    {"broadcast", 512, 2048, 1024, BROADCAST, false},
    {"transposed", 1024, 2048, 1024, TRANSPOSED, false},
    {"strided", 1024, 2048, 1024, STRIDED, false},
    {"half-input", 1024, 2048, 1024, HALF_X, false},
    {"acc-f32", 1024, 2048, 1024, ACC32, false},
    {"src-f32", 1024, 2048, 1024, SRC32, false},
};

int main(int argc, char** argv) {
    const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    bool cm1          = false;
    sd_set_log_callback([](sd_log_level_t, const char* text, void* used) {
        std::fputs(text, stdout);
        *static_cast<bool*>(used) |= std::strstr(text, "CM1 FP16 matrix multiply") != nullptr;
    }, &cm1);
    ggml_backend_load_all();
    bool ok = true, found = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("Vulkan", 0) != 0) continue;
        std::printf("device %s\n", ggml_backend_dev_description(dev));
        auto gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) continue;
        cm1 = false;
        sd_ggml_register_extensions(gpu);
        const bool counts = cm1, before = ok;
        found |= counts;
        std::printf("RESULT cm1=%d decoder-flash-attention=%d\n", int(counts), int(sd_ggml_vulkan_has_amd_kernels(gpu)));
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "test.refused";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 150;
        desc.supports             = count_refused;
        desc.execute              = never;
        if (!ggml_ext_register_kernel(dev, &desc)) return 1;
        for (const auto& c : cases) ok &= run(gpu, c, counts, timing);
        if (!counts) {
            std::printf("RESULT device uses ggml's kernel, not counted\n");
            ok = before;
        }
        ggml_backend_free(gpu);
    }
    std::printf("RESULT all %s\n", !found ? "no device uses the CM1 kernel" : ok ? "PASS" : "FAIL");
    return !found ? 3 : ok ? 0 : 1;
}
