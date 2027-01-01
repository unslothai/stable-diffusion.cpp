// Work memory of the direct CUDA convolutions (ggml-patches/0095) and the free memory the planner keeps for it.
// The same size from core/cuda_conv_scratch.h, for the ggml of llama.cpp. Shapes and numbers only, so no card is needed.
#include "conv-scratch.h"
#include "core/cuda_conv_scratch.h"
#include "device_residency_manager.h"

#include <cstdio>
#include <random>
#include <vector>

static int failures = 0;

static void check(const char * name, bool ok) {
    if (!ok) {
        printf("FAIL %s\n", name);
        ++failures;
    }
}

static constexpr size_t MiB = 1024 * 1024;

static ggml_cuda_conv_plan conv(int64_t px, int64_t k, int64_t ic, int64_t oc, bool blas = false) {
    const int64_t pad = k / 2;
    return ggml_cuda_plan_conv({ px, px, 1, px, px, 1, k, k, 1, 1, 1, 1, pad, pad, 0, 1, 1, 1, ic, oc, 1 }, blas, 40);
}

// A card with idle weight blocks: they are released one by one until the planner accepts, as
// ExecutionEngine::ensure_capacity does. Returns the memory left while the graph runs.
static size_t left_after_planning(size_t free_bytes, std::vector<size_t> idle_blocks, size_t need, size_t margin, bool & fits) {
    for (;;) {
        DeviceMemoryCapacity capacity;
        capacity.available_device_bytes = free_bytes;
        capacity.required_device_bytes  = need + margin;
        fits                            = capacity.fits();
        if (fits || idle_blocks.empty()) {
            return free_bytes > need ? free_bytes - need : 0;
        }
        free_bytes += idle_blocks.back();
        idle_blocks.pop_back();
    }
}

int main() {
    // Last layers of a FLUX VAE decode: 256 channels at full resolution, padded by one pixel, F16.
    check("2048 px", conv(2048, 3, 256, 128).scratch == size_t(2050) * 2050 * 256 * 2);
    check("1536 px", conv(1536, 3, 256, 128).scratch == size_t(1538) * 1538 * 256 * 2);
    // cuBLAS runs a 1x1 convolution without partial sums.
    check("1x1", conv(1024, 1, 256, 128, true).scratch == size_t(1024) * 1024 * 256 * 2 && conv(16, 1, 512, 512, true).split_k == 1);
    // Small maps split the reduction: one F32 partial result per part.
    const auto small = conv(16, 3, 512, 512);
    check("partial sums", small.split_k == 10 && small.scratch == size_t(18) * 18 * 512 * 2 + size_t(16) * 16 * 512 * 10 * 4);
    // Beyond the kernel's 32-bit index the plain kernel runs, without work memory.
    check("too large", !conv(4096, 3, 256, 128).fits && conv(4096, 3, 256, 128).scratch == 0);
    // A video VAE's 3D convolution.
    const auto video = ggml_cuda_plan_conv({ 512, 512, 6, 512, 512, 4, 3, 3, 3, 1, 1, 1, 1, 1, 0, 1, 1, 1, 128, 128, 1 }, false, 40);
    check("3D", video.fits && video.scratch == size_t(514) * 514 * 6 * 128 * 2);

    std::mt19937 rng(7);
    auto pick = [&](std::initializer_list<int64_t> values) { return values.begin()[rng() % values.size()]; };
    int compared = 0, scratch_used = 0;
    for (int i = 0; i < 200000; ++i) {
        const bool is_3d = i % 2;
        const int64_t k = pick({1, 3, 5}), s = pick({1, 1, 2}), pad = pick({0, k / 2}), dil = pick({1, 1, 2});
        const int64_t w = 1 + rng() % pick({16, 128, 1024, 4200}), h = 1 + rng() % pick({16, 128, 1024, 4200}), d = is_3d ? 1 + rng() % 24 : 1;
        const int64_t ic = pick({3, 16, 64, 256, 512, 1024}), oc = pick({3, 16, 128, 512, 2048}), n = pick({1, 1, 1, 2, 6});
        const auto out = [&](int64_t in) { return (in + 2 * pad - dil * (k - 1) - 1) / s + 1; };
        if (std::min({w, h, is_3d ? d : w}) + 2 * pad <= dil * (k - 1)) {
            continue;
        }
        ggml_tensor kernel = {}, input = {}, node = {};
        kernel.type = GGML_TYPE_F16;
        node.src[0] = &kernel;
        node.src[1] = &input;
        auto p      = reinterpret_cast<int32_t *>(node.op_params);
        const int dims = is_3d ? 3 : 2;
        const int64_t in_ne[3] = {w, h, d};
        for (int j = 0; j < dims; ++j) {
            input.ne[j]  = in_ne[j];
            node.ne[j]   = out(in_ne[j]);
            kernel.ne[j] = k;
            p[j] = int32_t(s), p[dims + j] = int32_t(pad), p[2 * dims + j] = int32_t(dil);
        }
        node.op = is_3d ? GGML_OP_CONV_3D : GGML_OP_CONV_2D;
        if (is_3d) {
            p[9] = int32_t(ic), p[10] = int32_t(n), p[11] = int32_t(oc);
        } else {
            input.ne[2] = ic, input.ne[3] = n, kernel.ne[2] = ic, kernel.ne[3] = oc;
        }
        const bool blas = k == 1 && s == 1 && pad == 0;
        const auto plan = ggml_cuda_plan_conv({ w, h, d, node.ne[0], node.ne[1], is_3d ? node.ne[2] : 1, k, k, is_3d ? k : 1, s, s, is_3d ? s : 1,
                                                pad, pad, is_3d ? pad : 0, dil, dil, is_3d ? dil : 1, ic, oc, n }, blas, 192);
        const size_t size = cuda_conv_scratch_size(&node, 192);
        ++compared;
        scratch_used += size != 0;
        if (size != plan.scratch) {
            printf("%lldx%lldx%lld kernel %lld channels %lld to %lld: %zu, not %zu\n", (long long) w, (long long) h, (long long) d, (long long) k,
                   (long long) ic, (long long) oc, size, plan.scratch);
            check("the engine counts as ggml-cuda does", false);
            break;
        }
    }
    printf("%d shapes compared, %d of them with scratch\n", compared, scratch_used);

    const size_t base = 512 * MiB;
    check("margin without scratch", device_safety_margin(base, 0) == base);
    check("margin, small scratch", device_safety_margin(base, 384 * MiB) == base);
    check("margin, large scratch", device_safety_margin(base, 2052 * MiB) == 2180 * MiB);
    check("margin overflow", device_safety_margin(base, SIZE_MAX - 1) == SIZE_MAX);

    // FLUX.3 klein Q4_K_M, first picture 2048x2048 on a 16 GB T4 (14912 MiB, about 150 MiB of it used by the driver):
    // 3022 MiB of idle denoiser weights in three blocks, 11264 MiB decode buffer, 97 MiB VAE weights.
    const size_t scratch = conv(2048, 3, 256, 128).scratch, need = (11264 + 97) * MiB;
    const std::vector<size_t> idle(3, 1007 * MiB);
    bool fits = false;
    check("T4: a fixed 512 MiB margin is accepted but too small",
          left_after_planning((14912 - 150 - 3022) * MiB, idle, need, base, fits) < scratch && fits);
    check("T4: the planned margin leaves room",
          left_after_planning((14912 - 150 - 3022) * MiB, idle, need, device_safety_margin(base, scratch), fits) >= scratch && fits);
    // 12 GB card: nothing to release is enough, so planning fails and the caller decodes in tiles.
    left_after_planning((12282 - 400 - 3022) * MiB, idle, need, device_safety_margin(base, scratch), fits);
    check("12 GB: does not fit", !fits);

    if (failures == 0) {
        printf("test-conv-scratch: ok\n");
    }
    return failures != 0;
}
