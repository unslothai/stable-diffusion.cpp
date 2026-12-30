#ifndef __SD_CORE_CUDA_ROPE_ROWS_H__
#define __SD_CORE_CUDA_ROPE_ROWS_H__

#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    // Rotary positions over whole contiguous rows, four values per thread, in F32 or multiplied and cast to F16.
    bool rope_rows_supports(const ggml_tensor* rope);
    CUDAError rope_rows_launch(CUDAStream stream, const ggml_tensor* rope, void* output, bool fp16, float scale);
    // A contiguous F32 tensor times `scale` in F16. False if it needs the general loop.
    bool half_rows_supports(const ggml_tensor* src);
    CUDAError half_rows_launch(CUDAStream stream, const ggml_tensor* src, half* output, float scale);
}
#endif
