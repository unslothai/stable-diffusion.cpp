#ifndef __SD_CORE_CUDA_ROPE_ROWS_H__
#define __SD_CORE_CUDA_ROPE_ROWS_H__

#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    bool rope_rows_supports(const ggml_tensor* rope);
    CUDAError rope_rows_launch(CUDAStream stream, const ggml_tensor* rope, void* output, bool fp16, float scale);
    bool half_rows_supports(const ggml_tensor* src);
    CUDAError half_rows_launch(CUDAStream stream, const ggml_tensor* src, half* output, float scale);
}
#endif
