#ifndef __SD_CORE_GGML_EXTEND_BACKEND_H__
#define __SD_CORE_GGML_EXTEND_BACKEND_H__

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "stable-diffusion.h"

enum class SDBackendModule {
    DIFFUSION,
    TE,
    CLIP_VISION,
    VAE,
    CONTROL_NET,
    PHOTOMAKER,
    UPSCALER,
    DETECTOR,
    AUDIO_ENCODER,
};

struct SDBackendAssignment {
    std::string default_name;
    std::unordered_map<SDBackendModule, std::string> module_names;

    bool empty() const;
    std::string get(SDBackendModule module) const;
    void set_default(const std::string& name);
    void set_module(SDBackendModule module, const std::string& name);
};

struct SDBackendHandleDeleter {
    void operator()(ggml_backend_t backend) const;
};

using SDBackendHandle = std::unique_ptr<struct ggml_backend, SDBackendHandleDeleter>;

enum class SDSplitMode {
    LAYER,
    ROW,
};

class SDBackendManager {
private:
    SDBackendAssignment runtime_assignment_;
    SDBackendAssignment params_assignment_;
    SDBackendAssignment split_mode_assignment_;
    std::unordered_map<std::string, SDBackendHandle> backends_;

public:
    SDBackendManager() = default;
    ~SDBackendManager();

    SDBackendManager(const SDBackendManager&)            = delete;
    SDBackendManager& operator=(const SDBackendManager&) = delete;

    bool init(const char* backend_spec,
              const char* params_backend_spec,
              const char* split_mode_spec,
              std::string* error);
    void reset();

    ggml_backend_t runtime_backend(SDBackendModule module);
    ggml_backend_t params_backend(SDBackendModule module);

    std::vector<ggml_backend_t> runtime_backends(SDBackendModule module);

    SDSplitMode split_mode(SDBackendModule module) const;
    ggml_backend_buffer_type_t split_buffer_type(ggml_backend_t backend,
                                                 const std::vector<float>& tensor_split);

    bool runtime_backend_is_cpu(SDBackendModule module);
    bool params_backend_is_cpu(SDBackendModule module);
    bool params_backend_is_disk(SDBackendModule module) const;
    bool params_backend_follows_runtime(SDBackendModule module) const;
    bool runtime_backend_supports_host_buffer(SDBackendModule module);

private:
    bool validate(std::string* error) const;
    ggml_backend_t init_cached_backend(const std::string& name);
};

bool sd_backend_is(ggml_backend_t backend, const std::string& name);
bool sd_backend_is_cpu(ggml_backend_t backend);
bool sd_backend_is_amd_vulkan(ggml_backend_dev_t device);
// Mesa's driver; AMD's own driver (Windows) does not name itself in the device description.
bool sd_backend_is_radv(ggml_backend_dev_t device);

// CPU weight repacking into ggml extra buffers (MUL_MAT-only, so only weights tagged matmul-only). SD_CPU_REPACK=0 disables.
bool sd_cpu_weight_repack_enabled();
void sd_tag_matmul_only_weight(ggml_tensor* weight);
void sd_untag_matmul_only_weight(ggml_tensor* weight);
bool sd_is_matmul_only_weight(const ggml_tensor* weight);
// Unallocated weight: answers whether repacking is enabled.
bool sd_weight_may_be_cpu_repacked(const ggml_tensor* weight);
ggml_backend_buffer_type_t sd_cpu_repack_buffer_type_for(ggml_backend_dev_t cpu_dev, const ggml_tensor* weight);
bool sd_backend_supports_cuda_mma(ggml_backend_t backend);
bool sd_backend_supports_hip_mma(ggml_backend_t backend);
bool sd_backend_supports_conv_implicit_gemm(ggml_backend_t backend, bool conv3d);
ggml_backend_buffer_t sd_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device,
                                                          void* ptr,
                                                          size_t size,
                                                          size_t max_tensor_size);
ggml_backend_t sd_backend_cpu_init();
ggml_backend_t sd_backend_blas_init();
bool sd_backend_set_n_threads_any(ggml_backend_t backend, int n_threads);
bool sd_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads);
void sd_backend_set_buffer_cache_enabled(ggml_backend_t backend, bool enabled);
void sd_backend_clear_buffer_cache(ggml_backend_t backend);
// Returns false (no-op) on backends without a budgeted buffer cache.
bool sd_backend_set_buffer_cache_budget(ggml_backend_t backend, size_t bytes);
// Device memory the graph's kernels need outside its compute buffer and do not hold yet; 0 where nobody can tell.
// held: sd_backend_graph_pool_size of the graphs that ran, for a CUDA backend that does not count its pool for us.
size_t sd_backend_graph_scratch_size(ggml_backend_t backend, ggml_cgraph* graph, size_t held = 0);
size_t sd_backend_graph_pool_size(ggml_backend_t backend, ggml_cgraph* graph);

ggml_status sd_backend_graph_compute_with_eval_callback(ggml_backend_t backend,
                                                        ggml_cgraph* gf,
                                                        sd_graph_eval_callback_t callback_eval,
                                                        void* callback_eval_user_data);
std::string sd_backend_resolve_name(const std::string& name);
bool sd_parse_backend_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_parse_flash_attention_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_parse_conv_direct_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
const char* sd_backend_module_name(SDBackendModule module);
void ggml_ext_im_set_f32_1d(const struct ggml_tensor* tensor, int i, float value);
bool add_rpc_devices(const std::string& servers);
void ggml_ext_backend_tensor_get_and_sync(ggml_backend_t backend, const ggml_tensor* tensor, void* data, size_t offset, size_t size);
float ggml_ext_backend_tensor_get_f32(ggml_tensor* tensor);
#endif  // __SD_CORE_GGML_EXTEND_BACKEND_H__
