#ifndef __MODEL_MANAGER_H__
#define __MODEL_MANAGER_H__

#include <atomic>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/device_release_credit.h"
#include "core/file_read_queue.h"
#include "core/lockable_memory.h"
#include "device_residency_manager.h"
#include "model_component.h"
#include "model_loader.h"

class ModelManager : public DeviceResidencyManager {
public:
    enum class ResidencyMode {
        Disk,
        ParamBackend,
    };

    struct LoraSpec {
        std::string path;
        float multiplier   = 1.0f;
        bool is_high_noise = false;
        std::string tensor_name_prefix_filter;
        bool required               = false;
        ModelLoader::FileId file_id = 0;
        uint64_t file_revision      = 0;
    };

private:
    static constexpr size_t MAX_RESIDENCY_BLOCK_BYTES = 1024ULL * 1024ULL * 1024ULL;

    struct TensorState {
        std::string name;
        ggml_tensor* tensor      = nullptr;
        ModelComponent component = ModelComponent::Count;
        std::vector<TensorStorage> sources;
        ModelLoader::FileId source_file = 0;
        SDVersion source_version        = VERSION_COUNT;

        ResidencyMode residency_mode                 = ResidencyMode::ParamBackend;
        ggml_backend_t compute_backend               = nullptr;
        ggml_backend_t params_backend                = nullptr;
        ggml_backend_buffer_type_t split_buffer_type = nullptr;
        bool params_follow_compute_backend           = false;
        bool metadata_validated                      = false;
        enum ggml_op usage_op                        = GGML_OP_NONE;
        bool matmul_only                             = false;  // tagged by its block: may be CPU-repacked

        int pin_count = 0;

        bool loaded_to_params_backend  = false;
        bool staged_to_compute_backend = false;
        uint64_t applied_lora_epoch    = UINT64_MAX;
        uint64_t last_use_epoch        = 0;
    };

    struct ParamsStorageBlock {
        ggml_backend_buffer_t buffer = nullptr;
        // The memory of buffer when it is locked for the card after the read.
        std::unique_ptr<SDLockableMemory> lockable_memory;
        std::vector<MmapTensorStore> mmap_tensor_stores;
        std::vector<TensorState*> states;
    };

    struct ComputeStagingBlock {
        ggml_backend_t compute_backend = nullptr;
        ggml_backend_buffer_t buffer   = nullptr;
        ggml_context* staging_ctx      = nullptr;
        std::vector<std::pair<TensorState*, ggml_tensor*>> staged_tensors;
    };

    struct PrefetchBlock {
        std::vector<TensorState*> states;
        ggml_backend_t compute_backend  = nullptr;
        ggml_backend_t transfer_backend = nullptr;
        ggml_backend_event_t event      = nullptr;
        bool submitted                  = false;
        std::vector<std::unique_ptr<ComputeStagingBlock>> staging_blocks;
    };

    struct FileReadJob {
        std::vector<TensorState*> states;
        std::vector<ParamsStorageBlock*> storage_blocks;
        size_t bytes = 0;
        std::atomic<bool> lock_failed{false};
        sd::weights::FileReadQueue::Ticket ticket;
    };

    struct RuntimeResidency {
        ggml_backend_t compute_backend = nullptr;
        size_t resident_bytes          = 0;
    };

    struct ResolvedTensorStates {
        std::vector<ggml_tensor*> tensors;
        std::vector<TensorState*> states;
    };

    ModelLoader model_loader_;
    // Auxiliary models retain their own catalogs and conversion settings.
    std::map<ModelLoader::FileId, ModelLoader> model_sources_;
    std::vector<std::unique_ptr<TensorState>> tensor_states_;
    std::map<const ggml_tensor*, TensorState*> tensor_states_by_tensor_;
    mutable std::list<ResolvedTensorStates> resolved_tensor_states_;
    mutable std::map<std::pair<uintptr_t, ggml_backend_dev_t>, std::pair<size_t, size_t>> device_query_cache_;
    mutable std::map<ggml_backend_dev_t, sd::DeviceReleaseCredit> release_credits_;
    mutable bool logged_release_credit_ = false;
    std::vector<std::unique_ptr<ParamsStorageBlock>> params_storage_blocks_;
    std::vector<std::unique_ptr<ComputeStagingBlock>> compute_staging_blocks_;
    std::map<ggml_backend_t, ggml_backend_buffer_type_t> split_buffer_types_;
    std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_backend_t, size_t>>> split_buffer_devices_;
    std::map<uintptr_t, std::unique_ptr<PrefetchBlock>> prefetch_blocks_;
    std::map<ggml_backend_t, ggml_backend_t> prefetch_backends_;
    // Declared before the queue so the worker stops (and lets go of the loader) before these go away.
    std::recursive_mutex file_read_mutex_;
    std::list<std::unique_ptr<FileReadJob>> file_read_jobs_;
    std::unordered_map<const TensorState*, FileReadJob*> file_read_states_;
    std::unique_ptr<sd::weights::FileReadQueue> file_read_queue_;
    std::map<std::pair<uintptr_t, ggml_backend_t>, RuntimeResidency> runtime_residencies_;
    std::unordered_set<uintptr_t> runtime_owners_;
    bool warned_split_lora_skip_   = false;
    bool warned_params_not_locked_ = false;
    std::set<std::string> common_ignore_tensors_;
    std::vector<LoraSpec> loras_;
    std::set<ModelLoader::FileId> lora_sources_;
    bool applying_loras_             = false;
    SDVersion lora_version_          = VERSION_COUNT;
    uint64_t current_lora_epoch_     = 0;
    uint64_t residency_epoch_        = 0;
    int n_threads_                   = 0;
    bool enable_mmap_                = false;
    bool writable_mmap_              = false;
    bool cpu_repack_allowed_         = true;
    bool q8_0_bf16_                  = true;
    bool segmented_compute_disabled_ = false;
    bool prefetch_disabled_          = false;

    void finish_compute_backend_usage(const std::vector<TensorState*>& states);
    void release_all();
    void invalidate_sources(const std::unordered_set<TensorState*>& states);

    ggml_backend_t prefetch_backend_for(ggml_backend_t compute_backend);
    bool populate_prefetch_block(PrefetchBlock& block);
    void synchronize_prefetch_block(PrefetchBlock& block);
    void free_prefetch_block(PrefetchBlock& block);
    void clear_all_prefetched_params();
    void release_prefetch();
    // Waits for queued reads of these states (all if null), or drops the unstarted ones if cancel. Weights not read
    // reload on use; their blocks are freed if free_failed.
    bool finish_file_reads(const std::vector<TensorState*>* states = nullptr, bool free_failed = true, bool cancel = false);

    bool resolve_required_tensor_states(const std::vector<ggml_tensor*>& tensors,
                                        std::vector<TensorState*>& required_states,
                                        ggml_backend_t compute_backend = nullptr) const;
    bool should_ignore(const TensorState& state) const;
    const ModelLoader& source_loader(ModelLoader::FileId file) const;
    bool is_optional_missing_tensor(const std::string& name) const;
    bool validate_tensor(const TensorState& state) const;

    bool load_tensors_to_params_backend(const std::vector<TensorState*>& states);
    bool apply_loras_to_params(const std::vector<TensorState*>& states);
    bool mmap_params(const std::vector<TensorState*>& states,
                     std::vector<ParamsStorageBlock*>& created_storage_blocks);
    static std::vector<TensorStorage> find_tensor_sources(const TensorState& state, const String2TensorStorage& sources);
    bool load_tensor_parts(TensorState& state);
    bool can_mmap_storage(const TensorState& state) const;
    bool cpu_repack_eligible(const TensorState& state) const;
    void sync_cpu_repack_tag(TensorState& state) const;
    bool alloc_params_buffers(const std::vector<TensorState*>& states,
                              std::vector<ParamsStorageBlock*>& created_storage_blocks);
    bool load_tensors(const std::vector<TensorState*>& states, bool mark_loaded = true);
    bool stage_tensors_to_compute_backend(const std::vector<TensorState*>& states);
    size_t compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                      bool missing_only) const;
    size_t compute_backend_resident_bytes(ggml_backend_t compute_backend) const;
    using CapacityCheck = DeviceMemoryCapacity;
    CapacityCheck check_capacity(const DeviceMemoryRequest& request,
                                 const std::vector<TensorState*>& states,
                                 bool log_details = false) const;

    ggml_backend_buffer_type_t params_buffer_type_for(const TensorState& state) const;
    ggml_backend_buffer_type_t split_buffer_type_for(const TensorState& state) const;
    void release_compute_staging_blocks(bool force                                            = false,
                                        const std::unordered_set<TensorState*>* target_states = nullptr);
    void release_params_storage_blocks(bool force                                            = false,
                                       const std::unordered_set<TensorState*>* target_states = nullptr);
    void free_compute_staging_block(ComputeStagingBlock& block);
    static bool lock_params_storage_blocks(const std::vector<ParamsStorageBlock*>& blocks);
    void warn_params_not_locked();
    void free_params_storage_block(ParamsStorageBlock& block);
    void erase_params_storage_block(ParamsStorageBlock* block);
    void reset_lora_applied_params();
    bool unregister_tensor_states(const std::unordered_set<TensorState*>& states, size_t* size);
    size_t other_runtime_resident_bytes(uintptr_t owner_id,
                                        ggml_backend_t compute_backend) const;
    sd::DeviceReleaseCredit& release_credit(ggml_backend_dev_t device) const;
    void note_device_release(ggml_backend_dev_t device, size_t bytes) const;
    void note_device_release(ggml_backend_buffer_t buffer) const;
    size_t credited_free_bytes(ggml_backend_t backend, size_t free_bytes, size_t total_bytes, bool fresh) const;
    bool try_device_allocation(ggml_backend_t backend, size_t bytes) const;

public:
    ~ModelManager() override;

    const ModelLoader& loader() const { return model_loader_; }

    bool set_loader(ModelLoader loader);
    bool add_file(const std::string& path, const std::string& prefix = "", ModelLoader::FileId* id = nullptr, bool force = false);
    bool del_file(ModelLoader::FileId id);
    bool refresh_files();
    ModelLoader::FileId register_model_source(ModelLoader loader);
    bool unregister_model_source(ModelLoader::FileId file);
    ModelLoader::FileVersions source_versions(const std::set<ModelComponent>& components, const ModelLoader& loader) const;
    size_t registered_params_size(const std::set<ModelComponent>& components) const;
    // Weights of these components that their next use would load into host RAM.
    size_t pending_host_params_bytes(const std::set<ModelComponent>& components) const;
    // Frees idle CPU-resident weights of these components; they reload from their files on next use.
    size_t release_host_params(const std::set<ModelComponent>& components);
    // While set, a CPU graph whose weights to load plus measured compute buffer would not fit in
    // available host RAM first releases these components (release_host_params). Empty clears it.
    void set_host_release_on_pressure(const std::set<ModelComponent>& components, const char* phase);

    void prepare_file_io() {
        std::lock_guard<std::recursive_mutex> lock(file_read_mutex_);
        model_loader_.process_model_files(enable_mmap_, writable_mmap_);
    }
    bool load_float_tensor(const std::string& name, std::vector<float>& data) {
        std::lock_guard<std::recursive_mutex> lock(file_read_mutex_);
        return model_loader_.load_float_tensor(name, data, n_threads_, enable_mmap_);
    }

    void set_n_threads(int n_threads) {
        std::lock_guard<std::recursive_mutex> lock(file_read_mutex_);
        n_threads_ = n_threads;
        model_loader_.set_n_threads(n_threads);
    }
    void set_segmented_compute_disabled(bool disabled) {
        segmented_compute_disabled_ = disabled;
    }
    void set_prefetch_disabled(bool disabled) { prefetch_disabled_ = disabled; }
    void set_enable_mmap(bool enable_mmap);
    void set_writable_mmap(bool writable_mmap) { writable_mmap_ = writable_mmap; }
    // Per context: an 'immediately' LoRA merge rewrites weights in place, which a repacked CPU weight cannot take.
    void set_cpu_repack_allowed(bool allowed);
    void set_q8_0_bf16(bool enabled);
    void set_common_ignore_tensors(std::set<std::string> ignore_tensors);
    bool prepare_lora_sources(std::vector<LoraSpec>& loras);
    bool set_loras(std::vector<LoraSpec> loras, SDVersion version);
    void set_split_buffer_type(ggml_backend_t compute_backend, ggml_backend_buffer_type_t split_buft, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits);

    static bool tensor_shape_supports_split_buffer(const ggml_tensor* tensor);

    std::set<std::string> tensor_names() const;

    bool register_param_tensors(ModelComponent component,
                                std::map<std::string, ggml_tensor*> tensors,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size                         = nullptr,
                                bool allow_split_buffer                                = false,
                                bool params_follow_compute_backend                     = false,
                                const std::map<ggml_tensor*, enum ggml_op>* tensor_ops = nullptr,
                                ModelLoader::FileId source_file                        = 0,
                                SDVersion source_version                               = VERSION_COUNT);

    ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const override;
    bool unregister_param_tensors(const std::vector<ggml_tensor*>& tensors);

    bool unregister_param_tensors(ModelComponent component,
                                  size_t* registered_tensor_size = nullptr);

    template <typename Runner>
    bool register_runner_params(ModelComponent component,
                                Runner& runner,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size = nullptr) {
        std::map<std::string, ggml_tensor*> tensors;
        runner.get_param_tensors(tensors);
        return register_param_tensors(component,
                                      std::move(tensors),
                                      residency_mode,
                                      compute_backend,
                                      params_backend,
                                      registered_tensor_size);
    }

    template <typename Runner>
    bool register_runner_params(ModelComponent component,
                                Runner& runner,
                                const std::string& prefix,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size = nullptr) {
        std::map<std::string, ggml_tensor*> tensors;
        runner.get_param_tensors(tensors, prefix);
        return register_param_tensors(component,
                                      std::move(tensors),
                                      residency_mode,
                                      compute_backend,
                                      params_backend,
                                      registered_tensor_size);
    }

    bool validate_registered_tensors();
    bool validate_param_tensors(const std::vector<ggml_tensor*>& tensors);
    bool load_all_params_eagerly();

    bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                ggml_backend_t compute_backend) override;
    bool prepare_params(const std::vector<ggml_tensor*>& tensors) override;
    void register_runtime_owner(uintptr_t owner_id) override;
    void remove_runtime_owner(uintptr_t owner_id) override;
    bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                       const std::vector<ggml_tensor*>& required_params) const override;
    bool segmented_compute_enabled() const override { return !segmented_compute_disabled_; }
    bool prefetch_enabled() const override { return !prefetch_disabled_; }
    void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override;
    void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override;
    WeightResidencyInfo inspect_compute_backend_params(
        const std::vector<ggml_tensor*>& tensors) const override;
    void update_runtime_residency(uintptr_t owner_id,
                                  ggml_backend_t compute_backend,
                                  size_t resident_bytes) override;
    bool ensure_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params) override;
    DeviceMemoryCapacity inspect_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& params,
        bool log_details = false) const override;
    std::vector<WeightResidencyBlock> evictable_compute_backend_blocks(
        ggml_backend_t backend,
        const std::vector<ggml_tensor*>& protected_params) const override;
    bool evict_compute_backend_block(const WeightResidencyBlock& block) override;
    bool release_credit_holds(ggml_backend_t backend, const DeviceMemoryCapacity& capacity) const override;
    bool probe_device_allocation(ggml_backend_t backend, size_t bytes) const override;
    WeightPrefetchResult prefetch_params(
        uintptr_t owner_id,
        const std::vector<ggml_tensor*>& tensors) override;
    WeightReadResult schedule_param_reads(const std::vector<ggml_tensor*>& tensors,
                                          size_t* scheduled_bytes = nullptr) override;
    void cancel_param_reads() override;
    WeightPrefetchResult prepare_prefetch_params(
        uintptr_t owner_id,
        const std::vector<ggml_tensor*>& tensors) override;
    void submit_prefetched_params(uintptr_t owner_id) override;
    bool activate_prefetched_params(uintptr_t owner_id,
                                    const std::vector<ggml_tensor*>& tensors) override;
    void clear_prefetched_params(uintptr_t owner_id) override;
    void prepare_host_compute(size_t compute_bytes, const std::vector<ggml_tensor*>& required_params) override;

private:
    std::set<ModelComponent> host_release_on_pressure_;
    const char* host_release_phase_ = nullptr;
};

#endif  // __MODEL_MANAGER_H__
