#ifndef __DEVICE_RESIDENCY_MANAGER_H__
#define __DEVICE_RESIDENCY_MANAGER_H__

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "ggml-backend.h"

struct ggml_tensor;

namespace sd {
    class ExecutionEngine;
}

enum class WeightPrefetchResult {
    Scheduled,
    AlreadyResident,
    Unsupported,
    Failed,
};

enum class WeightReadResult {
    Scheduled,  // host reads queued on the file read thread
    Nothing,    // nothing to read: resident, already queued, or not eligible
    Full,       // the read-ahead window is full; try again after the next segment
};

struct WeightResidencyInfo {
    bool async_prefetch_supported = false;
    size_t missing_bytes          = 0;
};

struct DeviceMemoryRequest {
    ggml_backend_t compute_backend  = nullptr;
    uintptr_t owner_id              = 0;
    size_t pending_allocation_bytes = 0;
    size_t runtime_resident_bytes   = 0;
    size_t max_backend_bytes        = 0;
    // Repeated identical compute: a check that allocates nothing may reuse this owner's last free-memory reading.
    bool reuse_device_query = false;

    // Runtime buffers only; the manager accounts for weights separately.
    size_t runtime_peak_bytes() const {
        return pending_allocation_bytes > SIZE_MAX - runtime_resident_bytes
                   ? SIZE_MAX
                   : runtime_resident_bytes + pending_allocation_bytes;
    }
};

struct DeviceMemoryCapacity {
    size_t required_device_bytes  = 0;
    size_t required_budget_bytes  = 0;
    size_t available_device_bytes = SIZE_MAX;
    size_t available_budget_bytes = SIZE_MAX;
    bool requires_reclamation     = false;
    bool valid                    = true;
    bool wrapped_device_report    = false;
    // Split buffers are charged on every participant; a release credit there is not verifiable per device.
    bool split_placement        = false;
    size_t release_credit_bytes = 0;  // part of available_device_bytes released, not yet reported as free

    bool fits(bool after_reclamation = false) const {
        return valid && !requires_reclamation &&
               (after_reclamation || !wrapped_device_report) &&
               required_device_bytes <= available_device_bytes &&
               required_budget_bytes <= available_budget_bytes;
    }
};

struct WeightResidencyBlock {
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_t backend       = nullptr;
    std::vector<ggml_tensor*> tensors;
    size_t bytes            = 0;
    uint64_t last_use_epoch = 0;
    bool requires_demotion  = false;
};

struct DeviceResidencyManager {
private:
    std::shared_ptr<sd::ExecutionEngine> execution_engine_;

public:
    virtual ~DeviceResidencyManager() = default;

    std::shared_ptr<sd::ExecutionEngine> execution_engine();

    virtual bool segmented_compute_enabled() const          = 0;
    virtual bool prefetch_enabled() const                   = 0;
    virtual void register_runtime_owner(uintptr_t owner_id) = 0;
    virtual void remove_runtime_owner(uintptr_t owner_id)   = 0;
    // Capacity requests select their backend's weights; protection spans all backends.
    virtual bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                               const std::vector<ggml_tensor*>& required_params) const = 0;
    virtual bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                        ggml_backend_t compute_backend)                                = 0;
    virtual ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const { return nullptr; }
    virtual bool prepare_params(const std::vector<ggml_tensor*>& tensors)                 = 0;
    virtual void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) = 0;
    virtual void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors)   = 0;
    virtual WeightResidencyInfo inspect_compute_backend_params(
        const std::vector<ggml_tensor*>& tensors) const          = 0;
    virtual void update_runtime_residency(uintptr_t owner_id,
                                          ggml_backend_t compute_backend,
                                          size_t resident_bytes) = 0;
    virtual bool ensure_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params) = 0;
    virtual DeviceMemoryCapacity inspect_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& params,
        bool log_details = false) const {
        DeviceMemoryCapacity result;
        result.valid = false;
        return result;
    }
    virtual std::vector<WeightResidencyBlock> evictable_compute_backend_blocks(
        ggml_backend_t backend,
        const std::vector<ggml_tensor*>& protected_params) const { return {}; }
    virtual bool evict_compute_backend_block(const WeightResidencyBlock& block) { return false; }
    // A check that fits only through released-but-unreported memory is confirmed with a real allocation.
    virtual bool release_credit_holds(ggml_backend_t backend, const DeviceMemoryCapacity& capacity) const { return true; }
    // Last resort under a short free-memory reading: a test allocation of the needed size decides.
    virtual bool probe_device_allocation(ggml_backend_t backend, size_t bytes) const { return false; }
    // Called before a CPU graph loads required_params and allocates compute_bytes beyond the reusable workspace.
    virtual void prepare_host_compute(size_t compute_bytes, const std::vector<ggml_tensor*>& required_params) {}
    virtual WeightPrefetchResult prefetch_params(
        uintptr_t owner_id,
        const std::vector<ggml_tensor*>& tensors) = 0;
    virtual WeightPrefetchResult prepare_prefetch_params(
        uintptr_t owner_id,
        const std::vector<ggml_tensor*>& tensors) {
        return prefetch_params(owner_id, tensors);
    }
    virtual void submit_prefetched_params(uintptr_t owner_id) {}
    // Starts reading these weights from their files into host memory in the background, so a later
    // segment finds them loaded. Best effort: an unread weight still loads synchronously on use.
    // scheduled_bytes (optional) receives the bytes queued by this call.
    virtual WeightReadResult schedule_param_reads(const std::vector<ggml_tensor*>& tensors,
                                                  size_t* scheduled_bytes = nullptr) {
        return WeightReadResult::Nothing;
    }
    virtual bool activate_prefetched_params(uintptr_t owner_id,
                                            const std::vector<ggml_tensor*>& tensors) = 0;
    virtual void clear_prefetched_params(uintptr_t owner_id)                          = 0;
};

// Transitional alias for model constructors that have not yet adopted the
// residency-oriented name. It does not introduce a second implementation.
using RunnerWeightManager = DeviceResidencyManager;

#endif  // __DEVICE_RESIDENCY_MANAGER_H__
