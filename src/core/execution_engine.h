#ifndef __SD_CORE_EXECUTION_ENGINE_H__
#define __SD_CORE_EXECUTION_ENGINE_H__

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/compute_workspace.h"
#include "core/ggml_graph_cut.h"
#include "core/runner_cache.h"
#include "core/tensor.hpp"
#include "device_residency_manager.h"

namespace sd {
    struct ComputeTask {
        std::string description;
        ggml_cgraph* graph  = nullptr;
        ggml_tensor* output = nullptr;
        std::vector<ggml_tensor*> weights;
        std::map<ggml_tensor*, const void*> inputs;
        std::vector<std::pair<ggml_tensor*, std::string>> debug_tensors;
        int n_threads  = 1;
        bool no_return = false;
        std::function<bool()> read_outputs;
        bool capacity_failure_recoverable = false;
        // The caller retries with a smaller graph after GGML_STATUS_ALLOC_FAILED (for example without a prefix
        // cache). A layer-split session then fails fast rather than segmenting, as the whole-graph run would.
        bool smaller_graph_fallback = false;
    };

    struct ComputeResult {
        ggml_status status = GGML_STATUS_FAILED;
        Tensor<float> output;
    };

    class ExecutionSession {
        friend class ExecutionEngine;
        friend class GraphExecution;

        ggml_backend_t backend_;
        std::weak_ptr<DeviceResidencyManager> residency_manager_;
        RunnerCache cache_;
        GraphCutTensorCache cut_cache_;
        ComputeWorkspace workspace_;
        std::unordered_set<ggml_tensor*> params_;
        std::vector<ggml_backend_t> extra_backends_;
        size_t max_backend_bytes_ = 0;
        bool reuse_device_query_  = false;
        bool layer_split_enabled_ = false;
        std::vector<size_t> backend_limits_;
        ggml_graph_cut::PlanCache plan_cache_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> weight_assignments_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> node_assignments_;
        std::vector<ggml_backend_t> segment_backends_;
        bool primary_notice_logged_ = false;
        std::map<ggml_backend_t, size_t> logged_compute_bytes_;
        size_t logged_segment_count_ = 0;
        bool started_                = false;
        bool executing_              = false;

        size_t resident_bytes(ggml_backend_t backend) const;
        size_t backend_limit(ggml_backend_t backend) const;
        uintptr_t owner_id() const { return reinterpret_cast<uintptr_t>(this); }

    public:
        ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        ExecutionSession(const ExecutionSession&)            = delete;
        ExecutionSession& operator=(const ExecutionSession&) = delete;

        RunnerCache& cache() { return cache_; }
        bool started() const { return started_; }
        // Segmented graph execution needs one device backend and a manager that allows it.
        bool can_segment_graph() const {
            auto manager = residency_manager_.lock();
            return manager != nullptr && manager->segmented_compute_enabled() && extra_backends_.empty();
        }
        size_t max_backend_bytes() const { return max_backend_bytes_; }
        size_t compute_bytes() const { return workspace_.bytes(backend_); }
        void clear_plan_cache() { plan_cache_.graph_cut_plans.clear(); }
        void set_max_backend_bytes(size_t bytes) { max_backend_bytes_ = bytes; }
        void set_reuse_device_query(bool enabled) { reuse_device_query_ = enabled; }
        void set_layer_split_enabled(bool enabled);
        void set_backend_limits(const std::vector<size_t>& limits);
        void set_runtime_backends(const std::vector<ggml_backend_t>& backends);
    };

    class ExecutionEngine {
        friend class GraphExecution;

        std::map<uintptr_t, std::unique_ptr<ExecutionSession>> sessions_;
        DeviceResidencyManager* manager_;
        bool warned_probe_allocation_ = false;
        std::map<ggml_backend_dev_t, size_t> buffer_cache_budgets_;

        void sync_residency(ExecutionSession& session);
        void update_buffer_cache_budget(ggml_backend_t backend);

    public:
        explicit ExecutionEngine(DeviceResidencyManager* manager = nullptr)
            : manager_(manager) {}
        ~ExecutionEngine();
        ExecutionSession& create_session(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        void release_session(ExecutionSession& session);
        bool start(ExecutionSession& session);
        void end(ExecutionSession& session);
        void clear_cache(ExecutionSession& session);
        // Empty cache tensors that graphs update in place, all of them or none.
        bool reserve_cache(ExecutionSession& session, const std::vector<std::pair<std::string, ggml_tensor*>>& tensors);
        void discard_graph(ExecutionSession& session);
        bool ensure_capacity(DeviceResidencyManager& manager,
                             const DeviceMemoryRequest& request,
                             const std::vector<ggml_tensor*>& required_params,
                             const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                             const std::vector<ggml_tensor*>& protected_params);
        // Graphs, input data and output callbacks remain borrowed until execute returns.
        ComputeResult execute(ExecutionSession& session, const ComputeTask& task);
    };
}

#endif  // __SD_CORE_EXECUTION_ENGINE_H__
