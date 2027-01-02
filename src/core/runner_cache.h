#ifndef __SD_CORE_RUNNER_CACHE_H__
#define __SD_CORE_RUNNER_CACHE_H__

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>

#include "ggml-backend.h"

namespace sd::ggml_graph_cut {
    struct Segment;
}

namespace sd {
    struct CachedTensor {
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor* tensor          = nullptr;
        ~CachedTensor();
        static std::unique_ptr<CachedTensor> allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source);
        static std::unique_ptr<CachedTensor> copy(ggml_backend_t backend,
                                                  const std::string& name,
                                                  ggml_tensor* source,
                                                  ggml_status& status);
    };
    using CachedTensors = std::map<std::string, std::unique_ptr<CachedTensor>>;

    class RunnerCache {
        ggml_backend_t backend_;
        CachedTensors committed_;
        CachedTensors pending_;
        std::map<std::string, ggml_tensor*> outputs_;

    public:
        explicit RunnerCache(ggml_backend_t backend)
            : backend_(backend) {}
        RunnerCache(const RunnerCache&)            = delete;
        RunnerCache& operator=(const RunnerCache&) = delete;

        ggml_tensor* get(const std::string& name) const;
        // Empty memory (all zeros) under this name for graphs to write into. like: type and shape.
        bool reserve(const std::string& name, ggml_tensor* like);
        void stage(const std::string& name, ggml_tensor* tensor);
        const std::map<std::string, ggml_tensor*>& outputs() const { return outputs_; }
        size_t pending_bytes(ggml_cgraph* graph) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        bool empty() const { return committed_.empty(); }
        ggml_status capture(ggml_cgraph* graph);
        void graph_end(bool success);
        void clear();
    };

    class GraphCutTensorCache {
    public:
        // Backend that produces a cut tensor (layer split runs segments on several devices). A cut is kept on
        // the device that produced it; a consumer on another device reads it through the scheduler's input copy.
        using Placement = std::function<ggml_backend_t(const ggml_tensor*)>;

    private:
        ggml_backend_t backend_;
        CachedTensors tensors_;
        Placement placement_;

        ggml_backend_t target_backend(const ggml_tensor* tensor) const;

    public:

        explicit GraphCutTensorCache(ggml_backend_t backend)
            : backend_(backend) {}
        // Empty or null-returning placement = the session's backend.
        void set_placement(Placement placement) { placement_ = std::move(placement); }
        ggml_tensor* get(const std::string& name) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        size_t estimate_output_bytes(ggml_cgraph* graph,
                                     const ggml_graph_cut::Segment& segment) const;
        static bool can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor);
        bool bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs);
        ggml_status capture(ggml_cgraph* graph, const ggml_graph_cut::Segment& segment, const char* log_desc);
        void prune(const std::unordered_set<std::string>& keep_names);
        void clear() { tensors_.clear(); }
    };
}

#endif  // __SD_CORE_RUNNER_CACHE_H__
