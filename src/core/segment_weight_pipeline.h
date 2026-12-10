#ifndef __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__
#define __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

#include "ggml-backend.h"

struct DeviceMemoryRequest;
struct DeviceResidencyManager;
struct ggml_cgraph;
struct ggml_tensor;

namespace sd::ggml_graph_cut {
    struct Plan;
}

namespace sd {
    class SegmentWeightPipeline {
    private:
        std::weak_ptr<DeviceResidencyManager> residency_manager_;
        ggml_backend_t compute_backend_ = nullptr;
        uintptr_t owner_id_             = 0;
        std::vector<std::vector<ggml_tensor*>> segment_params_;
        // Device of each segment under layer split; empty = every segment runs on compute_backend_.
        std::vector<ggml_backend_t> segment_backends_;
        std::vector<ggml_tensor*> queued_params_;
        std::vector<ggml_tensor*> pinned_params_;
        size_t queued_segment_ = SIZE_MAX;
        bool enabled_          = true;
        size_t read_ahead_bytes_    = 0;
        size_t read_ahead_segments_ = 0;

        // Parameter-bearing segments whose file reads may run ahead of the current one.
        static constexpr size_t READ_AHEAD_SEGMENTS = 8;

        size_t next_parameter_segment(size_t segment_index) const;
        void read_ahead(size_t segment_index, DeviceResidencyManager& manager);
        std::vector<std::vector<ggml_tensor*>> preferred_eviction_order() const;
        void disable();
        void activate(size_t segment_index);
        void clear();

    public:
        SegmentWeightPipeline(
            const std::shared_ptr<DeviceResidencyManager>& residency_manager,
            ggml_backend_t compute_backend,
            uintptr_t owner_id,
            ggml_cgraph* graph,
            const ggml_graph_cut::Plan& plan,
            const std::unordered_set<const ggml_tensor*>& params,
            bool enabled                                 = true,
            std::vector<ggml_backend_t> segment_backends = {});
        ~SegmentWeightPipeline();

        const std::vector<ggml_tensor*>& params(size_t index) const { return segment_params_[index]; }
        // Weights this graph run queued for background reads, and for how many segments.
        size_t read_ahead_bytes() const { return read_ahead_bytes_; }
        size_t read_ahead_segments() const { return read_ahead_segments_; }
        bool ensure_segment_capacity(size_t segment_index,
                                     const std::vector<DeviceMemoryRequest>& requests);
        bool segment_start(size_t segment_index, const std::function<bool()>& ensure_capacity);
        void segment_end();
        // Prefetch is best effort; segment_start falls back to synchronous loading. The request for the next
        // segment's device is picked from requests (the first one when no request names that device).
        void enqueue_next(size_t segment_index,
                          const std::vector<DeviceMemoryRequest>& requests);
        void submit_next();
    };
}

#endif  // __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__
