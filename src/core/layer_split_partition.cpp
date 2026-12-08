#include "core/layer_split_partition.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>

#include "core/layer_split_ranges.h"
#include "core/util.h"

namespace sd {

    static bool layer_split_path_segment_starts_at(const std::string& name, size_t pos) {
        return pos == 0 || name[pos - 1] == '.';
    }

    static bool layer_split_has_path_segment(const std::string& name, const char* segment) {
        size_t pos = name.find(segment);
        while (pos != std::string::npos) {
            if (layer_split_path_segment_starts_at(name, pos)) {
                return true;
            }
            pos = name.find(segment, pos + 1);
        }
        return false;
    }

    int layer_split_tensor_block_index(const std::string& name) {
        static const char* unet_block_segments[] = {"input_blocks.", "output_blocks.", "middle_block.",
                                                    "down_blocks.", "up_blocks.", "mid_block."};
        for (const char* segment : unet_block_segments) {
            if (layer_split_has_path_segment(name, segment)) {
                return -1;
            }
        }

        static const char* block_keywords[] = {"transformer_blocks.", "joint_blocks.", "double_blocks.",
                                               "single_blocks.", "blocks.", "block.", "layers."};
        for (const char* keyword : block_keywords) {
            size_t pos = name.find(keyword);
            while (pos != std::string::npos) {
                if (!layer_split_path_segment_starts_at(name, pos)) {
                    pos = name.find(keyword, pos + 1);
                    continue;
                }
                pos += std::strlen(keyword);
                size_t end = pos;
                while (end < name.size() && name[end] >= '0' && name[end] <= '9') {
                    end++;
                }
                if (end > pos && (end == name.size() || name[end] == '.')) {
                    return std::atoi(name.substr(pos, end - pos).c_str());
                }
                break;
            }
        }
        return -1;
    }

    std::string layer_split_backend_device_display_name(ggml_backend_t backend) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const char* name       = dev != nullptr ? ggml_backend_dev_name(dev) : ggml_backend_name(backend);
        return name != nullptr ? name : "unknown";
    }

    static size_t graph_cut_layer_split_backend_vram_limit(const std::vector<size_t>& backend_vram_limits,
                                                           size_t backend_index,
                                                           size_t primary_backend_vram_limit) {
        if (backend_index < backend_vram_limits.size()) {
            return backend_vram_limits[backend_index];
        }
        return backend_index == 0 ? primary_backend_vram_limit : 0;
    }

    // Capacity of a device that reports no free memory and has no VRAM limit.
    static constexpr int64_t graph_cut_layer_split_unknown_capacity = std::numeric_limits<int64_t>::max() / 4;

    static std::vector<int64_t> graph_cut_layer_split_backend_capacities(const std::vector<ggml_backend_t>& backends,
                                                                         const std::vector<size_t>& backend_vram_limits,
                                                                         size_t primary_backend_vram_limit,
                                                                         std::vector<int64_t>* bounds_out = nullptr) {
        std::vector<int64_t> capacities(backends.size(), graph_cut_layer_split_unknown_capacity);
        if (bounds_out != nullptr) {
            bounds_out->assign(backends.size(), -1);
        }
        constexpr int64_t compute_headroom_bytes = 2ll * 1024 * 1024 * 1024;
        for (size_t i = 0; i < backends.size(); i++) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
            size_t free_bytes = 0, total_bytes = 0;
            if (dev != nullptr) {
                ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
            }
            size_t limit_bytes = graph_cut_layer_split_backend_vram_limit(backend_vram_limits,
                                                                          i,
                                                                          primary_backend_vram_limit);
            // The headroom comes off whichever bound applies: an explicit --max-vram budget also has to hold the
            // compute buffers of the segments this device runs, so weights alone may not fill it.
            int64_t bound = -1;
            if (free_bytes > 0) {
                bound = (int64_t)free_bytes;
            }
            if (limit_bytes > 0) {
                bound = bound < 0 ? (int64_t)limit_bytes : std::min<int64_t>(bound, (int64_t)limit_bytes);
            }
            if (bound >= 0) {
                capacities[i] = std::max<int64_t>(bound - compute_headroom_bytes, 0);
            }
            if (bounds_out != nullptr) {
                (*bounds_out)[i] = bound;
            }
        }
        return capacities;
    }

    // Whether filling the devices in order, each up to `fraction` of its capacity, places every
    // segment. Mirrors the placement loop in partition_graph_cut_layer_split().
    static bool graph_cut_layer_split_fits(const std::vector<int64_t>& segment_bytes,
                                           const std::vector<int64_t>& capacities,
                                           double fraction) {
        size_t backend = 0;
        int64_t used   = 0;
        for (int64_t bytes : segment_bytes) {
            while (backend + 1 < capacities.size() && bytes > 0 &&
                   used + bytes > (int64_t)((double)capacities[backend] * fraction)) {
                backend++;
                used = 0;
            }
            if (bytes > 0 && used + bytes > (int64_t)((double)capacities[backend] * fraction)) {
                return false;
            }
            used += bytes;
        }
        return true;
    }

    // Fill limits that size the contiguous ranges in proportion to the device capacities: the same
    // fraction of every capacity, as small as possible while all segments still fit. Filling the
    // first device up to its capacity would leave only the fixed headroom for compute, which is too
    // small for large video graphs. A fraction of 1 is plain capacity-based placement, so every
    // layout that fits the capacities is still found.
    static std::vector<int64_t> graph_cut_layer_split_fill_limits(const std::vector<int64_t>& segment_bytes,
                                                                  const std::vector<int64_t>& capacities) {
        const bool capacities_known = std::all_of(capacities.begin(), capacities.end(), [](int64_t capacity) {
            return capacity < graph_cut_layer_split_unknown_capacity;
        });
        if (!capacities_known || !graph_cut_layer_split_fits(segment_bytes, capacities, 1.0)) {
            return capacities;
        }
        double low  = 0.0;
        double high = 1.0;
        for (int i = 0; i < 32; i++) {
            const double mid = (low + high) / 2;
            if (graph_cut_layer_split_fits(segment_bytes, capacities, mid)) {
                high = mid;
            } else {
                low = mid;
            }
        }
        std::vector<int64_t> limits(capacities.size());
        for (size_t i = 0; i < capacities.size(); i++) {
            limits[i] = (int64_t)((double)capacities[i] * high);
        }
        return limits;
    }

    bool partition_graph_cut_layer_split(const char* desc,
                                         ggml_cgraph* gf,
                                         const sd::ggml_graph_cut::Plan& plan,
                                         const std::vector<ggml_backend_t>& split_backends,
                                         const std::vector<size_t>& backend_vram_limits,
                                         size_t primary_backend_vram_limit,
                                         std::unordered_map<const ggml_tensor*, ggml_backend_t>& param_assignments,
                                         const std::function<ggml_tensor*(ggml_tensor*)>& canonical_param_tensor,
                                         GraphCutLayerSplitAssignment* assignment_out,
                                         bool can_stream) {
        GGML_ASSERT(gf != nullptr);
        GGML_ASSERT(assignment_out != nullptr);
        GGML_ASSERT(canonical_param_tensor != nullptr);
        GGML_ASSERT(!split_backends.empty());

        GraphCutLayerSplitAssignment assignment;
        assignment.segment_count = plan.segments.size();
        assignment.tensors_by_backend.resize(split_backends.size());
        assignment.bytes_by_backend.resize(split_backends.size(), 0);
        assignment.first_segment_by_backend.resize(split_backends.size(), plan.segments.size());
        assignment.last_segment_by_backend.resize(split_backends.size(), 0);

        std::vector<std::vector<ggml_tensor*>> segment_params(plan.segments.size());
        std::vector<int64_t> segment_param_bytes(plan.segments.size(), 0);
        std::unordered_set<ggml_tensor*> seen_params;
        for (size_t seg_idx = 0; seg_idx < plan.segments.size(); seg_idx++) {
            std::vector<ggml_tensor*> params = sd::ggml_graph_cut::param_tensors(gf, plan.segments[seg_idx]);
            for (ggml_tensor* raw_param : params) {
                ggml_tensor* param = canonical_param_tensor(raw_param);
                if (param == nullptr || !seen_params.insert(param).second) {
                    continue;
                }
                segment_params[seg_idx].push_back(param);
                segment_param_bytes[seg_idx] += (int64_t)ggml_nbytes(param);
            }
        }

        int64_t total_param_bytes = 0;
        for (int64_t bytes : segment_param_bytes) {
            total_param_bytes += bytes;
        }
        if (total_param_bytes <= 0) {
            LOG_ERROR("%s graph-cut layer split found no graph params to assign", desc);
            return false;
        }

        std::vector<int64_t> backend_bounds;
        std::vector<int64_t> backend_capacities = graph_cut_layer_split_backend_capacities(split_backends,
                                                                                           backend_vram_limits,
                                                                                           primary_backend_vram_limit,
                                                                                           &backend_bounds);
        // Existing placements may already occupy the reported free VRAM. Reuse
        // them; execution checks missing weights and reclaims memory as needed.
        const bool reuse_assignments = std::all_of(seen_params.begin(), seen_params.end(), [&](ggml_tensor* param) {
            return param_assignments.count(param) != 0;
        });

        LayerSplitRangesResult ranges;
        if (!reuse_assignments) {
            ranges = plan_layer_split_ranges(segment_param_bytes, backend_capacities);
            const bool bounds_known = std::all_of(backend_bounds.begin(), backend_bounds.end(), [](int64_t bound) {
                return bound > 0;
            });
            const bool streamed = !ranges.ok && can_stream && plan.segments.size() > 1 && bounds_known;
            if (streamed) {
                // The weights do not fit next to the compute headroom, but segmented execution stages each
                // segment's weights on its device and evicts others under pressure. Split the ranges in
                // proportion to the device budgets; execution then streams what a device cannot keep.
                ranges = plan_layer_split_ranges_streamed(segment_param_bytes, backend_bounds);
                LOG_INFO("%s graph-cut layer split: %.1f MB of weights exceed the %.1f MB the devices can keep; "
                         "streaming segment weights in ranges proportional to the device budgets",
                         desc,
                         total_param_bytes / (1024.0 * 1024.0),
                         std::accumulate(backend_capacities.begin(), backend_capacities.end(), 0.0) / (1024.0 * 1024.0));
            }
            if (!ranges.ok) {
                LOG_ERROR("%s graph-cut layer split: segment %zu needs %.1f MB on %s, but only %.1f MB is available under current VRAM limits",
                          desc,
                          ranges.failed_segment,
                          ranges.failed_need / (1024.0 * 1024.0),
                          layer_split_backend_device_display_name(split_backends[ranges.failed_device]).c_str(),
                          (streamed ? backend_bounds : backend_capacities)[ranges.failed_device] / (1024.0 * 1024.0));
                return false;
            }
            for (size_t i = 0; i < split_backends.size(); i++) {
                LOG_INFO("%s graph-cut layer split: %s weight capacity %.1f MB (%s)",
                         desc,
                         layer_split_backend_device_display_name(split_backends[i]).c_str(),
                         backend_capacities[i] / (1024.0 * 1024.0),
                         streamed                 ? "streamed plan, weights exceed the capacities"
                         : ranges.used_fill_first ? "fill-first plan, proportional plan did not fit"
                                                  : "proportional plan");
            }
        }

        std::vector<ggml_backend_t> backend_by_segment(plan.segments.size(), split_backends[0]);
        size_t current_backend = 0;
        for (size_t seg_idx = 0; seg_idx < plan.segments.size(); seg_idx++) {
            if (!reuse_assignments) {
                current_backend = ranges.device_by_segment[seg_idx];
            }

            for (ggml_tensor* param : segment_params[seg_idx]) {
                ggml_backend_t target_backend = split_backends[current_backend];
                auto assigned_it              = param_assignments.find(param);
                if (assigned_it == param_assignments.end()) {
                    param_assignments[param]            = target_backend;
                    assignment.has_new_param_assignment = true;
                } else {
                    target_backend = assigned_it->second;
                }

                auto backend_it = std::find(split_backends.begin(), split_backends.end(), target_backend);
                if (backend_it == split_backends.end()) {
                    LOG_ERROR("%s graph-cut layer split tensor '%s' is assigned to an unavailable backend",
                              desc,
                              ggml_get_name(param));
                    return false;
                }
                size_t backend_idx = (size_t)std::distance(split_backends.begin(), backend_it);
                if (reuse_assignments) {
                    current_backend = backend_idx;
                }
                assignment.first_segment_by_backend[backend_idx] = std::min(assignment.first_segment_by_backend[backend_idx], seg_idx);
                assignment.last_segment_by_backend[backend_idx]  = std::max(assignment.last_segment_by_backend[backend_idx], seg_idx + 1);
                assignment.tensors_by_backend[backend_idx].push_back(param);
                assignment.bytes_by_backend[backend_idx] += (int64_t)ggml_nbytes(param);
            }
            backend_by_segment[seg_idx] = split_backends[current_backend];
        }

        const int n_nodes = ggml_graph_n_nodes(gf);
        for (size_t seg_idx = 0; seg_idx < plan.segments.size(); seg_idx++) {
            ggml_backend_t backend = backend_by_segment[seg_idx];
            const auto& segment    = plan.segments[seg_idx];
            auto assign_node       = [&](int node_index) {
                if (node_index < 0 || node_index >= n_nodes) {
                    return;
                }
                ggml_tensor* node = ggml_graph_node(gf, node_index);
                if (node == nullptr) {
                    return;
                }
                if (assignment.node_assignments.find(node) == assignment.node_assignments.end()) {
                    assignment.node_assignments[node] = backend;
                }
            };
            for (int node_index : segment.internal_node_indices) {
                assign_node(node_index);
            }
            for (int node_index : segment.output_node_indices) {
                assign_node(node_index);
            }
        }

        assignment.backend_by_segment = std::move(backend_by_segment);
        *assignment_out               = std::move(assignment);
        return true;
    }

    void log_graph_cut_layer_split_assignment(const char* desc,
                                              const std::vector<ggml_backend_t>& split_backends,
                                              const GraphCutLayerSplitAssignment& assignment) {
        for (size_t i = 0; i < split_backends.size(); i++) {
            if (i >= assignment.tensors_by_backend.size() ||
                assignment.tensors_by_backend[i].empty()) {
                continue;
            }
            size_t first_segment = assignment.first_segment_by_backend[i] == assignment.segment_count
                                       ? 0
                                       : assignment.first_segment_by_backend[i];
            size_t last_segment  = assignment.last_segment_by_backend[i];
            if (assignment.has_new_param_assignment) {
                LOG_INFO("%s graph-cut layer split: %s <- segments [%zu, %zu), %zu tensors, %.1f MB",
                         desc,
                         layer_split_backend_device_display_name(split_backends[i]).c_str(),
                         first_segment,
                         last_segment,
                         assignment.tensors_by_backend[i].size(),
                         assignment.bytes_by_backend[i] / (1024.0 * 1024.0));
            } else {
                LOG_VERBOSE("%s graph-cut layer split: %s <- segments [%zu, %zu), %zu tensors, %.1f MB",
                            desc,
                            layer_split_backend_device_display_name(split_backends[i]).c_str(),
                            first_segment,
                            last_segment,
                            assignment.tensors_by_backend[i].size(),
                            assignment.bytes_by_backend[i] / (1024.0 * 1024.0));
            }
        }
    }

}  // namespace sd
