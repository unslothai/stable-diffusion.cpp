#ifndef __SD_MODEL_DIFFUSION_MODEL_HPP__
#define __SD_MODEL_DIFFUSION_MODEL_HPP__

#include <algorithm>
#include <string>
#include <utility>
#include <variant>

#include "core/ggml_runner.h"
#include "core/pe_cache.h"
#include "core/tensor_ggml.hpp"
#include "model/common/rope_circular.hpp"
#include "model_manager.h"

enum class RefImageResizeMode {
    NONE,
    LONGEST_SIDE,
    AREA,
};

enum class RefImageSizeMode {
    MATCH,
    MAX,
};

struct RefImageParams {
    bool pass_to_vlm                   = false;
    bool pass_to_dit                   = true;
    Rope::RefIndexMode ref_index_mode  = Rope::RefIndexMode::FIXED;
    bool force_ref_timestep_zero       = false;
    bool resize_before_vae             = true;
    int vae_input_max_pixels           = -1;
    RefImageResizeMode vlm_resize_mode = RefImageResizeMode::AREA;
    int vlm_min_size                   = -1;
    int vlm_max_size                   = -1;
    bool resize_vae_to_target          = false;
    bool resize_single_ref_to_target   = false;
    bool vae_size_buckets              = false;
    bool vae_center_crop               = false;
    bool vlm_use_vae_input             = false;
    RefImageSizeMode ref_image_size    = RefImageSizeMode::MATCH;
};

const std::unordered_map<std::string, RefImageParams> REF_IMAGE_PRESETS = {
    {"fibo2", [] {
         RefImageParams params;
         params.pass_to_vlm                 = true;
         params.ref_index_mode              = Rope::RefIndexMode::INCREASE;
         params.vlm_resize_mode             = RefImageResizeMode::LONGEST_SIDE;
         params.vlm_max_size                = 768;
         params.resize_single_ref_to_target = true;
         params.vae_size_buckets            = true;
         params.vae_center_crop             = true;
         params.vlm_use_vae_input           = true;
         return params;
     }()},
    {"flux_kontext", {false, true, Rope::RefIndexMode::FIXED, false, true, -1, RefImageResizeMode::NONE, -1, -1}},
    {"longcat", {true, true, Rope::RefIndexMode::FIXED, false, true, -1, RefImageResizeMode::AREA, -1, -1}},
    {"flux2", {false, true, Rope::RefIndexMode::INCREASE, false, true, -1, RefImageResizeMode::NONE, -1, -1}},
    {"qwen", {true, true, Rope::RefIndexMode::INCREASE, false, true, -1, RefImageResizeMode::AREA, -1, -1}},
    {"qwen_layered", {true, true, Rope::RefIndexMode::DECREASE, false, true, -1, RefImageResizeMode::AREA, -1, -1}},
    {"mage_flow", {true, true, Rope::RefIndexMode::INCREASE, false, true, -1, RefImageResizeMode::LONGEST_SIDE, -1, 384, true}},
    {"z_image_omni", {true, true, Rope::RefIndexMode::FIXED, false, true, -1, RefImageResizeMode::AREA, -1, -1}},
    {"krea2_ostris_edit", {true, true, Rope::RefIndexMode::INCREASE, true, true, -1, RefImageResizeMode::AREA, -1, -1}},
    {"krea2_edit", {true, true, Rope::RefIndexMode::INCREASE, false, true, -1, RefImageResizeMode::LONGEST_SIDE, 768, 768}},
    // pass_to_vlm routes the reference image to the conditioner, which is where LLaDA-Image's
    // SigVQ encoder lives; it does its own half-resolution resize.
    {"llada_image", {true, true, Rope::RefIndexMode::FIXED, true, true, -1, RefImageResizeMode::NONE, -1, -1, true}},
    {"cosmos_reference", {false, true, Rope::RefIndexMode::INCREASE, false, false, -1, RefImageResizeMode::NONE, -1, -1}},
};

struct UNetDiffusionExtra {
    int num_video_frames                           = -1;
    const std::vector<sd::Tensor<float>>* controls = nullptr;
    float control_strength                         = 0.f;
    const sd::Tensor<float>* ip_context            = nullptr;
    float ip_scale                                 = 1.f;
};

struct SkipLayerDiffusionExtra {
    const std::vector<int>* skip_layers = nullptr;
};

struct FluxDiffusionExtra {
    const sd::Tensor<float>* guidance   = nullptr;
    const std::vector<int>* skip_layers = nullptr;
    const sd::Tensor<float>* pulid_id   = nullptr;
    float pulid_id_weight               = 1.0f;
};

struct Flux3DiffusionExtra {
    const sd::Tensor<float>* target_timestep = nullptr;
};

struct AnimaDiffusionExtra {
    const sd::Tensor<int32_t>* t5_ids   = nullptr;
    const sd::Tensor<float>* t5_weights = nullptr;
};

struct QwenImage21DiffusionExtra {
    const sd::Tensor<int32_t>* image_slots = nullptr;
    // Nonzero IDs identify immutable prefix inputs within one sampling run.
    uint64_t prefix_id = 0;
};

struct WanDiffusionExtra {
    const sd::Tensor<float>* vace_context = nullptr;
    float vace_strength                   = 1.f;
    // S2V audio, sd::Tensor layout: [dim, T_latent*4, layers].
    const sd::Tensor<float>* audio_embed = nullptr;
};

struct HiDreamO1DiffusionExtra {
    const sd::Tensor<int32_t>* input_ids                               = nullptr;
    const sd::Tensor<int32_t>* input_pos                               = nullptr;
    const sd::Tensor<int32_t>* token_types                             = nullptr;
    const sd::Tensor<int32_t>* vinput_mask                             = nullptr;
    const std::vector<std::pair<int, sd::Tensor<float>>>* image_embeds = nullptr;
};

struct LTXAVDiffusionExtra {
    const sd::Tensor<float>* audio_x         = nullptr;
    const sd::Tensor<float>* audio_timesteps = nullptr;
    int audio_length                         = 0;
    float frame_rate                         = 24.f;
    const sd::Tensor<float>* video_positions = nullptr;
};

enum class MiniMaxH3ReferenceKind : int32_t {
    IMAGE,
    VIDEO,
    AUDIO,
    VIDEO_AUDIO,
};

struct MiniMaxH3ReferenceBlock {
    MiniMaxH3ReferenceKind kind = MiniMaxH3ReferenceKind::IMAGE;
    int32_t video_index         = -1;
    int32_t audio_index         = -1;
};

struct MiniMaxH3DiffusionExtra {
    const sd::Tensor<int32_t>* text_token_tags                    = nullptr;
    const sd::Tensor<int32_t>* keyframe_indices                   = nullptr;
    const std::vector<sd::Tensor<float>>* reference_audio_latents = nullptr;
    const std::vector<MiniMaxH3ReferenceBlock>* reference_blocks  = nullptr;
    int audio_length                                              = 0;
    float video_sigma_shift                                       = 12.f;
    float audio_sigma_shift                                       = 3.f;
    float video_sigma_next                                        = NAN;
};

struct MiniT2IDiffusionExtra {
    const sd::Tensor<float>* mask = nullptr;
};

struct SenseNovaU1DiffusionExtra {
    const sd::Tensor<int32_t>* input_ids = nullptr;
};

struct HunyuanVideoDiffusionExtra {
    const sd::Tensor<float>* guidance   = nullptr;
    const sd::Tensor<float>* byt5       = nullptr;
    const sd::Tensor<float>* vision     = nullptr;
    const sd::Tensor<float>* timestep_r = nullptr;
};

struct LLaDAImageDiffusionExtra {
    // SigVQ semantic features of the reference image; present only in editing mode.
    const sd::Tensor<float>* semantic = nullptr;
};

struct MingImageDiffusionExtra {
    const sd::Tensor<float>* direct_context = nullptr;
};

struct ZImageDiffusionExtra {
    const sd::Tensor<float>* control_latent = nullptr;
    float strength                          = 1.f;
};

using DiffusionExtraParams = std::variant<std::monostate,
                                          UNetDiffusionExtra,
                                          SkipLayerDiffusionExtra,
                                          FluxDiffusionExtra,
                                          Flux3DiffusionExtra,
                                          AnimaDiffusionExtra,
                                          QwenImage21DiffusionExtra,
                                          WanDiffusionExtra,
                                          HiDreamO1DiffusionExtra,
                                          LTXAVDiffusionExtra,
                                          MiniMaxH3DiffusionExtra,
                                          MiniT2IDiffusionExtra,
                                          SenseNovaU1DiffusionExtra,
                                          HunyuanVideoDiffusionExtra,
                                          LLaDAImageDiffusionExtra,
                                          MingImageDiffusionExtra,
                                          ZImageDiffusionExtra>;

struct DiffusionParams {
    const sd::Tensor<float>* x                        = nullptr;
    const sd::Tensor<float>* timesteps                = nullptr;
    const sd::Tensor<float>* context                  = nullptr;
    const sd::Tensor<float>* c_concat                 = nullptr;
    const sd::Tensor<float>* y                        = nullptr;
    const std::vector<sd::Tensor<float>>* ref_latents = nullptr;
    RefImageParams ref_image_params                   = {false, false, Rope::RefIndexMode::FIXED, false};
    DiffusionExtraParams extra                        = std::monostate{};
};

template <typename T>
static inline const T* diffusion_extra_as(const DiffusionParams& params) {
    const auto* extra = std::get_if<T>(&params.extra);
    GGML_ASSERT(extra != nullptr);
    return extra;
}

template <typename T>
static inline const sd::Tensor<T>& tensor_or_empty(const sd::Tensor<T>* tensor) {
    static const sd::Tensor<T> kEmpty;
    return tensor != nullptr ? *tensor : kEmpty;
}

// Step-invariant text branch (Krea-2 txtfusion + txtmlp): OFF computes it in the step
// graph as before; STORE computes it and persists the F32 result; REUSE loads the stored result instead.
struct TextBranchCache {
    enum class Mode { OFF,
                      STORE,
                      REUSE };
    Mode mode = Mode::OFF;
    std::string name;
};

struct DiffusionModelRunner : public GGMLRunner {
protected:
    std::string prefix;
    // Stored tensors live in the session cache, which runner_end() clears after every sampling run.
    static constexpr size_t TEXT_BRANCH_CACHE_MAX_ENTRIES = 4;
    std::vector<std::string> text_branch_names_;
    // ggml patch 0078. Without it a storing graph matching the skipped one keeps its plan and captures overwritten data.
#ifdef SD_GGML_ALLOC_OUTPUT_REPLAN
    static constexpr bool ALLOC_REPLANS_ON_OUTPUT_FLAG = true;
#else
    static constexpr bool ALLOC_REPLANS_ON_OUTPUT_FLAG = false;
#endif
    const WeightAdapter* text_branch_adapter_ = nullptr;

    // Charges runner weights, all resident runtime buffers, 4x the entry (the storing graph holds ~2.6x, #126)
    // and the planner's 128 MiB headroom; unverified release credit is not trusted.
    bool text_branch_cache_fits_budget(size_t store_bytes) {
        const size_t cap = max_graph_vram_bytes();
        if (cap == 0) {
            return true;
        }
        if (!ALLOC_REPLANS_ON_OUTPUT_FLAG) {
            return false;
        }
        // A session that cannot segment (layer split, segmentation off) has no fallback for a larger store graph.
        if (!can_segment_graph()) {
            return false;
        }
        // The first graph of a run has no measured workspace to charge yet: store from the next graph on.
        if (reusable_compute_buffer_bytes() == 0) {
            return false;
        }
        auto manager = residency_manager.lock();
        if (manager == nullptr || runtime_backend == nullptr || sd_backend_is_cpu(runtime_backend)) {
            return false;
        }
        std::map<std::string, ggml_tensor*> tensors;
        get_param_tensors(tensors);
        std::vector<ggml_tensor*> params;
        params.reserve(tensors.size());
        for (const auto& entry : tensors) {
            params.push_back(entry.second);
        }
        constexpr size_t planning_headroom = 128ULL * 1024ULL * 1024ULL;
        DeviceMemoryRequest request;
        request.compute_backend = runtime_backend;
        // Owner 0 charges this runner's own resident workspace and stored entries with every other runtime.
        request.owner_id                 = 0;
        request.pending_allocation_bytes = store_bytes > (SIZE_MAX - planning_headroom) / 4 ? SIZE_MAX : 4 * store_bytes + planning_headroom;
        request.max_backend_bytes        = cap;
        const auto capacity              = manager->inspect_compute_backend_capacity(request, params);
        return capacity.fits() && capacity.release_credit_bytes == 0;
    }

    // ``extra``: every input the branch reads besides ``context``.
    // ``store_bytes``: nonzero applies the --max-vram admission above; ``planned_bytes``: entries this graph also stores.
    TextBranchCache plan_text_branch_cache(const std::string& name_prefix,
                                           const sd::Tensor<float>& context,
                                           const std::vector<int64_t>& extra,
                                           int64_t out_ne0,
                                           int64_t out_ne1,
                                           size_t store_bytes   = 0,
                                           size_t planned_bytes = 0) {
        TextBranchCache plan;
        if (!sd::text_branch_cache_enabled() || context.empty()) {
            return plan;
        }
        // runner_end() empties the session cache, so names from earlier runs are dropped here.
        text_branch_names_.erase(std::remove_if(text_branch_names_.begin(), text_branch_names_.end(),
                                                [this](const std::string& name) { return get_cache_tensor_by_name(name) == nullptr; }),
                                 text_branch_names_.end());
        if (weight_adapter.get() != text_branch_adapter_) {
            if (!text_branch_names_.empty()) {
                free_cache_ctx_and_buffer();
                text_branch_names_.clear();
            }
            text_branch_adapter_ = weight_adapter.get();
        }
        plan.name        = sd::text_branch_cache_name(name_prefix, context, extra);
        ggml_tensor* hit = get_cache_tensor_by_name(plan.name);
        if (hit != nullptr && hit->type == GGML_TYPE_F32 && hit->ne[0] == out_ne0 && hit->ne[1] == out_ne1) {
            plan.mode = TextBranchCache::Mode::REUSE;
            LOG_DEBUG("text branch cache: reuse %s", plan.name.c_str());
            return plan;
        }
        if (text_branch_names_.size() >= TEXT_BRANCH_CACHE_MAX_ENTRIES) {
            return plan;
        }
        if (store_bytes > 0 && !text_branch_cache_fits_budget(store_bytes > SIZE_MAX - planned_bytes ? SIZE_MAX : store_bytes + planned_bytes)) {
            LOG_DEBUG("text branch cache: skip %s (%.2f MB; %s)", plan.name.c_str(), store_bytes / (1024.0 * 1024.0),
                      !ALLOC_REPLANS_ON_OUTPUT_FLAG          ? "ggml lacks the allocator output-flag patch"
                      : reusable_compute_buffer_bytes() == 0 ? "first graph, no measured workspace yet"
                                                             : "does not fit the VRAM budget");
            return plan;
        }
        text_branch_names_.push_back(plan.name);
        plan.mode = TextBranchCache::Mode::STORE;
        LOG_DEBUG("text branch cache: store %s", plan.name.c_str());
        return plan;
    }

    std::vector<float> finish_rope_pe(Rope::Embedding embedding) {
        Rope::apply_circular(embedding, circular_x_enabled, circular_y_enabled);
        return std::move(embedding.values);
    }

public:
    DiffusionModelRunner(ggml_backend_t backend,
                         const std::string& prefix,
                         std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          prefix(prefix) {}

    virtual sd::Tensor<float> compute(int n_threads,
                                      const DiffusionParams& diffusion_params) = 0;

    virtual int get_patch_size() const {
        return 1;
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        get_param_tensors(tensors, prefix);
    }

    virtual void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors,
                                   const std::string& prefix) = 0;
};

#endif  // __SD_MODEL_DIFFUSION_MODEL_HPP__
