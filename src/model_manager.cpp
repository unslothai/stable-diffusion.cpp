#include "model_manager.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/host_memory.h"
#include "core/tensor_name.h"
#include "core/util.h"
#include "model/adapter/lora.hpp"

static size_t aligned_offset(const void* buffer, size_t offset, size_t alignment) {
    GGML_ASSERT(alignment != 0 && (alignment & (alignment - 1)) == 0);
    size_t align = (alignment - ((reinterpret_cast<uintptr_t>(buffer) + offset) % alignment)) % alignment;
    return offset + align;
}

static bool lora_specs_equal(const std::vector<ModelManager::LoraSpec>& lhs,
                             const std::vector<ModelManager::LoraSpec>& rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].path != rhs[i].path ||
            lhs[i].multiplier != rhs[i].multiplier ||
            lhs[i].is_high_noise != rhs[i].is_high_noise ||
            lhs[i].tensor_name_prefix_filter != rhs[i].tensor_name_prefix_filter ||
            lhs[i].required != rhs[i].required ||
            lhs[i].file_id != rhs[i].file_id || lhs[i].file_revision != rhs[i].file_revision) {
            return false;
        }
    }
    return true;
}

static std::string lora_id(const ModelManager::LoraSpec& lora) {
    return lora.is_high_noise ? "|high_noise|" + lora.path : lora.path;
}

static bool backend_supports_host_buffer(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    if (sd_backend_is_cpu(backend)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr;
}

static bool device_supports_param_op(ggml_backend_dev_t device,
                                     ggml_tensor* weight,
                                     enum ggml_op op,
                                     ggml_backend_buffer_type_t buft) {
    if (op == GGML_OP_NONE) {
        return true;
    }
    if (device == nullptr || weight == nullptr || buft == nullptr || weight->buffer != nullptr) {
        return false;
    }

    ggml_init_params params;
    params.mem_size   = ggml_tensor_overhead() * 2;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    ggml_context* ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor* op_tensor = nullptr;
    if (op == GGML_OP_GET_ROWS) {
        ggml_tensor* indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        op_tensor            = ggml_get_rows(ctx, weight, indices);
    } else if (op == GGML_OP_CUSTOM) {
        op_tensor         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        op_tensor->op     = op;
        op_tensor->src[0] = weight;
    }
    if (op_tensor == nullptr) {
        ggml_free(ctx);
        return false;
    }

    weight->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    if (weight->buffer == nullptr) {
        ggml_free(ctx);
        return false;
    }
    bool supported = ggml_backend_dev_supports_op(device, op_tensor);
    ggml_backend_buffer_free(weight->buffer);
    weight->buffer = nullptr;
    ggml_free(ctx);
    return supported;
}

ModelManager::~ModelManager() {
    cancel_param_reads();
    release_all();
    release_prefetch();
}

void ModelManager::set_common_ignore_tensors(std::set<std::string> ignore_tensors) {
    common_ignore_tensors_ = std::move(ignore_tensors);
}

bool ModelManager::prepare_lora_sources(std::vector<LoraSpec>& loras) {
    finish_file_reads();
    ModelLoader candidate = model_loader_;
    std::vector<LoraSpec> resolved;
    std::set<ModelLoader::FileId> sources;
    for (auto spec : loras) {
        const std::string prefix = spec.is_high_noise ? "lora.model.high_noise_" : "lora.";
        if (!candidate.add_file(spec.path, prefix, &spec.file_id, false, ModelLoader::FileScope::Isolated)) {
            if (spec.required)
                return false;
            LOG_WARN("cannot register LoRA source '%s'", spec.path.c_str());
            continue;
        }
        spec.file_revision = candidate.file_revision(spec.file_id);
        sources.insert(spec.file_id);
        resolved.push_back(std::move(spec));
    }
    for (auto id : lora_sources_) {
        if (sources.count(id) == 0)
            candidate.del_file(id);
    }
    if (!set_loader(std::move(candidate)))
        return false;
    lora_sources_ = std::move(sources);
    loras         = std::move(resolved);
    return true;
}

bool ModelManager::set_loras(std::vector<LoraSpec> loras, SDVersion version) {
    if (std::any_of(loras.begin(), loras.end(), [](const LoraSpec& spec) { return spec.file_id == 0; }) &&
        !prepare_lora_sources(loras))
        return false;
    for (auto& spec : loras) {
        spec.file_revision = model_loader_.file_revision(spec.file_id);
        if (spec.file_revision == 0)
            return false;
    }
    if (lora_version_ == version && lora_specs_equal(loras_, loras))
        return true;
    if (!runtime_owners_.empty() || std::any_of(tensor_states_.begin(), tensor_states_.end(), [](const auto& state) {
            return state->pin_count != 0;
        })) {
        LOG_ERROR("cannot change LoRA configuration during execution");
        return false;
    }
    loras_        = std::move(loras);
    lora_version_ = version;
    current_lora_epoch_++;
    reset_lora_applied_params();
    return true;
}

std::set<std::string> ModelManager::tensor_names() const {
    std::set<std::string> names;
    for (const auto& state : tensor_states_) {
        if (state != nullptr && state->component != ModelComponent::LoRA && model_sources_.count(state->source_file) == 0) {
            names.insert(state->name);
        }
    }
    return names;
}

size_t estimate_tensors_size(const std::map<std::string, ggml_tensor*>& tensors) {
    size_t size = 0;
    std::unordered_set<ggml_tensor*> seen;
    for (const auto& pair : tensors) {
        ggml_tensor* tensor = pair.second;
        if (tensor == nullptr || seen.find(tensor) != seen.end()) {
            continue;
        }
        seen.insert(tensor);
        size += ggml_nbytes(tensor);
    }
    return size;
}

void ModelManager::set_split_buffer_type(ggml_backend_t compute_backend, ggml_backend_buffer_type_t split_buft, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits) {
    if (compute_backend == nullptr) {
        return;
    }
    if (split_buft == nullptr) {
        split_buffer_types_.erase(compute_backend);
        return;
    }
    split_buffer_types_[compute_backend] = split_buft;
    split_buffer_devices_[split_buft]    = device_limits;
}

bool ModelManager::tensor_shape_supports_split_buffer(const ggml_tensor* tensor) {
    return tensor != nullptr &&
           tensor->view_src == nullptr &&
           ggml_is_contiguous(tensor) &&
           ggml_n_dims(tensor) == 2 &&
           tensor->ne[0] >= 256 &&
           tensor->ne[1] >= 256;
}

ggml_backend_buffer_type_t ModelManager::split_buffer_type_for(const TensorState& state) const {
    if (!tensor_shape_supports_split_buffer(state.tensor)) {
        return nullptr;
    }
    return state.split_buffer_type;
}

bool ModelManager::register_param_tensors(ModelComponent component,
                                          std::map<std::string, ggml_tensor*> tensors,
                                          ResidencyMode residency_mode,
                                          ggml_backend_t compute_backend,
                                          ggml_backend_t params_backend,
                                          size_t* registered_tensor_size,
                                          bool allow_split_buffer,
                                          bool params_follow_compute_backend,
                                          const std::map<ggml_tensor*, enum ggml_op>* tensor_ops,
                                          ModelLoader::FileId source_file,
                                          SDVersion source_version) {
    if (component == ModelComponent::Count) {
        LOG_ERROR("model manager tensor component is invalid");
        return false;
    }
    if (registered_tensor_size != nullptr) {
        *registered_tensor_size += estimate_tensors_size(tensors);
    }

    const auto scoped_sources = source_file != 0 ? source_loader(source_file).file_tensors(source_file, source_version) : String2TensorStorage{};
    const auto& sources       = source_file != 0 ? scoped_sources : model_loader_.get_tensor_storage_map();
    std::unordered_set<ggml_tensor*> new_tensors;
    std::vector<std::unique_ptr<TensorState>> new_states;
    new_states.reserve(tensors.size());

    for (const auto& pair : tensors) {
        const std::string& name = pair.first;
        ggml_tensor* tensor     = pair.second;
        if (tensor == nullptr) {
            continue;
        }
        if (tensor_states_by_tensor_.count(tensor) != 0 || !new_tensors.insert(tensor).second) {
            LOG_ERROR("model manager tensor name '%s' is already registered", name.c_str());
            return false;
        }
        sd_set_tensor_name(tensor, name);

        auto state             = std::make_unique<TensorState>();
        state->name            = name;
        state->tensor          = tensor;
        state->component       = component;
        state->source_file     = source_file;
        state->source_version  = source_version;
        state->sources         = find_tensor_sources(*state, sources);
        state->residency_mode  = residency_mode;
        state->compute_backend = compute_backend;
        state->params_backend  = params_backend;
        state->matmul_only     = sd_is_matmul_only_weight(tensor);
        auto split_buffer      = split_buffer_types_.find(compute_backend);
        if (allow_split_buffer && split_buffer != split_buffer_types_.end()) {
            state->split_buffer_type = split_buffer->second;
        }
        state->params_follow_compute_backend = params_follow_compute_backend;
        if (tensor_ops != nullptr) {
            auto op_it = tensor_ops->find(tensor);
            if (op_it != tensor_ops->end()) {
                state->usage_op = op_it->second;
            }
        }
        sync_cpu_repack_tag(*state);
        sd_ggml_set_q8_0_bf16(tensor, q8_0_bf16_);
        new_states.push_back(std::move(state));
    }

    resolved_tensor_states_.clear();
    for (auto& state : new_states) {
        TensorState* registered_state                      = state.get();
        tensor_states_by_tensor_[registered_state->tensor] = registered_state;
        tensor_states_.push_back(std::move(state));
    }
    return true;
}

bool ModelManager::unregister_param_tensors(ModelComponent component, size_t* registered_tensor_size) {
    std::unordered_set<TensorState*> states;
    for (auto& state : tensor_states_) {
        if (state->component == component)
            states.insert(state.get());
    }
    return unregister_tensor_states(states, registered_tensor_size);
}

bool ModelManager::unregister_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    std::unordered_set<TensorState*> states;
    for (auto tensor : tensors) {
        auto found = tensor_states_by_tensor_.find(tensor);
        if (found != tensor_states_by_tensor_.end())
            states.insert(found->second);
    }
    return unregister_tensor_states(states, nullptr);
}

bool ModelManager::unregister_tensor_states(const std::unordered_set<TensorState*>& target_states,
                                            size_t* registered_tensor_size) {
    size_t released_size = 0;
    for (auto& state : tensor_states_) {
        if (state == nullptr || target_states.count(state.get()) == 0) {
            continue;
        }
        if (state->pin_count > 0) {
            LOG_ERROR("model manager cannot unregister active %s tensor '%s'",
                      model_component_name(state->component),
                      state->name.c_str());
            return false;
        }
        if (state->tensor != nullptr) {
            released_size += ggml_nbytes(state->tensor);
        }
    }

    if (target_states.empty()) {
        return true;
    }

    clear_all_prefetched_params();
    release_compute_staging_blocks(false, &target_states);

    std::vector<ParamsStorageBlock*> storage_blocks_to_release;
    std::unordered_set<TensorState*> affected_storage_states;
    for (const auto& block : params_storage_blocks_) {
        if (block == nullptr) {
            continue;
        }
        bool has_target_state = false;
        for (TensorState* state : block->states) {
            if (state != nullptr && target_states.count(state) > 0) {
                has_target_state = true;
                break;
            }
        }
        if (!has_target_state) {
            continue;
        }
        storage_blocks_to_release.push_back(block.get());
        for (TensorState* state : block->states) {
            if (state != nullptr) {
                affected_storage_states.insert(state);
            }
        }
    }

    for (TensorState* state : affected_storage_states) {
        if (state == nullptr) {
            continue;
        }
        if (state->pin_count > 0 || state->staged_to_compute_backend) {
            LOG_ERROR("model manager cannot unregister %s while tensor '%s' is active",
                      model_component_name(state->component),
                      state->name.c_str());
            return false;
        }
    }

    for (ParamsStorageBlock* block : storage_blocks_to_release) {
        if (block != nullptr) {
            free_params_storage_block(*block);
            erase_params_storage_block(block);
        }
    }

    resolved_tensor_states_.clear();
    for (auto it = tensor_states_by_tensor_.begin(); it != tensor_states_by_tensor_.end();) {
        if (target_states.count(it->second) > 0) {
            it = tensor_states_by_tensor_.erase(it);
        } else {
            ++it;
        }
    }
    tensor_states_.erase(std::remove_if(tensor_states_.begin(),
                                        tensor_states_.end(),
                                        [&](const std::unique_ptr<TensorState>& s) {
                                            return s == nullptr || target_states.count(s.get()) > 0;
                                        }),
                         tensor_states_.end());

    if (registered_tensor_size != nullptr) {
        if (released_size > *registered_tensor_size) {
            *registered_tensor_size = 0;
        } else {
            *registered_tensor_size -= released_size;
        }
    }
    return true;
}

bool ModelManager::load_all_params_eagerly() {
    std::vector<TensorState*> all_states;
    all_states.reserve(tensor_states_.size());
    for (const auto& s : tensor_states_) {
        if (s != nullptr) {
            all_states.push_back(s.get());
        }
    }
    return load_tensors_to_params_backend(all_states);
}

bool ModelManager::validate_registered_tensors() {
    bool ok = true;
    for (const auto& state : tensor_states_) {
        if (state == nullptr) {
            ok = false;
            continue;
        }
        bool state_ok = validate_tensor(*state);
        if (state_ok) {
            state->metadata_validated = true;
        }
        ok = state_ok && ok;
    }
    return ok;
}

bool ModelManager::validate_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(tensors, states)) {
        return false;
    }
    for (auto* state : states) {
        if (!validate_tensor(*state)) {
            return false;
        }
        state->metadata_validated = true;
    }
    return true;
}

bool ModelManager::load_tensors_to_params_backend(const std::vector<TensorState*>& states) {
    finish_file_reads(&states);
    std::vector<TensorState*> need_load;
    need_load.reserve(states.size());
    for (TensorState* state : states) {
        if (state == nullptr || should_ignore(*state) || is_optional_missing_tensor(state->name)) {
            continue;
        }
        if (!state->metadata_validated) {
            if (!validate_tensor(*state)) {
                return false;
            }
            state->metadata_validated = true;
        }
        if (!state->loaded_to_params_backend) {
            need_load.push_back(state);
        }
    }
    if (need_load.empty()) {
        return true;
    }

    std::vector<ParamsStorageBlock*> created_storage_blocks;
    if (!mmap_params(need_load, created_storage_blocks)) {
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr) {
                free_params_storage_block(*block);
                erase_params_storage_block(block);
            }
        }
        return false;
    }

    std::vector<TensorState*> need_alloc;
    need_alloc.reserve(need_load.size());
    for (TensorState* state : need_load) {
        if (state->tensor != nullptr && state->tensor->data == nullptr && state->tensor->view_src == nullptr) {
            need_alloc.push_back(state);
        }
    }

    if (!alloc_params_buffers(need_alloc, created_storage_blocks) ||
        !load_tensors(need_load)) {
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr) {
                free_params_storage_block(*block);
                erase_params_storage_block(block);
            }
        }
        return false;
    }
    if (!lock_params_storage_blocks(created_storage_blocks)) {
        warn_params_not_locked();
    }
    struct PrepareStats {
        size_t bytes   = 0;
        size_t tensors = 0;
        size_t blocks  = 0;
    };
    std::map<ggml_backend_buffer_type_t, PrepareStats> prepared;
    for (ParamsStorageBlock* block : created_storage_blocks) {
        if (block != nullptr && block->buffer != nullptr) {
            auto& stats = prepared[ggml_backend_buffer_get_type(block->buffer)];
            stats.bytes += ggml_backend_buffer_get_size(block->buffer);
            stats.tensors += block->states.size();
            ++stats.blocks;
        }
    }
    for (const auto& entry : prepared) {
        LOG_VERBOSE("model manager prepared params backend buffers (%6.2f MB, %zu tensors, %zu blocks, %s) on %s",
                    entry.second.bytes / (1024.f * 1024.f),
                    entry.second.tensors, entry.second.blocks,
                    ggml_backend_buft_is_host(entry.first) ? "RAM" : "VRAM",
                    ggml_backend_buft_name(entry.first));
    }

    return true;
}

bool ModelManager::stage_tensors_to_compute_backend(const std::vector<TensorState*>& states) {
    std::map<std::tuple<ggml_backend_t, ggml_backend_buffer_type_t, ModelLoader::FileId>, std::vector<TensorState*>> states_by_staging_target;
    for (TensorState* state : states) {
        if (state == nullptr || should_ignore(*state) || is_optional_missing_tensor(state->name)) {
            continue;
        }
        if (state->compute_backend == nullptr) {
            LOG_ERROR("model manager compute backend is null for tensor '%s'", state->name.c_str());
            return false;
        }
        if (state->params_backend == nullptr) {
            LOG_ERROR("model manager params backend is null for tensor '%s'", state->name.c_str());
            return false;
        }
        // Custom CPU operators must retain host weights even when the runner uses a GPU.
        if (state->usage_op == GGML_OP_CUSTOM ||
            state->compute_backend == state->params_backend || state->staged_to_compute_backend) {
            continue;
        }
        if (!state->loaded_to_params_backend || state->tensor == nullptr || state->tensor->data == nullptr) {
            LOG_ERROR("model manager tensor '%s' is not loaded to params backend", state->name.c_str());
            return false;
        }
        ggml_backend_buffer_type_t staging_buft = split_buffer_type_for(*state);
        if (staging_buft == nullptr) {
            staging_buft = ggml_backend_get_default_buffer_type(state->compute_backend);
        }
        states_by_staging_target[{state->compute_backend, staging_buft, state->source_file}].push_back(state);
    }

    for (const auto& pair : states_by_staging_target) {
        ggml_backend_t compute_backend                 = std::get<0>(pair.first);
        ggml_backend_buffer_type_t staging_buft        = std::get<1>(pair.first);
        const std::vector<TensorState*>& target_states = pair.second;
        if (target_states.empty()) {
            continue;
        }

        const size_t alignment = ggml_backend_buft_get_alignment(staging_buft);
        size_t backend_limit   = ggml_backend_buft_get_max_size(staging_buft);
        if (!ggml_backend_buft_is_host(staging_buft) &&
            (backend_limit == 0 || backend_limit > MAX_RESIDENCY_BLOCK_BYTES)) {
            backend_limit = MAX_RESIDENCY_BLOCK_BYTES;
        }

        const int64_t t0     = ggml_time_ms();
        size_t staged_bytes  = 0;
        size_t staged_blocks = 0;
        auto stage_chunk     = [&](const std::vector<TensorState*>& chunk) -> bool {
            if (chunk.empty()) {
                return true;
            }
            ggml_init_params init_params;
            init_params.mem_size   = std::max<size_t>(1, chunk.size()) * ggml_tensor_overhead();
            init_params.mem_buffer = nullptr;
            init_params.no_alloc   = true;

            ggml_context* staging_ctx = ggml_init(init_params);
            GGML_ASSERT(staging_ctx != nullptr);
            std::vector<std::pair<TensorState*, ggml_tensor*>> staged_tensors;
            staged_tensors.reserve(chunk.size());
            for (TensorState* state : chunk) {
                ggml_tensor* staging_tensor = ggml_dup_tensor(staging_ctx, state->tensor);
                ggml_set_name(staging_tensor, state->tensor->name);
                staged_tensors.push_back({state, staging_tensor});
            }

            ggml_backend_buffer_t compute_buffer =
                ggml_backend_alloc_ctx_tensors_from_buft(staging_ctx, staging_buft);
            if (compute_buffer == nullptr) {
                LOG_ERROR("model manager alloc compute params backend buffer failed, num_tensors = %zu",
                          staged_tensors.size());
                ggml_free(staging_ctx);
                return false;
            }
            ggml_backend_buffer_set_usage(compute_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto& staged_tensor : staged_tensors) {
                TensorState* state          = staged_tensor.first;
                ggml_tensor* managed_tensor = state->tensor;
                ggml_tensor* staging_tensor = staged_tensor.second;
                ggml_backend_tensor_copy(managed_tensor, staging_tensor);
                std::swap(managed_tensor->buffer, staging_tensor->buffer);
                std::swap(managed_tensor->data, staging_tensor->data);
                std::swap(managed_tensor->extra, staging_tensor->extra);
                state->staged_to_compute_backend = true;
            }
            ggml_backend_synchronize(compute_backend);

            auto block             = std::make_unique<ComputeStagingBlock>();
            block->compute_backend = compute_backend;
            block->buffer          = compute_buffer;
            block->staging_ctx     = staging_ctx;
            block->staged_tensors  = std::move(staged_tensors);
            staged_bytes += ggml_backend_buffer_get_size(compute_buffer);
            ++staged_blocks;
            compute_staging_blocks_.push_back(std::move(block));
            return true;
        };

        std::vector<TensorState*> chunk;
        size_t chunk_size = 0;
        for (TensorState* state : target_states) {
            const size_t tensor_size = GGML_PAD(
                ggml_backend_buft_get_alloc_size(staging_buft, state->tensor), alignment);
            if (!chunk.empty() && backend_limit > 0 &&
                tensor_size > backend_limit - std::min(chunk_size, backend_limit)) {
                if (!stage_chunk(chunk)) {
                    return false;
                }
                chunk.clear();
                chunk_size = 0;
            }
            chunk.push_back(state);
            chunk_size = tensor_size > SIZE_MAX - chunk_size ? SIZE_MAX : chunk_size + tensor_size;
        }
        if (!stage_chunk(chunk)) {
            return false;
        }
        LOG_VERBOSE("model manager staged compute params (%6.2f MB, %zu tensors, %zu blocks) to %s, taking %.2fs",
                    staged_bytes / (1024.f * 1024.f),
                    target_states.size(),
                    staged_blocks,
                    ggml_backend_name(compute_backend),
                    (ggml_time_ms() - t0) / 1000.f);
    }

    return true;
}

bool ModelManager::apply_loras_to_params(const std::vector<TensorState*>& states) {
    if (loras_.empty() || applying_loras_)
        return true;
    applying_loras_ = true;
    struct ApplyGuard {
        bool& active;
        ~ApplyGuard() { active = false; }
    } guard{applying_loras_};

    struct LoraApplyGroup {
        std::map<std::string, ggml_tensor*> model_tensors;
        std::vector<TensorState*> states;
    };

    using ApplyTarget = std::tuple<ggml_backend_t, ggml_backend_t, ResidencyMode>;
    std::map<ApplyTarget, LoraApplyGroup> groups;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr || state->component == ModelComponent::LoRA ||
            state->component == ModelComponent::LatentUpsampler || model_sources_.count(state->source_file) != 0 || should_ignore(*state) || is_optional_missing_tensor(state->name)) {
            continue;
        }
        if (state->applied_lora_epoch == current_lora_epoch_) {
            continue;
        }
        if (state->compute_backend == nullptr) {
            LOG_ERROR("model manager compute backend is null for lora target tensor '%s'", state->name.c_str());
            return false;
        }
        if (state->tensor->buffer != nullptr &&
            ggml_backend_buffer_get_type(state->tensor->buffer) == split_buffer_type_for(*state)) {
            if (!warned_split_lora_skip_) {
                LOG_WARN(
                    "model manager skipping direct lora application to row-split tensors "
                    "(use --lora-apply-mode at_runtime with row split)");
                warned_split_lora_skip_ = true;
            }
            state->applied_lora_epoch = current_lora_epoch_;
            continue;
        }
        if (state->tensor->data == nullptr) {
            LOG_ERROR("model manager lora target tensor '%s' is not prepared", state->name.c_str());
            return false;
        }
        LoraApplyGroup& group            = groups[{state->compute_backend, state->params_backend, state->residency_mode}];
        group.model_tensors[state->name] = state->tensor;
        group.states.push_back(state);
    }

    if (groups.empty()) {
        return true;
    }

    std::set<std::string> all_tensor_names = tensor_names();
    for (auto& group_pair : groups) {
        ggml_backend_t compute_backend = std::get<0>(group_pair.first);
        LoraApplyGroup& group          = group_pair.second;
        for (const LoraSpec& lora_spec : loras_) {
            if (group.model_tensors.empty()) {
                continue;
            }

            std::string id     = lora_id(lora_spec);
            const auto* target = group.states.front();
            // The temporary runner is destroyed before this manager call returns.
            auto borrowed_manager = std::shared_ptr<ModelManager>(this, [](ModelManager*) {});
            auto lora             = std::make_shared<LoraModel>(id, compute_backend, target->params_backend,
                                                                borrowed_manager, lora_spec.file_id, lora_version_,
                                                                target->residency_mode);

            LoraModel::filter_t lora_tensor_filter = nullptr;
            if (!lora_spec.tensor_name_prefix_filter.empty()) {
                lora_tensor_filter = [&](const std::string& tensor_name) {
                    return starts_with(tensor_name, lora_spec.tensor_name_prefix_filter);
                };
            }
            if (!lora->init_params(n_threads_, lora_tensor_filter)) {
                LOG_WARN("load lora tensors from %s failed", lora_spec.path.c_str());
                if (lora_spec.required) {
                    return false;
                }
                continue;
            }
            if (lora->lora_tensors.empty()) {
                if (lora_spec.required) {
                    LOG_ERROR("required lora has no tensors: %s", lora_spec.path.c_str());
                    return false;
                }
                continue;
            }
            lora->multiplier = lora_spec.multiplier;
            if (!lora->apply(group.model_tensors, all_tensor_names, lora_version_, n_threads_, false))
                return false;
            lora->release_loaded_tensors();
        }

        for (TensorState* state : group.states) {
            if (state != nullptr) {
                state->applied_lora_epoch = current_lora_epoch_;
            }
        }
    }
    return true;
}

void ModelManager::reset_lora_applied_params() {
    std::unordered_set<TensorState*> affected;
    for (auto& state : tensor_states_) {
        if (state->component != ModelComponent::LoRA && state->applied_lora_epoch != UINT64_MAX) {
            affected.insert(state.get());
        }
    }
    invalidate_sources(affected);
}

bool ModelManager::should_ignore(const TensorState& state) const {
    if (model_sources_.count(state.source_file) != 0) {
        return false;
    }
    for (const auto& ignore_prefix : common_ignore_tensors_) {
        if (starts_with(state.name, ignore_prefix)) {
            return true;
        }
    }
    return false;
}

bool ModelManager::is_optional_missing_tensor(const std::string& name) const {
    return name.find("cond_stage_model.transformer.text_model.encoder.layers.23") != std::string::npos ||
           name.find("alphas_cumprod") != std::string::npos;
}

bool ModelManager::validate_tensor(const TensorState& state) const {
    if (state.tensor == nullptr || should_ignore(state) || is_optional_missing_tensor(state.name)) {
        return true;
    }

    if (state.sources.empty()) {
        LOG_ERROR("%s tensor '%s' not in model metadata", model_component_name(state.component), state.name.c_str());
        return false;
    }

    TensorStorage tensor_storage = state.sources.front();
    if (state.sources.size() > 1) {
        const int dim = tensor_storage.n_dims - 1;
        if (dim < 0 || dim >= GGML_MAX_DIMS) {
            return false;
        }
        tensor_storage.ne[dim] = 0;
        for (const auto& part : state.sources) {
            if (part.n_dims != tensor_storage.n_dims || part.ne[dim] < 0 ||
                part.ne[dim] > state.tensor->ne[dim] - tensor_storage.ne[dim]) {
                LOG_ERROR("invalid tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                return false;
            }
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                if (i != dim && part.ne[i] != tensor_storage.ne[i]) {
                    LOG_ERROR("incompatible tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                    return false;
                }
            }
            tensor_storage.ne[dim] += part.ne[dim];
        }
    }
    if (state.tensor->ne[0] != tensor_storage.ne[0] ||
        state.tensor->ne[1] != tensor_storage.ne[1] ||
        state.tensor->ne[2] != tensor_storage.ne[2] ||
        state.tensor->ne[3] != tensor_storage.ne[3]) {
        LOG_ERROR(
            "%s tensor '%s' has wrong shape in model metadata: got [%d, %d, %d, %d], expected [%d, %d, %d, %d]",
            model_component_name(state.component),
            state.name.c_str(),
            (int)tensor_storage.ne[0], (int)tensor_storage.ne[1], (int)tensor_storage.ne[2], (int)tensor_storage.ne[3],
            (int)state.tensor->ne[0], (int)state.tensor->ne[1], (int)state.tensor->ne[2], (int)state.tensor->ne[3]);
        return false;
    }
    return true;
}

bool ModelManager::mmap_params(const std::vector<TensorState*>& states,
                               std::vector<ParamsStorageBlock*>& created_storage_blocks) {
    // A GPU that computes on mmapped params in place cannot address a CPU buffer, and nothing
    // stages them for it, so they are mapped through a buffer of that GPU's device.
    struct MmapGroup {
        std::map<std::string, ggml_tensor*> candidates;
        std::map<std::string, TensorState*> states;
    };
    std::map<ggml_backend_dev_t, MmapGroup> groups;
    for (TensorState* state : states) {
        if (state == nullptr || !can_mmap_storage(*state) || state->tensor == nullptr ||
            state->tensor->data != nullptr || state->tensor->view_src != nullptr) {
            continue;
        }
        ggml_backend_dev_t device = nullptr;
        if (!sd_backend_is_cpu(state->compute_backend) && !sd_backend_is_cpu(state->params_backend)) {
            device = ggml_backend_get_device(state->compute_backend);
        }
        MmapGroup& group              = groups[device];
        group.candidates[state->name] = state->tensor;
        group.states[state->name]     = state;
    }

    for (auto& [device, group] : groups) {
        // Device buffers wrap read-only mappings only; params that LoRAs are merged into in place
        // are loaded instead.
        if (device != nullptr && writable_mmap_) {
            continue;
        }
        auto mmap_store = model_loader_.mmap_tensors(group.candidates, {}, writable_mmap_, device);
        if (mmap_store.empty()) {
            continue;
        }

        auto block                = std::make_unique<ParamsStorageBlock>();
        block->mmap_tensor_stores = std::move(mmap_store);
        ParamsStorageBlock* raw   = block.get();
        for (const auto& pair : group.states) {
            TensorState* state = pair.second;
            if (state != nullptr && state->tensor != nullptr && state->tensor->data != nullptr) {
                block->states.push_back(state);
            }
        }

        if (!block->states.empty()) {
            params_storage_blocks_.push_back(std::move(block));
            created_storage_blocks.push_back(raw);
        }
    }
    return true;
}

// The matmul-only tag both selects the repack buffer and sends a not yet allocated weight down the repacked-CPU
// graph path, so keep it only on weights this context will repack. An allocated weight keeps its tag: its buffer decides.
// --mmap on the CPU: a weight the CPU repacks is loaded and repacked instead of mapped (a mapped weight cannot be
// repacked, and the unrepacked kernels are slower); every other weight stays mapped. SD_CPU_MMAP_REPACK=0 maps
// repackable weights too and runs them unrepacked (the old behaviour).
static bool sd_cpu_mmap_prefers_repack() {
    static const bool enabled = [] {
        const char* v = std::getenv("SD_CPU_MMAP_REPACK");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

// Needs the matmul-only tag on the tensor (sd_cpu_repack_buffer_type_for checks it).
bool ModelManager::cpu_repack_eligible(const TensorState& state) const {
    return state.matmul_only && cpu_repack_allowed_ && state.usage_op == GGML_OP_NONE &&
           state.params_backend == state.compute_backend && sd_backend_is_cpu(state.compute_backend) &&
           sd_cpu_repack_buffer_type_for(ggml_backend_get_device(state.compute_backend), state.tensor) != nullptr;
}

void ModelManager::sync_cpu_repack_tag(TensorState& state) const {
    if (!state.matmul_only || state.tensor->buffer != nullptr) {
        return;
    }
    sd_tag_matmul_only_weight(state.tensor);
    bool repack = cpu_repack_eligible(state);
    if (repack && can_mmap_storage(state) && state.sources.size() == 1 && state.sources[0].maps_directly_to(state.tensor)) {
        // Only reached with SD_CPU_MMAP_REPACK=0 (can_mmap_storage refuses repackable weights otherwise): log once.
        static std::once_flag logged;
        std::call_once(logged, [] { LOG_INFO("cpu weight repack: skipped for mmapped weights (drop --mmap to repack)"); });
        repack = false;
    }
    if (!repack) {
        sd_untag_matmul_only_weight(state.tensor);
    }
}

void ModelManager::set_enable_mmap(bool enable_mmap) {
    finish_file_reads();
    enable_mmap_ = enable_mmap;
    for (auto& state : tensor_states_) {
        sync_cpu_repack_tag(*state);
    }
}

void ModelManager::set_q8_0_bf16(bool enabled) {
    q8_0_bf16_ = enabled;
    for (auto& state : tensor_states_) {
        sd_ggml_set_q8_0_bf16(state->tensor, enabled);
    }
}

void ModelManager::set_cpu_repack_allowed(bool allowed) {
    cpu_repack_allowed_ = allowed;
    for (auto& state : tensor_states_) {
        sync_cpu_repack_tag(*state);
    }
}

bool ModelManager::can_mmap_storage(const TensorState& state) const {
    if (state.sources.size() > 1 || state.source_file != 0 || !enable_mmap_ || state.residency_mode != ResidencyMode::ParamBackend) {
        return false;
    }
    if (state.compute_backend == nullptr || state.params_backend == nullptr) {
        return false;
    }
    if (enable_mmap_ && sd_cpu_mmap_prefers_repack() && state.tensor != nullptr && state.tensor->buffer == nullptr &&
        sd_is_matmul_only_weight(state.tensor) && cpu_repack_eligible(state)) {
        static std::once_flag logged;
        std::call_once(logged, [] {
            LOG_INFO("cpu weight repack: repacked weights are loaded, the rest stay mmapped (SD_CPU_MMAP_REPACK=0 maps all, unrepacked)");
        });
        return false;
    }
    return sd_backend_is_cpu(state.compute_backend) ||
           sd_backend_is_cpu(state.params_backend) ||
           backend_supports_host_buffer(state.compute_backend);
}

bool ModelManager::alloc_params_buffers(const std::vector<TensorState*>& states,
                                        std::vector<ParamsStorageBlock*>& created_storage_blocks) {
    std::map<std::tuple<ggml_backend_buffer_type_t, int, ModelLoader::FileId>, std::vector<TensorState*>> states_by_buffer_type;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }
        ggml_backend_buffer_type_t params_buft = params_buffer_type_for(*state);
        if (params_buft == nullptr) {
            return false;
        }
        states_by_buffer_type[{params_buft, static_cast<int>(state->residency_mode), state->source_file}].push_back(state);
    }

    for (const auto& pair : states_by_buffer_type) {
        ggml_backend_buffer_type_t params_buft  = std::get<0>(pair.first);
        const std::vector<TensorState*>& states = pair.second;
        size_t alignment                        = ggml_backend_buft_get_alignment(params_buft);
        size_t max_size                         = ggml_backend_buft_get_max_size(params_buft);
        if (!ggml_backend_buft_is_host(params_buft) &&
            (max_size == 0 || max_size > MAX_RESIDENCY_BLOCK_BYTES)) {
            max_size = MAX_RESIDENCY_BLOCK_BYTES;
        }

        auto alloc_chunk = [&](const std::vector<TensorState*>& chunk, size_t chunk_size) -> bool {
            if (chunk.empty() || chunk_size == 0) {
                return true;
            }

            auto lockable_memory         = SDLockableMemory::create(params_buft, chunk_size);
            ggml_backend_buffer_t buffer = lockable_memory != nullptr
                                               ? ggml_backend_cpu_buffer_from_ptr(lockable_memory->data(), chunk_size)
                                               : ggml_backend_buft_alloc_buffer(params_buft, chunk_size);
            if (buffer == nullptr) {
                LOG_ERROR("model manager alloc params backend buffer failed, size = %.2fMB",
                          chunk_size / (1024.0 * 1024.0));
                return false;
            }
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<ggml_tensor*> initialized_tensors;
            void* base    = ggml_backend_buffer_get_base(buffer);
            size_t offset = aligned_offset(base, 0, ggml_backend_buffer_get_alignment(buffer));
            for (TensorState* state : chunk) {
                ggml_tensor* tensor     = state->tensor;
                size_t tensor_size      = GGML_PAD(ggml_backend_buffer_get_alloc_size(buffer, tensor),
                                                   ggml_backend_buffer_get_alignment(buffer));
                enum ggml_status status = ggml_backend_tensor_alloc(buffer, tensor, static_cast<char*>(base) + offset);
                if (status != GGML_STATUS_SUCCESS) {
                    LOG_ERROR("model manager failed to initialize params tensor '%s'", ggml_get_name(tensor));
                    for (ggml_tensor* initialized : initialized_tensors) {
                        initialized->buffer = nullptr;
                        initialized->data   = nullptr;
                        initialized->extra  = nullptr;
                    }
                    LOG_VERBOSE("model manager releasing params backend buffer (%6.2f MB, %zu tensors, %s)",
                                ggml_backend_buffer_get_size(buffer) / (1024.f * 1024.f),
                                initialized_tensors.size(),
                                ggml_backend_buffer_is_host(buffer) ? "RAM" : "VRAM");
                    ggml_backend_buffer_free(buffer);
                    return false;
                }
                initialized_tensors.push_back(tensor);
                offset += tensor_size;
            }

            auto block              = std::make_unique<ParamsStorageBlock>();
            block->buffer           = buffer;
            block->lockable_memory  = std::move(lockable_memory);
            block->states           = chunk;
            ParamsStorageBlock* raw = block.get();
            params_storage_blocks_.push_back(std::move(block));
            created_storage_blocks.push_back(raw);

            return true;
        };

        std::vector<TensorState*> chunk;
        size_t chunk_size = 0;
        for (TensorState* state : states) {
            ggml_tensor* tensor = state->tensor;
            size_t tensor_size  = GGML_PAD(ggml_backend_buft_get_alloc_size(params_buft, tensor), alignment);
            // Some backends, e.g. Vulkan, report a preferred chunk size here rather than a
            // hard per-tensor allocation limit. Oversized tensors are allocated alone.
            if (!chunk.empty() && max_size > 0 && chunk_size + tensor_size > max_size) {
                if (!alloc_chunk(chunk, chunk_size)) {
                    return false;
                }
                chunk.clear();
                chunk_size = 0;
            }
            chunk.push_back(state);
            chunk_size += tensor_size;
        }

        if (!alloc_chunk(chunk, chunk_size)) {
            return false;
        }
    }

    return true;
}

bool ModelManager::load_tensor_parts(TensorState& state) {
    auto ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
        ggml_init({state.sources.size() * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!ctx) {
        return false;
    }
    const size_t size = ggml_nbytes(state.tensor);
    std::vector<uint8_t> buffer;
    void* data = state.tensor->data;
    if (!ggml_backend_buffer_is_host(state.tensor->buffer)) {
        buffer.resize(size);
        data = buffer.data();
    }
    std::map<std::string, ggml_tensor*> parts;
    std::set<std::string> names;
    size_t offset = 0;
    for (const auto& source : state.sources) {
        auto part              = ggml_new_tensor(ctx.get(), state.tensor->type, source.n_dims, source.ne);
        const size_t part_size = ggml_nbytes(part);
        if (part_size > size - offset) {
            return false;
        }
        part->data         = static_cast<uint8_t*>(data) + offset;
        parts[source.name] = part;
        names.insert(source.name);
        offset += part_size;
    }
    if (offset != size) {
        return false;
    }
    std::set<std::string> loaded;
    std::mutex mutex;
    auto callback = [&](const TensorStorage& source, ggml_tensor** dst) {
        *dst      = nullptr;
        auto part = parts.find(source.name);
        if (part != parts.end()) {
            *dst = part->second;
            std::lock_guard<std::mutex> lock(mutex);
            loaded.insert(source.name);
        }
        return true;
    };
    const bool success = state.source_file == 0
                             ? model_loader_.load_tensors(callback, enable_mmap_, &names, false)
                             : source_loader(state.source_file).load_file_tensors(state.source_file, state.source_version, callback, names, enable_mmap_);
    if (!success || loaded != names) {
        return false;
    }
    if (!buffer.empty()) {
        // Upload the assembled tensor once, including for row-split backend buffers.
        ggml_backend_tensor_set(state.tensor, buffer.data(), 0, size);
    }
    state.loaded_to_params_backend = true;
    return true;
}

bool ModelManager::load_tensors(const std::vector<TensorState*>& states, bool mark_loaded) {
    // The file read thread and this thread share model_loader_.
    std::lock_guard<std::recursive_mutex> file_lock(file_read_mutex_);
    using ReadGroup = std::pair<ModelLoader::FileId, SDVersion>;
    using ReadBatch = std::map<std::string, std::vector<ggml_tensor*>>;
    std::map<ReadGroup, std::vector<ReadBatch>> groups;
    size_t part_count = 0;
    for (const auto* state : states) {
        if (state != nullptr && state->sources.size() > 1 && ggml_backend_buffer_is_host(state->tensor->buffer)) {
            part_count += state->sources.size();
        }
    }
    auto parts_ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
        part_count > 0 ? ggml_init({part_count * ggml_tensor_overhead(), nullptr, true}) : nullptr, ggml_free);
    if (part_count > 0 && !parts_ctx) {
        return false;
    }
    auto add_destination = [&](const TensorState& state, const std::string& name, ggml_tensor* tensor) {
        auto& batches = groups[{state.source_file, state.source_version}];
        // The loader supplies one destination per name; incompatible destinations need another batch.
        auto batch = std::find_if(batches.begin(), batches.end(), [&](const ReadBatch& candidate) {
            auto found = candidate.find(name);
            if (found == candidate.end()) {
                return true;
            }
            // Others copy from the first destination, so a repacked first destination needs another batch.
            const ggml_tensor* first = found->second.front();
            return first->type == tensor->type && ggml_are_same_shape(first, tensor) &&
                   !sd_weight_may_be_cpu_repacked(first);
        });
        if (batch == batches.end()) {
            batches.emplace_back();
            batch = std::prev(batches.end());
        }
        (*batch)[name].push_back(tensor);
    };
    for (auto* state : states) {
        if (state == nullptr)
            continue;
        if (state->sources.size() > 1) {
            if (ggml_backend_buffer_is_host(state->tensor->buffer)) {
                const size_t size = ggml_nbytes(state->tensor);
                size_t offset     = 0;
                for (const auto& source : state->sources) {
                    auto* part             = ggml_new_tensor(parts_ctx.get(), state->tensor->type, source.n_dims, source.ne);
                    const size_t part_size = ggml_nbytes(part);
                    if (part_size > size - offset) {
                        return false;
                    }
                    part->data   = static_cast<uint8_t*>(state->tensor->data) + offset;
                    part->buffer = state->tensor->buffer;
                    add_destination(*state, source.name, part);
                    offset += part_size;
                }
                if (offset != size) {
                    return false;
                }
            } else if (!load_tensor_parts(*state)) {
                return false;
            }
            continue;
        }
        add_destination(*state, state->name, state->tensor);
    }
    for (auto& group : groups) {
        for (auto& batch : group.second) {
            std::set<std::string> names;
            std::set<std::string> loaded;
            std::mutex mutex;
            for (const auto& entry : batch)
                names.insert(entry.first);
            auto callback = [&](const TensorStorage& source, ggml_tensor** dst) {
                *dst       = nullptr;
                auto found = batch.find(source.name);
                if (found == batch.end())
                    return true;
                *dst = found->second.front();
                std::lock_guard<std::mutex> lock(mutex);
                loaded.insert(source.name);
                return true;
            };
            const auto file = group.first.first;
            bool success    = file == 0 ? model_loader_.load_tensors(callback, enable_mmap_, &names, mark_loaded)
                                        : source_loader(file).load_file_tensors(file, group.first.second, callback, names, enable_mmap_);
            if (!success || loaded != names)
                return false;
            for (auto& entry : batch) {
                auto* first = entry.second.front();
                for (auto* tensor : entry.second) {
                    if (tensor != first)
                        ggml_backend_tensor_copy(first, tensor);
                }
            }
        }
    }
    if (mark_loaded) {
        for (auto* state : states) {
            if (state != nullptr)
                state->loaded_to_params_backend = true;
        }
    }
    return true;
}

ggml_backend_buffer_type_t ModelManager::params_buffer_type_for(const TensorState& state) const {
    if (state.params_backend == nullptr) {
        LOG_ERROR("model manager params backend is null for tensor '%s'", state.name.c_str());
        return nullptr;
    }
    ggml_backend_buffer_type_t params_buft = nullptr;
    if (state.compute_backend != nullptr && state.params_backend != state.compute_backend) {
        // Vulkan host buffers are driver allocations. Keeping offloaded weights in them
        // can exhaust Vulkan memory even after their device copies have been evicted.
        ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
        if (compute_dev != nullptr && !sd_backend_is(state.compute_backend, "Vulkan")) {
            params_buft = ggml_backend_dev_host_buffer_type(compute_dev);
        }
    } else if (state.params_backend == state.compute_backend) {
        params_buft = split_buffer_type_for(state);
    }
    if (params_buft == nullptr) {
        params_buft = ggml_backend_get_default_buffer_type(state.params_backend);
    }
    if (cpu_repack_allowed_ && state.usage_op == GGML_OP_NONE && state.params_backend == state.compute_backend &&
        sd_backend_is_cpu(state.compute_backend)) {
        ggml_backend_buffer_type_t repack_buft = sd_cpu_repack_buffer_type_for(ggml_backend_get_device(state.compute_backend), state.tensor);
        if (repack_buft != nullptr) {
            static std::mutex logged_mutex;
            static std::set<std::string> logged;
            std::lock_guard<std::mutex> lock(logged_mutex);
            if (logged.insert(ggml_backend_buft_name(repack_buft)).second) {
                LOG_INFO("cpu weight repack: quantized matmul weights use %s (SD_CPU_REPACK=0 to disable)",
                         ggml_backend_buft_name(repack_buft));
            }
            return repack_buft;
        }
    }
    if (state.usage_op != GGML_OP_NONE &&
        state.compute_backend != nullptr) {
        ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
        if (device_supports_param_op(compute_dev, state.tensor, state.usage_op, params_buft)) {
            return params_buft;
        }

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        params_buft                = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (!device_supports_param_op(cpu_dev, state.tensor, state.usage_op, params_buft)) {
            LOG_ERROR("model manager has no compatible buffer for tensor '%s' used by %s",
                      state.name.c_str(),
                      ggml_op_name(state.usage_op));
            return nullptr;
        }
    }
    return params_buft;
}

void ModelManager::free_compute_staging_block(ComputeStagingBlock& block) {
    for (auto& staged_tensor : block.staged_tensors) {
        TensorState* state          = staged_tensor.first;
        ggml_tensor* staging_tensor = staged_tensor.second;
        if (state == nullptr || state->tensor == nullptr || staging_tensor == nullptr) {
            continue;
        }
        ggml_tensor* managed_tensor = state->tensor;
        managed_tensor->buffer      = staging_tensor->buffer;
        managed_tensor->data        = staging_tensor->data;
        managed_tensor->extra       = staging_tensor->extra;
        staging_tensor->buffer      = nullptr;
        staging_tensor->data        = nullptr;
        staging_tensor->extra       = nullptr;

        state->staged_to_compute_backend = false;
        state->applied_lora_epoch        = UINT64_MAX;
    }

    if (block.buffer != nullptr) {
        note_device_release(block.buffer);
        ggml_backend_buffer_free(block.buffer);
        block.buffer = nullptr;
    }
    if (block.staging_ctx != nullptr) {
        ggml_free(block.staging_ctx);
        block.staging_ctx = nullptr;
    }
    block.staged_tensors.clear();
}

void ModelManager::release_compute_staging_blocks(bool force,
                                                  const std::unordered_set<TensorState*>* target_states) {
    struct ReleaseStats {
        size_t bytes   = 0;
        size_t tensors = 0;
        size_t blocks  = 0;
    };
    std::map<ggml_backend_t, ReleaseStats> released;
    for (auto it = compute_staging_blocks_.begin(); it != compute_staging_blocks_.end();) {
        ComputeStagingBlock* block = it->get();
        bool can_release           = force;
        if (!can_release) {
            can_release = std::all_of(block->staged_tensors.begin(),
                                      block->staged_tensors.end(),
                                      [target_states](const std::pair<TensorState*, ggml_tensor*>& pair) {
                                          TensorState* state = pair.first;
                                          if (state == nullptr) {
                                              return true;
                                          }
                                          if (target_states != nullptr &&
                                              target_states->find(state) == target_states->end()) {
                                              return false;
                                          }
                                          return state->pin_count == 0;
                                      });
        }

        if (can_release) {
            if (block->buffer != nullptr) {
                auto& stats = released[block->compute_backend];
                stats.bytes += ggml_backend_buffer_get_size(block->buffer);
                stats.tensors += block->staged_tensors.size();
                ++stats.blocks;
            }
            free_compute_staging_block(*block);
            it = compute_staging_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    for (const auto& entry : released) {
        LOG_DEBUG("model manager released compute params (%6.2f MB, %zu tensors, %zu blocks) from %s",
                  entry.second.bytes / (1024.f * 1024.f),
                  entry.second.tensors, entry.second.blocks,
                  entry.first != nullptr ? ggml_backend_name(entry.first) : "unknown");
    }
}

bool ModelManager::lock_params_storage_blocks(const std::vector<ParamsStorageBlock*>& blocks) {
    bool ok = true;
    for (ParamsStorageBlock* block : blocks) {
        if (block != nullptr && block->lockable_memory != nullptr) {
            ok = block->lockable_memory->lock() && ok;
        }
    }
    return ok;
}

void ModelManager::warn_params_not_locked() {
    if (!warned_params_not_locked_) {
        warned_params_not_locked_ = true;
        LOG_WARN("weights in RAM could not be locked for the graphics card; copying them there takes longer");
    }
}

void ModelManager::free_params_storage_block(ParamsStorageBlock& block) {
    // The file read thread may still be writing into this buffer; the caller owns the blocks.
    finish_file_reads(&block.states, false, true);
    if (block.buffer != nullptr) {
        note_device_release(block.buffer);
        ggml_backend_buffer_free(block.buffer);
        block.buffer = nullptr;
    }
    block.lockable_memory.reset();
    block.mmap_tensor_stores.clear();

    for (TensorState* state : block.states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }
        state->tensor->buffer = nullptr;
        state->tensor->data   = nullptr;
        state->tensor->extra  = nullptr;

        state->loaded_to_params_backend = false;
        state->applied_lora_epoch       = UINT64_MAX;
    }
    block.states.clear();
}

void ModelManager::release_params_storage_blocks(bool force,
                                                 const std::unordered_set<TensorState*>* target_states) {
    struct ReleaseStats {
        size_t bytes   = 0;
        size_t tensors = 0;
        size_t blocks  = 0;
    };
    std::map<ggml_backend_buffer_type_t, ReleaseStats> released;
    for (auto it = params_storage_blocks_.begin(); it != params_storage_blocks_.end();) {
        ParamsStorageBlock* block = it->get();
        bool can_release          = force;
        if (!can_release) {
            can_release = std::all_of(block->states.begin(),
                                      block->states.end(),
                                      [target_states](TensorState* state) {
                                          if (state == nullptr) {
                                              return true;
                                          }
                                          if (target_states != nullptr &&
                                              target_states->find(state) == target_states->end()) {
                                              return false;
                                          }
                                          return state->pin_count == 0 &&
                                                 !state->staged_to_compute_backend &&
                                                 state->residency_mode == ResidencyMode::Disk;
                                      });
        }

        if (can_release) {
            if (block->buffer != nullptr) {
                auto& stats = released[ggml_backend_buffer_get_type(block->buffer)];
                stats.bytes += ggml_backend_buffer_get_size(block->buffer);
                stats.tensors += block->states.size();
                ++stats.blocks;
            }
            free_params_storage_block(*block);
            it = params_storage_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    for (const auto& entry : released) {
        LOG_VERBOSE("model manager released params backend buffers (%6.2f MB, %zu tensors, %zu blocks, %s) from %s",
                    entry.second.bytes / (1024.f * 1024.f),
                    entry.second.tensors, entry.second.blocks,
                    ggml_backend_buft_is_host(entry.first) ? "RAM" : "VRAM",
                    ggml_backend_buft_name(entry.first));
    }
}

void ModelManager::erase_params_storage_block(ParamsStorageBlock* block) {
    auto it = std::find_if(params_storage_blocks_.begin(),
                           params_storage_blocks_.end(),
                           [block](const std::unique_ptr<ParamsStorageBlock>& item) {
                               return item.get() == block;
                           });
    if (it != params_storage_blocks_.end()) {
        params_storage_blocks_.erase(it);
    }
}

void ModelManager::release_all() {
    clear_all_prefetched_params();
    for (const auto& entry : runtime_residencies_) {
        if (entry.second.compute_backend != nullptr) {
            note_device_release(ggml_backend_get_device(entry.second.compute_backend), entry.second.resident_bytes);
        }
    }
    runtime_residencies_.clear();
    runtime_owners_.clear();
    for (auto& state : tensor_states_) {
        state->pin_count          = 0;
        state->applied_lora_epoch = UINT64_MAX;
    }
    release_compute_staging_blocks(true);
    release_params_storage_blocks(true);
}

ggml_tensor* ModelManager::resolve_param_tensor(ggml_tensor* tensor) const {
    for (auto* current = tensor; current != nullptr; current = current->view_src) {
        if (tensor_states_by_tensor_.count(current) != 0)
            return current;
    }
    return nullptr;
}

bool ModelManager::resolve_required_tensor_states(const std::vector<ggml_tensor*>& tensors,
                                                  std::vector<TensorState*>& required_states,
                                                  ggml_backend_t compute_backend) const {
    required_states.clear();
    required_states.reserve(tensors.size());
    auto append_states = [&](const std::vector<TensorState*>& states) {
        for (TensorState* state : states) {
            if (compute_backend == nullptr || state->compute_backend == nullptr ||
                state->compute_backend == compute_backend) {
                required_states.push_back(state);
            }
        }
    };
    for (auto it = resolved_tensor_states_.begin(); it != resolved_tensor_states_.end(); ++it) {
        if (it->tensors == tensors) {
            append_states(it->states);
            resolved_tensor_states_.splice(resolved_tensor_states_.begin(), resolved_tensor_states_, it);
            return true;
        }
    }
    std::vector<TensorState*> states;
    states.reserve(tensors.size());
    std::unordered_set<TensorState*> seen;
    seen.reserve(tensors.size());
    bool cacheable = true;
    for (ggml_tensor* tensor : tensors) {
        if (tensor == nullptr) {
            continue;
        }
        auto found = tensor_states_by_tensor_.find(tensor);
        // Unregistered views can be rebound without changing the parameter list.
        cacheable &= found != tensor_states_by_tensor_.end();
        for (auto view = tensor->view_src; found == tensor_states_by_tensor_.end() && view != nullptr; view = view->view_src) {
            found = tensor_states_by_tensor_.find(view);
        }
        if (found == tensor_states_by_tensor_.end()) {
            LOG_ERROR("model manager tensor '%s' is not registered", ggml_get_name(tensor));
            return false;
        }
        TensorState* state = found->second;
        if (seen.insert(state).second) {
            states.push_back(state);
        }
    }
    append_states(states);
    if (cacheable && !tensors.empty()) {
        static constexpr size_t MAX_RESOLVED_LISTS = 4;
        resolved_tensor_states_.push_front({tensors, std::move(states)});
        if (resolved_tensor_states_.size() > MAX_RESOLVED_LISTS) {
            resolved_tensor_states_.pop_back();
        }
    }
    return true;
}

bool ModelManager::assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                          ggml_backend_t compute_backend) {
    if (tensors.empty()) {
        return true;
    }
    if (compute_backend == nullptr) {
        LOG_ERROR("model manager cannot assign tensors to a null compute backend");
        return false;
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return false;
    }

    clear_all_prefetched_params();
    for (TensorState* state : required_states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }

        const bool params_follow_compute = state->params_follow_compute_backend ||
                                           state->residency_mode == ResidencyMode::Disk;
        const bool compute_changes       = state->compute_backend != compute_backend;
        const bool params_changes        = params_follow_compute && state->params_backend != compute_backend;
        if (!compute_changes && !params_changes) {
            continue;
        }

        if (state->pin_count > 0 || state->staged_to_compute_backend) {
            LOG_ERROR("model manager cannot move active tensor '%s' to another compute backend",
                      state->name.c_str());
            return false;
        }
        if (params_changes && state->loaded_to_params_backend) {
            LOG_ERROR("model manager cannot move loaded tensor '%s' to another params backend",
                      state->name.c_str());
            return false;
        }

        state->compute_backend = compute_backend;
        if (params_follow_compute) {
            state->params_backend = compute_backend;
        }
        sync_cpu_repack_tag(*state);
    }

    return true;
}

size_t ModelManager::compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                                bool missing_only) const {
    size_t total_size = 0;
    std::unordered_set<TensorState*> seen;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }
        if (state->usage_op == GGML_OP_CUSTOM && !sd_backend_is_cpu(state->compute_backend)) {
            continue;
        }
        const bool compute_resident =
            state->compute_backend == state->params_backend
                ? state->loaded_to_params_backend
                : state->staged_to_compute_backend;
        if (missing_only && compute_resident) {
            continue;
        }
        if (!seen.insert(state).second || should_ignore(*state) || is_optional_missing_tensor(state->name)) {
            continue;
        }

        ggml_backend_buffer_type_t buffer_type = nullptr;
        if (state->compute_backend == state->params_backend) {
            buffer_type = params_buffer_type_for(*state);
        } else {
            buffer_type = split_buffer_type_for(*state);
            if (buffer_type == nullptr && state->compute_backend != nullptr) {
                buffer_type = ggml_backend_get_default_buffer_type(state->compute_backend);
            }
        }
        if (buffer_type == nullptr) {
            continue;
        }
        const size_t alignment   = ggml_backend_buft_get_alignment(buffer_type);
        const size_t tensor_size = ggml_backend_buft_get_alloc_size(buffer_type, state->tensor);
        const size_t alloc_size  = GGML_PAD(tensor_size, alignment);
        if (alloc_size > SIZE_MAX - total_size) {
            return SIZE_MAX;
        }
        total_size += alloc_size;
    }
    return total_size;
}

size_t ModelManager::compute_backend_resident_bytes(ggml_backend_t compute_backend) const {
    if (compute_backend == nullptr) {
        return 0;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    if (compute_device == nullptr) {
        return 0;
    }

    size_t total_size = 0;
    std::unordered_set<ggml_backend_buffer_t> seen;
    auto add_buffer = [&](ggml_backend_buffer_t buffer) {
        if (buffer == nullptr || ggml_backend_buffer_is_host(buffer) || !seen.insert(buffer).second) {
            return;
        }
        ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(buffer);
        auto split_devices                     = split_buffer_devices_.find(buffer_type);
        const bool on_device                   = split_devices == split_buffer_devices_.end()
                                                     ? buffer_type != nullptr && ggml_backend_buft_get_device(buffer_type) == compute_device
                                                     : std::any_of(split_devices->second.begin(), split_devices->second.end(), [&](const auto& entry) {
                                         return ggml_backend_get_device(entry.first) == compute_device;
                                                       });
        if (!on_device) {
            return;
        }
        const size_t buffer_size = ggml_backend_buffer_get_size(buffer);
        total_size               = buffer_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + buffer_size;
    };

    // Loader mappings outlive their blocks; without mmap there are none, and the file read thread may be using the loader.
    for (ggml_backend_buffer_t buffer : enable_mmap_ ? model_loader_.get_device_mmap_buffers()
                                                     : std::vector<ggml_backend_buffer_t>{}) {
        add_buffer(buffer);
    }
    for (const auto& block : params_storage_blocks_) {
        if (block != nullptr) {
            add_buffer(block->buffer);
            for (const auto& store : block->mmap_tensor_stores) {
                add_buffer(store.mmbuffer.get());
            }
        }
    }
    for (const auto& block : compute_staging_blocks_) {
        if (block != nullptr) {
            add_buffer(block->buffer);
        }
    }
    for (const auto& entry : prefetch_blocks_) {
        if (entry.second != nullptr) {
            for (const auto& block : entry.second->staging_blocks) {
                if (block != nullptr) {
                    add_buffer(block->buffer);
                }
            }
        }
    }
    return total_size;
}

void ModelManager::update_runtime_residency(uintptr_t owner_id,
                                            ggml_backend_t compute_backend,
                                            size_t resident_bytes) {
    if (owner_id == 0) {
        return;
    }
    auto previous = runtime_residencies_.find({owner_id, compute_backend});
    if (previous != runtime_residencies_.end() && compute_backend != nullptr &&
        previous->second.resident_bytes > resident_bytes) {
        note_device_release(ggml_backend_get_device(compute_backend), previous->second.resident_bytes - resident_bytes);
    }
    if (compute_backend == nullptr || resident_bytes == 0) {
        runtime_residencies_.erase({owner_id, compute_backend});
        return;
    }
    runtime_residencies_[{owner_id, compute_backend}] = {compute_backend, resident_bytes};
}

size_t ModelManager::other_runtime_resident_bytes(uintptr_t owner_id,
                                                  ggml_backend_t compute_backend) const {
    if (compute_backend == nullptr) {
        return 0;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    if (compute_device == nullptr) {
        return 0;
    }
    size_t total_size = 0;
    for (const auto& entry : runtime_residencies_) {
        if (entry.first.first == owner_id || entry.second.compute_backend == nullptr ||
            ggml_backend_get_device(entry.second.compute_backend) != compute_device) {
            continue;
        }
        total_size = entry.second.resident_bytes > SIZE_MAX - total_size
                         ? SIZE_MAX
                         : total_size + entry.second.resident_bytes;
    }
    return total_size;
}

bool ModelManager::prepare_params(const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return true;
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return false;
    }

    if (!load_tensors_to_params_backend(required_states)) {
        return false;
    }

    if (!stage_tensors_to_compute_backend(required_states)) {
        release_compute_staging_blocks(false);
        release_params_storage_blocks(false);
        return false;
    }

    // LoRA execution may reclaim other residency blocks while these weights are in use.
    const uint64_t use_epoch = ++residency_epoch_;
    for (TensorState* state : required_states) {
        if (state != nullptr) {
            state->pin_count++;
            state->last_use_epoch = use_epoch;
        }
    }
    if (!apply_loras_to_params(required_states)) {
        finish_compute_backend_usage(required_states);
        std::unordered_set<TensorState*> failed(required_states.begin(), required_states.end());
        invalidate_sources(failed);
        return false;
    }
    return true;
}

void ModelManager::finish_compute_backend_usage(const std::vector<TensorState*>& states) {
    if (states.empty()) {
        return;
    }

    std::unordered_set<TensorState*> target_states;
    for (TensorState* state : states) {
        if (state == nullptr || !target_states.insert(state).second) {
            continue;
        }
        if (state->pin_count > 0) {
            state->pin_count--;
        }
    }
}

void ModelManager::release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return;
    }
    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return;
    }
    finish_compute_backend_usage(required_states);
}

void ModelManager::evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return;
    }
    std::unordered_set<TensorState*> target_states;
    // Session cleanup may follow unregistration, after tensor metadata has been freed.
    for (auto* tensor : tensors) {
        const auto found = tensor_states_by_tensor_.find(tensor);
        if (found != tensor_states_by_tensor_.end()) {
            target_states.insert(found->second);
        }
    }
    if (target_states.empty()) {
        return;
    }

    for (const auto& block : compute_staging_blocks_) {
        const bool intersects = std::any_of(
            block->staged_tensors.begin(),
            block->staged_tensors.end(),
            [&](const std::pair<TensorState*, ggml_tensor*>& pair) {
                return pair.first != nullptr && target_states.count(pair.first) > 0;
            });
        const bool fully_evictable = std::all_of(
            block->staged_tensors.begin(),
            block->staged_tensors.end(),
            [](const std::pair<TensorState*, ggml_tensor*>& pair) {
                return pair.first == nullptr || pair.first->pin_count == 0;
            });
        if (intersects && fully_evictable) {
            for (const auto& pair : block->staged_tensors) {
                if (pair.first != nullptr) {
                    target_states.insert(pair.first);
                }
            }
        }
    }
    release_compute_staging_blocks(false, &target_states);

    for (const auto& block : params_storage_blocks_) {
        const bool intersects = std::any_of(
            block->states.begin(),
            block->states.end(),
            [&](TensorState* state) {
                return state != nullptr && target_states.count(state) > 0;
            });
        const bool fully_evictable = std::all_of(
            block->states.begin(),
            block->states.end(),
            [](TensorState* state) {
                return state == nullptr ||
                       (state->pin_count == 0 && !state->staged_to_compute_backend &&
                        state->residency_mode == ResidencyMode::Disk);
            });
        if (intersects && fully_evictable) {
            target_states.insert(block->states.begin(), block->states.end());
        }
    }
    release_params_storage_blocks(false, &target_states);
}
size_t ModelManager::pending_host_params_bytes(const std::set<ModelComponent>& components) const {
    size_t bytes = 0;
    std::unordered_set<const ggml_tensor*> seen;
    for (const auto& state : tensor_states_) {
        if (state == nullptr || state->tensor == nullptr || state->tensor->view_src != nullptr ||
            components.count(state->component) == 0 || state->loaded_to_params_backend ||
            !seen.insert(state->tensor).second) {
            continue;
        }
        const ggml_backend_t target = state->residency_mode == ResidencyMode::Disk ? state->compute_backend
                                                                                   : state->params_backend;
        if (sd_backend_is_cpu(target)) {
            bytes += ggml_nbytes(state->tensor);
        }
    }
    return bytes;
}

size_t ModelManager::release_host_params(const std::set<ModelComponent>& components) {
    finish_file_reads();
    // Mapped blocks keep their mapping after release (see ensure_compute_backend_capacity).
    std::unordered_set<TensorState*> mapped_states;
    for (const auto& block : params_storage_blocks_) {
        if (!block->mmap_tensor_stores.empty()) {
            mapped_states.insert(block->states.begin(), block->states.end());
        }
    }
    std::unordered_set<TensorState*> targets;
    for (const auto& owned : tensor_states_) {
        TensorState* state = owned.get();
        if (state != nullptr && state->tensor != nullptr && state->tensor->view_src == nullptr &&
            components.count(state->component) != 0 &&
            state->residency_mode == ResidencyMode::ParamBackend && sd_backend_is_cpu(state->params_backend) &&
            state->pin_count == 0 && !state->staged_to_compute_backend && state->loaded_to_params_backend &&
            !state->sources.empty() && state->applied_lora_epoch == UINT64_MAX &&
            state->split_buffer_type == nullptr && mapped_states.count(state) == 0) {
            targets.insert(state);
        }
    }
    if (targets.empty()) {
        return 0;
    }
    auto host_bytes = [&]() {
        size_t total = 0;
        for (const auto& block : params_storage_blocks_) {
            if (block->buffer != nullptr) {
                total += ggml_backend_buffer_get_size(block->buffer);
            }
        }
        return total;
    };
    const size_t before = host_bytes();
    for (TensorState* state : targets) {
        state->residency_mode = ResidencyMode::Disk;
    }
    release_params_storage_blocks(false, &targets);
    // Unreleased states keep their weights; released ones load lazily on next use, as at startup.
    for (TensorState* state : targets) {
        state->residency_mode = ResidencyMode::ParamBackend;
    }
    const size_t after = host_bytes();
    return before > after ? before - after : 0;
}

void ModelManager::set_host_release_on_pressure(const std::set<ModelComponent>& components, const char* phase) {
    host_release_on_pressure_ = components;
    host_release_phase_       = components.empty() ? nullptr : phase;
}

void ModelManager::prepare_host_compute(size_t compute_bytes, const std::vector<ggml_tensor*>& required_params) {
    if (host_release_on_pressure_.empty()) {
        return;
    }
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(required_params, states)) {
        return;
    }
    size_t pending = 0;
    std::unordered_set<const ggml_tensor*> seen;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr || state->tensor->view_src != nullptr ||
            state->loaded_to_params_backend || !seen.insert(state->tensor).second) {
            continue;
        }
        const ggml_backend_t target = state->residency_mode == ResidencyMode::Disk ? state->compute_backend
                                                                                   : state->params_backend;
        if (sd_backend_is_cpu(target)) {
            pending += ggml_nbytes(state->tensor);
        }
    }
    // Graph outputs, inputs and allocator slack come on top of the measured buffer.
    const int64_t margin    = 512ll * 1024 * 1024;
    const int64_t need      = (int64_t)pending + (int64_t)compute_bytes + margin;
    const int64_t available = sd_available_host_memory_bytes();
    if (available < 0 || need <= available) {
        return;
    }
    const size_t released = release_host_params(host_release_on_pressure_);
    if (released > 0) {
        LOG_INFO("released %.2f MB of idle weights from RAM before %s (needs %.2f MB: %.2f MB weights + %.2f MB compute; %.2f MB available; SD_TE_RELEASE=0 keeps them)",
                 released / (1024.0 * 1024.0), host_release_phase_ != nullptr ? host_release_phase_ : "compute",
                 need / (1024.0 * 1024.0), pending / (1024.0 * 1024.0), compute_bytes / (1024.0 * 1024.0),
                 available / (1024.0 * 1024.0));
    }
}

WeightResidencyInfo ModelManager::inspect_compute_backend_params(
    const std::vector<ggml_tensor*>& tensors) const {
    WeightResidencyInfo info;
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(tensors, states)) {
        return info;
    }

    ggml_backend_t prefetch_compute_backend = nullptr;
    bool has_missing_params                 = false;
    bool prefetch_candidate                 = true;
    for (TensorState* state : states) {
        if (state == nullptr || should_ignore(*state) ||
            is_optional_missing_tensor(state->name)) {
            continue;
        }
        const bool compute_resident =
            state->compute_backend == state->params_backend
                ? state->loaded_to_params_backend
                : state->staged_to_compute_backend;
        if (compute_resident) {
            continue;
        }
        has_missing_params = true;
        if (split_buffer_type_for(*state) != nullptr) {
            prefetch_candidate = false;
        }
        if (state->compute_backend == state->params_backend ||
            state->compute_backend == nullptr || sd_backend_is_cpu(state->compute_backend)) {
            prefetch_candidate = false;
            continue;
        }
        if (prefetch_compute_backend == nullptr) {
            prefetch_compute_backend = state->compute_backend;
        } else if (prefetch_compute_backend != state->compute_backend) {
            prefetch_candidate = false;
        }
    }
    info.missing_bytes = compute_backend_alloc_size(states, true);
    if (has_missing_params && prefetch_candidate && prefetch_compute_backend != nullptr) {
        ggml_backend_dev_t device = ggml_backend_get_device(prefetch_compute_backend);
        if (device != nullptr) {
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(device, &props);
            info.async_prefetch_supported = props.caps.async;
        }
    }
    return info;
}

void ModelManager::register_runtime_owner(uintptr_t owner_id) {
    runtime_owners_.insert(owner_id);
}

void ModelManager::remove_runtime_owner(uintptr_t owner_id) {
    runtime_owners_.erase(owner_id);
    for (auto it = device_query_cache_.begin(); it != device_query_cache_.end();) {
        it = it->first.first == owner_id ? device_query_cache_.erase(it) : std::next(it);
    }
    for (auto it = runtime_residencies_.begin(); it != runtime_residencies_.end();) {
        if (it->first.first == owner_id) {
            if (it->second.compute_backend != nullptr) {
                note_device_release(ggml_backend_get_device(it->second.compute_backend), it->second.resident_bytes);
            }
            it = runtime_residencies_.erase(it);
        } else {
            ++it;
        }
    }
}

static int64_t release_credit_window_ms() {
    // SD_VRAM_RELEASE_CREDIT_MS=0 turns the release credit off.
    static const int64_t window_ms = []() -> int64_t {
        const char* value = std::getenv("SD_VRAM_RELEASE_CREDIT_MS");
        if (value == nullptr || *value == '\0') {
            return 10000;
        }
        return std::max<int64_t>(0, std::atoll(value));
    }();
    return window_ms;
}

sd::DeviceReleaseCredit& ModelManager::release_credit(ggml_backend_dev_t device) const {
    auto it = release_credits_.find(device);
    if (it == release_credits_.end()) {
        it = release_credits_.emplace(device, sd::DeviceReleaseCredit(release_credit_window_ms())).first;
    }
    return it->second;
}

void ModelManager::note_device_release(ggml_backend_dev_t device, size_t bytes) const {
    if (device != nullptr && bytes > 0 && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        release_credit(device).note_release(bytes, ggml_time_ms());
    }
}

void ModelManager::note_device_release(ggml_backend_buffer_t buffer) const {
    if (buffer == nullptr || ggml_backend_buffer_is_host(buffer)) {
        return;
    }
    const size_t bytes = ggml_backend_buffer_get_size(buffer);
    auto buffer_type   = ggml_backend_buffer_get_type(buffer);
    auto split_devices = split_buffer_devices_.find(buffer_type);
    if (split_devices != split_buffer_devices_.end()) {
        // Residency charges a split buffer's full size on every participant; release it the same way.
        for (const auto& entry : split_devices->second) {
            note_device_release(ggml_backend_get_device(entry.first), bytes);
        }
        return;
    }
    note_device_release(buffer_type != nullptr ? ggml_backend_buft_get_device(buffer_type) : nullptr, bytes);
}

size_t ModelManager::credited_free_bytes(ggml_backend_t backend, size_t free_bytes, size_t total_bytes, bool fresh) const {
    auto device = ggml_backend_get_device(backend);
    if (device == nullptr || total_bytes == 0 || release_credit_window_ms() == 0) {
        return free_bytes;
    }
    const size_t weights = compute_backend_resident_bytes(backend);
    const size_t runtime = other_runtime_resident_bytes(0, backend);
    const size_t tracked = runtime > SIZE_MAX - weights ? SIZE_MAX : weights + runtime;
    const size_t credit  = release_credit(device).credit(free_bytes, total_bytes, tracked, ggml_time_ms(), fresh);
    if (credit == 0) {
        return free_bytes;
    }
    const size_t credited = credit > total_bytes - std::min(free_bytes, total_bytes) ? total_bytes : free_bytes + credit;
    if (!logged_release_credit_) {
        logged_release_credit_ = true;
        LOG_INFO("model manager memory on %s: reported free %.2f MB does not show %.2f MB this process just released; counting it as free (SD_VRAM_RELEASE_CREDIT_MS=0 disables)",
                 ggml_backend_name(backend), free_bytes / (1024.0 * 1024.0), credit / (1024.0 * 1024.0));
    } else {
        LOG_DEBUG("model manager memory on %s: reported free %.2f MB, crediting %.2f MB released, not yet reported",
                  ggml_backend_name(backend), free_bytes / (1024.0 * 1024.0), credit / (1024.0 * 1024.0));
    }
    return credited;
}

bool ModelManager::probe_device_allocation(ggml_backend_t backend, size_t bytes) const {
    // SD_VRAM_PROBE_ALLOC=0 keeps a short reading final.
    static const bool enabled = []() {
        const char* value = std::getenv("SD_VRAM_PROBE_ALLOC");
        return value == nullptr || std::string(value) != "0";
    }();
    return enabled && try_device_allocation(backend, bytes);
}

bool ModelManager::release_credit_holds(ggml_backend_t backend, const CapacityCheck& capacity) const {
    if (capacity.release_credit_bytes == 0 ||
        capacity.available_device_bytes - capacity.release_credit_bytes >= capacity.required_device_bytes) {
        return true;
    }
    // The credit decides this check: confirm it once with a real allocation of what is needed.
    auto& credit = release_credit(ggml_backend_get_device(backend));
    if (credit.verified(capacity.required_device_bytes)) {
        return true;
    }
    if (try_device_allocation(backend, capacity.required_device_bytes)) {
        credit.set_verified(capacity.required_device_bytes);
        return true;
    }
    LOG_WARN("model manager: %s could not allocate %.2f MB; not counting %.2f MB of released memory as free",
             ggml_backend_name(backend), capacity.required_device_bytes / (1024.0 * 1024.0),
             capacity.release_credit_bytes / (1024.0 * 1024.0));
    credit.reject();
    return false;
}

bool ModelManager::try_device_allocation(ggml_backend_t backend, size_t bytes) const {
    if (backend == nullptr || bytes == 0 || bytes == SIZE_MAX) {
        return false;
    }
    auto buffer_type = ggml_backend_get_default_buffer_type(backend);
    if (buffer_type == nullptr || ggml_backend_buft_is_host(buffer_type)) {
        return false;
    }
    const size_t max_size = ggml_backend_buft_get_max_size(buffer_type);
    if (max_size != 0 && bytes > max_size) {
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buffer_type, bytes);
    if (buffer == nullptr) {
        return false;
    }
    note_device_release(buffer);
    ggml_backend_buffer_free(buffer);
    return true;
}

ModelManager::CapacityCheck ModelManager::check_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<TensorState*>& states,
    bool log_details) const {
    CapacityCheck result;
    if (request.compute_backend == nullptr || sd_backend_is_cpu(request.compute_backend)) {
        return result;
    }
    auto add             = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
    const size_t missing = compute_backend_alloc_size(states, true);
    // Backend scratch buffers and pipelines are not included in graph measurements.
    size_t safety_margin = 512ULL * 1024ULL * 1024ULL;
#ifdef _WIN32
    if (sd_backend_is(request.compute_backend, "CUDA")) {
        // Avoid WDDM allocation churn when transient buffers compete with reusable staging buffers.
        safety_margin = 1024ULL * 1024ULL * 1024ULL;
    }
#endif
    safety_margin = device_safety_margin(safety_margin, request.scratch_bytes);
    result.required_device_bytes = add(add(request.pending_allocation_bytes, missing), safety_margin);
    result.required_budget_bytes = add(request.runtime_peak_bytes(), missing);
    std::map<ggml_backend_t, size_t> split_devices;
    for (auto state : states) {
        auto placement = split_buffer_devices_.find(split_buffer_type_for(*state));
        if (placement != split_buffer_devices_.end()) {
            for (const auto& entry : placement->second) {
                auto inserted = split_devices.emplace(entry);
                if (!inserted.second && entry.second > 0) {
                    auto& limit = inserted.first->second;
                    limit       = limit == 0 ? entry.second : std::min(limit, entry.second);
                }
            }
        }
    }
    // Split buffers are charged on every participant; a release credit there is not verifiable per device.
    result.split_placement      = !split_devices.empty();
    auto available_device_bytes = [&](ggml_backend_t backend) {
        auto device = ggml_backend_get_device(backend);
        if (device == nullptr) {
            return SIZE_MAX;
        }
        size_t free_bytes = 0, total_bytes = 0;
        // only checks that allocate nothing reuse a reading, so it never predates this owner's growth
        const bool reusable  = request.reuse_device_query && request.pending_allocation_bytes == 0 && missing == 0 &&
                              request.scratch_bytes == 0;
        const auto cache_key = std::make_pair(request.owner_id, device);
        auto cached          = device_query_cache_.find(cache_key);
        bool fresh           = false;
        if (reusable && cached != device_query_cache_.end()) {
            free_bytes  = cached->second.first;
            total_bytes = cached->second.second;
        } else {
            ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
            fresh = true;
            if (reusable) {
                device_query_cache_[cache_key] = {free_bytes, total_bytes};
            } else if (cached != device_query_cache_.end()) {
                device_query_cache_.erase(cached);
            }
        }
        const size_t reported_free = free_bytes;
        if (!result.split_placement) {
            free_bytes = credited_free_bytes(backend, free_bytes, total_bytes, fresh);
        }
        const size_t credit           = free_bytes - reported_free;
        const size_t weights_resident = compute_backend_resident_bytes(backend);
        const size_t other_runtime    = other_runtime_resident_bytes(request.owner_id, backend);
        const size_t resident         = add(weights_resident, add(other_runtime, request.runtime_resident_bytes));
        if (log_details) {
            LOG_WARN("model manager memory on %s: reported free %.2f MB (+%.2f MB released, not yet reported) / total %.2f MB, tracked weights %.2f MB / other runtime %.2f MB / current runtime %.2f MB",
                     ggml_backend_name(backend),
                     reported_free / (1024.0 * 1024.0), (free_bytes - reported_free) / (1024.0 * 1024.0),
                     total_bytes / (1024.0 * 1024.0),
                     weights_resident / (1024.0 * 1024.0), other_runtime / (1024.0 * 1024.0),
                     request.runtime_resident_bytes / (1024.0 * 1024.0));
        }
        if (free_bytes == 0 && total_bytes == 0) {
            return SIZE_MAX;
        }
        // Vulkan's heap budget subtraction can underflow when usage exceeds the budget.
        if (total_bytes > 0 && free_bytes > total_bytes && sd_backend_is(backend, "Vulkan")) {
            if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                return size_t{0};
            }
            // A wrapped report may reflect real pressure; reclaim before accepting the tracked estimate.
            LOG_VERBOSE("ignoring impossible free memory report on %s (%.2f MB free / %.2f MB total), using tracked residency",
                        ggml_backend_name(backend), free_bytes / (1024.0 * 1024.0), total_bytes / (1024.0 * 1024.0));
            free_bytes                   = total_bytes;
            result.wrapped_device_report = true;
        }
        size_t uncredited = free_bytes > credit ? free_bytes - credit : 0;
        if (total_bytes > 0) {
            free_bytes = std::min(free_bytes, resident < total_bytes ? total_bytes - resident : 0);
            uncredited = std::min(uncredited, free_bytes);
        }
        if (backend == request.compute_backend) {
            result.release_credit_bytes = free_bytes - uncredited;
        }
        return free_bytes;
    };
    result.available_device_bytes = available_device_bytes(request.compute_backend);
    struct DropReadingIfNoFit {
        const CapacityCheck& result;
        std::map<std::pair<uintptr_t, ggml_backend_dev_t>, std::pair<size_t, size_t>>& cache;
        uintptr_t owner;
        ~DropReadingIfNoFit() {
            // A failed check leads to reclaiming / evicting; the retries must see fresh readings.
            if (!result.fits()) {
                for (auto it = cache.begin(); it != cache.end();) {
                    it = it->first.first == owner ? cache.erase(it) : std::next(it);
                }
            }
        }
    } drop_reading_if_no_fit{result, device_query_cache_, request.owner_id};
    if (request.max_backend_bytes > 0) {
        const size_t resident         = add(compute_backend_resident_bytes(request.compute_backend),
                                            other_runtime_resident_bytes(request.owner_id, request.compute_backend));
        result.requires_reclamation   = result.requires_reclamation || resident > request.max_backend_bytes;
        result.available_budget_bytes = resident < request.max_backend_bytes
                                            ? request.max_backend_bytes - resident
                                            : 0;
    }
    // GGML exposes only a split buffer's total size, not per-device allocations.
    // Charge that upper bound on every participant instead of undercounting a shard.
    for (const auto& entry : split_devices) {
        result.available_device_bytes = std::min(result.available_device_bytes, available_device_bytes(entry.first));
        if (entry.second > 0) {
            const size_t resident         = add(compute_backend_resident_bytes(entry.first),
                                                other_runtime_resident_bytes(request.owner_id, entry.first));
            result.requires_reclamation   = result.requires_reclamation || resident > entry.second;
            const size_t available        = resident < entry.second ? entry.second - resident : 0;
            result.available_budget_bytes = std::min(result.available_budget_bytes, available);
        }
    }
    return result;
}

DeviceMemoryCapacity ModelManager::inspect_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& params,
    bool log_details) const {
    std::vector<TensorState*> states;
    if (request.compute_backend == nullptr || !resolve_required_tensor_states(params, states, request.compute_backend)) {
        DeviceMemoryCapacity result;
        result.valid = false;
        return result;
    }
    return check_capacity(request, states, log_details);
}

std::vector<WeightResidencyBlock> ModelManager::evictable_compute_backend_blocks(
    ggml_backend_t backend,
    const std::vector<ggml_tensor*>& protected_params) const {
    std::vector<WeightResidencyBlock> result;
    if (backend == nullptr) {
        return result;
    }
    std::vector<TensorState*> protected_list;
    if (!resolve_required_tensor_states(protected_params, protected_list)) {
        return result;
    }
    std::unordered_set<TensorState*> protected_states(protected_list.begin(), protected_list.end());
    for (const auto& entry : prefetch_blocks_) {
        protected_states.insert(entry.second->states.begin(), entry.second->states.end());
    }
    const auto device = ggml_backend_get_device(backend);
    const bool cpu    = sd_backend_is_cpu(backend);
    auto on_device    = [&](ggml_backend_buffer_t buffer) {
        if (buffer == nullptr) {
            return false;
        }
        if (cpu) {
            return ggml_backend_buffer_is_host(buffer);
        }
        if (ggml_backend_buffer_is_host(buffer)) {
            return false;
        }
        const auto type  = ggml_backend_buffer_get_type(buffer);
        const auto split = split_buffer_devices_.find(type);
        if (split != split_buffer_devices_.end()) {
            return std::any_of(split->second.begin(), split->second.end(), [&](const auto& entry) {
                return ggml_backend_get_device(entry.first) == device;
            });
        }
        return ggml_backend_buft_get_device(type) == device;
    };
    auto append = [&](ggml_backend_buffer_t buffer, const std::vector<TensorState*>& states, bool storage) {
        if (!on_device(buffer) || states.empty()) {
            return;
        }
        WeightResidencyBlock candidate;
        candidate.buffer  = buffer;
        candidate.backend = backend;
        candidate.bytes   = ggml_backend_buffer_get_size(buffer);
        for (auto* state : states) {
            if (state == nullptr) {
                continue;
            }
            if (state->pin_count != 0 || protected_states.count(state) != 0) {
                return;
            }
            if (storage) {
                if (state->staged_to_compute_backend) {
                    return;
                }
                if (state->residency_mode != ResidencyMode::Disk) {
                    if (cpu || state->params_backend == nullptr || sd_backend_is_cpu(state->params_backend) ||
                        state->compute_backend != state->params_backend ||
                        state->sources.empty() || state->applied_lora_epoch != UINT64_MAX ||
                        state->split_buffer_type != nullptr || state->tensor->view_src != nullptr) {
                        return;
                    }
                    candidate.requires_demotion = true;
                }
            }
            candidate.tensors.push_back(state->tensor);
            candidate.last_use_epoch = std::max(candidate.last_use_epoch, state->last_use_epoch);
        }
        result.push_back(std::move(candidate));
    };
    for (const auto& block : compute_staging_blocks_) {
        std::vector<TensorState*> states;
        states.reserve(block->staged_tensors.size());
        for (const auto& entry : block->staged_tensors) {
            states.push_back(entry.first);
        }
        append(block->buffer, states, false);
    }
    for (const auto& block : params_storage_blocks_) {
        // Loader-retained mappings cannot be reclaimed by freeing a storage block.
        if (block->mmap_tensor_stores.empty()) {
            append(block->buffer, block->states, true);
        }
    }
    return result;
}

bool ModelManager::evict_compute_backend_block(const WeightResidencyBlock& block) {
    const auto candidates = evictable_compute_backend_blocks(block.backend, {});
    const auto found      = std::find_if(candidates.begin(), candidates.end(), [&](const auto& candidate) {
        return candidate.buffer == block.buffer && candidate.tensors == block.tensors &&
               candidate.requires_demotion == block.requires_demotion;
    });
    if (found == candidates.end()) {
        return false;
    }
    for (auto it = compute_staging_blocks_.begin(); it != compute_staging_blocks_.end(); ++it) {
        if ((*it)->buffer == block.buffer) {
            free_compute_staging_block(**it);
            compute_staging_blocks_.erase(it);
            return true;
        }
    }
    for (auto it = params_storage_blocks_.begin(); it != params_storage_blocks_.end(); ++it) {
        if ((*it)->buffer == block.buffer) {
            if (block.requires_demotion) {
                for (auto* state : (*it)->states) {
                    if (state != nullptr) {
                        state->residency_mode = ResidencyMode::Disk;
                    }
                }
            }
            free_params_storage_block(**it);
            params_storage_blocks_.erase(it);
            return true;
        }
    }
    return false;
}

bool ModelManager::fits_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& required_params) const {
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(required_params, states, request.compute_backend)) {
        return false;
    }
    const auto capacity = check_capacity(request, states);
    if (!capacity.fits()) {
        return false;
    }
    return request.compute_backend == nullptr || release_credit_holds(request.compute_backend, capacity);
}

bool ModelManager::ensure_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& required_params,
    const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
    const std::vector<ggml_tensor*>& protected_params) {
    return execution_engine()->ensure_capacity(*this, request, required_params, preferred_eviction_order, protected_params);
}
