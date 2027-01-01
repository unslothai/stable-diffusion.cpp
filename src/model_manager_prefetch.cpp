#include "model_manager.h"

#include <algorithm>
#include <system_error>
#include <unordered_set>
#include <utility>

#include "core/ggml_extend_backend.h"
#include "core/host_memory.h"
#include "core/util.h"

ggml_backend_t ModelManager::prefetch_backend_for(ggml_backend_t compute_backend) {
    auto existing = prefetch_backends_.find(compute_backend);
    if (existing != prefetch_backends_.end()) {
        return existing->second;
    }
    if (compute_backend == nullptr) {
        return nullptr;
    }

    ggml_backend_dev_t device = ggml_backend_get_device(compute_backend);
    if (device == nullptr || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return nullptr;
    }
    ggml_backend_t transfer_backend = ggml_backend_dev_init(device, nullptr);
    if (transfer_backend == nullptr) {
        LOG_WARN("model manager failed to create a prefetch backend for %s",
                 ggml_backend_name(compute_backend));
    }
    prefetch_backends_[compute_backend] = transfer_backend;
    return transfer_backend;
}

void ModelManager::synchronize_prefetch_block(PrefetchBlock& block) {
    if (block.event != nullptr) {
        ggml_backend_event_synchronize(block.event);
        ggml_backend_event_free(block.event);
        block.event = nullptr;
    } else if (block.submitted && block.transfer_backend != nullptr) {
        ggml_backend_synchronize(block.transfer_backend);
    }
    block.transfer_backend = nullptr;
}

void ModelManager::free_prefetch_block(PrefetchBlock& block) {
    synchronize_prefetch_block(block);
    for (auto& staging_block : block.staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        staging_block->staged_tensors.clear();
        if (staging_block->buffer != nullptr) {
            note_device_release(staging_block->buffer);
            ggml_backend_buffer_free(staging_block->buffer);
            staging_block->buffer = nullptr;
        }
        if (staging_block->staging_ctx != nullptr) {
            ggml_free(staging_block->staging_ctx);
            staging_block->staging_ctx = nullptr;
        }
    }
    block.staging_blocks.clear();
}

bool ModelManager::populate_prefetch_block(PrefetchBlock& block) {
    if (block.states.empty() || block.compute_backend == nullptr) {
        return false;
    }

    block.transfer_backend = prefetch_backend_for(block.compute_backend);
    if (block.transfer_backend == nullptr) {
        return false;
    }

    for (TensorState* state : block.states) {
        if (state == nullptr || state->tensor == nullptr ||
            state->tensor->buffer == nullptr || state->tensor->data == nullptr ||
            state->params_backend == nullptr || state->staged_to_compute_backend ||
            state->pin_count > 0) {
            return false;
        }
    }

    ggml_backend_buffer_type_t buffer_type =
        ggml_backend_get_default_buffer_type(block.compute_backend);
    if (buffer_type == nullptr) {
        return false;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
    size_t backend_limit   = ggml_backend_buft_get_max_size(buffer_type);
    if (!ggml_backend_buft_is_host(buffer_type) &&
        (backend_limit == 0 || backend_limit > MAX_RESIDENCY_BLOCK_BYTES)) {
        backend_limit = MAX_RESIDENCY_BLOCK_BYTES;
    }

    auto allocate_chunk = [&](const std::vector<TensorState*>& chunk) -> bool {
        if (chunk.empty()) {
            return true;
        }
        ggml_init_params init_params;
        init_params.mem_size      = chunk.size() * ggml_tensor_overhead();
        init_params.mem_buffer    = nullptr;
        init_params.no_alloc      = true;
        ggml_context* staging_ctx = ggml_init(init_params);
        if (staging_ctx == nullptr) {
            return false;
        }

        auto staging_block             = std::make_unique<ComputeStagingBlock>();
        staging_block->compute_backend = block.compute_backend;
        staging_block->staging_ctx     = staging_ctx;
        staging_block->staged_tensors.reserve(chunk.size());
        for (TensorState* state : chunk) {
            ggml_tensor* staging_tensor = ggml_dup_tensor(staging_ctx, state->tensor);
            ggml_set_name(staging_tensor, state->tensor->name);
            if (ggml_backend_buffer_is_host(state->tensor->buffer) &&
                (!ggml_is_contiguous(state->tensor) || !ggml_is_contiguous(staging_tensor) ||
                 ggml_nbytes(state->tensor) != ggml_nbytes(staging_tensor))) {
                ggml_free(staging_ctx);
                staging_block->staging_ctx = nullptr;
                return false;
            }
            staging_block->staged_tensors.push_back({state, staging_tensor});
        }
        staging_block->buffer =
            ggml_backend_alloc_ctx_tensors_from_buft(staging_ctx, buffer_type);
        if (staging_block->buffer == nullptr) {
            ggml_free(staging_ctx);
            staging_block->staging_ctx = nullptr;
            return false;
        }
        ggml_backend_buffer_set_usage(staging_block->buffer,
                                      GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        block.staging_blocks.push_back(std::move(staging_block));
        return true;
    };

    std::vector<TensorState*> chunk;
    size_t chunk_size = 0;
    for (TensorState* state : block.states) {
        const size_t tensor_size = GGML_PAD(
            ggml_backend_buft_get_alloc_size(buffer_type, state->tensor), alignment);
        if (!chunk.empty() && backend_limit > 0 &&
            tensor_size > backend_limit - std::min(chunk_size, backend_limit)) {
            if (!allocate_chunk(chunk)) {
                return false;
            }
            chunk.clear();
            chunk_size = 0;
        }
        chunk.push_back(state);
        chunk_size = tensor_size > SIZE_MAX - chunk_size ? SIZE_MAX : chunk_size + tensor_size;
    }
    if (!allocate_chunk(chunk)) {
        return false;
    }

    return true;
}

void ModelManager::submit_prefetched_params(uintptr_t owner_id) {
    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end() || existing->second->submitted) {
        return;
    }
    auto& block     = *existing->second;
    block.submitted = true;
    for (const auto& staging_block : block.staging_blocks) {
        for (const auto& pair : staging_block->staged_tensors) {
            TensorState* state          = pair.first;
            ggml_tensor* staging_tensor = pair.second;
            if (ggml_backend_buffer_is_host(state->tensor->buffer)) {
                ggml_backend_tensor_set_async(block.transfer_backend,
                                              staging_tensor,
                                              state->tensor->data,
                                              0,
                                              ggml_nbytes(state->tensor));
            } else {
                ggml_backend_tensor_copy_async(state->params_backend,
                                               block.transfer_backend,
                                               state->tensor,
                                               staging_tensor);
            }
        }
    }

    ggml_backend_dev_t device = ggml_backend_get_device(block.transfer_backend);
    block.event               = ggml_backend_event_new(device);
    if (block.event != nullptr) {
        ggml_backend_event_record(block.event, block.transfer_backend);
    }

    size_t total_size = 0;
    for (const auto& staging_block : block.staging_blocks) {
        if (staging_block != nullptr && staging_block->buffer != nullptr) {
            const size_t buffer_size = ggml_backend_buffer_get_size(staging_block->buffer);
            total_size               = buffer_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + buffer_size;
        }
    }
    LOG_DEBUG("model manager queued segment prefetch (%6.2f MB, %zu tensors) to %s",
              total_size / (1024.f * 1024.f),
              block.states.size(),
              ggml_backend_name(block.compute_backend));
}

WeightPrefetchResult ModelManager::prefetch_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors) {
    auto result = prepare_prefetch_params(owner_id, tensors);
    if (result == WeightPrefetchResult::Scheduled) {
        submit_prefetched_params(owner_id);
    }
    return result;
}

WeightPrefetchResult ModelManager::prepare_prefetch_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return WeightPrefetchResult::AlreadyResident;
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return WeightPrefetchResult::Failed;
    }

    std::vector<TensorState*> states;
    states.reserve(required_states.size());
    ggml_backend_t compute_backend = nullptr;
    bool needs_synchronous_load    = false;
    for (TensorState* state : required_states) {
        if (state == nullptr || should_ignore(*state) ||
            is_optional_missing_tensor(state->name)) {
            continue;
        }
        if (state->usage_op == GGML_OP_CUSTOM || state->compute_backend == state->params_backend) {
            needs_synchronous_load = needs_synchronous_load ||
                                     !state->loaded_to_params_backend;
            continue;
        }
        if (state->staged_to_compute_backend || state->pin_count > 0) {
            continue;
        }
        // Split buffers cannot use the primary device's asynchronous upload path.
        if (split_buffer_type_for(*state) != nullptr) {
            return WeightPrefetchResult::Unsupported;
        }
        if (compute_backend == nullptr) {
            compute_backend = state->compute_backend;
        } else if (compute_backend != state->compute_backend) {
            return WeightPrefetchResult::Failed;
        }
        states.push_back(state);
    }
    if (states.empty()) {
        return needs_synchronous_load ? WeightPrefetchResult::Unsupported
                                      : WeightPrefetchResult::AlreadyResident;
    }
    if (compute_backend == nullptr || sd_backend_is_cpu(compute_backend)) {
        return WeightPrefetchResult::Unsupported;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    ggml_backend_dev_props compute_props{};
    if (compute_device == nullptr) {
        return WeightPrefetchResult::Unsupported;
    }
    ggml_backend_dev_get_props(compute_device, &compute_props);
    if (!compute_props.caps.async) {
        return WeightPrefetchResult::Unsupported;
    }
    clear_prefetched_params(owner_id);
    if (!load_tensors_to_params_backend(states)) {
        return WeightPrefetchResult::Failed;
    }

    auto block             = std::make_unique<PrefetchBlock>();
    block->states          = std::move(states);
    block->compute_backend = compute_backend;
    if (!populate_prefetch_block(*block)) {
        free_prefetch_block(*block);
        return WeightPrefetchResult::Failed;
    }
    prefetch_blocks_[owner_id] = std::move(block);
    return WeightPrefetchResult::Scheduled;
}

bool ModelManager::activate_prefetched_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors) {
    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return false;
    }

    const bool already_staged = std::all_of(
        required_states.begin(),
        required_states.end(),
        [&](TensorState* state) {
            return state == nullptr || should_ignore(*state) ||
                   is_optional_missing_tensor(state->name) ||
                   state->usage_op == GGML_OP_CUSTOM ||
                   state->compute_backend == state->params_backend ||
                   state->staged_to_compute_backend;
        });
    if (already_staged) {
        clear_prefetched_params(owner_id);
        return true;
    }

    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end()) {
        return false;
    }
    submit_prefetched_params(owner_id);
    std::unique_ptr<PrefetchBlock> block = std::move(existing->second);
    prefetch_blocks_.erase(existing);
    synchronize_prefetch_block(*block);

    for (const auto& staging_block : block->staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        for (const auto& pair : staging_block->staged_tensors) {
            TensorState* state          = pair.first;
            ggml_tensor* staging_tensor = pair.second;
            if (state == nullptr || state->tensor == nullptr || staging_tensor == nullptr ||
                state->staged_to_compute_backend || state->pin_count > 0) {
                free_prefetch_block(*block);
                return false;
            }
        }
    }
    const uint64_t use_epoch = ++residency_epoch_;
    for (auto& staging_block : block->staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        for (auto& pair : staging_block->staged_tensors) {
            TensorState* state          = pair.first;
            ggml_tensor* staging_tensor = pair.second;
            std::swap(state->tensor->buffer, staging_tensor->buffer);
            std::swap(state->tensor->data, staging_tensor->data);
            std::swap(state->tensor->extra, staging_tensor->extra);
            state->staged_to_compute_backend = true;
            state->last_use_epoch            = use_epoch;
        }
        compute_staging_blocks_.push_back(std::move(staging_block));
    }
    block->staging_blocks.clear();
    return true;
}

void ModelManager::clear_prefetched_params(uintptr_t owner_id) {
    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end()) {
        return;
    }
    std::unique_ptr<PrefetchBlock> block = std::move(existing->second);
    prefetch_blocks_.erase(existing);
    free_prefetch_block(*block);
}

void ModelManager::clear_all_prefetched_params() {
    for (auto& entry : prefetch_blocks_) {
        free_prefetch_block(*entry.second);
    }
    prefetch_blocks_.clear();
}

void ModelManager::release_prefetch() {
    clear_all_prefetched_params();
    for (auto& entry : prefetch_backends_) {
        if (entry.second != nullptr) {
            ggml_backend_free(entry.second);
        }
    }
    prefetch_backends_.clear();
}

// Ported from leejet/stable-diffusion.cpp #2553 (multi-segment weight prefetch).
static constexpr size_t FILE_READ_AHEAD_BYTES   = 8ULL * 1024ULL * 1024ULL * 1024ULL;
static constexpr int64_t FILE_READ_HOST_MARGIN = 2LL * 1024LL * 1024LL * 1024LL;

static size_t add_bytes(size_t a, size_t b) {
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

bool ModelManager::finish_file_reads(const std::vector<TensorState*>* states, bool free_failed, bool cancel) {
    if (file_read_jobs_.empty()) {
        return true;
    }
    // Detach first: freeing failed blocks below re-enters through free_params_storage_block.
    std::vector<std::unique_ptr<FileReadJob>> done;
    for (auto it = file_read_jobs_.begin(); it != file_read_jobs_.end();) {
        bool wanted = states == nullptr;
        for (size_t i = 0; !wanted && i < states->size(); ++i) {
            auto found = file_read_states_.find((*states)[i]);
            wanted     = found != file_read_states_.end() && found->second == it->get();
        }
        if (wanted) {
            done.push_back(std::move(*it));
            it = file_read_jobs_.erase(it);
        } else {
            ++it;
        }
    }
    // Drop all of them before waiting on the active one, or the worker would start the next meanwhile.
    std::unordered_set<const FileReadJob*> dropped;
    for (auto& job : done) {
        if (cancel && job->ticket.cancel()) {
            dropped.insert(job.get());
        }
    }
    bool ok = true;
    std::vector<ParamsStorageBlock*> failed_blocks;
    for (auto& job : done) {
        const bool cancelled = dropped.count(job.get()) != 0;
        bool read            = false;
        try {
            read = !cancelled && job->ticket.wait();
        } catch (const std::exception& e) {
            LOG_WARN("model manager background weight read failed: %s", e.what());
        } catch (...) {
            LOG_WARN("model manager background weight read failed");
        }
        job->ticket.reset();
        if (read && job->lock_failed) {
            warn_params_not_locked();
        }
        for (TensorState* state : job->states) {
            file_read_states_.erase(state);
            if (read && state != nullptr) {
                state->loaded_to_params_backend = true;
            }
        }
        if (!read) {
            if (!cancelled) {
                LOG_WARN("model manager background read of %zu tensors failed; they will load on use", job->states.size());
            }
            ok = false;
            if (free_failed) {
                failed_blocks.insert(failed_blocks.end(), job->storage_blocks.begin(), job->storage_blocks.end());
            }
        }
    }
    for (ParamsStorageBlock* block : failed_blocks) {
        if (std::any_of(params_storage_blocks_.begin(), params_storage_blocks_.end(),
                        [&](const auto& owned) { return owned.get() == block; })) {
            free_params_storage_block(*block);
            erase_params_storage_block(block);
        }
    }
    return ok;
}

void ModelManager::cancel_param_reads() {
    finish_file_reads(nullptr, true, true);
    file_read_queue_.reset();
}

WeightReadResult ModelManager::schedule_param_reads(const std::vector<ggml_tensor*>& tensors, size_t* scheduled_bytes) {
    if (scheduled_bytes != nullptr) {
        *scheduled_bytes = 0;
    }
    // imatrix collection updates the statistics weight conversion reads; keep reads on demand then.
    if (prefetch_disabled_ || enable_mmap_ || tensors.empty() || sd_get_backend_eval_callback() != nullptr) {
        return WeightReadResult::Nothing;
    }
    std::vector<TensorState*> done;
    for (const auto& job : file_read_jobs_) {
        if (!job->ticket.pending()) {
            done.insert(done.end(), job->states.begin(), job->states.end());
        }
    }
    if (!done.empty()) {
        finish_file_reads(&done);
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return WeightReadResult::Nothing;
    }
    std::vector<TensorState*> states;
    std::unordered_set<const ggml_tensor*> seen;
    size_t bytes = 0;
    for (TensorState* state : required_states) {
        if (state == nullptr || state->tensor == nullptr || should_ignore(*state) ||
            is_optional_missing_tensor(state->name)) {
            continue;
        }
        if (state->loaded_to_params_backend || file_read_states_.count(state) != 0 ||
            state->residency_mode != ResidencyMode::ParamBackend || state->params_follow_compute_backend ||
            state->split_buffer_type != nullptr || state->tensor->view_src != nullptr ||
            state->tensor->data != nullptr || state->tensor->buffer != nullptr || state->pin_count > 0 ||
            state->compute_backend == nullptr || state->compute_backend == state->params_backend ||
            sd_backend_is_cpu(state->compute_backend) || state->usage_op == GGML_OP_CUSTOM) {
            continue;
        }
        ggml_backend_buffer_type_t buft = params_buffer_type_for(*state);
        if (buft == nullptr || !ggml_backend_buft_is_host(buft)) {
            continue;
        }
        if (!state->metadata_validated) {
            if (!validate_tensor(*state)) {
                continue;
            }
            state->metadata_validated = true;
        }
        if (!seen.insert(state->tensor).second) {
            continue;
        }
        states.push_back(state);
        bytes = add_bytes(bytes, ggml_nbytes(state->tensor));
    }
    if (states.empty()) {
        return WeightReadResult::Nothing;
    }

    size_t in_flight = 0;
    for (const auto& job : file_read_jobs_) {
        in_flight = add_bytes(in_flight, job->bytes);
    }
    // With nothing in flight, admit a read even if it alone exceeds the window.
    if (in_flight > 0 && add_bytes(in_flight, bytes) > FILE_READ_AHEAD_BYTES) {
        return WeightReadResult::Full;
    }
    // Buffers of reads still in flight are allocated but may not be resident yet.
    const int64_t available = sd_available_host_memory_bytes();
    if (available >= 0 && (int64_t)add_bytes(in_flight, bytes) + FILE_READ_HOST_MARGIN > available) {
        return WeightReadResult::Full;
    }

    std::vector<ParamsStorageBlock*> created_storage_blocks;
    if (!alloc_params_buffers(states, created_storage_blocks)) {
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr) {
                free_params_storage_block(*block);
                erase_params_storage_block(block);
            }
        }
        return WeightReadResult::Full;
    }

    {
        // Build the loader's file table here so the worker only reads it. A busy worker means it is
        // already built: loader changes drain the queue first.
        std::unique_lock<std::recursive_mutex> lock(file_read_mutex_, std::try_to_lock);
        if (lock.owns_lock()) {
            model_loader_.process_model_files(enable_mmap_, writable_mmap_);
        }
    }
    auto job            = std::make_unique<FileReadJob>();
    job->states         = std::move(states);
    job->storage_blocks = std::move(created_storage_blocks);
    job->bytes          = bytes;
    FileReadJob* raw    = job.get();
    if (file_read_queue_ == nullptr) {
        file_read_queue_ = std::make_unique<sd::weights::FileReadQueue>();
    }
    std::vector<TensorState*> read_states        = raw->states;
    std::vector<ParamsStorageBlock*> read_blocks = raw->storage_blocks;
    // No logging on the worker: a log callback may dispatch to the thread waiting on this read.
    try {
        raw->ticket = file_read_queue_->enqueue([this, raw, read_states, read_blocks]() {
            if (!load_tensors(read_states, false)) {
                return false;
            }
            raw->lock_failed = !lock_params_storage_blocks(read_blocks);
            return true;
        });
    } catch (const std::system_error& e) {
        LOG_WARN("model manager cannot start the background read thread: %s", e.what());
        return WeightReadResult::Full;
    }
    for (TensorState* state : raw->states) {
        file_read_states_[state] = raw;
    }
    file_read_jobs_.push_back(std::move(job));
    if (scheduled_bytes != nullptr) {
        *scheduled_bytes = bytes;
    }
    LOG_DEBUG("model manager queued a background read of %zu tensors (%6.2f MB)",
              raw->states.size(), bytes / (1024.f * 1024.f));
    return WeightReadResult::Scheduled;
}
