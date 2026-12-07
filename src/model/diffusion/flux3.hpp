#ifndef __SD_MODEL_DIFFUSION_FLUX3_HPP__
#define __SD_MODEL_DIFFUSION_FLUX3_HPP__

#include "core/pe_cache.h"
#include "model/diffusion/flux.hpp"

namespace Flux3 {

    struct Flux3Config {
        int64_t hidden_size = 3072;
        int64_t context_dim = 20480;
        int64_t channels    = 128;
        int64_t mlp_dim     = 9216;
        int heads           = 24;
        int depth           = 5;
        int single_depth    = 28;
        bool flow_map       = false;

        static Flux3Config detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            Flux3Config config;
            int depth = 0, single_depth = 0;
            bool detected = false;
            for (const auto& [name, tensor] : tensors) {
                if (!starts_with(name, prefix + ".")) {
                    continue;
                }
                std::string key = name.substr(prefix.size() + 1);
                if (key == "txt_in.weight") {
                    detected           = true;
                    config.context_dim = tensor.logical_ne0();
                    config.hidden_size = tensor.ne[1];
                } else if (key == "emb_in.image.weight") {
                    config.channels = tensor.logical_ne0();
                } else if (key == "single_blocks.0.mlp_out.weight") {
                    config.mlp_dim = tensor.logical_ne0();
                } else if (key == "ref_time_in.in_layer.weight") {
                    config.flow_map = true;
                }
                if (starts_with(key, "txt_mode_blocks.")) {
                    depth = std::max(depth, atoi(key.substr(16).c_str()) + 1);
                }
                if (starts_with(key, "single_blocks.")) {
                    single_depth = std::max(single_depth, atoi(key.substr(14).c_str()) + 1);
                }
            }
            if (depth > 0)
                config.depth = depth;
            if (single_depth > 0)
                config.single_depth = single_depth;
            config.heads = static_cast<int>(config.hidden_size / 128);
            if (detected) {
                LOG_VERBOSE("flux3: hidden_size = %" PRId64 ", context_dim = %" PRId64 ", depth = %d, single_depth = %d, flow_map = %s",
                            config.hidden_size, config.context_dim, config.depth, config.single_depth, config.flow_map ? "true" : "false");
            }
            return config;
        }
    };

    static ggml_tensor* token_slice(ggml_context* ctx, ggml_tensor* x, int64_t start, int64_t length) {
        return ggml_view_3d(ctx, x, x->ne[0], length, x->ne[2], x->nb[1], x->nb[2], start * x->nb[1]);
    }

    struct Block : public GGMLBlock {
        int heads;

        Block(const Flux3Config& config)
            : heads(config.heads) {
            for (const auto* name : {"q_proj", "k_proj", "v_proj", "attn_out"}) {
                blocks[name] = std::make_shared<Linear>(config.hidden_size, config.hidden_size, false);
            }
            blocks["mlp_in"]  = std::make_shared<Linear>(config.hidden_size, 2 * config.mlp_dim, false);
            blocks["mlp_out"] = std::make_shared<Linear>(config.mlp_dim, config.hidden_size, false);
            blocks["norm"]    = std::make_shared<Flux::QKNorm>(config.hidden_size / heads);
        }

        ggml_tensor* linear(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, x);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::vector<Flux::ModulationOut>& mods, const std::vector<int64_t>& lengths) {
            auto gc            = ctx->ggml_ctx;
            ggml_tensor* x_mod = nullptr;
            int64_t offset     = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                auto part = token_slice(gc, x, offset, lengths[i]);
                part      = Flux::modulate(ctx, ggml_norm(gc, part, 1e-6f), mods[i].shift, mods[i].scale);
                x_mod     = x_mod ? ggml_concat(gc, x_mod, part, 1) : part;
                offset += lengths[i];
            }
            auto split = [&](ggml_tensor* v) {
                return ggml_reshape_4d(gc, v, x->ne[0] / heads, heads, x->ne[1], x->ne[2]);
            };
            auto norm        = std::dynamic_pointer_cast<Flux::QKNorm>(blocks["norm"]);
            auto q           = norm->query_norm(ctx, split(linear(ctx, "q_proj", x_mod)));
            auto k           = norm->key_norm(ctx, split(linear(ctx, "k_proj", x_mod)));
            auto v           = split(linear(ctx, "v_proj", x_mod));
            auto attn        = Rope::attention(ctx, q, k, v, pe, nullptr);
            auto mlp         = ggml_ext_silu_act(ctx, linear(ctx, "mlp_in", x_mod));
            auto update      = ggml_add(gc, linear(ctx, "attn_out", attn), linear(ctx, "mlp_out", mlp));
            ggml_tensor* out = nullptr;
            offset           = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                auto part = ggml_mul(gc, token_slice(gc, update, offset, lengths[i]), mods[i].gate);
                part      = ggml_add(gc, token_slice(gc, x, offset, lengths[i]), part);
                out       = out ? ggml_concat(gc, out, part, 1) : part;
                offset += lengths[i];
            }
            return out;
        }
    };

    struct Model : public GGMLBlock {
        // Time embeddings and modulations are read by every block: one cut group computes them once.
        static constexpr const char* MOD_GROUP = "flux3.modulation";
        Flux3Config config;

        Model(const Flux3Config& config)
            : config(config) {
            blocks["txt_in"]  = std::make_shared<Linear>(config.context_dim, config.hidden_size, false);
            blocks["time_in"] = std::make_shared<Flux::MLPEmbedder>(256, config.hidden_size, false);
            if (config.flow_map) {
                blocks["ref_time_in"] = std::make_shared<Flux::MLPEmbedder>(256, config.hidden_size, false);
            }
            for (const std::string mode : {"image", "image_cond", "txt"}) {
                blocks["early_stream_modulations." + mode]  = std::make_shared<Flux::Modulation>(config.hidden_size, false, false);
                blocks["single_stream_modulations." + mode] = std::make_shared<Flux::Modulation>(config.hidden_size, false, false);
                const std::string base                      = mode == "txt" ? "txt_mode_blocks." : "content_mode_blocks." + mode + ".";
                for (int i = 0; i < config.depth; ++i) {
                    blocks[base + std::to_string(i)] = std::make_shared<Block>(config);
                }
                if (mode != "txt") {
                    blocks["emb_in." + mode] = std::make_shared<Linear>(config.channels, config.hidden_size, false);
                }
            }
            for (int i = 0; i < config.single_depth; ++i) {
                blocks["single_blocks." + std::to_string(i)] = std::make_shared<Block>(config);
            }
            blocks["final_layer.image"] = std::make_shared<Flux::LastLayer>(config.hidden_size, 1, config.channels, false, false);
        }

        ggml_tensor* time_vec(GGMLRunnerContext* ctx, ggml_tensor* t) {
            auto time_in = std::dynamic_pointer_cast<Flux::MLPEmbedder>(blocks["time_in"]);
            return time_in->forward(ctx, ggml_ext_timestep_embedding(ctx, t, 256, 10000, 1000.f));
        }

        // Input projection + early mode blocks of one stream; ``offset`` = its first token in ``pe``.
        ggml_tensor* early_stream(GGMLRunnerContext* ctx, const std::string& mode, ggml_tensor* input, ggml_tensor* vec, ggml_tensor* pe, int64_t offset) {
            const std::string base = mode == "txt" ? "txt_mode_blocks." : "content_mode_blocks." + mode + ".";
            const int64_t length   = input->ne[1];
            auto early             = std::dynamic_pointer_cast<Flux::Modulation>(blocks["early_stream_modulations." + mode])->forward(ctx, vec)[0];
            sd::ggml_graph_cut::mark_graph_cut(early.shift->view_src, MOD_GROUP, "early." + mode);
            auto h       = std::dynamic_pointer_cast<Linear>(blocks[mode == "txt" ? "txt_in" : "emb_in." + mode])->forward(ctx, input);
            auto mode_pe = ggml_view_4d(ctx->ggml_ctx, pe, 2, 2, 64, length, pe->nb[1], pe->nb[2], pe->nb[3], offset * pe->nb[3]);
            for (int i = 0; i < config.depth; ++i) {
                h = std::dynamic_pointer_cast<Block>(blocks[base + std::to_string(i)])->forward(ctx, h, mode_pe, {early}, {length});
                if (i + 1 < config.depth) {
                    sd::ggml_graph_cut::mark_graph_cut(h, "flux3." + base + std::to_string(i), "h");
                }
            }
            return h;
        }

        // text / reference may be null when ``cached_txt`` / ``cached_ref`` (a stored early stream) stands in.
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* image,
                             ggml_tensor* text,
                             ggml_tensor* reference,
                             ggml_tensor* timestep,
                             ggml_tensor* zero,
                             ggml_tensor* target,
                             ggml_tensor* pe,
                             ggml_tensor* cached_txt = nullptr,
                             ggml_tensor* cached_ref = nullptr) {
            auto gc             = ctx->ggml_ctx;
            const int64_t width = image->ne[0], height = image->ne[1];
            auto image_vec = time_vec(ctx, timestep);
            auto clean_vec = time_vec(ctx, zero);
            if (config.flow_map) {
                auto ref_time = std::dynamic_pointer_cast<Flux::MLPEmbedder>(blocks["ref_time_in"]);
                auto ref_vec  = ref_time->forward(ctx, ggml_ext_timestep_embedding(ctx, target, 256, 10000, 1000.f));
                image_vec     = ggml_add(gc, image_vec, ref_vec);
                clean_vec     = ggml_add(gc, clean_vec, ref_vec);
            }
            sd::ggml_graph_cut::mark_graph_cut(image_vec, MOD_GROUP, "image_vec");
            std::vector<std::string> modes{"image"};
            std::vector<ggml_tensor*> inputs{DiT::patchify(ctx, image, 1, 1)};
            std::vector<ggml_tensor*> cached{nullptr};
            if (reference || cached_ref) {
                modes.push_back("image_cond");
                inputs.push_back(reference);
                cached.push_back(cached_ref);
            }
            modes.push_back("txt");
            inputs.push_back(text);
            cached.push_back(cached_txt);
            std::vector<Flux::ModulationOut> single_mods;
            std::vector<int64_t> lengths;
            ggml_tensor* joint = nullptr;
            int64_t offset     = 0;
            for (size_t m = 0; m < modes.size(); ++m) {
                const auto& mode = modes[m];
                auto vec         = m == 0 ? image_vec : clean_vec;
                single_mods.push_back(std::dynamic_pointer_cast<Flux::Modulation>(blocks["single_stream_modulations." + mode])->forward(ctx, vec)[0]);
                sd::ggml_graph_cut::mark_graph_cut(single_mods.back().shift->view_src, MOD_GROUP, "single." + mode);
                auto h = cached[m] ? cached[m] : early_stream(ctx, mode, inputs[m], vec, pe, offset);
                lengths.push_back(h->ne[1]);
                const std::string base = mode == "txt" ? "txt_mode_blocks." : "content_mode_blocks." + mode + ".";
                joint                  = joint ? ggml_concat(gc, joint, h, 1) : h;
                sd::ggml_graph_cut::mark_graph_cut(joint, "flux3." + base + "joint", "joint");
                offset += lengths.back();
            }
            for (int i = 0; i < config.single_depth; ++i) {
                joint = std::dynamic_pointer_cast<Block>(blocks["single_blocks." + std::to_string(i)])->forward(ctx, joint, pe, single_mods, lengths);
                sd::ggml_graph_cut::mark_graph_cut(joint, "flux3.single_blocks." + std::to_string(i), "joint");
            }
            auto out = std::dynamic_pointer_cast<Flux::LastLayer>(blocks["final_layer.image"])->forward(ctx, token_slice(gc, joint, 0, lengths[0]), image_vec);
            return DiT::unpatchify(ctx, out, height, width, 1, 1);
        }
    };

    struct Flux3Runner : public DiffusionModelRunner {
        sd::PECache pe_cache_;
        Flux3Config config;
        Model model;
        sd::Tensor<float> zero = sd::Tensor<float>::zeros({1});

        Flux3Runner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(Flux3Config::detect_from_weights(tensors, prefix)),
              model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "flux3"; }
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& params) override {
            if (params.ref_latents && params.ref_image_params.pass_to_dit && params.ref_latents->size() > 10) {
                LOG_ERROR("FLUX.3 supports at most 10 reference images");
                return {};
            }
            const auto* extra = diffusion_extra_as<Flux3DiffusionExtra>(params);
            GGML_ASSERT(params.x && params.context && params.timesteps);
            GGML_ASSERT(!config.flow_map || extra->target_timestep);
            const auto& x_shape       = params.x->shape();
            const auto& context_shape = params.context->shape();
            GGML_ASSERT(x_shape.size() >= 2 && (x_shape.size() < 4 || x_shape[3] == 1));
            const int64_t text_tokens = context_shape.size() > 1 ? context_shape[1] : 1;
            int64_t text_batch        = 1;
            for (size_t i = 2; i < context_shape.size(); ++i) {
                text_batch *= context_shape[i];
            }
            GGML_ASSERT(text_batch == 1);
            const bool use_refs = params.ref_latents && params.ref_image_params.pass_to_dit && !params.ref_latents->empty();
            std::vector<std::vector<int64_t>> ref_shapes;
            int64_t ref_tokens = 0;
            if (use_refs) {
                for (const auto& ref : *params.ref_latents) {
                    GGML_ASSERT(ref.dim() >= 2);
                    ref_shapes.push_back({ref.shape()[0], ref.shape()[1]});
                    ref_tokens += ref.shape()[0] * ref.shape()[1];
                }
            }
            auto make_pe = [&]() {
                sd::PECacheKey pe_key("flux3.pe");
                pe_key.add(std::vector<int64_t>{x_shape[0], x_shape[1]}).add(context_shape).add(ref_shapes.size());
                for (const auto& shape : ref_shapes) {
                    pe_key.add(shape);
                }
                pe_key.add(circular_x_enabled).add(circular_y_enabled);
                return make_input(pe_cache_.get_or_create(pe_key, [&]() {
                    Rope::Embedding embedding;
                    auto append_image = [&](int64_t w, int64_t h, float index) {
                        embedding.positions.append_image(static_cast<int>(h), static_cast<int>(w), 1, 0.5f, 0.5f);
                        for (int64_t y = 0; y < h; ++y) {
                            for (int64_t x = 0; x < w; ++x) {
                                embedding.ids.push_back({0.f, y * 0.5f, x * 0.5f, index});
                            }
                        }
                    };
                    append_image(x_shape[0], x_shape[1], 0.f);
                    for (size_t i = 0; i < ref_shapes.size(); ++i) {
                        append_image(ref_shapes[i][0], ref_shapes[i][1], -float(i + 1));
                    }
                    for (int64_t i = 0; i < text_tokens; ++i) {
                        embedding.ids.push_back({0.f, 0.f, 0.f, static_cast<float>(i)});
                    }
                    embedding.positions.append_tokens(text_tokens);
                    embedding.values     = Rope::embed_nd(embedding.ids, 1, 10000.f, {32, 32, 32, 32}, embedding.layout, &embedding.frequencies);
                    auto values          = finish_rope_pe(std::move(embedding));
                    const int64_t tokens = static_cast<int64_t>(values.size() / 256);
                    return sd::Tensor<float>({2, 2, 64, tokens}, std::move(values));
                }));
            };
            auto make_references = [&](GGMLRunnerContext* ctx) {
                ggml_tensor* references = nullptr;
                for (const auto& ref : *params.ref_latents) {
                    auto r     = DiT::patchify(ctx, make_input(ref), 1, 1);
                    references = references ? ggml_concat(compute_ctx, references, r, 1) : r;
                }
                return references;
            };

            // Without flow_map the txt and image_cond streams read only the prompt / reference latents and the
            // timestep-0 embedding, so they are computed once per sampling run (cond and uncond apart) in a graph
            // of their own and loaded by every step after. With flow_map the target timestep enters clean_vec.
            TextBranchCache txt_cache, ref_cache;
            if (!config.flow_map) {
                const std::vector<int64_t> pe_fields{circular_x_enabled ? 1 : 0, circular_y_enabled ? 1 : 0};
                txt_cache = plan_text_branch_cache("flux3.txt", *params.context, pe_fields, config.hidden_size, text_tokens);
                if (use_refs) {
                    std::string ref_prefix = "flux3.image_cond";
                    for (size_t i = 1; i < params.ref_latents->size(); ++i) {
                        ref_prefix += "+" + sd::text_branch_cache_name("r", (*params.ref_latents)[i]);
                    }
                    ref_cache = plan_text_branch_cache(ref_prefix, params.ref_latents->front(), pe_fields, config.hidden_size, ref_tokens);
                }
            }
            const bool store_txt = txt_cache.mode == TextBranchCache::Mode::STORE;
            const bool store_ref = ref_cache.mode == TextBranchCache::Mode::STORE;
            if (store_txt || store_ref) {
                // A separate graph: the stored tensors are graph outputs, so in the step graph they would stay
                // allocated through every later block and grow its compute buffer.
                auto get_store_graph = [&]() {
                    auto gf                    = new_graph_custom(FLUX_GRAPH_SIZE);
                    auto runner_ctx            = get_context(gf);
                    auto pe                    = make_pe();
                    auto clean_vec             = model.time_vec(&runner_ctx, make_input(zero));
                    const int64_t image_tokens = x_shape[0] * x_shape[1];
                    if (store_ref) {
                        auto h = model.early_stream(&runner_ctx, "image_cond", make_references(&runner_ctx), clean_vec, pe, image_tokens);
                        runner_ctx.persist_cache_tensor(ref_cache.name, h);
                    }
                    if (store_txt) {
                        auto h = model.early_stream(&runner_ctx, "txt", make_input(*params.context), clean_vec, pe, image_tokens + ref_tokens);
                        runner_ctx.persist_cache_tensor(txt_cache.name, h);
                    }
                    return gf;
                };
                GGMLRunner::compute(get_store_graph, n_threads, false, true);
                for (auto* cache : {&txt_cache, &ref_cache}) {
                    if (cache->mode == TextBranchCache::Mode::STORE) {
                        cache->mode = get_cache_tensor_by_name(cache->name) ? TextBranchCache::Mode::REUSE : TextBranchCache::Mode::OFF;
                    }
                }
            }

            auto get_graph = [&]() {
                auto gf                 = new_graph_custom(FLUX_GRAPH_SIZE);
                auto runner_ctx         = get_context();
                const bool reuse_txt    = txt_cache.mode == TextBranchCache::Mode::REUSE;
                const bool reuse_ref    = ref_cache.mode == TextBranchCache::Mode::REUSE;
                ggml_tensor* cached_txt = reuse_txt ? runner_ctx.load_cache_tensor(txt_cache.name) : nullptr;
                ggml_tensor* cached_ref = reuse_ref ? runner_ctx.load_cache_tensor(ref_cache.name) : nullptr;
                GGML_ASSERT(reuse_txt == (cached_txt != nullptr) && reuse_ref == (cached_ref != nullptr));
                auto out = model.forward(&runner_ctx, make_input(*params.x), reuse_txt ? nullptr : make_input(*params.context),
                                         use_refs && !reuse_ref ? make_references(&runner_ctx) : nullptr, make_input(*params.timesteps), make_input(zero),
                                         config.flow_map ? make_input(*extra->target_timestep) : nullptr, make_pe(), cached_txt, cached_ref);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), params.x->dim());
        }
    };

}  // namespace Flux3

#endif  // __SD_MODEL_DIFFUSION_FLUX3_HPP__
