// ggml-patches/0093: a graph runs in the memory plan of another graph with as many nodes only if nothing that it still reads is written over.
// Links ggml-base. With GGML_ALLOC_CHECK_GRAPH=0 the first case must fail: that is how ggml behaves without the patch.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <vector>

struct graph_builder {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner;
    ggml_context * ctx;
    ggml_cgraph * graph;

    graph_builder() : owner(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free), ctx(owner.get()), graph(ggml_new_graph(ctx)) {}

    ggml_tensor * input(int64_t n) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_input(t);
        return t;
    }

    ggml_tensor * node(ggml_tensor * t) {
        ggml_build_forward_expand(graph, t);
        return t;
    }

    ggml_tensor * output(ggml_tensor * t) {
        ggml_set_output(t);
        return node(t);
    }
};

static const ggml_tensor * root(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// The name of the first tensor that is written over before its last reader, or before the end if it is a result; nullptr if there is none.
static const char * overwritten(ggml_cgraph * graph) {
    std::vector<const ggml_tensor *> all(graph->leafs, graph->leafs + graph->n_leafs);
    all.insert(all.end(), graph->nodes, graph->nodes + graph->n_nodes);
    const int n_leafs = graph->n_leafs;
    auto index = [&](const ggml_tensor * t) { return std::find(all.begin(), all.end(), t) - all.begin(); };
    std::vector<int> last(all.size(), -1);
    std::vector<bool> read(all.size()), result(all.size());
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (const ggml_tensor * src : graph->nodes[i]->src) {
            if (src) {
                last.at(index(root(src))) = i;
                read.at(index(src))       = true;
            }
        }
    }
    // a node that nobody reads is a result, and so is the memory that it is a view of
    for (size_t j = 0; j < all.size(); ++j) {
        if ((int) j >= n_leafs && !read[j]) {
            result.at(index(root(all[j]))) = true;
        }
        if (all[j]->flags & GGML_TENSOR_FLAG_OUTPUT) {
            result[j] = true;
        }
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (int i = 0; i < n_leafs; ++i) {
        for (int j = 0; j < i; ++j) {
            if (last[i] >= 0 && last[j] >= 0 && overlap(all[i], all[j])) {
                return "input";
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        for (int j = 0; !node->view_src && j < n_leafs + i; ++j) {
            const ggml_tensor * t = all[j];
            if (t->view_src || (!result[j] && last[j] < i) || !overlap(node, t)) {
                continue;
            }
            // in place: the node may replace a source that it reads in the same order
            bool in_place = !result[j] && last[j] == i && ggml_op_can_inplace(node->op);
            for (const ggml_tensor * src : node->src) {
                in_place = in_place && (!src || root(src) != t || (ggml_are_same_layout(src, node) && src->data == node->data));
            }
            if (!in_place) {
                return ggml_op_name(t->op);
            }
        }
    }
    return nullptr;
}

struct allocator {
    std::vector<ggml_backend_buffer_type_t> bufts;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> galloc;
    int plans = 0;

    explicit allocator(int n) : bufts(n, ggml_backend_cpu_buffer_type()), galloc(ggml_gallocr_new_n(bufts.data(), n), ggml_gallocr_free) {}

    // as ggml_backend_sched does it
    void alloc(ggml_cgraph * graph) {
        if (bufts.size() > 1 && !ggml_gallocr_alloc_graph(galloc.get(), graph)) {
            const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
            GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            ++plans;
        } else if (bufts.size() == 1) {
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        }
    }
};

// Runs the graphs of build(0), build(1), .. in one allocator, with one buffer (it plans again by itself) and with two (as the scheduler).
static bool check(const char * name, int steps, int want_plans, const std::function<void(graph_builder &, int)> & build) {
    for (int n : {1, 2}) {
        allocator a(n);
        for (int i = 0; i < steps; ++i) {
            graph_builder b;
            build(b, i);
            a.alloc(b.graph);
            if (const char * what = overwritten(b.graph)) {
                printf("FAIL %s: graph %d, %d buffer(s): %s is written over\n", name, i, n, what);
                return false;
            }
        }
        if (n == 2 && a.plans != want_plans) {
            printf("FAIL %s: %d plans instead of %d\n", name, a.plans, want_plans);
            return false;
        }
    }
    printf("ok %s\n", name);
    return true;
}

// Two inputs in both graphs, the layers read one of them, a copy of the other is always made: the plan of the one frees the other after the copy.
static void two_inputs(graph_builder & b, int64_t n, bool second) {
    ggml_tensor * x   = b.node(ggml_sqr(b.ctx, b.input(n)));
    ggml_tensor * y   = b.node(ggml_sqr(b.ctx, b.input(n)));
    b.output(ggml_dup(b.ctx, x));
    b.output(ggml_dup(b.ctx, y));
    ggml_tensor * in  = second ? y : x;
    ggml_tensor * cur = in;
    for (int i = 0; i < 4; ++i) {
        cur = ggml_mul(b.ctx, ggml_dup(b.ctx, cur), ggml_dup(b.ctx, cur));
    }
    b.output(ggml_add(b.ctx, cur, in));
}

static bool random_graphs() {
    int used = 0, planned = 0;
    for (unsigned seed = 0; seed < 2000; ++seed) {
        allocator a(2);
        for (int round = 0; round < 6; ++round) {
            graph_builder b;
            std::mt19937 ops(seed), rng(1000 * seed + round + 1); // the same operations in each round, other sources
            std::vector<ggml_tensor *> t;
            for (int i = 0; i < 3; ++i) {
                t.push_back(b.node(b.input(16)));
            }
            auto pick = [&] {
                ggml_tensor * usual = t[ops() % t.size()];
                return rng() % 12 == 0 ? t[rng() % t.size()] : usual;
            };
            for (int i = 0; i < 20; ++i) {
                ggml_tensor * x = pick();
                ggml_tensor * y = pick();
                switch (ops() % 5) {
                    case 0:  x = ggml_scale(b.ctx, x, 2.0f); break;
                    case 1:  x = ggml_mul(b.ctx, x, y); break;
                    case 2:  x = ggml_view_1d(b.ctx, x, 16, 0); break;
                    case 3:  x = ggml_dup(b.ctx, x); break;
                    default: x = ggml_add(b.ctx, x, y); break;
                }
                if (ops() % 10 == 0) {
                    ggml_set_output(x);
                }
                t.push_back(b.node(x));
            }
            const int before = a.plans;
            a.alloc(b.graph);
            (a.plans == before ? used : planned)++;
            if (const char * what = overwritten(b.graph)) {
                printf("FAIL random graphs: seed %u, graph %d: %s is written over\n", seed, round, what);
                return false;
            }
        }
    }
    printf("ok random graphs: %d ran in the plan of another graph, %d were planned\n", used, planned);
    return used > 500 && planned > 2000;
}

int main() {
    bool ok = check("other input", 4, 3, [](graph_builder & b, int i) { two_inputs(b, i < 2 ? 64 : 32, i == 0 || i == 3); });

    // the plan writes the product over y. A y of one number would be gone after the first element
    ok = check("in place of a smaller source", 3, 3, [](graph_builder & b, int i) {
        ggml_tensor * x = b.input(16);
        ggml_tensor * y = ggml_dup(b.ctx, b.input(i == 1 ? 1 : 16));
        b.output(ggml_add(b.ctx, ggml_mul(b.ctx, x, y), x));
    }) && ok;

    // the plan writes the product over x. Now the other source is the first number of x
    ok = check("in place of a source that is read twice", 2, 2, [](graph_builder & b, int i) {
        ggml_tensor * in = b.input(16);
        ggml_tensor * x  = b.node(ggml_dup(b.ctx, in));
        ggml_tensor * v  = b.node(ggml_view_1d(b.ctx, i == 0 ? in : x, 1, 0));
        b.output(ggml_add(b.ctx, ggml_mul(b.ctx, x, v), in));
    }) && ok;

    // the second input is larger than its place in the plan, and it is read where the plan had a large one
    ok = check("larger input", 2, 2, [](graph_builder & b, int i) {
        ggml_tensor * x = b.input(1024);
        ggml_tensor * y = b.input(i == 0 ? 16 : 1024);
        ggml_tensor * m = b.output(ggml_mean(b.ctx, x));
        b.output(ggml_mean(b.ctx, i == 0 ? y : m));
        b.output(ggml_mean(b.ctx, i == 0 ? x : y));
        b.output(ggml_mean(b.ctx, i == 0 ? y : m));
    }) && ok;

    // nobody reads x in the second graph, so it is a result. The plan writes a later node over it
    ok = check("result that nobody reads", 2, 2, [](graph_builder & b, int i) {
        ggml_tensor * in = b.input(16);
        ggml_tensor * x  = b.node(ggml_dup(b.ctx, in));
        ggml_tensor * y  = ggml_dup(b.ctx, i == 0 ? x : in);
        b.output(ggml_add(b.ctx, ggml_dup(b.ctx, y), in));
    }) && ok;

    // the same if only a view of x is a result
    ok = check("view that nobody reads", 2, 2, [](graph_builder & b, int i) {
        ggml_tensor * in = b.input(16);
        ggml_tensor * v  = b.node(ggml_view_1d(b.ctx, ggml_dup(b.ctx, in), 16, 0));
        ggml_tensor * w  = b.node(ggml_view_1d(b.ctx, in, 16, 0));
        ggml_tensor * y  = ggml_dup(b.ctx, i == 0 ? v : w);
        b.output(ggml_add(b.ctx, ggml_dup(b.ctx, y), w));
    }) && ok;

    ok = random_graphs() && ok;
    return ok ? 0 : 1;
}
