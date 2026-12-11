// tsr-graph-index.h — an index of a ggml graph for the matchers of tsr-build.cpp, tsr-qsa-match.cpp and Tesseract Pivot's adapter.
//
// The matchers ask a graph where a node is, who reads a tensor and which node uses it first. Each answer is a scan of the graph, and a
// decode graph of Qwen4 has 5,400 nodes and hundreds of matches. While a tsr_graph_scope lives on a thread, the queries below answer from
// an index built once for its graph (a hash of the nodes, and the readers of every tensor with and without the views between). The
// answers are the same with and without a scope; the nodes of the graph must not change while the scope lives (the builder's fusion pass
// and Tesseract Pivot's analysis hold one; the permutation of the nodes comes after it). A scope inside another one for the same graph
// shares its index. Device-free; needs ggml only. docs/design/06-software-verification.md SW-129.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "ggml.h"
// struct ggml_cgraph and ggml_node_get_use_count; the header's static helpers are not all used here
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"
#pragma GCC diagnostic pop

// Through RESHAPE and VIEW nodes to the tensor they view.
const ggml_tensor * tsr_strip_views(const ggml_tensor * t);

struct tsr_graph_index {
    struct reader {
        int32_t node;                 // the node that lists the tensor as a source
        int32_t slot;                 // which source
    };
    const ggml_cgraph * cg = nullptr;
    int n = 0;
    // A table of tensor pointers (the nodes, and every source and what a view chain leads to): dense ids, the nodes first, in node order.
    std::vector<const ggml_tensor *> key;
    std::vector<int32_t> id;
    uint32_t mask = 0;
    // The readers by id, in node order, in two lists: by the source itself (direct) and by what the source's views lead to (through).
    std::vector<int32_t> direct_head, through_head, vsrc_head;     // CSR heads, one past the last id
    std::vector<reader>  direct, through, vsrc;                    // vsrc: by the source's view_src (a PERMUTE or a TRANSPOSE is not a view node)
    std::vector<int64_t> view_uses;                      // by id: the use counts of the VIEW / RESHAPE nodes that lead to the tensor

    static uint32_t hash(const ggml_tensor * t) {
        return (uint32_t) (((uint64_t) (uintptr_t) t >> 4) * 0x9e3779b97f4a7c15ull >> 32);
    }
    int32_t find(const ggml_tensor * t) const {
        for (uint32_t h = hash(t) & mask;; h = (h + 1) & mask) {
            const int32_t v = id[h];
            if (v < 0) return -1;
            if (key[(size_t) v] == t) return v;
        }
    }
    int32_t intern(const ggml_tensor * t) {
        for (uint32_t h = hash(t) & mask;; h = (h + 1) & mask) {
            const int32_t v = id[h];
            if (v < 0) {
                id[h] = (int32_t) key.size();
                key.push_back(t);
                return id[h];
            }
            if (key[(size_t) v] == t) return v;
        }
    }

    explicit tsr_graph_index(const ggml_cgraph * g) : cg(g), n(std::max(g->n_nodes, 0)) {
        size_t refs = 0;
        for (int j = 0; j < n; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) refs += cg->nodes[j]->src[s] != nullptr;
        }
        uint32_t cap = 16;
        while (cap < 2 * (3 * n + 3 * refs)) cap <<= 1;     // the table never fills: the nodes with their view bases, and at most three tensors a reference
        mask = cap - 1;
        id.assign(cap, -1);
        key.reserve((size_t) 2 * n + 3 * refs);
        for (int i = 0; i < n; ++i) intern(cg->nodes[i]);
        for (int i = 0; i < n; ++i) {
            if (cg->nodes[i]->view_src != nullptr) intern(cg->nodes[i]->view_src);
        }
        std::vector<int32_t> d_cnt, t_cnt;
        std::vector<std::pair<int32_t, reader>> d_ent, t_ent, v_ent;
        d_ent.reserve((size_t) n * 3);
        t_ent.reserve((size_t) n * 3);
        view_uses.assign(1, 0);
        std::vector<int32_t> view_node;
        for (int j = 0; j < n; ++j) {
            const ggml_tensor * x = cg->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = x->src[s];
                if (src == nullptr) continue;
                d_ent.push_back({ intern(src), { j, s } });
                if (src != x) t_ent.push_back({ intern(tsr_strip_views(src)), { j, s } });
                if (src->view_src != nullptr) v_ent.push_back({ intern(src->view_src), { j, s } });
            }
            if (x->op == GGML_OP_RESHAPE || x->op == GGML_OP_VIEW) view_node.push_back(j);
        }
        const size_t ids = key.size();
        view_uses.assign(ids, 0);
        for (int j : view_node) {
            view_uses[(size_t) intern(tsr_strip_views(cg->nodes[j]))] += ggml_node_get_use_count(cg, j);
        }
        csr(d_ent, ids, &direct_head, &direct);
        csr(t_ent, ids, &through_head, &through);
        csr(v_ent, ids, &vsrc_head, &vsrc);
    }
    static void csr(const std::vector<std::pair<int32_t, reader>> & ent, size_t ids, std::vector<int32_t> * head, std::vector<reader> * out) {
        head->assign(ids + 1, 0);
        for (const auto & e : ent) (*head)[(size_t) e.first + 1]++;
        for (size_t k = 0; k < ids; ++k) (*head)[k + 1] += (*head)[k];
        out->resize(ent.size());
        std::vector<int32_t> fill(head->begin(), head->end() - 1);
        for (const auto & e : ent) (*out)[(size_t) fill[(size_t) e.first]++] = e.second;      // node order within a tensor
    }
};


class tsr_graph_scope {
public:
    explicit tsr_graph_scope(const ggml_cgraph * cg);
    ~tsr_graph_scope();
    tsr_graph_scope(const tsr_graph_scope &) = delete;
    tsr_graph_scope & operator=(const tsr_graph_scope &) = delete;
private:
    tsr_graph_index * ix_;
    const tsr_graph_index * prev_;
};

// The index of the scope that is alive on this thread when it is for cg, else nullptr.
const tsr_graph_index * tsr_graph_index_for(const ggml_cgraph * cg);

// The index of a node of cg (-1 when t is not one), and the readers of t as (node, source slot) in node order: the nodes that list t itself
// as a source.
int  tsr_graph_find(const ggml_cgraph * cg, const ggml_tensor * t);
void tsr_graph_readers(const ggml_cgraph * cg, const ggml_tensor * t, std::vector<std::pair<int, int>> * out);
