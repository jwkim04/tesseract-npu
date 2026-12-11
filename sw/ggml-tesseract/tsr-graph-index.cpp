// tsr-graph-index.cpp — see tsr-graph-index.h
#include "tsr-graph-index.h"

const ggml_tensor * tsr_strip_views(const ggml_tensor * t) {
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    return t;
}

static thread_local const tsr_graph_index * tl_graph_index = nullptr;

// A scope for a graph that the thread's innermost scope already indexes shares that index.
tsr_graph_scope::tsr_graph_scope(const ggml_cgraph * cg) : ix_(nullptr), prev_(tl_graph_index) {
    if (tsr_graph_index_for(cg) == nullptr) {
        ix_ = new tsr_graph_index(cg);
        tl_graph_index = ix_;
    }
}
tsr_graph_scope::~tsr_graph_scope() {
    if (ix_ != nullptr) {
        tl_graph_index = prev_;
        delete ix_;
    }
}

const tsr_graph_index * tsr_graph_index_for(const ggml_cgraph * cg) {
    const tsr_graph_index * ix = tl_graph_index;
    return ix != nullptr && ix->cg == cg && ix->n == cg->n_nodes ? ix : nullptr;
}

int tsr_graph_find(const ggml_cgraph * cg, const ggml_tensor * t) {
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        return v >= 0 && v < ix->n ? v : -1;
    }
    for (int j = 0; j < cg->n_nodes; ++j) {
        if (cg->nodes[j] == t) return j;
    }
    return -1;
}

void tsr_graph_readers(const ggml_cgraph * cg, const ggml_tensor * t, std::vector<std::pair<int, int>> * out) {
    out->clear();
    if (t == nullptr) return;
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        for (int32_t k = v < 0 ? 0 : ix->direct_head[(size_t) v]; v >= 0 && k < ix->direct_head[(size_t) v + 1]; ++k) {
            out->push_back({ ix->direct[(size_t) k].node, ix->direct[(size_t) k].slot });
        }
        return;
    }
    for (int j = 0; j < cg->n_nodes; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cg->nodes[j]->src[s] == t) out->push_back({ j, s });
        }
    }
}

