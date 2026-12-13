// tsr-pivot-graph.cpp — see tsr-pivot-graph.h
#include "tsr-pivot-graph.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>

// struct ggml_cgraph and ggml_node_has_n_uses; the header's static helpers are not all used here
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"
#pragma GCC diagnostic pop
#include "tsr/plan.hpp"

#include "tsr-build.h"
#include "tsr-graph-index.h"
#include "tsr-weights.h"

namespace {

namespace C = tsr_pivot_costs;

// A node that makes a record: not a no-op and with the COMPUTE flag. Emptiness is not looked at: whether a node has rows depends on
// the batch, not on the graph's structure (llama.cpp's build_rs clears the cell of a new sequence with an in-place FILL of a
// view that has no rows when the sequence goes on), and the units, hence the permutation, must be the same for every batch.
bool is_compute(const ggml_tensor * n) {
    return (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !tsr_node_is_noop(n);
}

// State plumbing: an in-place FILL or SCALE, or a CPY, into a view of a leaf (the recurrent-state caches: clear a cell, copy the
// gathered extra states). They have no rows unless a sequence starts or states move, so the model counts them as free, with or
// without rows (the builder gives a FILL a record of its own when it has rows).
bool is_plumbing(const ggml_tensor * n) {
    return (n->op == GGML_OP_FILL || n->op == GGML_OP_SCALE || n->op == GGML_OP_CPY) && n->view_src != nullptr &&
           n->view_src->op == GGML_OP_NONE;
}

// The gather of build_rs: GET_ROWS of the cells of a recurrent-state cache (a RESHAPE of the leaf) by the index input or a view of it
// (llama.cpp's s_copy_rows, which has no rows while every sequence keeps its cell). The CPYs that move its rows are plumbing above;
// the gather is the same, with or without rows.
bool is_state_gather(const ggml_tensor * n) {
    const ggml_tensor * s = n->src[0], * ids = n->src[1];
    // the index input itself (the gathers of the pending rows of a replay layer take all of rs_s_copy) or a view of it
    return n->op == GGML_OP_GET_ROWS && s != nullptr && ids != nullptr && s->op == GGML_OP_RESHAPE && s->view_src != nullptr &&
           s->view_src->op == GGML_OP_NONE && s->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
           (ids->view_src != nullptr ? ids->view_src->op == GGML_OP_NONE : ids->op == GGML_OP_NONE);
}

const ggml_tensor * base_of(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

// The matrix product that a gate operand of a GATED_DELTA_NET comes from, through the views and the element-wise nodes on its first
// source (the add of the bias, the softplus, the multiplication of the gate, the sigmoid); nullptr when the chain ends elsewhere.
const ggml_tensor * gate_product_of(const ggml_tensor * t) {
    for (int depth = 0; t != nullptr && depth < 16; ++depth) {
        switch (t->op) {
        case GGML_OP_MUL_MAT: return t;
        case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_UNARY: case GGML_OP_ADD: case GGML_OP_MUL: t = t->src[0]; break;
        default: return nullptr;
        }
    }
    return nullptr;
}

// PV-22, PV-23: a recurrence whose g and beta operands come from one matrix product (the merged beta / alpha product of Qwen4). With a
// product each (Qwen3.5, Qwen3.8) the pass leaves the gate chain and the views as they were: the unrestricted rule ordered those layers
// worse in the simulator.
bool merged_gate_product(const ggml_tensor * gdn) {
    static const bool on = [] {          // TSR_PIVOT_GATE=0 leaves such a layer as llama.cpp orders it (a comparison)
        const char * e = getenv("TSR_PIVOT_GATE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!on) return false;
    const ggml_tensor * a = gate_product_of(gdn->src[3]), * b = gate_product_of(gdn->src[4]);
    return a != nullptr && a == b;
}

// A map from a tensor to an int (open addressing) for the validator, which runs for every graph that gets a remembered order: a few thousand
// entries, built and dropped for each graph, where a node-based hash table spends most of its time in the allocator.
class tensor_map {
public:
    explicit tensor_map(size_t n_max) {
        size_t cap = 16;
        while (cap < 2 * n_max) cap <<= 1;
        key_.assign(cap, nullptr);
        val_.assign(cap, -1);
        mask_ = cap - 1;
    }
    // the value of t, and whether it was there (it is set to `fresh` when not)
    int & at(const ggml_tensor * t, bool * found, int fresh) {
        size_t h = hash(t);
        while (key_[h] != nullptr && key_[h] != t) h = (h + 1) & mask_;
        *found = key_[h] == t;
        if (!*found) {
            key_[h] = t;
            val_[h] = fresh;
        }
        return val_[h];
    }
    int get(const ggml_tensor * t) const {
        size_t h = hash(t);
        while (key_[h] != nullptr && key_[h] != t) h = (h + 1) & mask_;
        return key_[h] == t ? val_[h] : -1;
    }
private:
    size_t hash(const ggml_tensor * t) const { return (size_t) (((uint64_t) (uintptr_t) t >> 4) * 0x9e3779b97f4a7c15ull >> 32) & mask_; }
    std::vector<const ggml_tensor *> key_;
    std::vector<int> val_;
    size_t mask_ = 0;
};

// The first dimension of a node's rows, for the glue cost: the feature axis. The CONCAT of an SSM_CONV group joins the conv state
// to the token rows along the time axis, so its first dimension grows with the token count; its rows are the ne[1] channels.
int64_t row_elems(const ggml_tensor * n) {
    if (n->op == GGML_OP_CONCAT && n->src[1] != nullptr && n->src[1]->op == GGML_OP_TRANSPOSE) {
        return n->ne[1];
    }
    return n->ne[0];
}

int64_t tsr_gdn_pend_count(const ggml_tensor * gdn) {
    int32_t v;
    memcpy(&v, (const char *) gdn->op_params + 4, 4);
    return v;
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// Order constraints: for every base tensor that a compute node writes through a view or in place, the compute nodes that touch
// it (read it through a source, or write it) in their original order. `nodes` are the graph's nodes in the original order.
std::vector<std::vector<int>> order_chains(const std::vector<ggml_tensor *> & nodes) {
    const int n = (int) nodes.size();
    tensor_map written((size_t) n + 1);                              // the base tensors that a compute node writes through a view
    bool any = false;
    for (int i = 0; i < n; ++i) {
        if (is_compute(nodes[i]) && nodes[i]->view_src != nullptr) {
            bool found;
            written.at(nodes[i]->view_src, &found, 0);
            any = true;
        }
    }
    std::vector<std::vector<int>> chains;
    if (!any) {
        return chains;
    }
    tensor_map chain_of((size_t) n + 1);
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * x = nodes[i];
        if (!is_compute(x)) continue;
        const ggml_tensor * touched[GGML_MAX_SRC + 1];
        int nt = 0;
        touched[nt++] = base_of(x);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (x->src[s] != nullptr) touched[nt++] = base_of(x->src[s]);
        }
        for (int t = 0; t < nt; ++t) {
            if (written.get(touched[t]) < 0) continue;
            bool found;
            int & id = chain_of.at(touched[t], &found, (int) chains.size());
            if (!found) chains.emplace_back();
            std::vector<int> & c = chains[(size_t) id];
            if (c.empty() || c.back() != i) c.push_back(i);
        }
    }
    return chains;
}

// The cost of one weight MUL_MAT / MUL_MAT_ID tile set: beats per channel of a 2D weight of N rows, K columns.
bool weight_beats(const ggml_tensor * w, uint32_t num_ch, int64_t * beats) {
    if (w == nullptr || w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[0] > UINT32_MAX || w->ne[1] > UINT32_MAX) return false;
    const uint32_t fmt = tsr_dev_fmt_for_type(w->type);
    const uint32_t rb = tsr::plan::row_beats(fmt, (uint32_t) w->ne[0]);
    if (rb == 0) return false;
    *beats = ceil_div(w->ne[1], num_ch) * (int64_t) rb;
    return true;
}

// QACT of a weight MUL_MAT of one token (cyc_qact in sw/sim/tsr_sim.c): Q4_K quantizes in blocks of 256, Q8_0 in blocks of 32, with the
// block scales on dividers (16 cycles a block) or, with CAPS_QACT_PIPE, in a pipeline.
int64_t qact_cycles(const ggml_tensor * w, int64_t K, const tsr_pivot_dev & dev) {
    if (tsr_dev_fmt_for_type(w->type) == tsr::plan::FMT_Q4_K) return C::QACT_Q4_PER_256 * (K / 256) + C::QACT_Q4_BASE;
    if (dev.qact_pipe) return C::QACT_Q8P_PER_32 * (K / 32) + C::QACT_Q8P_PER_D * ((K / 32 + 15) / 16) + C::QACT_Q8P_BASE;
    return C::QACT_Q8_PER_32 * (K / 32) + C::QACT_Q8_BASE;
}

int64_t mvm_cycles(int64_t beats, const tsr_pivot_dev & dev) {
    const int64_t rate = dev.dual ? C::RATE_PCT_DUAL : C::RATE_PCT_SINGLE;
    return std::max<int64_t>(1, beats * 100 / rate);
}

// The time of one head of a GATED_DELTA_NET (VU §7.12.8: a head that waits for the previous one) plus the margin of the table.
int64_t gdn_head_cycles(int64_t S) {
    return (S + 1) * S / 8 + ceil_div(19 * S, 16) + 9 * S / 2 + 122 + C::GDN_HEAD_EXTRA;
}

// A sequential 64-bit hash for the structure key: the finalizer of splitmix64 over the running state. It depends on the order of
// the values and is the same on every host.
struct key_hash {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    void add(uint64_t v) {
        uint64_t x = h ^ v;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        h = x + 0x9e3779b97f4a7c15ull;
    }
};

// The memo's key: the structure, and what else the search depends on (the device's costs, the search parameters).
uint64_t memo_key(uint64_t structure, const tsr_pivot_dev & dev, const tsr_pivot_params & p) {
    key_hash k;
    k.add(structure);
    k.add(((uint64_t) dev.num_ch << 3) | (dev.gdn_snap ? 4 : 0) | (dev.qact_pipe ? 2 : 0) | (dev.dual ? 1 : 0));
    k.add(p.window);
    k.add(p.max_moved);
    k.add((uint64_t) p.threshold);
    k.add(p.horizon);
    return k.h;
}

std::string unit_name(const std::vector<ggml_tensor *> & nodes, const std::vector<int> & members) {
    const ggml_tensor * first = nullptr;
    int n_compute = 0;
    for (int i : members) {
        if (is_compute(nodes[i])) {
            if (first == nullptr) first = nodes[i];
            n_compute++;
        }
    }
    std::string s;
    if (first != nullptr) {
        s = first->name[0] != '\0' ? first->name : ggml_op_name(first->op);
        if (n_compute > 1) s += " (+" + std::to_string(n_compute - 1) + ")";
    }
    return s;
}

}   // namespace

tsr_pivot_dev tsr_pivot_dev_of(uint32_t num_ch, uint32_t caps) {
    tsr_pivot_dev dev;
    dev.num_ch = num_ch;
    dev.dual = (caps & TSR_CAPS_MVM_DUAL) != 0;
    dev.qact_pipe = (caps & TSR_CAPS_QACT_PIPE) != 0;
    return dev;
}

bool tsr_pivot_analyze(const ggml_cgraph * cg, const tsr_pivot_dev & dev, tsr_pivot_graph * g, bool check_only) {
    *g = tsr_pivot_graph();
    const tsr_graph_scope scope(cg);                              // the matchers' queries answer from one index of the graph
    const int n = cg->n_nodes;
    std::vector<ggml_tensor *> nodes(cg->nodes, cg->nodes + std::max(n, 0));
    std::vector<char> comp((size_t) n, 0);
    std::vector<int> comp_nodes;                                  // node indices of the compute nodes, in order
    for (int i = 0; i < n; ++i) {
        comp[i] = is_compute(nodes[i]);
        if (comp[i]) comp_nodes.push_back(i);
    }
    if (comp_nodes.empty()) {
        return false;
    }
    // PV-23: a graph with a Gated DeltaNet recurrence with a merged gate product. llama.cpp's order puts a view of the convolution's output (the q, k and v of the
    // recurrence) next to a node that does not read it, and a no-op joins the unit of the next compute node, so that node would depend on the
    // convolution without reading it: the beta / alpha product of the layer could not leave its place. The view nodes therefore carry no
    // dependency of their own, an operand's edge goes to the node that makes it (through the views), and a view is placed in front of the
    // first node that reads it.
    std::vector<char> floating;
    bool has_gdn = false;
    for (int i : comp_nodes) has_gdn = has_gdn || (nodes[(size_t) i]->op == GGML_OP_GATED_DELTA_NET && merged_gate_product(nodes[(size_t) i]));
    if (has_gdn) {
        floating.assign((size_t) n, 0);
        for (int i = 0; i < n; ++i) floating[(size_t) i] = tsr_node_is_noop(nodes[i]) && nodes[i]->op != GGML_OP_NONE ? 1 : 0;
    }
    // ---- the groups the builder fuses or lowers without a hazard check, and the nodes whose work another node's record carries
    std::vector<char> absorbed((size_t) n, 0);
    std::vector<char> epilogue((size_t) n, 0);                    // a MUL_MAT whose SCALE / softcap partner may fuse
    std::vector<int> mixer_up((size_t) n, -1);                    // the MUL_MAT of an HC_MIX group (the first weight MUL_MAT's partner): its up matrix
    std::vector<char> qsa_score((size_t) n, 0), qsa_sel((size_t) n, 0);   // the LIGHTNING_INDEXER and the TOP_K_MASK of an indexer region (PV-19)
    std::vector<std::pair<int, int>> qsa_pairs;                   // (the LIGHTNING_INDEXER, the TOP_K_MASK) of each region (PV-25)
    std::vector<int32_t> router_experts((size_t) n, 0);           // a SOFT_MAX that heads a router chain: its expert count
    std::vector<int64_t> replay_body((size_t) n, 0);              // the first node of the gathers of a replay layer: the cost of its replay
    std::vector<char> gate_prep((size_t) n, 0);                   // the node that makes the g or the beta operand of a GATED_DELTA_NET (PV-22)
    std::vector<std::pair<int, int>> spans;
    std::vector<std::pair<int, int>> before;                      // a before b, as the builder requires it
    for (int i = 0; i < n; ++i) {
        if (!comp[i]) continue;
        const ggml_tensor * node = nodes[i];
        if (is_plumbing(node) || is_state_gather(node)) absorbed[i] = 1;
        switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_RMS_NORM: {
            // SW-120: the MUL_MAT of qwen4exp's PLE convolution anchors a group: its IM2COL (earlier) through its last node are one unit
            // (the window the record reads is dead for ggml-alloc after the IM2COL), the state CPYs stay in front of it
            tsr_conv_shape ple;
            if (node->op == GGML_OP_MUL_MAT && tsr_conv_group_shape(cg, i, &ple) && ple.ple) {
                for (int k : ple.cpys) {
                    absorbed[k] = 1;
                    before.push_back({ k, i });
                }
                absorbed[ple.im2col] = absorbed[ple.ple_cont] = 1;
                int hi = ple.ple_cont;
                if (ple.silu >= 0) {
                    absorbed[ple.silu] = 1;
                    hi = ple.silu;
                }
                spans.push_back({ ple.im2col, hi });
                break;
            }
            if (!ggml_node_has_n_uses(cg, i, 1)) break;
            const int k = tsr_fusion_user(cg, i);
            if (k < 0 || !comp[k] || !tsr_fuse_pair_shape(node, nodes[k])) break;
            int hi = k;
            absorbed[k] = 1;
            if (node->op == GGML_OP_MUL_MAT && nodes[k]->op == GGML_OP_SCALE) {
                epilogue[i] = 1;
                int mid = -1, tail = -1;
                if (tsr_softcap_shape(cg, k, &mid, &tail)) {
                    hi = std::max(hi, tail);
                    absorbed[mid] = absorbed[tail] = 1;
                }
            }
            spans.push_back({ i, hi });
            break;
        }
        case GGML_OP_DSV4_HC_PRE: {         // SW-122: the hyper-connection mixer is one HC_MIX record (two weight streams, one unit)
            tsr_hc_mix_group m;
            if (!tsr_hc_mix_match(cg, i, &m)) break;
            int lo = i;
            for (int k : { m.rms, m.mul, m.mm_down, m.scale, m.silu, m.mm_up }) {
                absorbed[k] = 1;
                lo = std::min(lo, k);
            }
            absorbed[m.mm_down] = 0;          // the unit's matrix product: costed by its weights below
            epilogue[m.mm_down] = 1;          // not deferred: the record writes its result itself
            mixer_up[(size_t) m.mm_down] = m.mm_up;
            spans.push_back({ lo, i });
            break;
        }
        case GGML_OP_DSV4_HC_POST: {        // SW-122: sigmoid and scale of the weights go into the combine record
            tsr_hc_post_group m;
            if (!tsr_hc_post_match(cg, i, &m)) break;
            absorbed[m.sigmoid] = absorbed[m.scale] = 1;
            spans.push_back({ std::min(m.sigmoid, m.scale), i });
            break;
        }
        case GGML_OP_MUL: {                 // SW-123: the gate chain of the per-layer embedding is one PLE_GATE record
            tsr_ple_gate_group m;
            if (!tsr_ple_gate_match(cg, i, &m)) break;
            int lo = i;
            for (int k : { m.mul_kq, m.sum_rows, m.scale, m.abs, m.clamp, m.sqrt, m.sgn, m.mul_sg, m.sigmoid }) {
                absorbed[k] = 1;
                lo = std::min(lo, k);
            }
            spans.push_back({ lo, i });
            break;
        }
        case GGML_OP_TOP_K_MASK: {          // SW-125, SW-126
            if (check_only) break;          // the region only sets the costs of its two units: no group, no order edge: the indexer of a sparse-attention layer is two records, QSA_SCORE at the score and QSA_SELECT here
            // A TOP_K_MASK in a split is on the device (the backend takes it only for a ubatch of at most T_MAX tokens), so its region is a group
            tsr_qsa_region r;
            std::string why;
            if (!tsr_qsa_match(const_cast<ggml_cgraph *>(cg), i, &r, &why)) break;
            int li = -1;
            for (int k : r.absorbed) {
                absorbed[k] = 1;
                if (nodes[k]->op == GGML_OP_LIGHTNING_INDEXER) li = k;
            }
            if (li < 0) break;
            absorbed[li] = absorbed[i] = 0;
            qsa_score[li] = 1;
            qsa_sel[i] = 1;
            qsa_pairs.push_back({ li, i });
            break;
        }
        case GGML_OP_SOFT_MAX: {
            tsr_moe_route r;
            if (!tsr_moe_route_match(cg, i, &r)) break;
            int hi = i;
            for (int m : { r.argsort, r.get_rows, r.sum_rows, r.clamp, r.div }) {
                absorbed[m] = 1;
                hi = std::max(hi, m);
            }
            router_experts[i] = (int32_t) node->ne[0];
            spans.push_back({ i, hi });
            break;
        }
        case GGML_OP_MUL_MAT_ID: {
            // SW-136: the down MUL_MAT_ID with the weights and the sum of the slots is one unit, whether or not the builder takes the group
            // (it takes it for one token): the MUL and the ADDs are the record's work, and the views between them have no work
            tsr_moe_fold fo;
            if (tsr_moe_fold_match(cg, i, &fo)) {
                int hi = fo.mul;
                absorbed[fo.mul] = 1;
                for (int a : fo.adds) {
                    absorbed[a] = 1;
                    hi = std::max(hi, a);
                }
                spans.push_back({ i, hi });
                break;
            }
            tsr_moe_scale sc;
            if (!tsr_moe_scale_match(cg, i, &sc)) break;
            int lo = i, hi = i;
            for (int m : { sc.repeat, sc.get_rows, sc.mul }) {
                absorbed[m] = 1;
                lo = std::min(lo, m);
                hi = std::max(hi, m);
            }
            spans.push_back({ lo, hi });
            break;
        }
        case GGML_OP_SSM_CONV: {
            tsr_conv_shape cs;
            if (!tsr_conv_group_shape(cg, i, &cs)) break;
            for (int k : cs.cpys) {
                absorbed[k] = 1;
                before.push_back({ k, i });
            }
            if (cs.silu >= 0) {
                absorbed[cs.silu] = 1;
                spans.push_back({ i, cs.silu });
            }
            break;
        }
        case GGML_OP_GATED_DELTA_NET: {
            // PV-22: the nodes that make the gate and the beta of the recurrence (the sigmoid and the chain of the add, the softplus and
            // the multiplication by -exp(A)) depend on the layer's input and the small products of the gate alone, none of its q, k and
            // v data, so a movable unit lets the search put them (with the product they read) under the stream of the big projection
            for (int s_ = 3; s_ <= 4 && merged_gate_product(node); ++s_) {
                const ggml_tensor * t = node->src[s_];
                while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) t = t->src[0];
                const int k = t != nullptr ? tsr_graph_find(cg, t) : -1;
                if (k >= 0 && comp[k]) gate_prep[(size_t) k] = 1;
            }
            // The GET_ROWS that gathers the state operand is plumbing whether or not the builder absorbs it into the record: that
            // depends on the batch (the number of sequences, the snapshot slots, extra states), and the cost must not.
            const ggml_tensor * t = node->src[5];
            while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) t = t->src[0];
            if (t != nullptr && t->op == GGML_OP_GET_ROWS) {
                const int k = tsr_graph_find(cg, t);
                if (k >= 0 && comp[k]) absorbed[k] = 1;
            }
            tsr_gdn_shape sh;
            if (!tsr_gdn_state_shape(cg, i, &sh)) break;
            if (sh.gather >= 0) absorbed[sh.gather] = 1;
            absorbed[sh.cpy] = 1;
            if (sh.replay && sh.pend[0] >= 0 && sh.pend[1] >= 0 && sh.pend[2] >= 0) {
                // SW-112, PV-17: the gathers of the pending rows of a replay layer (with the FILL that clears a new sequence's rows
                // and the CPY of the extra states) are one unit that stands for the replay record: it needs the cell of the state and
                // the pending rows, and no data of the layer's projections, so a movable BLOCK unit lets the search put it under an
                // MVM unit's streaming. The builder emits one of two forms at the last gather (SW-112, SW-115), and which one depends on
                // the backend's state at the launch (r, whether the slots are valid), which no graph shows: record A over the pending
                // tokens, or with snapshot slots one CPY of a state. The order edges are those of both. The cost is the form the
                // device takes in the steady state: the CPY when the backend has slots (dev.gdn_snap: the steady state of one sequence's
                // verification loop; a state write, another sequence's step or a joint ubatch makes the next step replay), else record A. It does not follow keep or the token count (PV-8): the graphs of one node count share
                // one order, whichever came first.
                const ggml_tensor * g0 = nodes[sh.pend[0]];
                int lo = n, hi = -1;
                bool clean = true;
                std::vector<const ggml_tensor *> caches;
                for (int q = 0; q < 3; ++q) {
                    const ggml_tensor * gt = nodes[sh.pend[q]];
                    const ggml_tensor * cache = gt->src[0] != nullptr ? base_of(gt->src[0]) : nullptr;
                    caches.push_back(cache);
                    lo = std::min(lo, sh.pend[q]);
                    hi = std::max(hi, sh.pend[q]);
                    for (int j = sh.pend[q] - 1; j >= 0 && j >= sh.pend[q] - 3; --j) {
                        if (comp[j] && is_plumbing(nodes[j]) && base_of(nodes[j]) == cache) lo = std::min(lo, j);
                    }
                    for (int j = sh.pend[q] + 1; j < n && j <= sh.pend[q] + 4; ++j) {
                        if (comp[j] && is_plumbing(nodes[j]) && base_of(nodes[j]) == cache) hi = std::max(hi, j);
                    }
                }
                GGML_UNUSED(g0);
                for (int j = lo; j <= hi && clean; ++j) {
                    if (!comp[j]) continue;
                    bool member = false;
                    for (const ggml_tensor * c : caches) member = member || (c != nullptr && (base_of(nodes[j]) == c || (nodes[j]->src[0] != nullptr && base_of(nodes[j]->src[0]) == c)));
                    clean = member && (is_plumbing(nodes[j]) || is_state_gather(nodes[j]));
                }
                if (clean && lo < i && hi < i) {
                    const ggml_tensor * state = base_of(nodes[sh.cpy]);        // the cache of the Gated DeltaNet state
                    const int64_t Sv = node->src[2]->ne[0], Hv = node->src[2]->ne[1], n_pend = tsr_gdn_pend_count(node);
                    replay_body[(size_t) lo] = dev.gdn_snap ? C::GLUE_BASE + C::SLOT_COPY_PER_LINE * (Sv * Sv * Hv / 16)
                                                            : C::GDN_BASE + n_pend * Hv * gdn_head_cycles(Sv);
                    spans.push_back({ lo, hi });
                    // the nodes that fill, gather or move the state's cells come first: the replay record reads the cell and writes
                    // it in place (the builder emits it after the last gather only if they are all before it)
                    for (int j = 0; j < lo; ++j) {
                        if (!comp[j] || j == i) continue;
                        bool touches = base_of(nodes[j]) == state;
                        for (int q = 0; q < GGML_MAX_SRC && !touches; ++q) {
                            touches = nodes[j]->src[q] != nullptr && base_of(nodes[j]->src[q]) == state;
                        }
                        if (touches) before.push_back({ j, lo });
                    }
                }
            }
            break;
        }
        default:
            break;
        }
    }

    // ---- units: the compute nodes in runs joined by the spans; a no-op joins the next compute node's unit
    std::vector<char> join(comp_nodes.size(), 0);                 // join[r]: compute node r and r + 1 are one unit
    for (const auto & sp : spans) {
        const size_t a = std::lower_bound(comp_nodes.begin(), comp_nodes.end(), sp.first) - comp_nodes.begin();
        const size_t b = std::upper_bound(comp_nodes.begin(), comp_nodes.end(), sp.second) - comp_nodes.begin();   // one past the last
        for (size_t r = a; r + 1 < b; ++r) join[r] = 1;
        g->groups.push_back(sp);
    }
    std::vector<int> unit_of_rank(comp_nodes.size(), 0);
    int n_units = 0;
    for (size_t r = 0; r < comp_nodes.size(); ++r) {
        unit_of_rank[r] = n_units;
        if (!join[r]) n_units++;
    }
    g->n_units = (uint32_t) n_units;
    g->unit_of.assign((size_t) n, 0);
    if (!check_only) g->unit_nodes.assign((size_t) n_units, {});
    {
        size_t r = 0;                                              // the next compute node at or after node i
        for (int i = 0; i < n; ++i) {
            while (r < comp_nodes.size() && comp_nodes[r] < i) r++;
            const int u = r < comp_nodes.size() ? unit_of_rank[r] : n_units - 1;
            g->unit_of[i] = u;
            if (!check_only) g->unit_nodes[(size_t) u].push_back(i);
        }
    }

    // ---- dependencies: data (every source that is a node of the graph), the builder's order edges, the order constraints
    std::vector<std::vector<uint32_t>> preds((size_t) (check_only ? 0 : n_units));
    auto add_edge = [&](int a, int b) -> bool {                    // node a before node b
        const int ua = g->unit_of[a], ub = g->unit_of[b];
        if (ua == ub) return true;
        if (ua > ub) return false;
        if (!check_only) preds[(size_t) ub].push_back((uint32_t) ua);
        return true;
    };
    std::vector<int> chain;                                        // floating nodes met on the way from an operand to its producer
    if (has_gdn && !check_only) {
        g->pull_off.assign((size_t) n + 1, 0);
    }
    for (int i = 0; i < n; ++i) {
        if (has_gdn && !check_only) g->pull_off[(size_t) i] = (int) g->pull_nodes.size();
        if (has_gdn && floating[(size_t) i]) continue;             // a view has no edge of its own
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = nodes[i]->src[s];
            if (t == nullptr) continue;
            int k = tsr_graph_find(cg, t);
            chain.clear();
            while (has_gdn && k >= 0 && floating[(size_t) k]) {   // through the views to the node that makes the operand
                chain.push_back(k);
                t = nodes[(size_t) k]->src[0];
                k = t != nullptr ? tsr_graph_find(cg, t) : -1;
            }
            if (!check_only) {
                for (size_t c = chain.size(); c-- > 0;) g->pull_nodes.push_back(chain[c]);
            }
            if (k < 0) continue;                                   // a leaf, a weight, a node of another split
            if (k >= i || !add_edge(k, i)) {
                *g = tsr_pivot_graph();                            // not a topological order: leave it alone
                return false;
            }
        }
    }
    if (has_gdn && !check_only) {
        g->pull_off[(size_t) n] = (int) g->pull_nodes.size();
        g->floating = floating;
    }
    for (const auto & e : before) {
        if (!add_edge(e.first, e.second)) { *g = tsr_pivot_graph(); return false; }
    }
    if (!check_only) {
        g->chains = order_chains(nodes);
        for (const auto & c : g->chains) {
            for (size_t k = 1; k < c.size(); ++k) {
                if (!add_edge(c[k - 1], c[k])) { *g = tsr_pivot_graph(); return false; }
            }
        }
    }
    g->before = before;
    g->pin_first = nodes[0]->op == GGML_OP_MUL_MAT_ID;
    if (check_only) {
        return true;
    }
    if (g->pin_first) {
        for (int u = 1; u < n_units; ++u) preds[(size_t) u].push_back(0);
    }

    // ---- costs
    g->units.assign((size_t) n_units, tsr_pivot_unit());
    g->names.assign((size_t) n_units, std::string());
    for (int u = 0; u < n_units; ++u) {
        tsr_pivot_unit & x = g->units[(size_t) u];
        std::sort(preds[(size_t) u].begin(), preds[(size_t) u].end());
        preds[(size_t) u].erase(std::unique(preds[(size_t) u].begin(), preds[(size_t) u].end()), preds[(size_t) u].end());
        x.preds = std::move(preds[(size_t) u]);
        g->names[(size_t) u] = unit_name(nodes, g->unit_nodes[(size_t) u]);

        // the unit's class: the router chain, the recurrence, a MUL_MAT_ID, attention, a weight MUL_MAT, else glue
        const ggml_tensor *route = nullptr, *gdn = nullptr, *mmid = nullptr, *attn = nullptr, *mm = nullptr;
        int mm_node = -1;
        int n_records = 0;
        int64_t glue_body = 0;
        for (int i : g->unit_nodes[(size_t) u]) {
            if (!comp[i]) continue;
            const ggml_tensor * x_n = nodes[i];
            if (router_experts[i] != 0 && route == nullptr) route = x_n;
            if (x_n->op == GGML_OP_GATED_DELTA_NET && gdn == nullptr) gdn = x_n;
            if (x_n->op == GGML_OP_MUL_MAT_ID && mmid == nullptr) mmid = x_n;
            if (x_n->op == GGML_OP_FLASH_ATTN_EXT && attn == nullptr) attn = x_n;
            if (x_n->op == GGML_OP_MUL_MAT && mm == nullptr && x_n->src[0] != nullptr && x_n->src[0]->op == GGML_OP_NONE &&
                x_n->src[0]->ne[2] == 1 && x_n->src[0]->ne[3] == 1) {
                mm = x_n;
                mm_node = i;
            }
            if (!absorbed[i]) {
                n_records++;
                glue_body += C::GLUE_BASE + C::GLUE_PER_16 * (row_elems(x_n) / 16);
            }
        }
        int64_t beats = 0;
        int64_t replay = 0;
        bool is_qsa_score = false, is_qsa_sel = false, is_gate_prep = false;
        for (int i : g->unit_nodes[(size_t) u]) {
            is_gate_prep = is_gate_prep || gate_prep[(size_t) i] != 0;
            replay = std::max(replay, replay_body[(size_t) i]);
            is_qsa_score = is_qsa_score || qsa_score[(size_t) i] != 0;
            is_qsa_sel = is_qsa_sel || qsa_sel[(size_t) i] != 0;
        }
        if (is_qsa_sel) {
            x.cls = TSR_PIVOT_BLOCK;                    // the selection runs on the control core (QSA_SELECT)
            x.body = C::QSA_SELECT_BODY;
        } else if (is_qsa_score) {
            x.cls = TSR_PIVOT_ATTN;                     // QSA_SCORE: ATTQK over the pooled keys on the MVM unit, the scores on the VU
            x.front = C::QSA_SCORE_FRONT;
            x.mvm = C::QSA_SCORE_MVM;
            x.back = C::QSA_SCORE_BACK;
            x.issue = TSR_PIVOT_ISSUE_SHORT;
        } else if (replay > 0) {
            x.cls = TSR_PIVOT_BLOCK;
            x.body = replay;
            x.movable = true;
        } else if (route != nullptr) {
            x.cls = TSR_PIVOT_BLOCK;
            x.body = C::ROUTER_BASE + C::ROUTER_PER_EXPERT * route->ne[0];
        } else if (gdn != nullptr && gdn->src[2] != nullptr) {
            x.cls = TSR_PIVOT_BLOCK;
            x.body = C::GDN_BASE + gdn->src[2]->ne[1] * gdn_head_cycles(gdn->src[2]->ne[0]);
        } else if (mmid != nullptr && mmid->src[0] != nullptr && mmid->src[2] != nullptr && weight_beats(mmid->src[0], dev.num_ch, &beats)) {
            const int64_t n_used = std::max<int64_t>(1, mmid->src[2]->ne[0]);
            const int64_t tile = mvm_cycles(beats, dev);
            x.cls = TSR_PIVOT_MVM_ID;
            x.mvm = n_used * tile;
            x.ids = C::MMID_IDS;
            x.tail = std::min(x.mvm, C::MMID_TAIL_TILES * tile);
            x.back = C::MMID_BACK;
        } else if (attn != nullptr) {
            x.cls = TSR_PIVOT_ATTN;
            x.front = C::ATTN_FRONT;
            x.mvm = C::ATTN_MVM;
            x.back = C::ATTN_BACK;
            x.issue = TSR_PIVOT_ISSUE_SHORT;
        } else if (mm != nullptr && weight_beats(mm->src[0], dev.num_ch, &beats)) {
            const int64_t K = mm->src[0]->ne[0], N = mm->src[0]->ne[1];
            int64_t up_beats = 0;                      // an HC_MIX record streams the up matrix after the down matrix
            int64_t up_qact = 0;
            if (mixer_up[(size_t) mm_node] >= 0) {
                const ggml_tensor * up = nodes[(size_t) mixer_up[(size_t) mm_node]];
                if (weight_beats(up->src[0], dev.num_ch, &up_beats)) {
                    up_qact = qact_cycles(up->src[0], up->src[0]->ne[0], dev);
                } else {
                    up_beats = 0;
                }
            }
            x.cls = TSR_PIVOT_MVM;
            x.ld = C::LD_BASE + K / 16;
            x.qact = qact_cycles(mm->src[0], K, dev) + up_qact;
            x.mvm = mvm_cycles(beats + up_beats, dev);
            x.back = C::BACK_BASE + N / 16;
            x.defer = epilogue[mm_node] == 0;
            x.issue = TSR_PIVOT_ISSUE_MUL_MAT;
            x.issue_open = TSR_PIVOT_ISSUE_BEGIN;
            x.issue_close = TSR_PIVOT_ISSUE_END;
        } else {
            x.cls = TSR_PIVOT_GLUE;
            x.body = glue_body;
            x.issue = TSR_PIVOT_ISSUE_SHORT * n_records;
            x.movable = is_gate_prep;
        }
    }
    // ---- PV-25: the score of a sparse-attention layer leads the layer's projections. The attention that reads the selection is fed by the
    // projections wq, wk and wv (through their norms, rotations and stores of the cache), found from the attention's preds a few units back and
    // not through the selection; the score, with the products of the indexer it needs, goes in front of the first of them, so that the score's MVM
    // work is ahead of theirs in the MVM queue and the selection can run while they stream.
    for (const auto & pr : qsa_pairs) {
        if (!dev.qsa_lead) break;
        const uint32_t u_li = (uint32_t) g->unit_of[(size_t) pr.first], u_sel = (uint32_t) g->unit_of[(size_t) pr.second];
        if (u_li >= u_sel) continue;
        uint32_t fa = TSR_PIVOT_NONE;
        for (uint32_t v = u_sel + 1; v < (uint32_t) n_units && fa == TSR_PIVOT_NONE; ++v) {
            const tsr_pivot_unit & xv = g->units[v];
            if (xv.cls == TSR_PIVOT_ATTN && std::binary_search(xv.preds.begin(), xv.preds.end(), u_sel)) fa = v;
        }
        if (fa == TSR_PIVOT_NONE) continue;
        std::vector<std::pair<uint32_t, int>> work{ { fa, 0 } };
        std::vector<uint32_t> seen{ fa };
        uint32_t first = TSR_PIVOT_NONE;
        for (size_t k = 0; k < work.size(); ++k) {
            for (uint32_t q : g->units[work[k].first].preds) {
                if (q == u_sel || std::find(seen.begin(), seen.end(), q) != seen.end()) continue;
                seen.push_back(q);
                if (g->units[q].cls == TSR_PIVOT_MVM) {
                    if (q < u_li) first = std::min(first, q);     // a projection: the walk ends here
                } else if (g->units[q].cls != TSR_PIVOT_MVM_ID && g->units[q].cls != TSR_PIVOT_BLOCK && work[k].second < 6) {
                    work.push_back({ q, work[k].second + 1 });
                }
            }
        }
        g->units[u_li].before = first;
        if (first != TSR_PIVOT_NONE) g->units[u_sel].movable = true;   // it needs none of the projections' data, so it runs while they stream
    }
    return true;
}

uint64_t tsr_pivot_structure_key(const ggml_cgraph * cg) {
    const tsr_graph_scope scope(cg);
    const tsr_graph_index * ix = tsr_graph_index_for(cg);
    const int n = std::max(cg->n_nodes, 0);
    // the tensors that are not nodes of this graph, numbered as they come (by the index's ids, which stand for the same tensors)
    std::vector<int32_t> outside(ix->key.size() - (size_t) n, -1);
    uint64_t n_outside = 0;
    key_hash k;
    // a link: 0 (none), 2 + i (node i of this graph), or 1 with the op, the type and the number of a tensor outside this graph
    // (the number says which links reach the same tensor: the order constraints follow the buffers that nodes share)
    auto link = [&](const ggml_tensor * t) {
        if (t == nullptr) {
            k.add(0);
            return;
        }
        const int32_t v = ix->find(t);
        if (v < n) {
            k.add(2 + (uint64_t) v);
            return;
        }
        int32_t & number = outside[(size_t) (v - n)];
        if (number < 0) number = (int32_t) n_outside++;
        k.add(1);
        k.add((uint64_t) t->op);
        k.add((uint64_t) t->type);
        k.add((uint64_t) number);
    };
    k.add((uint64_t) n);
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * x = cg->nodes[i];
        // Not the COMPUTE flag: llama.cpp selects the branches of a graph by it (ggml_build_forward_select) and ggml-alloc plans a
        // node with or without it, so graphs that differ in the flag alone share a plan and must share an order.
        k.add((uint64_t) x->op);
        k.add(x->op == GGML_OP_UNARY ? 1 + (uint64_t) ggml_get_unary_op(x) : 0);
        k.add((uint64_t) x->type);
        k.add((uint64_t) ggml_node_get_use_count(cg, i));
        link(x->view_src);
        for (int s = 0; s < GGML_MAX_SRC; ++s) link(x->src[s]);
        // the weight of a matrix product: its shape and type set the unit's cost, and they are the model's, not the batch's
        const ggml_tensor * w = (x->op == GGML_OP_MUL_MAT || x->op == GGML_OP_MUL_MAT_ID) ? x->src[0] : nullptr;
        if (w != nullptr && w->op == GGML_OP_NONE) {
            k.add(1 + (uint64_t) w->type);
            for (int d = 0; d < GGML_MAX_DIMS; ++d) k.add((uint64_t) w->ne[d]);
        } else {
            k.add(0);
        }
    }
    return k.h;
}

std::vector<int> tsr_pivot_node_order(const tsr_pivot_graph & g, const std::vector<uint32_t> & unit_order) {
    std::vector<int> out;
    out.reserve(g.unit_of.size());
    bool identity = true;
    for (size_t k = 0; k < unit_order.size(); ++k) identity = identity && unit_order[k] == (uint32_t) k;
    if (g.floating.empty() || identity) {
        for (uint32_t u : unit_order) {
            out.insert(out.end(), g.unit_nodes[u].begin(), g.unit_nodes[u].end());
        }
        return out;
    }
    // PV-23: the view nodes go in front of the first node that reads them, the rest in their units' order
    std::vector<char> done(g.unit_of.size(), 0);
    for (uint32_t u : unit_order) {
        for (int i : g.unit_nodes[u]) {
            if (g.floating[(size_t) i]) continue;
            for (int q = g.pull_off[(size_t) i]; q < g.pull_off[(size_t) i + 1]; ++q) {
                const int f = g.pull_nodes[(size_t) q];
                if (!done[(size_t) f]) {
                    done[(size_t) f] = 1;
                    out.push_back(f);
                }
            }
            done[(size_t) i] = 1;
            out.push_back(i);
        }
    }
    for (size_t i = 0; i < g.floating.size(); ++i) {       // a view that no node reads
        if (!done[i]) out.push_back((int) i);
    }
    return out;
}

bool tsr_pivot_check_order(const std::vector<ggml_tensor *> & orig, const tsr_pivot_graph & g, const std::vector<int> & order,
                           std::string * why) {
    const int n = (int) orig.size();
    auto fail = [&](const std::string & s) {
        if (why != nullptr) *why = s;
        return false;
    };
    auto nm = [&](int i) { return std::string(orig[(size_t) i]->name[0] != '\0' ? orig[(size_t) i]->name : ggml_op_name(orig[(size_t) i]->op)) +
                                  "#" + std::to_string(i); };
    if ((int) order.size() != n) return fail("not a permutation: " + std::to_string(order.size()) + " nodes for " + std::to_string(n));
    std::vector<int> pos((size_t) n, -1);
    for (int p = 0; p < n; ++p) {
        const int i = order[(size_t) p];
        if (i < 0 || i >= n || pos[(size_t) i] >= 0) return fail("not a permutation: node " + std::to_string(i) + " is out of range or twice");
        pos[(size_t) i] = p;
    }
    tensor_map idx((size_t) n + 1);
    for (int i = 0; i < n; ++i) {
        bool found;
        idx.at(orig[(size_t) i], &found, i);
    }
    // every node follows the producers of its sources
    for (int i = 0; i < n; ++i) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = orig[(size_t) i]->src[s];
            if (src == nullptr) continue;
            const int k = idx.get(src);
            if (k >= 0 && pos[(size_t) k] > pos[(size_t) i]) {
                return fail("consumer " + nm(i) + " before its producer " + nm(k));
            }
        }
    }
    if (g.pin_first && order[0] != 0) return fail("node 0 is a MUL_MAT_ID and must stay the first node of the split");
    // the order constraints (recomputed from the original order) and the builder's order edges
    for (const auto & c : order_chains(orig)) {
        for (size_t k = 1; k < c.size(); ++k) {
            if (pos[(size_t) c[k - 1]] > pos[(size_t) c[k]]) {
                return fail("order constraint: " + nm(c[k]) + " before " + nm(c[k - 1]) + " (both touch one written buffer)");
            }
        }
    }
    for (const auto & e : g.before) {
        if (pos[(size_t) e.first] > pos[(size_t) e.second]) return fail("order constraint: " + nm(e.second) + " before " + nm(e.first));
    }
    // a fused group stays contiguous: no compute node outside it lies between its first and last node
    for (const auto & gr : g.groups) {
        int lo = n, hi = -1;
        for (int i = gr.first; i <= gr.second; ++i) {
            if (!is_compute(orig[(size_t) i])) continue;
            lo = std::min(lo, pos[(size_t) i]);
            hi = std::max(hi, pos[(size_t) i]);
        }
        for (int p = lo; p <= hi; ++p) {
            const int i = order[(size_t) p];
            if ((i < gr.first || i > gr.second) && is_compute(orig[(size_t) i])) {
                return fail("node " + nm(i) + " lies inside the group " + nm(gr.first) + " .. " + nm(gr.second));
            }
        }
    }
    return true;
}

namespace {

// The first graph of a structure (or every graph, without a memo): analyze, search, apply, validate.
void search_and_apply(ggml_cgraph * cg, const tsr_pivot_dev & dev, const tsr_pivot_params & params, tsr_pivot_report & r,
                      const std::function<void(std::vector<uint32_t> *)> * tamper) {
    if (!tsr_pivot_analyze(cg, dev, &r.graph)) {
        return;
    }
    r.ran = true;
    r.n_units = r.graph.n_units;
    tsr_pivot_result res = tsr_pivot_run(r.graph.units, params);
    r.cycles_before = res.cycles_before;
    r.cycles_after = res.cycles_after;
    r.passes = res.passes;
    if (!res.ok) {
        r.why = "the core refused the graph: " + res.error;
        r.refused = true;
        return;
    }
    r.unit_order = res.order;
    if (tamper != nullptr) {
        (*tamper)(&r.unit_order);
    }
    for (const tsr_pivot_move & m : res.moves) {
        r.moves.push_back(r.graph.names[m.unit] + " from " + std::to_string(m.from) + " to " + std::to_string(m.to) + " (" +
                          std::to_string(m.moved) + " units, gain " + std::to_string(m.gain) + ")");
    }
    bool identity = true;
    for (size_t k = 0; k < r.unit_order.size(); ++k) identity = identity && r.unit_order[k] == (uint32_t) k;
    if (identity) {
        return;
    }
    {
        std::vector<char> seen(r.unit_order.size(), 0);
        bool perm = r.unit_order.size() == r.graph.units.size();
        for (size_t k = 0; perm && k < r.unit_order.size(); ++k) {
            perm = r.unit_order[k] < seen.size() && !seen[r.unit_order[k]];
            if (perm) seen[r.unit_order[k]] = 1;
        }
        if (!perm) {
            r.refused = true;
            r.why = "the unit order is not a permutation";
            fprintf(stderr, "[tesseract] pivot: the new unit order was refused (%s); the original order stays\n", r.why.c_str());
            return;
        }
    }
    r.node_order = tsr_pivot_node_order(r.graph, r.unit_order);
    // apply, then validate the nodes; a failure puts the original order back
    const std::vector<ggml_tensor *> orig(cg->nodes, cg->nodes + cg->n_nodes);
    for (int p = 0; p < cg->n_nodes; ++p) {
        cg->nodes[p] = orig[(size_t) r.node_order[(size_t) p]];
    }
    std::string why;
    if (!tsr_pivot_check_order(orig, r.graph, r.node_order, &why)) {
        for (int p = 0; p < cg->n_nodes; ++p) cg->nodes[p] = orig[(size_t) p];
        r.refused = true;
        r.why = why;
        r.node_order.clear();
        fprintf(stderr, "[tesseract] pivot: the new node order was refused (%s); the original order stays\n", why.c_str());
    } else {
        r.applied = true;
    }
}

// A later graph of a structure: the node order of the first one, checked against this graph's own analysis and applied. No
// search, and none of the analysis that only the search needs (check_only). An empty order means that the first graph kept its
// order, and so does this one. *scope is the index of cg that the caller holds; it is released before the nodes move.
void apply_remembered(ggml_cgraph * cg, const tsr_pivot_dev & dev, const std::vector<int> & order, tsr_pivot_report & r,
                      std::unique_ptr<tsr_graph_scope> * scope) {
    r.memo_hit = true;
    if (order.empty()) {
        return;
    }
    auto conflict = [&](const std::string & why) {
        r.conflict = r.refused = true;
        r.why = why;
    };
    const std::vector<ggml_tensor *> orig(cg->nodes, cg->nodes + cg->n_nodes);
    std::string why;
    bool ok = true;
    {
        tsr_pivot_graph g;
        if (!tsr_pivot_analyze(cg, dev, &g, true)) {
            scope->reset();
            conflict("the graph has nothing to schedule");
            return;
        }
        scope->reset();
        r.ran = true;
        r.n_units = g.n_units;
        ok = tsr_pivot_check_order(orig, g, order, &why);
    }
    if (!ok) {
        conflict(why);
        return;
    }
    for (int p = 0; p < cg->n_nodes; ++p) {
        cg->nodes[p] = orig[(size_t) order[(size_t) p]];
    }
    r.node_order = order;
    r.applied = true;
}

}   // namespace

void tsr_pivot_stop_on_conflict(const tsr_pivot_report & rep) {
    if (!rep.conflict) {
        return;
    }
    GGML_ABORT("tesseract: Tesseract Pivot: a graph of %u nodes (structure %016" PRIx64 ") does not accept the node order of the first "
               "graph of its structure: %s. Run with TSR_PIVOT=0.", rep.n_nodes, rep.key, rep.why.c_str());
}

// PV-25: the attention of a sparse-attention layer reads q, k and v through plumbing nodes (VIEW, PERMUTE, RESHAPE of the rotated query and of
// the cache planes), which llama.cpp expands in front of the nodes of the mask, so they come right before the first node of the mask chain, the FILL
// of its zeros. A no-op joins the unit of the next compute node, so that unit would read the rotated query: the selection, which needs the FILL,
// would depend on the query's rotation and could not run under the stream of the query's product. These nodes are put right before the attention,
// where they belong, before the graph is analysed (a node's views follow their producers and precede their only readers, so the order stays valid;
// the order is the same for every graph of a structure, and a second call changes nothing).
void tsr_pivot_sink_attention_views(ggml_cgraph * cg) {
    const int n = std::max(cg->n_nodes, 0);
    std::vector<ggml_tensor *> w(cg->nodes, cg->nodes + n);
    bool changed = false;
    for (int f = 0; f < n; ++f) {
        ggml_tensor * fa = w[(size_t) f];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[3] == nullptr) continue;
        const ggml_tensor * m = fa->src[3];
        while (m != nullptr && (m->op == GGML_OP_VIEW || m->op == GGML_OP_RESHAPE) && m->src[0] != nullptr) m = m->src[0];
        if (m == nullptr || m->op != GGML_OP_TOP_K_MASK) continue;
        std::unordered_set<const ggml_tensor *> moved;
        for (int q = 0; q < 3; ++q) {
            for (const ggml_tensor * t = fa->src[q]; t != nullptr && tsr_node_is_noop(t) && t->op != GGML_OP_NONE; t = t->src[0]) moved.insert(t);
        }
        std::vector<ggml_tensor *> rest, mv;
        bool shared = false;                    // another node in front of the attention reads one of them: leave the graph alone
        for (int j = 0; j < f; ++j) {
            ggml_tensor * x = w[(size_t) j];
            if (moved.count(x) != 0) {
                mv.push_back(x);
                continue;
            }
            for (int q = 0; q < GGML_MAX_SRC; ++q) shared = shared || (x->src[q] != nullptr && moved.count(x->src[q]) != 0);
            rest.push_back(x);
        }
        if (shared || mv.empty()) continue;
        bool tail = true;                       // already right before the attention
        for (size_t k = 0; k < mv.size(); ++k) tail = tail && w[(size_t) f - mv.size() + k] == mv[k];
        if (tail) continue;
        std::vector<ggml_tensor *> out(rest);
        out.insert(out.end(), mv.begin(), mv.end());
        out.insert(out.end(), w.begin() + f, w.end());
        w = std::move(out);
        changed = true;
    }
    if (changed) std::copy(w.begin(), w.end(), cg->nodes);
}

void tsr_pivot_optimize(ggml_cgraph * cg, const tsr_pivot_dev & dev, const tsr_pivot_params & params, tsr_pivot_report * rep,
                        const std::function<void(std::vector<uint32_t> *)> * tamper, tsr_pivot_memo * memo) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    tsr_pivot_report local;
    tsr_pivot_report & r = rep != nullptr ? *rep : local;
    r = tsr_pivot_report();
    r.n_nodes = (uint32_t) std::max(cg->n_nodes, 0);
    if (dev.qsa_lead) tsr_pivot_sink_attention_views(cg);
    if (memo == nullptr) {
        search_and_apply(cg, dev, params, r, tamper);
    } else {
        std::unique_ptr<tsr_graph_scope> scope(new tsr_graph_scope(cg));     // one index for the key and the analysis of a hit
        r.key = tsr_pivot_structure_key(cg);
        const uint64_t mk = memo_key(r.key, dev, params);
        auto it = memo->orders.find(mk);
        if (it != memo->orders.end()) {
            apply_remembered(cg, dev, it->second, r, &scope);
        } else if (memo->orders.size() >= tsr_pivot_memo::MAX_ENTRIES) {
            r.memo_full = true;
        } else {
            scope.reset();
            search_and_apply(cg, dev, params, r, tamper);
            memo->orders.emplace(mk, r.applied ? r.node_order : std::vector<int>());
            if (r.applied && memo->orders.size() < tsr_pivot_memo::MAX_ENTRIES) {
                // The graph as it is now is a structure of its own, and it must stay as it is when the pass sees it again (a scheduler
                // that reserves a graph and then computes the same graph calls the hook twice).
                memo->orders.emplace(memo_key(tsr_pivot_structure_key(cg), dev, params), std::vector<int>());
            }
        }
    }
    r.ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count();
}
