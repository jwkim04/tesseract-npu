// tsr-qsa-match.cpp — see tsr-qsa-match.h
#include "tsr-qsa-match.h"

#include "tsr-graph-index.h"
#include "tsr/opl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

namespace {

float pf32(const ggml_tensor * t, int i) {
    float f;
    memcpy(&f, (const char *) t->op_params + 4 * i, 4);
    return f;
}
int32_t pi32(const ggml_tensor * t, int i) {
    int32_t v;
    memcpy(&v, (const char *) t->op_params + 4 * i, 4);
    return v;
}

struct matcher {
    ggml_cgraph * g;
    std::string * why;
    std::set<const ggml_tensor *> in_region;
    bool fail(const char * fmt, const char * a = "", long b = 0) {
        if (why != nullptr) {
            char buf[320];
            snprintf(buf, sizeof buf, fmt, a, b);
            *why = std::string("QSA region: ") + buf;
        }
        return false;
    }
    bool op(const ggml_tensor * t, ggml_op o, const char * what) {
        if (t == nullptr || t->op != o) {
            std::string m = std::string(what) + " is not a " + ggml_op_name(o) + " node";
            return fail("%s", m.c_str());
        }
        in_region.insert(t);
        return true;
    }
    // FILL of a constant (op_params[0] is the f32)
    bool fill(const ggml_tensor * t, float v, const char * what) {
        if (!op(t, GGML_OP_FILL, what)) return false;
        if (pf32(t, 0) != v) return fail("%s is a FILL of another constant", what, 0);
        return true;
    }
    const ggml_tensor * skip_views(const ggml_tensor * t) {          // through the RESHAPE / VIEW nodes that cost nothing
        while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_src != nullptr && t->src[0] != nullptr) {
            in_region.insert(t);
            t = t->src[0];
        }
        return t;
    }
};

bool is_leaf_input(const ggml_tensor * t, ggml_type ty) { return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr && t->type == ty; }

}  // namespace

namespace {

// The stores into the index cache and the pooling chain of the region (the part before the score), then the views the region
// absorbs and the check that no node outside the region reads one of its nodes. The raw and pooled stores are the SET_ROWS nodes
// before graph node i_limit that write the cache; sel is the selection (a node with a reader outside the region) or nullptr.
bool match_stores(matcher & m, ggml_cgraph * g, const ggml_tensor * cache, int i_limit, const ggml_tensor * sel, tsr_qsa_region * out) {
    // the other nodes of the region are found by walking back from the stores that write the cache; collect the nodes before the score
    const ggml_tensor * raw_store = nullptr, * pool_store = nullptr;
    for (int i = 0; i < i_limit; ++i) {
        const ggml_tensor * n = ggml_graph_node(g, i);
        if (n->op != GGML_OP_SET_ROWS || n->view_src == nullptr) continue;
        const ggml_tensor * base = n->view_src;
        while (base->view_src != nullptr) base = base->view_src;
        if (base != cache && n->view_src != cache) continue;
        if (n->view_offs == 136) pool_store = n;
        else if (n->view_offs == 0) raw_store = n;
    }
    if (raw_store == nullptr || pool_store == nullptr) return m.fail("the cache has no raw store and pooled store before the score", "", 0);
    m.in_region.insert(raw_store);
    m.in_region.insert(pool_store);
    if (out->T == 0) out->T = (uint32_t) raw_store->src[1]->ne[0];
    // the raw store: SET_ROWS(cache view, RESHAPE(CONCAT(k_raw, FILL 0)), k_idxs)
    {
        const ggml_tensor * packed = m.skip_views(raw_store->src[0]);
        if (!m.op(packed, GGML_OP_CONCAT, "the packed raw key") || pi32(packed, 0) != 0) return m.fail("the raw store is not a CONCAT along dim 0", "", 0);
        const ggml_tensor * k_raw = packed->src[0];
        if (!m.fill(packed->src[1], 0.0f, "the zero half of the raw row")) return false;
        if (k_raw == nullptr || k_raw->type != GGML_TYPE_F32 || k_raw->ne[0] != 128 || k_raw->ne[1] != (int64_t) out->T || k_raw->ne[2] != 1) {
            return m.fail("the raw key is not an F32 [128, T] tensor", "", 0);
        }
        if (!is_leaf_input(raw_store->src[1], GGML_TYPE_I64) || raw_store->src[1]->ne[0] != (int64_t) out->T) return m.fail("the raw store's cells are not an I64 graph input [T]", "", 0);
        out->k_raw = k_raw;
        out->k_idxs = raw_store->src[1];
    }
    // the pooled store: SET_ROWS(cache view at 136, RESHAPE(ROPE(RESHAPE(RMS_NORM(...) * k_norm))), new_pool_rep)
    {
        const ggml_tensor * rope = m.skip_views(pool_store->src[0]);
        if (!m.op(rope, GGML_OP_ROPE, "the pooled key's rotation")) return false;
        const int32_t mode = pi32(rope, 2);
        if ((mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_IMROPE) || pf32(rope, 7) != 0.0f || pi32(rope, 15) != 0 || rope->src[2] != nullptr) {
            return m.fail("the pooled key's rotation is not a plain NEOX / IMROPE one", "", 0);
        }
        out->imrope = mode == GGML_ROPE_TYPE_IMROPE;
        out->n_dims = pi32(rope, 1);
        out->freq_base = pf32(rope, 5);
        out->freq_scale = pf32(rope, 6);
        out->attn_factor = pf32(rope, 8);
        const ggml_tensor * pos = rope->src[1];
        if (!is_leaf_input(pos, GGML_TYPE_I32)) return m.fail("the pooled key's positions are not an I32 graph input", "", 0);
        out->new_pool_pos = pos;
        out->n_new = (uint32_t) pool_store->src[1]->ne[0];
        const ggml_tensor * mul = m.skip_views(rope->src[0]);
        if (!m.op(mul, GGML_OP_MUL, "the norm weight multiplication")) return false;
        const ggml_tensor * knorm = mul->src[1];
        const ggml_tensor * rms = mul->src[0];
        if (!is_leaf_input(knorm, GGML_TYPE_F32) || knorm->ne[0] != 128) return m.fail("the pooled key's norm weight is not an F32 vector of 128", "", 0);
        out->k_norm = knorm;
        if (!m.op(rms, GGML_OP_RMS_NORM, "the pooled key's norm")) return false;
        out->eps = pf32(rms, 0);
        const ggml_tensor * sc = rms->src[0];
        if (!m.op(sc, GGML_OP_SCALE, "the mean's scale") || pf32(sc, 0) != 0.25f || pf32(sc, 1) != 0.0f) return m.fail("the mean is not scaled by 1/4", "", 0);
        // ADD(ADD(ADD(CONT(slice0), slice1), slice2), slice3)
        const ggml_tensor * a = sc->src[0];
        const ggml_tensor * slices[4] = {};
        for (int k = 3; k >= 1; --k) {
            if (!m.op(a, GGML_OP_ADD, "an add of the mean")) return false;
            slices[k] = a->src[1];
            a = a->src[0];
        }
        if (!m.op(a, GGML_OP_CONT, "the first slice's copy")) return false;
        slices[0] = a->src[0];
        const ggml_tensor * rows = nullptr;
        for (int k = 0; k < 4; ++k) {
            const ggml_tensor * s = slices[k];
            if (s == nullptr || s->op != GGML_OP_VIEW || s->view_src == nullptr || s->view_offs != (size_t) k * s->view_src->nb[1]) return m.fail("a member slice is not the view of its member", "", 0);
            // the slice of member k of every pool: [128, n_new] F32, the pools four gathered rows apart (a view of the reshape of the
            // gather is a view of the gather itself)
            if (s->type != GGML_TYPE_F32 || s->ne[0] != 128 || s->ne[1] != (int64_t) out->n_new || s->nb[1] != 4 * s->view_src->nb[1]) {
                return m.fail("a member slice is not [128, n_new] with the stride of the pools", "", 0);
            }
            m.in_region.insert(s);
            if (rows == nullptr) rows = s->view_src;
            else if (rows != s->view_src) return m.fail("the member slices are views of different tensors", "", 0);
        }
        const ggml_tensor * gr = m.skip_views(rows);
        if (!m.op(gr, GGML_OP_GET_ROWS, "the members' gather")) return false;
        const ggml_tensor * kview = gr->src[0], * ids = gr->src[1];
        if (kview == nullptr || kview->op != GGML_OP_VIEW || kview->view_src != cache || kview->view_offs != 0 || ids == nullptr) {
            return m.fail("the members' gather does not read the key half (byte 0) of the cache", "", 0);
        }
        m.in_region.insert(kview);
        const ggml_tensor * flat = m.skip_views(ids);
        if (!is_leaf_input(flat, GGML_TYPE_I32) || ggml_nelements(flat) != 4 * (int64_t) out->n_new) return m.fail("the members' ids are not the I32 graph input [4, n_new]", "", 0);
        out->new_pool_idxs = flat;
        if (!is_leaf_input(pool_store->src[1], GGML_TYPE_I64)) return m.fail("the pooled store's cells are not an I64 graph input", "", 0);
    }
    // a RESHAPE or VIEW node costs nothing: it joins the region when it reads a node of the region and every node that reads it is in
    // the region (ggml makes a view of a reshape a view of the reshape's source, so such a node is not on the chain checked above)
    std::vector<std::pair<int, int>> readers;
    for (bool grew = true; grew;) {
        grew = false;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            const ggml_tensor * n = ggml_graph_node(g, i);
            if ((n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW) || n->src[0] == nullptr || m.in_region.count(n) != 0 ||
                m.in_region.count(n->src[0]) == 0) {
                continue;
            }
            bool all_in = true;
            tsr_graph_readers(g, n, &readers);
            for (const auto & r : readers) {
                if (m.in_region.count(ggml_graph_node(g, r.first)) == 0) all_in = false;
            }
            if (all_in) {
                m.in_region.insert(n);
                grew = true;
            }
        }
    }
    // every node of the region has no consumer outside it (the selection's result is the region's only output)
    // the first reader outside the region in node order (then source order), as a scan of the nodes would find it
    int bad_node = -1, bad_slot = -1;
    for (const ggml_tensor * x : m.in_region) {
        if (x == sel || x == raw_store || x == pool_store) continue;
        tsr_graph_readers(g, x, &readers);
        for (const auto & r : readers) {
            if (m.in_region.count(ggml_graph_node(g, r.first)) != 0) continue;
            if (bad_node < 0 || r.first < bad_node || (r.first == bad_node && r.second < bad_slot)) {
                bad_node = r.first;
                bad_slot = r.second;
            }
        }
    }
    if (bad_node >= 0) {
        const ggml_tensor * n = ggml_graph_node(g, bad_node);
        return m.fail(n->view_src ? "a view node (%s) reads a node of the region" : "node '%s' reads a node of the region", ggml_op_name(n->src[bad_slot]->op), 0);
    }
    for (const ggml_tensor * x : m.in_region) {
        const int i = tsr_graph_find(g, x);
        if (i >= 0) out->absorbed.push_back(i);
    }
    std::sort(out->absorbed.begin(), out->absorbed.end());
    return true;
}

}  // namespace

bool tsr_qsa_match(ggml_cgraph * g, int i_sel, tsr_qsa_region * out, std::string * why) {
    *out = tsr_qsa_region();
    matcher m{ g, why, {} };
    const ggml_tensor * sel = i_sel >= 0 && i_sel < ggml_graph_n_nodes(g) ? ggml_graph_node(g, i_sel) : nullptr;
    if (!m.op(sel, GGML_OP_TOP_K_MASK, "the selection")) return false;
    const ggml_tensor * keep = sel->src[0], * top_k = sel->src[1], * score = sel->src[2], * pidx = sel->src[3], * tail = sel->src[4];
    if (!m.fill(keep, 0.0f, "the keep value") || !m.op(top_k, GGML_OP_TOP_K, "the top-k") || top_k->src[0] != score ||
        !m.op(score, GGML_OP_LIGHTNING_INDEXER, "the score")) {
        return m.fail("the selection is not TOP_K_MASK(FILL 0, TOP_K(score), score) of a LIGHTNING_INDEXER", "", 0);
    }
    if (!is_leaf_input(pidx, GGML_TYPE_I32) || !is_leaf_input(tail, GGML_TYPE_I32) || pidx->ne[0] != 4 || tail->ne[0] != 3) {
        return m.fail("the pool lists of the selection are not I32 graph inputs of 4 and 3 cells per entry", "", 0);
    }
    if (sel->type != GGML_TYPE_F16) return m.fail("the selection's mask is not F16 (FLASH_ATTN's mask)", "", 0);
    out->sel = sel;
    out->pool_idxs = pidx;
    out->tail_idxs = tail;
    out->n_kv = (uint32_t) sel->ne[0];
    out->T = (uint32_t) sel->ne[1];
    out->K = (uint32_t) top_k->ne[0];
    out->n_pool = (uint32_t) score->ne[0];
    // the score
    const ggml_tensor * q = score->src[0], * pooled = score->src[1], * weights = score->src[2], * pmask = score->src[3];
    if (q == nullptr || q->op != GGML_OP_ROPE || q->type != GGML_TYPE_F32 || q->ne[0] != 128 || q->ne[2] != (int64_t) out->T ||
        q->ne[3] != 1 || q->ne[1] < 1 || q->ne[1] > (int64_t) tsr::opl::qsas::G_MAX) {
        return m.fail("the query is not the F32 ROPE result [128, G <= 8, T]", "", 0);
    }
    out->q = q;
    out->G = (uint32_t) q->ne[1];
    if (!m.fill(weights, 1.0f / sqrtf(128.0f), "the head weights")) return false;
    out->w_head = pf32(weights, 0);
    if (!is_leaf_input(pmask, GGML_TYPE_F16) || pmask->ne[0] != (int64_t) out->n_pool || pmask->ne[1] != (int64_t) out->T) {
        return m.fail("the pool mask is not an F16 graph input [n_pool, T]", "", 0);
    }
    out->pool_mask = pmask;
    // the pooled keys: a RESHAPE of GET_ROWS(view of the cache's pooled half, pool_cells)
    const ggml_tensor * gp = m.skip_views(pooled);
    if (!m.op(gp, GGML_OP_GET_ROWS, "the pooled gather")) return false;
    const ggml_tensor * pview = gp->src[0], * pcells = gp->src[1];
    if (pview == nullptr || pview->op != GGML_OP_VIEW || pview->view_src == nullptr || pview->view_offs != 136 || gp->type != GGML_TYPE_F32 ||
        !is_leaf_input(pcells, GGML_TYPE_I32) || pcells->ne[0] != (int64_t) out->n_pool) {
        return m.fail("the pooled gather does not read the pooled half (byte 136) of the cache by the pool cells", "", 0);
    }
    m.in_region.insert(pview);
    const ggml_tensor * cache = pview->view_src;
    if (strncmp(cache->name, "cache_idx_k_l", 13) != 0 || cache->type != GGML_TYPE_Q8_0 || cache->ne[0] != 256) {
        return m.fail("the index cache '%s' is not a q8_0 cache_idx_k_l<n> of E = 256", cache->name, 0);
    }
    out->cache = cache;
    out->pool_cells = pcells;
    // the other nodes of the region are found by walking back from the stores that write the cache; collect the nodes before the score
    const int i_score = tsr_graph_find(g, score);
    if (i_score < 0 || i_score >= i_sel) return m.fail("the score is not before the selection", "", 0);
    return match_stores(m, g, cache, i_score, sel, out);
}

bool tsr_qsa_match_pool(ggml_cgraph * g, int i_store, tsr_qsa_region * out, std::string * why) {
    *out = tsr_qsa_region();
    matcher m{ g, why, {} };
    const ggml_tensor * store = i_store >= 0 && i_store < ggml_graph_n_nodes(g) ? ggml_graph_node(g, i_store) : nullptr;
    if (store == nullptr || store->op != GGML_OP_SET_ROWS || store->view_src == nullptr || store->view_offs != 136) {
        return m.fail("the node is not the pooled store of an index cache", "", 0);
    }
    const ggml_tensor * cache = store->view_src;
    while (cache->view_src != nullptr) cache = cache->view_src;
    if (strncmp(cache->name, "cache_idx_k_l", 13) != 0 || cache->type != GGML_TYPE_Q8_0 || cache->ne[0] != 256) {
        return m.fail("the index cache '%s' is not a q8_0 cache_idx_k_l<n> of E = 256", cache->name, 0);
    }
    out->cache = cache;
    out->n_kv = (uint32_t) cache->ne[1];       // the cells of one stream: QSA_SCORE POOL_ONLY reads n_kv only to check its record
    out->G = 1;
    if (!match_stores(m, g, cache, i_store + 1, nullptr, out)) return false;
    return true;
}

uint32_t tsr_qsa_pool_chunk() {
    static const uint32_t chunk = [] {
        const char * e = getenv("TSR_TEST_QSA_CHUNK");
        const long v = e != nullptr ? atol(e) : 0;
        return v >= 8 && v <= (long) TSR_QSA_POOL_CHUNK_MAX && v % 8 == 0 ? (uint32_t) v : TSR_QSA_POOL_CHUNK_MAX;
    }();
    return chunk;
}

bool tsr_qsa_lower(const tsr_kenv & env, const tsr_qsa_region & r, const tsr_qsa_dev & dev, tsr_rec * score, tsr_rec * select,
                   std::string * why) {
    auto no = [why](const char * w) {
        if (why != nullptr) *why = std::string("QSA lowering: ") + w;
        return false;
    };
    // the pool-only region has the stores and the pooling and no query, score or selection
    const bool pool = r.q == nullptr;
    uint32_t kraw = 0, qidx = 0, newp = 0, newpos = 0, knorm = 0, pidx = 0, pcell = 0;
    if (!dev.addr(r.k_raw, &kraw) || (!pool && !dev.addr(r.q, &qidx)) || !dev.addr(r.new_pool_idxs, &newp) || !dev.addr(r.new_pool_pos, &newpos) ||
        !dev.addr(r.k_norm, &knorm) || (!pool && (!dev.addr(r.pool_idxs, &pidx) || !dev.addr(r.pool_cells, &pcell)))) {
        return no("a tensor of the region is not addressable on the device");
    }
    // rows of the key and the query: per token the nb[1] / nb[2] bytes, in lines
    if (r.k_raw->nb[1] % 64 != 0 || (!pool && r.q->nb[2] % 64 != 0) || r.k_raw->nb[1] < 512) return no("the key or query rows are not whole lines");
    tsr_kd_qsa_score s{};
    s.score = dev.score;
    s.kraw = { kraw, (uint32_t) (r.k_raw->nb[1] / 64) };
    if (!pool) s.qidx = { qidx, (uint32_t) (r.q->nb[2] / 64) };
    s.kv = dev.kv;
    s.raw_plane = dev.raw_plane;
    s.mem_plane = dev.mem_plane;
    s.kidx_src = dev.kidx_src;
    s.newp = newp;
    s.newpos = newpos;
    s.n_new = r.n_new;
    s.knorm_w = knorm;
    s.eps = r.eps;
    s.w_head = r.w_head;
    s.n_dims = (uint32_t) r.n_dims;
    s.freq_base = r.freq_base;
    s.attn_factor = r.attn_factor;
    s.freq_scale = r.freq_scale;
    s.pdesc_src = dev.pdesc_src;
    s.n_kv = r.n_kv;
    s.T = r.T;
    s.G = r.G;
    s.pool_only = dev.pool_only || pool;
    s.skip_score = dev.skip_score;
    tsr_kd_qsa_select e{};
    e.mask = dev.mask;
    e.score = dev.score;
    e.pdesc_src = dev.pdesc_src;
    e.k = r.K;
    e.n_kv = r.n_kv;
    e.T = r.T;
    e.n_pool = r.n_pool;
    e.pool_idxs = pidx;
    e.pool_cells = pcell;
    if (pool) {
        *select = tsr_rec();
        if (s.T <= tsr_qsa_pool_chunk()) {
            return tsr_k_qsa_score(env, s, score, why);
        }
        // A ubatch of more tokens than one record's cell-index preload holds: the raw stores in records of at most tsr_qsa_pool_chunk() tokens
        // (the first in *score, the others in score->more, in order), the pooling in the last (the planes are read and written by every record, so
        // the records run in order)
        const uint32_t n_new = s.n_new, T = s.T;
        std::vector<tsr_rec> recs;
        for (uint32_t t0 = 0; t0 < T; t0 += tsr_qsa_pool_chunk()) {
            tsr_kd_qsa_score c = s;
            c.T = std::min(tsr_qsa_pool_chunk(), T - t0);
            c.kidx_src = s.kidx_src + t0 / 8u;                        // a handle counts 64-byte lines: 8 cell indices of 8 bytes
            c.kraw.h = s.kraw.h + t0 * s.kraw.stride;
            c.n_new = t0 + c.T == T ? n_new : 0u;
            recs.emplace_back();
            if (!tsr_k_qsa_score(env, c, &recs.back(), why)) return false;
        }
        *score = std::move(recs.front());
        score->more.assign(std::make_move_iterator(recs.begin() + 1), std::make_move_iterator(recs.end()));
        return true;
    }
    return tsr_k_qsa_score(env, s, score, why) && tsr_k_qsa_select(env, e, select, why);
}
