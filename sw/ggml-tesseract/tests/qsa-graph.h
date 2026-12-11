// qsa-graph.h — llama.cpp b13085's build_qsa_sel and kpool_access as ggml graphs (src/models/qwen4exp.cpp:825-907,
// src/llama-memory-hybrid-idx.cpp), shape-only, in the node order llama.cpp expands them: the graph of the tests of the matcher
// (test-tsr-qsa-match.cpp) and of the indexer's group in the backend (test-tsr-backend-units.cpp). Header only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>

#include "ggml.h"

struct qsa_knobs {
    int64_t T = 3, G = 4, n_new = 2, n_pool = 64, n_kv = 512, kv_size = 512, K = 4;
    float zero = 0.0f, quarter = 0.25f, w = 1.0f / sqrtf(128.0f), keep = 0.0f;
    const char * cache_name = "cache_idx_k_l3";
    bool extra_consumer = false;
    int rope_mode = GGML_ROPE_TYPE_IMROPE;
    float ext_factor = 0.0f;           // YaRN: the pooled key's rotation
    bool freq_factors = false;         // a frequency factor tensor on the pooled key's rotation
    bool bad_stride = false;           // the member slices with the stride of a row instead of the stride of a pool
    ggml_type mask_type = GGML_TYPE_F16;
};

struct qsa_built {
    ggml_context * ctx = nullptr;
    ggml_cgraph * g = nullptr;
    int i_sel = -1;
};

static qsa_built build_qsa_graph(const qsa_knobs & k) {
    qsa_built b;
    ggml_init_params ip = { 64u << 20, nullptr, true };
    b.ctx = ggml_init(ip);
    ggml_context * c = b.ctx;
    const int64_t D = 128, T = k.T;
    ggml_tensor * cur = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, T);
    ggml_tensor * wk = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, D), * wq = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, D * k.G);
    ggml_tensor * cache = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 256, k.kv_size, 1);
    ggml_set_name(cache, k.cache_name);
    ggml_tensor * k_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, T);
    ggml_tensor * pool_cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, k.n_pool);
    ggml_tensor * pool_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, k.n_pool);
    ggml_tensor * pool_mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, k.n_pool, T);
    ggml_tensor * tail_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, 3, T);
    ggml_tensor * new_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, k.n_new);
    ggml_tensor * new_flat = ggml_reshape_1d(c, new_idxs, 4 * k.n_new);
    ggml_tensor * new_rep = ggml_new_tensor_1d(c, GGML_TYPE_I64, k.n_new);
    const int pm = k.rope_mode == GGML_ROPE_TYPE_IMROPE ? 4 : 1;
    ggml_tensor * new_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, pm * k.n_new);
    ggml_tensor * inp_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, pm * T);
    ggml_tensor * knorm = ggml_new_tensor_1d(c, GGML_TYPE_F32, D), * qnorm = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_name(new_pos, "kpool_new_pool_pos");
    ggml_set_name(pool_cells, "kpool_pool_cells");
    ggml_set_name(pool_mask, "kpool_pool_mask");
    const int sections[4] = { 11, 11, 10, 0 };

    ggml_tensor * k_raw = ggml_mul_mat(c, wk, cur);
    ggml_tensor * pzero = ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T), k.zero);
    ggml_tensor * packed = ggml_reshape_3d(c, ggml_concat(c, k_raw, pzero, 0), 2 * D, 1, T);
    ggml_tensor * k_view = ggml_view_2d(c, cache, 256, k.kv_size, cache->nb[1], 0);
    ggml_tensor * cpy = ggml_set_rows(c, k_view, ggml_reshape_2d(c, packed, 256, T), k_idxs);
    // kpool_access
    ggml_tensor * key_gate = ggml_view_2d(c, cache, D, k.kv_size, cache->nb[1], 0);
    ggml_tensor * pooled_v = ggml_view_2d(c, cache, D, k.kv_size, cache->nb[1], ggml_row_size(cache->type, D));
    ggml_tensor * rows = ggml_get_rows(c, key_gate, new_flat);
    rows = ggml_reshape_3d(c, rows, D, 4, k.n_new);
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < 4; ++i) {
        ggml_tensor * slice = ggml_view_2d(c, rows, D, k.n_new, k.bad_stride ? rows->nb[1] : rows->nb[2], i * rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(c, pooled_new, slice) : ggml_cont(c, slice);
    }
    pooled_new = ggml_scale(c, pooled_new, k.quarter);
    ggml_tensor * extra = k.extra_consumer ? ggml_sqr(c, pooled_new) : nullptr;
    pooled_new = ggml_mul(c, ggml_rms_norm(c, pooled_new, 1e-6f), knorm);
    pooled_new = ggml_reshape_3d(c, pooled_new, D, 1, k.n_new);
    ggml_tensor * ff = k.freq_factors ? ggml_new_tensor_1d(c, GGML_TYPE_F32, 32) : nullptr;
    pooled_new = ggml_rope_multi(c, pooled_new, new_pos, ff, 64, const_cast<int *>(sections), k.rope_mode, 4096, 1.0e7f, 1.0f, k.ext_factor, 1.0f, 0.0f, 0.0f);
    pooled_new = ggml_reshape_2d(c, pooled_new, D, k.n_new);
    ggml_tensor * scat = ggml_set_rows(c, pooled_v, pooled_new, new_rep);
    ggml_tensor * pooled = ggml_get_rows(c, pooled_v, pool_cells);
    pooled = ggml_reshape_3d(c, pooled, D, 1, k.n_pool);
    ggml_tensor * q = ggml_mul_mat(c, wq, cur);
    q = ggml_reshape_3d(c, q, D, k.G, T);
    q = ggml_mul(c, ggml_rms_norm(c, q, 1e-6f), qnorm);
    q = ggml_rope_multi(c, q, inp_pos, nullptr, 64, const_cast<int *>(sections), k.rope_mode, 4096, 1.0e7f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * weights = ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, k.G, T), k.w);
    ggml_tensor * score = ggml_lightning_indexer(c, q, pooled, weights, pool_mask);
    ggml_tensor * top_k = ggml_top_k(c, score, (int) std::min<int64_t>(k.K, k.n_pool));
    ggml_tensor * keepf = ggml_fill(c, ggml_new_tensor_1d(c, k.mask_type, k.n_kv), k.keep);
    ggml_tensor * sel = ggml_top_k_mask(c, keepf, top_k, score, pool_idxs, tail_idxs);

    b.g = ggml_new_graph(c);
    ggml_build_forward_expand(b.g, cpy);
    ggml_build_forward_expand(b.g, scat);
    ggml_build_forward_expand(b.g, sel);
    if (extra != nullptr) ggml_build_forward_expand(b.g, extra);
    for (int i = 0; i < ggml_graph_n_nodes(b.g); ++i) if (ggml_graph_node(b.g, i) == sel) b.i_sel = i;
    return b;
}

