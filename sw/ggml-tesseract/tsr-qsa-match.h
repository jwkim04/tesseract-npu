// tsr-qsa-match.h — the matcher of Qwen4's indexer region of llama.cpp b13085 (src/models/qwen4exp.cpp build_qsa_sel) for the
// QSA kinds (docs/design/06-software-verification.md "SW" §7.5, §9.3, SW-124 to SW-126). ggml-aware, device-free.
//
// The region is every node from the layer's k_raw projection to the TOP_K_MASK (the fused form of the selection, i.e.
// `cparams.fused_top_k_mask`; the unfused chain is not matched). In graph order:
//   k_raw = MUL_MAT(index_k_proj, cur)                                  [128, T]  F32   (an input of the region)
//   packed = RESHAPE(CONCAT(k_raw, FILL(0)))                            [256, 1, T]
//   SET_ROWS(raw half of the idx cache `cache_idx_k_l<n>`, packed, k_idxs)               the raw store
//   rows = RESHAPE(GET_ROWS(view of the cache's key half, new_pool_idxs))     [128, 4, n_new]
//   pooled_new = RMS_NORM(ADD(ADD(ADD(CONT(slice 0), slice 1), slice 2), slice 3) * 1/4) * k_norm, ROPE(new_pool_pos)
//   SET_ROWS(pooled half of the cache, pooled_new, new_pool_rep)                           the pooled store
//   pooled = RESHAPE(GET_ROWS(view of the cache's pooled half, pool_cells))            [128, 1, n_pool]
//   q = ROPE(RMS_NORM(RESHAPE(MUL_MAT(index_q_proj, cur))) * q_norm)                  [128, G, T]  F32   (an input)
//   score = LIGHTNING_INDEXER(q, pooled, FILL(1/sqrt(128)), pool_mask)               [n_pool, T]
//   TOP_K_MASK(FILL(0), TOP_K(score, K), score, pool_idxs, tail_idxs)                [n_kv, T]
// The nodes that the matcher absorbs (everything but the two projections and the q chain, which keep their records) are those
// QSA_SCORE and QSA_SELECT replace. The matcher refuses what the kinds do not do: a constant that is not the one checked
// (the FILL values, the 1/4), a node with a consumer outside the region, shapes that are not [128 x G] heads with kpool 4,
// a rotation of the pooled key that is not plain NEOX / IMROPE (YaRN, frequency factors), member slices of another shape or
// stride, a mask that is not F16. The backend must refuse the layer on exactly this predicate (an op the backend takes at graph
// build time cannot move to the CPU afterwards).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <functional>

#include "ggml.h"
#include "tsr-kinds.h"

struct tsr_qsa_region {
    // inputs of QSA_SCORE and QSA_SELECT (tensors of the graph or its inputs)
    const ggml_tensor * k_raw = nullptr;          // the k_raw projection's result
    const ggml_tensor * k_idxs = nullptr;         // I64 [T]: the cells of the new tokens
    const ggml_tensor * cache = nullptr;          // cache_idx_k_l<n> (E = 256)
    const ggml_tensor * new_pool_idxs = nullptr;  // I32 [4, n_new]
    const ggml_tensor * new_pool_pos = nullptr;   // I32 [4 n_new]
    const ggml_tensor * k_norm = nullptr;         // F32 [128]
    const ggml_tensor * q = nullptr;              // the rotated query [128, G, T]
    const ggml_tensor * pool_cells = nullptr;     // I32 [n_pool]
    const ggml_tensor * pool_idxs = nullptr;      // I32 [4, n_pool]
    const ggml_tensor * pool_mask = nullptr;      // F16 [n_pool, T]
    const ggml_tensor * tail_idxs = nullptr;      // I32 [3, T]
    const ggml_tensor * sel = nullptr;            // the TOP_K_MASK result [n_kv, T]
    // numbers
    uint32_t T = 0, G = 0, n_new = 0, n_pool = 0, n_kv = 0, K = 0;
    float eps = 0.0f;                             // the RMS norm of the pooled key
    int32_t n_dims = 0;                           // the rotation of the pooled key
    float freq_base = 0.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    float w_head = 0.0f;                          // the FILL of the head weights
    bool imrope = false;                          // the pooled key's rotation is IMROPE: tsr_qsa_build checks new_pool_pos (sections 0 to 2 equal)
    // the nodes (graph indices, ascending) the two records replace, the TOP_K_MASK last
    std::vector<int> absorbed;
};

// The region that ends at node i_sel of the graph (a TOP_K_MASK node). False with *why when the nodes are not the region the kinds
// implement.
bool tsr_qsa_match(ggml_cgraph * g, int i_sel, tsr_qsa_region * out, std::string * why);

// The region of the stores alone (the form for a ubatch of more tokens than T_MAX, whose selection runs on the CPU): the nodes from the
// layer's raw store to the pooled store at graph node i_store (a SET_ROWS into the pooled half of the index cache), without the
// query, the score and the selection (q, pool_*, tail_idxs, sel stay unset). tsr_qsa_lower then gives QSA_SCORE in the POOL_ONLY form (in score->more
// the further records of a ubatch longer than tsr_qsa_pool_chunk() tokens).
bool tsr_qsa_match_pool(ggml_cgraph * g, int i_store, tsr_qsa_region * out, std::string * why);

// What the backend gives the lowering of a matched region: the device addresses and the areas the records use.
//   addr         the handle of a tensor's first byte on the device (false: it is not addressable in place)
//   kv           the geometry of the index cache's two planes (E = 128; tsr_kv_view of the cache: plane = RAW, mem = MEM)
//   raw_plane / mem_plane   their base beats
//   kidx_src / pdesc_src    preload sources: the I64 cells of the new tokens, and the pool descriptor (tsr_qsa_build)
//   score / mask            the device areas of the scores (T rows of L(n_kv) + L(L(n_kv)) lines) and of the f32 mask
//                           (T rows of L(n_kv) lines; FLASH_ATTN's MASK handle)
struct tsr_qsa_dev {
    std::function<bool(const ggml_tensor *, uint32_t *)> addr;
    tsr_k_kv kv;
    uint32_t raw_plane = 0, mem_plane = 0;
    uint32_t kidx_src = 0, pdesc_src = 0;
    tsr_k_rows score, mask;
    bool pool_only = false, skip_score = false;
};

// A QSA_SCORE record takes the cell indices of its tokens as one preload entry of 8 bytes per token, in a list of at most 256 preload lines with the
// descriptor header: the pool-only form (the stores and the pooling of a ubatch whose selection runs on the CPU) of a longer ubatch is lowered as records of
// at most tsr_qsa_pool_chunk() tokens (a multiple of 8: a handle counts 64-byte lines), the pooling in the last one. The chunk is
// TSR_QSA_POOL_CHUNK_MAX tokens; TSR_TEST_QSA_CHUNK (a multiple of 8 from 8 to that) takes a smaller one, so a test reaches the several-record form with
// a short ubatch.
constexpr uint32_t TSR_QSA_POOL_CHUNK_MAX = 2000u;
uint32_t tsr_qsa_pool_chunk();

// The records of a matched region (the pool-only region has QSA_SCORE only, *select is then empty): QSA_SCORE (placed at the LIGHTNING_INDEXER node: the query chain's records come before it)
// and QSA_SELECT (at the TOP_K_MASK node). False with *why when a tensor has no address or an encoder refuses (the planners').
bool tsr_qsa_lower(const tsr_kenv & env, const tsr_qsa_region & r, const tsr_qsa_dev & dev, tsr_rec * score, tsr_rec * select,
                   std::string * why);
