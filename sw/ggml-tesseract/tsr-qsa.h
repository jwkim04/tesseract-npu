// tsr-qsa.h — the host side of Qwen4's sparse-attention indexer on the device (docs/design/06-software-verification.md "SW"
// §9.3, SW-124 to SW-126; docs/design/03-attention-kv.md AT-23, AT-24): the pool descriptor and the FLASH_ATTN mask summary
// of a ubatch, built from the inputs llama.cpp's graph input `llm_graph_input_kpool` writes (llama-memory-hybrid-idx.cpp,
// set_input_kpool). No ggml.
//
// The inputs of a ubatch (n_pool pool entries, n_tokens rows, kpool = 4 cells per pool):
//   pool_cells  I32 [n_pool]       the representative (last member) cell of pool p
//   pool_idxs   I32 [4, n_pool]    the member cells of pool p
//   pool_mask   F16 [n_pool, n_tokens]   row t: 0 on one run [p0, p0 + nv) of the visible pools of the token's sequence, -inf
//                                  elsewhere
//   tail_idxs   I32 [3, n_tokens]  the incomplete tail of row t: its first n_tail entries are cells, the rest the sentinel
//                                  (a value outside [0, n_kv))
//   new_pool_pos  I32 [4, n_new]   (IMROPE only) the positions of the new pools' pooled keys, section s of pool i at s n_new + i.
//                                  QSA_SCORE rotates with section 0 (the temporal position), as tsr_check_imrope_pos holds for the
//                                  ROPE of the layer's queries: the sections 0 to 2 of every entry must be equal
// tsr_qsa_build gives, per row, the visible run (p0, nv), whether the row is LINEAR (the pools of the run are the cells a + 4 j
// + k with the representatives a + 4 j + 3, and the tail cells are a + 4 nv + j: the form of a single sequence that grew from an
// empty cache) and the tail cells; the image of the descriptor (opl.hpp PDESC) QSA_SCORE and QSA_SELECT read; and the
// FLASH_ATTN mask summary (AT §7.3) of the layer: FAST with the run [a, a + 4 nv + n_tail) of every row when each row is
// LINEAR with nv <= K (every visible pool is kept, the descriptor's MASK flag is clear and QSA_SELECT writes nothing), else
// GENERAL with the f32 mask QSA_SELECT writes (handle mask_h).
// False with *why when a row is not one run of 0 and -inf, a cell is outside [0, n_kv), or an IMROPE position of a new pool
// differs between its sections 0 to 2 (the device rotates with section 0 only): the device cannot run the layer on
// that ubatch (the backend then takes the CPU path of the nodes).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tsr/opl.hpp"

struct tsr_qsa_inputs {
    uint32_t n_kv = 0, n_pool = 0, n_tokens = 0;
    uint32_t k = 0;                          // pools kept (the indexer's top_k / kpool)
    const int32_t  * pool_cells = nullptr;
    const int32_t  * pool_idxs = nullptr;
    const uint16_t * pool_mask = nullptr;    // row stride n_pool elements
    const int32_t  * tail_idxs = nullptr;
    const int32_t  * new_pool_pos = nullptr;  // IMROPE: [4 n_new] positions; nullptr: a NEOX rotation, nothing to check
    uint32_t n_new = 0;
};

struct tsr_qsa_row {
    bool linear = false;
    uint32_t p0 = 0, nv = 0, a = 0, n_tail = 0;
    uint32_t tail[3] = { 0, 0, 0 };
};

struct tsr_qsa_desc {
    std::vector<tsr_qsa_row> rows;
    bool all_linear = false;                 // every row is LINEAR
    bool all_small = false;                  // nv <= K in every row
    bool mask = false;                       // QSA_SELECT must write the mask (the descriptor's MASK flag)
    std::vector<uint32_t> words;             // the descriptor image: opl::pdesc_bytes(n_tokens) bytes
    // The MSUM image (tsr_ref_at.h) of the layer's FLASH_ATTN over these rows; mask_h: the f32 mask handle it names when it is
    // GENERAL (opl::HANDLE_NONE: none)
    std::vector<uint32_t> msum;
};

bool tsr_qsa_build(const tsr_qsa_inputs & in, uint32_t mask_h, tsr_qsa_desc * out, std::string * why);

// The device area the QSA records of a graph use (the backend keeps one for all the layers: they run one after the other, and the
// descriptor and the mask summary are the same for every layer, the inputs being shared). In this order, every part from a 64-byte
// boundary:
//   score    T rows of L(n_kv) + L(L(n_kv)) lines                                  (full form)
//   mask     T rows of L(n_kv) lines: FLASH_ATTN's f32 mask                         (full form)
//   pdesc    the pool descriptor, pdesc_bytes(T); its header only without the full form (the record takes it as a preload source and does not read it)
//   msum     the mask summary of FLASH_ATTN, opl::msum_bytes(T)                      (full form)
//   kidx     the cells of the T tokens, I64                                         the copies of the inputs and of the raw keys that the records
//   newp     the member cells of the n_new new pools, I32 [4, n_new]                read, which ggml-alloc may reuse for another tensor once the
//   newpos   the positions of the new pools, the first n_new words                  absorbed nodes that read them have run (the backend copies the inputs
//   pcells   the cell of each of the n_pool pools, I32                              before the launch and a CPY record the raw keys at the CONCAT)
//   pidxs    the member cells of each pool, I32 [4, n_pool]                          (full form)
//   kraw     T rows of 128 f32 (8 lines)
struct tsr_qsa_layout {
    uint64_t score_off = 0, score_bytes = 0, mask_off = 0, mask_bytes = 0, pdesc_off = 0, pdesc_bytes = 0, msum_off = 0, msum_bytes = 0;
    uint64_t kidx_off = 0, kidx_bytes = 0, newp_off = 0, newp_bytes = 0, newpos_off = 0, newpos_bytes = 0, pcells_off = 0, pcells_bytes = 0;
    uint64_t pidxs_off = 0, pidxs_bytes = 0, kraw_off = 0, kraw_bytes = 0, total = 0;
    uint32_t score_stride = 0, mask_stride = 0, kraw_stride = 0;     // lines between rows
};
tsr_qsa_layout tsr_qsa_layout_of(uint32_t T, uint32_t n_kv, uint32_t n_pool, uint32_t n_new, bool full);
