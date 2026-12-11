// qsa_ref.hpp — host C++ references of the firmware's QSA kinds QSA_SCORE (0x25) and QSA_SELECT (0x26)
// (docs/design/06-software-verification.md "SW" §7.5, SW-124 to SW-126; docs/design/03-attention-kv.md AT-23): they
// compose the tsr_ref calls the kernels' tile ops execute, in the kernels' order, from an OPL record's words, so the
// kernel tests compare the firmware against them bit for bit.
//
// QSA_SCORE (sw/ctrl/kernels/k_qsa.cpp), per record (tsr::opl::qsas words):
//   1. raw store: for each token t in order, x = the f32 row KRAW + t * KRAW_STRIDE lines (128 values), qa =
//      tsr_qact(A32, x, 128), tsr_ref_kvst(V, RAW plane, cell = the I64 at the preload byte KIDX + 8 t, 1 row);
//   2. pooling: for each entry i < N_NEW in order whose four member cells (the I32s at NEWP + 16 i bytes) are not all
//      equal: member k (k = 0 .. 3), tsr_ref_attpv (E = D = 128, G = 1, one pass row, LSUM) over the group of its
//      cell with the weight 1.0f at the cell and +0 at the other words of the group, then tsr_ref_amerge INIT (scale
//      1.0f): the dequantized key row r_k (exact up to the block floating point of ATTPV); the mean
//      s = FM(FA(FA(FA(r_0, r_1), r_2), r_3), 0.25f); the norm y = RED.SUMSQ post RMS (INV_D, EPS) then MULCB with the
//      weight KNORM_W (rmsnorm_ref_rows); the rotation (tsr_ref_rope, NEOX, one head of 128, n_dims, TS, M, FS =
//      ROPE_FS unless 1.0f) at position NEWPOS[i] (stream 0); qa = tsr_qact(A32, y, 128); tsr_ref_kvst(K, MEM plane)
//      of that row at each of the four member cells, k = 0 .. 3;
//   3. the score, unless FLAG_POOL_ONLY or FLAG_SKIP_SCORE: per token t, the PDESC row t gives the scored groups:
//      a LINEAR row with nv > 0 the groups [g0, g1) = [floor16(a / 16), ceil((a + 4 nv) / 16)) (g0 a multiple of 16:
//      chunks of the kernel start on multiples of 16 groups), a row that is not LINEAR the groups [0, ceil(n_kv / 16)),
//      an empty LINEAR row none. x = tsr_qact(A32, the G * 128 values of the QIDX row t); tsr_ref_attqk over MEM (E = D =
//      128, group size G, one query token) with the cell bounds [a, a + 4 nv) of a LINEAR row (cells outside are -inf)
//      and none otherwise; then per cell, r_h = MAXT(s_h, +0), acc = FM(r_0, W_HEAD), acc = FA(FM(r_h, W_HEAD), acc)
//      for h = 1 .. G - 1; the group maxima are the RED.MAX of each line of acc. The SCORE row t gets the lines g0 ..
//      g1 - 1 at SCORE + t * SCORE_STRIDE + g, then the maxima as words g0 .. g1 - 1 of the lines at + ceil(n_kv / 16)
//      (the words of the last line after g1 are 0). Nothing else of the row is written. The chunking of the kernel
//      changes no value.
// The planes are given as one pointer per channel (kvfa_ref.hpp conventions).
//
// QSA_SELECT (tsr::opl::qsel words), per token row t of the PDESC (preload image) when its header asks for the mask: the
// semantics of the header comment of opl.hpp, exactly, composed as the kernel does (the indicator of the linear path
// is the VU's SUBC, MULC, MULC, MIN chain on the words of the score lines of the visible groups, then the
// RISC-V's corrections), and the mask row (ceil(n_kv / 16) lines, -inf padding) stored at MASK + t * MASK_STRIDE.
#pragma once

#include <cstddef>
#include <cstdint>

#include "mulmat_ref.hpp"

extern "C" {
#include "tsr_ref_at.h"
}

namespace tsr {
namespace ref {

constexpr int QSA_OK = 0;
constexpr int QSA_BAD_RECORD = -1;   // arguments or data the kernel refuses (RET_BAD_RECORD)
constexpr int QSA_RANGE = -2;        // a row outside the DRAM view

// QSA_SCORE (25 words). The raw and memory planes: one pointer per channel to their image. C = NUM_CH.
int qsa_score_ref(const dram_view & d, const uint32_t args[25], const uint8_t * pre, size_t pre_bytes,
                  uint8_t * const raw[], uint8_t * const mem[], uint32_t C);

// QSA_SELECT (12 words).
int qsa_select_ref(const dram_view & d, const uint32_t args[12], const uint8_t * pre, size_t pre_bytes);

// The brute-force selection of one row, for tests: the K best of the n scores (bit patterns, non-negative or NaN;
// a NaN is not a candidate): the kept flags (ties to the smaller index), tau (bits) and the number of ties taken.
// With at most K candidates every candidate is kept, tau = 0 and take = 0xFFFFFFFF.
void qsa_select_brute(const uint32_t * score, uint32_t n, uint32_t K, uint8_t * kept, uint32_t * tau, uint32_t * take);

}  // namespace ref
}  // namespace tsr
