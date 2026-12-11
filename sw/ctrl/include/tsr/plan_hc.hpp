// tsr/plan_hc.hpp — planners of the Qwen4 hyper-connection and per-layer-embedding kinds HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27)
// (docs/design/06-software-verification.md "SW" §7.5, SW-122, SW-123). Freestanding, C++17-compatible, constexpr-friendly: the firmware's
// handlers (sw/ctrl/kernels/k_hc.cpp) and the host's supports_op call the same functions (SW-20). The planner contract and the
// declarations are tsr/plan.hpp's ("M7 planning"), which includes this file after them.
//
// All three kinds need the VU (l.caps CAPS_VU, else BAD_RECORD). A stream row is L = n / 16 lines (n a multiple of 16, so that the hc
// rows of a token are hc L dense lines), at most 16 streams (a per-stream vector is one line), L at most 65,535 (the VOP's strides).
// Tokens are processed in tiles of tt tokens; one tile is one ring block, single buffered (the next tile's block is allocated after the
// previous one, so the ring alternates when two fit). tt is the largest value for which the block fits half the budget (the whole
// budget when one token does not fit half), at most T and, for HC_MIX, at most T_MAX (one MVM covers a tile's tokens).
//
// HC_POST per token: the residual streams (hc L lines), x (L), the inject line (1). RET_SCRATCH when one token does not fit the budget.
// kind_plan: scratch_lines = block, row_lines = L, tile_rows = tt, n_tiles.
//
// PLE_GATE per token: k and q (hc L lines each; the gated value is stored over q), the value (L, none with FLAG_GATE_ONLY) and two
// vector lines (the dot products, the gates). kind_plan as HC_POST.
//
// HC_MIX per tile: the hc rows of the norm weight (hc L, once per tile) and per token the streams xn (hc L), the QA image of xn (K = hc n
// QA_LINES), the product y (ceil(N_DOWN / 16)), the QA image of the lo part (K = N_LO), the gate (hc L), the mixed row (L) and one line
// for the norm's per-row factors; PRE_ONLY: xn, gate and the mixed row. The MVMs run on T_MAX tokens at most.
// kind_plan: scratch_lines = block, row_lines = L, tile_rows = tt, n_tiles, aux[0] = lines per token, aux[1] = QA lines of the down
// MVM, aux[2] = QA lines of the up MVM, aux[3] = y lines.
#pragma once

#include <stdint.h>

#include "tsr/plan.hpp"

namespace tsr {
namespace plan {

constexpr uint32_t HC_MAX = 16u;   // streams: one vector line per token

// n a positive multiple of 16, L = n / 16 <= VU_STRIDE_MAX, hc in 1 .. HC_MAX.
constexpr bool hc_shape_ok(uint32_t n, uint32_t hc) {
    return n != 0u && (n & 15u) == 0u && (n >> 4) <= VU_STRIDE_MAX && hc >= 1u && hc <= HC_MAX;
}
// The tile rule: tokens per tile for `shared` lines per tile and `lpt` lines per token; 0 when one token does not fit the budget.
constexpr uint32_t hc_tile_tokens(uint32_t T, uint32_t shared, uint32_t lpt, uint32_t budget, uint32_t cap) {
    if (lpt == 0u || shared >= budget || lpt > budget - shared) return 0u;
    uint32_t t = budget > 2u * shared ? ((budget >> 1) - shared) / lpt : 0u;
    if (t == 0u) t = (budget - shared) / lpt;
    if (t > T) t = T;
    if (t > cap) t = cap;
    if (t > VU_ROWS_MAX) t = VU_ROWS_MAX;
    return t;
}
constexpr bool hc_finish(uint32_t T, uint32_t L, uint32_t shared, uint32_t lpt, uint32_t cap, const plan_limits & l, kind_plan * out) {
    const uint32_t tt = hc_tile_tokens(T, shared, lpt, l.budget, cap);
    if (tt == 0u) return plan_fail(out, opl::RET_SCRATCH);
    out->status = opl::RET_OK;
    out->scratch_lines = shared + tt * lpt;
    out->row_lines = L;
    out->tile_rows = tt;
    out->n_tiles = tt == T ? 1u : ceil_div(T, tt);
    out->flags = out->n_tiles == 1u ? KP_ONE_TILE : 0u;
    out->aux[0] = lpt;
    out->aux[1] = out->aux[2] = out->aux[3] = 0u;
    return true;
}

// ---------------------------------------------------------------------------------------------
// HC_POST
// ---------------------------------------------------------------------------------------------
TSR_PLAN_HOT constexpr bool plan_hc_post(const uint32_t * a, uint32_t n_args, const plan_limits & l, kind_plan * out) {
    namespace p = opl::hcpost;
    if (n_args != p::NARGS || (a[p::FLAGS] & ~p::FLAGS_KNOWN) != 0u || (l.caps & CAPS_VU) == 0u)
        return plan_fail(out, opl::RET_BAD_RECORD);
    const uint32_t n = a[p::N_EMBD], hc = a[p::HC], T = a[p::T], L = n >> 4;
    if (!hc_shape_ok(n, hc) || T == 0u) return plan_fail(out, opl::RET_BAD_RECORD);
    if (T > 1u && (a[p::DST_STRIDE] < hc * L || a[p::INJ_STRIDE] < 1u)) return plan_fail(out, opl::RET_BAD_RECORD);   // overlapping rows
    if (hc * L > VU_STRIDE_MAX) return plan_fail(out, opl::RET_BAD_RECORD);
    return hc_finish(T, L, 0u, hc * L + L + 1u, T, l, out);
}

// ---------------------------------------------------------------------------------------------
// PLE_GATE
// ---------------------------------------------------------------------------------------------
TSR_PLAN_HOT constexpr bool plan_ple_gate(const uint32_t * a, uint32_t n_args, const plan_limits & l, kind_plan * out) {
    namespace p = opl::plegate;
    if (n_args != p::NARGS || (a[p::FLAGS] & ~p::FLAGS_KNOWN) != 0u || (l.caps & CAPS_VU) == 0u)
        return plan_fail(out, opl::RET_BAD_RECORD);
    const uint32_t n = a[p::N], hc = a[p::HC], T = a[p::T], L = n >> 4;
    const bool gate_only = (a[p::FLAGS] & p::FLAG_GATE_ONLY) != 0u;
    if (!hc_shape_ok(n, hc) || T == 0u || hc * L > VU_STRIDE_MAX || (a[p::VALUE] == opl::HANDLE_NONE) != gate_only)
        return plan_fail(out, opl::RET_BAD_RECORD);
    if (T > 1u && a[p::DST_STRIDE] < (gate_only ? 1u : hc * L)) return plan_fail(out, opl::RET_BAD_RECORD);   // overlapping rows
    return hc_finish(T, L, 0u, 2u * hc * L + (gate_only ? 0u : L) + 2u, T, l, out);
}

// ---------------------------------------------------------------------------------------------
// HC_MIX
// ---------------------------------------------------------------------------------------------
// The layout of a tile's block (lines from its start), shared by the kernel and the planner. False for a form that does not plan, and when the
// extent of the regions laid out is not the block the planner reserves (shared + tt lpt): a region past the block would overrun the next ring block.
struct hc_mix_layout {
    uint32_t qa_down, qa_up, y_lines;           // QA lines of the two MVMs' activations, lines of the product row
    uint32_t w, xn, v, qa1, y, qa2, gate, out;  // first lines (xn, v, qa1, y, qa2, gate and out are per token: the stride below)
    uint32_t xn_s, v_s, qa1_s, y_s, qa2_s, gate_s, out_s;   // lines between the tokens of each
    uint32_t shared, lpt, total;                // shared lines, lines per token, lines of a block of tt tokens (= shared + tt lpt)
};
constexpr bool hc_mix_layout_of(const uint32_t * a, uint32_t tt, hc_mix_layout * o) {
    namespace m = opl::hcmix;
    const uint32_t n = a[m::N_EMBD], hc = a[m::HC], L = n >> 4, hl = hc * L;
    const bool pre_only = (a[m::FLAGS] & m::FLAG_PRE_ONLY) != 0u;
    hc_mix_layout q{};
    uint32_t at = 0u;
    if (pre_only) {            // xn, gate and the mixed row
        q.xn = at; q.xn_s = hl; at += tt * hl;
        q.gate = at; q.gate_s = hl; at += tt * hl;
        q.out = at; q.out_s = L; at += tt * L;
        q.shared = 0u;
        q.lpt = 2u * hl + L;
        q.total = at;
        *o = q;
        return q.shared + tt * q.lpt == at;
    }
    q.qa_down = qa_lines(qa_kind_for_fmt(a[m::FMT_DOWN]), hl * 16u);
    q.qa_up = qa_lines(qa_kind_for_fmt(a[m::FMT_UP]), a[m::N_LO]);
    q.y_lines = ceil_shr(a[m::N_DOWN], 4u);
    if (q.qa_down == 0u || q.qa_up == 0u) return false;
    q.w = at; at += hl;
    q.shared = hl;
    q.xn = at; q.xn_s = hl; at += tt * hl;
    q.v = at; q.v_s = 1u; at += tt;
    q.qa1 = at; q.qa1_s = q.qa_down; at += tt * q.qa_down;
    q.y = at; q.y_s = q.y_lines; at += tt * q.y_lines;
    q.qa2 = at; q.qa2_s = q.qa_up; at += tt * q.qa_up;
    q.gate = at; q.gate_s = hl; at += tt * hl;
    q.out = at; q.out_s = L; at += tt * L;
    q.lpt = hl + 1u + q.qa_down + q.y_lines + q.qa_up + hl + L;
    q.total = at;
    *o = q;
    return q.shared + tt * q.lpt == at;
}

TSR_PLAN_HOT constexpr bool plan_hc_mix(const uint32_t * a, uint32_t n_args, const plan_limits & l, kind_plan * out) {
    namespace m = opl::hcmix;
    if (n_args != m::NARGS || (a[m::FLAGS] & ~m::FLAGS_KNOWN) != 0u || (l.caps & CAPS_VU) == 0u || l.t_max == 0u)
        return plan_fail(out, opl::RET_BAD_RECORD);
    const uint32_t n = a[m::N_EMBD], hc = a[m::HC], T = a[m::T], L = n >> 4, fl = a[m::FLAGS];
    const bool head = (fl & m::FLAG_HEAD) != 0u, pre_only = (fl & m::FLAG_PRE_ONLY) != 0u;
    if (!hc_shape_ok(n, hc) || hc < 2u || T == 0u || (head && pre_only) || hc * L > VU_STRIDE_MAX || a[m::W_DOWN_LO] != opl::HANDLE_NONE ||
        a[m::W_UP_LO] != opl::HANDLE_NONE)
        return plan_fail(out, opl::RET_BAD_RECORD);
    if (T > 1u && a[m::DST_STRIDE] < L) return plan_fail(out, opl::RET_BAD_RECORD);   // overlapping rows
    if (pre_only) {
        if (a[m::GATE] == opl::HANDLE_NONE || a[m::W_NORM] != opl::HANDLE_NONE || a[m::W_DOWN] != opl::HANDLE_NONE ||
            a[m::W_UP] != opl::HANDLE_NONE || a[m::INJ] != opl::HANDLE_NONE)
            return plan_fail(out, opl::RET_BAD_RECORD);
        hc_mix_layout q{};
        if (!hc_mix_layout_of(a, 1u, &q)) return plan_fail(out, opl::RET_BAD_RECORD);
        return hc_finish(T, L, 0u, q.lpt, T, l, out);
    }
    const uint32_t K = hc * n, n_lo = a[m::N_LO];
    const uint32_t fd = a[m::FMT_DOWN], fu = a[m::FMT_UP];
    if (a[m::GATE] != opl::HANDLE_NONE || a[m::W_NORM] == opl::HANDLE_NONE || a[m::W_DOWN] == opl::HANDLE_NONE ||
        a[m::W_UP] == opl::HANDLE_NONE || !fmt_valid(fd) || !fmt_valid(fu) || (K & (fmt_block(fd) - 1u)) != 0u || K < 32u ||
        K > l.k_max || n_lo < 32u || (n_lo & 15u) != 0u || (n_lo & (fmt_block(fu) - 1u)) != 0u || n_lo > l.k_max ||
        a[m::N_DOWN] != (head ? n_lo : n_lo + hc) || (head != (a[m::INJ] == opl::HANDLE_NONE)))
        return plan_fail(out, opl::RET_BAD_RECORD);
    if (!head && T > 1u && a[m::INJ_STRIDE] < 1u) return plan_fail(out, opl::RET_BAD_RECORD);
    hc_mix_layout q{};
    if (!hc_mix_layout_of(a, 1u, &q)) return plan_fail(out, opl::RET_BAD_RECORD);
    if (!hc_finish(T, L, q.shared, q.lpt, l.t_max, l, out)) return false;
    out->aux[0] = q.lpt;
    out->aux[1] = q.qa_down;
    out->aux[2] = q.qa_up;
    out->aux[3] = q.y_lines;
    return true;
}

}  // namespace plan
using plan::plan_hc_mix;
using plan::plan_hc_post;
using plan::plan_ple_gate;
}  // namespace tsr
