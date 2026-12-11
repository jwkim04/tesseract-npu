// tsr/plan_qsa.hpp — planners of the QSA kinds QSA_SCORE (0x25) and QSA_SELECT (0x26), the indexer of Qwen4's
// sparse-attention layers (docs/design/06-software-verification.md "SW" §7.5, SW-124 to SW-126; docs/design/
// 03-attention-kv.md AT-23). Freestanding, C++17-compatible, constexpr-friendly: the firmware's handlers
// (sw/ctrl/kernels/k_qsa.cpp) and the host's supports_op call the same functions (SW-20). The contract and the
// declarations are tsr/plan.hpp's ("M7 planning").
//
// Both kinds need the VU and the AT ops (l.caps CAPS_VU | CAPS_ATT, else BAD_RECORD). The record words are
// opl::qsas and opl::qsel.
//
// QSA_SCORE. The planes RAW and MEM have E = 128 (GEOM word: E/64 = 2, LG >= 1); n_kv is at most 16 C LG cells and
// at most 2^20 (the ATTQK group fields). T_HEADS = T | G << 16 with T in [1, 65,535] and G in [1, 8] heads of 128
// (G 128 <= K_MAX). The score needs T <= T_MAX (a query QA image per token; the record then has no no-score flag);
// with FLAG_POOL_ONLY or FLAG_SKIP_SCORE any T is planned (tiles of 16 rows). N_NEW is the shape of the new-pool
// lists (any value up to 2^24: they are walked in tiles of 16 pools). Strides: the KRAW rows are 8 lines long and
// the QIDX rows 8 G lines (the stride is at least that when T > 1); the SCORE rows are at least L_s + L_g lines
// (L_s = ceil(n_kv / 16) score lines, L_g = ceil(L_s / 16) lines of group maxima) when the record scores. The
// ROPE words: head_dim 128, n_dims a multiple of 32 in [32, 128], theta scale and attention factor finite and
// normal-or-zero not checked (as ROPE), frequency scale 1.0f for none. EPS finite normal, INV_D = 1/128 not
// checked. The preload references (KIDX, PDESC) are the caller's.
// The block (lines; all stages in one ring block, in this order):
//   stage 1 (raw store, tiles of 16 rows): KRAW rows (8 lines each) + QA (3 lines each);
//   stage 2 (pooling, tiles of 16 pools): the ids (4 lines) and positions (1 line) of the tile, a compact position
//     line, the p rows (4 member lines per pool), the ATTPV partials (4 members per pool, 9 C lines each), the
//     member rows (4 x 8 lines per pool), the AMERGE state (2 lines per member), one line of zeros, QA (3 lines per
//     pool), the norm weight (8 lines) and the norm vector (1 line); a pool's four member rows are summed in place
//     into the first;
//   stage 3 (score; not with a no-score flag): the query rows (8 G lines per token), their QA (QA_LINES(A32, 128 G)
//     per token), two score buffers of G x CG lines (CG groups per chunk), two group-maximum vectors of ceil(CG/16)
//     lines, a zero line. CG is the largest of 512, 256, ..., 16 whose block fits the budget.
// RET_SCRATCH when even CG = 16 does not fit. kind_plan: scratch_lines = the block, row_lines = L_s, tile_rows =
// 16, n_tiles = the stage-2 tiles (ceil(N_NEW / 16)), aux[0] = CG (0 without scoring), aux[1] = G, aux[2] = T,
// aux[3] = n_kv.
//
// QSA_SELECT. n_kv in [1, 2^20]; K >= 1; T >= 1; N_POOL >= 1; MASK_STRIDE >= L_m = ceil(n_kv / 16); SCORE_STRIDE >=
// L_m + L_g; flags 0. One block per token row: the mask row (L_m lines), the score lines (L_m), the group maxima (L_g
// + 1), one zero line, the pool-index lines of a general row (ceil(N_POOL / 4) + 1) and its pool-cell lines
// (ceil(N_POOL / 16) + 1). RET_SCRATCH when it does not fit the budget.
// kind_plan: scratch_lines = the block, row_lines = L_m, tile_rows = 1, n_tiles = T, aux[0] = L_g, aux[1] = K,
// aux[2] = N_POOL, aux[3] = n_kv.
#pragma once

#include <stdint.h>

#include "tsr/plan.hpp"

namespace tsr {
namespace plan {
namespace qsa {

namespace qs = opl::qsas;
namespace ql = opl::qsel;

constexpr uint32_t ROW_LINES = 8u;               // one raw / pooled key: 128 f32
constexpr uint32_t QA_LINES_128 = 3u;            // QA_LINES(A32, 128): 4 blocks of 32 quants (2 lines) + 4 scales
constexpr uint32_t TILE = 16u;                   // rows of a stage-1 tile and pools of a stage-2 tile
constexpr uint32_t CG_MAX = 512u;                // score chunk: groups
constexpr uint32_t CG_MIN = 16u;
constexpr uint32_t N_KV_MAX = 16u * 65536u;      // 2^20 cells: the ATTQK / ATTPV group fields

TSR_PLAN_HOT constexpr uint32_t score_lines(uint32_t n_kv) { return (n_kv + 15u) >> 4; }          // L_s = L_m
TSR_PLAN_HOT constexpr uint32_t gm_lines(uint32_t n_kv) { return (score_lines(n_kv) + 15u) >> 4; }  // L_g
// Lines of one SCORE row: the scores, then the group maxima.
TSR_PLAN_HOT constexpr uint32_t score_row_lines(uint32_t n_kv) { return score_lines(n_kv) + gm_lines(n_kv); }
// QA_LINES(A32, K) of a query row of G heads (K = 128 G).
TSR_PLAN_HOT constexpr uint32_t query_qa_lines(uint32_t g) { return (g << 1) + ((g << 1) + 7u) / 8u; }

struct score_layout {
    uint32_t T, G, n_new, n_kv, e64, lg, flags;
    bool scoring;
    uint32_t cg;                 // chunk groups (0: no scoring)
    uint32_t C;                  // NUM_CH
    // offsets from the block's first line
    uint32_t s1_rows, s1_qa;                    // stage 1
    uint32_t s2_ids, s2_pos, s2_cpos, s2_p, s2_pv, s2_o, s2_st, s2_zero, s2_qa, s2_w, s2_vec;   // stage 2
    uint32_t s3_q, s3_x, s3_s, s3_gm, s3_zero;  // stage 3 (s3_s: two buffers of G x cg lines; s3_gm: two vectors)
    uint32_t total;
    uint32_t pv_lines;           // lines of one ATTPV partial (9 C)
};

TSR_PLAN_HOT constexpr uint32_t score_block(score_layout & f) {
    uint32_t o = 0u;
    f.s1_rows = o;
    o += TILE * ROW_LINES;
    f.s1_qa = o;
    o += TILE * QA_LINES_128;
    f.s2_ids = o;
    o += 8u;                                     // 16 pools x 4 ids = 4 lines, then the positions (1 line)
    f.s2_pos = f.s2_ids + 4u;
    f.s2_cpos = o;
    o += 1u;
    f.s2_p = o;
    o += TILE * 4u;
    f.pv_lines = 9u * f.C;
    f.s2_pv = o;
    o += TILE * 4u * f.pv_lines;
    f.s2_o = o;
    o += 4u * TILE * ROW_LINES;
    f.s2_st = o;
    o += TILE * 4u * 2u;
    f.s2_zero = o;
    o += 1u;
    f.s2_qa = o;
    o += TILE * QA_LINES_128;
    f.s2_w = o;
    o += ROW_LINES;
    f.s2_vec = o;
    o += 1u;
    f.s3_q = f.s3_x = f.s3_s = f.s3_gm = f.s3_zero = o;
    if (f.scoring) {
        f.s3_q = o;
        o += f.T * (f.G * ROW_LINES);
        f.s3_x = o;
        o += f.T * query_qa_lines(f.G);
        f.s3_s = o;
        o += 2u * f.G * f.cg;
        f.s3_gm = o;
        o += 2u * ((f.cg + 15u) >> 4);
        f.s3_zero = o;
        o += 1u;
    }
    f.total = o;
    return o;
}

// RET_OK (and *f), RET_BAD_RECORD or RET_SCRATCH (header comment).
TSR_PLAN_HOT constexpr uint32_t score_plan(const uint32_t * a, const plan_limits & l, score_layout * f) {
    if ((l.caps & CAPS_VU) == 0u || !attn::att_device(l)) return opl::RET_BAD_RECORD;
    const uint32_t fl = a[qs::FLAGS];
    if ((fl & ~qs::FLAGS_KNOWN) != 0u) return opl::RET_BAD_RECORD;
    const uint32_t T = a[qs::T_HEADS] & 0xFFFFu, G = a[qs::T_HEADS] >> 16;
    const uint32_t e64 = opl::geom_e64(a[qs::GEOM]), lg = opl::geom_lg(a[qs::GEOM]);
    const uint32_t n_kv = a[qs::N_KV], n_new = a[qs::N_NEW];
    if (T == 0u || G == 0u || G > qs::G_MAX || e64 != 2u || lg == 0u || n_kv == 0u || n_kv > N_KV_MAX ||
        n_new > (1u << 24) || uint64_t(G) * qs::D_IDX > l.k_max)
        return opl::RET_BAD_RECORD;
    if (uint64_t(n_kv) > uint64_t(attn::kv_cells(l.num_ch, lg))) return opl::RET_BAD_RECORD;
    const bool scoring = (fl & (qs::FLAG_POOL_ONLY | qs::FLAG_SKIP_SCORE)) == 0u;
    if (scoring && T > l.t_max) return opl::RET_BAD_RECORD;
    if (T > 1u && (a[qs::KRAW_STRIDE] < ROW_LINES || (scoring && a[qs::QIDX_STRIDE] < G * ROW_LINES)))
        return opl::RET_BAD_RECORD;
    if (scoring && T > 1u && a[qs::SCORE_STRIDE] < score_row_lines(n_kv)) return opl::RET_BAD_RECORD;
    if (scoring && a[qs::SCORE_STRIDE] < score_row_lines(n_kv)) return opl::RET_BAD_RECORD;
    const uint32_t rd = a[qs::ROPE_DIMS];
    const uint32_t nd = rd & 0xFFFFu, hd = rd >> 16;
    if (hd != qs::D_IDX || nd < 32u || nd > hd || (nd & 31u) != 0u) return opl::RET_BAD_RECORD;
    if (!attn::scale_ok(a[qs::EPS])) return opl::RET_BAD_RECORD;   // finite, normal, > 0
    score_layout r{};
    r.T = T;
    r.G = G;
    r.n_new = n_new;
    r.n_kv = n_kv;
    r.e64 = e64;
    r.lg = lg;
    r.flags = fl;
    r.scoring = scoring;
    r.C = l.num_ch;
    if (!scoring) {
        r.cg = 0u;
        score_block(r);
        *f = r;
        return r.total <= l.budget ? opl::RET_OK : opl::RET_SCRATCH;
    }
    for (uint32_t cg = CG_MAX; cg >= CG_MIN; cg >>= 1) {
        r.cg = cg;
        score_block(r);
        if (r.total <= l.budget) {
            *f = r;
            return opl::RET_OK;
        }
    }
    return opl::RET_SCRATCH;
}

struct select_layout {
    uint32_t T, K, n_kv, n_pool;
    uint32_t lm, lg_, pi, pc;       // lines of the mask row (= the score lines), the maxima, pool indices, pool cells
    uint32_t mask, score, gm, zero, pidx, pcell, total;
};

TSR_PLAN_HOT constexpr uint32_t select_plan(const uint32_t * a, const plan_limits & l, select_layout * f) {
    if ((l.caps & CAPS_VU) == 0u) return opl::RET_BAD_RECORD;
    const uint32_t n_kv = a[ql::N_KV], T = a[ql::T], K = a[ql::K], np = a[ql::N_POOL];
    if (a[ql::FLAGS] != 0u || n_kv == 0u || n_kv > N_KV_MAX || T == 0u || T > 0xFFFFu || K == 0u || np == 0u ||
        np > (1u << 24))
        return opl::RET_BAD_RECORD;
    select_layout r{};
    r.T = T;
    r.K = K;
    r.n_kv = n_kv;
    r.n_pool = np;
    r.lm = score_lines(n_kv);
    r.lg_ = gm_lines(n_kv);
    r.pi = (np + 3u) / 4u + 1u;
    r.pc = (np + 15u) / 16u + 1u;
    if (a[ql::MASK_STRIDE] < r.lm && T > 1u) return opl::RET_BAD_RECORD;
    if (a[ql::SCORE_STRIDE] < r.lm + r.lg_ && T > 1u) return opl::RET_BAD_RECORD;
    uint32_t o = 0u;
    r.mask = o;
    o += r.lm;
    r.score = o;
    o += r.lm;
    r.gm = o;
    o += r.lg_ + 1u;
    r.zero = o;
    o += 1u;
    r.pidx = o;
    o += r.pi;
    r.pcell = o;
    o += r.pc;
    r.total = o;
    *f = r;
    return o <= l.budget ? opl::RET_OK : opl::RET_SCRATCH;
}

}  // namespace qsa
}  // namespace plan

TSR_PLAN_HOT constexpr bool plan_qsa_score(const uint32_t * args, uint32_t n_args, const plan_limits & l, kind_plan * out) {
    if (n_args != opl::qsas::NARGS) return plan::plan_fail(out, opl::RET_BAD_RECORD);
    plan::qsa::score_layout f{};
    const uint32_t st = plan::qsa::score_plan(args, l, &f);
    if (st != opl::RET_OK) return plan::plan_fail(out, st);
    out->status = opl::RET_OK;
    out->scratch_lines = f.total;
    out->row_lines = plan::qsa::score_lines(f.n_kv);
    out->tile_rows = plan::qsa::TILE;
    const uint32_t nt = (f.n_new + plan::qsa::TILE - 1u) / plan::qsa::TILE;
    out->n_tiles = nt == 0u ? 1u : nt;
    out->flags = out->n_tiles == 1u ? plan::KP_ONE_TILE : 0u;
    out->aux[0] = f.cg;
    out->aux[1] = f.G;
    out->aux[2] = f.T;
    out->aux[3] = f.n_kv;
    return true;
}

TSR_PLAN_HOT constexpr bool plan_qsa_select(const uint32_t * args, uint32_t n_args, const plan_limits & l, kind_plan * out) {
    if (n_args != opl::qsel::NARGS) return plan::plan_fail(out, opl::RET_BAD_RECORD);
    plan::qsa::select_layout f{};
    const uint32_t st = plan::qsa::select_plan(args, l, &f);
    if (st != opl::RET_OK) return plan::plan_fail(out, st);
    out->status = opl::RET_OK;
    out->scratch_lines = f.total;
    out->row_lines = f.lm;
    out->tile_rows = 1u;
    out->n_tiles = f.T;
    out->flags = f.T == 1u ? plan::KP_ONE_TILE : 0u;
    out->aux[0] = f.lg_;
    out->aux[1] = f.K;
    out->aux[2] = f.n_pool;
    out->aux[3] = f.n_kv;
    return true;
}

}  // namespace tsr
