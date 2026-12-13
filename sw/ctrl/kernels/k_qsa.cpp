// k_qsa.cpp — the QSA kinds of the graph executor: QSA_SCORE (op list kind 0x25, two slots) and QSA_SELECT (0x26)
// (docs/design/06-software-verification.md "SW" §7.2, §7.5, SW-124 to SW-126; docs/design/03-attention-kv.md AT-23;
// handler interface tsr/exec.hpp, planners tsr/plan_qsa.hpp, references sw/ctrl/ref/qsa_ref.cpp).
//
// Qwen4's sparse-attention layers rate pools of four cells with a small indexer and let FLASH_ATTN attend to the best
// pools only. The index cache is two device planes of E = 128 per cell: RAW (V layout: the raw key of each token) and MEM
// (K layout: the pooled key at the four member cells of its pool). opl.hpp (qsas, qsel, PDESC) has the record words.
//
// QSA_SCORE, per record, in one ring block (plan_qsa.hpp has its layout):
//   1. the raw store, per tile of 16 rows: LD the raw-key rows, QACT A32 (K = 128), KVST (V plane RAW) at the cells of
//      the preload indices, runs of consecutive cells (as SET_ROWS_KV);
//   2. pooling, per tile of up to 16 new-pool entries: LD the ids and positions (device tensors), join, the RISC-V skips
//      the padding (four equal ids) and writes, per real pool, the four one-hot weight lines of its members and the
//      position; per member one ATTPV (G = 1, one group, LSUM) and one AMERGE INIT give the dequantized raw key row (the
//      weight 1.0 is exact up to the block floating point of a slice's pair of scales); the four member rows are summed in
//      the CPU's order and scaled by 1/4 (VOP ADD, ADD, ADD, MULC), RMS-normalized with the weight (RED.SUMSQ post RMS,
//      VOP MULCB), rotated (ROPE, NEOX), QACT A32, and KVST (K plane MEM) at each member cell;
//   3. the score, per token row (T <= T_MAX): the PDESC row gives the groups to score; QACT A32 of the query rows (K =
//      128 G); per chunk of up to CG groups ATTQK over MEM (G heads, one query token, the cell bounds of a LINEAR row),
//      then the VU: MAX with 0 (rectifier), MULC by the head weight, MULCADD over the heads in order, RED MAX per line
//      (the group maxima), ST of the score lines and of the maxima. Two score buffers alternate.
// QSA_SELECT, per token row (a ring block each): the visible pools are those of the PDESC row; with nv <= K all are
// kept; otherwise LD the score lines (a LINEAR row: those of its groups; else all lines and the pool lists), join, the RISC-V
// selects (a LINEAR row of 512 pools or more by a sample and a band of the scores that holds the K-th largest, counted in one pass; every other
// row, and a row whose band does not hold it, by a radix over the f32 bits in four passes of 256 buckets; ties to the smaller pool), the VU builds the mask of a LINEAR row
// (SUBC tau, MULC 2^127 twice, MIN with 0), join, the RISC-V corrects the edge words, the tail cells, the surplus ties and the NaN
// scores, ST of the row.
// The numerics are those of sw/ctrl/ref/qsa_ref.cpp, which composes the same references. Neither kind has a fast path.
#include "k_fast.hpp"
#include "k_mulmat.hpp"
#include "tsr/plan_attn.hpp"
#include "tsr/plan_qsa.hpp"

// The op list kinds this source handles (SW §6.9: .tsr_kinds entries at tsr/opl.hpp kind_rev).
TSR_KIND(QSA_SCORE);
TSR_KIND(QSA_SELECT);

namespace tsr {

namespace {

namespace qs = opl::qsas;
namespace ql = opl::qsel;
namespace pq = plan::qsa;
namespace at = plan::attn;

using kf::alloc_g;
using kf::push_g;

constexpr uint32_t S_INVN = 2u, S_EPS = 3u, S_M = 4u, S_TS = 5u, S_FS = 6u;   // s registers of RMS_NORM and ROPE (the shadow shares them)
constexpr uint32_t S_A = 10u, S_B = 11u;                                       // the constants of the kinds
constexpr uint32_t NEG_INF = 0xFF800000u, TWO127 = 0x7F000000u, F32_ONE = 0x3F800000u, F32_QUARTER = 0x3E800000u;
constexpr uint32_t ALL = 0xFFFFFFFFu;

TSR_HOT bool is_nan(uint32_t b) { return (b << 1) > 0xFF000000u; }   // the exponent all ones and a mantissa, either sign
// Words of SPM lines through the line-buffered alias (reads) and the exact window (stores).
TSR_HOT uint32_t spm_rd(spm base, uint32_t w) { return spm_lb_ptr<uint32_t>(base + (w >> 4))[w & 15u]; }
TSR_HOT void spm_wr(spm base, uint32_t w, uint32_t v) { spm_ptr<uint32_t>(base + (w >> 4))[w & 15u] = v; }

TSR_HOT void sreg(kind_ctx & ctx, uint32_t i, uint32_t bits) { kf::sreg_movi(kf::chk_t{}, ctx, i, bits, ctx.push_flags); }

// d = func(a, c = s[si]) over `rows` rows of m words (SETC reads no a).
TSR_HOT op vop_s(uint32_t func, spm d, spm a, uint32_t si, uint32_t m, uint32_t rows = 1u, uint32_t d_stride = 0u,
                 uint32_t a_stride = 0u) {
    vop_f f{};
    f.cmode = VOP_CMODE_SREG;
    f.func = func;
    f.si = si;
    f.d = d.line;
    f.a = func == VOP_FUNC_SETC ? 0u : a.line;
    f.m = m;
    f.rows = rows;
    f.d_stride = d_stride;
    f.a_stride = a_stride;
    return VOP(f);
}
// d = func(a, b), no c: `rows` rows of m words (a stride of 0 repeats a row).
TSR_HOT op vop_ab(uint32_t func, spm d, spm a, spm b, uint32_t m, uint32_t rows, uint32_t d_stride, uint32_t a_stride,
                  uint32_t b_stride) {
    vop_f f{};
    f.func = func;
    f.d = d.line;
    f.a = a.line;
    f.b = b.line;
    f.m = m;
    f.rows = rows;
    f.d_stride = d_stride;
    f.a_stride = a_stride;
    f.b_stride = b_stride;
    return VOP(f);
}

// The words of a SYNC NOP over two deps (one ticket that implies both).
TSR_HOT deps one_dep(deps d, uint32_t pf) { return d.b.none() ? d : deps{push_g(NOP(), d, pf)}; }

// ---------------------------------------------------------------------------------------------
// QSA_SELECT
// ---------------------------------------------------------------------------------------------
struct row_desc {
    uint32_t flags, p0, nv, a, nt, tail[3];
};

// What the selection reads: the pools of one row.
struct scan_t {
    bool linear;
    spm sl;                  // score words: linear: the row's lines from ga; general: all lines of the row
    uint32_t a, nv, ga;      // linear: the first member cell, the visible pools, the first group of a member
    spm pc;                  // general: pool cells, pool p0 + j at word pc_off + j
    uint32_t pc_off;
};

TSR_HOT uint32_t pool_bits(const scan_t & s, uint32_t j) {
    if (s.linear) return spm_rd(s.sl, s.a + 4u * j - (s.ga << 4));
    return spm_rd(s.sl, spm_rd(s.pc, s.pc_off + j));
}
// The score words of a linear row: pool j at word 4 j.
TSR_HOT const volatile uint32_t * pool_words(const scan_t & s) { return spm_lb_ptr<uint32_t>(s.sl) + (s.a - (s.ga << 4)); }
// f(j, bits) for every pool of the scan. The pool words of a linear scan are four words apart in consecutive lines of the line-buffered window.
template <class F> TSR_HOT void for_pools(const scan_t & s, F && f) {
    if (!s.linear) {
        for (uint32_t j = 0; j < s.nv; ++j) f(j, pool_bits(s, j));
        return;
    }
    const volatile uint32_t * p = pool_words(s);
    for (uint32_t j = 0; j < s.nv; ++j, p += 4) f(j, *p);
}

struct rx_t {
    uint32_t tau, take, n_eq, n_nan;
    bool all;               // at most `rank` candidates: every one is kept
};

// The rank-th largest value (1-based) among the pools that are not NaN (the bit patterns of non-negative floats are monotone): four passes
// over the bits [30:23], [22:15], [14:7], [6:0] with a 256-bucket histogram of the elements whose higher bits equal the chosen prefix. With at
// most `rank` candidates: all = true. After the last pass tau is exact, take = the number of the elements equal to tau that are among the
// best `rank`, n_eq the number of elements equal to tau. n_nan counts the NaN elements seen in the first pass. The select of any row that
// the sample and band select does not take (SW-140).
[[gnu::noinline]] void radix_kth(const scan_t & s, uint32_t rank, rx_t * o) {
    uint32_t hist[256];
    uint32_t prefix = 0u, pmask = 0u, rem = rank, n_cand = 0u, n_nan = 0u, bk = 0u;
    o->all = false;
    for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t shift = pass == 0u ? 23u : pass == 1u ? 15u : pass == 2u ? 7u : 0u;
        const uint32_t wm = pass == 3u ? 0x7Fu : 0xFFu;
        for (uint32_t i = 0; i <= wm; ++i) hist[i] = 0u;
        if (pass == 0u) {
            for_pools(s, [&](uint32_t, uint32_t b) {
                if (is_nan(b)) {
                    ++n_nan;
                    return;
                }
                ++hist[(b >> 23) & 0xFFu];
                ++n_cand;
            });
            o->n_nan = n_nan;
            if (n_cand <= rank) {
                o->all = true;
                o->tau = 0u;
                o->take = ALL;
                o->n_eq = 0u;
                return;
            }
        } else {
            for_pools(s, [&](uint32_t, uint32_t b) {
                if (is_nan(b) || ((b ^ prefix) & pmask) != 0u) return;
                ++hist[(b >> shift) & wm];
            });
        }
        for (bk = wm;; --bk) {
            if (hist[bk] >= rem || bk == 0u) break;
            rem -= hist[bk];
        }
        prefix |= bk << shift;
        pmask |= wm << shift;
    }
    o->tau = prefix;
    o->take = rem;
    o->n_eq = hist[bk];
}

// ---- the sample and band select of a linear row (SW-140) ----
// The key of a score is its bits shifted left once: the order of the bits [30:0] (the radix's order), a key above 0xFF000000 is a NaN.
constexpr uint32_t KEY_INF = 0xFF000000u;
constexpr uint32_t BAND_CAP = 1024u;
// The sample and then the band, in DTCM: a store into the SPM ring block would invalidate the line buffer that the score reads go through
// (CC §10.5) and cost a bridge access each.
uint32_t g_band[BAND_CAP + 4u];

// The rank-th largest key (0-based) of a[0 .. n), with the larger ones on its left and the smaller on its right: Wirth's selection, the pivot the
// median of three. False when the partitions' work passes a budget (an order made against it).
[[gnu::noinline]] bool nth_desc(uint32_t * a, int32_t n, int32_t k, uint32_t * out) {
    int32_t l = 0, h = n - 1;
    uint32_t budget = 12u * uint32_t(n) + 64u;
    while (l < h) {
        const uint32_t x = a[l], y = a[(l + h) >> 1], z = a[h];
        const uint32_t pv = x > y ? (y > z ? y : (x > z ? z : x)) : (x > z ? x : (y > z ? z : y));
        int32_t i = l, j = h;
        do {
            while (a[i] > pv) ++i;
            while (a[j] < pv) --j;
            if (i <= j) {
                const uint32_t t = a[i];
                a[i++] = a[j];
                a[j--] = t;
            }
        } while (i <= j);
        const uint32_t w = uint32_t(h - l) + 1u;
        if (w > budget) return false;
        budget -= w;
        if (k <= j) h = j;
        else if (k >= i) l = i;
        else break;
    }
    *out = a[k];
    return true;
}

uint32_t isqrt12(uint32_t v) {
    uint32_t r = 0u;
    for (uint32_t b = 1u << 12; b != 0u; b >>= 1)
        if ((r | b) * (r | b) <= v) r |= b;
    return r;
}

// The K-th largest key of the nv > K pools of a linear row from a sample: S keys at a fractional stride, sorted by rank; the K-th key lies between
// the sample's keys at the ranks r -+ m with m three standard deviations of a hypergeometric count (and 1) from r = K S / nv. One pass counts the
// keys above the upper bound (and the NaN scores) and keeps the keys of the band in DTCM; the K-th largest is then the (K - count)-th largest of the
// band. The result is exact whenever the counts say the band holds it (count < K <= count + band): the sample only chooses the bounds. False
// (the radix runs) when it does not, when no more than K pools have a score (the radix keeps them all), when the band does not fit, when the selection's budget runs out, and for a row of fewer than 512 pools or a K above 32,767.
[[gnu::noinline]] bool band_select(const scan_t & s, uint32_t K, rx_t * o) {
    const uint32_t nv = s.nv;
    if (nv < 512u || K >= 32768u) return false;
    const volatile uint32_t * const w0 = pool_words(s);
    uint32_t * const b = g_band;
    const uint32_t S = nv < 2048u ? 128u : nv < 5000u ? 256u : nv < 20000u ? 512u : 1024u;
    const uint32_t step = (nv << 11) / S;
    uint32_t pos = step >> 1;
    for (uint32_t i = 0; i < S; ++i, pos += step) {
        const uint32_t x = w0[(pos >> 11) << 2] << 1;
        b[i] = x > KEY_INF ? 0u : x;
    }
    const uint32_t p16 = (K << 16) / nv;
    const uint32_t m = ((3u * isqrt12(S * ((p16 * (65536u - p16)) >> 16)) + 255u) >> 8) + 1u;
    const int32_t r = int32_t((p16 * S) >> 16), k1 = r - int32_t(m), k2 = r + int32_t(m), n_s = int32_t(S);
    uint32_t hi = KEY_INF, lo = 0u;
    if (k1 >= 0 && !nth_desc(b, n_s, k1, &hi)) return false;
    const int32_t base = k1 >= 0 ? k1 + 1 : 0;
    if (k2 < n_s && !nth_desc(b + base, n_s - base, k2 - base, &lo)) return false;
    uint32_t above = 0u, n_nan = 0u;
    uint32_t * q = b;
    uint32_t * const qe = b + BAND_CAP;
    // A key below the band is the common one: its test is the only branch it takes. A line of four pools is one turn of the loop, and the room is
    // checked once for the line (the array has four words more than the band holds).
    auto visit = [&](uint32_t bits) {
        const uint32_t x = bits << 1;
        if (__builtin_expect(x >= lo, 0)) {
            if (x > hi) {
                if (x > KEY_INF) ++n_nan;
                else ++above;
            } else {
                *q++ = x;
            }
        }
    };
    const volatile uint32_t * p = w0;
    uint32_t j = 0;
    for (; j + 4u <= nv; j += 4u, p += 16) {
        visit(p[0]);
        visit(p[4]);
        visit(p[8]);
        visit(p[12]);
        if (q > qe) return false;
    }
    for (; j < nv; ++j, p += 4) visit(*p);
    if (q > qe) return false;
    const uint32_t nb = uint32_t(q - b);
    if (nv - n_nan <= K) return false;       // a row that keeps every non-NaN pool is the radix's (all): the result is the same there
    if (above >= K || above + nb < K) return false;
    uint32_t t;
    if (!nth_desc(b, int32_t(nb), int32_t(K - above - 1u), &t)) return false;
    uint32_t gt = 0u, eq = 0u;
    for (uint32_t i = 0; i < nb; ++i) {
        gt += b[i] > t;
        eq += b[i] == t;
    }
    o->all = false;
    o->tau = t >> 1;
    o->take = K - above - gt;
    o->n_eq = eq;
    o->n_nan = n_nan;
    return true;
}

[[gnu::noinline]] ticket qsa_select_run(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d,
                                                   kind_ctx & ctx) {
    uint32_t w[ql::NARGS];
    for (uint32_t i = 0; i < ql::NARGS; ++i) w[i] = a[i];
    if (n_args != ql::NARGS || kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    pq::select_layout f{};
    if (const uint32_t st = pq::select_plan(w, ctx.pl, &f)) return ctx.fail(st);
    const uint32_t T = f.T, K = f.K, n_kv = f.n_kv, lm = f.lm, np = f.n_pool;
    const uint32_t pf = ctx.push_flags;
    if (!ctx.pre_ok(w[ql::PDESC], opl::PDESC_HDR_WORDS + opl::PDESC_ROW_WORDS * T, 2u, opl::PRE_PDESC_ALIGN - 1u))
        return ctx.fail(opl::RET_BAD_RECORD);
    {
        const volatile uint32_t * hd = ctx.pre_lb(w[ql::PDESC]);
        const uint32_t m0 = hd[0], m1 = hd[1], m2 = hd[2], hf = hd[3];
        if (m0 != opl::PDESC_MAGIC || m1 != T || m2 != n_kv) return ctx.fail(opl::RET_BAD_RECORD);
        if ((hf & opl::PDESC_MASK) == 0u) return ticket{};      // FLASH_ATTN reads its MSUM: nothing to write
    }
    spm_ring & ring = *ctx.ring;
    const dram mask_d = from_handle(w[ql::MASK]), score_d = from_handle(w[ql::SCORE]);
    const dram pidx_d = from_handle(w[ql::POOL_IDXS]), pcell_d = from_handle(w[ql::POOL_CELLS]);
    const deps dd = one_dep(d, pf);
    ticket last{};
    for (uint32_t t = 0; t < T; ++t) {
        row_desc r;
        {
            const volatile uint32_t * p = ctx.pre_lb(w[ql::PDESC] + 4u * (opl::PDESC_HDR_WORDS + opl::PDESC_ROW_WORDS * t));
            r.flags = p[0];
            r.p0 = p[1];
            r.nv = p[2];
            r.a = p[3];
            r.nt = p[4];
            r.tail[0] = p[5];
            r.tail[1] = p[6];
            r.tail[2] = p[7];
        }
        const bool linear = (r.flags & opl::PDESC_LINEAR) != 0u;
        const uint32_t nv = r.nv, a0 = r.a, nt = r.nt;
        if (nt > 3u || (linear ? uint64_t(a0) + 4ull * nv + nt > n_kv : uint64_t(r.p0) + nv > np))
            return ctx.fail(opl::RET_BAD_RECORD);
        for (uint32_t j = 0; j < nt && !linear; ++j)
            if (r.tail[j] >= n_kv) return ctx.fail(opl::RET_BAD_RECORD);
        deps rd{};
        const spm blk = alloc_g(ring, f.total, &rd);
        if (!valid(blk)) return ctx.fail(opl::RET_SCRATCH);
        const spm MB = blk + f.mask, SB = blk + f.score, ZB = blk + f.zero, PI = blk + f.pidx, PC = blk + f.pcell;
        const dram sr = score_d + t * w[ql::SCORE_STRIDE];
        const deps ldd = mmk::first_deps(dd, rd);
        const bool big = nv > K;
        const uint32_t ga = a0 >> 4;
        const uint32_t gb = nv != 0u ? (a0 + 4u * nv - 1u) >> 4 : ga;           // last group with a member
        const uint32_t end = a0 + 4u * nv + nt;                                   // end of members and tails
        const uint32_t ge = end != a0 ? (end - 1u) >> 4 : ga;                     // last group with a member or a tail
        ticket ld{};
        // the row of -inf (every word of the mask lines, the padding words included)
        sreg(ctx, S_A, NEG_INF);
        ticket v = push_g(vop_s(VOP_FUNC_SETC, MB, MB, S_A, 16u * lm), rd, pf);
        // the data the row reads
        if (linear) {
            if (big) ld = push_g(LD(SB, sr + ga, gb - ga + 1u), ldd, pf);
        } else if (nv != 0u) {
            ld = push_g(LD(PI, pidx_d + (r.p0 >> 2), ((r.p0 + nv + 3u) >> 2) - (r.p0 >> 2)), ldd, pf);
            if (big) {
                ld = push_g(LD(PC, pcell_d + (r.p0 >> 4), ((r.p0 + nv + 15u) >> 4) - (r.p0 >> 4)), deps{}, pf);
                ld = push_g(LD(SB, sr, lm), deps{}, pf);
            }
        }
        scan_t s{};
        s.linear = linear;
        s.sl = SB;
        s.a = a0;
        s.nv = nv;
        s.ga = ga;
        s.pc = PC;
        s.pc_off = r.p0 & 15u;
        if (!ld.none()) join(ld);
        if (!linear) {
            // the cells of the pool lists, every visible pool, before anything is selected or written (as the reference does):
            // the member cells, and the score cell when the pools are rated
            for (uint32_t j = 0; j < nv; ++j) {
                for (uint32_t k = 0; k < 4u; ++k)
                    if (spm_rd(PI, (r.p0 & 3u) * 4u + 4u * j + k) >= n_kv) return ctx.fail(opl::RET_BAD_RECORD);
                if (big && spm_rd(PC, s.pc_off + j) >= n_kv) return ctx.fail(opl::RET_BAD_RECORD);
            }
        }
        uint32_t tau = 0u, take = ALL, n_eq = 0u, n_nan = 0u;
        if (big) {
            rx_t o;
            if (!(linear && band_select(s, K, &o))) radix_kth(s, K, &o);
            tau = o.tau;
            take = o.take;
            n_eq = o.n_eq;
            n_nan = o.n_nan;
        }
        // the mask of a linear row on the VU
        if (linear && (nv != 0u || nt != 0u)) {
            sreg(ctx, S_A, 0u);
            if (!big) {
                v = push_g(vop_s(VOP_FUNC_SETC, MB + ga, MB + ga, S_A, 16u * (ge - ga + 1u)), deps{}, pf);
            } else {
                push_g(vop_s(VOP_FUNC_SETC, ZB, ZB, S_A, 16u), deps{}, pf);
                sreg(ctx, S_A, tau);
                sreg(ctx, S_B, TWO127);
                const uint32_t nl = gb - ga + 1u;
                push_g(vop_s(VOP_FUNC_SUBC, MB + ga, SB, S_A, 16u * nl), deps{ld}, pf);
                push_g(vop_s(VOP_FUNC_MULC, MB + ga, MB + ga, S_B, 16u * nl), deps{}, pf);
                push_g(vop_s(VOP_FUNC_MULC, MB + ga, MB + ga, S_B, 16u * nl), deps{}, pf);
                // MIN with the zero line, one line per row
                v = push_g(vop_ab(VOP_FUNC_MIN, MB + ga, MB + ga, ZB, 16u, nl, 1u, 1u, 0u), deps{}, pf);
            }
        }
        join(v);
        if (linear) {
            // the words of the lines that are neither a member nor a tail
            const uint32_t lo_w = ga << 4, hi_w = ((big ? gb : ge) + 1u) << 4;
            if (nv != 0u || nt != 0u) {
                for (uint32_t c = lo_w; c < a0; ++c) spm_wr(MB, c, NEG_INF);
                for (uint32_t c = big ? a0 + 4u * nv : end; c < hi_w; ++c) spm_wr(MB, c, NEG_INF);
            }
            if (big) {
                for (uint32_t j = 0; j < nt; ++j) spm_wr(MB, a0 + 4u * nv + j, 0u);
                const bool ties = take != ALL && n_eq > take;
                if (ties || n_nan != 0u) {            // the surplus ties (pool order) and the NaN scores
                    uint32_t taken = 0u;
                    for_pools(s, [&](uint32_t j, uint32_t b) {
                        bool drop = is_nan(b);
                        if (!drop && ties && b == tau) {
                            if (taken < take) ++taken;
                            else drop = true;
                        }
                        if (drop)
                            for (uint32_t k = 0; k < 4u; ++k) spm_wr(MB, a0 + 4u * j + k, NEG_INF);
                    });
                }
            }
        } else {
            // the members of the kept pools (all when nv <= K) and the tail cells
            uint32_t taken = 0u;
            for (uint32_t j = 0; j < nv; ++j) {
                bool keep = true;
                if (big) {
                    const uint32_t b = pool_bits(s, j);
                    keep = !is_nan(b) && (b > tau || (b == tau && (take == ALL || taken < take)));
                    if (keep && b == tau && take != ALL) ++taken;
                }
                if (!keep) continue;
                for (uint32_t k = 0; k < 4u; ++k) spm_wr(MB, spm_rd(PI, (r.p0 & 3u) * 4u + 4u * j + k), 0u);
            }
            for (uint32_t j = 0; j < nt; ++j) spm_wr(MB, r.tail[j], 0u);
        }
        last = push_g(ST(MB, mask_d + t * w[ql::MASK_STRIDE], lm), dd, pf);
        ring.release(blk, last);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------
// QSA_SCORE
// ---------------------------------------------------------------------------------------------
TSR_HOT uint32_t idx_at(const volatile uint32_t * p, uint32_t i) {
    const uint32_t lo = p[2u * i], hi = p[2u * i + 1u];
    return hi == 0u ? lo : ~0u;
}

[[gnu::noinline, gnu::cold]] ticket qsa_score_run(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d,
                                                  kind_ctx & ctx) {
    uint32_t w[qs::NARGS];
    for (uint32_t i = 0; i < qs::NARGS; ++i) w[i] = a[i];
    if (n_args != qs::NARGS || kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    pq::score_layout f{};
    if (const uint32_t st = pq::score_plan(w, ctx.pl, &f)) return ctx.fail(st);
    const uint32_t T = f.T, G = f.G, n_new = f.n_new, n_kv = f.n_kv, LG = f.lg, C = f.C, pf = ctx.push_flags;
    if (!ctx.pre_ok(w[qs::KIDX], T, 3u, opl::PRE_KVIDX_ALIGN - 1u) ||
        !ctx.pre_ok(w[qs::PDESC], opl::PDESC_HDR_WORDS + (f.scoring ? opl::PDESC_ROW_WORDS * T : 0u), 2u, opl::PRE_PDESC_ALIGN - 1u))
        return ctx.fail(opl::RET_BAD_RECORD);
    const uint32_t cells = at::kv_cells(C, LG);
    // every raw-store index first (nothing is pushed for a record with a bad one)
    {
        const volatile uint32_t * ix = ctx.pre_lb(w[qs::KIDX]);
        for (uint32_t i = 0; i < T; ++i)
            if (idx_at(ix, i) >= cells) return ctx.fail(opl::RET_BAD_RECORD);
    }
    if (f.scoring) {
        const volatile uint32_t * hd = ctx.pre_lb(w[qs::PDESC]);
        const uint32_t m0 = hd[0], m1 = hd[1], m2 = hd[2];
        if (m0 != opl::PDESC_MAGIC || m1 != T || m2 != n_kv) return ctx.fail(opl::RET_BAD_RECORD);
    }
    spm_ring & ring = *ctx.ring;
    deps rd{};
    const spm blk = alloc_g(ring, f.total, &rd);
    if (!valid(blk)) return ctx.fail(opl::RET_SCRATCH);
    const uint32_t tmax = ctx.pl.t_max;
    const deps dd = one_dep(d, pf);
    // the ring's deps gate the first op of every unit that writes the block (the DMA queue carries them on the first LD)
    ticket bt{};
    if (!rd.a.none()) bt = push_g(NOP(), rd, pf);
    bool qact_first = true, vu_first = true, mvm_first = true;
    auto gate = [&](bool & first, deps x) -> deps {
        if (!first || bt.none()) return x;
        first = false;
        const deps y = one_dep(x, pf);
        return y.a.none() ? deps{bt} : deps{y.a, bt};
    };
    const dram kraw_d = from_handle(w[qs::KRAW]), qidx_d = from_handle(w[qs::QIDX]);
    const dram score_d = from_handle(w[qs::SCORE]), newp_d = from_handle(w[qs::NEWP]), newpos_d = from_handle(w[qs::NEWPOS]);
    ticket last{}, ks{};      // the last DMA op, the last KVST

    // 1. the raw store ---------------------------------------------------------------------
    {
        const spm RW = blk + f.s1_rows, QA = blk + f.s1_qa;
        ticket qprev{}, kprev{};
        for (uint32_t r0 = 0; r0 < T; r0 += pq::TILE) {
            const uint32_t n = T - r0 < pq::TILE ? T - r0 : pq::TILE;
            const deps first = r0 == 0u ? mmk::first_deps(dd, rd) : deps{qprev};
            const ticket ld = kf::load_rows(kf::chk_t{}, RW, kraw_d, w[qs::KRAW_STRIDE], pq::ROW_LINES, r0, n, first, pf);
            ticket q{};
            for (uint32_t j = 0; j < n; j += tmax) {
                const uint32_t tq = n - j < tmax ? n - j : tmax;
                deps qd = j == 0u ? (kprev.none() ? deps{ld} : deps{ld, kprev}) : deps{};
                if (j == 0u) qd = gate(qact_first, qd);
                q = push_g(QACT(qa::a32, QA + j * pq::QA_LINES_128, RW + j * pq::ROW_LINES, 128u, tq, pq::ROW_LINES), qd, pf);
            }
            // runs of consecutive cells
            const volatile uint32_t * ix = ctx.pre_lb(w[qs::KIDX]);
            uint32_t cell_of[pq::TILE];
            for (uint32_t i = 0; i < n; ++i) cell_of[i] = idx_at(ix, r0 + i);
            for (uint32_t i = 0; i < n;) {
                uint32_t run = 1u;
                while (i + run < n && cell_of[i + run] == cell_of[i] + run) ++run;
                ks = push_g(KVST({.kv = 1u, .n_rows_m1 = run - 1u, .src = (QA + i * pq::QA_LINES_128).line, .base = w[qs::RAW_PLANE],
                                  .e64 = 2u, .lg = LG, .c0 = cell_of[i], .src_stride = 0u}),
                            deps{q}, pf);
                i += run;
            }
            qprev = q;
            kprev = ks;
        }
        last = ks;
    }

    // 2. the pooled keys -------------------------------------------------------------------
    if (n_new != 0u) {
        const spm IDS = blk + f.s2_ids, POS = blk + f.s2_pos, CPOS = blk + f.s2_cpos, PP = blk + f.s2_p, PV = blk + f.s2_pv,
                  O = blk + f.s2_o, SA = blk + f.s2_st, Z = blk + f.s2_zero, QA = blk + f.s2_qa, WN = blk + f.s2_w,
                  V = blk + f.s2_vec;
        const uint32_t nd = w[qs::ROPE_DIMS] & 0xFFFFu;
        const bool fs = w[qs::ROPE_FS] != F32_ONE;
        const ticket ldw = push_g(LD(WN, from_handle(w[qs::KNORM_W]), pq::ROW_LINES), deps{}, pf);
        sreg(ctx, S_B, 0u);
        push_g(vop_s(VOP_FUNC_SETC, Z, Z, S_B, 16u), gate(vu_first, deps{}), pf);
        sreg(ctx, S_INVN, w[qs::INV_D]);
        sreg(ctx, S_EPS, w[qs::EPS]);
        sreg(ctx, S_B, F32_QUARTER);
        sreg(ctx, S_TS, w[qs::ROPE_TS]);
        sreg(ctx, S_M, w[qs::ROPE_M]);
        if (fs) sreg(ctx, S_FS, w[qs::ROPE_FS]);
        ticket tile_last{};
        for (uint32_t i0 = 0; i0 < n_new; i0 += pq::TILE) {
            const uint32_t B = n_new - i0 < pq::TILE ? n_new - i0 : pq::TILE;
            if (!tile_last.none()) join(tile_last);         // the previous tile's lines are free
            ticket ld = push_g(LD(IDS, newp_d + (i0 >> 2), (B + 3u) >> 2), deps{}, pf);
            ld = push_g(LD(POS, newpos_d + (i0 >> 4), 1u), deps{}, pf);
            join(ld);
            uint32_t nreal = 0u;
            uint32_t mem[pq::TILE][4];
            for (uint32_t e = 0; e < B; ++e) {
                uint32_t m[4];
                for (uint32_t k = 0; k < 4u; ++k) m[k] = spm_rd(IDS, 4u * e + k);
                if (m[0] == m[1] && m[1] == m[2] && m[2] == m[3]) continue;      // padding
                for (uint32_t k = 0; k < 4u; ++k)
                    if (m[k] >= cells) return ctx.fail(opl::RET_BAD_RECORD);
                const uint32_t pos = spm_rd(POS, e);
                for (uint32_t k = 0; k < 4u; ++k) {
                    mem[nreal][k] = m[k];
                    const uint32_t line = 4u * nreal + k;
                    for (uint32_t x = 0; x < 16u; ++x) spm_wr(PP + line, x, 0u);
                    spm_wr(PP + line, m[k] & 15u, F32_ONE);
                }
                spm_wr(CPOS, nreal, pos);
                ++nreal;
            }
            if (nreal == 0u) {
                tile_last = ticket{};
                continue;
            }
            const uint32_t pvl = f.pv_lines;
            for (uint32_t c = 0; c < nreal; ++c)
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t id = 4u * c + k;
                    deps pd = i0 == 0u && c == 0u && k == 0u ? deps{ks} : deps{};
                    if (id == 0u) pd = gate(mvm_first, pd);
                    const ticket pv = push_g(ATTPV({.fmt = at::KV_FMT_Q8_0, .lsum = 1u, .g_m1 = 0u, .hg0 = 0u, .dst = (PV + id * pvl).line,
                                                    .p = (PP + id).line, .base = w[qs::RAW_PLANE], .e64 = 2u, .dcode = 1u,
                                                    .tq_m1 = 0u, .gs_m1 = 0u, .pstride = 0u, .u0 = mem[c][k] >> 4, .n_groups = 1u,
                                                    .lg = LG, .cstride = 0u}),
                                             pd, pf);
                    push_g(AMERGE({.init = 1u, .orun = (O + k * (pq::TILE * pq::ROW_LINES) + c * pq::ROW_LINES).line,
                                            .parts = (PV + id * pvl).line, .mk = Z.line, .st = (SA + 2u * id).line, .r = 1u,
                                            .dcode = 1u, .scale = F32_ONE, .cstride = 0u}),
                                    deps{pv}, pf);
                }
            const spm O0 = O, O1 = O + pq::TILE * pq::ROW_LINES, O2 = O + 2u * pq::TILE * pq::ROW_LINES,
                      O3 = O + 3u * pq::TILE * pq::ROW_LINES;
            const uint32_t R8 = pq::ROW_LINES;
            push_g(vop_ab(VOP_FUNC_ADD, O0, O0, O1, 128u, nreal, R8, R8, R8), deps{}, pf);
            push_g(vop_ab(VOP_FUNC_ADD, O0, O0, O2, 128u, nreal, R8, R8, R8), deps{}, pf);
            push_g(vop_ab(VOP_FUNC_ADD, O0, O0, O3, 128u, nreal, R8, R8, R8), deps{}, pf);
            push_g(vop_s(VOP_FUNC_MULC, O0, O0, S_B, 128u, nreal, R8, R8), deps{}, pf);
            {
                red_f rf{};
                rf.kind = RED_KIND_SUMSQ;
                rf.post = RED_POST_RMS;
                rf.sk = S_INVN;
                rf.se = S_EPS;
                rf.d = V.line;
                rf.a = O0.line;
                rf.m = 128u;
                rf.rows = nreal;
                rf.a_stride = R8;
                push_g(RED(rf), deps{}, pf);
                vop_f vf{};
                vf.cmode = VOP_CMODE_VEC;
                vf.func = VOP_FUNC_MULCB;
                vf.d = O0.line;
                vf.a = O0.line;
                vf.b = WN.line;
                vf.c = V.line;
                vf.m = 128u;
                vf.rows = nreal;
                vf.d_stride = R8;
                vf.a_stride = R8;
                vf.b_stride = 0u;
                push_g(VOP(vf), deps{ldw}, pf);
            }
            const ticket rp = push_g(ROPE({.mode = ROPE_MODE_NEOX, .ff = 0u, .fs = fs ? 1u : 0u, .atab = 0u, .sm = S_M, .sts = S_TS,
                                           .sfs = fs ? S_FS : 0u, .d = O0.line, .src = O0.line, .pos = CPOS.line, .table = 0u,
                                           .head_dim = 128u, .n_dims = nd, .n_heads = 1u, .t = nreal, .src_stride = 0u, .d_stride = 0u}),
                                     deps{}, pf);
            ticket q{};
            for (uint32_t j = 0; j < nreal; j += tmax) {
                const uint32_t tq = nreal - j < tmax ? nreal - j : tmax;
                deps qd = j == 0u ? deps{rp} : deps{};
                if (j == 0u) qd = gate(qact_first, qd);
                q = push_g(QACT(qa::a32, QA + j * pq::QA_LINES_128, O0 + j * R8, 128u, tq, R8), qd, pf);
            }
            for (uint32_t c = 0; c < nreal; ++c)
                for (uint32_t k = 0; k < 4u; ++k)
                    ks = push_g(KVST({.kv = 0u, .n_rows_m1 = 0u, .src = (QA + c * pq::QA_LINES_128).line, .base = w[qs::MEM_PLANE],
                                      .e64 = 2u, .lg = LG, .c0 = mem[c][k], .src_stride = 0u}),
                                deps{q}, pf);
            tile_last = ks;
        }
        last = ks;
    }

    // 3. the score -------------------------------------------------------------------------
    if (f.scoring) {
        const uint32_t Ls = pq::score_lines(n_kv), CG = f.cg;
        const uint32_t xl = pq::query_qa_lines(G), gml = (CG + 15u) >> 4;
        const spm Q = blk + f.s3_q, X = blk + f.s3_x, Sb = blk + f.s3_s, GM = blk + f.s3_gm, Z = blk + f.s3_zero;
        const ticket qld = kf::load_rows(kf::chk_t{}, Q, qidx_d, w[qs::QIDX_STRIDE], G * pq::ROW_LINES, 0u, T, deps{}, pf);
        const ticket qq = push_g(QACT(qa::a32, X, Q, 128u * G, T, G * pq::ROW_LINES), gate(qact_first, deps{qld}), pf);
        sreg(ctx, S_B, 0u);
        push_g(vop_s(VOP_FUNC_SETC, Z, Z, S_B, 16u), gate(vu_first, deps{}), pf);
        sreg(ctx, S_A, w[qs::W_HEAD]);
        const uint32_t gs = G < tmax ? G : tmax;
        ticket st_done[2] = {};
        uint32_t chunk = 0u;
        for (uint32_t t = 0; t < T; ++t) {
            row_desc r;
            {
                const volatile uint32_t * p = ctx.pre_lb(w[qs::PDESC] + 4u * (opl::PDESC_HDR_WORDS + opl::PDESC_ROW_WORDS * t));
                r.flags = p[0];
                r.nv = p[2];
                r.a = p[3];
            }
            const bool linear = (r.flags & opl::PDESC_LINEAR) != 0u;
            uint32_t g0 = 0u, g1 = Ls;
            if (linear) {
                if (r.nv == 0u) continue;
                if (uint64_t(r.a) + 4ull * r.nv > n_kv) return ctx.fail(opl::RET_BAD_RECORD);
                g0 = (r.a >> 4) & ~15u;
                g1 = (r.a + 4u * r.nv + 15u) >> 4;
            }
            const dram sr = score_d + t * w[qs::SCORE_STRIDE];
            for (uint32_t c0 = g0; c0 < g1; c0 += CG, ++chunk) {
                const uint32_t ng = g1 - c0 < CG ? g1 - c0 : CG, b = chunk & 1u;
                const spm S = Sb + b * (G * CG), GMv = GM + b * gml;
                uint32_t lo = 0u, hi = 16u * ng;
                if (linear) {
                    const int64_t l = int64_t(r.a) - 16 * int64_t(c0), h = int64_t(r.a) + 4 * int64_t(r.nv) - 16 * int64_t(c0);
                    lo = uint32_t(l < 0 ? 0 : (l > int64_t(16u * ng) ? int64_t(16u * ng) : l));
                    hi = uint32_t(h < int64_t(lo) ? int64_t(lo) : (h > int64_t(16u * ng) ? int64_t(16u * ng) : h));
                }
                ticket qk{};
                for (uint32_t hg0 = 0; hg0 < G; hg0 += gs) {
                    const uint32_t g_ = G - hg0 < gs ? G - hg0 : gs;
                    deps kd{};
                    if (hg0 == 0u) {
                        if (chunk == 0u) kd = ks.none() ? deps{qq} : deps{qq, ks};
                        else if (!st_done[b].none()) kd = deps{st_done[b]};
                        if (chunk == 0u) kd = gate(mvm_first, kd);
                    }
                    qk = push_g(ATTQK({.fmt = at::KV_FMT_Q8_0, .g_m1 = G - 1u, .hg0 = hg0, .dst = S.line, .x = (X + t * xl).line,
                                       .base = w[qs::MEM_PLANE], .e64 = 2u, .dcode = 1u, .tq_m1 = 0u, .gs_m1 = g_ - 1u, .rstride = 0u,
                                       .u0 = c0, .n_groups = ng, .c_lo = lo, .c_hi = hi, .mdst = 0u}),
                                kd, pf);
                }
                push_g(vop_ab(VOP_FUNC_MAX, S, S, Z, 16u, G * ng, 1u, 1u, 0u), deps{qk}, pf);
                push_g(vop_s(VOP_FUNC_MULC, S, S, S_A, 16u * ng), deps{}, pf);
                for (uint32_t h = 1; h < G; ++h) {
                    vop_f vf{};
                    vf.cmode = VOP_CMODE_SREG;
                    vf.func = VOP_FUNC_MULCADD;
                    vf.si = S_A;
                    vf.d = S.line;
                    vf.a = (S + h * ng).line;
                    vf.b = S.line;
                    vf.m = 16u * ng;
                    vf.rows = 1u;
                    push_g(VOP(vf), deps{}, pf);
                }
                red_f rf{};
                rf.kind = RED_KIND_MAX;
                rf.post = RED_POST_NONE;
                rf.d = GMv.line;
                rf.a = S.line;
                rf.m = 16u;
                rf.rows = ng;
                rf.a_stride = 1u;
                const ticket red = push_g(RED(rf), deps{}, pf);
                last = push_g(ST(S, sr + c0, ng), deps{red}, pf);
                last = push_g(ST(GMv, sr + Ls + (c0 >> 4), (ng + 15u) >> 4), deps{}, pf);
                st_done[b] = last;
            }
        }
    }
    if (!last.none()) ring.release(blk, last);
    return last;
}

}  // namespace

ticket kind_qsa_score(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    return qsa_score_run(a, n_args, kflags, d, ctx);
}
ticket kind_qsa_select(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    return qsa_select_run(a, n_args, kflags, d, ctx);
}

}  // namespace tsr
