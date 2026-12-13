// k_hc.cpp — the Qwen4 kinds of the graph executor: HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27) (docs/design/
// 06-software-verification.md "SW" §7.5, SW-122, SW-123; handler interface tsr/exec.hpp, SW §7.3; planning tsr/plan_hc.hpp; references
// sw/ctrl/ref/hc_ref.cpp, which composes the same tsr_ref calls in the same order). They are built from existing tile ops (LD, QACT, MVM, VOP,
// RED, SOP, ST); nothing here needs a new RTL op. None has a fast path: a record is long (HC_MIX 8 + 2 hc VU ops per tile) and runs once or
// twice per layer.
//
// Deps (exec.hpp contract). The op's predecessors d (and the ring block's release tickets, DMA tickets dropped: queue order implies them) go on
// the first LD of the first tile. A VU op depends on the last LD of the data it reads (a DMA ticket implies the earlier LDs); the VU queue
// order orders the other VU ops. QACT depends on the VU op that wrote its source, MVM on its QACT, the VU op that reads an MVM's rows on
// that MVM, a ST on the last VU op that writes its source. The returned ticket is the op's last ST (the DMA queue is in order, so it implies
// every earlier DMA op; every other op of the record is a dependency of some VU op the last ST waits for).
//
// HC_MIX, per tile of nt tokens in one ring block (plan_hc.hpp hc_mix_layout), n = n_embd, hc streams, L = n / 16, hl = hc L:
//   LD x (nt rows of hl lines; one LD when dense), LD the norm weight (hc rows of L lines; the first RED.SUMSQ waits for the load of x alone, the first
//   VOP.MULCB for the weight's, SW-142); SOP.MOVI s2 = 1/n, s3 = eps, s4 = S_DOWN, s5 = S_PRE,
//   s6 = +0 (each only when the launch's s-register shadow does not hold it); per token RED.SUMSQ (post RMS, rows = hc, one factor per stream into
//   its own line) and VOP.MULCB in place (the RMS_NORM kind's ops with a weight of period hc: xn = FM(FM(x, c_r), w_r));
//   QACT(xn, K = hc n), MVM W_DOWN (N_DOWN rows) -> y, VOP.MULC y by S_DOWN (the MUL_MAT_SCALE epilogue's FM(dot, s)); ST the line of the inject
//   words (word N_LO of y) to INJ + t INJ_STRIDE; VOP.SILU on the lo words, QACT (K = N_LO), MVM W_UP (hc n rows, one MVM: the weight's rows
//   are spread over the channels by its row count, so the stream blocks cannot be separate MVMs) -> gate; VOP.SIGMOID gate; VOP.MUL p = xn gate
//   (in place over the gate); the sum over the streams as VOPs over the tile's tokens: FULL ADDC(p0, +0), ADD ..., then ADDMULC (the last p and
//   the scale S_PRE: FM(FA(acc, p), s)); HEAD ADD(p0, p1), ADD ..., ADDMULC; ST the mixed rows. PRE_ONLY: LD xn and the gate, no norm and no MVM.
//
// HC_POST per tile: LD res (nt rows of hc L lines), x (nt rows of L), the inject lines (nt, one line each); VOP.SIGMOID, VOP.MULC by S_POST on the
// inject lines (rows = nt, m = hc; not with FLAG_POST); per token VOP.MULCADD res = FA(FM(x, w_r), res_r) with x at row stride 0 and w the inject
// line as the row vector (cmode VEC); ST the rows.
//
// PLE_GATE per tile: LD k (A), q (B), value; VOP.MUL k = k q (rows = nt hc), per token RED.SUM (rows = hc, one line of dot products), VOP.MULC by SCALE,
// then per stream SOPs (LDS; |s| = MAX(s, FM(s, -1)); MAX with the clamp; SQ; the sign MIN(MAX(FM(s, 2^127), -1), 1); FM; STS), VOP.SIGMOID
// on the gate lines, per token VOP.MULC q = value * gate_r (rows = hc, value at row stride 0, gates as the row vector); ST. FLAG_GATE_ONLY: ST the
// gate lines.
#include "k_elem.hpp"

#include "tsr/plan_hc.hpp"

// The op list kinds this source handles (SW §6.9: .tsr_kinds entries at tsr/opl.hpp kind_rev).
TSR_KIND(HC_MIX);
TSR_KIND(HC_POST);
TSR_KIND(PLE_GATE);

namespace tsr {

namespace {

using kf::alloc_g;
using kf::push_g;

constexpr uint32_t VEC = VOP_CMODE_VEC, SR = VOP_CMODE_SREG, NOC = VOP_CMODE_NONE;
constexpr uint32_t S_INVN = 2u, S_EPS = 3u, S_DOWN = 4u, S_PRE = 5u, S_ZERO = 6u;                          // HC_MIX
constexpr uint32_t S_POST = 4u;                                                                           // HC_POST
constexpr uint32_t S_SCALE = 4u, S_T0 = 8u, S_T1 = 9u, S_T2 = 10u, S_NEG1 = 12u, S_POS1 = 13u, S_CLAMP = 14u;   // PLE_GATE (12, 13: SCALE's)
constexpr uint32_t F32_NEG1 = 0xBF800000u, F32_POS1 = 0x3F800000u, F32_BIG = 0x7F000000u;                  // -1, +1, 2^127

uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

// One VOP: d = func(a, b, c) over `rows` rows of m elements; every operand a line with a stride in lines (a stride 0 repeats the row).
struct vo {
    uint32_t func, cmode, si, d, a, b, c, m, rows, ds, as, bs;
};
[[gnu::noinline]] ticket pvop(const vo & v, deps dd, uint32_t pf) {
    vop_f f{};
    f.cmode = v.cmode;
    f.func = v.func;
    f.si = v.si;
    f.d = v.d;
    f.a = v.a;
    f.b = v.b;
    f.c = v.c;
    f.m = v.m;
    f.rows = v.rows;
    f.d_stride = v.ds;
    f.a_stride = v.as;
    f.b_stride = v.bs;
    return push_g(kf::vop_fast(f), dd, pf);
}
[[gnu::noinline]] ticket pred(uint32_t kind, uint32_t post, uint32_t d, uint32_t a, uint32_t m, uint32_t rows, uint32_t as, deps dd, uint32_t pf) {
    red_f f{};
    f.kind = kind;
    f.post = post;
    f.sk = post == RED_POST_RMS ? S_INVN : 0u;
    f.se = post == RED_POST_RMS ? S_EPS : 0u;
    f.d = d;
    f.a = a;
    f.m = m;
    f.rows = rows;
    f.a_stride = as;
    return push_g(kf::red_fast(f), dd, pf);
}
// An SOP of the PLE gate chain: sub, sd = dst s register, sa, sb, imm, word address.
[[gnu::noinline]] ticket psop(uint32_t sub, uint32_t sd, uint32_t sa, uint32_t sb, uint32_t imm, uint32_t addr, uint32_t pf) {
    sop_f f{};
    f.sub = sub;
    f.sd = sd;
    f.sa = sa;
    f.sb = sb;
    f.imm = imm;
    f.addr = addr;
    return push_g(SOP(f), deps{}, pf);
}
[[gnu::noinline]] ticket pld(spm dst, dram src, uint32_t lines, deps dd, uint32_t pf) { return push_g(LD(dst, src, lines), dd, pf); }
[[gnu::noinline]] ticket pst(spm src, dram dst, uint32_t lines, deps dd, uint32_t pf) { return push_g(ST(src, dst, lines), dd, pf); }

// Rows [r0, r0 + nr) of a DRAM row tensor (stride lines apart; `lines` per row) into dst, packed: one LD when dense or nr = 1, else one per row. The
// first LD carries `first`; returns the last.
ticket load_rows(spm dst, dram src, uint32_t stride, uint32_t lines, uint32_t r0, uint32_t nr, deps first, uint32_t pf) {
    if (nr == 1u || stride == lines) return pld(dst, src + r0 * stride, nr * lines, first, pf);
    ticket last{};
    for (uint32_t i = 0; i < nr; ++i) last = pld(dst + i * lines, src + (r0 + i) * stride, lines, i == 0u ? first : deps{}, pf);
    return last;
}
ticket store_rows(spm src, dram dst, uint32_t stride, uint32_t lines, uint32_t r0, uint32_t nr, deps first, uint32_t pf) {
    if (nr == 1u || stride == lines) return pst(src, dst + r0 * stride, nr * lines, first, pf);
    ticket last{};
    for (uint32_t i = 0; i < nr; ++i) last = pst(src + i * lines, dst + (r0 + i) * stride, lines, i == 0u ? first : deps{}, pf);
    return last;
}

// The first LD's deps of tile k: the op's deps and the block's ring deps for the first tile, the ring deps alone after it.
deps first_of(bool first_tile, deps d, deps rd) { return first_tile ? ek::first_deps(d, rd) : kf::drop_dma(rd); }

// ---------------------------------------------------------------------------------------------
// HC_POST
// ---------------------------------------------------------------------------------------------
namespace hp = opl::hcpost;

[[gnu::noinline, gnu::cold]] ticket hc_post_run(const uint32_t * w, const kind_plan & kp, deps d, kind_ctx & ctx) {
    const uint32_t pf = ctx.push_flags;
    const dram dst = from_handle(w[hp::DST]), res = from_handle(w[hp::RES]), x = from_handle(w[hp::X]), inj = from_handle(w[hp::INJ]);
    const uint32_t n = w[hp::N_EMBD], hc = w[hp::HC], T = w[hp::T], L = kp.row_lines, tt = kp.tile_rows, hl = hc * L;
    const bool post = (w[hp::FLAGS] & hp::FLAG_POST) != 0u;
    if (!post) ek::sreg_set(true, ctx, S_POST, w[hp::S_POST], pf);
    spm_ring & ring = *ctx.ring;
    ticket last{};
    for (uint32_t t0 = 0; t0 < T; t0 += tt) {
        const uint32_t nt = min_u(tt, T - t0);
        deps rd{};
        const spm B = alloc_g(ring, nt * (hl + L + 1u), &rd);
        if (!valid(B)) return ctx.fail(opl::RET_SCRATCH);
        const spm X = B + nt * hl, J = X + nt * L;
        load_rows(B, res, w[hp::RES_STRIDE], hl, t0, nt, first_of(t0 == 0u, d, rd), pf);
        load_rows(X, x, w[hp::X_STRIDE], L, t0, nt, deps{}, pf);
        const ticket ld = load_rows(J, inj, w[hp::INJ_STRIDE], 1u, t0, nt, deps{}, pf);
        ticket vt{};
        deps dd{ld};
        if (!post) {
            vt = pvop({VOP_FUNC_SIGMOID, NOC, 0u, J.line, J.line, 0u, 0u, hc, nt, 1u, 1u, 0u}, dd, pf);
            vt = pvop({VOP_FUNC_MULC, SR, S_POST, J.line, J.line, 0u, 0u, hc, nt, 1u, 1u, 0u}, deps{}, pf);
            dd = deps{};
        }
        for (uint32_t i = 0; i < nt; ++i) {
            vt = pvop({VOP_FUNC_MULCADD, VEC, 0u, B.line + i * hl, X.line + i * L, B.line + i * hl, J.line + i, n, hc, L, 0u, L}, dd, pf);
            dd = deps{};
        }
        last = store_rows(B, dst, w[hp::DST_STRIDE], hl, t0, nt, deps{vt}, pf);
        ring.release(B, last);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------
// PLE_GATE
// ---------------------------------------------------------------------------------------------
namespace pg = opl::plegate;

[[gnu::noinline, gnu::cold]] ticket ple_gate_run(const uint32_t * w, const kind_plan & kp, deps d, kind_ctx & ctx) {
    const uint32_t pf = ctx.push_flags;
    const dram dst = from_handle(w[pg::DST]), ka = from_handle(w[pg::A]), kb = from_handle(w[pg::B]), kv = from_handle(w[pg::VALUE]);
    const uint32_t n = w[pg::N], hc = w[pg::HC], T = w[pg::T], L = kp.row_lines, tt = kp.tile_rows, hl = hc * L;
    const bool gate_only = (w[pg::FLAGS] & pg::FLAG_GATE_ONLY) != 0u;
    ek::sreg_set(true, ctx, S_SCALE, w[pg::SCALE], pf);
    ek::sreg_set(true, ctx, S_NEG1, F32_NEG1, pf);
    ek::sreg_set(true, ctx, S_POS1, F32_POS1, pf);
    ek::sreg_set(true, ctx, S_CLAMP, w[pg::CLAMP_MIN], pf);
    spm_ring & ring = *ctx.ring;
    ticket last{};
    for (uint32_t t0 = 0; t0 < T; t0 += tt) {
        const uint32_t nt = min_u(tt, T - t0);
        deps rd{};
        const uint32_t lv = gate_only ? 0u : L;
        const spm A = alloc_g(ring, nt * (2u * hl + lv + 2u), &rd);
        if (!valid(A)) return ctx.fail(opl::RET_SCRATCH);
        const spm Q = A + nt * hl, V = Q + nt * hl, S = V + nt * lv, G = S + nt;
        load_rows(A, ka, w[pg::A_STRIDE], hl, t0, nt, first_of(t0 == 0u, d, rd), pf);
        ticket ld = load_rows(Q, kb, w[pg::B_STRIDE], hl, t0, nt, deps{}, pf);
        if (!gate_only) ld = load_rows(V, kv, w[pg::VALUE_STRIDE], L, t0, nt, deps{}, pf);
        pvop({VOP_FUNC_MUL, NOC, 0u, A.line, A.line, Q.line, 0u, n, nt * hc, L, L, L}, deps{ld}, pf);   // k q (in place over k)
        for (uint32_t i = 0; i < nt; ++i) pred(RED_KIND_SUM, RED_POST_NONE, S.line + i, A.line + i * hl, n, hc, L, deps{}, pf);
        pvop({VOP_FUNC_MULC, SR, S_SCALE, S.line, S.line, 0u, 0u, hc, nt, 1u, 1u, 0u}, deps{}, pf);   // s = SCALE sum
        for (uint32_t i = 0; i < nt; ++i)
            for (uint32_t r = 0; r < hc; ++r) {
                const uint32_t as = (S.line + i) * 16u + r, ag = (G.line + i) * 16u + r;
                psop(SOP_SUB_LDS, S_T0, 0u, 0u, 0u, as, pf);                      // t0 = s
                psop(SOP_SUB_MULI, S_T1, S_T0, 0u, F32_NEG1, 0u, pf);             // t1 = -s
                psop(SOP_SUB_MAX, S_T1, S_T0, S_T1, 0u, 0u, pf);                  // t1 = |s|
                psop(SOP_SUB_MAX, S_T1, S_T1, S_CLAMP, 0u, 0u, pf);               // max(|s|, clamp)
                psop(SOP_SUB_SQRT, S_T1, S_T1, 0u, 0u, 0u, pf);                   // t1 = mag
                psop(SOP_SUB_MULI, S_T2, S_T0, 0u, F32_BIG, 0u, pf);              // sign: s 2^127 (at least 2 in magnitude for a normal s), clamped to [-1, 1]
                psop(SOP_SUB_MAX, S_T2, S_T2, S_NEG1, 0u, 0u, pf);
                psop(SOP_SUB_MIN, S_T2, S_T2, S_POS1, 0u, 0u, pf);
                psop(SOP_SUB_MUL, S_T1, S_T2, S_T1, 0u, 0u, pf);                  // sgn(s) mag
                psop(SOP_SUB_STS, 0u, S_T1, 0u, 0u, ag, pf);
            }
        ticket vt = pvop({VOP_FUNC_SIGMOID, NOC, 0u, G.line, G.line, 0u, 0u, hc, nt, 1u, 1u, 0u}, deps{}, pf);
        for (uint32_t i = S_T0; i <= S_T2; ++i) kf::sreg_clobber(ctx, i);
        if (gate_only) {
            last = store_rows(G, dst, w[pg::DST_STRIDE], 1u, t0, nt, deps{vt}, pf);
        } else {
            for (uint32_t i = 0; i < nt; ++i)
                vt = pvop({VOP_FUNC_MULC, VEC, 0u, Q.line + i * hl, V.line + i * L, 0u, G.line + i, n, hc, L, 0u, 0u}, deps{}, pf);   // value gate_r over q
            last = store_rows(Q, dst, w[pg::DST_STRIDE], hl, t0, nt, deps{vt}, pf);
        }
        ring.release(A, last);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------
// HC_MIX
// ---------------------------------------------------------------------------------------------
namespace hm = opl::hcmix;

[[gnu::noinline, gnu::cold]] ticket hc_mix_run(const uint32_t * w, const kind_plan & kp, deps d, kind_ctx & ctx) {
    const uint32_t pf = ctx.push_flags;
    const dram dst = from_handle(w[hm::DST]), xh = from_handle(w[hm::X]), gh = from_handle(w[hm::GATE]), nh = from_handle(w[hm::W_NORM]),
               ih = from_handle(w[hm::INJ]);
    const uint32_t n = w[hm::N_EMBD], hc = w[hm::HC], T = w[hm::T], L = kp.row_lines, tt = kp.tile_rows, hl = hc * L;
    const bool head = (w[hm::FLAGS] & hm::FLAG_HEAD) != 0u, pre_only = (w[hm::FLAGS] & hm::FLAG_PRE_ONLY) != 0u;
    const uint32_t n_lo = w[hm::N_LO], n_down = w[hm::N_DOWN], K = hl * 16u;
    const wref wd{w[hm::W_DOWN], uint8_t(w[hm::FMT_DOWN])}, wu{w[hm::W_UP], uint8_t(w[hm::FMT_UP])};
    plan::hc_mix_layout q{};
    plan::hc_mix_layout_of(w, tt, &q);
    if (!pre_only) {
        ek::sreg_set(true, ctx, S_INVN, w[hm::INV_N], pf);
        ek::sreg_set(true, ctx, S_EPS, w[hm::EPS], pf);
        ek::sreg_set(true, ctx, S_DOWN, w[hm::S_DOWN], pf);
    }
    ek::sreg_set(true, ctx, S_PRE, w[hm::S_PRE], pf);
    if (!head) ek::sreg_set(true, ctx, S_ZERO, 0u, pf);
    spm_ring & ring = *ctx.ring;
    ticket last{};
    for (uint32_t t0 = 0; t0 < T; t0 += tt) {
        const uint32_t nt = min_u(tt, T - t0);
        // The block of this tile's tokens: the layout of a tile of tt tokens (the per-token strides are the same for every nt <= tt).
        deps rd{};
        const spm B = alloc_g(ring, q.shared + tt * q.lpt, &rd);
        if (!valid(B)) return ctx.fail(opl::RET_SCRATCH);
        const uint32_t xn = B.line + q.xn, gate = B.line + q.gate, out = B.line + q.out;
        ticket vt{};
        if (pre_only) {
            load_rows(spm{xn}, xh, w[hm::X_STRIDE], hl, t0, nt, first_of(t0 == 0u, d, rd), pf);
            const ticket ld = load_rows(spm{gate}, gh, w[hm::GATE_STRIDE], hl, t0, nt, deps{}, pf);
            vt = pvop({VOP_FUNC_SIGMOID, NOC, 0u, gate, gate, 0u, 0u, n, nt * hc, L, L, 0u}, deps{ld}, pf);
        } else {
            const uint32_t wn = B.line + q.w, v = B.line + q.v, qa1 = B.line + q.qa1, y = B.line + q.y, qa2 = B.line + q.qa2;
            const ticket lx = load_rows(spm{xn}, xh, w[hm::X_STRIDE], hl, t0, nt, first_of(t0 == 0u, d, rd), pf);
            const ticket ld = pld(spm{wn}, nh, hl, deps{}, pf);
            for (uint32_t i = 0; i < nt; ++i) {                    // the grouped RMS norm: RED.SUMSQ (on x), then VOP.MULCB in place (on w)
                pred(RED_KIND_SUMSQ, RED_POST_RMS, v + i, xn + i * hl, n, hc, L, i == 0u ? deps{lx} : deps{}, pf);
                vt = pvop({VOP_FUNC_MULCB, VEC, 0u, xn + i * hl, xn + i * hl, wn, v + i, n, hc, L, L, L}, i == 0u ? deps{ld} : deps{}, pf);
            }
            const ticket q1 = push_g(QACT(qa_for(wd), spm{qa1}, spm{xn}, K, nt, hl), deps{vt}, pf);
            const ticket m1 = push_g(MVM(spm{y}, spm{qa1}, wd, n_down, K, nt, q.y_lines), deps{q1}, pf);
            vt = pvop({VOP_FUNC_MULC, SR, S_DOWN, y, y, 0u, 0u, n_down, nt, q.y_lines, q.y_lines, 0u}, deps{m1}, pf);
            // SILU over the lo words of every row: its extent (the rows of one VOP, y_lines apart) covers the inject lines between them, so
            // the inject stores come after it (they depend on it; the lines themselves are not changed).
            vt = pvop({VOP_FUNC_SILU, NOC, 0u, y, y, 0u, 0u, n_lo, nt, q.y_lines, q.y_lines, 0u}, deps{}, pf);
            if (!head) {                                           // the inject words: line N_LO / 16 of each y row
                for (uint32_t i = 0; i < nt; ++i)
                    pst(spm{y + i * q.y_lines + (n_lo >> 4)}, ih + (t0 + i) * w[hm::INJ_STRIDE], 1u, i == 0u ? deps{vt} : deps{}, pf);
            }
            const ticket q2 = push_g(QACT(qa_for(wu), spm{qa2}, spm{y}, n_lo, nt, q.y_lines), deps{vt}, pf);
            const ticket m2 = push_g(MVM(spm{gate}, spm{qa2}, wu, hl * 16u, n_lo, nt, hl), deps{q2}, pf);
            vt = pvop({VOP_FUNC_SIGMOID, NOC, 0u, gate, gate, 0u, 0u, n, nt * hc, L, L, 0u}, deps{m2}, pf);
        }
        vt = pvop({VOP_FUNC_MUL, NOC, 0u, gate, xn, gate, 0u, n, nt * hc, L, L, L}, deps{}, pf);   // p = xn sigmoid(gate), over the gate
        // The sum over the streams, one VOP per stream over the tile's tokens (a / b rows hl lines apart, the sum L lines apart).
        uint32_t s = 1u;
        if (!head) {
            vt = pvop({VOP_FUNC_ADDC, SR, S_ZERO, out, gate, 0u, 0u, n, nt, L, hl, 0u}, deps{}, pf);   // FA(p0, +0): the order of ggml-cpu's hc_pre
        } else if (hc == 2u) {
            vt = pvop({VOP_FUNC_ADDMULC, SR, S_PRE, out, gate, gate + L, 0u, n, nt, L, hl, hl}, deps{}, pf);   // FM(FA(p0, p1), s)
            s = 2u;
        } else {
            vt = pvop({VOP_FUNC_ADD, NOC, 0u, out, gate, gate + L, 0u, n, nt, L, hl, hl}, deps{}, pf);   // FA(p0, p1)
            s = 2u;
        }
        for (; s < hc; ++s) {
            const bool fin = s == hc - 1u;
            vt = pvop({fin ? VOP_FUNC_ADDMULC : VOP_FUNC_ADD, fin ? SR : NOC, fin ? S_PRE : 0u, out, out, gate + s * L, 0u, n, nt, L, L, hl},
                      deps{}, pf);
        }
        last = store_rows(spm{out}, dst, w[hm::DST_STRIDE], L, t0, nt, deps{vt}, pf);
        ring.release(B, last);
    }
    return last;
}

}  // namespace

ticket kind_hc_post(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    uint32_t w[opl::hcpost::NARGS];
    for (uint32_t i = 0; i < opl::hcpost::NARGS; ++i) w[i] = a[i];
    if (kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    kind_plan kp{};
    if (!plan_hc_post(w, n_args, ctx.pl, &kp)) return ctx.fail(kp.status);
    return hc_post_run(w, kp, d, ctx);
}

ticket kind_ple_gate(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    uint32_t w[opl::plegate::NARGS];
    for (uint32_t i = 0; i < opl::plegate::NARGS; ++i) w[i] = a[i];
    if (kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    kind_plan kp{};
    if (!plan_ple_gate(w, n_args, ctx.pl, &kp)) return ctx.fail(kp.status);
    return ple_gate_run(w, kp, d, ctx);
}

ticket kind_hc_mix(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    uint32_t w[opl::hcmix::NARGS];
    for (uint32_t i = 0; i < opl::hcmix::NARGS; ++i) w[i] = a[i];
    if (kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    kind_plan kp{};
    if (!plan_hc_mix(w, n_args, ctx.pl, &kp)) return ctx.fail(kp.status);
    return hc_mix_run(w, kp, d, ctx);
}

}  // namespace tsr
