// k_moe.cpp — the MoE kinds of the graph executor: MOE_ROUTE (0x1E) and MUL_MAT_ID (0x1F)
// (docs/design/06-software-verification.md "SW" §7.2, §7.5, SW-60 to SW-65; docs/spec.md §13; handler
// interface tsr/exec.hpp, planners tsr/plan_moe.hpp).
//
// Both kinds read data the device computed, with the RISC-V, so each handler joins inside the op
// stream: the one place a kind waits (exec.hpp says kinds never join; the router's top-k is the reason,
// spec §13 `join(issue(TOPK(...)))`). The wait is on the handler's own tile ops, which the units run
// while the RISC-V waits, and every record before it is already pushed; what stops is only the issue of
// the records after it.
//
// MOE_ROUTE, per tile of tr = min(T, 64) tokens (tsr/plan_moe.hpp has the ring block):
//   1. LD the logits rows (n_expert f32 each) into P;
//   2. the softmax on the VU, as tsr_ref_moe_route composes it: RED.MAX -> V, VOP.EXPSUBC (c = V) in
//      place, RED.SUM with post RCP -> V, VOP.MULC (c = V) in place: P holds the probabilities;
//   3. join the last VOP; the RISC-V selects, per token, the k largest probabilities by integer
//      compares on the bits (the VU TOPK's order: the DAZ'd value under the total order, NaN above
//      everything, ties by the smaller index; the TOPK RTL stays disabled) and writes the selected
//      values to the line SEL_i (words 0 .. k-1) and the expert numbers to the line IDL_i (words
//      k .. 15 are 0);
//   4. RED.SUM with post RCP over the k selected values (rows = tr, one line per row) -> V,
//      VOP.MULC (c = V) in place: SEL_i holds the weights;
//   5. join the last VOP; with tr > 1 the RISC-V packs the weights, k words per token, into PK (the
//      tensor the graph reads is packed, [k, T] f32); ST the ids lines (IDS + token * IDS_STRIDE lines,
//      one ST per token unless the rows are dense) and the weights.
// The numerics are tsr_ref_moe_route's: sw/ctrl/ref/moe_ref.cpp composes the same references.
//
// MUL_MAT_ID: a (token, slot) pair is one MUL_MAT row of the MUL_MAT sequence of SW §7.4 (LD x, QACT, MVM, ST)
// against the weights of expert ids[token][slot], i.e. W_OFF + id * EXP_STRIDE (a 64-bit sum; an id outside
// [0, N_EXPERT) gets W_OFF 0xFFFF_FFFF, so the MVM fails with DRAM_RANGE and the launch ends with
// TILE_ERR on this op), optionally followed by VOP.MULC with s14 = SCALE[id] on the y rows (one f32
// multiply, ggml's `res * s`). The ids come from DRAM: the handler LDs a chunk of them (and the scale
// table) into the one-tile block, joins, and reads them with the RISC-V; the pushes of a pair follow its ids.
// Two paths, the planner (tsr/plan_moe.hpp mmid_geometry, mmid_grouping) names the one a record takes:
//   T = 1 (a decode token) and the per-token path: one ring block per token, [x | QA | y_0 .. y_(k-1)] (the
//     x row and the QA image are shared by the k slots when X_SLOT_STRIDE is 0), one MVM of one row per slot,
//     pushed so that the LD, QACT and MVM of slot j + 1 are queued before the ST of slot j (MUL_MAT's double
//     buffering: the DMA queue is in order, an ST that waits for its MVM must not hold back the next LD),
//     the next token's block allocated while this one's STs are pending (the ring's release tickets order
//     its reuse). The returned ticket is the last ST. Taken when T = 1 (the planner's grouping is not evaluated for it: the
//     decode token pays one compare of T per record) or when the planner finds no tile of two rows or no room for the
//     pending table in the one-tile block (mmid_grouped's head block).
//   grouped (T > 1): the pairs of one expert run as one MVM of up to `group` rows, so the weights of an expert
//     are read once per tile and not once per pair (SW-62, SW-66). See mmid_grouped.
// The outputs do not depend on the path: the dot product, the QACT and the scale of a row do not depend on the
// other rows of a tile or on the number of weight streams.
// FOLD (SW-136, T = 1): the record also multiplies the slots by the router's weights and sums them in slot order, one ST of the sum.
// The ids of a single-token record are kept (g_ids_e, SW-137) and reused by the next record of the launch that reads the same ids,
// until a MOE_ROUTE record of the launch writes them again.
#include "k_mulmat.hpp"
#include "tsr/plan_moe.hpp"

// The op list kinds this source handles (SW §6.9: .tsr_kinds entries at tsr/opl.hpp kind_rev).
TSR_KIND(MOE_ROUTE);
TSR_KIND(MUL_MAT_ID);

namespace tsr {

namespace {

namespace mr = opl::moer;
namespace mi = opl::mmid;

constexpr uint32_t S_SCALE = 14u;   // the s register of the per-expert scale
constexpr uint32_t S_WEIGHT = 12u;  // FOLD: the s register of the slot's router weight
uint32_t g_ids_e[mi::MAX_USED];     // SW-137: the expert numbers that kind_ctx::ids_n counts and the handle of their tensor (valid only while
uint32_t g_ids_h;                   // the launch's ids_n is not 0: a launch starts with 0, MOE_ROUTE sets 0)

// ---------------------------------------------------------------------------------------------
// The selection (integer only, SW-63). Same order as tsr_ref_topk (VU §6.8): x^ = DAZ(x) with every
// NaN as 0x7FC00000; larger x^ first under the total order (NaN above everything); a tie goes to the
// smaller index.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t CANON_NAN = 0x7FC00000u;

constexpr uint32_t sel_value(uint32_t b) {
    const uint32_t e = b & 0x7F800000u;
    if (e == 0x7F800000u) return (b & 0x007FFFFFu) != 0u ? CANON_NAN : b;
    return e == 0u ? (b & 0x80000000u) : b;
}
// Order key of a selection value: the VU's key (sign ? ~bits : bits | 2^31) for numbers, the maximum for a NaN.
constexpr uint32_t sel_key(uint32_t v) {
    if (v == CANON_NAN) return 0xFFFFFFFFu;
    return (v & 0x80000000u) != 0u ? ~v : (v | 0x80000000u);
}

// Inserts (key, index i) into the descending keys sk[0 .. k) (the last of them is dropped when the table is full:
// `cnt` is the number of entries before the call, and the table holds at most k). A key goes behind equal keys, so a
// tie keeps the smaller index in front. Returns the new number of entries.
[[gnu::noinline]] uint32_t topk_insert(uint32_t * sk, uint32_t * si, uint32_t cnt, uint32_t k, uint32_t key, uint32_t i) {
    uint32_t pos = cnt < k ? cnt++ : k - 1u;
    while (pos > 0u && key > sk[pos - 1u]) {
        sk[pos] = sk[pos - 1u];
        si[pos] = si[pos - 1u];
        --pos;
    }
    sk[pos] = key;
    si[pos] = i;
    return cnt;
}

// The word b at index idx against the full table (k entries) whose k-th key is kmin: enters when its key is above kmin,
// behind equal keys. Returns the k-th key after it. A positive finite normal number (the softmax's words) has the key
// bits | 2^31; every other word goes through sel_value and sel_key.
[[gnu::noinline]] uint32_t topk_take(uint32_t * sk, uint32_t * si, uint32_t k, uint32_t b, uint32_t idx, uint32_t kmin) {
    const uint32_t key = b - 0x00800000u < 0x7F000000u ? (b | 0x80000000u) : sel_key(sel_value(b));
    if (key <= kmin) return kmin;
    uint32_t pos = k - 1u;
    while (pos > 0u && key > sk[pos - 1u]) {
        sk[pos] = sk[pos - 1u];
        si[pos] = si[pos - 1u];
        --pos;
    }
    sk[pos] = key;
    si[pos] = idx;
    return sk[k - 1u];
}

// The k largest of the n words at p (SPM, k <= 16): ids[j] and the values x^ in selection order.
//
// The scan has three stages, and every one of them gives the table the original insertion scan gave (SW-63):
//   1. the first k words fill the table;
//   2. while the k-th key is below 2^31 (a negative number is among the k largest, which a softmax never gives) the
//      scan is the plain one: a word whose key is not above the k-th key is skipped;
//   3. otherwise the k-th key kmin is a number's key (bit 31 set), and a word whose raw bits are not above
//      thr = kmin - 2^31 has a key that is not above kmin: a positive finite or zero word (key = bits | 2^31), a
//      subnormal (key 2^31), and for kmin = the NaN key (thr = 0x7FFFFFFF) every positive NaN too. A word of bit 31
//      set is above thr. So one unsigned compare of the raw bits rejects the word, and only a word above thr computes
//      its key, which can still be rejected (a negative word, a subnormal, a negative NaN under kmin = the NaN key).
// A word enters only with a key above kmin and goes behind equal keys, and kmin only grows: so the table, and the
// order of equal keys by index, is the original scan's. The values are read again from the words at the end.
[[gnu::noinline]] void select_topk(const volatile uint32_t * p, uint32_t n, uint32_t k, uint32_t * ids, uint32_t * vals) {
    uint32_t sk[mr::MAX_USED], si[mr::MAX_USED];
    uint32_t cnt = 0u, i = 0u;
    for (; i < n && cnt < k; ++i) cnt = topk_insert(sk, si, cnt, k, sel_key(sel_value(p[i])), i);
    uint32_t kmin = sk[k - 1u];
    for (; i < n && kmin < 0x80000000u; ++i) {
        const uint32_t key = sel_key(sel_value(p[i]));
        if (key <= kmin) continue;
        topk_insert(sk, si, cnt, k, key, i);
        kmin = sk[k - 1u];
    }
    uint32_t thr = kmin - 0x80000000u;
    // one word of the fast scan: a raw compare, the key only above the threshold (the table is full)
#define TSR_TOPK_STEP(j)                                                       \
    {                                                                          \
        const uint32_t b = p[i + (j)];                                         \
        if (b > thr) {                                                         \
            kmin = topk_take(sk, si, k, b, i + (j), kmin);                     \
            thr = kmin - 0x80000000u;                                          \
        }                                                                      \
    }
    for (; i + 4u <= n; i += 4u) {
        TSR_TOPK_STEP(0)
        TSR_TOPK_STEP(1)
        TSR_TOPK_STEP(2)
        TSR_TOPK_STEP(3)
    }
    for (; i < n; ++i) TSR_TOPK_STEP(0)
#undef TSR_TOPK_STEP
    for (uint32_t j = 0; j < k; ++j) {
        ids[j] = si[j];
        vals[j] = sel_value(p[si[j]]);
    }
}

TSR_HOT op red_op(uint32_t kind, uint32_t post, spm d, spm a, uint32_t m, uint32_t rows, uint32_t a_stride) {
    red_f f{};
    f.kind = kind;
    f.post = post;
    f.d = d.line;
    f.a = a.line;
    f.m = m;
    f.rows = rows;
    f.a_stride = a_stride;
    return RED(f);
}
// d = func(a, c) per row, c_r = word r of the vector at line c (cmode 2); in place when d = a.
TSR_HOT op vop_vec(uint32_t func, spm d, spm a, spm c, uint32_t m, uint32_t rows, uint32_t stride) {
    vop_f f{};
    f.cmode = 2u;
    f.func = func;
    f.d = d.line;
    f.a = a.line;
    f.c = c.line;
    f.m = m;
    f.rows = rows;
    f.d_stride = stride;
    f.a_stride = stride;
    return VOP(f);
}

// ---------------------------------------------------------------------------------------------
// MOE_ROUTE
// ---------------------------------------------------------------------------------------------
[[gnu::noinline, gnu::cold]] ticket route_general(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d,
                                                  kind_ctx & ctx) {
    uint32_t w[mr::NARGS];
    for (uint32_t i = 0; i < mr::NARGS; ++i) w[i] = a[i];
    if (kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    kind_plan kp{};
    if (!plan_moe_route(w, n_args, ctx.pl, &kp)) return ctx.fail(kp.status);
    const uint32_t n = w[mr::N_EXPERT], k = w[mr::N_USED], T = w[mr::T], lstride = w[mr::LOGITS_STRIDE],
                   istride = w[mr::IDS_STRIDE];
    const plan::route_geom g = plan::route_geometry(n, k, T);
    const dram logits = from_handle(w[mr::LOGITS]), ids_out = from_handle(w[mr::IDS]), w_out = from_handle(w[mr::W]);
    const uint32_t pf = ctx.push_flags;
    spm_ring & ring = *ctx.ring;
    ticket last{};
    bool first = true;
    ctx.ids_n = 0u;                                        // the ids tensor gets new numbers (SW-137)
    for (uint32_t t0 = 0; t0 < T; t0 += mr::TILE_TOKENS) {
        const uint32_t tr = T - t0 < mr::TILE_TOKENS ? T - t0 : mr::TILE_TOKENS;
        const uint32_t pk_lines = plan::vu_lines(tr * k);
        deps rd;
        const uint32_t vl = plan::vu_lines(tr);
        const spm blk = kf::alloc_g(ring, tr * g.ln + vl + 2u * tr + (tr > 1u ? pk_lines : 0u), &rd);
        if (!valid(blk)) return ctx.fail(opl::RET_SCRATCH);
        const spm P = blk, V = P + tr * g.ln, SEL = V + vl, IDL = SEL + tr, PK = tr > 1u ? IDL + tr : SEL;
        // 1-2: the logits and the softmax
        const deps f = first ? mmk::first_deps(d, rd) : kf::drop_dma(rd);
        first = false;
        const ticket ld = kf::load_rows(kf::chk_t{}, P, logits, lstride, g.ln, t0, tr, f, pf);
        kf::push_g(red_op(RED_KIND_MAX, RED_POST_NONE, V, P, n, tr, g.ln), deps{ld}, pf);
        kf::push_g(vop_vec(VOP_FUNC_EXPSUBC, P, P, V, n, tr, g.ln), deps{}, pf);
        kf::push_g(red_op(RED_KIND_SUM, RED_POST_RCP, V, P, n, tr, g.ln), deps{}, pf);
        const ticket sm = kf::push_g(vop_vec(VOP_FUNC_MULC, P, P, V, n, tr, g.ln), deps{}, pf);
        join(sm);
        // 3: the selection
        uint32_t ids[mr::MAX_USED], vals[mr::MAX_USED];
        for (uint32_t i = 0; i < tr; ++i) {
            select_topk(spm_lb_ptr<uint32_t>(P + i * g.ln), n, k, ids, vals);
            volatile uint32_t * sel = spm_ptr<uint32_t>(SEL + i);
            volatile uint32_t * idl = spm_ptr<uint32_t>(IDL + i);
            for (uint32_t j = 0; j < k; ++j) {
                sel[j] = vals[j];
                idl[j] = ids[j];
            }
            for (uint32_t j = k; j < 16u; ++j) idl[j] = 0u;
        }
        // 4: the weights
        kf::push_g(red_op(RED_KIND_SUM, RED_POST_RCP, V, SEL, k, tr, 1u), deps{}, pf);
        const ticket rn = kf::push_g(vop_vec(VOP_FUNC_MULC, SEL, SEL, V, k, tr, 1u), deps{}, pf);
        join(rn);
        // 5: pack and store
        if (tr > 1u) {
            volatile uint32_t * pk = spm_ptr<uint32_t>(PK);
            for (uint32_t i = 0; i < tr; ++i) {
                const volatile uint32_t * s = spm_lb_ptr<uint32_t>(SEL + i);
                uint32_t v[mr::MAX_USED];
                for (uint32_t j = 0; j < k; ++j) v[j] = s[j];
                for (uint32_t j = 0; j < k; ++j) pk[i * k + j] = v[j];
            }
            for (uint32_t x = tr * k; x < 16u * pk_lines; ++x) pk[x] = 0u;
        }
        if (istride == 1u || tr == 1u) {
            kf::push_g(ST(IDL, ids_out + t0 * istride, tr == 1u ? 1u : tr), deps{}, pf);
        } else {
            for (uint32_t i = 0; i < tr; ++i) kf::push_g(ST(IDL + i, ids_out + (t0 + i) * istride, 1u), deps{}, pf);
        }
        last = kf::push_g(ST(PK, w_out + ((t0 * k) >> 4), tr > 1u ? pk_lines : 1u), deps{rn}, pf);
        ring.release(blk, last);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------
// MUL_MAT_ID
// ---------------------------------------------------------------------------------------------
struct mmid_op {
    dram dst, x, ids, scale;
    dram wts;                          // FOLD: the router's weights (k packed f32 of the token)
    uint32_t dst_stride, x_slot_stride, x_tok_stride, ids_stride, w_off, exp_stride, fmt, N, K, T, nu, ne;
    bool shared, has_scale, fold, lazy;
    spm wspm, tbl;                     // the weights line and the scale table (FOLD, a scale table)
    ticket ldx;                        // lazy: the LD behind which both are in the SPM (joined after the first MVMs are pushed)
    plan::mmid_geom g;
    uint32_t pf;
};

// The weights base of expert e (beats): W_OFF + e * EXP_STRIDE, or 0xFFFF_FFFF (the MVM fails with
// DRAM_RANGE) for an id outside the tensor.
TSR_HOT uint32_t expert_off(const mmid_op & m, uint32_t e) {
    const uint64_t o = uint64_t(m.w_off) + uint64_t(e) * m.exp_stride;
    return e < m.ne && o < 0xFFFF'FFFFull ? uint32_t(o) : 0xFFFF'FFFFu;
}

// The scale of one y row after its MVM: SOP.MOVI of the expert's scale and VOP.MULC on the row. Returns the VOP.
[[gnu::noinline]] ticket mmid_scale_row(const mmid_op & m, kind_ctx & ctx, spm y, ticket mv, uint32_t scale_bits) {
    kf::sreg_movi(kf::chk_t{}, ctx, S_SCALE, scale_bits, m.pf);
    vop_f f{};
    f.cmode = 1u;
    f.func = VOP_FUNC_MULC;
    f.si = S_SCALE;
    f.d = y.line;
    f.a = y.line;
    f.m = m.N;
    f.rows = 1u;
    return kf::push_g(VOP(f), deps{mv}, m.pf);
}

// The pushes of one (token, slot) after its MVM: the scale and the ST. Returns the ST.
ticket mmid_finish(const mmid_op & m, kind_ctx & ctx, spm y, uint32_t row, ticket mv, uint32_t scale_bits) {
    ticket t = mv;
    if (m.has_scale) t = mmid_scale_row(m, ctx, y, mv, scale_bits);
    return kf::push_g(ST(y, m.dst + row * m.dst_stride, m.g.tl.y_lines), deps{t}, m.pf);
}

// FOLD (SW-136): the slot's result into the token's sum. After the MVM and the scale of slot j, y_j = FM(y_j, w_j) and the
// sum s = FA(FM(y_j, w_j), s) is formed in place in y_0 (VOP.MULCADD, s the b operand; FA is commutative, so this is the
// slot-order sum ((e_0 + e_1) + e_2) ... of build_moe_ffn's ADD chain), under the MVM of the next slot. Slot 0 only
// multiplies (VOP.MULC). wbits: the weight of the slot (bits). Returns the last VOP.
[[gnu::noinline]] ticket mmid_fold_slot(const mmid_op & m, kind_ctx & ctx, spm y0, uint32_t j, ticket mv, uint32_t scale_bits, uint32_t wbits) {
    ticket t = mv;
    const spm y = y0 + j * m.g.tl.y_lines;
    if (m.has_scale) t = mmid_scale_row(m, ctx, y, mv, scale_bits);
    kf::sreg_movi(kf::chk_t{}, ctx, S_WEIGHT, wbits, m.pf);
    vop_f f{};
    f.cmode = 1u;
    f.si = S_WEIGHT;
    f.m = m.N;
    f.rows = 1u;
    f.d = y0.line;
    f.func = j == 0u ? VOP_FUNC_MULC : VOP_FUNC_MULCADD;
    f.a = y.line;                                       // slot 0: y_0 in place
    f.b = j == 0u ? 0u : y0.line;
    return kf::push_g(VOP(f), deps{t}, m.pf);
}

// The scale bits and the router weights of the slots, from the SPM (the table and the weights line are there).
[[gnu::noinline]] void mmid_read_words(const mmid_op & m, const uint32_t * e, uint32_t * sb, uint32_t * wb) {
    for (uint32_t j = 0; j < m.nu; ++j) sb[j] = 0u;
    if (m.fold) {
        const volatile uint32_t * wp = spm_lb_ptr<uint32_t>(m.wspm);
        for (uint32_t j = 0; j < m.nu; ++j) wb[j] = wp[j];
    }
    if (m.has_scale) {
        const volatile uint32_t * tp = spm_lb_ptr<uint32_t>(m.tbl);
        for (uint32_t j = 0; j < m.nu; ++j) sb[j] = e[j] < m.ne ? tp[e[j]] : 0u;
    }
}

// One token's pipeline (header comment); e[j] / sb[j]: the slots' expert numbers and scale bits.
ticket mmid_token(const mmid_op & m, kind_ctx & ctx, uint32_t t, const uint32_t * e, uint32_t * sb, uint32_t * wb,
                  deps first_in, bool * ok) {
    spm_ring & ring = *ctx.ring;
    const plan::mm_tiling & tl = m.g.tl;
    deps rd;
    const spm blk = kf::alloc_g(ring, m.g.tok_lines, &rd);
    if (!valid(blk)) {
        *ok = false;
        return ticket{};
    }
    const uint32_t xs = m.g.xs;
    const spm X = blk, Q = X + xs * tl.x_lines, Y = Q + xs * tl.qa_lines;
    const dram xsrc = m.x + t * m.x_tok_stride;
    const qa kind = qa_for_fmt(m.fmt);
    const deps f = mmk::first_deps(first_in, rd);
    ticket mv[mr::MAX_USED], ld{}, qt{}, last{};
    auto front = [&](uint32_t j, deps fd) {              // LD, QACT, MVM of slot j
        const uint32_t xi = m.shared ? 0u : j;
        if (!m.shared || j == 0u) {
            ld = kf::push_g(LD(X + xi * tl.x_lines, xsrc + j * m.x_slot_stride, tl.x_lines), fd, m.pf);
            qt = kf::push_g(QACT(kind, Q + xi * tl.qa_lines, X + xi * tl.x_lines, m.K, 1u, tl.x_lines), deps{ld}, m.pf);
        }
        mv[j] = kf::push_g(MVM(Y + j * tl.y_lines, Q + xi * tl.qa_lines, wref{expert_off(m, e[j]), uint8_t(m.fmt)}, m.N,
                               m.K, 1u, tl.y_lines, false), deps{qt}, m.pf);
    };
    front(0u, f);
    ticket vt{};
    for (uint32_t j = 0; j < m.nu; ++j) {
        if (j + 1u < m.nu) front(j + 1u, deps{});
        if (j == 0u && m.lazy) {                           // the ids came from the launch's cache: the first MVMs are queued, now the weights / scales
            join(m.ldx);
            mmid_read_words(m, e, sb, wb);
        }
        if (m.fold) vt = mmid_fold_slot(m, ctx, Y, j, mv[j], sb[j], wb[j]);
        else last = mmid_finish(m, ctx, Y + j * tl.y_lines, t * m.nu + j, mv[j], sb[j]);
    }
    if (m.fold) last = kf::push_g(ST(Y, m.dst, tl.y_lines), deps{vt}, m.pf);   // FOLD: one ST of the sum, after the last slot
    ring.release(blk, last);
    return last;
}

// The ids chunk that starts at token c0 (the grouped path; mmid_general's loop spells out the same arithmetic, which the
// decode token's record must not pay a call for): the first row's byte offset in the chunk's first line, the lines
// to LD (ID_CHUNK_LINES at most) and the tokens whose ids rows lie in them.
struct id_chunk {
    uint64_t b0;
    uint32_t off0, lines, tc;
};
id_chunk ids_chunk(const mmid_op & m, uint32_t c0) {
    id_chunk c;
    c.b0 = uint64_t(c0) * m.ids_stride;
    c.off0 = uint32_t(c.b0 & 63u);
    const uint32_t room = plan::ID_CHUNK_LINES * 64u - c.off0 - 4u * m.nu;
    c.tc = 1u + room / (m.ids_stride != 0u ? m.ids_stride : 1u);
    if (c.tc > m.T - c0) c.tc = m.T - c0;
    c.lines = (c.off0 + (c.tc - 1u) * m.ids_stride + 4u * m.nu + 63u) >> 6;
    return c;
}

// ---------------------------------------------------------------------------------------------
// The grouped path (SW-62, SW-66)
//
// The pairs (t, j) of a record are visited in order, token by token and slot by slot, with e = ids[t][j]. The
// handler keeps for each expert e < ng = min(N_EXPERT, GROUP_MAX_EXPERTS) the pairs that wait for a full tile:
// cnt[e] of them (a byte array on the stack, zeroed at the start), as the words (t << 4) | j of the expert's
// slot of the pending table in the head block (the RISC-V writes an entry with one bridge store, reads a slot
// through the line buffer; cnt says which entries are valid, so the table needs no initialization). A pair
//   - of an expert beyond ng (or a bad id) runs as a tile of this one pair at once;
//   - of an expert with fewer than group - 1 pending pairs is stored;
//   - else runs in one tile with the group - 1 pending pairs of its expert, in arrival order, and cnt[e] = 0.
// After the last token the experts in order run the pairs that are left, one tile each. So every expert runs in
// full tiles except one partial tile at the end of the record, whatever the ids chunk size: the chunk only sets
// how often the handler joins.
//
// A tile of m rows of expert e is one ring block [x_0 .. x_(m-1) | QA_0 .. QA_(m-1) | y_0 .. y_(m-1)]:
//   front: m LDs (row i from X + t_i X_TOK_STRIDE + j_i X_SLOT_STRIDE; with a shared x row each pair still
//     loads its token's row: the LD and the QACT run while the previous tile's MVM streams), one QACT of m
//     rows, one MVM of m rows against the weights of e;
//   back: with a scale table the SOP.MOVI of s14 and one VOP.MULC over the m rows (one per row when the rows
//     are further apart than a VU stride reaches), then m STs, row i to DST + (t_i N_USED + j_i) DST_STRIDE.
// Push order as mulmat_tiles: front of tile 0; for every further tile its front, then the back of the one
// before; the back of the last at the end. So the DMA queue sees the LDs of tile i + 1 before the STs of tile
// i, which run while the MVM of tile i streams its weights. The handler holds one tile whose back is not
// pushed yet; when the ring has no room for the next block beside it, the back of the held tile goes first.
// A chunk boundary (the LD of the next ids chunk, the join) happens with a held tile: its MVM is queued and
// runs during the join.
//
// No deadlock at the queue depths of the device (DMA 8, QACT 4, MVM 4, VU 16): every op carries deps on ops
// pushed before it (an LD only the ring's DMA tickets, which the queue order implies; a QACT its last LD; an
// MVM its QACT; the VOP its MVM; the first ST its VOP or MVM; the rest of the STs none), so the first unfinished
// op in push order is at the head of its queue with its deps done; a push that waits for a credit waits for
// ops that are all in front of the one it will push, never for one pushed after it.
//
// The pending table needs no dep: only the RISC-V touches its lines. It first writes them after join(LD of the
// first ids chunk), which the DMA queue orders after every DMA op of the records before (a DMA-bracketed
// tile's last access to the one-tile block, exec.hpp), and no tile op of this record reads or writes them.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t GROUP_ROWS_MAX = T_MAX_ARCH;

struct gtile {
    spm blk;
    ticket mv;
    uint32_t e, m, sb;                // the expert, the rows, the scale bits of the expert
    uint32_t pr[GROUP_ROWS_MAX];      // the pairs: (token << 4) | slot
};
struct gsink {
    gtile a, b;
    gtile * held;                     // the tile whose back is not pushed (nullptr: none)
    gtile * nt;                       // where the next tile is built
    ticket last;                      // the last ST pushed
};

// The LDs, QACT and MVM of the tile; rd: its block's ring deps.
void grp_front(const mmid_op & m, gtile & g, deps rd) {
    const plan::mm_tiling & tl = m.g.tl;
    const spm X = g.blk, Q = X + g.m * tl.x_lines;
    ticket ld{};
    for (uint32_t i = 0; i < g.m; ++i) {
        const uint32_t t = g.pr[i] >> 4, j = g.pr[i] & 15u;
        ld = kf::push_g(LD(X + i * tl.x_lines, m.x + t * m.x_tok_stride + j * m.x_slot_stride, tl.x_lines),
                        i == 0u ? mmk::first_deps(deps{}, rd) : deps{}, m.pf);
    }
    const ticket qt = kf::push_g(QACT(qa_for_fmt(m.fmt), Q, X, m.K, g.m, tl.x_lines), deps{ld}, m.pf);
    g.mv = kf::push_g(MVM(Q + g.m * tl.qa_lines, Q, wref{expert_off(m, g.e), uint8_t(m.fmt)}, m.N, m.K, g.m, tl.y_lines,
                          false), deps{qt}, m.pf);
}

// The scale, the STs and the release of the tile's block. Returns the last ST.
ticket grp_back(const mmid_op & m, kind_ctx & ctx, const gtile & g) {
    const plan::mm_tiling & tl = m.g.tl;
    const spm Y = g.blk + g.m * (tl.x_lines + tl.qa_lines);
    ticket t = g.mv;
    if (m.has_scale) {
        kf::sreg_movi(kf::chk_t{}, ctx, S_SCALE, g.sb, m.pf);
        vop_f f{};
        f.cmode = 1u;
        f.func = VOP_FUNC_MULC;
        f.si = S_SCALE;
        f.d = Y.line;
        f.a = Y.line;
        f.m = m.N;
        f.rows = g.m;
        f.d_stride = tl.y_lines;
        f.a_stride = tl.y_lines;
        if (tl.y_lines <= plan::VU_STRIDE_MAX) {
            t = kf::push_g(VOP(f), deps{g.mv}, m.pf);
        } else {
            f.rows = 1u;
            for (uint32_t i = 0; i < g.m; ++i) {
                f.d = Y.line + i * tl.y_lines;
                f.a = f.d;
                t = kf::push_g(VOP(f), i == 0u ? deps{g.mv} : deps{}, m.pf);
            }
        }
    }
    ticket last{};
    for (uint32_t i = 0; i < g.m; ++i) {
        const uint32_t t_i = g.pr[i] >> 4, j = g.pr[i] & 15u;
        last = kf::push_g(ST(Y + i * tl.y_lines, m.dst + (t_i * m.nu + j) * m.dst_stride, tl.y_lines), i == 0u ? deps{t} : deps{},
                          m.pf);
    }
    ctx.ring->release(g.blk, last);
    return last;
}

// Pushes the tile built in *s.nt (its pairs, expert, rows and scale filled in): its block, its front, then the
// back of the held tile; it becomes the held tile. False: no room in the ring even after the back of the held tile.
[[gnu::noinline]] bool grp_emit(const mmid_op & m, kind_ctx & ctx, gsink & s) {
    gtile & n = *s.nt;
    deps rd;
    n.blk = kf::alloc_g(*ctx.ring, n.m * m.g.tl.lpt, &rd);
    if (!valid(n.blk) && s.held != nullptr) {          // no room beside the held tile: its back first (as mulmat_tiles)
        s.last = grp_back(m, ctx, *s.held);
        s.held = nullptr;
        n.blk = kf::alloc_g(*ctx.ring, n.m * m.g.tl.lpt, &rd);
    }
    if (!valid(n.blk)) return false;
    grp_front(m, n, rd);
    if (s.held != nullptr) s.last = grp_back(m, ctx, *s.held);
    s.nt = &n == &s.a ? &s.b : &s.a;
    s.held = &n;
    return true;
}

[[gnu::noinline, gnu::cold]] ticket mmid_grouped(const mmid_op & m, const plan::mmid_grp & gr, kind_ctx & ctx, deps d) {
    const uint32_t group = gr.group, pw = gr.pw;
    const uint32_t ng = m.ne < plan::GROUP_MAX_EXPERTS ? m.ne : plan::GROUP_MAX_EXPERTS;
    // The head block: the ids chunk, the scale table, the pending table.
    const spm idspm = ctx.one, tbl = ctx.one + plan::ID_CHUNK_LINES;
    const spm pend = tbl + (m.has_scale ? plan::vu_lines(m.ne) : 0u);
    uint8_t cnt[plan::GROUP_MAX_EXPERTS];
    for (uint32_t e = 0; e < ng; ++e) cnt[e] = 0u;
    gsink s{};
    s.nt = &s.a;
    deps first = mmk::first_deps(d, deps{});
    if (m.has_scale) {
        kf::push_g(LD(tbl, m.scale, plan::vu_lines(m.ne)), first, m.pf);
        first = deps{};
    }
    auto scale_of = [&](uint32_t e) -> uint32_t { return m.has_scale && e < m.ne ? spm_lb_ptr<uint32_t>(tbl)[e] : 0u; };
    for (uint32_t c0 = 0; c0 < m.T;) {
        const id_chunk ch = ids_chunk(m, c0);
        const ticket ldi = kf::push_g(LD(idspm, m.ids + uint32_t(ch.b0 >> 6), ch.lines), first, m.pf);
        first = deps{};
        join(ldi);
        for (uint32_t t = c0; t < c0 + ch.tc; ++t) {
            uint32_t e[mi::MAX_USED];
            const volatile uint32_t * ip = spm_lb_ptr<uint32_t>(idspm, ch.off0 + (t - c0) * m.ids_stride);
            for (uint32_t j = 0; j < m.nu; ++j) e[j] = ip[j];
            for (uint32_t j = 0; j < m.nu; ++j) {
                const uint32_t x = e[j], pair = (t << 4) | j;
                if (x < ng && cnt[x] + 1u < group) {          // wait for a full tile
                    *spm_ptr<uint32_t>(pend, 4u * (x * pw + cnt[x])) = pair;
                    ++cnt[x];
                    continue;
                }
                gtile & n = *s.nt;
                n.e = x;
                n.m = 1u;
                if (x < ng) {                                  // a full tile: the pending pairs, then this one
                    const volatile uint32_t * pp = spm_lb_ptr<uint32_t>(pend, 4u * x * pw);
                    for (uint32_t i = 0; i + 1u < group; ++i) n.pr[i] = pp[i];
                    n.m = group;
                    cnt[x] = 0u;
                }
                n.pr[n.m - 1u] = pair;
                n.sb = scale_of(x);
                if (!grp_emit(m, ctx, s)) return ctx.fail(opl::RET_SCRATCH);
            }
        }
        c0 += ch.tc;
    }
    for (uint32_t x = 0; x < ng; ++x) {                        // the pairs that never filled a tile
        if (cnt[x] == 0u) continue;
        gtile & n = *s.nt;
        const volatile uint32_t * pp = spm_lb_ptr<uint32_t>(pend, 4u * x * pw);
        n.e = x;
        n.m = cnt[x];
        for (uint32_t i = 0; i < n.m; ++i) n.pr[i] = pp[i];
        n.sb = scale_of(x);
        if (!grp_emit(m, ctx, s)) return ctx.fail(opl::RET_SCRATCH);
    }
    if (s.held != nullptr) s.last = grp_back(m, ctx, *s.held);
    return s.last;
}

[[gnu::noinline, gnu::cold]] ticket mmid_general(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d,
                                                 kind_ctx & ctx) {
    uint32_t w[mi::NARGS];
    for (uint32_t i = 0; i < mi::NARGS; ++i) w[i] = a[i];
    if (kflags != 0u) return ctx.fail(opl::RET_BAD_RECORD);
    kind_plan kp{};
    if (!plan_mul_mat_id(w, n_args, ctx.pl, &kp)) return ctx.fail(kp.status);
    mmid_op m{};
    m.dst = from_handle(w[mi::DST]);
    m.x = from_handle(w[mi::X]);
    m.ids = from_handle(w[mi::IDS]);
    m.scale = from_handle(w[mi::SCALE]);
    m.dst_stride = w[mi::DST_STRIDE];
    m.x_slot_stride = w[mi::X_SLOT_STRIDE];
    m.x_tok_stride = w[mi::X_TOK_STRIDE];
    m.ids_stride = w[mi::IDS_STRIDE];
    m.w_off = w[mi::W_OFF];
    m.exp_stride = w[mi::EXP_STRIDE];
    m.fmt = w[mi::FMT];
    m.N = w[mi::N];
    m.K = w[mi::K];
    m.T = w[mi::T];
    m.nu = w[mi::N_USED];
    m.ne = w[mi::N_EXPERT];
    m.shared = m.x_slot_stride == 0u;
    m.has_scale = w[mi::SCALE] != opl::HANDLE_NONE;
    m.fold = (w[mi::FLAGS] & mi::FLAG_FOLD) != 0u;
    if (m.fold) m.wts = from_handle(w[mi::DST_STRIDE]);    // the planner has checked T = 1 for a FOLD record
    m.pf = ctx.push_flags;
    if (plan::mmid_geometry(ctx.mml, m.fmt, m.N, m.K, m.nu, m.shared, m.ne, m.has_scale, &m.g) != opl::RET_OK ||
        m.g.head_lines > ctx.one_lines)
        return ctx.fail(opl::RET_SCRATCH);
    if (m.T > 1u) [[unlikely]] {   // a batch: the pairs of one expert run in tiles when the planner finds one (a decode token never gets here)
        const plan::mmid_grp gr = plan::mmid_grouping(ctx.mml, m.fmt, m.N, m.K, m.ne, m.has_scale, m.T, ctx.one_lines);
        if (gr.group != 0u) return mmid_grouped(m, gr, ctx, d);
    }
    // The head block is the executor's one-tile block: the ids chunk (ID_CHUNK_LINES) and the scale table.
    const spm idspm = ctx.one, tbl = ctx.one + plan::ID_CHUNK_LINES;
    deps first = mmk::first_deps(d, deps{});
    const spm wspm = idspm + (plan::ID_CHUNK_LINES - 1u);   // FOLD: the weights line, behind the ids (T = 1: at most two lines of ids)
    m.wspm = wspm;
    m.tbl = tbl;
    if (m.fold) {
        m.ldx = kf::push_g(LD(wspm, m.wts, 1u), first, m.pf);   // the DMA queue's order puts it before the ids LD the handler joins
        first = deps{};
    }
    if (m.has_scale) {
        m.ldx = kf::push_g(LD(tbl, m.scale, plan::vu_lines(m.ne)), first, m.pf);
        first = deps{};
    }
    if (m.T == 1u && ctx.ids_n == m.nu && g_ids_h == w[mi::IDS]) {
        // SW-137: the numbers are the ones of the last single-token record of this launch (no MOE_ROUTE record since): no LD, no join
        // before the first MVMs; the scale table and the weights are joined after them
        uint32_t sb[mi::MAX_USED], wb[mi::MAX_USED];
        m.lazy = m.fold || m.has_scale;
        if (!m.lazy) mmid_read_words(m, g_ids_e, sb, wb);       // nothing to read: zero scale bits
        bool ok = true;
        const ticket t1 = mmid_token(m, ctx, 0u, g_ids_e, sb, wb, first, &ok);
        return ok ? t1 : ctx.fail(opl::RET_SCRATCH);
    }
    ticket last{};
    for (uint32_t c0 = 0; c0 < m.T;) {
        // tokens of this chunk: the ids rows [c0, c0 + tc) fit ID_CHUNK_LINES lines
        const uint64_t b0 = uint64_t(c0) * m.ids_stride;
        const uint32_t off0 = uint32_t(b0 & 63u);
        const uint32_t room = plan::ID_CHUNK_LINES * 64u - off0 - 4u * m.nu;
        uint32_t tc = 1u + room / (m.ids_stride != 0u ? m.ids_stride : 1u);
        if (tc > m.T - c0) tc = m.T - c0;
        const uint32_t lines = (off0 + (tc - 1u) * m.ids_stride + 4u * m.nu + 63u) >> 6;
        const ticket ldi = kf::push_g(LD(idspm, m.ids + uint32_t(b0 >> 6), lines), first, m.pf);
        first = deps{};
        join(ldi);
        for (uint32_t t = c0; t < c0 + tc; ++t) {
            uint32_t e[mi::MAX_USED], sb[mi::MAX_USED], wb[mi::MAX_USED];
            const volatile uint32_t * ip = spm_lb_ptr<uint32_t>(idspm, off0 + (t - c0) * m.ids_stride);
            for (uint32_t j = 0; j < m.nu; ++j) e[j] = ip[j];
            mmid_read_words(m, e, sb, wb);
            if (m.T == 1u) {                               // SW-137: the next single-token record of the launch with these ids reuses them
                g_ids_h = w[mi::IDS];
                ctx.ids_n = m.nu;
                for (uint32_t j = 0; j < m.nu; ++j) g_ids_e[j] = e[j];
            }
            bool ok = true;
            last = mmid_token(m, ctx, t, e, sb, wb, deps{}, &ok);
            if (!ok) return ctx.fail(opl::RET_SCRATCH);
        }
        c0 += tc;
    }
    return last;
}

}  // namespace

#if defined(TSR_FW_HOST)
// Host builds only (fw_kernels_moe_host): the RISC-V selection on plain memory.
void host_moe_select_topk(const uint32_t * p, uint32_t n, uint32_t k, uint32_t * ids, uint32_t * vals) {
    select_topk(p, n, k, ids, vals);
}
#endif

ticket kind_moe_route(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    return route_general(a, n_args, kflags, d, ctx);
}

ticket kind_mul_mat_id(const volatile uint32_t * a, uint32_t n_args, uint32_t kflags, deps d, kind_ctx & ctx) {
    return mmid_general(a, n_args, kflags, d, ctx);
}

}  // namespace tsr
