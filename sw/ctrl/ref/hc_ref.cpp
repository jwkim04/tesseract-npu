// hc_ref.cpp — see hc_ref.hpp (SW §7.5: the HC_MIX, HC_POST and PLE_GATE kinds' tile-op sequences as tsr_ref calls).
#include "hc_ref.hpp"

#include <cstring>
#include <vector>

#include "tsr/opl.hpp"
#include "tsr/plan.hpp"
#include "tsr_ref.h"
#include "tsr_ref_vu.h"

namespace tsr {
namespace ref {

namespace {

constexpr uint64_t LINE = 64u;

uint8_t * at(const dram_view & d, uint32_t h, uint64_t lines, uint64_t bytes) {
    const uint32_t ch = h >> 28;
    const uint64_t off = (uint64_t(h & 0x0FFFFFFFu) + lines) * LINE;
    if (ch >= d.num_ch || off + bytes > d.ch_bytes) return nullptr;
    return d.ch[ch] + off;
}
uint32_t rd32(const uint8_t * p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
void wr32(uint8_t * p, uint32_t v) {
    p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
}
float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

bool read_words(const dram_view & d, uint32_t h, uint64_t line0, uint32_t n, std::vector<uint32_t> * out, size_t at_word = 0) {
    const uint8_t * p = at(d, h, line0, uint64_t(n) * 4u);
    if (p == nullptr) return false;
    for (uint32_t i = 0; i < n; ++i) (*out)[at_word + i] = rd32(p + 4u * i);
    return true;
}
bool write_words(const dram_view & d, uint32_t h, uint64_t line0, const uint32_t * w, uint32_t n_words, uint32_t lines) {
    uint8_t * p = at(d, h, line0, uint64_t(lines) * LINE);
    if (p == nullptr) return false;
    for (uint32_t i = 0; i < 16u * lines; ++i) wr32(p + 4u * i, i < n_words ? w[i] : 0u);
    return true;
}

constexpr uint32_t F32_NEG1 = 0xBF800000u, F32_POS1 = 0x3F800000u, F32_BIG = 0x7F000000u;

// y = (W_fmt . QACT(x)) for one token: x holds K words.
void mvm_token(const dram_view & d, uint32_t fmt, uint32_t N, uint32_t K, uint32_t w_off, const uint32_t * x, uint32_t * y) {
    std::vector<float> xf(K), yf(N);
    for (uint32_t i = 0; i < K; ++i) xf[i] = u2f(x[i]);
    mulmat_ref_token(d, fmt, N, K, w_off, xf.data(), nullptr, yf.data(), 1u);
    for (uint32_t i = 0; i < N; ++i) y[i] = f2u(yf[i]);
}

bool plan_ok(uint32_t kind, const uint32_t * a, uint32_t n_args) {
    plan::kind_plan kp{};
    plan::plan_kind(plan::LIMITS_U200, kind, a, n_args, &kp);
    return kp.status != opl::RET_BAD_RECORD;
}

// The sum over the streams of p (hc rows of n words, row stride n) and the closing scale; `zero`: FULL / PRE_ONLY, else HEAD.
void sum_streams(uint32_t n, uint32_t hc, bool zero, const uint32_t * p, uint32_t s_pre, uint32_t * out) {
    const uint32_t zero_bits = 0u;
    uint32_t s = 1u;
    if (zero) {
        tsr_ref_vop(TSR_VOP_FUNC_ADDC, TSR_VOP_CMODE_SREG, 1u, n, out, 0u, p, 0u, nullptr, 0u, &zero_bits);
    } else if (hc == 2u) {
        tsr_ref_vop(TSR_VOP_FUNC_ADDMULC, TSR_VOP_CMODE_SREG, 1u, n, out, 0u, p, 0u, p + n, 0u, &s_pre);
        return;
    } else {
        tsr_ref_vop(TSR_VOP_FUNC_ADD, TSR_VOP_CMODE_NONE, 1u, n, out, 0u, p, 0u, p + n, 0u, nullptr);
        s = 2u;
    }
    for (; s < hc; ++s) {
        if (s == hc - 1u)
            tsr_ref_vop(TSR_VOP_FUNC_ADDMULC, TSR_VOP_CMODE_SREG, 1u, n, out, 0u, out, 0u, p + size_t(s) * n, 0u, &s_pre);
        else
            tsr_ref_vop(TSR_VOP_FUNC_ADD, TSR_VOP_CMODE_NONE, 1u, n, out, 0u, out, 0u, p + size_t(s) * n, 0u, nullptr);
    }
}

}  // namespace

int hc_mix_ref(const dram_view & d, const uint32_t * a, uint32_t n_args) {
    namespace m = opl::hcmix;
    if (!plan_ok(opl::K_HC_MIX, a, n_args)) return HC_BAD_RECORD;
    const uint32_t n = a[m::N_EMBD], hc = a[m::HC], T = a[m::T], L = n / 16u, K = hc * n;
    const bool head = (a[m::FLAGS] & m::FLAG_HEAD) != 0u, pre_only = (a[m::FLAGS] & m::FLAG_PRE_ONLY) != 0u;
    const uint32_t n_lo = a[m::N_LO], n_down = a[m::N_DOWN];
    std::vector<uint32_t> w;
    if (!pre_only) {
        w.assign(K, 0u);
        if (!read_words(d, a[m::W_NORM], 0, K, &w)) return HC_RANGE;
    }
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<uint32_t> x(K), xn(K), g(K), p(K), out(n), v(16u, 0u);
        if (!read_words(d, a[m::X], uint64_t(t) * a[m::X_STRIDE], K, &x)) return HC_RANGE;
        if (pre_only) {
            xn = x;
            if (!read_words(d, a[m::GATE], uint64_t(t) * a[m::GATE_STRIDE], K, &g)) return HC_RANGE;
        } else {
            tsr_ref_red(TSR_RED_KIND_SUMSQ, TSR_RED_POST_RMS, hc, n, v.data(), x.data(), L, a[m::INV_N], a[m::EPS]);
            tsr_ref_vop(TSR_VOP_FUNC_MULCB, TSR_VOP_CMODE_VEC, hc, n, xn.data(), L, x.data(), L, w.data(), L, v.data());
            std::vector<uint32_t> y(16u * ((n_down + 15u) / 16u), 0u);
            mvm_token(d, a[m::FMT_DOWN], n_down, K, a[m::W_DOWN], xn.data(), y.data());
            tsr_ref_vop(TSR_VOP_FUNC_MULC, TSR_VOP_CMODE_SREG, 1u, n_down, y.data(), 0u, y.data(), 0u, nullptr, 0u, &a[m::S_DOWN]);
            if (!head) {
                uint32_t inj[4 * 4] = {};
                std::memcpy(inj, y.data() + n_lo, 4u * hc);
                if (!write_words(d, a[m::INJ], uint64_t(t) * a[m::INJ_STRIDE], inj, hc, 1u)) return HC_RANGE;
            }
            tsr_ref_vop(TSR_VOP_FUNC_SILU, TSR_VOP_CMODE_NONE, 1u, n_lo, y.data(), 0u, y.data(), 0u, nullptr, 0u, nullptr);
            mvm_token(d, a[m::FMT_UP], K, n_lo, a[m::W_UP], y.data(), g.data());
        }
        tsr_ref_vop(TSR_VOP_FUNC_SIGMOID, TSR_VOP_CMODE_NONE, hc, n, g.data(), L, g.data(), L, nullptr, 0u, nullptr);
        tsr_ref_vop(TSR_VOP_FUNC_MUL, TSR_VOP_CMODE_NONE, hc, n, p.data(), L, xn.data(), L, g.data(), L, nullptr);
        sum_streams(n, hc, !head, p.data(), a[m::S_PRE], out.data());
        if (!write_words(d, a[m::DST], uint64_t(t) * a[m::DST_STRIDE], out.data(), n, L)) return HC_RANGE;
    }
    return HC_OK;
}

int hc_post_ref(const dram_view & d, const uint32_t * a, uint32_t n_args) {
    namespace p = opl::hcpost;
    if (!plan_ok(opl::K_HC_POST, a, n_args)) return HC_BAD_RECORD;
    const uint32_t n = a[p::N_EMBD], hc = a[p::HC], T = a[p::T], L = n / 16u, hl = hc * L;
    const bool post = (a[p::FLAGS] & p::FLAG_POST) != 0u;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<uint32_t> res(size_t(hl) * 16u), x(n), wv(16u, 0u), inj(16u, 0u), out(size_t(hl) * 16u);
        if (!read_words(d, a[p::RES], uint64_t(t) * a[p::RES_STRIDE], hl * 16u, &res) ||
            !read_words(d, a[p::X], uint64_t(t) * a[p::X_STRIDE], n, &x) || !read_words(d, a[p::INJ], uint64_t(t) * a[p::INJ_STRIDE], 16u, &inj))
            return HC_RANGE;
        if (post) {
            tsr_ref_vop(TSR_VOP_FUNC_COPY, TSR_VOP_CMODE_NONE, 1u, hc, wv.data(), 0u, inj.data(), 0u, nullptr, 0u, nullptr);
        } else {
            tsr_ref_vop(TSR_VOP_FUNC_SIGMOID, TSR_VOP_CMODE_NONE, 1u, hc, wv.data(), 0u, inj.data(), 0u, nullptr, 0u, nullptr);
            tsr_ref_vop(TSR_VOP_FUNC_MULC, TSR_VOP_CMODE_SREG, 1u, hc, wv.data(), 0u, wv.data(), 0u, nullptr, 0u, &a[p::S_POST]);
        }
        // MULCADD over hc rows: d = FA(FM(x, c_r), res_r), x at row stride 0, c the vector wv.
        tsr_ref_vop(TSR_VOP_FUNC_MULCADD, TSR_VOP_CMODE_VEC, hc, n, out.data(), L, x.data(), 0u, res.data(), L, wv.data());
        if (!write_words(d, a[p::DST], uint64_t(t) * a[p::DST_STRIDE], out.data(), hl * 16u, hl)) return HC_RANGE;
    }
    return HC_OK;
}

int ple_gate_ref(const dram_view & d, const uint32_t * a, uint32_t n_args) {
    namespace g = opl::plegate;
    if (!plan_ok(opl::K_PLE_GATE, a, n_args)) return HC_BAD_RECORD;
    const uint32_t n = a[g::N], hc = a[g::HC], T = a[g::T], L = n / 16u, hl = hc * L;
    const bool gate_only = (a[g::FLAGS] & g::FLAG_GATE_ONLY) != 0u;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<uint32_t> k(size_t(hl) * 16u), q(size_t(hl) * 16u), val(n), s(16u, 0u), gate(16u, 0u), out(size_t(hl) * 16u);
        if (!read_words(d, a[g::A], uint64_t(t) * a[g::A_STRIDE], hl * 16u, &k) || !read_words(d, a[g::B], uint64_t(t) * a[g::B_STRIDE], hl * 16u, &q))
            return HC_RANGE;
        if (!gate_only && !read_words(d, a[g::VALUE], uint64_t(t) * a[g::VALUE_STRIDE], n, &val)) return HC_RANGE;
        std::vector<uint32_t> pr(size_t(hl) * 16u);
        tsr_ref_vop(TSR_VOP_FUNC_MUL, TSR_VOP_CMODE_NONE, hc, n, pr.data(), L, k.data(), L, q.data(), L, nullptr);
        tsr_ref_red(TSR_RED_KIND_SUM, TSR_RED_POST_NONE, hc, n, s.data(), pr.data(), L, 0u, 0u);
        tsr_ref_vop(TSR_VOP_FUNC_MULC, TSR_VOP_CMODE_SREG, 1u, hc, s.data(), 0u, s.data(), 0u, nullptr, 0u, &a[g::SCALE]);
        for (uint32_t r = 0; r < hc; ++r) {
            const uint32_t t0 = s[r];
            uint32_t t1 = tsr_ref_sop(TSR_SOP_SUB_MULI, t0, 0u, F32_NEG1, 0u);
            t1 = tsr_ref_sop(TSR_SOP_SUB_MAX, t0, t1, 0u, 0u);
            t1 = tsr_ref_sop(TSR_SOP_SUB_MAX, t1, a[g::CLAMP_MIN], 0u, 0u);
            t1 = tsr_ref_sop(TSR_SOP_SUB_SQRT, t1, 0u, 0u, 0u);
            uint32_t t2 = tsr_ref_sop(TSR_SOP_SUB_MULI, t0, 0u, F32_BIG, 0u);
            t2 = tsr_ref_sop(TSR_SOP_SUB_MULI, t2, 0u, F32_BIG, 0u);
            t2 = tsr_ref_sop(TSR_SOP_SUB_MAX, t2, F32_NEG1, 0u, 0u);
            t2 = tsr_ref_sop(TSR_SOP_SUB_MIN, t2, F32_POS1, 0u, 0u);
            gate[r] = tsr_ref_sop(TSR_SOP_SUB_MUL, t2, t1, 0u, 0u);
        }
        tsr_ref_vop(TSR_VOP_FUNC_SIGMOID, TSR_VOP_CMODE_NONE, 1u, hc, gate.data(), 0u, gate.data(), 0u, nullptr, 0u, nullptr);
        if (gate_only) {
            if (!write_words(d, a[g::DST], uint64_t(t) * a[g::DST_STRIDE], gate.data(), hc, 1u)) return HC_RANGE;
            continue;
        }
        tsr_ref_vop(TSR_VOP_FUNC_MULC, TSR_VOP_CMODE_VEC, hc, n, out.data(), L, val.data(), 0u, nullptr, 0u, gate.data());
        if (!write_words(d, a[g::DST], uint64_t(t) * a[g::DST_STRIDE], out.data(), hl * 16u, hl)) return HC_RANGE;
    }
    return HC_OK;
}

}  // namespace ref
}  // namespace tsr
