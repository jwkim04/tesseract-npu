// test_fw_hc_rv.cpp — fw_hc_rv*: the Qwen4 kinds HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27) (sw/ctrl/kernels/k_hc.cpp; docs/design/
// 06-software-verification.md "SW" §7.5, SW-122, SW-123) in the RISC-V image on tsr_rv, launched through the `graph` executor with op lists (SW §10.2
// "fw_kernels_rv": 8 schedules, race fatal, outputs bit-exact against sw/ctrl/ref/hc_ref.cpp).
//
//   test_fw_hc_rv IMAGE suite [--tmax N] [--scheds N] [--only K]
//       decode   the Qwen4 shapes at T = 1 (n_embd 2048, hc 4, N_DOWN 260, N_LO 256, Q8_0): the mixer in its three modes (FULL, HEAD, PRE_ONLY),
//                the combine, the PLE gate (with the value and gate only), as a chain with dependencies;
//       prefill  T = 3 to 8 on small shapes (Q8_0 and Q4_K weights, hc 2 and 4, strided rows, a record whose dst rows are another's);
//       small    a 512 KiB SPM (budget 3,376 lines): tiles of 1 and 2 tokens at the real shapes, the first tile loaded with the op's deps, blocks
//                that alternate in the ring;
//       special  NaN, +-inf, +-0, subnormals in the combine and the gate.
//       --tmax N sets the simulator's T_MAX (1, 4 or 8; default 8): the MVMs of a tile run on at most that many tokens.
//       Every output row is compared bit for bit with the reference applied to the same DRAM in list order; DONE must be OK / RET 0; the SW §4.7
//       observables must be equal under every schedule; the written DRAM must be exactly the output rows; no race report.
//   test_fw_hc_rv IMAGE errors
//       Refused records (BAD_RECORD: bad arguments, reserved words, kind flags; SCRATCH: a token larger than the ring budget).
// Exit 0 when everything passed, 1 on a failure, 77 (skipped) when the image is missing.
#undef _GNU_SOURCE
#include "test_sim_obs.h"

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "../ref/fw_sim_host.hpp"
#include "../ref/hc_ref.hpp"
#include "tsr/opl.hpp"
#include "tsr/plan.hpp"
#include "tsr_race.h"

namespace {

namespace opl = tsr::opl;
constexpr uint64_t LINE = 64u;
constexpr uint32_t NONE = opl::HANDLE_NONE;

uint32_t H(uint32_t ch, uint64_t beat) { return (ch << 28) | uint32_t(beat & 0x0FFFFFFFu); }
const char * g_image = nullptr;
uint32_t g_tmax = 8;

uint32_t special_word(rng_t * r) {
    static const uint32_t sp[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0xFFFFFFFFu,
                                  0x00000001u, 0x807FFFFFu, 0x00400000u, 0x80000010u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x00800000u, 0x80800000u,
                                  0x3F800000u, 0xBF800000u, 0x358637BDu /* 1e-6 */, 0x39A7C5ACu /* 3e-4 */, 0x7149F2CAu, 0xF149F2CAu};
    return sp[rng_below(r, uint32_t(sizeof(sp) / sizeof(sp[0])))];
}
uint32_t data_word(rng_t * r, bool special, float scale) {
    if (special && rng_below(r, 4) == 0) return special_word(r);
    return f2u(float(rng_normal(r)) * scale);
}

struct region {
    uint32_t h, rows, stride, lines;
};
struct wt {                              // a weight matrix in the symmetric layout
    uint32_t fmt, N, K;
    uint64_t off;
    uint64_t seed;
};
struct op_t {
    uint32_t kind;
    std::vector<uint32_t> a;
    std::vector<uint32_t> deps;
    uint32_t kflags = 0;
    uint32_t index = 0;
    std::vector<region> outs;
    const char * what = "";
};
struct suite {
    const char * name;
    tsr_config cfg;
    uint64_t seed;
    bool special = false;
    std::vector<region> in;
    std::vector<uint32_t> in_n;
    std::vector<uint8_t> in_c;           // 1: the data words of the input are in_cw (a constant input)
    std::vector<uint32_t> in_cw;
    std::vector<wt> ws;
    std::vector<op_t> ops;
    std::vector<uint8_t> blob;
    uint32_t opl_h = H(0, 0x40000u);
    uint64_t io[4] = {0x100000u, 0x40000u, 0x40000u, 0x40000u};
    uint64_t wnext = 0x180000u;          // beats on every channel: the weights
    uint32_t next_ch = 0;
    uint32_t take(uint32_t ch, uint64_t lines) {
        const uint64_t b = io[ch];
        io[ch] += (lines + 7u) & ~7ull;
        return H(ch, b);
    }
    uint32_t ch() { return next_ch++ & 3u; }
};

tsr_config base_cfg(uint32_t spm_bytes) {
    tsr_config c = TSR_CONFIG_U200;
    c.t_max = g_tmax;
    c.spm_bytes = spm_bytes;
    c.ch_bytes = 1ull << 30;
    c.caps = TSR_SIM_CAPS_IMPLEMENTED;
    return c;
}

uint32_t input(suite & s, uint32_t n, uint32_t rows, uint32_t pad, uint32_t * stride, uint32_t lines) {
    *stride = lines + pad;
    const uint32_t h = s.take(s.ch(), uint64_t(rows) * (lines + pad));
    s.in.push_back(region{h, rows, lines + pad, lines});
    s.in_n.push_back(n);
    s.in_c.push_back(0);
    s.in_cw.push_back(0);
    return h;
}
// Makes the input at handle h a constant: every data word is `bits`.
void set_const(suite & s, uint32_t h, uint32_t bits) {
    for (size_t i = 0; i < s.in.size(); ++i)
        if (s.in[i].h == h) {
            s.in_c[i] = 1;
            s.in_cw[i] = bits;
            return;
        }
    CHECK(0, "set_const: no input at 0x%08x", h);
}
uint32_t output(suite & s, uint32_t lines, uint32_t rows, uint32_t pad, uint32_t * stride) {
    *stride = lines + pad;
    return s.take(s.ch(), uint64_t(rows) * (lines + pad));
}
uint32_t weight(suite & s, uint32_t fmt, uint32_t N, uint32_t K) {
    const uint64_t off = s.wnext;
    s.wnext += tsr_tensor_ch_beats(fmt, N, K, 4u);
    s.ws.push_back(wt{fmt, N, K, off, s.seed * 1000003u + s.ws.size() + 1u});
    return uint32_t(off);
}
int add_op(suite & s, uint32_t kind, std::vector<uint32_t> a, std::vector<region> outs, std::vector<uint32_t> deps, const char * what) {
    op_t o;
    o.kind = kind;
    o.a = std::move(a);
    o.outs = std::move(outs);
    o.deps = std::move(deps);
    o.what = what;
    s.ops.push_back(o);
    return int(s.ops.size()) - 1;
}
float f32_of(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// HC_MIX. flags: 0 FULL, 1 HEAD, 2 PRE_ONLY. from >= 0: the x rows are that op's dst rows (dep).
int hc_mix(suite & s, uint32_t n, uint32_t hc, uint32_t T, uint32_t flags, uint32_t fd, uint32_t fu, uint32_t n_lo, uint32_t pad = 0,
           int from = -1, const char * what = "") {
    namespace m = opl::hcmix;
    const uint32_t L = n / 16u, hl = hc * L, K = hc * n;
    const bool head = (flags & m::FLAG_HEAD) != 0u, pre = (flags & m::FLAG_PRE_ONLY) != 0u;
    uint32_t xs, hx;
    std::vector<uint32_t> deps;
    if (from >= 0) {
        hx = s.ops[size_t(from)].outs[0].h;
        xs = s.ops[size_t(from)].outs[0].stride;
        deps.push_back(uint32_t(from));
    } else {
        hx = input(s, K, T, pad, &xs, hl);
    }
    uint32_t gs = 0, hg = NONE, hn = NONE, js = 0, hj = NONE, wd = NONE, wu = NONE;
    const uint32_t n_down = head ? n_lo : n_lo + hc;
    if (pre) {
        hg = input(s, K, T, pad, &gs, hl);
    } else {
        uint32_t ns;
        hn = input(s, n, hc, 0, &ns, L);
        wd = weight(s, fd, n_down, K);
        wu = weight(s, fu, K, n_lo);
    }
    uint32_t ds;
    const uint32_t hd = output(s, L, T, pad, &ds);
    std::vector<region> outs = {region{hd, T, ds, L}};
    if (!head && !pre) {
        hj = output(s, 1, T, pad, &js);
        outs.push_back(region{hj, T, js, 1});
    }
    const uint32_t inv_n = f2u(1.0f / float(n)), sc = f2u(1.0f / float(hc)), sd = f2u(0.375f / float(hc));   // S_DOWN and S_PRE differ in the test
    return add_op(s, opl::K_HC_MIX, {hd, ds, hx, xs, hn, f2u(1e-6f), wd, fd, n_down, wu, fu, n_lo, hj, js, sd, sc, n, hc, T, flags, hg, gs, NONE, NONE, inv_n},
                  outs, deps, what);
}
// from >= 0: x (the block output) is that op's dst rows (L lines per token; dep).
int hc_post(suite & s, uint32_t n, uint32_t hc, uint32_t T, bool post, uint32_t pad = 0, int from = -1, const char * what = "") {
    const uint32_t L = n / 16u, hl = hc * L;
    uint32_t rs, xs, js, ds;
    std::vector<uint32_t> deps;
    uint32_t hx;
    const uint32_t hr = input(s, hl * 16u, T, pad, &rs, hl);
    if (from >= 0) {
        hx = s.ops[size_t(from)].outs[0].h;
        xs = s.ops[size_t(from)].outs[0].stride;
        deps.push_back(uint32_t(from));
    } else {
        hx = input(s, n, T, pad, &xs, L);
    }
    const uint32_t hj = input(s, hc, T, pad, &js, 1u);
    const uint32_t hd = output(s, hl, T, pad, &ds);
    return add_op(s, opl::K_HC_POST, {hd, ds, hr, rs, hx, xs, hj, js, n, hc, T, f2u(2.0f), post ? opl::hcpost::FLAG_POST : 0u},
                  {region{hd, T, ds, hl}}, deps, what);
}
int ple_gate(suite & s, uint32_t n, uint32_t hc, uint32_t T, bool gate_only, uint32_t pad = 0, const char * what = "") {
    const uint32_t L = n / 16u, hl = hc * L;
    uint32_t as, bs, vs = 0, ds, hv = NONE;
    const uint32_t ha = input(s, hl * 16u, T, pad, &as, hl), hb = input(s, hl * 16u, T, pad, &bs, hl);
    if (!gate_only) hv = input(s, n, T, pad, &vs, L);
    const uint32_t lines = gate_only ? 1u : hl;
    const uint32_t hd = output(s, lines, T, pad, &ds);
    return add_op(s, opl::K_PLE_GATE, {hd, ds, ha, as, hb, bs, hv, vs, n, hc, T, f2u(1.0f / std::sqrt(float(n))), f2u(1e-6f),
                                        gate_only ? opl::plegate::FLAG_GATE_ONLY : 0u},
                  {region{hd, T, ds, lines}}, {}, what);
}

void build(suite & s) {
    opl::writer w(opl::F_STOP_ON_ERROR, 0xE1E3u);
    for (auto & o : s.ops) o.index = w.add(o.kind, o.a.data(), uint32_t(o.a.size()), o.deps.data(), uint32_t(o.deps.size()), o.kflags);
    s.blob = w.finish();
    CHECK(w.ok() && !s.blob.empty(), "%s: OPL writer: %s", s.name, w.error());
}

void fill(tsr_sim * sim, const suite & s) {
    rng_t r = {s.seed};
    for (size_t i = 0; i < s.in.size(); ++i) {
        const region & g = s.in[i];
        const float scale = float(0.25 + 2.0 * rng_unit(&r));
        for (uint32_t row = 0; row < g.rows; ++row) {
            uint8_t * p = tsr_sim_dram(sim, g.h >> 28) + (uint64_t(g.h & 0x0FFFFFFFu) + uint64_t(row) * g.stride) * LINE;
            const uint32_t words = 16u * g.stride;
            for (uint32_t j = 0; j < words; ++j) {
                const uint32_t v = j < s.in_n[i] ? (s.in_c[i] ? s.in_cw[i] : data_word(&r, s.special, scale)) : rng_u32(&r);
                memcpy(p + 4u * j, &v, 4);
            }
        }
    }
    for (const wt & w : s.ws) {
        rng_t rw = {w.seed};
        const size_t row_bytes = size_t(w.K / tsr_fmt_block_size(w.fmt)) * tsr_fmt_ggml_block_bytes(w.fmt);
        std::vector<uint8_t> blocks(size_t(w.N) * row_bytes);
        for (uint32_t n = 0; n < w.N; ++n) gen_row_blocks(&rw, w.fmt, w.K, blocks.data() + size_t(n) * row_bytes);
        put_weights(sim, w.fmt, w.N, w.K, w.off, blocks.data());
    }
    tsr_sim_dram_write(sim, s.opl_h >> 28, uint64_t(s.opl_h & 0x0FFFFFFFu) * LINE, s.blob.data(), s.blob.size());
}

struct mirror {
    std::vector<std::vector<uint8_t>> ch;
    std::vector<uint8_t *> chp;
    uint64_t bytes = 0;
    tsr::ref::dram_view view() { return tsr::ref::dram_view{chp.data(), uint32_t(chp.size()), bytes}; }
};
void make_mirror(tsr_sim * sim, const suite & s, mirror & m) {
    uint64_t top = s.wnext;
    for (uint32_t c = 0; c < 4u; ++c) top = std::max(top, s.io[c]);
    m.bytes = top * LINE;
    m.ch.assign(4, std::vector<uint8_t>(m.bytes));
    m.chp.resize(4);
    for (uint32_t c = 0; c < 4u; ++c) {
        memcpy(m.ch[c].data(), tsr_sim_dram(sim, c), m.bytes);
        m.chp[c] = m.ch[c].data();
    }
}

int run_ref(tsr::ref::dram_view v, const op_t & o) {
    switch (o.kind) {
        case opl::K_HC_MIX: return tsr::ref::hc_mix_ref(v, o.a.data(), uint32_t(o.a.size()));
        case opl::K_HC_POST: return tsr::ref::hc_post_ref(v, o.a.data(), uint32_t(o.a.size()));
        default: return tsr::ref::ple_gate_ref(v, o.a.data(), uint32_t(o.a.size()));
    }
}
const char * kind_name(uint32_t k) { return opl::kind_name(k); }

std::vector<ival_t> merge(std::vector<ival_t> v) {
    std::sort(v.begin(), v.end(), [](const ival_t & a, const ival_t & b) { return a.ch != b.ch ? a.ch < b.ch : a.lo < b.lo; });
    std::vector<ival_t> m;
    for (const auto & x : v) {
        if (!m.empty() && m.back().ch == x.ch && x.lo <= m.back().hi) m.back().hi = std::max(m.back().hi, x.hi);
        else m.push_back(x);
    }
    return m;
}
std::vector<ival_t> written_rows(const suite & s) {
    std::vector<ival_t> v;
    for (const auto & o : s.ops)
        for (const region & g : o.outs)
            for (uint32_t r = 0; r < g.rows; ++r) {
                const uint64_t lo = (g.h & 0x0FFFFFFFu) + uint64_t(r) * g.stride;
                v.push_back(ival_t{g.h >> 28, lo, lo + g.lines});
            }
    return merge(v);
}

struct run_obs {
    obs o;
    uint32_t done[7];
};

bool run_suite(suite & s, const char * sched, mirror & m, bool first, run_obs * out) {
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = sched;
    so.race = 2;
    so.threads = 2;
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    CHECK(sim != nullptr, "%s: simulator", s.name);
    if (sim == nullptr) return false;
    fill(sim, s);
    if (first) {
        make_mirror(sim, s, m);
        for (const auto & o : s.ops) {
            const int rc = run_ref(m.view(), o);
            CHECK(rc == tsr::ref::HC_OK, "%s: the reference refused op %u (%s %s): %d", s.name, o.index, kind_name(o.kind), o.what, rc);
        }
    }
    obs_attach(&out->o, sim);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    CHECK(ok, "%s [%s]: boot", s.name, sched);
    const int gi = ok ? fwh_kernel(&h, "graph") : -1;
    if (ok && gi >= 0) {
        const uint32_t a[7] = {s.opl_h, uint32_t(s.blob.size()), opl::LF_VERIFY_CRC, 0, 0, 0, 0};
        ok = fwh_launch(&h, uint32_t(gi), a, 0) == 0;
        CHECK(ok, "%s [%s]: launch", s.name, sched);
    }
    if (ok) {
        CHECK(TSR_GET(h.done[0], TSR_LCQ_R0_TYPE) == TSR_LCQ_R0_TYPE_DONE && fwh_status(&h) == TSR_LCQ_R0_STATUS_OK && fwh_ret(&h) == 0,
              "%s [%s]: DONE 0x%08x RET 0x%08x (err ticket 0x%08x info 0x%08x w0 0x%08x pidx %u)", s.name, sched, h.done[0], h.done[2], h.done[3],
              h.done[4], h.done[5], h.done[6]);
        for (int i = 0; i < 7; ++i) out->done[i] = h.done[i];
        for (const auto & o : s.ops)
            for (const region & g : o.outs)
                for (uint32_t r = 0; r < g.rows; ++r) {
                    const uint64_t off = (uint64_t(g.h & 0x0FFFFFFFu) + uint64_t(r) * g.stride) * LINE;
                    const uint8_t * got = tsr_sim_dram(sim, g.h >> 28) + off;
                    const uint8_t * want = m.ch[g.h >> 28].data() + off;
                    if (memcmp(got, want, size_t(g.lines) * LINE) != 0) {
                        size_t k = 0;
                        while (got[k] == want[k]) ++k;
                        CHECK(0, "%s [%s]: op %u (%s %s) row %u: word %zu is 0x%08x, expected 0x%08x", s.name, sched, o.index, kind_name(o.kind), o.what,
                              r, k / 4u, get_u32_le(got + (k & ~size_t(3))), get_u32_le(want + (k & ~size_t(3))));
                        break;
                    }
                }
        obs_finish(&out->o, sim);
        const std::vector<ival_t> want = written_rows(s);
        const std::vector<ival_t> got = merge(std::vector<ival_t>(out->o.dram_wr, out->o.dram_wr + out->o.n_dram));
        bool same = got.size() == want.size();
        for (size_t i = 0; same && i < got.size(); ++i) same = got[i].ch == want[i].ch && got[i].lo == want[i].lo && got[i].hi == want[i].hi;
        CHECK(same, "%s [%s]: the written DRAM (%zu ranges) is not exactly the output rows (%zu ranges)", s.name, sched, got.size(), want.size());
        const tsr_race_report * rr = nullptr;
        CHECK(tsr_sim_race_reports(sim, &rr) == 0, "%s [%s]: race reports", s.name, sched);
        printf("%s [%s]: %zu ops, %llu core cycles, %llu RV instructions\n", s.name, sched, s.ops.size(), (unsigned long long)h.cycles,
               (unsigned long long)out->o.instret);
    }
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

bool run_scheds(suite & s, uint32_t n_sched) {
    build(s);
    mirror m;
    std::vector<run_obs> runs(n_sched);
    bool ok = true;
    for (uint32_t k = 0; k < n_sched; ++k) {
        char sched[64];
        if (k == 0) snprintf(sched, sizeof(sched), "fixed");
        else snprintf(sched, sizeof(sched), "random:%u", 2000u + k);
        ok = run_suite(s, sched, m, k == 0, &runs[k]) && ok;
        if (k > 0 && ok) {
            char what[128];
            snprintf(what, sizeof(what), "%s: %s vs fixed", s.name, sched);
            obs_equal(&runs[0].o, &runs[k].o, what);
            CHECK(memcmp(runs[0].done, runs[k].done, sizeof(runs[0].done)) == 0, "%s: DONE r0-r6 differ", what);
        }
    }
    for (auto & r : runs) obs_free(&r.o);
    return ok;
}

namespace m_ = opl::hcmix;
constexpr uint32_t FULL = 0, HEAD = m_::FLAG_HEAD, PRE = m_::FLAG_PRE_ONLY, Q8 = TSR_FMT_Q8_0, Q4 = TSR_FMT_Q4_K;

suite suite_decode() {
    suite s{};
    s.name = "decode";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xDEC0DE;
    // The Qwen4 layer at T = 1: mixer, block output stand-in (the mixer's own rows), combine, mixer again; then the head mixer and the PLE gate.
    const int m0 = hc_mix(s, 2048, 4, 1, FULL, Q8, Q8, 256, 0, -1, "mixer FULL (N_DOWN 260)");
    const int p0 = hc_post(s, 2048, 4, 1, false, 0, m0, "combine over the mixer's row");
    hc_mix(s, 2048, 4, 1, FULL, Q8, Q8, 256, 0, p0, "mixer FULL after the combine (chain)");
    hc_mix(s, 2048, 4, 1, HEAD, Q8, Q8, 256, 0, -1, "mixer HEAD (N_DOWN 256, no inject)");
    hc_mix(s, 2048, 4, 1, PRE, Q8, Q8, 256, 0, -1, "DSV4_HC_PRE alone");
    hc_post(s, 2048, 4, 1, true, 0, -1, "combine with w given");
    ple_gate(s, 2048, 4, 1, false, 0, "PLE gate with the value");
    ple_gate(s, 2048, 4, 1, true, 0, "PLE gate only");
    return s;
}

suite suite_prefill() {
    suite s{};
    s.name = "prefill";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xBEEF1;
    hc_mix(s, 256, 4, 5, FULL, Q8, Q8, 64, 0, -1, "mixer T = 5, n 256, Q8_0");
    hc_mix(s, 256, 4, 8, FULL, Q4, Q4, 256, 2, -1, "mixer T = 8, Q4_K, strided");
    hc_mix(s, 128, 2, 7, FULL, Q8, Q4, 256, 1, -1, "mixer hc 2, T = 7, Q8_0 down, Q4_K up");
    hc_mix(s, 256, 3, 6, FULL, Q4, Q8, 64, 0, -1, "mixer hc 3, T = 6");
    hc_mix(s, 256, 4, 5, HEAD, Q8, Q8, 64, 3, -1, "HEAD T = 5");
    hc_mix(s, 128, 2, 4, HEAD, Q8, Q8, 64, 0, -1, "HEAD hc 2 (ADDMULC first)");
    hc_mix(s, 256, 4, 9, PRE, Q8, Q8, 64, 1, -1, "PRE_ONLY T = 9");
    hc_mix(s, 128, 2, 3, FULL, Q8, Q8, 32, 0, -1, "mixer hc 2, T = 3");
    const int m1 = hc_mix(s, 256, 4, 3, FULL, Q8, Q8, 64, 0, -1, "mixer feeding a combine");
    hc_post(s, 256, 4, 3, false, 0, m1, "combine of the mixer's dst rows (RAW)");
    hc_post(s, 2048, 4, 7, false, 2, -1, "combine T = 7, strided");
    hc_post(s, 256, 4, 12, true, 1, -1, "combine w given, T = 12");
    ple_gate(s, 2048, 4, 5, false, 1, "PLE gate T = 5, strided");
    ple_gate(s, 256, 4, 9, true, 0, "PLE gate only T = 9");
    return s;
}

suite suite_small() {
    suite s{};
    s.name = "small";
    s.cfg = base_cfg(512u << 10);   // budget 3,376 lines
    s.seed = 0x5A11;
    hc_mix(s, 2048, 4, 5, FULL, Q8, Q8, 256, 0, -1, "mixer 2,048 x 4: tiles of 2 tokens (1,319 lines per token + 512)");
    hc_mix(s, 2048, 4, 3, HEAD, Q8, Q8, 256, 0, -1, "HEAD tiles");
    // blocks that fit half the budget alternate in the ring: a region laid out past its block (plan_hc.hpp hc_mix_layout) would overrun the next block
    hc_mix(s, 1024, 4, 7, FULL, Q8, Q8, 128, 0, -1, "mixer 1,024 x 4: blocks of 2 tokens alternate");
    hc_mix(s, 1024, 4, 7, FULL, Q8, Q8, 128, 1, -1, "the same, the next record's blocks follow");
    hc_mix(s, 1024, 4, 5, PRE, Q8, Q8, 128, 0, -1, "PRE_ONLY blocks alternate");
    hc_mix(s, 2048, 4, 5, PRE, Q8, Q8, 256, 0, -1, "PRE_ONLY tiles");
    hc_post(s, 2048, 4, 9, false, 0, -1, "combine: tiles of 4 tokens");
    ple_gate(s, 2048, 4, 7, false, 0, "PLE gate: tiles");
    ple_gate(s, 2048, 4, 7, true, 0, "PLE gate only: tiles");
    return s;
}

suite suite_special() {
    suite s{};
    s.name = "special";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0x57EC1A1;
    s.special = true;
    hc_post(s, 256, 4, 5, false, 0, -1, "combine specials");
    hc_post(s, 256, 4, 5, true, 0, -1, "combine specials, w given");
    ple_gate(s, 256, 4, 5, false, 0, "PLE gate specials");
    ple_gate(s, 256, 4, 5, true, 0, "PLE gate only specials");
    hc_mix(s, 256, 4, 3, PRE, Q8, Q8, 64, 0, -1, "PRE_ONLY specials (sigmoid, product, sum)");
    // The zero of the sums: with every x = -0 the products are -0 or +0 by the sign of the gamma (xn = FM(FM(x, c), w)) or of the gate, and a sum whose
    // four terms are -0 is -0 in HEAD (no leading +0) and +0 in FULL and PRE_ONLY (FA(p0, +0)).
    for (uint32_t fl : {FULL, HEAD, PRE}) {
        const int o = hc_mix(s, 256, 4, 2, fl, Q8, Q8, 64, 0, -1, fl == FULL ? "mixer FULL, x = -0" : fl == HEAD ? "mixer HEAD, x = -0" : "PRE_ONLY, x = -0");
        set_const(s, s.ops[size_t(o)].a[opl::hcmix::X], 0x80000000u);
    }
    // |s| below the clamp: s = +-(1e-5 1e-5 256 / 16) = 1.6e-9, so sqrt(max(|s|, 1e-6)) is the clamp's 1e-3 (not sqrt|s|), with the sign of s.
    for (uint32_t negb : {0u, 1u}) {
        const int o = ple_gate(s, 256, 4, 3, false, 0, "PLE gate with |s| below the clamp");
        set_const(s, s.ops[size_t(o)].a[opl::plegate::A], 0x3727C5ACu);
        set_const(s, s.ops[size_t(o)].a[opl::plegate::B], negb ? 0xB727C5ACu : 0x3727C5ACu);
    }
    return s;
}

// --- errors ---
struct err_case {
    const char * what;
    std::function<void(suite &)> make;
    uint32_t ret;
};
bool run_error(const err_case & c) {
    suite s{};
    s.name = c.what;
    s.cfg = base_cfg(512u << 10);
    s.seed = 0xE44;
    c.make(s);
    build(s);
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = "fixed";
    so.race = 2;
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    if (sim == nullptr) return false;
    fill(sim, s);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    if (ok) {
        const uint32_t a[7] = {s.opl_h, uint32_t(s.blob.size()), opl::LF_VERIFY_CRC, 0, 0, 0, 0};
        ok = fwh_launch(&h, uint32_t(fwh_kernel(&h, "graph")), a, 0) == 0;
    }
    CHECK(ok, "errors: %s: launch", c.what);
    if (ok) {
        const uint32_t st = fwh_status(&h), ret = uint32_t(fwh_ret(&h));
        CHECK(st == TSR_LCQ_R0_STATUS_KERNEL_ERR && ret == c.ret, "errors: %s: DONE status %u RET 0x%08x (expected 0x%08x)", c.what, st, ret, c.ret);
        const tsr_race_report * rr = nullptr;
        CHECK(tsr_sim_race_reports(sim, &rr) == 0, "errors: %s: race reports", c.what);
        printf("errors: %s: status %u RET 0x%08x\n", c.what, st, ret);
    }
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

int errors_main() {
    const uint32_t BAD = opl::RET_BAD_RECORD, SCR = opl::RET_SCRATCH;
    auto patch = [](suite & s, uint32_t w, uint32_t v) { s.ops.back().a[w] = v; };
    namespace hm = opl::hcmix;
    namespace hp = opl::hcpost;
    namespace pg = opl::plegate;
    std::vector<err_case> cases = {
        {"HC_MIX n_embd not a multiple of 16", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::N_EMBD, 250); }, BAD},
        {"HC_MIX hc 1", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::HC, 1); }, BAD},
        {"HC_MIX hc 17", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::HC, 17); }, BAD},
        {"HC_MIX T 0", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::T, 0); }, BAD},
        {"HC_MIX unknown flag", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::FLAGS, 4); }, BAD},
        {"HC_MIX HEAD and PRE_ONLY", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::FLAGS, 3); }, BAD},
        {"HC_MIX kind flags", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); s.ops.back().kflags = 1; }, BAD},
        {"HC_MIX N_DOWN not N_LO + hc", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::N_DOWN, 64); }, BAD},
        {"HC_MIX HEAD with an inject handle", [&](suite & s) { hc_mix(s, 256, 4, 1, HEAD, Q8, Q8, 64); patch(s, hm::INJ, 0x10000000u); }, BAD},
        {"HC_MIX FULL without an inject handle", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::INJ, NONE); }, BAD},
        {"HC_MIX reserved lo weight", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::W_UP_LO, 0u); }, BAD},
        {"HC_MIX bad format", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::FMT_UP, 2); }, BAD},
        {"HC_MIX N_LO below the block", [&](suite & s) { hc_mix(s, 256, 4, 1, FULL, Q8, Q8, 64); patch(s, hm::N_LO, 16); }, BAD},
        {"HC_MIX overlapping dst rows", [&](suite & s) { hc_mix(s, 256, 4, 3, FULL, Q8, Q8, 64); patch(s, hm::DST_STRIDE, 3); }, BAD},
        {"HC_MIX PRE_ONLY with a weight", [&](suite & s) { hc_mix(s, 256, 4, 1, PRE, Q8, Q8, 64); patch(s, hm::W_UP, 7); }, BAD},
        {"HC_MIX one token larger than the ring (SCRATCH)", [&](suite & s) { hc_mix(s, 2048, 16, 1, FULL, Q8, Q8, 256); }, SCR},
        {"HC_POST n_embd 0", [&](suite & s) { hc_post(s, 256, 4, 1, false); patch(s, hp::N_EMBD, 0); }, BAD},
        {"HC_POST hc 0", [&](suite & s) { hc_post(s, 256, 4, 1, false); patch(s, hp::HC, 0); }, BAD},
        {"HC_POST unknown flag", [&](suite & s) { hc_post(s, 256, 4, 1, false); patch(s, hp::FLAGS, 2); }, BAD},
        {"HC_POST kind flags", [&](suite & s) { hc_post(s, 256, 4, 1, false); s.ops.back().kflags = 1; }, BAD},
        {"HC_POST overlapping dst rows", [&](suite & s) { hc_post(s, 256, 4, 3, false); patch(s, hp::DST_STRIDE, 3); }, BAD},
        {"HC_POST row larger than the ring (SCRATCH)", [&](suite & s) { hc_post(s, 16u * 800u, 4, 1, false); }, SCR},
        {"PLE_GATE n_embd 0", [&](suite & s) { ple_gate(s, 256, 4, 1, false); patch(s, pg::N, 0); }, BAD},
        {"PLE_GATE gate only with a value", [&](suite & s) { ple_gate(s, 256, 4, 1, true); patch(s, pg::VALUE, 0x10000000u); }, BAD},
        {"PLE_GATE value missing", [&](suite & s) { ple_gate(s, 256, 4, 1, false); patch(s, pg::VALUE, NONE); }, BAD},
        {"PLE_GATE unknown flag", [&](suite & s) { ple_gate(s, 256, 4, 1, false); patch(s, pg::FLAGS, 2); }, BAD},
        {"PLE_GATE kind flags", [&](suite & s) { ple_gate(s, 256, 4, 1, false); s.ops.back().kflags = 1; }, BAD},
        {"PLE_GATE overlapping dst rows", [&](suite & s) { ple_gate(s, 256, 4, 3, false); patch(s, pg::DST_STRIDE, 3); }, BAD},
        {"PLE_GATE row larger than the ring (SCRATCH)", [&](suite & s) { ple_gate(s, 16u * 500u, 4, 1, false); }, SCR},
    };
    for (const auto & c : cases) run_error(c);
    return test_finish("fw_hc_rv errors");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s IMAGE suite|errors [--tmax N] [--scheds N] [--only K]\n", argv[0]);
        return 2;
    }
    g_image = argv[1];
    if (FILE * f = fopen(g_image, "rb")) fclose(f);
    else {
        printf("%s: no image %s: skipped\n", argv[0], g_image);
        return 77;
    }
    const std::string mode = argv[2];
    uint32_t n_sched = 4;
    int only = -1;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--scheds") && i + 1 < argc) n_sched = uint32_t(atoi(argv[++i]));
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tmax") && i + 1 < argc) g_tmax = uint32_t(atoi(argv[++i]));
    }
    if (mode == "errors") return errors_main();
    if (mode != "suite") {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    suite (*suites[])() = {suite_decode, suite_prefill, suite_small, suite_special};
    for (int k = 0; k < 4; ++k) {
        if (only >= 0 && only != k) continue;
        suite s = suites[k]();
        run_scheds(s, n_sched);
    }
    return test_finish("fw_hc_rv");
}
