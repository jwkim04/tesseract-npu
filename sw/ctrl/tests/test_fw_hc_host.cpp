// test_fw_hc_host.cpp — fw_kernels_hc_host: the planners of HC_MIX, HC_POST and PLE_GATE (sw/ctrl/include/tsr/plan_hc.hpp; docs/design/
// 06-software-verification.md "SW" §7.5, SW-122, SW-123) against their rules, compiled for the host under ASan + UBSan. The kernels run in
// fw_kernels_hc_rv_*; this test needs no simulator.
//
//   1. refusals: the records the planner header lists as BAD_RECORD (an unknown flag, n not a multiple of 16, hc or T out of range, HEAD with
//      PRE_ONLY, the handles of the modes, formats, K and N_LO limits, N_DOWN, overlapping rows, no VU in caps) and RET_SCRATCH when one token
//      does not fit the budget;
//   2. on a grid of shapes (the Qwen4 mixer's, small ones, both weight formats, T 1 .. 600, the U200 budget, a small budget and a 1 MiB-line one):
//      the tiling invariants (tile_rows <= T, n_tiles = ceil(T / tile_rows), KP_ONE_TILE, a block within the budget and within half of it unless
//      one token needs more, the largest tile for that rule), and the figures the kernels read (row_lines, aux of HC_MIX);
//   3. the layout of an HC_MIX block (hc_mix_layout_of): the regions in order without overlap, every region inside the block, the block of the
//      layout = the scratch_lines of the plan (a region past the planner's block would overrun the next ring block), for every mode, format and
//      tile of the grid.
// Exit 0 / 1.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "tsr/opl.hpp"
#include "tsr/plan.hpp"

namespace {

namespace opl = tsr::opl;
namespace pl = tsr::plan;

int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            ++g_fail;                                                             \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
        }                                                                         \
    } while (0)

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

pl::plan_limits limits(uint32_t budget) {
    pl::plan_limits l = pl::LIMITS_U200;
    l.budget = budget;
    return l;
}

opl::hc_mix_args mix_args(uint32_t n, uint32_t hc, uint32_t n_lo, uint32_t T, uint32_t mode, uint32_t fd, uint32_t fu) {
    opl::hc_mix_args a{};
    const uint32_t none = opl::HANDLE_NONE;
    a.dst = 0x100; a.dst_stride = n / 16u; a.x = 0x200; a.x_stride = hc * (n / 16u); a.eps = 0x358637bdu; a.s_down = a.s_pre = 0x3e800000u; a.inv_n = 0x3b800000u;
    a.n_embd = n; a.hc = hc; a.t = T; a.flags = mode;
    a.w_down_lo = a.w_up_lo = none;
    if (mode == opl::hcmix::FLAG_PRE_ONLY) {
        a.w_norm = a.w_down = a.w_up = a.inj = none;
        a.gate = 0x300; a.gate_stride = hc * (n / 16u);
        return a;
    }
    a.w_norm = 0x400; a.w_down = 0x10; a.fmt_down = fd; a.w_up = 0x20; a.fmt_up = fu; a.n_lo = n_lo;
    a.n_down = mode == opl::hcmix::FLAG_HEAD ? n_lo : n_lo + hc;
    a.inj = mode == opl::hcmix::FLAG_HEAD ? none : 0x500;
    a.inj_stride = 1u;
    a.gate = none;
    return a;
}
opl::hc_post_args post_args(uint32_t n, uint32_t hc, uint32_t T, uint32_t flags) {
    opl::hc_post_args a{};
    a.dst = 0x100; a.dst_stride = hc * (n / 16u); a.res = 0x200; a.res_stride = hc * (n / 16u); a.x = 0x300; a.x_stride = n / 16u; a.inj = 0x400; a.inj_stride = 1u;
    a.n_embd = n; a.hc = hc; a.t = T; a.s_post = 0x40000000u; a.flags = flags;
    return a;
}
opl::ple_gate_args ple_args(uint32_t n, uint32_t hc, uint32_t T, bool gate_only) {
    opl::ple_gate_args a{};
    const uint32_t hl = hc * (n / 16u);
    a.dst = 0x100; a.dst_stride = gate_only ? 1u : hl; a.a = 0x200; a.a_stride = hl; a.b = 0x300; a.b_stride = hl;
    a.value = gate_only ? opl::HANDLE_NONE : 0x400; a.value_stride = n / 16u;
    a.n = n; a.hc = hc; a.t = T; a.scale = 0x3d000000u; a.clamp_min = 0x358637bdu; a.flags = gate_only ? opl::plegate::FLAG_GATE_ONLY : 0u;
    return a;
}

template <class A> pl::kind_plan run(uint32_t kind, const A & a, uint32_t n_args, const pl::plan_limits & l) {
    uint32_t w[32] = {};
    opl::put_args(a, w);
    pl::kind_plan kp{};
    pl::plan_kind(l, kind, w, n_args, &kp);
    return kp;
}
pl::kind_plan run_mix(const opl::hc_mix_args & a, const pl::plan_limits & l = pl::LIMITS_U200) { return run(opl::K_HC_MIX, a, opl::hcmix::NARGS, l); }
pl::kind_plan run_post(const opl::hc_post_args & a, const pl::plan_limits & l = pl::LIMITS_U200) { return run(opl::K_HC_POST, a, opl::hcpost::NARGS, l); }
pl::kind_plan run_ple(const opl::ple_gate_args & a, const pl::plan_limits & l = pl::LIMITS_U200) { return run(opl::K_PLE_GATE, a, opl::plegate::NARGS, l); }

// The tile rule: the largest tt <= min(T, cap, 65,535) whose block (shared + tt lpt) fits half the budget, else whatever fits the whole budget.
uint32_t want_tile(uint32_t T, uint32_t shared, uint32_t lpt, uint32_t budget, uint32_t cap) {
    uint32_t t = budget > 2u * shared ? ((budget >> 1) - shared) / lpt : 0u;
    if (t == 0u) t = (budget - shared) / lpt;
    if (t > T) t = T;
    if (t > cap) t = cap;
    return t;
}
void check_tiling(const pl::kind_plan & kp, uint32_t T, uint32_t shared, uint32_t lpt, uint32_t cap, uint32_t budget, uint32_t L) {
    CHECK(kp.status == opl::RET_OK);
    CHECK(kp.row_lines == L);
    CHECK(kp.tile_rows >= 1u && kp.tile_rows <= T && kp.tile_rows <= cap);
    CHECK(kp.tile_rows == want_tile(T, shared, lpt, budget, cap));
    CHECK(kp.n_tiles == ceil_div(T, kp.tile_rows));
    CHECK(((kp.flags & pl::KP_ONE_TILE) != 0u) == (kp.n_tiles == 1u));
    CHECK(kp.scratch_lines == shared + kp.tile_rows * lpt && kp.scratch_lines <= budget);
    CHECK(kp.aux[0] == lpt);
}

void test_refusals() {
    namespace hm = opl::hcmix;
    const uint32_t BAD = opl::RET_BAD_RECORD, F = hm::FLAG_HEAD;
    CHECK(run_mix(mix_args(256, 4, 64, 1, 0, pl::FMT_Q8_0, pl::FMT_Q8_0)).status == opl::RET_OK);
    CHECK(run_mix(mix_args(256, 4, 64, 1, F, pl::FMT_Q8_0, pl::FMT_Q8_0)).status == opl::RET_OK);
    CHECK(run_mix(mix_args(256, 4, 0, 1, hm::FLAG_PRE_ONLY, 0, 0)).status == opl::RET_OK);
    {
        pl::plan_limits novu = pl::LIMITS_U200;
        novu.caps &= ~pl::CAPS_VU;
        CHECK(run_mix(mix_args(256, 4, 64, 1, 0, 0, 0), novu).status == BAD);
        CHECK(run_post(post_args(256, 4, 1, 0), novu).status == BAD);
        CHECK(run_ple(ple_args(256, 4, 1, false), novu).status == BAD);
    }
    auto a = mix_args(256, 4, 64, 1, 0, pl::FMT_Q8_0, pl::FMT_Q8_0);
    auto bad = [&](auto edit) {
        auto b = a;
        edit(b);
        return run_mix(b).status == BAD;
    };
    CHECK(bad([](auto & b) { b.flags = 4u; }));                                  // an unknown flag
    CHECK(bad([](auto & b) { b.flags = 3u; }));                                  // HEAD and PRE_ONLY
    CHECK(bad([](auto & b) { b.n_embd = 250u; }));                               // n not a multiple of 16
    CHECK(bad([](auto & b) { b.n_embd = 0u; }));
    CHECK(bad([](auto & b) { b.hc = 1u; }));                                     // a mixer mixes at least two streams
    CHECK(bad([](auto & b) { b.hc = 17u; }));                                    // more than one line of streams
    CHECK(bad([](auto & b) { b.t = 0u; }));
    CHECK(bad([](auto & b) { b.w_down_lo = 0x30u; }));                           // reserved words
    CHECK(bad([](auto & b) { b.w_up_lo = 0x30u; }));
    CHECK(bad([](auto & b) { b.gate = 0x30u; }));                                // FULL has no gate
    CHECK(bad([](auto & b) { b.w_norm = opl::HANDLE_NONE; }));
    CHECK(bad([](auto & b) { b.w_down = opl::HANDLE_NONE; }));
    CHECK(bad([](auto & b) { b.w_up = opl::HANDLE_NONE; }));
    CHECK(bad([](auto & b) { b.fmt_down = 7u; }));
    CHECK(bad([](auto & b) { b.fmt_up = 7u; }));
    CHECK(bad([](auto & b) { b.n_lo = 72u; }));                                  // not a multiple of the format's block
    CHECK(bad([](auto & b) { b.n_lo = 16u; }));                                  // below 32
    CHECK(bad([](auto & b) { b.n_down = 64u; }));                                // N_LO without the inject words
    CHECK(bad([](auto & b) { b.inj = opl::HANDLE_NONE; }));                      // FULL stores the inject words
    CHECK(bad([](auto & b) { b.fmt_up = pl::FMT_Q4_K; }));                       // N_LO = 64 is not a multiple of 256
    CHECK(bad([](auto & b) { b.t = 4u; b.dst_stride = 15u; }));                  // overlapping rows (L = 16)
    CHECK(!bad([](auto & b) { b.t = 4u; b.dst_stride = 16u; }));
    CHECK(bad([](auto & b) { b.t = 4u; b.inj_stride = 0u; }));
    {
        auto h = mix_args(256, 4, 64, 1, F, pl::FMT_Q8_0, pl::FMT_Q8_0);
        h.inj = 0x500u;
        CHECK(run_mix(h).status == BAD);                                         // HEAD has no inject
        h = mix_args(256, 4, 64, 1, hm::FLAG_PRE_ONLY, 0, 0);
        h.gate = opl::HANDLE_NONE;
        CHECK(run_mix(h).status == BAD);                                         // PRE_ONLY needs the gate
        h = mix_args(256, 4, 64, 1, hm::FLAG_PRE_ONLY, 0, 0);
        h.w_norm = 0x40u;
        CHECK(run_mix(h).status == BAD);
    }
    // K = hc n beyond K_MAX, n_lo beyond K_MAX
    CHECK(run_mix(mix_args(4096, 8, 64, 1, 0, pl::FMT_Q8_0, pl::FMT_Q8_0)).status == opl::RET_OK);   // K = 32,768 is K_MAX: allowed
    CHECK(run_mix(mix_args(4112, 8, 64, 1, 0, pl::FMT_Q8_0, pl::FMT_Q8_0)).status == BAD);   // K = 32,896 > K_MAX
    // one token does not fit the budget: SCRATCH (n = 8192, hc = 16: the streams alone are 8,192 lines)
    CHECK(run_post(post_args(8192, 16, 1, 0), limits(8192u)).status == opl::RET_SCRATCH);
    CHECK(run_ple(ple_args(8192, 16, 1, false), limits(8192u)).status == opl::RET_SCRATCH);
    CHECK(run_mix(mix_args(256, 4, 64, 1, 0, pl::FMT_Q8_0, pl::FMT_Q8_0), limits(64u)).status == opl::RET_SCRATCH);

    namespace hp = opl::hcpost;
    auto p = post_args(256, 4, 1, 0);
    auto pbad = [&](auto edit) {
        auto b = p;
        edit(b);
        return run_post(b).status == BAD;
    };
    CHECK(pbad([](auto & b) { b.flags = 2u; }));
    CHECK(pbad([](auto & b) { b.n_embd = 8u; }));
    CHECK(pbad([](auto & b) { b.hc = 0u; }));
    CHECK(pbad([](auto & b) { b.hc = 17u; }));
    CHECK(pbad([](auto & b) { b.t = 0u; }));
    CHECK(pbad([](auto & b) { b.t = 3u; b.dst_stride = 63u; }));                 // rows of 4 L = 64 lines, 63 apart
    CHECK(!pbad([](auto & b) { b.t = 3u; b.dst_stride = 64u; }));
    CHECK(pbad([](auto & b) { b.t = 3u; b.inj_stride = 0u; }));
    CHECK(run_post(post_args(256, 4, 1, hp::FLAG_POST)).status == opl::RET_OK);
    CHECK(run_post(post_args(256, 1, 5, 0)).status == opl::RET_OK);               // hc = 1 is a plain residual
    CHECK(pbad([](auto & b) { b.n_embd = 16u * 70000u; }));                       // L beyond the VU's stride field

    namespace pg = opl::plegate;
    auto g = ple_args(256, 4, 1, false);
    auto gbad = [&](auto edit) {
        auto b = g;
        edit(b);
        return run_ple(b).status == BAD;
    };
    CHECK(gbad([](auto & b) { b.flags = 2u; }));
    CHECK(gbad([](auto & b) { b.n = 100u; }));
    CHECK(gbad([](auto & b) { b.hc = 17u; }));
    CHECK(gbad([](auto & b) { b.t = 0u; }));
    CHECK(gbad([](auto & b) { b.value = opl::HANDLE_NONE; }));                    // a value, or FLAG_GATE_ONLY
    CHECK(gbad([](auto & b) { b.flags = pg::FLAG_GATE_ONLY; }));                  // GATE_ONLY has no value
    CHECK(gbad([](auto & b) { b.t = 2u; b.dst_stride = 63u; }));
    CHECK(!gbad([](auto & b) { b.t = 2u; b.dst_stride = 64u; }));
    CHECK(run_ple(ple_args(256, 4, 3, true)).status == opl::RET_OK);
    auto go = ple_args(256, 4, 3, true);
    go.dst_stride = 0u;
    CHECK(run_ple(go).status == BAD);
}

void test_grid() {
    const uint32_t budgets[] = { 60144u, 8192u, 2048u };
    const uint32_t shapes[][3] = { { 2048u, 4u, 256u }, { 256u, 4u, 64u }, { 256u, 3u, 32u }, { 128u, 2u, 64u }, { 512u, 8u, 64u } };
    for (uint32_t budget : budgets) {
        const pl::plan_limits l = limits(budget);
        for (const auto & sh : shapes) {
            const uint32_t n = sh[0], hc = sh[1], n_lo = sh[2], L = n / 16u, hl = hc * L;
            for (uint32_t T : { 1u, 2u, 5u, 8u, 9u, 64u, 600u }) {
                {                                                                  // HC_POST
                    const uint32_t lpt = hl + L + 1u;
                    const pl::kind_plan kp = run_post(post_args(n, hc, T, 0), l);
                    if (lpt > budget) CHECK(kp.status == opl::RET_SCRATCH);
                    else check_tiling(kp, T, 0u, lpt, T, budget, L);
                }
                {                                                                  // PLE_GATE and its gate-only form
                    for (bool go : { false, true }) {
                        const uint32_t lpt = 2u * hl + (go ? 0u : L) + 2u;
                        const pl::kind_plan kp = run_ple(ple_args(n, hc, T, go), l);
                        if (lpt > budget) CHECK(kp.status == opl::RET_SCRATCH);
                        else check_tiling(kp, T, 0u, lpt, T, budget, L);
                    }
                }
                for (uint32_t mode : { 0u, opl::hcmix::FLAG_HEAD, opl::hcmix::FLAG_PRE_ONLY }) {   // HC_MIX
                    for (uint32_t fmt : { pl::FMT_Q8_0, pl::FMT_Q4_K }) {
                        const bool q4 = fmt == pl::FMT_Q4_K;
                        if (q4 && (n_lo & 255u) != 0u && mode != opl::hcmix::FLAG_PRE_ONLY) continue;      // not a plannable form
                        if (q4 && (hl * 16u & 255u) != 0u) continue;
                        const opl::hc_mix_args a = mix_args(n, hc, n_lo, T, mode, fmt, fmt);
                        uint32_t w[opl::hcmix::NARGS];
                        opl::put_args(a, w);
                        pl::hc_mix_layout q1{};
                        const bool ok1 = pl::hc_mix_layout_of(w, 1u, &q1);
                        const pl::kind_plan kp = run_mix(a, l);
                        CHECK(ok1);
                        if (!ok1) continue;
                        if (q1.shared + q1.lpt > budget) {
                            CHECK(kp.status == opl::RET_SCRATCH);
                            continue;
                        }
                        check_tiling(kp, T, q1.shared, q1.lpt, mode == opl::hcmix::FLAG_PRE_ONLY ? T : l.t_max, budget, L);
                        if (mode != opl::hcmix::FLAG_PRE_ONLY) {
                            CHECK(kp.aux[1] == q1.qa_down && kp.aux[2] == q1.qa_up && kp.aux[3] == q1.y_lines);
                            CHECK(kp.tile_rows <= l.t_max);
                        }
                        // the layout of the tile's block, for tt = 1 and the planned tile: in order, inside the block, the block as planned
                        for (uint32_t tt : { 1u, kp.tile_rows, 8u }) {
                            pl::hc_mix_layout q{};
                            CHECK(pl::hc_mix_layout_of(w, tt, &q));
                            CHECK(q.shared == q1.shared && q.lpt == q1.lpt);
                            CHECK(q.total == q.shared + tt * q.lpt);
                            uint32_t at = 0u;
                            auto region = [&](uint32_t first, uint32_t stride, uint32_t lines) {      // tt rows of `lines` lines, `stride` apart
                                CHECK(first >= at);
                                CHECK(stride >= lines);
                                at = first + (tt - 1u) * stride + lines;
                                CHECK(at <= q.total);
                            };
                            if (mode == opl::hcmix::FLAG_PRE_ONLY) {
                                region(q.xn, q.xn_s, hl);
                                region(q.gate, q.gate_s, hl);
                                region(q.out, q.out_s, L);
                            } else {
                                CHECK(q.w == 0u);
                                at = hl;                                           // the norm weight, once per tile
                                region(q.xn, q.xn_s, hl);
                                region(q.v, q.v_s, 1u);
                                region(q.qa1, q.qa1_s, q.qa_down);
                                region(q.y, q.y_s, q.y_lines);
                                region(q.qa2, q.qa2_s, q.qa_up);
                                region(q.gate, q.gate_s, hl);
                                region(q.out, q.out_s, L);
                            }
                            CHECK(at == q.total);                                  // no line of the block unused or missing
                        }
                    }
                }
            }
        }
    }
    // the largest tile: one more token than the planned tile would not fit half the budget (when the whole tile fits half of it)
    {
        const opl::hc_post_args a = post_args(2048u, 4u, 600u, 0);
        const pl::kind_plan kp = run_post(a, pl::LIMITS_U200);
        const uint32_t lpt = 4u * 128u + 128u + 1u;
        CHECK(kp.tile_rows == (pl::LIMITS_U200.budget / 2u) / lpt && (kp.tile_rows + 1u) * lpt > pl::LIMITS_U200.budget / 2u);
    }
}

}  // namespace

int main() {
    test_refusals();
    test_grid();
    if (g_fail != 0) {
        fprintf(stderr, "test_fw_hc_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test_fw_hc_host: OK\n");
    return 0;
}
