// test_fw_moe_rv.cpp — fw_kernels_moe_rv*: the MoE kinds MOE_ROUTE (0x1E) and MUL_MAT_ID (0x1F)
// (sw/ctrl/kernels/k_moe.cpp, SW §7.5, SW-60 to SW-65) in the RISC-V image on tsr_rv, launched through the
// `graph` executor (docs/design/06-software-verification.md §10.2: per kind, 8 schedules, race fatal,
// outputs bit-exact against the references).
//
//   test_fw_moe_rv IMAGE suite [--scheds N]
//       op lists launched under the fixed schedule and 7 random ones with TSR_SIM_RACE fatal:
//       route    MOE_ROUTE of 128 experts / 8 used and of 64 / 4, T = 1 .. 140 (tiles of 64, a partial
//                last tile, dense and strided ids rows, strided logits rows), logits with equal values
//                (the tie rule), a NaN row, an inf row, one expert far above the rest
//       mmid     MUL_MAT_ID: the gate-up form (one x row shared by the slots, Q4_K) and the down form (one
//                x row per slot, Q8_0, scale table), 16 experts, 4 and 8 used, T = 1 .. 9, ids written by
//                the host and by a MOE_ROUTE of the same list (the dependency), K and N not multiples of 16
//                lines, more tokens than one ids chunk, a 512 KiB SPM
//       mmid_group_t*  the grouped path (SW-62, SW-66; T_MAX 8, 4, 3 and 1 = the per-token path): T = 2, 3, 5, 9, 37
//                      and 70 (several ids chunks), routings uniform / skewed / every pair on one expert / every
//                      pair on its own expert / the same expert twice in a token / experts above 256 (they run
//                      alone), shared and per-slot x, with and without the scale table, padded rows, ids from a
//                      MOE_ROUTE of the list, one slot (k = 1)
//       mmid_small_spm further: 4,096 experts with a table on a 512 KiB SPM (the pending table does not fit at
//                      T_MAX 8: the per-token path; at T_MAX 4 it fits the one-tile block exactly), and an SPM whose
//                      ring holds a little over two full tiles (a tile that has no room beside the held one)
//       Every output (ids lines, packed weights, dst rows) is compared bit for bit with the references
//       (sw/ctrl/ref/moe_ref.cpp on a twin simulator), DONE must be OK / RET 0, the SW §4.7 observables
//       must be equal under every schedule, and the written DRAM must be exactly the output ranges.
//   test_fw_moe_rv IMAGE errors
//       an expert number outside [0, N_EXPERT) or negative (also as the first, a middle and the last pair of a
//       grouped record) ends the launch with TILE_ERR on the MUL_MAT_ID (RET = op + 1), a refused MOE_ROUTE / MUL_MAT_ID record ends it with BAD_RECORD.
//   test_fw_moe_rv IMAGE aging
//       the clear point of the dispatcher under the runtime's R9 (CC §8.3, SW-144): one list of grouped MUL_MAT_ID
//       records launched eight times with the counters aged between launches (the simulator's internal hooks,
//       tsr_sim_int.h: a skip of 2e7 pushes before every launch, one of nearly 2^27 at once, the edge of R9's 2^24 rule),
//       started near the 2^28 wrap, at the card's values and near the 2^32 wrap of ISSUE_PIDX, and the card's failing
//       replay (its counters at the open, the per-unit pushes of its session): every launch OK with the reference's
//       outputs, the extra QCLEARs exactly R9's rule, R9's log of a launch beyond the limit exactly where it belongs.
//       A control with a skip of 2^27 + 10 before the first launch ends it with BAD_DEP (the trigger works) and the next
//       launch is clean. It fails with a runtime that QCLEARs only after an error.
// Exit 0 when everything passed, 1 on a failure, 77 (skipped) when the image is missing.
#undef _GNU_SOURCE
#include "test_sim_obs.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "../ref/fw_sim_host.hpp"
#include "../ref/moe_ref.hpp"
#include "tsr/opl.hpp"
#include "tsr/plan.hpp"
#include "tsr_race.h"
#include "tsr_sim_int.h"
#include "tsr_ref_vu.h"

namespace {

namespace mr = tsr::opl::moer;
namespace mi = tsr::opl::mmid;
constexpr uint32_t NONE = tsr::opl::HANDLE_NONE;
constexpr uint64_t LINE = 64u;

uint32_t H(uint32_t ch, uint64_t beat) { return (ch << 28) | uint32_t(beat & 0x0FFFFFFFu); }

const char * g_image = nullptr;
double g_logit_scale = 2.0;          // the standard deviation of the host logits (perf mode sets it)

// ---------------------------------------------------------------------------
// The list: records, host data, expected written ranges
// ---------------------------------------------------------------------------
struct rec {
    uint32_t kind;
    uint32_t a[17];
    std::vector<uint32_t> deps;
    uint32_t index = 0;
};

struct suite {
    const char * name;
    tsr_config cfg;
    std::vector<rec> recs;
    std::vector<std::function<void(tsr_sim *, rng_t *)>> fills;   // host data, in order
    uint64_t seed;
    std::vector<uint8_t> blob;
    uint32_t opl_h = H(0, 0x40000u);
};

struct alloc {
    uint64_t io[4] = { 0x4000000u / 64u, 0x1000000u / 64u, 0x1000000u / 64u, 0x1000000u / 64u };
    uint64_t w = 0x20000000u / 64u;
    uint64_t take(uint32_t ch, uint64_t beats) { const uint64_t b = io[ch]; io[ch] += (beats + 63u) & ~63ull; return b; }
};

tsr_config base_cfg(uint32_t spm_bytes) {
    tsr_config c = TSR_CONFIG_U200;
    c.t_max = 8;
    c.spm_bytes = spm_bytes;
    c.ch_bytes = 1ull << 30;
    c.caps = TSR_SIM_CAPS_IMPLEMENTED;
    return c;
}

// n_expert experts of N x K weights at w_off, expert e at w_off + e * stride (the per-channel expert stride).
void put_experts(tsr_sim * sim, rng_t * r, uint32_t fmt, uint32_t N, uint32_t K, uint64_t w_off, uint32_t n_expert) {
    const size_t row_bytes = size_t(K / tsr_fmt_block_size(fmt)) * tsr_fmt_ggml_block_bytes(fmt);
    std::vector<uint8_t> blk(row_bytes);
    const uint32_t C = tsr_sim_config(sim)->num_ch;
    const uint64_t stride = tsr_tensor_ch_beats(fmt, N, K, C);
    for (uint32_t e = 0; e < n_expert; ++e)
        for (uint32_t n = 0; n < N; ++n) {
            gen_row_blocks(r, fmt, K, blk.data());
            uint32_t ch;
            uint64_t off;
            tsr_row_location(fmt, N, K, C, n, &ch, &off);
            tsr_repack_row(fmt, blk.data(), K, tsr_sim_dram(sim, ch) + (w_off + e * stride + off) * LINE);
        }
}

void put_f32_rows(tsr_sim * sim, rng_t * r, uint32_t h, uint32_t rows, uint32_t stride, uint32_t n, double scale) {
    std::vector<float> x(n);
    for (uint32_t t = 0; t < rows; ++t) {
        for (uint32_t i = 0; i < n; ++i) x[i] = float(rng_normal(r) * scale);
        put_f32_le(tsr_sim_dram(sim, h >> 28) + (uint64_t(h & 0x0FFFFFFFu) + uint64_t(t) * stride) * LINE, x.data(), n);
    }
}
void put_words(tsr_sim * sim, uint32_t h, const std::vector<uint32_t> & w) {
    std::vector<uint8_t> b(w.size() * 4);
    for (size_t i = 0; i < w.size(); ++i)
        for (int k = 0; k < 4; ++k) b[4 * i + size_t(k)] = uint8_t(w[i] >> (8 * k));
    tsr_sim_dram_write(sim, h >> 28, uint64_t(h & 0x0FFFFFFFu) * LINE, b.data(), b.size());
}

tsr::ref::dram_view view_of(tsr_sim * sim, std::vector<uint8_t *> & chp) {
    const tsr_config * c = tsr_sim_config(sim);
    chp.resize(c->num_ch);
    for (uint32_t i = 0; i < c->num_ch; ++i) chp[i] = tsr_sim_dram(sim, i);
    return tsr::ref::dram_view{chp.data(), c->num_ch, c->ch_bytes};
}

// The DRAM beats a record writes (what its STs cover).
void add_ranges(std::vector<ival_t> & v, const rec & r) {
    auto line = [&](uint32_t h, uint64_t off, uint64_t n) {
        const uint64_t lo = (h & 0x0FFFFFFFu) + off;
        v.push_back(ival_t{h >> 28, lo, lo + n});
    };
    if (r.kind == tsr::opl::K_MOE_ROUTE) {
        const uint32_t k = r.a[mr::N_USED], T = r.a[mr::T];
        for (uint32_t t = 0; t < T; ++t) line(r.a[mr::IDS], uint64_t(t) * r.a[mr::IDS_STRIDE], 1);
        line(r.a[mr::W], 0, tsr::plan::vu_lines(T * k));
    } else {
        const uint32_t nu = r.a[mi::N_USED], T = r.a[mi::T], yl = (r.a[mi::N] + 15u) / 16u;
        if ((r.a[mi::FLAGS] & mi::FLAG_FOLD) != 0u) line(r.a[mi::DST], 0, yl);       // FOLD: the sum, one row
        else for (uint32_t i = 0; i < T * nu; ++i) line(r.a[mi::DST], uint64_t(i) * r.a[mi::DST_STRIDE], yl);
    }
}
std::vector<ival_t> merged(std::vector<ival_t> v) {
    std::sort(v.begin(), v.end(), [](const ival_t & a, const ival_t & b) { return a.ch != b.ch ? a.ch < b.ch : a.lo < b.lo; });
    std::vector<ival_t> m;
    for (const auto & x : v) {
        if (!m.empty() && m.back().ch == x.ch && x.lo <= m.back().hi) m.back().hi = std::max(m.back().hi, x.hi);
        else m.push_back(x);
    }
    return m;
}

void build_list(suite & s) {
    tsr::opl::writer w(tsr::opl::F_STOP_ON_ERROR, 0x300E);
    for (auto & r : s.recs) {
        if (r.kind == tsr::opl::K_MOE_ROUTE) {
            r.index = w.add(r.kind, r.a, mr::NARGS, r.deps.data(), uint32_t(r.deps.size()));
        } else {
            r.index = w.add(r.kind, r.a, mi::NARGS, r.deps.data(), uint32_t(r.deps.size()));
        }
    }
    s.blob = w.finish();
    CHECK(w.ok() && !s.blob.empty(), "%s: OPL writer: %s", s.name, w.error());
}

void fill(tsr_sim * sim, suite & s) {
    rng_t r = { s.seed };
    for (auto & f : s.fills) f(sim, &r);
    tsr_sim_dram_write(sim, s.opl_h >> 28, uint64_t(s.opl_h & 0x0FFFFFFFu) * LINE, s.blob.data(), s.blob.size());
}

// The outputs of the references: a twin simulator filled the same way, the records applied in order.
// Returns the bytes of every output range of every record (in the order of add_ranges).
bool expected(suite & s, std::vector<std::vector<uint8_t>> * out) {
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = "fixed";
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    CHECK(sim != nullptr, "%s: reference simulator", s.name);
    if (sim == nullptr) return false;
    fill(sim, s);
    std::vector<uint8_t *> chp;
    const tsr::ref::dram_view v = view_of(sim, chp);
    bool ok = true;
    for (auto & r : s.recs) {
        const int st = r.kind == tsr::opl::K_MOE_ROUTE ? tsr::ref::moe_route_ref(v, r.a) : tsr::ref::mul_mat_id_ref(v, r.a, 4);
        CHECK(st == tsr::ref::MM_OK, "%s: reference of op %u failed (%d)", s.name, r.index, st);
        ok = ok && st == tsr::ref::MM_OK;
    }
    // the bytes of every output range after the whole list (the DUT's DRAM is compared at the end; a later record may overwrite the
    // ids and weights tensors of an earlier one, as the allocator reuses them from layer to layer)
    for (auto & r : s.recs) {
        std::vector<ival_t> rg;
        add_ranges(rg, r);
        for (const ival_t & x : rg) out->push_back(std::vector<uint8_t>(v.ch[x.ch] + x.lo * LINE, v.ch[x.ch] + x.hi * LINE));
    }
    tsr_sim_destroy(sim);
    return ok;
}

struct run_obs {
    obs o;
    uint32_t done[7];
};

bool run_suite(suite & s, const char * sched, const std::vector<std::vector<uint8_t>> & want, run_obs * out) {
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = sched;
    so.race = 2;
    so.threads = 4;
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    CHECK(sim != nullptr, "%s: simulator", s.name);
    if (sim == nullptr) return false;
    fill(sim, s);
    obs_attach(&out->o, sim);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    CHECK(ok, "%s [%s]: boot", s.name, sched);
    const int gi = ok ? fwh_kernel(&h, "graph") : -1;
    CHECK(!ok || gi >= 0, "%s: no graph kernel in the image", s.name);
    if (ok && gi >= 0) {
        const uint32_t a[7] = { s.opl_h, uint32_t(s.blob.size()), tsr::opl::LF_VERIFY_CRC, 0, 0, 0, 0 };
        ok = fwh_launch(&h, uint32_t(gi), a, 0) == 0;
        CHECK(ok, "%s [%s]: launch", s.name, sched);
    }
    if (ok) {
        CHECK(TSR_GET(h.done[0], TSR_LCQ_R0_TYPE) == TSR_LCQ_R0_TYPE_DONE && fwh_status(&h) == TSR_LCQ_R0_STATUS_OK &&
              fwh_ret(&h) == 0, "%s [%s]: DONE 0x%08x RET 0x%08x (err ticket 0x%08x info 0x%08x w0 0x%08x pidx %u)", s.name,
              sched, h.done[0], h.done[2], h.done[3], h.done[4], h.done[5], h.done[6]);
        for (int i = 0; i < 7; ++i) out->done[i] = h.done[i];
        size_t wi = 0;
        std::vector<ival_t> all;
        for (const auto & r : s.recs) {
            std::vector<ival_t> rg;
            add_ranges(rg, r);
            for (const ival_t & x : rg) {
                const uint8_t * got = tsr_sim_dram(sim, x.ch) + x.lo * LINE;
                const std::vector<uint8_t> & w = want[wi++];
                if (memcmp(got, w.data(), w.size()) != 0) {
                    size_t k = 0;
                    while (got[k] == w[k]) ++k;
                    CHECK(0, "%s [%s]: op %u (kind 0x%x): output differs at ch%u beat %llu byte %zu (0x%08x, expected 0x%08x)",
                          s.name, sched, r.index, r.kind, x.ch, (unsigned long long)x.lo, k, get_u32_le(got + (k & ~size_t(3))),
                          get_u32_le(w.data() + (k & ~size_t(3))));
                    break;
                }
            }
            add_ranges(all, r);
        }
        obs_finish(&out->o, sim);
        std::vector<ival_t> wr(out->o.dram_wr, out->o.dram_wr + out->o.n_dram);
        const std::vector<ival_t> got = merged(wr), exp = merged(all);
        bool same = got.size() == exp.size();
        for (size_t i = 0; same && i < got.size(); ++i) same = got[i].ch == exp[i].ch && got[i].lo == exp[i].lo && got[i].hi == exp[i].hi;
        CHECK(same, "%s [%s]: the written DRAM (%zu ranges) is not exactly the output ranges (%zu)", s.name, sched, got.size(),
              exp.size());
        const tsr_race_report * rr = nullptr;
        const size_t reports = tsr_sim_race_reports(sim, &rr);
        CHECK(reports == 0, "%s [%s]: %zu race reports", s.name, sched, reports);
        printf("%s [%s]: %zu ops, %llu core cycles, %llu RV instructions\n", s.name, sched, s.recs.size(),
               (unsigned long long)h.cycles, (unsigned long long)out->o.instret);
    }
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

int g_only = -1;                       // --only N: a list of record N alone (deps dropped), for debugging

bool run_scheds(suite & s, uint32_t n_sched) {
    if (g_only >= 0 && size_t(g_only) < s.recs.size()) {
        rec r = s.recs[size_t(g_only)];
        r.deps.clear();
        s.recs.assign(1, r);
    }
    build_list(s);
    std::vector<std::vector<uint8_t>> want;
    if (!expected(s, &want)) return false;
    std::vector<run_obs> runs(n_sched);
    bool ok = true;
    for (uint32_t k = 0; k < n_sched; ++k) {
        char sched[64];
        if (k == 0) snprintf(sched, sizeof(sched), "fixed");
        else snprintf(sched, sizeof(sched), "random:%u", 1000u + k);
        ok = run_suite(s, sched, want, &runs[k]) && ok;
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

// ---------------------------------------------------------------------------
// Record makers
// ---------------------------------------------------------------------------
enum logit_mode { L_RANDOM, L_TIES, L_SPECIAL, L_PEAK };

// A MOE_ROUTE record with host logits (T rows, stride lines apart), ids rows ids_stride lines apart.
rec make_route(suite & s, alloc & al, uint32_t n, uint32_t k, uint32_t T, uint32_t lstride_pad, uint32_t istride,
               logit_mode mode, uint32_t lch, uint32_t ich, uint32_t wch) {
    rec r{};
    r.kind = tsr::opl::K_MOE_ROUTE;
    const uint32_t ln = (n + 15u) / 16u, ls = ln + lstride_pad;
    r.a[mr::LOGITS] = H(lch, al.take(lch, uint64_t(T) * ls));
    r.a[mr::LOGITS_STRIDE] = ls;
    r.a[mr::IDS] = H(ich, al.take(ich, uint64_t(T) * istride + 8));
    r.a[mr::IDS_STRIDE] = istride;
    r.a[mr::W] = H(wch, al.take(wch, tsr::plan::vu_lines(T * k) + 1));
    r.a[mr::N_EXPERT] = n;
    r.a[mr::N_USED] = k;
    r.a[mr::T] = T;
    r.a[mr::FLAGS] = 0;
    const uint32_t h = r.a[mr::LOGITS];
    s.fills.push_back([=](tsr_sim * sim, rng_t * rg) {
        put_f32_rows(sim, rg, h, T, ls, n, g_logit_scale);
        if (mode == L_RANDOM) return;
        for (uint32_t t = 0; t < T; ++t) {
            uint8_t * row = tsr_sim_dram(sim, h >> 28) + (uint64_t(h & 0x0FFFFFFFu) + uint64_t(t) * ls) * LINE;
            auto set = [&](uint32_t i, float v) { put_f32_le(row + 4u * i, &v, 1); };
            if (mode == L_TIES) {                               // few distinct values: many ties across the boundary
                for (uint32_t i = 0; i < n; ++i) set(i, -2.0f + 0.5f * float(rng_below(rg, 5)));
            } else if (mode == L_SPECIAL) {
                if (t % 3 == 0) set(rng_below(rg, n), NAN);
                else if (t % 3 == 1) set(rng_below(rg, n), INFINITY);
                else set(rng_below(rg, n), -INFINITY);
            } else if (mode == L_PEAK) {                        // one logit so large that every other exp is 0
                set(rng_below(rg, n), 200.0f);
            }
        }
    });
    return r;
}

// The routings of the host ids: uniform, a few experts most of the time, every pair on one expert, every pair on
// its own expert (modulo n_expert), the same expert in both slots of a pair of slots, experts above 256 mixed in,
// bursts of nine pairs (one on an expert of 256 or above, which runs alone, then four on each of two experts of 16:
// a one-row tile followed by two full tiles; needs n_expert > 256).
enum { R_UNIFORM = 0, R_SKEWED, R_ONE, R_OWN, R_TWICE, R_HIGH, R_BURST };

// A MUL_MAT_ID record. ids: host-written random expert numbers (ids_h == 0 allocates and fills them) or the
// ids of the given MOE_ROUTE record (route_ids handle and stride in bytes).
rec make_mmid(suite & s, alloc & al, uint32_t fmt, uint32_t N, uint32_t K, uint32_t T, uint32_t nu, uint32_t ne,
              bool shared_x, bool scale, uint32_t ids_h, uint32_t ids_stride_bytes, uint32_t xch, uint32_t ych,
              uint32_t x_pad = 0, uint32_t y_pad = 0, uint32_t bad_id = 0xFFFFFFFFu, bool bad_neg = false, int route = 0,
              uint32_t bad_at = 0xFFFFFFFFu) {
    rec r{};
    r.kind = tsr::opl::K_MUL_MAT_ID;
    const uint32_t C = s.cfg.num_ch, xl = K / 16u, yl = (N + 15u) / 16u;
    const uint64_t wb = tsr_tensor_ch_beats(fmt, N, K, C);
    const uint64_t w_off = al.w;
    al.w += ((wb * ne) + 63u) & ~63ull;
    s.fills.push_back([=](tsr_sim * sim, rng_t * rg) { put_experts(sim, rg, fmt, N, K, w_off, ne); });
    r.a[mi::W_OFF] = uint32_t(w_off);
    r.a[mi::EXP_STRIDE] = uint32_t(wb);
    r.a[mi::FMT] = fmt;
    r.a[mi::N] = N;
    r.a[mi::K] = K;
    r.a[mi::T] = T;
    r.a[mi::N_USED] = nu;
    r.a[mi::N_EXPERT] = ne;
    r.a[mi::FLAGS] = 0;
    const uint32_t xslot = shared_x ? 0u : xl + x_pad;
    const uint32_t xtok = (shared_x ? xl : nu * (xl + x_pad)) + x_pad;
    r.a[mi::X_SLOT_STRIDE] = xslot;
    r.a[mi::X_TOK_STRIDE] = xtok;
    r.a[mi::X] = H(xch, al.take(xch, uint64_t(T) * xtok + 8));
    const uint32_t xh = r.a[mi::X];
    s.fills.push_back([=](tsr_sim * sim, rng_t * rg) {
        for (uint32_t t = 0; t < T; ++t)
            put_f32_rows(sim, rg, xh + t * xtok, shared_x ? 1u : nu, xslot ? xslot : xl, K, 1.0);
    });
    r.a[mi::DST_STRIDE] = yl + y_pad;
    r.a[mi::DST] = H(ych, al.take(ych, uint64_t(T) * nu * (yl + y_pad) + 8));
    r.a[mi::SCALE] = NONE;
    if (scale) {
        r.a[mi::SCALE] = H(xch, al.take(xch, (ne + 15u) / 16u + 1));
        const uint32_t sh = r.a[mi::SCALE];
        s.fills.push_back([=](tsr_sim * sim, rng_t * rg) { put_f32_rows(sim, rg, sh, 1, 1, ne, 1.0); });
    }
    if (ids_h != 0u) {
        r.a[mi::IDS] = ids_h;
        r.a[mi::IDS_STRIDE] = ids_stride_bytes;
    } else {
        r.a[mi::IDS_STRIDE] = ids_stride_bytes;
        r.a[mi::IDS] = H(xch, al.take(xch, (uint64_t(T) * ids_stride_bytes + 63u) / 64u + 2));
        const uint32_t ih = r.a[mi::IDS], ib = ids_stride_bytes;
        s.fills.push_back([=](tsr_sim * sim, rng_t * rg) {
            std::vector<uint32_t> w((uint64_t(T) * ib) / 4u + nu, 0u);
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t j = 0; j < nu; ++j) {
                    uint32_t e = rng_below(rg, ne);
                    if (route == R_SKEWED) e = rng_below(rg, 5u) < 4u ? rng_below(rg, 3u) : e;
                    if (route == R_ONE) e = 3u % ne;
                    if (route == R_OWN) e = (t * nu + j) % ne;
                    if (route == R_TWICE && j % 2u == 1u) e = w[t * (ib / 4u) + j - 1u];
                    if (route == R_HIGH) e = rng_below(rg, 4u) == 0u ? 256u + rng_below(rg, ne - 256u) : e % 256u;
                    if (route == R_BURST) {
                        const uint32_t i = t * nu + j, r9 = i % 9u, blk = i / 9u;
                        e = r9 == 0u ? 256u + blk % (ne - 256u) : (2u * blk + (r9 > 4u ? 1u : 0u)) % 16u;
                    }
                    w[t * (ib / 4u) + j] = e;
                }
            if (bad_id != 0xFFFFFFFFu) {
                const uint32_t pair = bad_at != 0xFFFFFFFFu ? bad_at : (T - 1u) * nu;
                w[(pair / nu) * (ib / 4u) + pair % nu] = bad_neg ? 0xFFFFFFFEu : bad_id;
            }
            put_words(sim, ih, w);
        });
    }
    return r;
}

// ---------------------------------------------------------------------------
// Suites
// ---------------------------------------------------------------------------
suite suite_route() {
    suite s{};
    s.name = "route";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0x40E;
    alloc al;
    // T = 1: the decode shape; dense ids (stride 1), strided ids rows as the argsort tensor (8 lines)
    s.recs.push_back(make_route(s, al, 128, 8, 1, 0, 8, L_RANDOM, 0, 1, 2));
    s.recs.push_back(make_route(s, al, 128, 8, 3, 0, 8, L_RANDOM, 0, 1, 2));
    s.recs.push_back(make_route(s, al, 128, 8, 16, 0, 1, L_RANDOM, 1, 2, 3));        // dense ids rows
    s.recs.push_back(make_route(s, al, 128, 8, 64, 0, 8, L_RANDOM, 2, 3, 0));        // one full tile
    s.recs.push_back(make_route(s, al, 128, 8, 65, 0, 8, L_RANDOM, 3, 0, 1));        // 64 + 1
    s.recs.push_back(make_route(s, al, 128, 8, 140, 2, 8, L_RANDOM, 0, 1, 2));       // 64 + 64 + 12, strided logits
    s.recs.push_back(make_route(s, al, 64, 4, 5, 0, 4, L_RANDOM, 0, 1, 2));
    s.recs.push_back(make_route(s, al, 128, 8, 9, 0, 8, L_TIES, 1, 2, 3));
    s.recs.push_back(make_route(s, al, 128, 8, 7, 0, 8, L_SPECIAL, 2, 3, 0));
    s.recs.push_back(make_route(s, al, 128, 8, 4, 0, 8, L_PEAK, 3, 0, 1));
    s.recs.push_back(make_route(s, al, 100, 6, 6, 1, 7, L_RANDOM, 0, 1, 2));         // n % 16 != 0, k = 6, odd strides
    s.recs.push_back(make_route(s, al, 16, 16, 3, 0, 2, L_TIES, 1, 2, 3));           // k = n = 16
    s.recs.push_back(make_route(s, al, 512, 16, 2, 0, 33, L_RANDOM, 2, 3, 0));       // 512 experts, k = 16
    s.recs.push_back(make_route(s, al, 8, 2, 33, 0, 1, L_RANDOM, 3, 0, 1));          // few experts, k = 2, T = 33
    return s;
}

suite suite_mmid() {
    suite s{};
    s.name = "mmid";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0x1D;
    alloc al;
    const uint32_t Q8 = TSR_FMT_Q8_0, Q4 = TSR_FMT_Q4_K;
    // host ids, 16 experts
    s.recs.push_back(make_mmid(s, al, Q4, 256, 512, 1, 4, 16, true, false, 0, 16, 0, 1));          // gate-up form, decode
    s.recs.push_back(make_mmid(s, al, Q8, 192, 128, 1, 4, 16, false, true, 0, 16, 1, 2));          // down form with scale
    s.recs.push_back(make_mmid(s, al, Q4, 320, 768, 3, 8, 16, true, false, 0, 32, 2, 3));          // T = 3, k = 8
    s.recs.push_back(make_mmid(s, al, Q8, 100, 96, 5, 8, 12, false, true, 0, 36, 3, 0, 2, 1));     // N % 16 != 0, padded rows, row stride 36 B
    s.recs.push_back(make_mmid(s, al, Q8, 64, 64, 9, 2, 5, true, true, 0, 8, 0, 1));               // 9 tokens, 2 used
    s.recs.push_back(make_mmid(s, al, Q4, 128, 256, 70, 3, 16, true, false, 0, 520, 1, 2));        // ids rows 520 B apart: several chunks
    // ids from a MOE_ROUTE of the list (the dependency): 16 experts, 4 used, T = 4
    {
        rec rt = make_route(s, al, 16, 4, 4, 0, 8, L_RANDOM, 2, 3, 0);
        rt.deps = {};
        s.recs.push_back(rt);
        const uint32_t ri = uint32_t(s.recs.size()) - 1u;
        rec m1 = make_mmid(s, al, Q4, 256, 256, 4, 4, 16, true, false, rt.a[mr::IDS], rt.a[mr::IDS_STRIDE] * 64u, 3, 0);
        m1.deps = { ri };
        s.recs.push_back(m1);
        rec m2 = make_mmid(s, al, Q8, 128, 64, 4, 4, 16, false, true, rt.a[mr::IDS], rt.a[mr::IDS_STRIDE] * 64u, 0, 1);
        m2.deps = { ri };
        s.recs.push_back(m2);
    }
    return s;
}

// A small SPM (512 KiB): token blocks of two or three per ring, wrapping.
suite suite_mmid_small() {
    suite s{};
    s.name = "mmid_small_spm";
    s.cfg = base_cfg(512u << 10);
    s.seed = 0x5A;
    alloc al;
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 512, 256, 40, 8, 16, true, true, 0, 32, 0, 1));
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q4_K, 256, 1024, 12, 8, 16, false, false, 0, 32, 1, 2));
    return s;
}

// The grouped path (SW-62, SW-66) under one T_MAX: the tile of a full group has `t_max` rows (T_MAX 1: the
// per-token path). Routings, shapes and forms of the header comment.
suite suite_mmid_group(uint32_t t_max) {
    static const char * const names[] = { "mmid_group_t8", "mmid_group_t4", "mmid_group_t3", "mmid_group_t1" };
    suite s{};
    s.name = names[t_max == 8 ? 0 : t_max == 4 ? 1 : t_max == 3 ? 2 : 3];
    s.cfg = base_cfg(4u << 20);
    s.cfg.t_max = t_max;
    s.seed = 0x6A0 + t_max;
    alloc al;
    const uint32_t Q8 = TSR_FMT_Q8_0, Q4 = TSR_FMT_Q4_K;
    s.recs.push_back(make_mmid(s, al, Q4, 128, 256, 2, 4, 16, true, false, 0, 16, 0, 1));                           // T = 2, uniform
    s.recs.push_back(make_mmid(s, al, Q8, 96, 128, 3, 8, 16, false, true, 0, 32, 1, 2, 0, 0, NONE, false, R_SKEWED));
    s.recs.push_back(make_mmid(s, al, Q8, 64, 64, 5, 4, 8, true, true, 0, 16, 2, 3, 0, 0, NONE, false, R_ONE));     // every pair on one expert
    s.recs.push_back(make_mmid(s, al, Q4, 64, 256, 9, 8, 64, false, false, 0, 32, 3, 0, 0, 0, NONE, false, R_OWN)); // every pair on its own expert
    s.recs.push_back(make_mmid(s, al, Q8, 64, 96, 9, 4, 8, true, true, 0, 16, 0, 1, 0, 0, NONE, false, R_TWICE));   // the same expert twice in a token
    s.recs.push_back(make_mmid(s, al, Q8, 192, 128, 37, 8, 16, false, true, 0, 32, 1, 2, 2, 1));                    // padded rows
    s.recs.push_back(make_mmid(s, al, Q4, 128, 256, 70, 3, 16, true, false, 0, 520, 2, 3, 0, 0, NONE, false, R_SKEWED));   // ids chunks
    s.recs.push_back(make_mmid(s, al, Q8, 64, 64, 24, 8, 300, true, true, 0, 32, 3, 0, 0, 0, NONE, false, R_HIGH)); // experts above 256
    s.recs.push_back(make_mmid(s, al, Q8, 64, 64, 6, 1, 4, true, true, 0, 4, 0, 1));                                // k = 1
    {   // the ids from a MOE_ROUTE of the list
        rec rt = make_route(s, al, 16, 4, 33, 0, 8, L_RANDOM, 2, 3, 0);
        s.recs.push_back(rt);
        const uint32_t ri = uint32_t(s.recs.size()) - 1u;
        rec m1 = make_mmid(s, al, Q4, 256, 256, 33, 4, 16, true, false, rt.a[mr::IDS], rt.a[mr::IDS_STRIDE] * 64u, 3, 0);
        m1.deps = { ri };
        s.recs.push_back(m1);
        rec m2 = make_mmid(s, al, Q8, 128, 64, 33, 4, 16, false, true, rt.a[mr::IDS], rt.a[mr::IDS_STRIDE] * 64u, 0, 1);
        m2.deps = { ri };
        s.recs.push_back(m2);
    }
    return s;
}

// FOLD (SW-136): a T = 1 record that also forms the weighted sum of its slots. The weights are host words
// (wmode 0: positive and normalized like a router's, 1: any sign and size, with subnormals and inf, the roundings and the
// special cases of FM / FA) or the output of a MOE_ROUTE of the list (route_w handle).
rec make_fold(suite & s, alloc & al, uint32_t fmt, uint32_t N, uint32_t K, uint32_t nu, uint32_t ne, bool shared_x, bool scale,
              int wmode, uint32_t route_w = 0u, uint32_t ids_h = 0u, uint32_t xch = 0, uint32_t ych = 1, uint32_t wch = 2) {
    rec r = make_mmid(s, al, fmt, N, K, 1, nu, ne, shared_x, scale, ids_h, ids_h != 0u ? 64u : 4u * nu, xch, ych);
    r.a[mi::FLAGS] = mi::FLAG_FOLD;
    if (route_w != 0u) {
        r.a[mi::DST_STRIDE] = route_w;
    } else {
        r.a[mi::DST_STRIDE] = H(wch, al.take(wch, 2));
        const uint32_t wh = r.a[mi::DST_STRIDE];
        s.fills.push_back([=](tsr_sim * sim, rng_t * rg) {
            std::vector<uint32_t> w(16u, 0u);
            for (uint32_t j = 0; j < nu; ++j) {
                if (wmode == 0) {
                    w[j] = f2u(0.05f + 0.4f * float(rng_below(rg, 1000u)) / 1000.0f);
                } else {
                    static const uint32_t sp[] = { 0x00000001u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x3F800000u, 0xBF800000u, 0x007FFFFFu, 0x7F7FFFFFu };
                    w[j] = rng_below(rg, 3u) == 0u ? sp[rng_below(rg, 8u)] : f2u(float(rng_normal(rg) * 3.0));
                }
            }
            put_words(sim, wh, w);
        });
    }
    return r;
}

suite suite_fold() {
    suite s{};
    s.name = "fold";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xF01D;
    alloc al;
    const uint32_t Q8 = TSR_FMT_Q8_0, Q4 = TSR_FMT_Q4_K;
    s.recs.push_back(make_fold(s, al, Q8, 192, 128, 4, 16, false, false, 0));          // the down form, router-like weights
    s.recs.push_back(make_fold(s, al, Q8, 192, 128, 8, 16, false, true, 0));           // with the scale table (Gemma 4 26B-A4B)
    s.recs.push_back(make_fold(s, al, Q4, 256, 512, 8, 16, false, false, 1));          // any weights: signs, subnormals, inf, overflow
    s.recs.push_back(make_fold(s, al, Q8, 64, 64, 2, 8, true, true, 1));               // k = 2, one x row shared by the slots
    s.recs.push_back(make_fold(s, al, Q8, 112, 96, 16, 32, false, false, 1));          // k = 16, N % 32 != 0
    {   // ids and weights from a MOE_ROUTE of the list (the dependency on its ST)
        rec rt = make_route(s, al, 16, 4, 1, 0, 8, L_RANDOM, 2, 3, 0);
        s.recs.push_back(rt);
        const uint32_t ri = uint32_t(s.recs.size()) - 1u;
        rec m1 = make_fold(s, al, Q8, 128, 64, 4, 16, false, true, 0, rt.a[mr::W], rt.a[mr::IDS], 3, 0);
        m1.deps = { ri };
        s.recs.push_back(m1);
        rec m2 = make_fold(s, al, Q4, 256, 256, 4, 16, false, false, 0, rt.a[mr::W], rt.a[mr::IDS], 1, 2);
        m2.deps = { ri };
        s.recs.push_back(m2);
    }
    return s;
}

// SW-137: the launch's cache of the expert numbers. A MOE_ROUTE record clears the cache; the records with T = 1 behind it that read its ids
// (the gate-up, the down with the scale table, the down with the FOLD) reuse the numbers of the first. A second MOE_ROUTE that writes the SAME
// ids and weights tensors (the allocator reuses them for the next layer) with other logits must give its own records its own numbers,
// whatever their handle: the references see the second route's ids, a stale cache would not. Host-written ids shared by two records, and
// records with other N_USED or another ids handle in between, are the cases around it.
suite suite_idscache() {
    suite s{};
    s.name = "idscache";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0x1DC;
    alloc al;
    const uint32_t Q8 = TSR_FMT_Q8_0, Q4 = TSR_FMT_Q4_K;
    auto add_layer = [&](const rec & rt, uint32_t ri, bool second) {
        rec g = make_mmid(s, al, Q4, 128, 256, 1, 4, 16, true, false, rt.a[mr::IDS], 64u, 3, 0);                    // gate-up form: a miss
        g.deps = { ri };
        s.recs.push_back(g);
        const uint32_t gi = uint32_t(s.recs.size()) - 1u;
        rec u = make_mmid(s, al, Q4, 128, 256, 1, 4, 16, true, false, rt.a[mr::IDS], 64u, 3, 1);                    // the up: a hit
        u.deps = { gi };
        s.recs.push_back(u);
        rec d = make_fold(s, al, Q8, 128, 64, 4, 16, false, !second, 0, rt.a[mr::W], rt.a[mr::IDS], 1, 2);        // the down: a hit, FOLD, the scale table or not
        d.deps = { gi + 1 };
        s.recs.push_back(d);
        rec d2 = make_mmid(s, al, Q8, 128, 64, 1, 4, 16, false, true, rt.a[mr::IDS], 64u, 2, 3);                    // the down with the scale table: a hit, lazy scale
        d2.deps = { gi + 2 };
        s.recs.push_back(d2);
        return uint32_t(s.recs.size()) - 1u;
    };
    rec r1 = make_route(s, al, 16, 4, 1, 0, 8, L_RANDOM, 2, 3, 0);
    s.recs.push_back(r1);
    const uint32_t last1 = add_layer(r1, uint32_t(s.recs.size()) - 1u, false);
    rec r2 = make_route(s, al, 16, 4, 1, 0, 8, L_RANDOM, 0, 1, 2);       // other logits ...
    r2.a[mr::IDS] = r1.a[mr::IDS];                                       // ... for the same ids and weights tensors
    r2.a[mr::W] = r1.a[mr::W];
    r2.deps = { last1 };
    s.recs.push_back(r2);
    add_layer(r2, uint32_t(s.recs.size()) - 1u, true);
    {   // host ids read by two records, then by a record of another N_USED at the same handle
        rec a = make_mmid(s, al, Q8, 64, 64, 1, 4, 16, true, true, 0, 16, 0, 1);
        s.recs.push_back(a);
        rec b = make_mmid(s, al, Q8, 64, 64, 1, 4, 16, true, true, a.a[mi::IDS], 16, 1, 2);
        b.deps = { uint32_t(s.recs.size()) - 1u };
        s.recs.push_back(b);
        rec c = make_mmid(s, al, Q8, 64, 64, 1, 2, 16, true, true, a.a[mi::IDS], 16, 2, 3);
        c.deps = { uint32_t(s.recs.size()) - 1u };
        s.recs.push_back(c);
    }
    {   // a hit needs the same N_USED, not only the same handle: ids of 4 numbers, other ids of 4 (they fill the cache's words 2 and 3), the
        // first ids again with N_USED 2 (a miss: the cache gets two numbers), then with N_USED 4 (a miss: words 2 and 3 are the other ids')
        rec a = make_mmid(s, al, Q8, 64, 64, 1, 4, 16, true, true, 0, 16, 0, 1);
        s.recs.push_back(a);
        rec e = make_mmid(s, al, Q8, 64, 64, 1, 4, 16, true, true, 0, 16, 1, 2);
        e.deps = { uint32_t(s.recs.size()) - 1u };
        s.recs.push_back(e);
        rec f = make_mmid(s, al, Q8, 64, 64, 1, 2, 16, true, true, a.a[mi::IDS], 16, 2, 3);
        f.deps = { uint32_t(s.recs.size()) - 1u };
        s.recs.push_back(f);
        rec g = make_mmid(s, al, Q8, 64, 64, 1, 4, 16, true, true, a.a[mi::IDS], 16, 3, 0);
        g.deps = { uint32_t(s.recs.size()) - 1u };
        s.recs.push_back(g);
    }
    return s;
}

// FOLD records the planner refuses: T > 1, k = 1, an unknown flag bit.
suite err_fold(int what) {
    suite s{};
    s.name = "err_fold";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xF0E;
    alloc al;
    rec r = make_fold(s, al, TSR_FMT_Q8_0, 64, 64, what == 1 ? 1u : 4u, 8, false, false, 0);
    if (what == 0) r.a[mi::T] = 2;
    if (what == 2) r.a[mi::FLAGS] = mi::FLAG_FOLD | 2u;
    s.recs.push_back(r);
    return s;
}

// Small SPMs. The pending table of 4,096 experts (256 slots) does not fit the one-tile block (448 lines) at T_MAX 8
// and fits it exactly at T_MAX 4. The tight SPM has a ring of 2,896 lines for tiles of 4 rows of 329 lines (a
// little under nine rows): two full tiles fit, but after a one-row tile (an expert above 256) a full tile and the
// next full one do not, so the handler must push the back of the held tile before it can allocate (grp_emit).
suite suite_mmid_pending(uint32_t t_max) {
    suite s{};
    s.name = t_max == 8 ? "mmid_pending_nofit" : "mmid_pending_exact";
    s.cfg = base_cfg(512u << 10);
    s.cfg.t_max = t_max;
    s.seed = 0x7E + t_max;
    alloc al;
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 32, 64, 9, 8, 4096, true, true, 0, 32, 0, 1));
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 32, 64, 12, 4, 4096, false, true, 0, 16, 1, 2, 0, 0, NONE, false, R_SKEWED));
    return s;
}
suite suite_mmid_tight() {
    suite s{};
    s.name = "mmid_tight_ring";
    s.cfg = base_cfg(7328u * 64u);
    s.cfg.t_max = 4;
    s.seed = 0x71;
    alloc al;
    // experts 256 and above run alone: a one-row tile, then two full tiles
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 16, 4096, 36, 4, 300, true, false, 0, 16, 0, 1, 0, 0, NONE, false, R_BURST));
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 16, 4096, 48, 3, 300, false, true, 0, 12, 1, 2, 0, 0, NONE, false, R_BURST));
    s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 16, 4096, 40, 4, 300, true, false, 0, 16, 2, 3, 0, 0, NONE, false, R_HIGH));
    return s;
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
struct err_case {
    const char * what;
    std::function<suite()> make;
    uint32_t want_ret;      // RET of the DONE record
    uint32_t want_status;
};

bool run_err(const err_case & c) {
    suite s = c.make();
    build_list(s);
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = "fixed";
    so.race = 0;
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    CHECK(sim != nullptr, "%s: simulator", c.what);
    if (sim == nullptr) return false;
    fill(sim, s);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    CHECK(ok, "%s: boot", c.what);
    if (ok) {
        const int gi = fwh_kernel(&h, "graph");
        const uint32_t a[7] = { s.opl_h, uint32_t(s.blob.size()), 0, 0, 0, 0, 0 };
        ok = gi >= 0 && fwh_launch(&h, uint32_t(gi), a, 0) == 0;
        CHECK(ok, "%s: launch", c.what);
        if (ok) {
            CHECK(fwh_status(&h) == c.want_status && uint32_t(fwh_ret(&h)) == c.want_ret,
                  "%s: status %u RET 0x%08x, wanted %u / 0x%08x", c.what, fwh_status(&h), fwh_ret(&h), c.want_status, c.want_ret);
            printf("%s: status %u RET 0x%08x (ERR_INFO 0x%08x)\n", c.what, fwh_status(&h), fwh_ret(&h), h.done[5]);
        }
    }
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

suite err_suite(int which) {
    suite s{};
    s.name = "errors";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xE44;
    alloc al;
    switch (which) {
    case 0:   // an expert number beyond the tensor (last token, first slot)
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 3, 2, 8, true, false, 0, 8, 0, 1, 0, 0, 8));
        break;
    case 1:   // a negative expert number
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 2, 2, 8, false, true, 0, 8, 0, 1, 0, 0, 0, true));
        break;
    case 2: { // MOE_ROUTE with FLAGS != 0
        rec r = make_route(s, al, 128, 8, 1, 0, 8, L_RANDOM, 0, 1, 2);
        r.a[mr::FLAGS] = 1;
        s.recs.push_back(r);
        break;
    }
    case 3: { // MOE_ROUTE with k > n
        rec r = make_route(s, al, 8, 4, 1, 0, 1, L_RANDOM, 0, 1, 2);
        r.a[mr::N_USED] = 9;
        s.recs.push_back(r);
        break;
    }
    case 4: { // MUL_MAT_ID with an unsupported format
        rec r = make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 1, 2, 8, true, false, 0, 8, 0, 1);
        r.a[mi::FMT] = 2;
        s.recs.push_back(r);
        break;
    }
    case 6:   // a grouped record (T_MAX 8, tiles of 8 rows): a bad id as the first pair
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 9, 4, 8, true, false, 0, 16, 0, 1, 0, 0, 8, false, R_UNIFORM, 0));
        break;
    case 7:   // ... in the middle (it would fill no tile: it runs alone as a bad id)
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 9, 4, 8, false, true, 0, 16, 0, 1, 0, 0, 8, false, R_UNIFORM, 17));
        break;
    case 8:   // ... as the last pair, a negative number, with a scale table
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 9, 4, 8, true, true, 0, 16, 0, 1, 0, 0, 8, true, R_UNIFORM, 35));
        break;
    case 9:   // ... N_EXPERT itself (above 256: such an id never takes a pending slot) fails
        s.recs.push_back(make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 9, 4, 300, true, false, 0, 16, 0, 1, 0, 0, 300, false, R_HIGH, 20));
        break;
    default: { // MUL_MAT_ID with a scale table and an ids stride that is not a multiple of 4
        rec r = make_mmid(s, al, TSR_FMT_Q8_0, 64, 64, 2, 2, 8, true, true, 0, 8, 0, 1);
        r.a[mi::IDS_STRIDE] = 9;
        s.recs.push_back(r);
        break;
    }
    }
    return s;
}


// ---------------------------------------------------------------------------
// aging: the dispatcher's clear point (CC §8.3, EX §4.7 R9, SW-144) under the real runtime
//
// A long error-free process never QCLEARs unless a unit is in error, and once a unit is more than 2^27 pushes past its
// clear point every fresh dependency on it is "pushed before the last QCLEAR" (BAD_DEP). One list (grouped MUL_MAT_ID
// records, T = 24, Q8_0: each tile pushes a QACT that depends on the LD pushed just before it, the card's failing
// op) is launched eight times in one simulator. The simulator's counter-ageing hooks (tsr_sim_int.h) age the counters
// between launches the way ~100 minutes of launches would, and start them at the card's values. Every launch must end
// OK with the reference's outputs, and the runtime's extra QCLEARs (SYNC pushes against the run without a skip) must
// be exactly those of R9's rule: one when ISSUE_PIDX is 2^24 past its last QCLEAR, none before.
// ---------------------------------------------------------------------------
constexpr uint32_t AGE_N = 8;                  // launches of a run
constexpr uint32_t SEQ28 = 0x0FFFFFFFu;
constexpr uint32_t CLEAR_AGE = 1u << 24;       // R9's rule (runtime.cpp)
constexpr uint32_t LAUNCH_LIMIT = (1u << 27) - CLEAR_AGE;

suite suite_aging() {
    suite s{};
    s.name = "aging";
    s.cfg = base_cfg(4u << 20);
    s.seed = 0xA6E;
    alloc al;
    const uint32_t Q8 = TSR_FMT_Q8_0;
    s.recs.push_back(make_mmid(s, al, Q8, 96, 128, 24, 4, 16, true, false, 0, 16, 0, 1, 0, 0, NONE, false, R_SKEWED));   // gate-up form
    s.recs.push_back(make_mmid(s, al, Q8, 64, 64, 24, 4, 16, false, true, 0, 16, 2, 3));                               // down form, scale
    return s;
}

struct age_obs {
    bool ok = false;
    uint32_t pidx_boot = 0, dma_boot = 0, sync_boot = 0;    // after the boot
    uint32_t pidx_end[AGE_N] = {}, dma_end[AGE_N] = {}, sync_end[AGE_N] = {};   // after launch k + 1 was answered
    uint32_t done[7] = {};
    uint32_t first_done[7] = {};                            // the DONE words of launch 1
    std::vector<uint32_t> logged;                           // the entry counts of R9's "pushed ... entries" log records, in order
};

// The configuration of one run: the hooks' strings (nullptr: none), the schedule, and whether launch 1 is expected to
// fail with BAD_DEP (the control: nothing between the skip and launch 1 gives R9 a chance).
struct age_cfg {
    const char * label;
    const char * skip = nullptr;
    const char * init = nullptr;
    const char * every = nullptr;
    const char * sched = "fixed";
    bool first_fails = false;
};

// One run: AGE_N launches of the suite's list.
bool run_aging(suite & s, const std::vector<std::vector<uint8_t>> & want, const age_cfg & c, age_obs * o) {
    const char * label = c.label;
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = c.sched;
    so.race = 2;
    so.threads = 4;
    tsr_sim * sim = tsr_sim_create_opts(&s.cfg, &so);
    CHECK(sim != nullptr, "%s: simulator", label);
    if (sim == nullptr) return false;
    char err[256] = "";
    const bool cfg_ok = tsr_q_test_config(sim, c.init, c.skip, c.every, err, sizeof(err)) == 0;
    CHECK(cfg_ok, "%s: the ageing configuration: %s", label, err);
    if (!cfg_ok) {
        tsr_sim_destroy(sim);
        return false;
    }
    fill(sim, s);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    CHECK(ok, "%s: boot", label);
    const int gi = ok ? fwh_kernel(&h, "graph") : -1;
    CHECK(!ok || gi >= 0, "%s: no graph kernel in the image", label);
    ok = ok && gi >= 0;
    const uint32_t fmt = ok ? fwh_logfmt_addr(&h, "launch seq %u pushed") : 0u;
    CHECK(!ok || fmt != 0, "%s: R9's log format is not in the image", label);
    ok = ok && fmt != 0;
    auto cw = [&](uint32_t off) { return tsr_sim_cw_read(sim, off); };
    if (ok) {
        o->pidx_boot = cw(TSR_CW_ISSUE_PIDX);
        o->dma_boot = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_DMA)) & SEQ28;
        o->sync_boot = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_SYNC)) & SEQ28;
    }
    for (uint32_t k = 0; ok && k < AGE_N; ++k) {
        const uint32_t a[7] = { s.opl_h, uint32_t(s.blob.size()), tsr::opl::LF_VERIFY_CRC, 0, 0, 0, 0 };
        ok = fwh_launch(&h, uint32_t(gi), a, 0) == 0;
        CHECK(ok, "%s: launch %u: no answer", label, k + 1);
        if (!ok) break;
        for (uint32_t i = 0; i + 2 < h.n_log; ++i)      // [format address, launch seq, entries]: the FMT payload after the timestamp
            if (h.log[i] == fmt) o->logged.push_back(h.log[i + 2]);
        if (k == 0) {
            for (int i = 0; i < 7; ++i) o->first_done[i] = h.done[i];
            if (c.first_fails) {
                const bool bad = TSR_GET(h.done[0], TSR_LCQ_R0_TYPE) == TSR_LCQ_R0_TYPE_DONE && fwh_status(&h) == TSR_LCQ_R0_STATUS_TILE_ERR &&
                                 TSR_GET(h.done[0], TSR_LCQ_R0_ERR_CODE) == TSR_ERR_BAD_DEP && (h.done[3] >> 28) == TSR_UNIT_QACT && h.done[4] == 0u &&
                                 (h.done[5] & 0xFFu) == TSR_OP_QACT;
                CHECK(bad, "%s: launch 1 is expected to end with BAD_DEP on a QACT, ERR_INFO 0: DONE 0x%08x err ticket 0x%08x info 0x%08x w0 0x%08x", label,
                      h.done[0], h.done[3], h.done[4], h.done[5]);
                ok = bad;
                o->pidx_end[k] = cw(TSR_CW_ISSUE_PIDX);
                o->dma_end[k] = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_DMA)) & SEQ28;
                o->sync_end[k] = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_SYNC)) & SEQ28;
                continue;
            }
        }
        const bool done_ok = TSR_GET(h.done[0], TSR_LCQ_R0_TYPE) == TSR_LCQ_R0_TYPE_DONE && fwh_status(&h) == TSR_LCQ_R0_STATUS_OK &&
                             fwh_ret(&h) == 0;
        CHECK(done_ok, "%s: launch %u: DONE 0x%08x RET 0x%08x (err ticket 0x%08x info 0x%08x w0 0x%08x pidx %u)", label, k + 1,
              h.done[0], h.done[2], h.done[3], h.done[4], h.done[5], h.done[6]);
        ok = done_ok;
        size_t wi = 0;
        for (const auto & r : s.recs) {
            std::vector<ival_t> rg;
            add_ranges(rg, r);
            for (const ival_t & x : rg) {
                const uint8_t * got = tsr_sim_dram(sim, x.ch) + x.lo * LINE;
                const std::vector<uint8_t> & w = want[wi++];
                const bool same = memcmp(got, w.data(), w.size()) == 0;
                CHECK(same, "%s: launch %u: op %u output differs from the reference", label, k + 1, r.index);
                ok = ok && same;
            }
        }
        o->pidx_end[k] = cw(TSR_CW_ISSUE_PIDX);
        o->dma_end[k] = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_DMA)) & SEQ28;
        o->sync_end[k] = cw(TSR_CW_ISSUED_SEQ(TSR_UNIT_SYNC)) & SEQ28;
        for (int i = 0; i < 7; ++i) o->done[i] = h.done[i];
    }
    if (ok) {
        const uint32_t un = tsr_q_test_unapplied(sim);
        CHECK(un == 0, "%s: %u scheduled skips were never applied", label, un);
        ok = un == 0;
    }
    o->ok = ok;
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

// R9's log: the number of records, and that every one reports a launch at or beyond the limit.
void check_logged(const char * label, const age_obs & o, uint32_t expect) {
    CHECK(o.logged.size() == expect, "%s: %zu R9 \"pushed ... entries\" log records, expected %u", label, o.logged.size(), expect);
    for (const uint32_t e : o.logged)
        CHECK(e >= LAUNCH_LIMIT, "%s: R9 logged a launch of %u entries, below the limit %u", label, e, LAUNCH_LIMIT);
}

uint32_t age_u32(uint64_t v) { return uint32_t(v); }

void run_aging_suite() {
    suite s = suite_aging();
    build_list(s);
    std::vector<std::vector<uint8_t>> want;
    const bool have_want = expected(s, &want);
    CHECK(have_want, "aging: reference");
    if (!have_want) return;
    char skip[256];
    age_obs base;
    if (!run_aging(s, want, age_cfg{ "aging: no skip" }, &base)) return;
    check_logged("aging: no skip", base, 0);
    // The launches are alike: the same pushes each.
    const uint32_t P = base.dma_end[0] - base.dma_boot, PP = base.pidx_end[1] - base.pidx_end[0];
    bool alike = P != 0 && PP != 0;
    for (uint32_t k = 1; k < AGE_N; ++k)
        alike = alike && ((base.dma_end[k] - base.dma_end[k - 1]) & SEQ28) == P && base.pidx_end[k] - base.pidx_end[k - 1] == PP;
    CHECK(alike, "aging: a launch pushes %u DMA entries and %u entries in all, every time", P, PP);
    printf("aging: a launch pushes %u DMA entries and %u entries in all\n", P, PP);
    // Pushes since the runtime's last QCLEAR (R1's, before ISSUE_PIDX = pidx_boot: the QCLEAR itself is the push before it).
    const uint32_t g = base.pidx_boot - 1u;

    // The pushes of a launch, and so R9's QCLEARs, do not depend on timing (SW-4, SW-30): the same counts under the
    // fixed schedule and two random ones.
    const char * const scheds[] = { "fixed", "random:1001", "random:1002" };
    // 0. The control: the trigger works. A skip of 2^27 + 10 before the first launch ages the DMA unit past the limit with no R9
    // in between, so the first QACT with a fresh DMA dependency is BAD_DEP (ERR_INFO 0). R9 clears after the error, and the next
    // launches are clean (the error path of R9: QCLEAR after an error, then a normal launch). The runtime cannot prevent this one
    // (a skip is not a launch), so the old runtime ends launch 1 the same way.
    for (const char * sc : scheds) {
        age_obs o;
        char label[64];
        snprintf(label, sizeof(label), "aging: control, 2^27 + 10 before launch 1 [%s]", sc);
        snprintf(skip, sizeof(skip), "1:%u", (1u << 27) + 10u);
        age_cfg c{ label };
        c.skip = skip;
        c.sched = sc;
        c.first_fails = true;
        if (run_aging(s, want, c, &o)) {   // launches 2 to AGE_N are clean (checked in run_aging)
            CHECK(memcmp(o.done, base.done, sizeof(o.done)) == 0, "%s: the last DONE r0-r6 differ from the run without a skip", label);
            check_logged(label, o, 1);
            printf("%s: launch 1 BAD_DEP (ticket 0x%08x), launches 2 to %u OK, QCLEARs more: %d\n", label, o.first_done[3], AGE_N,
                   int(o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1]));
        }
    }
    // 1. A skip of nearly 2^27 pushes at once, before launch 3: R9 of the launch before it sees the age and clears (one QCLEAR,
    // nothing else moves), and logs the launch whose R9 saw the jump (it is beyond the limit).
    for (const char * sc : scheds) {
        const uint32_t n = (1u << 27) - (9u * P) / 2u;
        snprintf(skip, sizeof(skip), "3:%u", n);
        age_obs o;
        char label[64];
        snprintf(label, sizeof(label), "aging: crossing [%s]", sc);
        age_cfg c{ label };
        c.skip = skip;
        c.sched = sc;
        if (run_aging(s, want, c, &o)) {
            CHECK(((o.dma_end[AGE_N - 1] - base.dma_end[AGE_N - 1] - n) & SEQ28) == 0, "%s: the DMA count is the baseline's plus the skip", label);
            CHECK(o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1] == 1u, "%s: %u QCLEARs more than the run without a skip, expected 1", label,
                  o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1]);
            CHECK(memcmp(o.done, base.done, sizeof(o.done)) == 0, "%s: the last DONE r0-r6 differ from the run without a skip", label);
            check_logged(label, o, 1);
            printf("%s: skip %u DMA entries before launch 3, all launches OK, QCLEARs more: %u\n", label, n, o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1]);
        }
    }
    // 2. R9's rule at its edge: the skip adds to ISSUE_PIDX before the push of launch 3 (R9 of launch 2 still has to run
    // then). Age 2^24 - 1 at that R9: no QCLEAR, the next R9 (launch 3 has pushed) does; age 2^24: that R9 clears.
    for (const char * sc : scheds)
        for (const uint32_t extra : { 0u, 1u }) {
            const uint32_t n = age_u32((uint64_t(CLEAR_AGE) - 1u) - (base.pidx_end[1] - g) + extra);
            snprintf(skip, sizeof(skip), "3:%u", n);
            age_obs o;
            char label[64];
            snprintf(label, sizeof(label), "aging: age 2^24 - 1 + %u [%s]", extra, sc);
            age_cfg c{ label };
            c.skip = skip;
            c.sched = sc;
            if (run_aging(s, want, c, &o)) {
                const uint32_t d3 = o.sync_end[2] - base.sync_end[2], d4 = o.sync_end[3] - base.sync_end[3], dn = o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1];
                CHECK(d3 == extra && d4 == 1u && dn == 1u, "%s: QCLEARs more after launches 3, 4, %u: %u, %u, %u (expected %u, 1, 1)", label, AGE_N, d3, d4, dn, extra);
                check_logged(label, o, 0);
                printf("%s: QCLEARs more after launches 3, 4, %u: %u, %u, %u\n", label, AGE_N, d3, d4, dn);
            }
        }
    // 2b. A skip before every launch: 2 * 10^7 DMA entries each. The old runtime reaches 2^27 DMA pushes past its clear point
    // at the seventh launch (7 * 2e7 > 1.34e8) and ends it with BAD_DEP; R9 clears after every launch, since the pushes
    // of one launch (2e7) are more than 2^24: AGE_N - 1 QCLEARs have happened when the last launch is answered.
    for (const char * sc : scheds) {
        age_obs o;
        char label[64];
        snprintf(label, sizeof(label), "aging: 2e7 before every launch [%s]", sc);
        age_cfg c{ label };
        c.every = "20000000";
        c.sched = sc;
        if (run_aging(s, want, c, &o)) {
            CHECK(((o.dma_end[AGE_N - 1] - base.dma_end[AGE_N - 1] - AGE_N * 20000000u) & SEQ28) == 0, "%s: the DMA count is the baseline's plus the skips", label);
            CHECK(o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1] == AGE_N - 1u, "%s: %u QCLEARs more than the run without a skip, expected %u", label,
                  o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1], AGE_N - 1u);
            check_logged(label, o, 0);
            printf("%s: all launches OK, QCLEARs more: %u\n", label, o.sync_end[AGE_N - 1] - base.sync_end[AGE_N - 1]);
        }
    }
    // 3. Counters near the 2^28 wrap and at the card's values, and ISSUE_PIDX near 2^32: no error, the same outputs, and no
    // QCLEAR beyond the baseline's (the ages are small).
    const struct { const char * what; std::string init; } wraps[] = {
        { "wrap DMA 2^28 during launch 2", "0:" + std::to_string((1u << 28) - (3u * P) / 2u) },
        { "wrap every unit near 2^28", "0:" + std::to_string((1u << 28) - 3000u) + ",1:" + std::to_string((1u << 28) - 2000u) + ",2:" +
          std::to_string((1u << 28) - 1000u) + ",3:" + std::to_string((1u << 28) - 4000u) + ",5:" + std::to_string((1u << 28) - 5u) },
        { "the card's counters", "0:114437783,1:164064481,2:247386399,3:85696931,5:21785212" },
        { "ISSUE_PIDX wraps 2^32", "p:" + std::to_string(0xFFFFFFFFu - (3u * PP) / 2u) },
        { "the card's counters and a wrapping ISSUE_PIDX", "0:114437783,1:164064481,2:247386399,3:85696931,5:21785212,p:" +
          std::to_string(0xFFFFFFFFu - PP) },
    };
    for (const auto & w : wraps) {
        age_obs o;
        char label[96];
        snprintf(label, sizeof(label), "aging: %s", w.what);
        age_cfg c{ label };
        c.init = w.init.c_str();
        if (run_aging(s, want, c, &o)) {
            CHECK(((o.sync_end[AGE_N - 1] - o.sync_boot) & SEQ28) == ((base.sync_end[AGE_N - 1] - base.sync_boot) & SEQ28), "%s: QCLEARs differ from the baseline's", label);
            CHECK(((o.dma_end[AGE_N - 1] - o.dma_boot) & SEQ28) == ((base.dma_end[AGE_N - 1] - base.dma_boot) & SEQ28), "%s: the DMA pushes differ", label);
            CHECK(memcmp(o.done, base.done, sizeof(o.done)) == 0, "%s: the last DONE r0-r6 differ from the run without a skip", label);
            check_logged(label, o, 0);
            printf("%s: %u launches OK\n", label, AGE_N);
        }
    }
    // 4. The card's failing session, replayed: the counters at its open (Q_PIDX 3317725366) and, before launch 3, the per-unit
    // pushes the session made until the crash (DMA 2^27 - 4.5 launches, the others as read from the card: QACT 15122912,
    // MVM 42288612, VU 28158609, SYNC 17102). The old runtime ends launch 5 with BAD_DEP on a QACT (the card's signature);
    // this one clears once. The skip adds 17102 SYNC entries to the unit's count.
    for (const char * sc : scheds) {
        const uint32_t n = (1u << 27) - (9u * P) / 2u;
        snprintf(skip, sizeof(skip), "3:%u,15122912,42288612,28158609,0,17102", n);
        age_obs o;
        char label[64];
        snprintf(label, sizeof(label), "aging: the card's session [%s]", sc);
        age_cfg c{ label };
        c.init = "0:114437783,1:164064481,2:247386399,3:85696931,5:21785212,p:3317725366";
        c.skip = skip;
        c.sched = sc;
        if (run_aging(s, want, c, &o)) {
            const uint32_t sync_more = ((o.sync_end[AGE_N - 1] - o.sync_boot) & SEQ28) - ((base.sync_end[AGE_N - 1] - base.sync_boot) & SEQ28);
            CHECK(((sync_more - 17102u) & SEQ28) == 1u, "%s: %u SYNC pushes more than the baseline, expected 17102 + 1 QCLEAR", label, sync_more);
            CHECK(memcmp(o.done, base.done, sizeof(o.done)) == 0, "%s: the last DONE r0-r6 differ from the run without a skip", label);
            check_logged(label, o, 1);
            printf("%s: %u launches OK, QCLEARs more: %u\n", label, AGE_N, (sync_more - 17102u) & SEQ28);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s IMAGE suite|errors|aging|perf [--scheds N]\n", argv[0]);
        return 2;
    }
    g_image = argv[1];
    struct stat st;
    if (stat(g_image, &st) != 0) {
        fprintf(stderr, "image %s missing: skipped\n", g_image);
        return 77;
    }
    uint32_t n_sched = 8;
    for (int i = 3; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--scheds") == 0) n_sched = uint32_t(atoi(argv[i + 1]));
        if (strcmp(argv[i], "--only") == 0) g_only = atoi(argv[i + 1]);
    }
    const std::string mode = argv[2];
    if (mode == "suite") {
        suite a = suite_route(), b = suite_mmid(), c = suite_mmid_small();
        run_scheds(a, n_sched);
        run_scheds(b, n_sched);
        run_scheds(c, 2u);
        for (const uint32_t t_max : { 8u, 4u, 3u, 1u }) {
            suite g = suite_mmid_group(t_max);
            run_scheds(g, n_sched);
        }
        for (const uint32_t t_max : { 8u, 4u }) {
            suite g = suite_mmid_pending(t_max);
            run_scheds(g, 2u);
        }
        suite tt = suite_mmid_tight();
        run_scheds(tt, n_sched);
        suite fo = suite_fold();
        run_scheds(fo, n_sched);
        suite ic = suite_idscache();
        run_scheds(ic, n_sched);
    } else if (mode == "aging") {
        run_aging_suite();
    } else if (mode == "perf") {
        // The cost of MOE_ROUTE at the production shapes (decode, T = 1): the core cycles and RISC-V instructions of a
        // list of 24 routing records (its own logits each), fixed schedule, to compare two builds of the selection.
        const struct { uint32_t n, k; double sd; } shapes[] = { { 128, 8, 1.0 }, { 128, 8, 3.0 }, { 256, 8, 0.5 }, { 256, 8, 1.0 },
                                                                 { 256, 8, 2.0 }, { 256, 8, 4.0 }, { 512, 16, 2.0 } };
        for (const auto & sh : shapes) {
            suite s{};
            s.name = "perf";
            s.cfg = base_cfg(4u << 20);
            s.seed = 0x9E4F + sh.n + uint64_t(sh.sd * 8);
            alloc al;
            g_logit_scale = sh.sd;
            for (uint32_t i = 0; i < 24; ++i) s.recs.push_back(make_route(s, al, sh.n, sh.k, 1, 0, 8, L_RANDOM, i % 4, (i + 1) % 4, (i + 2) % 4));
            printf("perf: %u experts, %u used, logits sd %.1f\n", sh.n, sh.k, sh.sd);
            run_scheds(s, 1u);
        }
    } else if (mode == "errors") {
        const uint32_t BAD = tsr::opl::RET_BAD_RECORD;
        const err_case cases[] = {
            { "id beyond the tensor", [] { return err_suite(0); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "negative id", [] { return err_suite(1); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "ROUTE flags", [] { return err_suite(2); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "ROUTE k > n", [] { return err_suite(3); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "MUL_MAT_ID fmt", [] { return err_suite(4); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "MUL_MAT_ID ids stride", [] { return err_suite(10); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "grouped: bad id, first pair", [] { return err_suite(6); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "grouped: bad id, middle pair", [] { return err_suite(7); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "grouped: negative id, last pair", [] { return err_suite(8); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "grouped: id 300 of 300 experts", [] { return err_suite(9); }, 1u, TSR_LCQ_R0_STATUS_TILE_ERR },
            { "FOLD with T > 1", [] { return err_fold(0); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "FOLD with one slot", [] { return err_fold(1); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
            { "FOLD with an unknown flag", [] { return err_fold(2); }, BAD, TSR_LCQ_R0_STATUS_KERNEL_ERR },
        };
        for (const err_case & c : cases) run_err(c);
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    return g_fail ? 1 : (printf("test_fw_moe_rv %s: all %ld checks passed\n", mode.c_str(), g_checks), 0);
}
