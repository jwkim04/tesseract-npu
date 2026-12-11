// test_fw_qsa_rv.cpp — fw_qsa_rv_*: the QSA kinds QSA_SCORE (0x25) and QSA_SELECT (0x26) (sw/ctrl/kernels/k_qsa.cpp,
// SW §7.5, SW-124 to SW-126) in the RISC-V image on tsr_rv, launched through the `graph` executor
// (docs/design/06-software-verification.md §10.2: per kind, a fixed and random schedules, race fatal, outputs bit-exact
// against the references).
//
//   test_fw_qsa_rv IMAGE suite GROUP [--scheds N] [--only NAME]
//       GROUP select    QSA_SELECT on score rows the test writes (the rows QSA_SCORE would): nv = K, K + 1, 2K, many more;
//                       equal scores across the boundary, all equal, zeros, NaN and +inf, near 2^-126 (the VU's flush of
//                       a difference); LINEAR rows with a = 0 mod 4 and with a = 1, 2, 3 mod 4 (pools that span two
//                       groups), with at least K and at least 2K groups (the bound of the groups read) and with fewer;
//                       general rows (POOL_IDXS, POOL_CELLS) with the largest maxima in other pools; tail cells 0 to 3;
//                       empty rows; more tied pools than the histogram holds; the header that asks for no mask. The sets
//                       also against a brute-force top-K over the row's own pools (test, not reference).
//             score     QSA_SCORE: the raw store (consecutive and scattered cells), pooling (padding entries, members
//                       in one group, in two and far apart, the cells of the tokens of the same record), the score of
//                       LINEAR rows (a mod 16 anywhere, a chunked row of 20,000 cells) and of general rows, T = 1 to T_MAX
//                       heads 4, the flags POOL_ONLY / SKIP_SCORE, a frequency scale; T_MAX 1, 4 and 8 (TSR_QSA_TMAX)
//             both      a list with QSA_SCORE, then QSA_SELECT on its score rows
//       Every plane byte and output row is compared with sw/ctrl/ref/qsa_ref.cpp on a twin simulator, DONE must be OK /
//       RET 0, the SW §4.7 observables must be equal under every schedule, and no write may leave the planes, the
//       score rows and the mask rows.
// Exit 0 when everything passed, 1 on a failure, 77 (skipped) when the image is missing.
#undef _GNU_SOURCE
#include "test_sim_obs.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "../ref/fw_sim_host.hpp"
#include "../ref/qsa_ref.hpp"
#include "tsr/opl.hpp"
#include "tsr/plan.hpp"
#include "tsr/plan_qsa.hpp"
#include "tsr_race.h"
#include "tsr_ref_vu.h"

namespace {

namespace qs = tsr::opl::qsas;
namespace ql = tsr::opl::qsel;
namespace pq = tsr::plan::qsa;
constexpr uint64_t LINE = 64u;
constexpr uint32_t NEG_INF = 0xFF800000u;
const char * g_image = nullptr;

uint32_t H(uint32_t ch, uint64_t beat) { return (ch << 28) | uint32_t(beat & 0x0FFFFFFFu); }
uint32_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
float b2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

struct wr_t {
    uint32_t ch;
    uint64_t byte;
    std::vector<uint8_t> d;
};
struct region_t {
    uint32_t ch;
    uint64_t lo, hi;      // beats
};
struct rec_t {
    uint32_t kind;
    std::array<uint32_t, 25> a{};
    std::vector<uint32_t> deps;
    uint32_t index = 0;
};

struct qcase {
    std::string name;
    tsr_config cfg{};
    uint32_t C = 4, LG = 0, n_kv = 0, cells = 0;
    std::vector<wr_t> writes;
    std::vector<region_t> regions;     // everything a record may write
    std::vector<rec_t> recs;
    std::vector<uint8_t> blob, pre;
    uint32_t opl_h = H(0, 0x40000u);
    uint64_t plane_beats = 0;
    uint32_t rawB = 0, memB = 0;
    // independent oracle for QSA_SELECT rows: the expected mask rows (empty: none) and where they are
    std::vector<std::vector<uint32_t>> want_mask;
    uint32_t mask_h = 0, mask_stride = 0;
};

tsr_config base_cfg(uint32_t t_max) {
    tsr_config c = TSR_CONFIG_U200;
    c.t_max = t_max;
    c.ch_bytes = 256ull << 20;
    c.caps = TSR_SIM_CAPS_IMPLEMENTED;
    return c;
}

void put(qcase & q, uint32_t h, const void * p, size_t n) {
    wr_t w;
    w.ch = h >> 28;
    w.byte = uint64_t(h & 0x0FFFFFFFu) * LINE;
    w.d.assign(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(p) + n);
    q.writes.push_back(std::move(w));
}
void put_words(qcase & q, uint32_t h, const std::vector<uint32_t> & v) { put(q, h, v.data(), v.size() * 4u); }
void put_region(qcase & q, uint32_t h, uint64_t beats, uint8_t fill) {
    wr_t w;
    w.ch = h >> 28;
    w.byte = uint64_t(h & 0x0FFFFFFFu) * LINE;
    w.d.assign(size_t(beats) * LINE, fill);
    q.writes.push_back(std::move(w));
    q.regions.push_back(region_t{h >> 28, h & 0x0FFFFFFFu, (h & 0x0FFFFFFFu) + beats});
}

// ---------------------------------------------------------------------------------------------
// Preload: the area's image and the list
// ---------------------------------------------------------------------------------------------
struct pre_item {
    uint32_t src_h;
    std::vector<uint8_t> data;
    uint32_t at = 0;
};

// pdesc image
std::vector<uint32_t> pdesc_image(uint32_t T, uint32_t n_kv, bool mask, const std::vector<std::array<uint32_t, 8>> & rows) {
    std::vector<uint32_t> v(tsr::opl::PDESC_HDR_WORDS + tsr::opl::PDESC_ROW_WORDS * T, 0u);
    v[0] = tsr::opl::PDESC_MAGIC;
    v[1] = T;
    v[2] = n_kv;
    v[3] = mask ? tsr::opl::PDESC_MASK : 0u;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < 8u; ++i) v[tsr::opl::PDESC_HDR_WORDS + 8u * t + i] = rows[t][i];
    return v;
}

struct list_builder {
    qcase & q;
    tsr::opl::writer w{ tsr::opl::F_STOP_ON_ERROR, 0x7173u };
    std::vector<pre_item> items;
    explicit list_builder(qcase & qq) : q(qq) {}
    uint32_t pre(uint32_t src_h, const std::vector<uint8_t> & data, bool kvidx) {
        const uint32_t at = kvidx ? w.pre_kv_idx(src_h, uint32_t(data.size() / 8u)) : w.add_preload(src_h, uint32_t(data.size()));
        items.push_back(pre_item{ src_h, data, at });
        return at;
    }
    void finish() {
        uint32_t i = 0;
        for (auto & r : q.recs) {
            if (r.kind == tsr::opl::K_QSA_SCORE) r.index = w.add(r.kind, r.a.data(), qs::NARGS, r.deps.data(), uint32_t(r.deps.size()));
            else r.index = w.add(r.kind, r.a.data(), ql::NARGS, r.deps.data(), uint32_t(r.deps.size()));
            ++i;
        }
        q.blob = w.finish();
        CHECK(w.ok() && !q.blob.empty(), "%s: OPL writer: %s", q.name.c_str(), w.error());
        q.pre.assign(size_t(w.pre_lines()) * LINE, 0);
        for (const auto & it : items) memcpy(q.pre.data() + it.at, it.data.data(), it.data.size());
        for (const auto & it : items) put(q, it.src_h, it.data.data(), it.data.size());
    }
};

// ---------------------------------------------------------------------------------------------
// The twin simulator: the references on the same data
// ---------------------------------------------------------------------------------------------
void fill_sim(tsr_sim * sim, const qcase & q) {
    for (const auto & w : q.writes) tsr_sim_dram_write(sim, w.ch, w.byte, w.d.data(), w.d.size());
    tsr_sim_dram_write(sim, q.opl_h >> 28, uint64_t(q.opl_h & 0x0FFFFFFFu) * LINE, q.blob.data(), q.blob.size());
}

tsr::ref::dram_view view_of(tsr_sim * sim, std::vector<uint8_t *> & chp) {
    const tsr_config * c = tsr_sim_config(sim);
    chp.resize(c->num_ch);
    for (uint32_t i = 0; i < c->num_ch; ++i) chp[i] = tsr_sim_dram(sim, i);
    return tsr::ref::dram_view{ chp.data(), c->num_ch, c->ch_bytes };
}

bool expected(const qcase & q, std::vector<std::vector<uint8_t>> * out) {
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = "fixed";
    tsr_sim * sim = tsr_sim_create_opts(&q.cfg, &so);
    if (sim == nullptr) return false;
    fill_sim(sim, q);
    std::vector<uint8_t *> chp, rawp(q.C), memp(q.C);
    const tsr::ref::dram_view v = view_of(sim, chp);
    for (uint32_t c = 0; c < q.C; ++c) {
        rawp[c] = chp[c] + uint64_t(q.rawB) * LINE;
        memp[c] = chp[c] + uint64_t(q.memB) * LINE;
    }
    bool ok = true;
    for (const auto & r : q.recs) {
        int st;
        if (r.kind == tsr::opl::K_QSA_SCORE) st = tsr::ref::qsa_score_ref(v, r.a.data(), q.pre.data(), q.pre.size(), rawp.data(), memp.data(), q.C);
        else st = tsr::ref::qsa_select_ref(v, r.a.data(), q.pre.data(), q.pre.size());
        CHECK(st == tsr::ref::QSA_OK, "%s: reference of op %u failed (%d)", q.name.c_str(), r.index, st);
        ok = ok && st == tsr::ref::QSA_OK;
    }
    for (const auto & g : q.regions) out->push_back(std::vector<uint8_t>(v.ch[g.ch] + g.lo * LINE, v.ch[g.ch] + g.hi * LINE));
    tsr_sim_destroy(sim);
    return ok;
}

struct run_obs {
    obs o;
    uint32_t done[7];
};

bool run_case(const qcase & q, const char * sched, const std::vector<std::vector<uint8_t>> & want, run_obs * out) {
    tsr_sim_opts so;
    memset(&so, 0, sizeof(so));
    so.sched = sched;
    so.race = 2;
    so.threads = 4;
    tsr_sim * sim = tsr_sim_create_opts(&q.cfg, &so);
    CHECK(sim != nullptr, "%s: simulator", q.name.c_str());
    if (sim == nullptr) return false;
    fill_sim(sim, q);
    obs_attach(&out->o, sim);
    fwh h;
    bool ok = fwh_open(&h, sim, g_image) == 0;
    CHECK(ok, "%s [%s]: boot", q.name.c_str(), sched);
    const int gi = ok ? fwh_kernel(&h, "graph") : -1;
    CHECK(!ok || gi >= 0, "%s: no graph kernel in the image", q.name.c_str());
    if (ok && gi >= 0) {
        const uint32_t a[7] = { q.opl_h, uint32_t(q.blob.size()), tsr::opl::LF_VERIFY_CRC, 0, 0, 0, 0 };
        ok = fwh_launch(&h, uint32_t(gi), a, 0) == 0;
        CHECK(ok, "%s [%s]: launch", q.name.c_str(), sched);
    }
    if (ok) {
        CHECK(TSR_GET(h.done[0], TSR_LCQ_R0_TYPE) == TSR_LCQ_R0_TYPE_DONE && fwh_status(&h) == TSR_LCQ_R0_STATUS_OK && fwh_ret(&h) == 0,
              "%s [%s]: DONE 0x%08x RET 0x%08x (err ticket 0x%08x info 0x%08x w0 0x%08x pidx %u)", q.name.c_str(), sched, h.done[0],
              h.done[2], h.done[3], h.done[4], h.done[5], h.done[6]);
        for (int i = 0; i < 7; ++i) out->done[i] = h.done[i];
        for (size_t i = 0; i < q.regions.size(); ++i) {
            const region_t & g = q.regions[i];
            const uint8_t * got = tsr_sim_dram(sim, g.ch) + g.lo * LINE;
            const std::vector<uint8_t> & w = want[i];
            if (memcmp(got, w.data(), w.size()) != 0) {
                size_t k = 0;
                while (got[k] == w[k]) ++k;
                CHECK(0, "%s [%s]: region %zu (ch%u beat %llu) differs at byte %zu (0x%08x, expected 0x%08x)", q.name.c_str(), sched, i,
                      g.ch, (unsigned long long)g.lo, k, get_u32_le(got + (k & ~size_t(3))), get_u32_le(w.data() + (k & ~size_t(3))));
            }
        }
        obs_finish(&out->o, sim);
        // no write outside the regions
        for (uint32_t i = 0; i < out->o.n_dram; ++i) {
            const ival_t & x = out->o.dram_wr[i];
            bool inside = false;
            for (const auto & g : q.regions)
                if (g.ch == x.ch && x.lo >= g.lo && x.hi <= g.hi) inside = true;
            CHECK(inside, "%s [%s]: a write outside the output regions: ch%u beats [%llu, %llu)", q.name.c_str(), sched, x.ch,
                  (unsigned long long)x.lo, (unsigned long long)x.hi);
        }
        // the independent oracle of the selection (mask rows)
        if (!q.want_mask.empty()) {
            const uint32_t lm = pq::score_lines(q.n_kv);
            for (size_t t = 0; t < q.want_mask.size(); ++t) {
                if (q.want_mask[t].empty()) continue;
                const uint8_t * row = tsr_sim_dram(sim, q.mask_h >> 28) + (uint64_t(q.mask_h & 0x0FFFFFFFu) + t * q.mask_stride) * LINE;
                for (uint32_t c = 0; c < 16u * lm; ++c) {
                    const uint32_t got = get_u32_le(row + 4u * c), exp = q.want_mask[t][c];
                    if (got != exp) {
                        if (getenv("TSR_QSA_DEBUG")) {
                            for (uint32_t c2 = 0; c2 < 16u * lm; c2 += 4)
                                if (get_u32_le(row + 4u * c2) != q.want_mask[t][c2]) fprintf(stderr, "  row %zu pool-cell %u: got 0x%08x want 0x%08x\n", t, c2, get_u32_le(row + 4u * c2), q.want_mask[t][c2]);
                        }
                        CHECK(0, "%s [%s]: mask row %zu cell %u: 0x%08x, the brute-force set gives 0x%08x", q.name.c_str(), sched, t, c, got, exp);
                        break;
                    }
                }
            }
        }
        const tsr_race_report * rr = nullptr;
        const size_t reports = tsr_sim_race_reports(sim, &rr);
        CHECK(reports == 0, "%s [%s]: %zu race reports", q.name.c_str(), sched, reports);
        printf("%s [%s]: %zu ops, %llu core cycles, %llu RV instructions\n", q.name.c_str(), sched, q.recs.size(), (unsigned long long)h.cycles,
               (unsigned long long)out->o.instret);
    }
    fwh_close(&h);
    tsr_sim_destroy(sim);
    return ok;
}

uint32_t g_scheds = 3;

void run_scheds(qcase & q) {
    std::vector<std::vector<uint8_t>> want;
    if (!expected(q, &want)) return;
    std::vector<run_obs> runs(g_scheds);
    bool ok = true;
    for (uint32_t k = 0; k < g_scheds; ++k) {
        char sched[64];
        if (k == 0) snprintf(sched, sizeof(sched), "fixed");
        else snprintf(sched, sizeof(sched), "random:%u", 3000u + k);
        ok = run_case(q, sched, want, &runs[k]) && ok;
        if (k > 0 && ok) {
            char what[160];
            snprintf(what, sizeof(what), "%s: %s vs fixed", q.name.c_str(), sched);
            obs_equal(&runs[0].o, &runs[k].o, what);
            CHECK(memcmp(runs[0].done, runs[k].done, sizeof(runs[0].done)) == 0, "%s: DONE r0-r6 differ", what);
        }
    }
    for (auto & r : runs) obs_free(&r.o);
}

// ---------------------------------------------------------------------------------------------
// Data generators
// ---------------------------------------------------------------------------------------------
float rnd_normal(rng_t * r, double mul = 1.0) { return float(rng_normal(r) * mul); }

// the planes of the cache before the list: random rows for cells [0, n) of both
struct planes_t {
    std::vector<std::vector<uint8_t>> raw, mem;
};
// trap: the raw keys of four consecutive cells are +8e6, +0.2, -8e6 and 0 in every element, so the pooled sum is 0 in the CPU's
// order ((p0 + p1) + p2: the 0.2 is absorbed by 8e6) and 0.2 in any other order. A pooled key that adds the members in another
// order differs by a whole key, not by a rounding.
void make_planes(qcase & q, rng_t * r, uint32_t n_raw, uint32_t n_mem, bool pooled = false, bool trap = false) {
    const tsr_kv_geom g = { 128u, q.C, q.LG };
    q.plane_beats = tsr_kv_plane_beats(&g);
    q.rawB = 0x200000u;
    q.memB = q.rawB + uint32_t((q.plane_beats + 63u) & ~63ull);
    std::vector<std::vector<uint8_t>> raw(q.C, std::vector<uint8_t>(size_t(q.plane_beats) * LINE, 0)),
        mem(q.C, std::vector<uint8_t>(size_t(q.plane_beats) * LINE, 0));
    std::vector<uint8_t *> rp(q.C), mp(q.C);
    for (uint32_t c = 0; c < q.C; ++c) {
        rp[c] = raw[c].data();
        mp[c] = mem[c].data();
    }
    std::vector<float> x(128u);
    std::vector<uint8_t> qa(size_t(tsr_qa_lines(TSR_QA_A32, 128u)) * LINE);
    for (uint32_t cell = 0; cell < n_raw; ++cell) {
        for (auto & v : x) v = rnd_normal(r);
        if (trap) {
            static const float tv[4] = { 8.0e6f, 0.2f, -8.0e6f, 0.0f };
            for (auto & v : x) v = tv[cell & 3u];
        }
        tsr_qact(TSR_QA_A32, x.data(), 128u, qa.data());
        tsr_ref_kvst(TSR_KV_V, &g, rp.data(), cell, 1u, qa.data(), 0u, nullptr);
    }
    for (uint32_t cell = 0; cell < n_mem; ++cell) {
        if (!pooled || (cell & 3u) == 0u)                // pooled: the pooled key is at all four member cells of a pool
            for (auto & v : x) v = rnd_normal(r);
        tsr_qact(TSR_QA_A32, x.data(), 128u, qa.data());
        tsr_ref_kvst(TSR_KV_K, &g, mp.data(), cell, 1u, qa.data(), 0u, nullptr);
    }
    for (uint32_t c = 0; c < q.C; ++c) {
        put(q, H(c, q.rawB), raw[c].data(), raw[c].size());
        put(q, H(c, q.memB), mem[c].data(), mem[c].size());
        q.regions.push_back(region_t{ c, q.rawB, q.rawB + q.plane_beats });
        q.regions.push_back(region_t{ c, q.memB, q.memB + q.plane_beats });
    }
}

// ---------------------------------------------------------------------------------------------
// QSA_SELECT cases
// ---------------------------------------------------------------------------------------------
enum dist_t { D_RAND, D_TIES, D_ZERO, D_SAME, D_SPECIAL, D_TINY, D_RAMP, D_MANYZERO };

struct rowp {
    bool linear = true;
    uint32_t a = 0, nv = 0, nt = 0, p0 = 0;
    bool others = false;       // general: the pools outside the row's run score huge
    dist_t dist = D_RAND;
};

struct selp {
    const char * name;
    uint32_t t_max, n_kv, K, n_pool;
    std::vector<rowp> rows;
    bool mask = true;
    bool exact_oracle = true;
};

uint32_t draw(rng_t * r, dist_t d, uint32_t j, uint32_t n) {
    switch (d) {
        case D_RAND: return rng_below(r, 10) < 3 ? 0u : f2b(float(std::fabs(rng_normal(r)) * 3.0));
        case D_TIES: { static const float v[4] = { 0.0f, 0.5f, 1.0f, 2.0f }; return f2b(v[rng_below(r, 4)]); }
        case D_ZERO: return 0u;
        case D_SAME: return f2b(1.5f);
        case D_SPECIAL: {
            const uint32_t k = rng_below(r, 12);
            if (k == 0) return 0x7FC00000u;
            if (k == 1) return 0x7F800000u;
            if (k == 2) return 0x7FA00001u;
            return rng_below(r, 4) == 0 ? 0u : f2b(float(std::fabs(rng_normal(r))));
        }
        case D_TINY: {   // multiples of 2^-149 around the smallest normal: differences that flush
            const uint32_t k = rng_below(r, 8);
            return 0x00800000u + k - (k > 4 ? 6u : 0u);
        }
        case D_RAMP: return f2b(float(j) * (1.0f / float(n ? n : 1)));
        case D_MANYZERO: return rng_below(r, 40) == 0 ? f2b(float(std::fabs(rng_normal(r)))) : 0u;
    }
    return 0u;
}

void make_select(const selp & p, std::vector<qcase> & out) {
    qcase q;
    q.name = std::string("select-") + p.name + "-tmax" + std::to_string(p.t_max);
    q.cfg = base_cfg(p.t_max);
    q.C = q.cfg.num_ch;
    q.n_kv = p.n_kv;
    q.LG = tsr_kv_lg_min(p.n_kv, q.C);
    uint64_t seed = 0x71735f31u;
    for (const char * s = p.name; *s; ++s) seed = seed * 131u + uint8_t(*s);
    rng_t r = { seed };
    const uint32_t T = uint32_t(p.rows.size()), lm = pq::score_lines(p.n_kv), lg = pq::gm_lines(p.n_kv);
    const uint32_t srow = lm + lg + 1u;                   // SCORE stride (a spare line)
    const uint32_t mstride = lm + 1u;
    // pool arrays: pool p has the cells perm[4p .. 4p + 3]; the tails come from the cells after them
    std::vector<uint32_t> perm(p.n_kv), pidx(size_t(4) * p.n_pool, 0u), pcell(p.n_pool, 0u);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = p.n_kv - 1u; i > 0; --i) std::swap(perm[i], perm[rng_below(&r, i + 1u)]);
    const bool any_general = std::any_of(p.rows.begin(), p.rows.end(), [](const rowp & x) { return !x.linear; });
    if (any_general) {
        CHECK(4ull * p.n_pool + 3 <= p.n_kv, "%s: n_kv too small for the pools", q.name.c_str());
        for (uint32_t pl = 0; pl < p.n_pool; ++pl) {
            for (uint32_t k = 0; k < 4u; ++k) pidx[4u * pl + k] = perm[4u * pl + k];
            pcell[pl] = pidx[4u * pl + 3];
        }
    }
    // placement
    const uint32_t score_h = H(2, 0x10000u), mask_h = H(0, 0x80000u), pidx_h = H(1, 0x40000u), pcell_h = H(1, 0x60000u),
                   pdesc_h = H(0, 0x20000u);
    put_region(q, score_h, uint64_t(T) * srow, 0xA5);
    put_region(q, mask_h, uint64_t(T) * mstride, 0x5A);
    q.mask_h = mask_h;
    q.mask_stride = mstride;
    put_words(q, pidx_h, std::vector<uint32_t>(pidx.begin(), pidx.end()));
    put_words(q, pcell_h, pcell);
    std::vector<std::array<uint32_t, 8>> pd(T);
    q.want_mask.assign(T, {});
    for (uint32_t t = 0; t < T; ++t) {
        const rowp & x = p.rows[t];
        std::vector<uint32_t> sc(x.nv);
        for (uint32_t j = 0; j < x.nv; ++j) sc[j] = draw(&r, x.dist, j, x.nv);
        std::vector<uint32_t> cells(x.nv);         // the cell a pool's score is at
        std::vector<uint32_t> members;             // its member cells
        std::vector<uint32_t> tails;
        std::vector<uint32_t> line_words(size_t(16) * lm, 0u);
        if (x.linear) {
            CHECK(uint64_t(x.a) + 4ull * x.nv + x.nt <= p.n_kv, "%s: row %u does not fit", q.name.c_str(), t);
            for (uint32_t j = 0; j < x.nv; ++j) {
                cells[j] = x.a + 4u * j;
                for (uint32_t k = 0; k < 4u; ++k) members.push_back(x.a + 4u * j + k);
            }
            for (uint32_t j = 0; j < x.nt; ++j) tails.push_back(x.a + 4u * x.nv + j);
            pd[t] = { tsr::opl::PDESC_LINEAR, x.p0, x.nv, x.a, x.nt, 0, 0, 0 };
        } else {
            CHECK(x.p0 + x.nv <= p.n_pool, "%s: row %u pools", q.name.c_str(), t);
            for (uint32_t j = 0; j < x.nv; ++j) {
                cells[j] = pcell[x.p0 + j];
                for (uint32_t k = 0; k < 4u; ++k) members.push_back(pidx[4u * (x.p0 + j) + k]);
            }
            for (uint32_t j = 0; j < x.nt; ++j) tails.push_back(perm[4u * p.n_pool + j]);
            pd[t] = { 0u, x.p0, x.nv, 0u, x.nt, x.nt > 0 ? tails[0] : 0u, x.nt > 1 ? tails[1] : 0u, x.nt > 2 ? tails[2] : 0u };
        }
        for (uint32_t j = 0; j < x.nv; ++j) line_words[cells[j]] = sc[j];
        if (x.linear)                                   // the pooled key is at all four member cells: one score
            for (uint32_t j = 0; j < x.nv; ++j)
                for (uint32_t k = 1; k < 4u; ++k) line_words[cells[j] + k] = sc[j];
        if (!x.linear && x.others)
            for (uint32_t pl = 0; pl < p.n_pool; ++pl)
                if (pl < x.p0 || pl >= x.p0 + x.nv) line_words[pcell[pl]] = f2b(1.0e30f);
        // the score and maxima lines QSA_SCORE writes for this row
        uint32_t g0 = 0, g1 = lm;
        if (x.linear) {
            if (x.nv == 0) { g0 = g1 = 0; }
            else { g0 = (x.a >> 4) & ~15u; g1 = (x.a + 4u * x.nv + 15u) >> 4; }
        }
        if (g1 > g0) {
            put(q, score_h + uint32_t(t * srow + g0), line_words.data() + size_t(16) * g0, size_t(16) * (g1 - g0) * 4u);
            std::vector<uint32_t> gm(size_t((g1 + 15u) / 16u - g0 / 16u) * 16u, 0u);
            for (uint32_t g = g0; g < g1; ++g)
                gm[g - g0] = tsr_ref_red_row(TSR_RED_KIND_MAX, TSR_RED_POST_NONE, line_words.data() + size_t(16) * g, 16u, 0u, 0u);
            put_words(q, score_h + uint32_t(t * srow + lm + g0 / 16u), gm);
        }
        // the brute-force oracle
        if (p.exact_oracle && x.dist != D_TINY) {
            std::vector<uint32_t> m(size_t(16) * lm, NEG_INF);
            auto nan = [](uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu) != 0u; };
            std::vector<uint32_t> idx;
            for (uint32_t j = 0; j < x.nv; ++j)
                if (!nan(sc[j])) idx.push_back(j);
            std::vector<uint8_t> keep(x.nv, 0);
            if (x.nv <= p.K) {
                std::fill(keep.begin(), keep.end(), 1);
            } else if (idx.size() <= p.K) {
                for (uint32_t j : idx) keep[j] = 1;
            } else {
                std::sort(idx.begin(), idx.end(), [&](uint32_t u, uint32_t v) { return sc[u] != sc[v] ? sc[u] > sc[v] : u < v; });
                for (uint32_t i = 0; i < p.K; ++i) keep[idx[i]] = 1;
            }
            for (uint32_t j = 0; j < x.nv; ++j)
                if (keep[j])
                    for (uint32_t k = 0; k < 4u; ++k) m[members[4u * j + k]] = 0u;
            for (uint32_t c : tails) m[c] = 0u;
            if (p.mask) q.want_mask[t] = m;
        }
    }
    put_words(q, pdesc_h, pdesc_image(T, p.n_kv, p.mask, pd));
    list_builder lb(q);
    std::vector<uint8_t> pdb(tsr::opl::pdesc_bytes(T));
    {
        const std::vector<uint32_t> img = pdesc_image(T, p.n_kv, p.mask, pd);
        memcpy(pdb.data(), img.data(), pdb.size());
    }
    const uint32_t pre_pd = lb.pre(pdesc_h, pdb, false);
    rec_t rc;
    rc.kind = tsr::opl::K_QSA_SELECT;
    rc.a[ql::MASK] = mask_h;
    rc.a[ql::MASK_STRIDE] = mstride;
    rc.a[ql::SCORE] = score_h;
    rc.a[ql::SCORE_STRIDE] = srow;
    rc.a[ql::PDESC] = pre_pd;
    rc.a[ql::K] = p.K;
    rc.a[ql::N_KV] = p.n_kv;
    rc.a[ql::T] = T;
    rc.a[ql::POOL_IDXS] = pidx_h;
    rc.a[ql::POOL_CELLS] = pcell_h;
    rc.a[ql::N_POOL] = p.n_pool;
    rc.a[ql::FLAGS] = 0;
    q.recs.push_back(rc);
    lb.finish();
    out.push_back(std::move(q));
}

std::vector<selp> select_cases() {
    std::vector<selp> v;
    auto lin = [](uint32_t a, uint32_t nv, uint32_t nt, dist_t d = D_RAND) { rowp r; r.linear = true; r.a = a; r.nv = nv; r.nt = nt; r.dist = d; return r; };
    auto gen = [](uint32_t p0, uint32_t nv, uint32_t nt, bool others, dist_t d = D_RAND) { rowp r; r.linear = false; r.p0 = p0; r.nv = nv; r.nt = nt; r.others = others; r.dist = d; return r; };
    // K = 8 (tiny model style): the boundary
    v.push_back({ "boundary-lin", 8, 1024, 8, 256, { lin(0, 8, 3), lin(0, 9, 3), lin(0, 16, 0), lin(0, 7, 2), lin(0, 8, 0, D_TIES), lin(0, 9, 1, D_TIES), lin(0, 16, 2, D_TIES) } });
    v.push_back({ "boundary-gen", 8, 1024, 8, 200, { gen(0, 8, 3, false), gen(0, 9, 3, false), gen(5, 16, 0, true), gen(3, 7, 2, false), gen(0, 9, 1, true, D_TIES), gen(7, 16, 2, true, D_TIES) } });
    v.push_back({ "alignments", 8, 2048, 8, 64, { lin(0, 80, 3), lin(1, 80, 3), lin(2, 80, 1), lin(3, 80, 0), lin(4, 80, 2), lin(13, 80, 3), lin(15, 66, 2), lin(17, 200, 1) } });
    v.push_back({ "dist", 8, 2048, 8, 120, { lin(0, 100, 2, D_TIES), lin(0, 100, 0, D_ZERO), lin(1, 100, 3, D_SAME), lin(2, 100, 1, D_MANYZERO), lin(0, 100, 3, D_RAMP), lin(3, 100, 2, D_SPECIAL),
                                           lin(0, 100, 3, D_TINY), gen(0, 100, 2, true, D_TIES), gen(10, 100, 0, true, D_ZERO), gen(0, 100, 3, true, D_SAME), gen(0, 100, 1, true, D_SPECIAL), gen(0, 100, 2, true, D_MANYZERO) } });
    v.push_back({ "few-groups", 8, 256, 8, 40, { lin(0, 20, 3), lin(0, 28, 3), lin(2, 30, 3), lin(0, 60, 0) } });      // fewer than K groups: the bound is 0
    v.push_back({ "tiny-bound", 4, 4096, 4, 1000, { lin(0, 300, 3, D_RAND), lin(1, 300, 3, D_RAND), lin(2, 17, 3), lin(0, 5, 3), lin(0, 4, 3), lin(0, 6, 0) } });
    v.push_back({ "special-empty", 8, 512, 8, 100, { lin(0, 0, 0), lin(40, 0, 3), lin(16, 0, 0), gen(0, 0, 0, false), gen(0, 0, 3, false), lin(0, 1, 0), lin(0, 120, 3, D_SPECIAL) } });
    v.push_back({ "nomask", 8, 1024, 8, 64, { lin(0, 100, 3), lin(0, 5, 3) }, false });
    // K = 64: many ties past the boundary; more tied pools than 256 and than 1000
    v.push_back({ "ties-many", 4, 8192, 64, 1200, { lin(0, 1100, 3, D_ZERO), lin(3, 1100, 2, D_SAME), lin(0, 600, 0, D_MANYZERO), lin(1, 1000, 3, D_TIES), gen(0, 1100, 3, true, D_ZERO), gen(0, 300, 1, true, D_MANYZERO) } });
    // K = 512 (the model's budget): nv = K, K + 1, 2K, 8K
    v.push_back({ "k512", 1, 40000, 512, 9000, { lin(0, 512, 3), lin(0, 513, 3), lin(0, 1024, 2), lin(0, 8192, 3, D_RAND), lin(3, 8192, 0, D_TIES), lin(2, 2000, 3, D_MANYZERO), lin(0, 1500, 1, D_ZERO) } });
    // one row per case, K = 512, for the cycle counts of the record (the "core cycles" of the run line, with --only meas-)
    v.push_back({ "meas-512", 1, 8192, 512, 1100, { lin(0, 512, 0) } });
    v.push_back({ "meas-513", 1, 8192, 512, 1100, { lin(0, 513, 0) } });
    v.push_back({ "meas-2048", 1, 16384, 512, 2100, { lin(0, 2048, 0) } });
    v.push_back({ "meas-1024", 1, 8192, 512, 1100, { lin(0, 1024, 0) } });
    v.push_back({ "meas-8192", 1, 40000, 512, 8300, { lin(0, 8192, 0) } });
    v.push_back({ "meas-8192-a1", 1, 40000, 512, 8300, { lin(1, 8192, 0) } });
    v.push_back({ "meas-8192-zero", 1, 40000, 512, 8300, { lin(0, 8192, 0, D_ZERO) } });
    v.push_back({ "meas-8192-gen", 1, 40000, 512, 8300, { gen(0, 8192, 0, false) } });
    v.push_back({ "k512-gen", 8, 40000, 512, 9000, { gen(0, 512, 3, false), gen(0, 513, 3, true), gen(100, 2000, 2, true), gen(0, 2000, 0, true, D_TIES) } });
    return v;
}

// ---------------------------------------------------------------------------------------------
// QSA_SCORE cases
// ---------------------------------------------------------------------------------------------
struct scp {
    const char * name;
    uint32_t t_max, n_kv, T, G, n_old, n_new;
    std::vector<rowp> rows;           // per token (linear: a, nv; general)
    uint32_t flags = 0;
    uint32_t members = 0;             // 0 consecutive, 1 scattered (far apart), 2 straddling a group edge, 3 mixed
    uint32_t pad_every = 0;           // every n-th entry is padding
    bool fs = false;
    bool kidx_scatter = false;
    bool then_select = false;
    uint32_t K = 8;
    bool trap = false;                // the raw keys of make_planes' order trap
};

void make_score(const scp & p, std::vector<qcase> & out) {
    qcase q;
    q.name = std::string("score-") + p.name + "-tmax" + std::to_string(p.t_max);
    q.cfg = base_cfg(p.t_max);
    q.C = q.cfg.num_ch;
    q.n_kv = p.n_kv;
    q.LG = tsr_kv_lg_min(p.n_kv, q.C);
    uint64_t seed = 0x71735f32u;
    for (const char * s = p.name; *s; ++s) seed = seed * 131u + uint8_t(*s);
    rng_t r = { seed };
    const uint32_t T = p.T, G = p.G, lm = pq::score_lines(p.n_kv), lg = pq::gm_lines(p.n_kv);
    const uint32_t srow = lm + lg + 1u, mstride = lm + 1u;
    const uint32_t cells = 16u * q.C * q.LG;
    make_planes(q, &r, p.n_old, p.n_old, p.then_select, p.trap);
    const uint32_t kraw_h = H(1, 0x10000u), qidx_h = H(1, 0x20000u), score_h = H(2, 0x10000u), newp_h = H(3, 0x10000u),
                   newpos_h = H(3, 0x20000u), knorm_h = H(3, 0x30000u), pdesc_h = H(0, 0x20000u), kidx_h = H(0, 0x21000u),
                   mask_h = H(0, 0x80000u), pidx_h = H(1, 0x40000u), pcell_h = H(1, 0x60000u);
    const bool scoring = (p.flags & (qs::FLAG_POOL_ONLY | qs::FLAG_SKIP_SCORE)) == 0u;
    if (scoring) put_region(q, score_h, uint64_t(T) * srow, 0xA5);
    // raw rows of the new tokens and their cells
    const uint32_t kraw_stride = 8u + 1u, qidx_stride = 8u * G + 2u;
    std::vector<float> row(128u);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<uint32_t> kr(16u * 8u, 0u);
        for (uint32_t j = 0; j < 128u; ++j) kr[j] = f2b(rnd_normal(&r));
        put_words(q, kraw_h + t * kraw_stride, kr);
        std::vector<uint32_t> qr(size_t(16) * 8u * G, 0u);
        for (uint32_t j = 0; j < 128u * G; ++j) qr[j] = f2b(rnd_normal(&r));
        put_words(q, qidx_h + t * qidx_stride, qr);
    }
    std::vector<uint32_t> kcells(T);
    for (uint32_t t = 0; t < T; ++t) kcells[t] = p.kidx_scatter ? (p.n_old + 7u * t * 5u + (t & 1u)) % std::min(cells, p.n_kv) : p.n_old + t;
    std::vector<uint8_t> kidx(8u * T, 0);
    for (uint32_t t = 0; t < T; ++t) memcpy(kidx.data() + 8u * t, &kcells[t], 4);
    // new pool entries
    std::vector<uint32_t> newp(size_t(4) * std::max(1u, p.n_new), 0u), newpos(std::max(1u, p.n_new), 0u);
    for (uint32_t i = 0; i < p.n_new; ++i) {
        uint32_t m[4];
        const uint32_t mode = p.members == 3 ? rng_below(&r, 3) : p.members;
        if (mode == 0) {
            const uint32_t b = (4u * (rng_below(&r, std::max(1u, p.n_old / 4u))));
            for (uint32_t k = 0; k < 4u; ++k) m[k] = b + k;
        } else if (mode == 1) {
            for (uint32_t k = 0; k < 4u; ++k) m[k] = rng_below(&r, std::min(cells, p.n_kv));
        } else {
            const uint32_t b = 16u * (1u + rng_below(&r, std::max(1u, p.n_old / 16u - 1u))) - 2u;
            for (uint32_t k = 0; k < 4u; ++k) m[k] = b + k;
        }
        if (i < p.n_new && (i % 5u) == 1u) {                 // a member that is a cell of a token of this record
            m[3] = kcells[rng_below(&r, T)];
        }
        for (uint32_t k = 0; k < 4u; ++k) newp[4u * i + k] = m[k];
        if (p.pad_every != 0 && (i % p.pad_every) == p.pad_every - 1u) {
            const uint32_t c = rng_below(&r, std::min(cells, p.n_kv));
            for (uint32_t k = 0; k < 4u; ++k) newp[4u * i + k] = c;
        }
        newpos[i] = p.n_old + 3u * i + rng_below(&r, 3);
    }
    put_words(q, newp_h, newp);
    put_words(q, newpos_h, newpos);
    std::vector<uint32_t> kn(128u);
    for (auto & v : kn) v = f2b(1.0f + 0.1f * rnd_normal(&r));
    put_words(q, knorm_h, kn);
    // PDESC
    std::vector<std::array<uint32_t, 8>> pd(T);
    std::vector<uint32_t> pidx(4u * 64u, 0u), pcell(64u, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        const rowp & x = t < p.rows.size() ? p.rows[t] : rowp();
        if (x.linear) pd[t] = { tsr::opl::PDESC_LINEAR, x.p0, x.nv, x.a, x.nt, 0, 0, 0 };
        else pd[t] = { 0u, x.p0, x.nv, 0u, x.nt, 0, 0, 0 };
    }
    // pools for a following QSA_SELECT of general rows: pool p = cells 4p .. 4p + 3
    for (uint32_t pl = 0; pl < 64u; ++pl) {
        for (uint32_t k = 0; k < 4u; ++k) pidx[4u * pl + k] = 4u * pl + k;
        pcell[pl] = 4u * pl + 3u;
    }
    put_words(q, pidx_h, pidx);
    put_words(q, pcell_h, pcell);
    std::vector<uint8_t> pdb(tsr::opl::pdesc_bytes(T));
    {
        const std::vector<uint32_t> img = pdesc_image(T, p.n_kv, p.then_select, pd);
        memcpy(pdb.data(), img.data(), pdb.size());
    }
    list_builder lb(q);
    const uint32_t pre_k = lb.pre(kidx_h, kidx, true);
    const uint32_t pre_pd = lb.pre(pdesc_h, pdb, false);
    rec_t rc;
    rc.kind = tsr::opl::K_QSA_SCORE;
    auto & a = rc.a;
    a[qs::SCORE] = score_h;
    a[qs::SCORE_STRIDE] = srow;
    a[qs::KRAW] = kraw_h;
    a[qs::KRAW_STRIDE] = kraw_stride;
    a[qs::QIDX] = qidx_h;
    a[qs::QIDX_STRIDE] = qidx_stride;
    a[qs::RAW_PLANE] = q.rawB;
    a[qs::MEM_PLANE] = q.memB;
    a[qs::GEOM] = tsr::opl::geom_word(2u, q.LG);
    a[qs::KIDX] = pre_k;
    a[qs::NEWP] = newp_h;
    a[qs::NEWPOS] = newpos_h;
    a[qs::N_NEW] = p.n_new;
    a[qs::KNORM_W] = knorm_h;
    a[qs::EPS] = f2b(1e-6f);
    a[qs::INV_D] = f2b(1.0f / 128.0f);
    a[qs::ROPE_TS] = f2b(powf(1.0e7f, -2.0f / 64.0f));
    a[qs::ROPE_M] = f2b(1.0f);
    a[qs::ROPE_FS] = f2b(p.fs ? 0.5f : 1.0f);
    a[qs::ROPE_DIMS] = 64u | (128u << 16);
    a[qs::W_HEAD] = f2b(1.0f / sqrtf(128.0f));
    a[qs::PDESC] = pre_pd;
    a[qs::N_KV] = p.n_kv;
    a[qs::T_HEADS] = T | (G << 16);
    a[qs::FLAGS] = p.flags;
    q.recs.push_back(rc);
    if (p.then_select) {
        put_region(q, mask_h, uint64_t(T) * mstride, 0x5A);
        rec_t rs;
        rs.kind = tsr::opl::K_QSA_SELECT;
        rs.a[ql::MASK] = mask_h;
        rs.a[ql::MASK_STRIDE] = mstride;
        rs.a[ql::SCORE] = score_h;
        rs.a[ql::SCORE_STRIDE] = srow;
        rs.a[ql::PDESC] = pre_pd;
        rs.a[ql::K] = p.K;
        rs.a[ql::N_KV] = p.n_kv;
        rs.a[ql::T] = T;
        rs.a[ql::POOL_IDXS] = pidx_h;
        rs.a[ql::POOL_CELLS] = pcell_h;
        rs.a[ql::N_POOL] = 64u;
        rs.deps.push_back(0u);
        q.recs.push_back(rs);
    }
    lb.finish();
    out.push_back(std::move(q));
}

std::vector<scp> score_cases() {
    std::vector<scp> v;
    auto lin = [](uint32_t a, uint32_t nv) { rowp r; r.linear = true; r.a = a; r.nv = nv; return r; };
    auto gen = []() { rowp r; r.linear = false; return r; };
    // name, t_max, n_kv, T, G, n_old, n_new, rows, flags, members, pad_every, fs, kidx_scatter, then_select, K
    v.push_back({ "dec-1", 4, 512, 1, 4, 200, 1, { lin(0, 50) }, 0, 0, 0 });
    v.push_back({ "dec-pad", 4, 512, 1, 4, 200, 4, { lin(0, 50) }, 0, 3, 2 });
    v.push_back({ "tile", 8, 1024, 2, 4, 300, 17, { lin(0, 60), lin(5, 70) }, 0, 3, 5 });
    v.push_back({ "pools-multi-tile", 4, 2048, 3, 4, 500, 40, { lin(7, 100), lin(2, 90), lin(0, 120) }, 0, 3, 7 });
    v.push_back({ "g8", 8, 1024, 4, 8, 300, 5, { lin(0, 40), lin(3, 50), lin(0, 30), lin(9, 20) }, 0, 3, 0 });
    v.push_back({ "g1", 1, 512, 1, 1, 100, 2, { lin(0, 20) }, 0, 3, 0 });
    v.push_back({ "g2", 3, 512, 3, 2, 100, 2, { lin(0, 20), lin(1, 22), lin(3, 17) }, 0, 3, 0 });
    v.push_back({ "general", 4, 1024, 2, 4, 300, 3, { gen(), gen() }, 0, 3, 0 });
    v.push_back({ "mixed-rows", 4, 1024, 4, 4, 300, 2, { lin(5, 40), gen(), lin(0, 0), lin(17, 33) }, 0, 3, 0 });
    v.push_back({ "chunks", 4, 20000, 2, 4, 400, 3, { lin(0, 4800), lin(10, 4200) }, 0, 3, 0 });
    v.push_back({ "chunks-gen", 4, 12000, 1, 4, 400, 2, { gen() }, 0, 3, 0 });
    v.push_back({ "scatter-raw", 4, 1024, 4, 4, 300, 6, { lin(0, 60), lin(0, 60), lin(0, 60), lin(0, 60) }, 0, 3, 0, false, true });
    v.push_back({ "pool-only", 8, 1024, 40, 4, 300, 12, {}, qs::FLAG_POOL_ONLY, 3, 4 });
    v.push_back({ "skip-score", 4, 512, 3, 4, 100, 2, {}, qs::FLAG_SKIP_SCORE, 3, 0 });
    v.push_back({ "freq-scale", 4, 512, 1, 4, 100, 3, { lin(0, 40) }, 0, 3, 0, true });
    v.push_back({ "no-new", 4, 512, 2, 4, 100, 0, { lin(0, 40), lin(0, 41) }, 0, 3, 0 });
    v.push_back({ "order-trap", 4, 512, 1, 4, 200, 6, { lin(0, 40) }, 0, 0, 0, false, false, false, 8, true });
    return v;
}

std::vector<scp> both_cases() {
    std::vector<scp> v;
    auto lin = [](uint32_t a, uint32_t nv) { rowp r; r.linear = true; r.a = a; r.nv = nv; return r; };
    auto gen = [](uint32_t p0, uint32_t nv) { rowp r; r.linear = false; r.p0 = p0; r.nv = nv; return r; };
    // MEM holds equal keys in each aligned group of four cells (the pools), so the rows have a = 0 and the new pools are aligned
    scp a = { "dec", 4, 1024, 1, 4, 300, 1, { lin(0, 70) }, 0, 0, 0, false, false, true, 8 };
    scp b = { "rows", 4, 1024, 4, 4, 300, 3, { lin(0, 70), lin(0, 40), lin(0, 6), gen(0, 30) }, 0, 0, 0, false, false, true, 8 };
    scp c = { "chunks", 4, 6000, 2, 4, 300, 3, { lin(0, 1400), lin(0, 1300) }, 0, 0, 0, false, false, true, 32 };
    v.push_back(a);
    v.push_back(b);
    v.push_back(c);
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4 || strcmp(argv[2], "suite") != 0) {
        fprintf(stderr, "usage: %s IMAGE suite GROUP [--scheds N] [--only NAME]\n", argv[0]);
        return 2;
    }
    g_image = argv[1];
    struct stat sb;
    if (stat(g_image, &sb) != 0) {
        fprintf(stderr, "%s: image %s is missing: skipped\n", argv[0], g_image);
        return 77;
    }
    const std::string group = argv[3];
    const char * only = nullptr;
    std::vector<uint32_t> tmaxs = { 1u, 4u, 8u };
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--scheds") == 0 && i + 1 < argc) g_scheds = uint32_t(atoi(argv[++i]));
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (strcmp(argv[i], "--tmax") == 0 && i + 1 < argc) tmaxs = { uint32_t(atoi(argv[++i])) };
    }
    std::vector<qcase> cases;
    if (group == "select") {
        for (const auto & p : select_cases())
            for (uint32_t tm : tmaxs) {
                selp s = p;
                s.t_max = tm;
                if (only != nullptr && strstr(p.name, only) == nullptr) continue;
                make_select(s, cases);
            }
    } else if (group == "score" || group == "both") {
        for (const auto & p : group == "score" ? score_cases() : both_cases())
            for (uint32_t tm : tmaxs) {
                scp s = p;
                s.t_max = tm;
                const bool scoring = (s.flags & (qs::FLAG_POOL_ONLY | qs::FLAG_SKIP_SCORE)) == 0u;
                if (only != nullptr && strstr(p.name, only) == nullptr) continue;
                if (scoring && s.T > tm) continue;                  // the score takes T <= T_MAX
                if (s.G > 4u && tm < 4u) continue;
                make_score(s, cases);
            }
    } else {
        fprintf(stderr, "unknown group %s\n", group.c_str());
        return 2;
    }
    for (auto & q : cases) run_scheds(q);
    return test_finish(("fw_qsa_rv_" + group).c_str());
}
