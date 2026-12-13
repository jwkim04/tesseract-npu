// test-tsr-backend-units.cpp — unit tests of the ggml-independent parts of ggml-tesseract
// (ctest ggml_tesseract_units, docs/design/
// 06-software-verification.md §10.2): the range allocator (tsr-alloc), the MUL_MAT shape checks,
// SPM tiling and staging decisions (tsr-lower), and the op-list path's host side (tsr-opl): the
// encoding through
// tsr/opl.hpp's writer (read back with its reader and the executor's checks, plan.hpp accepts every
// record), the hazards over DRAM byte ranges (RAW, WAR, WAW, channels, byte boundaries, the addend,
// ACC_DST, the line-padded T = 1 store), the transitive reduction, JOIN folding above two
// predecessors, the op a TILE_ERR answer names (RET - 1 to its tag, with a JOIN in between), the
// 4096-op limit, a random property check (every conflicting pair ordered, every direct dependency a
// conflict), and the OPL cache (hits, misses, LRU eviction by bytes and by entries, a list larger
// than the region, a failing write). No device: tsr-opl-dev.cpp (the launcher) is not linked in.
// The builder (SW §9.3 M7): the DRAM ranges of every M7 kind (row periods, per-row scalars, weights, KV planes,
// the f32 mask copy) and the plane hazards SET_ROWS_KV -> FLASH_ATTN -> SET_ROWS_KV; the preload table
// (deduplication, 64-byte entries, the 256-line limit, NO_ROOM). With ggml-base (TSR_UNITS_BUILD:
// tsr-build.cpp compiled in, graphs on fake device addresses): fusion pairs (MUL_MAT + bias / residual
// ADD, RMS_NORM + MUL) and the cases that must not fuse (a second user, an output, the addend written
// in between, a scalar b, the norm as src1, an addend off the device); records of views (a fused-qkv
// projection's q / k views read by ROPE, a copy into the k part) and KV planes with their
// dependencies, one shared positions entry and FA_NEW naming the K indices (also in a list of its
// own); the graph key (addresses, shapes and parameters, not values); supports_op in probe mode
// against the planners on independently built argument words with the 64-byte rule, over sweeps of
// shapes of every kind (ADD / MUL / SCALE / UNARY / RMS_NORM / GLU / CONT / GET_ROWS / ROPE /
// SET_ROWS / FLASH_ATTN_EXT); TSR_KINDS parsing (tsr_kinds_parse).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

#include "tsr-alloc.h"
#include "tsr-lower.h"
#include "tsr-opl.h"
#include "tsr_isa.h"
#include "tsr_ref.h"
#include "tsr_ref_at.h"
#if defined(TSR_UNITS_BUILD)
// the M7 builder (tsr-build.cpp, compiled into this test with ggml-base when it exists)
#include <cmath>
#include <functional>
#include <string>
#include "ggml.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"       // struct ggml_cgraph: the split of a scheduler is a view of the graph, with the graph's use counts
#pragma GCC diagnostic pop
#include "tsr-build.h"
#include "tsr-kinds.h"
#include "tsr-weights.h"
#include "qsa-graph.h"
#include "tsr/plan.hpp"
#endif

namespace opl = tsr::opl;
namespace mm  = tsr::opl::mm;

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)
// with a message (printf format and arguments)
#define CHECKM(cond, ...)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: CHECK failed: %s: ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                        \
            fputc('\n', stderr);                                                 \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

static void test_alloc_basic() {
    tsr_range_alloc a;
    a.init(4096, 1 << 20, 64);
    CHECK(a.check());
    uint64_t o1 = 0, o2 = 0, o3 = 0;
    CHECK(a.alloc(100, &o1) && o1 == 4096);
    CHECK(a.size_of(o1) == 128);
    CHECK(a.alloc(64, &o2) && o2 == 4096 + 128);
    CHECK(a.alloc(1, &o3) && o3 == 4096 + 192);
    CHECK(a.used() == 256);
    a.release(o2);
    CHECK(a.check());
    uint64_t o4 = 0;
    CHECK(a.alloc(64, &o4) && o4 == o2);          // first fit reuses the hole
    a.release(o1);
    a.release(o4);
    a.release(o3);
    CHECK(a.used() == 0 && a.check() && a.largest_free() == (1u << 20));
    uint64_t big = 0;
    CHECK(!a.alloc((1u << 20) + 1, &big));
    CHECK(a.alloc(1u << 20, &big) && big == 4096 && a.free_bytes() == 0);
    a.release(big);
    CHECK(a.check());
    // top-down allocation
    uint64_t t1 = 0, b1 = 0;
    CHECK(a.alloc_top(100, &t1) && t1 == 4096 + (1u << 20) - 128);
    CHECK(a.alloc(64, &b1) && b1 == 4096);
    CHECK(a.check() && a.largest_free() == (1u << 20) - 128 - 64);
    a.release(t1);
    a.release(b1);
    CHECK(a.check() && a.used() == 0);
}

static void test_alloc_random() {
    std::mt19937_64 rng(1234);
    tsr_range_alloc a;
    a.init(0, 64ull << 20, 4096);
    std::map<uint64_t, uint64_t> live;
    for (int it = 0; it < 20000; ++it) {
        if (live.empty() || (rng() % 3) != 0) {
            const uint64_t sz = 1 + rng() % (1u << 20);
            uint64_t off = 0;
            if (a.alloc(sz, &off)) {
                CHECK(off % 4096 == 0);
                // no overlap with any live allocation
                auto nx = live.lower_bound(off);
                if (nx != live.end()) CHECK(off + sz <= nx->first);
                if (nx != live.begin()) {
                    auto pv = std::prev(nx);
                    CHECK(pv->first + pv->second <= off);
                }
                live[off] = sz;
            }
        } else {
            auto it2 = live.begin();
            std::advance(it2, rng() % live.size());
            a.release(it2->first);
            live.erase(it2);
        }
        if (it % 1000 == 0) CHECK(a.check());
    }
    for (auto & kv : live) a.release(kv.first);
    CHECK(a.check() && a.used() == 0);
}

static tsr_config cfg_with_tmax(uint32_t t_max) {
    tsr_config c = TSR_CONFIG_U200;
    c.t_max = t_max;
    return c;
}

static void test_shape_ok() {
    const tsr_config c = cfg_with_tmax(1);
    CHECK(tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 64, 32));
    CHECK(!tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 64, 48));          // K % 32
    CHECK(!tsr_mm_shape_ok(c, TSR_FMT_Q4_K, 64, 32));          // Q4_K needs K % 256
    CHECK(tsr_mm_shape_ok(c, TSR_FMT_Q4_K, 64, 27648));
    CHECK(tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 1, 32768));         // K = K_MAX
    CHECK(!tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 1, 32768 + 32));   // K > K_MAX
    CHECK(!tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 0, 32));           // N = 0
    CHECK(!tsr_mm_shape_ok(c, 2, 64, 256));                    // reserved fmt
    CHECK(tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 152064, 5120));     // Qwen2.5-32B output.weight (converted)
    CHECK(!tsr_mm_shape_ok(c, TSR_FMT_Q8_0, 2000000, 5120));   // one token's y does not fit 4 MiB SPM
}

// The tiling invariants of one MUL_MAT shape.
static void check_tiling(const tsr_config & c, uint32_t fmt, uint32_t N, uint32_t K, uint32_t T) {
    tsr_mm_tiling t;
    CHECK(tsr_mm_plan_tiling(c, fmt, N, K, T, &t));
    const uint64_t spm_lines = c.spm_bytes / 64;
    CHECK(t.t_tile >= 1 && t.t_tile <= std::min<uint32_t>(c.t_max, T));
    CHECK(t.spm_end <= spm_lines);
    CHECK(t.kind == tsr_qa_kind_for_fmt(fmt));
    CHECK(t.x_lines == K * 4 / 64);
    CHECK(t.qa_lines == tsr_qa_lines(tsr_qa_kind_for_fmt(fmt), K));
    CHECK(t.y_lines == (N * 4 + 63) / 64);
    CHECK(t.spm_x == 0 && t.spm_qa == t.spm_x + t.t_tile * t.x_lines && t.spm_y == t.spm_qa + t.t_tile * t.qa_lines);
    CHECK(t.spm_end == t.spm_y + t.t_tile * t.y_lines);
    CHECK(tsr_mm_lines_per_token(fmt, N, K) == (uint64_t) t.x_lines + t.qa_lines + t.y_lines);
    // the largest tile that fits: one more token would not
    if (t.t_tile < std::min<uint32_t>(tsr_mm_t_max(c), T)) {
        CHECK((uint64_t) (t.t_tile + 1) * tsr_mm_lines_per_token(fmt, N, K) > spm_lines);
    }
}

static void test_tiling() {
    for (uint32_t tmax : { 1u, 2u, 8u }) {
        const tsr_config c = cfg_with_tmax(tmax);
        const struct { uint32_t fmt, N, K, T; } cases[] = {
            { TSR_FMT_Q8_0,     64,    32,   1 },
            { TSR_FMT_Q8_0,     33,    96,   7 },
            { TSR_FMT_Q4_K,   5120, 27648,   3 },
            { TSR_FMT_Q4_K,     40,   512,  17 },
            { TSR_FMT_Q8_0, 152064,  5120,   2 },
            { TSR_FMT_Q8_0,      1,    32, 512 },
        };
        for (const auto & d : cases) {
            check_tiling(c, d.fmt, d.N, d.K, d.T);
        }
        CHECK(tsr_mm_t_max(c) == tmax);
    }
    // T tile limited by SPM rather than T_MAX: y of 152064 rows = 9504 lines per token
    {
        const tsr_config c = cfg_with_tmax(8);
        tsr_mm_tiling t;
        CHECK(tsr_mm_plan_tiling(c, TSR_FMT_Q8_0, 152064, 5120, 8, &t));
        CHECK(t.t_tile == 6);   // 65536 / (320 + 90 + 9504) = 6.6
        CHECK(t.spm_end <= 65536);
    }
    // not lowerable: T = 0, a bad shape
    tsr_mm_tiling t;
    CHECK(!tsr_mm_plan_tiling(cfg_with_tmax(1), TSR_FMT_Q8_0, 64, 32, 0, &t));
    CHECK(!tsr_mm_plan_tiling(cfg_with_tmax(1), TSR_FMT_Q8_0, 64, 48, 1, &t));
    CHECK(tsr_mm_lines_per_token(2, 64, 256) == 0 && tsr_mm_lines_per_token(TSR_FMT_Q8_0, 64, 48) == 0);
}

// Staging decisions and stage tiles (tsr_plan_stage, used by the backend's tsr_lower_staged).
static void test_stage_plan() {
    const uint64_t SO = 0x13000000ull, SS = 64 * 1024;
    tsr_stage_plan p;
    // everything in IO with line-aligned rows (N % 16 == 0) or one token: nothing staged
    CHECK(!tsr_plan_stage(SO, SS, 64, 7, 512, 256, true, true, &p) && !p.stage_x && !p.stage_y);
    CHECK(!tsr_plan_stage(SO, SS, 33, 1, 512, 192, true, true, &p) && !p.stage_y);
    // dst rows not on a line with T > 1: only y through the stage
    CHECK(tsr_plan_stage(SO, SS, 33, 5, 512, 192, true, true, &p) && !p.stage_x && p.stage_y && p.per_token == 192);
    CHECK(p.tc_max == 5 && p.n_tiles == 1 && p.y_off == SO);
    // host-memory src1 and dst, many tokens: tiles of the largest token count that fits
    for (uint32_t T : { 1u, 40u, 85u, 86u, 1000u }) {
        CHECK(tsr_plan_stage(SO, SS, 96, T, 512, 384, false, false, &p) && p.stage_x && p.stage_y);
        CHECK(p.per_token == 896 && p.tc_max == std::min<uint64_t>(T, SS / 896) && p.tc_max >= 1);
        CHECK(p.x_off == SO && p.y_off == SO + p.tc_max * 512 && p.y_off + p.tc_max * 384 <= SO + SS);
        CHECK(p.n_tiles * p.tc_max >= T && (p.n_tiles - 1) * p.tc_max < T);
        if (p.tc_max < T) CHECK((p.tc_max + 1) * 896 > SS);
    }
    // one token larger than the stage: refused (the backend aborts with the sizes)
    CHECK(!tsr_plan_stage(SO, 1024, 96, 3, 512, 768, false, false, &p) && p.tc_max == 0 && (p.stage_x || p.stage_y));
}

// ---------------------------------------------------------------------------------------------
// OPL builder
// ---------------------------------------------------------------------------------------------

static constexpr uint64_t IO = 0x4000000ull;   // TSR_REGION_IO_OFF

// MUL_MAT args: x / y at ch0 byte offsets, weight at W_OFF beat w.
static void mm_args(uint32_t * a, uint64_t x, uint64_t y, uint32_t w, uint32_t N, uint32_t K, uint32_t T,
                    uint32_t fmt = TSR_FMT_Q8_0, uint32_t add = opl::HANDLE_NONE, uint32_t add_stride = 0, uint32_t flags = 0) {
    a[mm::X] = tsr_dram_handle(0, x);
    a[mm::X_STRIDE] = K / 16;
    a[mm::Y] = tsr_dram_handle(0, y);
    a[mm::Y_STRIDE] = (N + 15) / 16;
    a[mm::W_OFF] = w;
    a[mm::FMT] = fmt;
    a[mm::N] = N;
    a[mm::K] = K;
    a[mm::T] = T;
    a[mm::ADD] = add;
    a[mm::ADD_STRIDE] = add_stride;
    a[mm::FLAGS] = flags;
}

static uint32_t add_mm(tsr_opl_builder & b, uint64_t x, uint64_t y, uint32_t N, uint32_t K, uint32_t T, int32_t tag,
                       uint32_t add = opl::HANDLE_NONE, uint32_t flags = 0) {
    uint32_t a[mm::NARGS];
    mm_args(a, x, y, 0x800000u + 0x1000u * (uint32_t) tag, N, K, T, TSR_FMT_Q8_0, add, 0, flags);
    return b.mul_mat(a, tag);
}

// The direct dependencies of op i as encoded, through JOIN records (the real predecessors).
static void real_preds(const tsr_opl_builder & b, uint32_t i, std::set<uint32_t> & out) {
    const tsr_opl_builder::op_info & o = b.op(i);
    for (uint32_t d : { o.dep0, o.dep1 }) {
        if (d == opl::DEP_NONE) continue;
        if (b.op(d).kind == opl::K_JOIN) {
            real_preds(b, d, out);
        } else {
            out.insert(d);
        }
    }
}

// Reachability over the encoded deps (of the blob read back with opl::reader).
static std::vector<std::vector<bool>> reach_of_blob(const std::vector<uint8_t> & blob, std::vector<opl::record> * recs) {
    opl::reader r;
    CHECK(r.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK);
    const uint32_t n = r.hdr().n_ops;
    std::vector<std::vector<bool>> reach(n, std::vector<bool>(n, false));
    opl::record rec{};
    for (uint32_t i = 0; i < n; ++i) {
        CHECK(r.next(rec) == opl::RET_OK);
        if (recs) recs->push_back(rec);
        for (uint32_t d : { rec.dep0, rec.dep1 }) {
            if (d == opl::DEP_NONE) continue;
            CHECK(d < i);
            reach[i][d] = true;
            for (uint32_t k = 0; k < d; ++k) {
                if (reach[d][k]) reach[i][k] = true;
            }
        }
    }
    return reach;
}

static void test_opl_encoding() {
    const tsr_config c = cfg_with_tmax(8);
    tsr_opl_builder b(c.num_ch);
    // a 0.5B-like layer: q / k / v from x, o from q, gate / up from h, down from gate
    const uint32_t D = 896, KV = 128, FF = 4864;
    const uint64_t x = IO, q = IO + 0x10000, k = IO + 0x20000, v = IO + 0x30000, h = IO + 0x40000, g = IO + 0x50000,
                   u = IO + 0x60000, o2 = IO + 0x70000;
    const uint32_t iq = add_mm(b, x, q, D, D, 1, 0);
    const uint32_t ik = add_mm(b, x, k, KV, D, 1, 1);
    const uint32_t iv = add_mm(b, x, v, KV, D, 1, 2);
    const uint32_t io = add_mm(b, q, h, D, D, 1, 3);
    const uint32_t ig = add_mm(b, h, g, FF, D, 1, 4);
    const uint32_t iu = add_mm(b, h, u, FF, D, 1, 5);
    const uint32_t id = add_mm(b, g, o2, D, FF, 1, 6);
    CHECK(iq == 0 && ik == 1 && iv == 2 && io == 3 && ig == 4 && iu == 5 && id == 6);
    CHECK(b.op(iq).dep0 == opl::DEP_NONE && b.op(ik).dep0 == opl::DEP_NONE && b.op(iv).dep0 == opl::DEP_NONE);
    CHECK(b.op(io).dep0 == iq && b.op(io).dep1 == opl::DEP_NONE);           // RAW on q only
    CHECK(b.op(ig).dep0 == io && b.op(iu).dep0 == io && b.op(id).dep0 == ig);
    CHECK(b.n_joins() == 0 && b.ok());
    const std::vector<uint8_t> blob = b.finish();
    CHECK(blob.size() == 64 + 7 * 64);
    opl::reader r;
    CHECK(r.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK);
    CHECK(r.hdr().n_ops == 7 && r.hdr().flags == opl::F_STOP_ON_ERROR && r.hdr().graph_id == r.hdr().crc32);
    CHECK(opl::check_header(r.hdr(), (uint32_t) blob.size()) == opl::RET_OK);
    opl::record rec{};
    const tsr::plan::dev_cfg pc = tsr_plan_cfg(c);
    for (uint32_t i = 0; i < 7; ++i) {
        CHECK(r.next(rec) == opl::RET_OK && rec.kind == opl::K_MUL_MAT && rec.n_args == mm::NARGS && rec.n_slots == 1);
        uint32_t a[mm::NARGS];
        for (uint32_t j = 0; j < mm::NARGS; ++j) a[j] = rec.arg(j);
        CHECK(tsr::plan::check_op(pc, rec.kind, a, rec.n_args) == opl::RET_OK);
        CHECK(a[mm::W_OFF] == 0x800000u + 0x1000u * i && a[mm::T] == 1 && a[mm::FLAGS] == 0 && a[mm::ADD] == opl::HANDLE_NONE);
    }
    CHECK(r.next(rec) == opl::RET_BAD_RECORD);       // past the last op
    // equal lists are equal blobs (graph_id = CRC); another list differs
    tsr_opl_builder b2(c.num_ch);
    add_mm(b2, x, q, D, D, 1, 0);
    add_mm(b2, x, k, KV, D, 1, 1);
    add_mm(b2, x, v, KV, D, 1, 2);
    add_mm(b2, q, h, D, D, 1, 3);
    add_mm(b2, h, g, FF, D, 1, 4);
    add_mm(b2, h, u, FF, D, 1, 5);
    add_mm(b2, g, o2, D, FF, 1, 6);
    CHECK(b2.finish() == blob);
    b2.reset();
    CHECK(b2.empty() && b2.finish().empty());
    add_mm(b2, x, q, D, D, 2, 0);
    CHECK(b2.finish() != blob);
    // handles
    CHECK(tsr_dram_handle(0, IO) == (uint32_t) (IO / 64) && tsr_dram_handle(3, 0x40) == 0x30000001u);
    CHECK(tsr_handle_ch(0x30000001u) == 3 && tsr_handle_byte(0x30000001u) == 64);
}

static void test_opl_ranges() {
    tsr_opl_builder b(4);
    uint32_t a[mm::NARGS];
    std::vector<tsr_dram_range> rd, wr;
    // x: 3 rows of 896/16 = 56 lines, stride 56; y: 3 rows of 40/16 -> 3 lines, stride 3
    mm_args(a, IO, IO + 0x100000, 0x800000u, 40, 896, 3);
    b.mm_ranges(a, rd, wr);
    CHECK(rd.size() == 1 + 4 && wr.size() == 1);
    CHECK(rd[0].ch == 0 && rd[0].lo == IO && rd[0].hi == IO + 3 * 56 * 64 && rd[0].row == 0);
    CHECK(wr[0].ch == 0 && wr[0].lo == IO + 0x100000 && wr[0].hi == IO + 0x100000 + 3 * 3 * 64);
    const uint64_t wb = tsr_tensor_ch_beats(TSR_FMT_Q8_0, 40, 896, 4) * 64;
    for (uint32_t ch = 0; ch < 4; ++ch) {
        CHECK(rd[1 + ch].ch == ch && rd[1 + ch].lo == 0x800000ull * 64 && rd[1 + ch].hi == 0x800000ull * 64 + wb);
    }
    // addend with stride 0 (one row), ACC_DST (y read too); a T = 1 row of N = 33: 3 lines written
    mm_args(a, IO, IO + 0x100000, 0x800000u, 33, 64, 1, TSR_FMT_Q8_0, tsr_dram_handle(1, 0x2000), 0, 0);
    b.mm_ranges(a, rd, wr);
    CHECK(rd.size() == 2 + 4 && rd[1].ch == 1 && rd[1].lo == 0x2000 && rd[1].hi == 0x2000 + 3 * 64);
    CHECK(wr[0].hi - wr[0].lo == 3 * 64);
    mm_args(a, IO, IO + 0x100000, 0x800000u, 32, 64, 4, TSR_FMT_Q8_0, opl::HANDLE_NONE, 0, mm::FLAG_ACC_DST);
    b.mm_ranges(a, rd, wr);
    CHECK(rd.size() == 2 + 4 && rd[1].lo == wr[0].lo && rd[1].hi == wr[0].hi && wr[0].hi - wr[0].lo == 4 * 2 * 64);
    // strided rows: x 4 lines every 12 (a K part of a wider row), y 2 lines every 6
    mm_args(a, IO, IO + 0x100000, 0x800000u, 32, 64, 3);
    a[mm::X_STRIDE] = 12;
    a[mm::Y_STRIDE] = 6;
    b.mm_ranges(a, rd, wr);
    CHECK(rd[0].row == 4 * 64 && rd[0].stride == 12 * 64 && rd[0].hi == IO + (2 * 12 + 4) * 64);
    CHECK(wr[0].row == 2 * 64 && wr[0].stride == 6 * 64 && wr[0].hi == IO + 0x100000 + (2 * 6 + 2) * 64);
}

// tsr_ranges_overlap against a byte-set model, and the normalization of tsr_rows_range.
static void test_range_overlap() {
    CHECK(tsr_rows_range(0, 0, 4, 64, 64).row == 0 && tsr_rows_range(0, 0, 4, 64, 64).hi == 256);   // touching rows
    CHECK(tsr_rows_range(0, 0, 1, 64, 640).row == 0 && tsr_rows_range(0, 0, 1, 64, 640).hi == 64);  // one row
    CHECK(tsr_rows_range(0, 0, 5, 64, 0).row == 0 && tsr_rows_range(0, 0, 5, 64, 0).hi == 64);      // the same row
    CHECK(tsr_rows_range(0, 0, 3, 64, 32).row == 0 && tsr_rows_range(0, 0, 3, 64, 32).hi == 128);   // overlapping rows
    const tsr_dram_range s = tsr_rows_range(1, 1000, 3, 10, 100);
    CHECK(s.row == 10 && s.stride == 100 && s.lo == 1000 && s.hi == 1210);
    // interleaved [a | b | c] rows: pairwise disjoint, a reader of the whole span meets each
    const tsr_dram_range ra = tsr_rows_range(0, 0, 3, 256, 768), rb = tsr_rows_range(0, 256, 3, 256, 768),
                         rc = tsr_rows_range(0, 512, 3, 256, 768), all = tsr_rows_range(0, 0, 1, 3 * 768, 0);
    CHECK(!tsr_ranges_overlap(ra, rb) && !tsr_ranges_overlap(rb, rc) && !tsr_ranges_overlap(ra, rc));
    CHECK(tsr_ranges_overlap(ra, all) && tsr_ranges_overlap(all, rb) && tsr_ranges_overlap(rc, all));
    CHECK(!tsr_ranges_overlap(ra, tsr_rows_range(0, 256, 1, 512, 0)) && tsr_ranges_overlap(ra, tsr_rows_range(0, 255, 1, 2, 0)));
    CHECK(!tsr_ranges_overlap(ra, tsr_rows_range(1, 0, 3, 256, 768)));                  // other channel
    // random ranges against bytes
    std::mt19937_64 rng(99);
    auto bytes_of = [](const tsr_dram_range & r) {
        std::set<uint64_t> b;
        if (r.row == 0) {
            for (uint64_t x = r.lo; x < r.hi; ++x) b.insert(x);
        } else {
            for (uint64_t p = r.lo; p + r.row <= r.hi; p += r.stride)
                for (uint64_t x = p; x < p + r.row; ++x) b.insert(x);
        }
        return b;
    };
    for (int it = 0; it < 20000; ++it) {
        auto rnd = [&]() {
            const uint64_t n = 1 + rng() % 6, row = 1 + rng() % 12, stride = rng() % 24, lo = rng() % 64;
            return tsr_rows_range(0, lo, n, row, stride);
        };
        const tsr_dram_range x = rnd(), y = rnd();
        const std::set<uint64_t> bx = bytes_of(x), by = bytes_of(y);
        bool want = false;
        for (uint64_t v : bx) want = want || by.count(v) != 0;
        if (tsr_ranges_overlap(x, y) != want || tsr_ranges_overlap(y, x) != want) {
            CHECK(false);
            fprintf(stderr, "  x [%llu,%llu) row %llu stride %llu, y [%llu,%llu) row %llu stride %llu: want %d\n",
                    (unsigned long long) x.lo, (unsigned long long) x.hi, (unsigned long long) x.row, (unsigned long long) x.stride,
                    (unsigned long long) y.lo, (unsigned long long) y.hi, (unsigned long long) y.row, (unsigned long long) y.stride,
                    (int) want);
            break;
        }
    }
}

static void test_opl_hazards() {
    // RAW / WAR / WAW, independent, channels, byte boundaries
    {
        tsr_opl_builder b(1);
        const uint32_t a0 = add_mm(b, IO, IO + 0x1000, 32, 64, 2, 0);         // reads [IO, +512), writes [+0x1000, +128)
        const uint32_t a1 = add_mm(b, IO, IO + 0x2000, 32, 64, 2, 1);         // same x, other y: independent
        const uint32_t a2 = add_mm(b, IO + 0x1000, IO + 0x3000, 32, 32, 1, 2); // reads a0's y: RAW
        const uint32_t a3 = add_mm(b, IO + 0x4000, IO, 16, 32, 1, 3);          // writes a0/a1's x: WAR on both
        const uint32_t a4 = add_mm(b, IO + 0x5000, IO + 0x2000, 32, 32, 1, 4); // writes a1's y: WAW
        CHECK(b.op(a1).dep0 == opl::DEP_NONE);
        CHECK(b.op(a2).dep0 == a0 && b.op(a2).dep1 == opl::DEP_NONE);
        CHECK(b.op(a3).dep0 == a0 && b.op(a3).dep1 == a1);
        CHECK(b.op(a4).dep0 == a1 && b.op(a4).dep1 == opl::DEP_NONE);
    }
    {
        tsr_opl_builder b(2);
        const uint32_t a0 = add_mm(b, IO, IO + 0x1000, 32, 64, 1, 0);          // y [IO+0x1000, +128)
        const uint32_t a1 = add_mm(b, IO + 0x1000 + 128, IO + 0x9000, 16, 32, 1, 1);   // x right after: no overlap
        const uint32_t a2 = add_mm(b, IO + 0x1000 + 64, IO + 0xA000, 16, 32, 1, 2);    // x inside y's 2nd line
        CHECK(b.op(a1).dep0 == opl::DEP_NONE && b.op(a2).dep0 == a0);
        // the same bytes on channel 1: independent
        uint32_t a[mm::NARGS];
        mm_args(a, IO, IO + 0x1000, 0x800000u, 32, 64, 1);
        a[mm::X] = tsr_dram_handle(1, IO + 0x1000);
        a[mm::Y] = tsr_dram_handle(1, IO);
        const uint32_t a3 = b.mul_mat(a, 3);
        CHECK(b.op(a3).dep0 == opl::DEP_NONE);
        // the line-padded T = 1 store: N = 8 writes 32 bytes, the ST writes the whole line
        const uint32_t a4 = add_mm(b, IO + 0x20000, IO + 0x30000, 8, 32, 1, 4);
        // a reader of bytes 40..44 of that line (past the 32 data bytes, in the tensor's padding)
        const uint32_t a5 = b.add(opl::K_NOP, nullptr, 0, { { 0, IO + 0x30000 + 40, IO + 0x30000 + 44 } }, {}, 5);
        CHECK(b.op(a5).dep0 == a4);
        // touches(): pending writes, and with any_access reads
        CHECK(b.touches({ 0, IO + 0x30000, IO + 0x30001 }, false));
        CHECK(!b.touches({ 0, IO + 0x20000, IO + 0x20001 }, false) && b.touches({ 0, IO + 0x20000, IO + 0x20001 }, true));
    }
    // the addend and ACC_DST are reads of their rows
    {
        tsr_opl_builder b(1);
        const uint32_t a0 = add_mm(b, IO, IO + 0x1000, 32, 64, 1, 0);
        const uint32_t a1 = add_mm(b, IO + 0x2000, IO + 0x3000, 32, 64, 1, 1, tsr_dram_handle(0, IO + 0x1000));
        CHECK(b.op(a1).dep0 == a0);
        const uint32_t a2 = add_mm(b, IO, IO + 0x5000, 32, 64, 1, 2);
        const uint32_t a3 = add_mm(b, IO + 0x6000, IO + 0x5000, 32, 64, 1, 3, opl::HANDLE_NONE, mm::FLAG_ACC_DST);  // K part 2
        CHECK(b.op(a2).dep0 == opl::DEP_NONE && b.op(a3).dep0 == a2 && b.op(a3).dep1 == opl::DEP_NONE);
    }
    // three projections writing interleaved per-token rows [a | b | c] (strided y): independent; a
    // consumer of all three needs a JOIN
    {
        tsr_opl_builder b(1);
        uint32_t a[mm::NARGS], ix[3];
        for (uint32_t i = 0; i < 3; ++i) {
            mm_args(a, IO, IO + 0x10000 + 256 * i, 0x900000u + i, 64, 64, 3);   // y rows 4 lines, stride 12
            a[mm::Y_STRIDE] = 12;
            ix[i] = b.mul_mat(a, (int32_t) i);
            CHECK(b.op(ix[i]).dep0 == opl::DEP_NONE);
        }
        mm_args(a, IO + 0x10000, IO + 0x20000, 0x900010u, 16, 192, 3);     // reads [a | b | c]
        const uint32_t k = b.mul_mat(a, 3);
        CHECK(b.n_joins() == 1 && k == 4 && b.op(3).kind == opl::K_JOIN && b.op(k).dep0 == ix[2] && b.op(k).dep1 == 3);
        // a K part reading x columns [64, 128) of 192 (strided x) does not conflict with a writer of
        // columns [0, 64) only
        mm_args(a, IO + 0x70000, IO + 0x30000, 0x900020u, 64, 64, 3);       // writes 4 lines every 12 from +0
        a[mm::Y_STRIDE] = 12;
        const uint32_t w = b.mul_mat(a, 4);
        mm_args(a, IO + 0x30000 + 256, IO + 0x50000, 0x900030u, 16, 64, 3);  // reads 4 lines every 12 from +256
        a[mm::X_STRIDE] = 12;
        const uint32_t r = b.mul_mat(a, 5);
        CHECK(b.op(w).dep0 == opl::DEP_NONE && b.op(r).dep0 == opl::DEP_NONE);
        mm_args(a, IO + 0x30000 + 192, IO + 0x60000, 0x900040u, 16, 64, 3);  // reads from +192: meets row 0 of w
        a[mm::X_STRIDE] = 12;
        const uint32_t r2 = b.mul_mat(a, 6);
        CHECK(b.op(r2).dep0 == w);
    }
    // transitive reduction: a2 conflicts with a0 and a1, a1 depends on a0 -> only a1 is kept
    {
        tsr_opl_builder b(1);
        const uint32_t a0 = add_mm(b, IO, IO + 0x1000, 16, 64, 1, 0);            // writes [0x1000, +64)
        const uint32_t a1 = add_mm(b, IO + 0x1000, IO + 0x1040, 16, 16, 1, 1);   // reads a0's y, writes right after
        // reads [0x1000, 0x1080): both y's
        uint32_t a[mm::NARGS];
        mm_args(a, IO + 0x1000, IO + 0x9000, 0x900000u, 16, 32, 1);
        const uint32_t a2 = b.mul_mat(a, 2);
        CHECK(b.op(a1).dep0 == a0);
        CHECK(b.op(a2).dep0 == a1 && b.op(a2).dep1 == opl::DEP_NONE);
        CHECK(b.n_dropped() == 1 && b.n_deps() == 2);
    }
}

static void test_opl_joins() {
    for (uint32_t np = 3; np <= 6; ++np) {
        tsr_opl_builder b(1);
        std::vector<uint32_t> preds;
        for (uint32_t i = 0; i < np; ++i) {
            preds.push_back(add_mm(b, IO, IO + 0x10000 + 0x100 * i, 16, 64, 1, (int32_t) i));   // y rows 0x100 apart
        }
        // reads every y: [0x10000, 0x10000 + 0x100 np)
        uint32_t a[mm::NARGS];
        mm_args(a, IO + 0x10000, IO + 0x80000, 0x900000u, 16, 64 * np, 1);   // K = 64 np: x spans np * 256 B
        const uint32_t k = b.mul_mat(a, 100);
        CHECK(b.n_joins() == np - 2 && k == np + (np - 2) && b.op(k).tag == 100);
        std::set<uint32_t> rp;
        real_preds(b, k, rp);
        CHECK(rp.size() == np);
        for (uint32_t p : preds) CHECK(rp.count(p) == 1);
        for (uint32_t j = np; j < k; ++j) CHECK(b.op(j).kind == opl::K_JOIN && b.op(j).tag == -1 && b.tag_of(j) == -1);
        // as the writer folds: JOIN(p0, p1), then pairs from the front
        CHECK(b.op(np).dep0 == preds[0] && b.op(np).dep1 == preds[1]);
        const std::vector<uint8_t> blob = b.finish();
        std::vector<opl::record> recs;
        const auto reach = reach_of_blob(blob, &recs);
        for (uint32_t p : preds) CHECK(reach[k][p]);
        CHECK(recs.size() == k + 1 && recs[np].kind == opl::K_JOIN && recs[np].n_args == 0);
    }
}

// The op a TILE_ERR answer names (SW §9.3 step 5, RET = index + 1): in a list whose indices and
// tags differ (a JOIN before the failing records), so an off-by-one names another node or a JOIN.
static void test_opl_failed_op() {
    tsr_opl_builder b(1);
    for (uint32_t i = 0; i < 3; ++i) {
        add_mm(b, IO, IO + 0x10000 + 0x100 * i, 16, 64, 1, (int32_t) (10 + i));   // ops 0-2, tags 10-12
    }
    uint32_t a[mm::NARGS];
    mm_args(a, IO + 0x10000, IO + 0x80000, 0x900000u, 16, 64 * 3, 1);
    const uint32_t k = b.mul_mat(a, 13);                          // 3 predecessors: JOIN at 3, op 4
    const uint32_t k2 = add_mm(b, IO, IO + 0x90000, 16, 64, 1, 14); // independent: op 5
    CHECK(k == 4 && k2 == 5 && b.op(3).kind == opl::K_JOIN && b.n_ops() == 6);
    const int32_t want_tag[8] = { -1, 10, 11, 12, -1, 13, 14, -1 };   // by RET
    tsr_opl_run_result r;
    r.res.type = TSR_LCQ_R0_TYPE_DONE;
    r.res.status = TSR_LCQ_R0_STATUS_TILE_ERR;
    for (int32_t ret = -1; ret <= 7; ++ret) {
        r.res.ret = ret;
        const int32_t want_op = ret >= 1 && ret <= 6 ? ret - 1 : -1;
        CHECK(tsr_opl_failed_op(r, b.n_ops()) == want_op);
        CHECK(tsr_opl_failed_tag(b, r) == (ret >= 0 ? want_tag[ret] : -1));
    }
    r.res.ret = 6;
    CHECK(tsr_opl_failed_tag(b, r) == 14 && tsr_opl_failed_op(r, 5) == -1);   // RET beyond a shorter list
    r.res.status = TSR_LCQ_R0_STATUS_KERNEL_ERR;                              // executor codes are not ops
    CHECK(tsr_opl_failed_op(r, b.n_ops()) == -1 && tsr_opl_failed_tag(b, r) == -1);
    r.res.status = TSR_LCQ_R0_STATUS_OK;
    CHECK(tsr_opl_failed_op(r, b.n_ops()) == -1);
    r.res.status = TSR_LCQ_R0_STATUS_TILE_ERR;
    r.res.type = TSR_LCQ_R0_TYPE_TRAP;
    CHECK(tsr_opl_failed_op(r, b.n_ops()) == -1);
    r.res.type = TSR_LCQ_R0_TYPE_DONE;
    r.rc = TSR_TE_TIMEOUT;                                                   // not answered
    CHECK(tsr_opl_failed_op(r, b.n_ops()) == -1 && tsr_opl_failed_tag(b, r) == -1);
}

static void test_opl_capacity() {
    tsr_opl_builder b(1);
    uint32_t last = 0;
    for (uint32_t i = 0; i < opl::MAX_OPS; ++i) {
        last = add_mm(b, IO, IO + 0x100000 + 64ull * i, 16, 32, 1, (int32_t) i);    // independent
    }
    CHECK(last == opl::MAX_OPS - 1 && b.n_ops() == opl::MAX_OPS);
    CHECK(add_mm(b, IO, IO + 0x900000, 16, 32, 1, 5000) == tsr_opl_builder::NO_ROOM && b.n_ops() == opl::MAX_OPS);
    const std::vector<uint8_t> blob = b.finish();
    CHECK(blob.size() == 64 + 64ull * opl::MAX_OPS);
    opl::reader r;
    CHECK(r.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK && r.hdr().n_ops == opl::MAX_OPS);
    // NO_ROOM also when the JOINs would not fit: 4094 ops, then one with 4 predecessors (2 JOINs,
    // 4097 records); one with 2 predecessors still fits (4095)
    tsr_opl_builder c(1);
    for (uint32_t i = 0; i < opl::MAX_OPS - 2; ++i) {
        add_mm(c, IO, IO + 0x100000 + 64ull * i, 16, 32, 1, (int32_t) i);
    }
    uint32_t a[mm::NARGS];
    mm_args(a, IO + 0x100000, IO + 0x900000, 0x900000u, 16, 64, 1);    // reads 4 y rows: 4 predecessors
    CHECK(c.mul_mat(a, 9) == tsr_opl_builder::NO_ROOM && c.n_ops() == opl::MAX_OPS - 2);
    mm_args(a, IO + 0x100000, IO + 0x900000, 0x900000u, 16, 32, 1);    // 2 predecessors: fits
    CHECK(c.mul_mat(a, 9) == opl::MAX_OPS - 2 && c.n_joins() == 0);
}


// ---------------------------------------------------------------------------------------------
// MUL_MAT deferral (SW §9.3 "Deferred MUL_MAT"): a plain one-tile MUL_MAT is kept pending, becomes MUL_MAT_BEGIN when the next
// record leaves its y alone and MUL_MAT otherwise; the MUL_MAT_END comes before the first record that touches y, and before
// every cut (settle).
// ---------------------------------------------------------------------------------------------
static uint32_t add_mm_d(tsr_opl_builder & b, uint64_t x, uint64_t y, uint32_t N, uint32_t K, uint32_t T, int32_t tag,
                         uint32_t add = opl::HANDLE_NONE, uint32_t flags = 0, uint32_t fmt = TSR_FMT_Q8_0) {
    uint32_t a[mm::NARGS];
    mm_args(a, x, y, 0x800000u + 0x1000u * (uint32_t) tag, N, K, T, fmt, add, 0, flags);
    return b.mul_mat(a, tag, opl::K_MUL_MAT, true);
}

static std::vector<uint32_t> kinds_of(const tsr_opl_builder & b) {
    std::vector<uint32_t> k;
    for (uint32_t i = 0; i < b.n_ops(); ++i) k.push_back(b.op(i).kind);
    return k;
}

static void test_opl_defer() {
    const uint32_t BEG = opl::K_MUL_MAT_BEGIN, END = opl::K_MUL_MAT_END, MM = opl::K_MUL_MAT;
    const uint64_t X = IO, YA = IO + 0x10000, YB = IO + 0x20000, YC = IO + 0x30000;
    // off by default: the records are the MUL_MATs, in order
    {
        tsr_opl_builder b(1);
        CHECK(!b.defer());
        CHECK(add_mm_d(b, X, YA, 16, 64, 1, 0) == 0 && add_mm_d(b, X, YB, 16, 64, 1, 1) == 1 && b.n_open() == 0 && !b.has_pending());
        CHECK((kinds_of(b) == std::vector<uint32_t>{ MM, MM }));
    }
    // A, B independent; C reads both y: BEGIN(A), MUL_MAT(B), END(A), C (a MUL_MAT is never BEGIN when the next record reads it)
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        CHECK(add_mm_d(b, X, YA, 16, 64, 1, 0) == tsr_opl_builder::PENDING && b.has_pending() && b.n_ops() == 0 && b.n_records() == 1 && !b.empty());
        CHECK(b.finish().empty());                                           // a pending MUL_MAT is not in the blob
        // touches() sees the pending record: its y as a write, its x with any_access
        CHECK(b.touches({ 0, YA, YA + 1 }, false) && !b.touches({ 0, X, X + 1 }, false) && b.touches({ 0, X, X + 1 }, true) &&
              !b.touches({ 0, YB, YB + 1 }, true));
        CHECK(add_mm_d(b, X, YB, 16, 64, 1, 1) == tsr_opl_builder::PENDING && b.n_ops() == 1 && b.n_open() == 1);
        uint32_t a[mm::NARGS];
        mm_args(a, YA, YC, 0x900000u, 16, 64, 1);
        // a consumer reading A's and B's y: two source rows (T = 2, 0x10000 B apart): the rows at YA and YB
        a[mm::X_STRIDE] = (uint32_t) ((YB - YA) / 64);
        a[mm::T] = 2;
        const uint32_t c = b.mul_mat(a, 2);
        CHECK(c == 3 && b.n_ops() == 4 && b.n_open() == 0 && !b.has_pending());
        CHECK((kinds_of(b) == std::vector<uint32_t>{ BEG, MM, END, MM }));
        // one node, one tag: BEGIN and END of A carry tag 0
        CHECK(b.op(0).tag == 0 && b.op(2).tag == 0 && b.op(1).tag == 1 && b.op(3).tag == 2);
        // END names its BEGIN, depends on it only; BEGIN of A and MUL_MAT of B have no dependencies
        const std::vector<uint8_t> blob = b.finish();
        std::vector<opl::record> recs;
        reach_of_blob(blob, &recs);
        CHECK(recs.size() == 4 && recs[2].kind == END && recs[2].n_args == 1 && recs[2].arg(0) == 0);
        CHECK(recs[2].dep0 == 0 && recs[2].dep1 == opl::DEP_NONE && recs[0].dep0 == opl::DEP_NONE && recs[1].dep0 == opl::DEP_NONE);
        // the consumer depends on END(A) and MUL_MAT(B), not on BEGIN(A) (implied by the END)
        std::set<uint32_t> rp;
        real_preds(b, 3, rp);
        CHECK((rp == std::set<uint32_t>{ 1, 2 }));
        // END's ranges: no read, y written; BEGIN's: the MUL_MAT's (y is its write)
        CHECK(b.op(2).rd.empty() && b.op(2).wr.size() == 1 && b.op(2).wr[0].lo == YA && b.op(0).wr.size() == 1 && b.op(0).wr[0].lo == YA && !b.op(0).rd.empty());
        // the planner accepts every record (BEGIN is one T-tile, END needs no scratch)
        for (const opl::record & r : recs) {
            if (r.kind == MM) continue;                    // plan_kind is the M7 planner; MUL_MAT's is mm_plan
            tsr::plan::kind_plan kp{};
            uint32_t w[opl::mm::NARGS] = {};
            for (uint32_t k = 0; k < r.n_args; ++k) w[k] = r.arg(k);
            CHECK(tsr::plan::plan_kind(tsr::plan::plan_limits_of(tsr::plan::U200_K4), r.kind, w, r.n_args, &kp));
        }
    }
    // the lazy END: C reads only A's y; B stays independent: BEGIN(A), BEGIN(B), END(A), C, then END(B) at the settle
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        add_mm_d(b, X, YA, 16, 64, 1, 0);
        add_mm_d(b, X, YB, 16, 64, 1, 1);
        const uint32_t c = add_mm(b, YA, YC, 16, 64, 1, 2);                // K = 64: reads y(A)'s line and the gap after it
        CHECK(c == 3 && b.n_open() == 1 && b.n_ops() == 4);
        CHECK((kinds_of(b) == std::vector<uint32_t>{ BEG, BEG, END, MM }));
        CHECK(b.op(2).tag == 0 && b.op(2).dep0 == 0);
        std::set<uint32_t> rp;
        real_preds(b, 3, rp);
        CHECK((rp == std::set<uint32_t>{ 2 }));
        CHECK(b.settle() && b.n_open() == 0 && b.n_ops() == 5 && b.op(4).kind == END && b.op(4).tag == 1);
        std::vector<opl::record> recs;
        reach_of_blob(b.finish(), &recs);
        CHECK(recs.size() == 5 && recs[2].arg(0) == 0 && recs[4].arg(0) == 1 && recs[4].dep0 == 1);
    }
    // the next record reads the result: no BEGIN
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        add_mm_d(b, X, YA, 16, 64, 1, 0);
        add_mm_d(b, YA, YB, 16, 64, 1, 1);                                  // reads y(A): A is a MUL_MAT; B is pending
        CHECK(b.n_ops() == 1 && b.op(0).kind == MM && b.n_open() == 0);
        CHECK(b.settle() && (kinds_of(b) == std::vector<uint32_t>{ MM, MM }) && b.op(1).dep0 == 0);    // nothing follows B: a MUL_MAT
    }
    // the next record writes the result (WAW), or overwrites what the BEGIN reads (WAR on x)
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        add_mm_d(b, X, YA, 16, 64, 1, 0);
        add_mm_d(b, X + 0x4000, YA, 16, 64, 1, 1);                          // writes y(A) again: A is a MUL_MAT
        CHECK(b.op(0).kind == MM && b.n_open() == 0);
        add_mm_d(b, X + 0x5000, YB, 16, 64, 1, 2);                          // B pending -> BEGIN(1) at this call, 2 pending
        CHECK(b.op(1).kind == BEG);
        const uint32_t w = add_mm(b, X + 0x6000, X + 0x4000, 16, 64, 1, 3);  // writes B's x (WAR on BEGIN) and nothing of y(B)
        // order: BEGIN(B=1), BEGIN(2) [pending 2 -> BEGIN], then the writer; END only for records touching y
        CHECK(b.op(w).kind == MM);
        std::set<uint32_t> rp;
        real_preds(b, w, rp);
        CHECK(rp.count(1) == 1);                                            // depends on the BEGIN that read x (its ticket is its last LD)
        CHECK(b.n_open() == 2);
        CHECK(b.settle() && b.n_open() == 0);
        const std::vector<uint8_t> blob = b.finish();
        CHECK(!blob.empty());
    }
    // the explicit predecessor: no range conflict, still a dependency; implied ones are reduced like any other
    {
        tsr_opl_builder b(1);
        uint32_t a[mm::NARGS];
        mm_args(a, X, YA, 0x800000u, 16, 64, 1);
        const uint32_t i0 = b.mul_mat(a, 0);
        mm_args(a, X, YB, 0x801000u, 16, 64, 1);
        const uint32_t i1 = b.mul_mat(a, 1);
        const uint32_t w[1] = { i0 };
        const std::vector<tsr_dram_range> none, wr = { tsr_rows_range(0, YC, 1, 64, 0) };
        const uint32_t e = b.add(opl::K_MUL_MAT_END, w, 1, none, wr, 2, (int32_t) i0);
        CHECK(e == 2 && b.op(e).dep0 == i0 && b.op(e).dep1 == opl::DEP_NONE && b.op(i1).dep0 == opl::DEP_NONE);
        // a reader of YC depends on e only; with the pred implied by another conflict (it reads YA too) it is dropped
        const uint32_t w2[1] = { e };
        const std::vector<tsr_dram_range> rdA = { tsr_rows_range(0, YA, 1, 64, 0) };
        const uint32_t e2 = b.add(opl::K_MUL_MAT_END, w2, 1, rdA, wr, 3, (int32_t) e);
        CHECK(b.op(e2).dep0 == e && b.op(e2).dep1 == opl::DEP_NONE && b.n_dropped() >= 1);
    }
    // 8 open at most: the ninth BEGIN comes after the END of the oldest
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        for (int32_t i = 0; i < 10; ++i) add_mm_d(b, X, IO + 0x40000 + 0x1000ull * i, 16, 64, 1, i);
        // 9 emitted (the tenth is pending): BEGIN x 8, END(0), BEGIN(8); open: 1..8
        CHECK(b.n_open() == 8 && b.n_ops() == 10);
        std::vector<uint32_t> want(8, BEG);
        want.push_back(END);
        want.push_back(BEG);
        CHECK(kinds_of(b) == want);
        CHECK(b.op(8).tag == 0 && b.op(9).tag == 8);
        CHECK(b.settle());
        CHECK(b.n_open() == 0 && b.n_of_kind(BEG) == 9 && b.n_of_kind(END) == 9 && b.n_of_kind(MM) == 1);
        std::vector<opl::record> recs;
        reach_of_blob(b.finish(), &recs);
        int open = 0, peak = 0;
        for (const opl::record & r : recs) {
            open += r.kind == BEG ? 1 : r.kind == END ? -1 : 0;
            peak = std::max(peak, open);
            CHECK(r.kind != END || (r.arg(0) < r.idx && recs[r.arg(0)].kind == BEG));
        }
        CHECK(peak == 8 && open == 0);
    }
    // the reserve at a full list: add answers NO_ROOM early enough that the ENDs of the open BEGINs fit
    for (uint32_t extra = 0; extra < 14; ++extra) {
        tsr_opl_builder b(1);
        b.set_defer(true);
        // independent plain records up to the edge, then deferred ones (each y of its own, so BEGINs stay open)
        const uint32_t plain = opl::MAX_OPS - 4 - extra;
        for (uint32_t i = 0; i < plain; ++i) {
            add_mm(b, IO, IO + 0x1000000 + 64ull * i, 16, 32, 1, (int32_t) i);
        }
        uint32_t last = 0;
        for (uint32_t i = 0; i < 40 && last != tsr_opl_builder::NO_ROOM; ++i) {
            last = add_mm_d(b, X, IO + 0x8000000 + 0x1000ull * i, 16, 64, 1, (int32_t) (plain + i));
            CHECK(b.n_ops() + b.n_open() + (b.has_pending() ? 1u : 0u) <= opl::MAX_OPS);
        }
        CHECK(last == tsr_opl_builder::NO_ROOM || b.n_ops() + b.n_open() <= opl::MAX_OPS);
        CHECK(b.settle() && b.n_ops() <= opl::MAX_OPS && b.n_open() == 0);
        const std::vector<uint8_t> blob = b.finish();
        opl::reader r;
        CHECK(!blob.empty() && r.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK && r.hdr().n_ops == b.n_ops());
        CHECK(b.n_of_kind(BEG) == b.n_of_kind(END));
    }
    // the reserve against plain records: with BEGINs open, records that need no END fill the list up to the ENDs' room
    for (uint32_t n_open = 1; n_open <= 8; ++n_open) {
        tsr_opl_builder b(1);
        b.set_defer(true);
        for (uint32_t i = 0; i <= n_open; ++i) {                                  // n_open BEGINs, the last record pending
            add_mm_d(b, X, IO + 0x8000000 + 0x1000ull * i, 16, 64, 1, (int32_t) i);
        }
        CHECK(b.n_open() == n_open && b.has_pending());
        uint32_t last = 0, i = 0;
        for (; i < opl::MAX_OPS && last != tsr_opl_builder::NO_ROOM; ++i) {
            last = add_mm(b, IO, IO + 0x1000000 + 64ull * i, 16, 32, 1, (int32_t) (100 + i));
        }
        CHECK(last == tsr_opl_builder::NO_ROOM);
        // the pending record became a BEGIN at the first plain record; the open BEGINs' ENDs still fit
        CHECK(b.n_ops() + b.n_open() <= opl::MAX_OPS && b.n_open() == std::min<uint32_t>(n_open + 1, 8));
        CHECK(b.settle() && b.n_ops() <= opl::MAX_OPS && b.n_open() == 0 && b.n_of_kind(END) == n_open + 1);
        CHECK(!b.finish().empty());
    }
    // a fresh builder after reset(): no pending, no open BEGIN
    {
        tsr_opl_builder b(1);
        b.set_defer(true);
        add_mm_d(b, X, YA, 16, 64, 1, 0);
        add_mm_d(b, X, YB, 16, 64, 1, 1);
        b.reset();
        CHECK(b.empty() && !b.has_pending() && b.n_open() == 0 && b.n_of_kind(BEG) == 0 && b.defer());
    }
}

// A random mix of deferred and plain MUL_MATs over a few slots: the deferred list orders every conflict of the program
// order as the eager list does (a reader or writer of y after the END of its BEGIN; a writer of x after the BEGIN), no
// record between a BEGIN and its END touches y, at most 8 BEGINs are open, every END names a BEGIN of the same tag.
static void test_opl_defer_random() {
    const uint32_t BEG = opl::K_MUL_MAT_BEGIN, END = opl::K_MUL_MAT_END, MM = opl::K_MUL_MAT;
    std::mt19937_64 rng(2025);
    uint64_t n_begin = 0, n_cases = 0, n_pairs = 0;
    for (int round = 0; round < 300; ++round) {
        tsr_opl_builder b(1);
        b.set_defer(true);
        const uint32_t nrec = 4 + (uint32_t) (rng() % 40);
        const uint32_t nslot = 3 + (uint32_t) (rng() % 5);
        struct prog { std::vector<tsr_dram_range> rd, wr; };
        std::vector<prog> progs;
        for (uint32_t i = 0; i < nrec; ++i) {
            // x: 4 lines at the start of a 0x200-byte slot; y: one line at the start of a slot or 0x100 into it (the x range
            // of the same slot ends at 0x100, so the two do not touch); an addend (one line) now and then
            const uint32_t xs = (uint32_t) (rng() % nslot), ys = (uint32_t) (rng() % nslot);
            const uint64_t x = IO + 0x200ull * xs, y = IO + 0x200ull * ys + (rng() % 2 ? 0x100 : 0);
            const uint32_t add = rng() % 5 == 0 ? tsr_dram_handle(0, IO + 0x200ull * (rng() % nslot) + (rng() % 2 ? 0x100 : 0)) : opl::HANDLE_NONE;
            uint32_t a[mm::NARGS];
            mm_args(a, x, y, 0x800000u + 0x1000u * i, 16, 64, 1, TSR_FMT_Q8_0, add, 0, 0);
            prog p;
            b.mm_ranges(a, p.rd, p.wr);
            const uint32_t r = b.mul_mat(a, (int32_t) i, MM, rng() % 4 != 0);
            CHECK(r != tsr_opl_builder::NO_ROOM && r != tsr_opl_builder::FAILED);
            progs.push_back(std::move(p));
        }
        CHECK(b.settle() && b.n_open() == 0);
        n_cases++;
        n_begin += b.n_of_kind(BEG);
        std::vector<opl::record> recs;
        const auto reach = reach_of_blob(b.finish(), &recs);
        // the first record of each program record (BEGIN or MUL_MAT) and the last (END or the same)
        std::vector<int64_t> first(nrec, -1), last(nrec, -1);
        int open = 0;
        for (uint32_t i = 0; i < b.n_ops(); ++i) {
            const tsr_opl_builder::op_info & o = b.op(i);
            if (o.kind == opl::K_JOIN) continue;
            CHECK(o.tag >= 0 && (uint32_t) o.tag < nrec);
            if (o.kind == END) {
                const uint32_t bg = recs[i].arg(0);
                CHECK(bg < i && b.op(bg).kind == BEG && b.op(bg).tag == o.tag && first[(size_t) o.tag] == (int64_t) bg);
                last[(size_t) o.tag] = i;
                open--;
                // no record between the BEGIN and the END reads or writes y
                const tsr_dram_range y = b.op(bg).wr[0];
                for (uint32_t k = bg + 1; k < i; ++k) {
                    for (const tsr_dram_range & q : b.op(k).rd) CHECK(!tsr_ranges_overlap(y, q));
                    for (const tsr_dram_range & q : b.op(k).wr) CHECK(!tsr_ranges_overlap(y, q));
                }
            } else {
                CHECK(first[(size_t) o.tag] < 0);
                first[(size_t) o.tag] = last[(size_t) o.tag] = i;
                open += o.kind == BEG ? 1 : 0;
                CHECK(open <= 8);
            }
        }
        CHECK(open == 0);
        for (uint32_t i = 0; i < nrec; ++i) CHECK(first[i] >= 0 && last[i] >= first[i]);
        for (uint32_t j = 0; j < nrec; ++j) {
            for (uint32_t i = 0; i < j; ++i) {
                bool raw = false, war = false;
                for (const tsr_dram_range & q : progs[i].wr) {
                    for (const tsr_dram_range & r : progs[j].rd) raw = raw || tsr_ranges_overlap(q, r);
                    for (const tsr_dram_range & r : progs[j].wr) raw = raw || tsr_ranges_overlap(q, r);
                }
                for (const tsr_dram_range & q : progs[i].rd) {
                    for (const tsr_dram_range & r : progs[j].wr) war = war || tsr_ranges_overlap(q, r);
                }
                if (raw) {        // j reads or writes y(i): after the ST
                    n_pairs++;
                    CHECK(reach[(size_t) first[j]][(size_t) last[i]]);
                }
                if (war) {        // j writes what i reads at its BEGIN: after the BEGIN
                    n_pairs++;
                    CHECK(reach[(size_t) first[j]][(size_t) first[i]]);
                }
            }
        }
    }
    CHECK(n_cases == 300 && n_begin > 100 && n_pairs > 500);
}

// Random ops over random ranges on two channels: every conflicting pair is ordered by the encoded
// DAG, every direct dependency (through JOINs) is a conflict, and no kept dependency is implied by
// another kept one.
static void test_opl_random() {
    std::mt19937_64 rng(77);
    for (int round = 0; round < 40; ++round) {
        tsr_opl_builder b(2);
        const uint32_t n = 20 + (uint32_t) (rng() % 120);
        std::vector<std::vector<tsr_dram_range>> RD, WR;
        auto rnd_range = [&]() {
            const uint32_t ch = (uint32_t) (rng() % 2);
            const uint64_t lo = (rng() % 64) * 16;
            if (rng() % 3 == 0) {
                return tsr_rows_range(ch, lo, 2 + rng() % 3, 16 + (rng() % 2) * 16, 32 + (rng() % 3) * 16);
            }
            return tsr_rows_range(ch, lo, 1, 16 + (rng() % 8) * 16, 0);
        };
        std::vector<uint32_t> idx;
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<tsr_dram_range> rd, wr;
            for (uint32_t k = (uint32_t) (rng() % 3); k > 0; --k) rd.push_back(rnd_range());
            for (uint32_t k = (uint32_t) (rng() % 2) + (rd.empty() ? 1 : 0); k > 0; --k) wr.push_back(rnd_range());
            const uint32_t j = b.add(opl::K_NOP, nullptr, 0, rd, wr, (int32_t) i);
            CHECK(j != tsr_opl_builder::NO_ROOM && j != tsr_opl_builder::FAILED);
            idx.push_back(j);
            RD.push_back(rd);
            WR.push_back(wr);
        }
        const std::vector<uint8_t> blob = b.finish();
        const auto reach = reach_of_blob(blob, nullptr);
        auto conflict = [&](uint32_t i, uint32_t j) {      // op j (later) vs op i
            for (const auto & r : RD[j]) for (const auto & q : WR[i]) if (tsr_ranges_overlap(r, q)) return true;
            for (const auto & r : WR[j]) for (const auto & q : WR[i]) if (tsr_ranges_overlap(r, q)) return true;
            for (const auto & r : WR[j]) for (const auto & q : RD[i]) if (tsr_ranges_overlap(r, q)) return true;
            return false;
        };
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t i = 0; i < j; ++i) {
                if (conflict(i, j)) CHECK(reach[idx[j]][idx[i]]);
            }
            std::set<uint32_t> rp;
            real_preds(b, idx[j], rp);
            for (uint32_t p : rp) {
                const int32_t pi = b.tag_of(p);
                CHECK(pi >= 0 && conflict((uint32_t) pi, j));
                for (uint32_t p2 : rp) CHECK(p2 == p || !reach[p2][p]);   // reduced
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// OPL cache
// ---------------------------------------------------------------------------------------------

static std::vector<uint8_t> blob_of(uint8_t fill, size_t lines) { return std::vector<uint8_t>(64 * lines, fill); }

static void test_opl_cache() {
    tsr_opl_cache c;
    c.init(0, 0x1000, 4 * 64 * 4);          // room for 4 lists of 4 lines
    std::map<uint64_t, std::vector<uint8_t>> dram;
    int writes = 0;
    const tsr_dram_write_fn wr = [&](uint32_t ch, uint64_t off, const void * p, size_t n) {
        CHECK(ch == 0);
        dram[off].assign((const uint8_t *) p, (const uint8_t *) p + n);
        writes++;
    };
    uint64_t off[8] = {};
    bool hit = true;
    const auto A = blob_of(1, 4), B = blob_of(2, 4), C = blob_of(3, 4), D = blob_of(4, 4), E = blob_of(5, 4);
    CHECK(c.place(A, wr, &off[0], &hit) && !hit && writes == 1 && dram[off[0]] == A && off[0] == 0x1000);
    CHECK(c.place(A, wr, &off[1], &hit) && hit && writes == 1 && off[1] == off[0]);
    const auto A2 = A;                                    // equal content in another vector: a hit
    CHECK(c.place(A2, wr, &off[1], &hit) && hit && writes == 1);
    CHECK(c.place(B, wr, &off[2], &hit) && !hit && writes == 2 && off[2] != off[0]);
    CHECK(c.place(C, wr, &off[3], &hit) && !hit && c.place(D, wr, &off[4], &hit) && !hit && c.entries() == 4);
    CHECK(c.place(A, wr, &off[1], &hit) && hit);          // A is now the most recently used
    CHECK(c.place(E, wr, &off[5], &hit) && !hit && c.entries() == 4 && off[5] == off[2]);   // evicts B (LRU)
    CHECK(c.get_stats().evictions == 1 && dram[off[5]] == E);
    CHECK(c.place(B, wr, &off[6], &hit) && !hit && off[6] == off[3]);                        // B again: evicts C
    CHECK(c.place(A, wr, &off[1], &hit) && hit && off[1] == off[0]);
    CHECK(c.get_stats().hits == 4 && c.get_stats().misses == 6 && c.get_stats().bytes_written == 6 * 256);
    // a list larger than one slot evicts as many as needed; one larger than the region is refused
    const auto big = blob_of(9, 12);
    CHECK(c.place(big, wr, &off[7], &hit) && !hit && c.used_bytes() == 256 * 4);
    CHECK(!c.place(blob_of(7, 17), wr, &off[7], &hit));
    // a failing write leaves the cache as it was
    const size_t n0 = c.entries();
    const uint64_t used0 = c.used_bytes();
    bool threw = false;
    try {
        c.place(blob_of(6, 4), [](uint32_t, uint64_t, const void *, size_t) { throw std::runtime_error("write"); }, &off[7], &hit);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw && c.entries() <= n0 && c.used_bytes() <= used0);
    CHECK(c.place(blob_of(6, 4), wr, &off[7], &hit) && !hit);
    // the entry bound
    tsr_opl_cache e;
    e.init(0, 0, 1 << 20, 2);
    CHECK(e.place(A, wr, &off[0], &hit) && e.place(B, wr, &off[1], &hit) && e.place(C, wr, &off[2], &hit));
    CHECK(e.entries() == 2 && e.get_stats().evictions == 1);
    CHECK(e.place(A, wr, &off[0], &hit) && !hit);        // A was evicted first
    e.clear();
    CHECK(e.entries() == 0 && e.used_bytes() == 0);
    // FNV-1a 64 test vectors
    CHECK(tsr_opl_cache::hash((const uint8_t *) "", 0) == 0xcbf29ce484222325ull);
    CHECK(tsr_opl_cache::hash((const uint8_t *) "a", 1) == 0xaf63dc4c8601ec8cull);
}

// =============================================================================================
// The builder (SW §9.3 M7): the DRAM ranges of every kind, the preload table, and (with ggml) the
// records of ggml nodes, fusion, dependencies through views and KV planes, FA_NEW, the graph key and
// supports_op against the planners.
// =============================================================================================

static void test_kind_ranges() {
    tsr_opl_builder b(4);
    std::vector<tsr_dram_range> rd, wr;
    const uint64_t a0 = 0x100000, b0 = 0x200000, d0 = 0x300000;
    const uint32_t A = tsr_dram_handle(1, a0), B = tsr_dram_handle(1, b0), D = tsr_dram_handle(2, d0);
    uint32_t w[opl::fa::NARGS];
    // ADD, n = 100 (L = 7 lines), 8 rows, b one row broadcast (stride 0)
    opl::put_args(opl::ew_args{ D, 7, A, 7, B, 0, 100, 8, 1, 0 }, w);
    b.kind_ranges(opl::K_ADD, w, 0, rd, wr);
    CHECK(rd.size() == 2 && wr.size() == 1);
    CHECK(rd[0].ch == 1 && rd[0].lo == a0 && rd[0].hi == a0 + 8 * 7 * 64 && rd[0].row == 0);
    CHECK(rd[1].ch == 1 && rd[1].lo == b0 && rd[1].hi == b0 + 7 * 64);
    CHECK(wr[0].ch == 2 && wr[0].lo == d0 && wr[0].hi == d0 + 8 * 7 * 64);
    // FILL: no source, the rows of the destination (n = 100: 7 lines, 3 rows at a stride of 9 lines) are the only range
    opl::put_args(opl::fill_args{ D, 9, 100, 3, 0 }, w);
    b.kind_ranges(opl::K_FILL, w, 0, rd, wr);
    CHECK(rd.empty() && wr.size() == 1);
    if (wr.size() == 1) CHECK(wr[0].ch == 2 && wr[0].lo == d0 && wr[0].hi == d0 + 2 * 9 * 64 + 7 * 64 && wr[0].row == 7 * 64 && wr[0].stride == 9 * 64);
    // MUL by per-row scalars (FLAG_B_SCALAR, period 40 >= 20 rows: words 0..19 = 2 lines)
    opl::put_args(opl::ew_args{ D, 7, A, 7, B, 0, 100, 20, 40, opl::ew::FLAG_B_SCALAR }, w);
    b.kind_ranges(opl::K_MUL, w, 0, rd, wr);
    CHECK(rd.size() == 2 && rd[1].lo == b0 && rd[1].hi == b0 + 2 * 64);
    // ADD with a row period of 4 of 8 rows (b stride 7 lines): b rows 0..3
    opl::put_args(opl::ew_args{ D, 7, A, 7, B, 7, 100, 8, 4, 0 }, w);
    b.kind_ranges(opl::K_ADD, w, 0, rd, wr);
    CHECK(rd[1].lo == b0 && rd[1].hi == b0 + 4 * 7 * 64);
    // RMS_NORM: a per-row weight of period 3 (dense rows), and no weight
    opl::put_args(opl::rms_norm_args{ D, 7, A, 7, 100, 8, 0, 0, B, 3 }, w);
    b.kind_ranges(opl::K_RMS_NORM, w, 0, rd, wr);
    CHECK(rd.size() == 2 && rd[1].lo == b0 && rd[1].hi == b0 + 3 * 7 * 64 && wr[0].hi == d0 + 8 * 7 * 64);
    opl::put_args(opl::rms_norm_args{ D, 7, A, 7, 100, 8, 0, 0, opl::HANDLE_NONE, 3 }, w);
    b.kind_ranges(opl::K_RMS_NORM, w, 0, rd, wr);
    CHECK(rd.size() == 1);
    // ROPE: 3 tokens of 14 heads x 64 (56 lines) in a fused-qkv view (token stride 60 lines): strided
    // source rows, the freq-factor table (32 values: 2 lines), contiguous result
    opl::put_args(opl::rope_args{ D, 56, A, 60, 0, B, 0, 0, 0, 64, 64, 14, 3, opl::rope::MODE_NEOX }, w);
    b.kind_ranges(opl::K_ROPE, w, 0, rd, wr);
    CHECK(rd.size() == 2 && rd[0].row == 56 * 64 && rd[0].stride == 60 * 64 && rd[0].hi == a0 + 2 * 60 * 64 + 56 * 64);
    CHECK(rd[1].lo == b0 && rd[1].hi == b0 + 2 * 64 && wr[0].row == 0 && wr[0].hi == d0 + 3 * 56 * 64);
    // GET_ROWS: every row of the source (aux = its rows) may be read; 5 ids written
    opl::put_args(opl::get_rows_args{ D, 56, A, 56, 0, 5, 56 }, w);
    b.kind_ranges(opl::K_GET_ROWS, w, 1000, rd, wr);
    CHECK(rd.size() == 1 && rd[0].hi == a0 + 1000 * 56 * 64 && wr[0].hi == d0 + 5 * 56 * 64);
    // SET_ROWS_KV (E = 128, LG = 3): the source rows, and its plane written on every channel (LG·17·E/64 beats)
    const uint32_t geom = opl::geom_word(2, 3);
    opl::put_args(opl::set_rows_kv_args{ 0, 0, A, 8, 0, 2, 128, 0, 0x4000, geom, 0, 0 }, w);
    b.kind_ranges(opl::K_SET_ROWS_KV, w, 0, rd, wr);
    CHECK(rd.size() == 1 && rd[0].hi == a0 + 2 * 8 * 64 && wr.size() == 4);
    tsr_kv_geom g = { 128, 4, 3 };
    for (uint32_t c = 0; c < 4; ++c) {
        CHECK(wr[c].ch == c && wr[c].lo == 0x4000ull * 64 && wr[c].hi == 0x4000ull * 64 + tsr_kv_plane_beats(&g) * 64);
    }
    // FLASH_ATTN: q, the K and V planes on every channel and its f32 mask copy (2 rows of L(300) = 19 lines)
    opl::flash_attn_args f{};
    f.dst = D; f.dst_stride = 8; f.q = A; f.q_head_stride = 4; f.q_token_stride = 8; f.n_kv = 300; f.head_dim = 64;
    f.n_head = 2; f.n_head_kv = 2; f.n_tokens = 2; f.mask = B; f.k_plane = 0x4000; f.v_plane = 0x5000; f.geom = geom; f.d = 64; f.g = 1;
    opl::put_args(f, w);
    b.kind_ranges(opl::K_FLASH_ATTN, w, 0, rd, wr);
    CHECK(rd.size() == 1 + 4 + 4 + 1 && wr.size() == 1);
    CHECK(rd[0].hi == a0 + 2 * 8 * 64 && rd[5].lo == 0x5000ull * 64 && rd[9].lo == b0 && rd[9].hi == b0 + 2 * 19 * 64);
    f.mask = opl::HANDLE_NONE;
    opl::put_args(f, w);
    b.kind_ranges(opl::K_FLASH_ATTN, w, 0, rd, wr);
    CHECK(rd.size() == 9);
    // the plane ranges order a FLASH_ATTN after the SET_ROWS_KV writing its K plane (RAW) and a later
    // SET_ROWS_KV after it (WAR)
    tsr_opl_builder h(4);
    opl::put_args(opl::set_rows_kv_args{ 0, 0, A, 8, 0, 2, 128, 0, 0x4000, geom, 0, 0 }, w);
    std::vector<tsr_dram_range> r2, w2;
    h.kind_ranges(opl::K_SET_ROWS_KV, w, 0, r2, w2);
    const uint32_t s0 = h.add(opl::K_SET_ROWS_KV, w, opl::setrows::NARGS, r2, w2, 0);
    opl::put_args(f, w);
    h.kind_ranges(opl::K_FLASH_ATTN, w, 0, r2, w2);
    const uint32_t f0 = h.add(opl::K_FLASH_ATTN, w, opl::fa::NARGS, r2, w2, 1);
    opl::put_args(opl::set_rows_kv_args{ 0, 0, A, 8, 0, 2, 128, 1, 0x5000, geom, 0, 0 }, w);
    h.kind_ranges(opl::K_SET_ROWS_KV, w, 0, r2, w2);
    const uint32_t s1 = h.add(opl::K_SET_ROWS_KV, w, opl::setrows::NARGS, r2, w2, 2);
    CHECK(h.op(f0).dep0 == s0 && h.op(s1).dep0 == f0 && h.op(s1).dep1 == opl::DEP_NONE);
    // QSA_SELECT (SW-126) writes the f32 mask rows that a FLASH_ATTN reads as its mask (2 rows of L(300) = 19 lines at a stride of 21): the range orders
    // that FLASH_ATTN after it, and a later QSA_SELECT of the next layer's mask area after that FLASH_ATTN (WAR). QSA_SCORE reads and writes both planes
    // (4 channels each) and writes its score rows.
    {
        tsr_opl_builder q(4);
        const uint32_t C = tsr_dram_handle(2, 0x500000), P = tsr_dram_handle(2, 0x600000), S = tsr_dram_handle(2, 0x700000);
        opl::put_args(opl::qsa_select_args{ B, 21, S, 40, 0, 4, 300, 2, P, P, 64, 0 }, w);
        q.kind_ranges(opl::K_QSA_SELECT, w, 0, rd, wr);
        CHECK(wr.size() == 1 && wr[0].ch == 1 && wr[0].lo == b0 && wr[0].hi == b0 + 21 * 64 + 19 * 64);
        const uint32_t sel0 = q.add(opl::K_QSA_SELECT, w, opl::qsel::NARGS, rd, wr, 0);
        opl::flash_attn_args fa = f;
        fa.mask = B;
        opl::put_args(fa, w);
        q.kind_ranges(opl::K_FLASH_ATTN, w, 0, r2, w2);
        const uint32_t fa0 = q.add(opl::K_FLASH_ATTN, w, opl::fa::NARGS, r2, w2, 1);
        CHECKM(q.op(fa0).dep0 == sel0 || q.op(fa0).dep1 == sel0, "FLASH_ATTN does not depend on the QSA_SELECT that writes its mask (deps %u, %u)", q.op(fa0).dep0, q.op(fa0).dep1);
        opl::put_args(opl::qsa_select_args{ B, 21, S, 40, 0, 4, 300, 2, P, P, 64, 0 }, w);
        q.kind_ranges(opl::K_QSA_SELECT, w, 0, rd, wr);
        const uint32_t sel1 = q.add(opl::K_QSA_SELECT, w, opl::qsel::NARGS, rd, wr, 2);
        CHECKM(q.op(sel1).dep0 == fa0 || q.op(sel1).dep1 == fa0, "the next QSA_SELECT does not wait for the FLASH_ATTN that read the mask");
        (void) C;
        opl::qsa_score_args sc{};
        sc.score = S; sc.score_stride = 40; sc.kraw = A; sc.kraw_stride = 8; sc.qidx = B; sc.qidx_stride = 34; sc.raw_plane = 0x4000; sc.mem_plane = 0x5000;
        sc.geom = geom; sc.n_kv = 300; sc.t_heads = 2u | (4u << 16);
        opl::put_args(sc, w);
        q.kind_ranges(opl::K_QSA_SCORE, w, 0, rd, wr);
        CHECK(wr.size() == 4 + 4 + 1 && wr[8].lo == 0x700000ull && rd.size() >= 2 + 4 + 4);
    }
    // MUL_MAT_BEGIN: the ranges of its MUL_MAT (y is its write); MUL_MAT_END: word 0 is an op index, not a handle: none
    uint32_t m[mm::NARGS];
    mm_args(m, 0x10000, 0x20000, 0x800000u, 32, 64, 2, TSR_FMT_Q8_0, tsr_dram_handle(0, 0x30000), 0, 0);
    std::vector<tsr_dram_range> mr, mw;
    b.kind_ranges(opl::K_MUL_MAT, m, 0, mr, mw);
    b.kind_ranges(opl::K_MUL_MAT_BEGIN, m, 0, rd, wr);
    CHECK(rd.size() == mr.size() && wr.size() == mw.size() && wr.size() == 1 && !rd.empty());
    for (size_t i = 0; i < rd.size(); ++i) CHECK(rd[i].ch == mr[i].ch && rd[i].lo == mr[i].lo && rd[i].hi == mr[i].hi);
    CHECK(wr[0].lo == mw[0].lo && wr[0].hi == mw[0].hi);
    const uint32_t en[1] = { 0x10000u };
    b.kind_ranges(opl::K_MUL_MAT_END, en, 0, rd, wr);
    CHECK(rd.empty() && wr.empty());
    // MUL_MAT_ID with FOLD (SW-136): DST_STRIDE is the handle of the router's weights, so the record reads one line of them (4 * N_USED
    // bytes) and writes exactly one row of N elements at DST; without FOLD it writes T * N_USED rows and reads no weights
    {
        namespace mi = opl::mmid;
        const uint32_t NU = 8, NE = 64, N = 96, K = 256;
        const uint32_t X = tsr_dram_handle(1, 0x10000), I = tsr_dram_handle(1, 0x20000), WT = tsr_dram_handle(1, 0x30000),
                       Y = tsr_dram_handle(2, 0x40000);
        uint32_t f[mi::NARGS] = {};
        f[mi::DST] = Y; f[mi::DST_STRIDE] = WT; f[mi::X] = X; f[mi::X_SLOT_STRIDE] = 0; f[mi::X_TOK_STRIDE] = 0; f[mi::IDS] = I;
        f[mi::IDS_STRIDE] = 0; f[mi::W_OFF] = 0; f[mi::EXP_STRIDE] = 1; f[mi::FMT] = TSR_FMT_Q8_0; f[mi::N] = N; f[mi::K] = K; f[mi::T] = 1;
        f[mi::N_USED] = NU; f[mi::N_EXPERT] = NE; f[mi::SCALE] = opl::HANDLE_NONE; f[mi::FLAGS] = mi::FLAG_FOLD;
        std::vector<tsr_dram_range> fr, fw;
        b.kind_ranges(opl::K_MUL_MAT_ID, f, 0, fr, fw);
        CHECK(fw.size() == 1 && fw[0].ch == 2 && fw[0].lo == 0x40000ull && fw[0].hi == 0x40000ull + 64ull * ((N * 4 + 63) / 64));
        size_t n_wts = 0;
        for (const tsr_dram_range & r : fr) n_wts += (r.ch == 1 && r.lo == 0x30000ull && r.hi == 0x30000ull + 64ull);
        CHECK(n_wts == 1);
        f[mi::FLAGS] = 0;
        f[mi::DST_STRIDE] = 7;                                  // a plain record: DST_STRIDE is a stride in lines, not a handle
        std::vector<tsr_dram_range> pr, pw;
        b.kind_ranges(opl::K_MUL_MAT_ID, f, 0, pr, pw);
        CHECK(pw.size() == 1 && pr.size() + 1 == fr.size());
        for (const tsr_dram_range & r : pr) CHECK(!(r.ch == 1 && r.lo == 0x30000ull));
    }
}

static void test_builder_preload() {
    tsr_opl_builder b(4);
    const uint32_t P = tsr_dram_handle(1, 0x1000), K = tsr_dram_handle(1, 0x2000);
    CHECK(b.preload(P, 4) == 0 && b.preload(P, 4) == 0 && b.n_pre() == 1);   // one entry per (source, size)
    CHECK(b.preload(K, 8) == 64 && b.n_pre() == 2 && b.pre_lines() == 2);
    CHECK(b.preload(P, 8) == 128 && b.n_pre() == 3);                        // same source, another size
    CHECK(b.preload_lines_with({ { P, 4 }, { K, 8 } }) == 3);               // nothing new
    CHECK(b.preload_lines_with({ { K, 16000 } }) == (192 + 16000 + 63) / 64);
    CHECK(b.preload(tsr_dram_handle(1, 0x9000), 16384) == tsr_opl_builder::NO_ROOM && b.n_pre() == 3);
    CHECK(b.preload(P, 0) == tsr_opl_builder::FAILED);
    CHECK(b.preload(tsr_dram_handle(1, 0xA000), 64 * 253) == 192 && b.pre_lines() == 256);   // exactly full
    CHECK(b.preload(tsr_dram_handle(1, 0xB000), 4) == tsr_opl_builder::NO_ROOM);
    // the blob carries the table: entries at 64-aligned offsets, pre_lines covering the last one
    uint32_t a[mm::NARGS];
    mm_args(a, IO, IO + 0x10000, 0x800000u, 64, 64, 1);
    CHECK(b.mul_mat(a, 0) == 0);
    const std::vector<uint8_t> blob = b.finish();
    opl::reader r;
    CHECK(r.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK && r.hdr().n_pre == 4 && r.hdr().pre_lines == 256);
    CHECK(r.pre(0).src == P && r.pre(0).bytes == 4 && r.pre(1).pre_byte == 64 && r.pre(3).pre_byte == 192);
    b.reset();
    CHECK(b.n_pre() == 0 && b.pre_lines() == 0 && b.preload(K, 8) == 0);
}

#if defined(TSR_UNITS_BUILD)
// ---- ggml graphs on fake device addresses (no device) ----
// Every allocated tensor's data is a fake address FAKE + byte; the fake environment maps it to channel 1
// at that byte. Weights get addresses too (RAW tensors in the real backend). KV-cache tensors resolve by
// name to fake planes.
static const uint64_t FAKE = 0x7e0000000000ull;
static void * fake_at(uint64_t off) { return (void *) (uintptr_t) (FAKE + off); }

struct fake_kv {
    std::map<std::string, tsr_kv_tensor> t;
    void add(const char * name, uint32_t which, uint32_t E, uint32_t kv_size, uint64_t plane_off) {
        tsr_kv_tensor & x = t[name];
        x.name = name;
        x.shape.which = which;
        x.shape.E = E;
        x.shape.kv_size = kv_size;
        x.shape.n_stream = 1;
        x.shape.C = 4;
        x.shape.LG = tsr_kv_lg_min(kv_size, 4);
        x.shape.row_bytes = (size_t) E / 32 * 34;
        tsr_kv_plane p;
        p.which = which;
        p.kv_size = kv_size;
        p.geom = { E, 4, x.shape.LG };
        p.off = plane_off;
        p.bytes = tsr_kv_plane_beats(&p.geom) * 64;
        x.planes.push_back(p);
    }
};

// Qwen4's index cache (AT-23): E = 256 as ggml sees it, two planes of E = 128 per stream, RAW (V layout) then MEM (K layout)
static void fake_kv_add_idx(fake_kv * kv, const char * name, uint32_t kv_size, uint64_t raw_off, uint64_t mem_off) {
    tsr_kv_tensor & x = kv->t[name];
    x.name = name;
    x.shape.which = TSR_KV_K;
    x.shape.E = 256;
    x.shape.kv_size = kv_size;
    x.shape.n_stream = 1;
    x.shape.C = 4;
    x.shape.LG = tsr_kv_lg_min(kv_size, 4);
    x.shape.row_bytes = 272;
    x.shape.idx = true;
    for (int i = 0; i < 2; ++i) {
        tsr_kv_plane p;
        p.which = i == 0 ? TSR_KV_V : TSR_KV_K;
        p.kv_size = kv_size;
        p.geom = { 128, 4, x.shape.LG };
        p.off = i == 0 ? raw_off : mem_off;
        p.bytes = tsr_kv_plane_beats(&p.geom) * 64;
        x.planes.push_back(p);
    }
}

static tsr_build_env fake_env(fake_kv * kv, uint32_t t_max = 8) {
    tsr_build_env e;
    e.cfg = tsr::plan::U200_K4;
    e.cfg.t_max = t_max;
    e.pl = tsr::plan::plan_limits_of(e.cfg);
    e.num_ch = 4;
    e.loc = [](const ggml_tensor * t, tsr_tloc * l) {
        const uint64_t a = (uint64_t) (uintptr_t) t->data;
        if (t->data == nullptr || a < FAKE || a >= FAKE + (1ull << 34)) {
            return false;
        }
        l->ch = 1;
        l->off = a - FAKE;
        return true;
    };
    e.kv_view = [kv](const ggml_tensor * t, tsr_kv_view * v) {
        const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        auto it = kv != nullptr ? kv->t.find(base->name) : std::map<std::string, tsr_kv_tensor>::iterator();
        if (kv == nullptr || it == kv->t.end() || t->data == nullptr || base->data == nullptr) {
            return false;
        }
        const uint64_t rel = (uint64_t) ((const char *) t->data - (const char *) base->data);
        v->t = &it->second;
        v->plane = &it->second.planes[0];
        v->mem = it->second.shape.idx ? &it->second.planes[1] : nullptr;
        v->stream = 0;
        v->cell0 = (uint32_t) (rel / it->second.shape.row_bytes);
        v->byte_in_row = (uint32_t) (rel % it->second.shape.row_bytes);
        return true;
    };
    e.fa_mask = [](const ggml_tensor * fa) {
        tsr_msum_ref r;
        r.valid = true;
        r.n_q = (uint32_t) fa->src[0]->ne[1];
        r.n_kv = (uint32_t) fa->src[1]->ne[1];
        r.msum_handle = tsr_dram_handle(1, 0x3F000000);
        r.mask_handle = fa->src[3] != nullptr ? tsr_dram_handle(1, 0x3E000000) : opl::HANDLE_NONE;
        return r;
    };
    e.raw_ok = [](const ggml_tensor * t) {
        return (t->view_src == nullptr || t->view_offs % 64 == 0) && strncmp(t->name, "devw", 4) != 0;
    };
    e.kv_probe = [](const ggml_tensor * t, tsr_kv_shape * s) {
        const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        return tsr_kv_identify(base->name, base->type == GGML_TYPE_Q8_0, base->ne, base->nb, 4, 32768, s, nullptr);
    };
    e.fa_mask_probe = [](const ggml_tensor *) { return true; };
    e.hc_area = [](uint32_t lines, uint32_t * h) {            // the hyper-connection area (SW-127): 4,096 lines of channel 2
        if (lines > 4096u) {
            return false;
        }
        *h = tsr_dram_handle(2, 0x4000000);
        return true;
    };
    return e;
}

struct gctx {
    ggml_context * ctx;
    gctx() {
        ggml_init_params ip = { 64u << 20, nullptr, true };
        ctx = ggml_init(ip);
    }
    ~gctx() { ggml_free(ctx); }
    ggml_tensor * f32(int64_t n0, int64_t n1, uint64_t off, const char * name, int64_t n2 = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        t->data = fake_at(off);
        ggml_set_name(t, name);
        return t;
    }
};

static ggml_cgraph * graph_of(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    return g;
}

static int node_index(const ggml_cgraph * g, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g)); ++i) {
        if (ggml_graph_node(const_cast<ggml_cgraph *>(g), i) == t) return i;
    }
    return -1;
}

// Pass 3: the pairs of a Qwen-like chain and the cases that must not fuse.
static void test_build_fusion() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    {
        gctx c;
        ggml_tensor * x = c.f32(896, 2, 0x0, "x");
        ggml_tensor * wq = ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 896, 896);
        wq->data = fake_at(0x10000000);
        ggml_tensor * bq = c.f32(896, 1, 0x100000, "bq");
        ggml_tensor * nw = c.f32(896, 1, 0x101000, "nw");
        ggml_tensor * q = ggml_mul_mat(c.ctx, wq, x);
        q->data = fake_at(0x200000);
        ggml_tensor * qb = ggml_add(c.ctx, q, bq);                 // bias: fuses (in place, as ggml-alloc does)
        qb->data = q->data;
        ggml_tensor * n = ggml_rms_norm(c.ctx, qb, 1e-6f);
        n->data = fake_at(0x210000);
        ggml_tensor * nm = ggml_mul(c.ctx, n, nw);                 // RMS_NORM + MUL(weight): fuses
        nm->data = fake_at(0x220000);
        ggml_tensor * wo = ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 896, 896);
        wo->data = fake_at(0x11000000);
        ggml_tensor * o = ggml_mul_mat(c.ctx, wo, nm);
        o->data = fake_at(0x230000);
        ggml_tensor * r = ggml_add(c.ctx, x, o);                   // residual, the MUL_MAT as src1: fuses
        r->data = fake_at(0x240000);
        ggml_cgraph * g = graph_of(c.ctx, r);
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECK(f.n_pairs == 3);
        CHECK(f.with[node_index(g, q)] == node_index(g, qb) && f.into[node_index(g, qb)] == node_index(g, q));
        CHECK(f.with[node_index(g, n)] == node_index(g, nm) && f.with[node_index(g, o)] == node_index(g, r));
        // the fused MUL_MAT words: y = the ADD's result, addend = x rows (stride 56 lines, 2 tokens)
        uint32_t a[mm::NARGS];
        mm_args(a, 0x220000, 0x230000, 0x800000u, 896, 896, 2);
        std::string why;
        CHECK(tsr_fuse_mm_add(env, o, r, a, &why));
        CHECK(a[mm::Y] == tsr_dram_handle(1, 0x240000) && a[mm::Y_STRIDE] == 56 && a[mm::ADD] == tsr_dram_handle(1, 0) &&
              a[mm::ADD_STRIDE] == 56);
        mm_args(a, 0x0, 0x200000, 0x800000u, 896, 896, 2);
        CHECK(tsr_fuse_mm_add(env, q, qb, a, &why) && a[mm::ADD] == tsr_dram_handle(1, 0x100000) && a[mm::ADD_STRIDE] == 0);
        // the fused RMS_NORM record: the weight word and the MUL's result
        tsr_rec rec;
        CHECK(tsr_lower_m7(env, false, n, nm, &rec, &why));
        CHECK(rec.kind == opl::K_RMS_NORM && rec.args[opl::rms::W] == tsr_dram_handle(1, 0x101000) && rec.args[opl::rms::W_PERIOD] == 1 &&
              rec.args[opl::rms::DST] == tsr_dram_handle(1, 0x220000) && rec.args[opl::rms::SRC] == tsr_dram_handle(1, 0x200000) &&
              rec.args[opl::rms::ROWS] == 2 && rec.args[opl::rms::N] == 896);
    }
    {
        // not fused: a second user, an output, a node writing the addend in between, a scalar b, the
        // MUL's weight as src0, an addend outside device memory
        gctx c;
        ggml_tensor * x = c.f32(64, 1, 0x0, "x");
        ggml_tensor * w = ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 64, 64);
        w->data = fake_at(0x10000000);
        ggml_tensor * b = c.f32(64, 1, 0x1000, "b");
        ggml_tensor * s1 = c.f32(1, 1, 0x2000, "s1");
        ggml_tensor * q1 = ggml_mul_mat(c.ctx, w, x);     q1->data = fake_at(0x10000);
        ggml_tensor * a1 = ggml_add(c.ctx, q1, b);        a1->data = fake_at(0x11000);
        ggml_tensor * u1 = ggml_scale(c.ctx, q1, 2.0f);   u1->data = fake_at(0x12000);   // q1's second user
        ggml_tensor * q2 = ggml_mul_mat(c.ctx, w, x);     q2->data = fake_at(0x20000);
        ggml_tensor * t2 = ggml_scale(c.ctx, x, 3.0f);    t2->data = b->data;            // writes b in between
        ggml_tensor * a2 = ggml_add(c.ctx, q2, b);        a2->data = fake_at(0x21000);
        ggml_tensor * q3 = ggml_mul_mat(c.ctx, w, x);     q3->data = fake_at(0x30000);
        ggml_tensor * a3 = ggml_add(c.ctx, q3, s1);       a3->data = fake_at(0x31000);   // b.ne0 = 1
        ggml_tensor * n4 = ggml_rms_norm(c.ctx, x, 1e-6f); n4->data = fake_at(0x40000);
        ggml_tensor * m4 = ggml_mul(c.ctx, b, n4);        m4->data = fake_at(0x41000);   // the norm is src1
        ggml_tensor * q5 = ggml_mul_mat(c.ctx, w, x);     q5->data = fake_at(0x50000);
        ggml_tensor * bh = c.f32(64, 1, 0, "b_host");     bh->data = (void *) (uintptr_t) 0x1000;   // not on the device
        ggml_tensor * a5 = ggml_add(c.ctx, q5, bh);       a5->data = fake_at(0x51000);
        ggml_tensor * q6 = ggml_mul_mat(c.ctx, w, x);     q6->data = fake_at(0x60000);
        ggml_set_output(q6);
        ggml_tensor * a6 = ggml_add(c.ctx, q6, b);        a6->data = fake_at(0x61000);
        ggml_cgraph * g = ggml_new_graph(c.ctx);     // program order: q2, t2 (writes b), a2
        for (ggml_tensor * t : { a1, u1, q2, t2, a2, a3, m4, a5, a6 }) {
            ggml_build_forward_expand(g, t);
        }
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECK(f.n_pairs == 0);
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            if (f.with[i] >= 0) {
                fprintf(stderr, "  unexpected fusion: %s + %s\n", ggml_graph_node(g, i)->name, ggml_graph_node(g, f.with[i])->name);
            }
        }
    }
    {
        // SW-97: the soft cap behind a MUL_MAT (SCALE, TANH, SCALE) is recorded in cap_* whether or not the image has MUL_MAT_SOFTCAP;
        // softcap_* (the fused kind) only with it. A TANH with a second user is no soft cap.
        gctx c;
        ggml_tensor * x = c.f32(64, 1, 0x0, "x");
        ggml_tensor * w = ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 64, 64);
        w->data = fake_at(0x10000000);
        ggml_tensor * h  = ggml_mul_mat(c.ctx, w, x);          h->data  = fake_at(0x10000);
        ggml_tensor * s1 = ggml_scale(c.ctx, h, 1.0f / 30);    s1->data = fake_at(0x11000);
        ggml_tensor * t  = ggml_tanh(c.ctx, s1);               t->data  = fake_at(0x12000);
        ggml_tensor * o  = ggml_scale(c.ctx, t, 30.0f);        o->data  = fake_at(0x13000);
        ggml_tensor * h2 = ggml_mul_mat(c.ctx, w, x);          h2->data = fake_at(0x20000);
        ggml_tensor * u1 = ggml_scale(c.ctx, h2, 1.0f / 30);   u1->data = fake_at(0x21000);
        ggml_tensor * ut = ggml_tanh(c.ctx, u1);               ut->data = fake_at(0x22000);
        ggml_tensor * u2 = ggml_scale(c.ctx, ut, 30.0f);       u2->data = fake_at(0x23000);
        ggml_tensor * u3 = ggml_scale(c.ctx, ut, 2.0f);        u3->data = fake_at(0x24000);   // the TANH's second user
        ggml_cgraph * g = ggml_new_graph(c.ctx);
        for (ggml_tensor * e : { o, u2, u3 }) {
            ggml_build_forward_expand(g, e);
        }
        const int ih = node_index(g, h), ih2 = node_index(g, h2);
        tsr_build_env env_cap = env, env_nokind = env;     // the epilogue needs the capability and the kind
        env_cap.cfg.caps |= tsr::plan::CAPS_MVM_LOCAL_SOFTCAP;
        env_nokind.cfg.caps |= tsr::plan::CAPS_MVM_LOCAL_SOFTCAP;
        env_nokind.kinds &= ~(1ull << opl::K_MUL_MAT_SOFTCAP);
        const tsr_build_env * const envs[2] = { &env_cap, &env_nokind };
        for (const tsr_build_env * e : envs) {
            const tsr_fusion f = tsr_build_fusion(*e, g);
            CHECK(f.cap_first[ih] == node_index(g, s1) && f.cap_mid[ih] == node_index(g, t) && f.cap_tail[ih] == node_index(g, o));
            const bool fused = e == &env_cap;
            CHECK(f.softcap_tail[ih] == (fused ? node_index(g, o) : -1) && f.softcap_mid[ih] == (fused ? node_index(g, t) : -1));
            CHECK(f.cap_first[ih2] == -1 && f.cap_mid[ih2] == -1 && f.cap_tail[ih2] == -1 && f.softcap_tail[ih2] == -1);
        }
    }
    {
        // SW-97: a node between the head and the chain that writes the bytes of the chain's last node blocks the hoist of the chain to
        // the head: no cap_* (the soft cap would run before that node)
        gctx c;
        ggml_tensor * x = c.f32(64, 1, 0x0, "x");
        ggml_tensor * w = ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 64, 64);
        w->data = fake_at(0x10000000);
        ggml_tensor * h  = ggml_mul_mat(c.ctx, w, x);          h->data  = fake_at(0x30000);
        ggml_tensor * m  = ggml_scale(c.ctx, x, 2.0f);         m->data  = fake_at(0x33000);   // writes where o is
        ggml_tensor * s1 = ggml_scale(c.ctx, h, 1.0f / 30);    s1->data = fake_at(0x31000);
        ggml_tensor * t  = ggml_tanh(c.ctx, s1);               t->data  = fake_at(0x32000);
        ggml_tensor * o  = ggml_scale(c.ctx, t, 30.0f);        o->data  = fake_at(0x33000);
        ggml_cgraph * g = ggml_new_graph(c.ctx);
        for (ggml_tensor * e : { h, m, o }) {
            ggml_build_forward_expand(g, e);
        }
        CHECK(node_index(g, m) > node_index(g, h) && node_index(g, m) < node_index(g, s1));
        const int ih = node_index(g, h);
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECK(f.cap_first[ih] == -1 && f.cap_mid[ih] == -1 && f.cap_tail[ih] == -1);
    }
}

// Passes 2 and 4-6: records of views and KV planes, their dependencies, the shared preload entries and
// FA_NEW (SET_ROWS_KV -> FLASH_ATTN), also across a cut list.
static void test_build_deps_views() {
    fake_kv kv;
    kv.add("cache_k_l0", TSR_KV_K, 128, 256, 0x40000000);
    kv.add("cache_v_l0", TSR_KV_V, 128, 256, 0x40100000);
    const tsr_build_env env = fake_env(&kv);
    gctx c;
    const int64_t T = 2, D = 64;
    // a fused qkv projection result [4·64, T] (q: 2 heads, k: 1, v: 1) and its q / k views (ROPE reads views)
    ggml_tensor * qkv = c.f32(4 * D, T, 0x100000, "qkv");
    ggml_tensor * qv = ggml_view_3d(c.ctx, qkv, D, 2, T, D * 4, qkv->nb[1], 0);
    ggml_tensor * kvw = ggml_view_3d(c.ctx, qkv, D, 1, T, D * 4, qkv->nb[1], 2 * D * 4);
    ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, T);
    pos->data = fake_at(0x200000);
    ggml_tensor * qr = ggml_rope_ext(c.ctx, qv, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    qr->data = fake_at(0x300000);
    ggml_tensor * kr = ggml_rope_ext(c.ctx, kvw, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    kr->data = fake_at(0x310000);
    // a copy into the k part of qkv (bytes [512, 768) of every row): WAR after the K ROPE only
    ggml_tensor * kdst = ggml_view_2d(c.ctx, qkv, D, T, qkv->nb[1], 2 * D * 4);
    ggml_tensor * kc = ggml_cpy(c.ctx, ggml_reshape_2d(c.ctx, kr, D, T), kdst);
    // KV: SET_ROWS K / V, then FLASH_ATTN over the cache views
    ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, 128, 256, 1);
    ggml_set_name(ck, "cache_k_l0");
    ck->data = fake_at(0x1000000);
    ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, 128, 256, 1);
    ggml_set_name(cv, "cache_v_l0");
    cv->data = fake_at(0x1100000);
    ggml_tensor * ksrc = c.f32(128, T, 0x400000, "kcur");
    ggml_tensor * vsrc = c.f32(128, T, 0x410000, "vcur");
    ggml_tensor * kidx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, T);
    kidx->data = fake_at(0x500000);
    ggml_tensor * vidx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, T);
    vidx->data = fake_at(0x500100);
    ggml_tensor * sk = ggml_set_rows(c.ctx, ck, ksrc, kidx);
    ggml_tensor * sv = ggml_set_rows(c.ctx, cv, vsrc, vidx);
    ggml_tensor * q = c.f32(D, 2 * 2, 0x600000, "q", T);         // [64, 4 heads, T]
    q->ne[1] = 4; q->ne[2] = T; q->nb[2] = q->nb[1] * 4;
    ggml_tensor * kview = ggml_view_4d(c.ctx, ck, D, 2, 256, 1, ggml_row_size(GGML_TYPE_Q8_0, D), ggml_row_size(GGML_TYPE_Q8_0, 128),
                                       ggml_row_size(GGML_TYPE_Q8_0, 128) * 256, 0);
    ggml_tensor * vview = ggml_view_4d(c.ctx, cv, D, 2, 256, 1, ggml_row_size(GGML_TYPE_Q8_0, D), ggml_row_size(GGML_TYPE_Q8_0, 128),
                                       ggml_row_size(GGML_TYPE_Q8_0, 128) * 256, 0);
    ggml_tensor * mask = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, 256, T);
    ggml_set_name(mask, "attn_inp_kq_mask");
    mask->data = fake_at(0x700000);
    ggml_tensor * fa = ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, kview, 0, 2, 1, 3),
                                           ggml_permute(c.ctx, vview, 0, 2, 1, 3), mask, 0.125f, 0.0f, 0.0f);
    fa->data = fake_at(0x800000);
    ggml_tensor * qa = ggml_add(c.ctx, qkv, qkv);
    qa->data = qkv->data;   // in place: writes qkv first

    std::string why;
    tsr_rec r_add, r_qr, r_kr, r_kc, r_sk, r_sv, r_fa;
    CHECK(tsr_lower_m7(env, false, qa, nullptr, &r_add, &why));
    CHECK(tsr_lower_m7(env, false, qr, nullptr, &r_qr, &why));
    CHECK(tsr_lower_m7(env, false, kr, nullptr, &r_kr, &why));
    CHECK(tsr_lower_m7(env, false, kc, nullptr, &r_kc, &why));
    CHECK(tsr_lower_m7(env, false, sk, nullptr, &r_sk, &why));
    CHECK(tsr_lower_m7(env, false, sv, nullptr, &r_sv, &why));
    CHECK(tsr_lower_m7(env, false, fa, nullptr, &r_fa, &why));
    if (!why.empty()) fprintf(stderr, "  lowering: %s\n", why.c_str());
    // the words of SW §7.2: ROPE token strides (qkv row = 16 lines), heads, TS; SET_ROWS_KV plane words;
    // FLASH_ATTN q strides, planes, GEOM, D, G
    CHECK(r_qr.args[opl::rope::SRC] == tsr_dram_handle(1, 0x100000) && r_qr.args[opl::rope::SRC_STRIDE] == 16 &&
          r_qr.args[opl::rope::DST_STRIDE] == 8 && r_qr.args[opl::rope::N_HEADS] == 2 && r_qr.args[opl::rope::N_TOKENS] == 2 &&
          r_qr.args[opl::rope::TS] == opl::writer::f32_bits(powf(1e6f, -2.0f / 64.0f)) && r_qr.args[opl::rope::MODE] == opl::rope::MODE_NEOX);
    CHECK(r_kr.args[opl::rope::SRC] == tsr_dram_handle(1, 0x100000 + 512) && r_kr.args[opl::rope::N_HEADS] == 1);
    CHECK(r_sk.args[opl::setrows::PLANE] == 0x40000000u / 64 && r_sk.args[opl::setrows::WHICH] == 0 &&
          r_sv.args[opl::setrows::WHICH] == 1 && r_sk.args[opl::setrows::GEOM] == opl::geom_word(2, tsr_kv_lg_min(256, 4)) &&
          r_sk.args[opl::setrows::N_ROWS] == 2 && r_sk.args[opl::setrows::ROW_ELEMS] == 128);
    CHECK(r_fa.args[opl::fa::Q_HEAD_STRIDE] == 4 && r_fa.args[opl::fa::Q_TOKEN_STRIDE] == 16 && r_fa.args[opl::fa::DST_STRIDE] == 16 &&
          r_fa.args[opl::fa::K_PLANE] == 0x40000000u / 64 && r_fa.args[opl::fa::V_PLANE] == 0x40100000u / 64 &&
          r_fa.args[opl::fa::D] == 64 && r_fa.args[opl::fa::G] == 2 && r_fa.args[opl::fa::N_HEAD] == 4 &&
          r_fa.args[opl::fa::N_HEAD_KV] == 2 && r_fa.args[opl::fa::N_KV] == 256 && r_fa.args[opl::fa::MASK] == tsr_dram_handle(1, 0x3E000000) &&
          r_fa.args[opl::fa::SCALE] == opl::writer::f32_bits(0.125f));

    // encode in program order: dependencies through the views and the planes, one positions entry,
    // FA_NEW pointing at the K indices' entry
    tsr_opl_builder b(4);
    tsr_fanew_map fanew;
    const uint32_t i_add = tsr_encode(b, r_add, 0, fanew);
    const uint32_t i_qr = tsr_encode(b, r_qr, 1, fanew);
    const uint32_t i_kr = tsr_encode(b, r_kr, 2, fanew);
    const uint32_t i_kc = tsr_encode(b, r_kc, 3, fanew);
    tsr_note_kv_write(r_sk, &fanew);
    const uint32_t i_sk = tsr_encode(b, r_sk, 4, fanew);
    tsr_note_kv_write(r_sv, &fanew);
    const uint32_t i_sv = tsr_encode(b, r_sv, 5, fanew);
    tsr_rec r_fa2 = r_fa;
    const uint32_t i_fa = tsr_encode(b, r_fa, 6, fanew);
    CHECK(i_add == 0 && i_qr == 1 && i_kr == 2 && i_kc == 3 && i_sk == 4 && i_sv == 5 && i_fa == 6 && b.n_joins() == 0);
    CHECK(b.op(i_qr).dep0 == i_add && b.op(i_kr).dep0 == i_add);                 // RAW through the views
    CHECK(b.op(i_kc).dep0 == i_kr && b.op(i_kc).dep1 == opl::DEP_NONE);           // WAR on k; WAW on qkv implied
    CHECK(b.op(i_sk).dep0 == opl::DEP_NONE && b.op(i_sv).dep0 == opl::DEP_NONE);
    CHECK(b.op(i_fa).dep0 == i_sk && b.op(i_fa).dep1 == i_sv);                   // RAW on both planes
    CHECK(r_qr.args[opl::rope::POS] == r_kr.args[opl::rope::POS] && b.n_pre() == 4);   // pos, k idx, v idx, MSUM
    CHECK(r_fa.args[opl::fa::FLAGS] == tsr::plan::attn::fa_flags(r_sk.args[opl::setrows::IDX], 2));
    // the record reads back through the reader with the host's argument rules
    const std::vector<uint8_t> blob = b.finish();
    opl::reader rd;
    CHECK(rd.open(blob.data(), (uint32_t) blob.size(), true) == opl::RET_OK);
    opl::record rr;
    while (rd.next(rr) == opl::RET_OK) {
        CHECK(rd.check_args(rr) == opl::RET_OK);
    }
    // the FLASH_ATTN alone in a new list (as after a cut): FA_NEW gets its own entry for the K indices
    tsr_opl_builder b2(4);
    CHECK(tsr_encode(b2, r_fa2, 0, fanew) == 0 && b2.n_pre() == 2 &&
          r_fa2.args[opl::fa::FLAGS] == tsr::plan::attn::fa_flags(r_fa2.args[opl::fa::MSUM] == 0 ? 64u : 0u, 2));
    // a list whose preload area has no room left: NO_ROOM, nothing added
    tsr_opl_builder b3(4);
    CHECK(b3.preload(tsr_dram_handle(1, 0x900000), 64 * 255) == 0);
    tsr_rec r_fa3 = r_fa;
    CHECK(tsr_encode(b3, r_fa3, 0, fanew) == tsr_opl_builder::NO_ROOM && b3.n_ops() == 0 && b3.n_pre() == 1);

    // KV sharing (SW §9.3, FA_NEW across a cut with the K indices overwritten): the plane a FLASH_ATTN reads, the CPY that copies
    // the K indices into a device area right after the SET_ROWS_KV, and a FLASH_ATTN in another list preloading FA_NEW from the copy
    uint32_t plane = 0;
    CHECK(tsr_fa_k_plane(env, fa, &plane) && plane == r_sk.kv_plane && !tsr_fa_k_plane(env, sk, &plane));
    const uint32_t copy_h = tsr_dram_handle(2, 0x40000);
    tsr_rec r_cp;
    CHECK(tsr_lower_kidx_snapshot(env, r_sk.kv_idx_src, 2, copy_h, &r_cp, &why) && r_cp.kind == opl::K_CPY &&
          r_cp.args[opl::cpy::DST] == copy_h && r_cp.args[opl::cpy::SRC] == r_sk.kv_idx_src && r_cp.args[opl::cpy::ROW_LINES] == 1 &&
          r_cp.args[opl::cpy::ROWS] == 1);
    tsr_rec r_cp680;
    CHECK(tsr_lower_kidx_snapshot(env, r_sk.kv_idx_src, 680, copy_h, &r_cp680, &why) && r_cp680.args[opl::cpy::ROW_LINES] == 85);
    tsr_build_env no_cpy = env;
    no_cpy.kinds &= ~(1ull << opl::K_CPY);
    CHECK(!tsr_lower_kidx_snapshot(no_cpy, r_sk.kv_idx_src, 2, copy_h, &r_cp, &why) && !tsr_lower_kidx_snapshot(env, 0, 0, copy_h, &r_cp, &why));
    // the CPY reads the indices' lines and writes the copy's, so a later writer of the indices waits for it and a reader of the copy
    // waits for the CPY
    tsr_opl_builder b4(4);
    tsr_rec r_sk4 = r_sk, r_cp4 = r_cp680;
    tsr_fanew_map fanew4;
    tsr_note_kv_write(r_sk4, &fanew4);
    const uint32_t i4_sk = tsr_encode(b4, r_sk4, 0, fanew4), i4_cp = tsr_encode(b4, r_cp4, 1, fanew4);
    CHECK(i4_sk == 0 && i4_cp == 1 && b4.op(i4_cp).dep0 == opl::DEP_NONE && b4.op(i4_cp).rd.size() == 1 && b4.op(i4_cp).wr.size() == 1 &&
          b4.op(i4_cp).wr[0].ch == 2 && b4.op(i4_cp).wr[0].lo == 0x40000);
    // the FLASH_ATTN of a later list: its FA_NEW entry comes from the copy (the map the backend hands tsr_encode), not the indices
    const tsr_fanew_map from_copy = { { plane, { copy_h, 2 } } };
    tsr_opl_builder b5(4);
    tsr_rec r_fa5 = r_fa;
    CHECK(tsr_encode(b5, r_fa5, 0, from_copy) == 0 && b5.n_pre() == 2);
    const std::vector<uint8_t> blob5 = b5.finish();
    opl::reader rd5;
    CHECK(rd5.open(blob5.data(), (uint32_t) blob5.size(), true) == opl::RET_OK && rd5.hdr().n_pre == 2);
    bool has_copy = false, has_idx = false;
    for (uint32_t i = 0; i < rd5.hdr().n_pre; ++i) {
        has_copy = has_copy || rd5.pre(i).src == copy_h;
        has_idx = has_idx || rd5.pre(i).src == r_sk.kv_idx_src;
    }
    CHECK(has_copy && !has_idx && r_fa5.args[opl::fa::FLAGS] == r_fa2.args[opl::fa::FLAGS] &&
          (r_fa5.args[opl::fa::FLAGS] >> 16) == 2);
}

// R7: the graph key follows shapes, addresses and parameters, not values.
static void test_build_key() {
    gctx c;
    ggml_tensor * x = c.f32(64, 1, 0x0, "x");
    ggml_tensor * w = c.f32(64, 1, 0x1000, "w");
    ggml_tensor * y = ggml_mul(c.ctx, x, w);
    y->data = fake_at(0x2000);
    ggml_tensor * z = ggml_scale(c.ctx, y, 0.5f);
    z->data = fake_at(0x3000);
    ggml_cgraph * g = graph_of(c.ctx, z);
    const uint64_t k0 = tsr_graph_key(g, 1);
    CHECK(k0 == tsr_graph_key(g, 1) && k0 != tsr_graph_key(g, 2));    // the placement epoch salts it
    float v = 2.0f;
    memcpy(&w->op_params[0], &v, 4);                                 // a leaf's op_params: not a node of the graph
    CHECK(tsr_graph_key(g, 1) == k0);
    x->data = fake_at(0x4000);                                       // a source moved
    CHECK(tsr_graph_key(g, 1) != k0);
    x->data = fake_at(0x0);
    CHECK(tsr_graph_key(g, 1) == k0);
    float s = 0.25f;
    memcpy(&z->op_params[0], &s, 4);                                 // another scale
    CHECK(tsr_graph_key(g, 1) != k0);
    s = 0.5f;
    memcpy(&z->op_params[0], &s, 4);
    CHECK(tsr_graph_key(g, 1) == k0);
    // a node of another shape (or strides) at the same address is another graph, even when no
    // other part of the key (FLASH_ATTN's mask words in the backend) would notice
    y->ne[0] = 32;
    y->ne[1] = 2;
    CHECK(tsr_graph_key(g, 1) != k0);
    y->ne[0] = 64;
    y->ne[1] = 1;
    CHECK(tsr_graph_key(g, 1) == k0);
    y->nb[1] = 512;
    CHECK(tsr_graph_key(g, 1) != k0);
    y->nb[1] = 256;
    CHECK(tsr_graph_key(g, 1) == k0);
    x->ne[1] = 3;                                                    // a source's shape
    CHECK(tsr_graph_key(g, 1) != k0);
    x->ne[1] = 1;
    CHECK(tsr_graph_key(g, 1) == k0);
}

// supports_op (probe mode) against the planners on independently built words (SW-20), with the
// 64-byte rule, over sweeps of shapes per kind; plus the rules that are not the planners'.
static int g_sweep_cases = 0, g_sweep_ok = 0;
static bool plans(uint32_t kind, const uint32_t * a, uint32_t n) {
    tsr::plan::kind_plan kp{};
    const tsr::plan::plan_limits l = tsr::plan::plan_limits_of(tsr::plan::U200_K4);
    return opl::check_args(kind, a, n, tsr::plan::PRE_MAX_LINES) == opl::RET_OK && tsr::plan::plan_kind(l, kind, a, n, &kp);
}
static void sweep_check(bool got, bool want, const char * what, int64_t p0, int64_t p1, int64_t p2) {
    g_sweep_cases++;
    g_sweep_ok += got ? 1 : 0;
    if (got != want) {
        fprintf(stderr, "  supports_op %s (%lld, %lld, %lld): got %d, the planner and the 64-byte rule say %d\n", what,
                (long long) p0, (long long) p1, (long long) p2, (int) got, (int) want);
        g_fail++;
    }
}
static uint32_t L16(int64_t n) { return (uint32_t) ((n + 15) / 16); }

static void test_supports_sweep() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    const int64_t ns[] = { 1, 15, 16, 17, 64, 100, 896, 4096, 15360, 262144, 1048560, 1048576 };
    const int64_t rws[] = { 1, 2, 7, 512, 70000 };
    std::string why;
    // element-wise: ADD / MUL with b the same shape, one row, one scalar, per-row scalars; SCALE; UNARY
    for (int64_t n : ns) {
        for (int64_t rows : rws) {
            if (n * rows > (1ll << 31)) continue;
            gctx c;
            ggml_tensor * a = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n, rows);
            const uint32_t L = L16(n), st = rows > 1 ? (uint32_t) (n * 4 / 64) : L;
            const bool rows_ok = rows == 1 || (n * 4) % 64 == 0;
            for (int bm = 0; bm < 4; ++bm) {
                ggml_tensor * b = bm == 0 ? ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n, rows)
                                : bm == 1 ? ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, n)
                                : bm == 2 ? ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 1)
                                          : ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 1, rows);
                for (int op = 0; op < 2; ++op) {
                    ggml_tensor * t = op == 0 ? ggml_add(c.ctx, a, b) : ggml_mul(c.ctx, a, b);
                    const bool scal = bm >= 2 && n > 1;
                    const uint32_t p = bm == 1 || bm == 2 ? 1u : (uint32_t) rows;
                    const uint32_t w[] = { 0, st, 0, st, 0, scal || p == 1 ? 0u : st, (uint32_t) n, (uint32_t) rows, p,
                                           scal ? opl::ew::FLAG_B_SCALAR : 0u };
                    const bool want = rows_ok && plans(op == 0 ? opl::K_ADD : opl::K_MUL, w, 10);
                    sweep_check(tsr_build_supports(env, t, &why), want, op == 0 ? "ADD" : "MUL", n, rows, bm);
                }
            }
            ggml_tensor * s = ggml_scale_bias(c.ctx, a, 0.5f, 0.25f);
            const uint32_t ws[] = { 0, st, 0, st, (uint32_t) n, (uint32_t) rows, opl::writer::f32_bits(0.5f), opl::writer::f32_bits(0.25f) };
            // rows that break the 64-byte row rule: one flat row of n·rows values, as the UNARY below (contiguous tensors)
            const uint32_t fls = (uint32_t) ((n * rows + 15) / 16);
            const uint32_t wsf[] = { 0, fls, 0, fls, (uint32_t) (n * rows), 1u, opl::writer::f32_bits(0.5f), opl::writer::f32_bits(0.25f) };
            sweep_check(tsr_build_supports(env, s, &why), rows_ok ? plans(opl::K_SCALE, ws, 8) : plans(opl::K_SCALE, wsf, 8), "SCALE", n, rows, 0);
            for (int u = 0; u < 4; ++u) {
                const ggml_unary_op uo[] = { GGML_UNARY_OP_TANH, GGML_UNARY_OP_GELU, GGML_UNARY_OP_SILU, GGML_UNARY_OP_EXP };
                ggml_tensor * t = ggml_unary(c.ctx, a, uo[u]);
                const uint32_t wu[] = { 0, st, 0, st, (uint32_t) n, (uint32_t) rows,
                                        u == 0 ? opl::unary::TANH : u == 1 ? opl::unary::GELU16 : opl::unary::SILU };
                // rows that break the 64-byte row rule: the node is one flat row of n·rows values (contiguous tensors)
                const uint32_t fl = (uint32_t) ((n * rows + 15) / 16);
                const uint32_t wf[] = { 0, fl, 0, fl, (uint32_t) (n * rows), 1u, wu[6] };
                sweep_check(tsr_build_supports(env, t, &why), u < 3 && (rows_ok ? plans(opl::K_UNARY, wu, 7) : plans(opl::K_UNARY, wf, 7)),
                            "UNARY", n, rows, u);
            }
            // RMS_NORM (and fused with a weight row: the probe of the norm alone)
            ggml_tensor * r = ggml_rms_norm(c.ctx, a, 1e-6f);
            const uint32_t wr[] = { 0, st, 0, st, (uint32_t) n, (uint32_t) rows, opl::writer::f32_bits(1e-6f),
                                    opl::writer::f32_bits(1.0f / (float) n), opl::HANDLE_NONE, 1 };
            sweep_check(tsr_build_supports(env, r, &why), rows_ok && plans(opl::K_RMS_NORM, wr, 10), "RMS_NORM", n, rows, 0);
            // GLU split / single form, SWIGLU / GEGLU / REGLU
            for (int v = 0; v < 3; ++v) {
                const ggml_glu_op go[] = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_REGLU };
                ggml_tensor * t = ggml_glu_split(c.ctx, a, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n, rows), go[v]);
                const uint32_t wg[] = { 0, st, 0, st, 0, st, (uint32_t) n, (uint32_t) rows, v == 0 ? opl::glu::SWIGLU : opl::glu::GEGLU16 };
                sweep_check(tsr_build_supports(env, t, &why), v < 2 && rows_ok && plans(opl::K_GLU, wg, 9), "GLU split", n, rows, v);
            }
            if (2 * n <= 1048576) {
                ggml_tensor * a2 = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 2 * n, rows);
                ggml_tensor * t = ggml_glu(c.ctx, a2, GGML_GLU_OP_SWIGLU, false);
                const uint32_t st2 = rows > 1 ? (uint32_t) (2 * n * 4 / 64) : L16(2 * n);
                const uint32_t wg[] = { 0, L, 0, st2, 0, st2, (uint32_t) n, (uint32_t) rows, opl::glu::SWIGLU };
                const bool want = (n * 4) % 64 == 0 && (rows == 1 || (2 * n * 4) % 64 == 0) && plans(opl::K_GLU, wg, 9);
                sweep_check(tsr_build_supports(env, t, &why), want, "GLU single", n, rows, 0);
                ggml_tensor * ts = ggml_glu(c.ctx, a2, GGML_GLU_OP_SWIGLU, true);
                sweep_check(tsr_build_supports(env, ts, &why), false, "GLU swapped", n, rows, 0);
            }
            // CONT / CPY (f32 rows), GET_ROWS (f32 source, ids of a leaf)
            ggml_tensor * ct = ggml_cont(c.ctx, a);
            const uint32_t wc[] = { 0, st, 0, st, L, (uint32_t) rows };
            // rows that break the 64-byte row rule: a contiguous copy is one row of n·rows values when that is whole lines (SW-114)
            const uint32_t fc = (uint32_t) ((n * rows + 15) / 16);
            const uint32_t wcd[] = { 0, fc, 0, fc, fc, 1u };
            sweep_check(tsr_build_supports(env, ct, &why),
                        rows_ok ? plans(opl::K_CPY, wc, 6) : ((n * rows) % 16 == 0 && plans(opl::K_CPY, wcd, 6)), "CONT", n, rows, 0);
            ggml_tensor * ids = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, rows);
            ggml_tensor * gr = ggml_get_rows(c.ctx, a, ids);
            const uint32_t wgr[] = { 0, st, 0, st, 0, (uint32_t) rows, L };
            sweep_check(tsr_build_supports(env, gr, &why), rows_ok && plans(opl::K_GET_ROWS, wgr, 7), "GET_ROWS", n, rows, 0);
            ggml_tensor * gh = ggml_get_rows(c.ctx, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, n, rows), ids);
            sweep_check(tsr_build_supports(env, gh, &why), false, "GET_ROWS f16", n, rows, 0);
        }
    }
    // ROPE: head dims, heads, tokens, modes, rotated dims, freq factors
    for (int64_t hd : { 16, 48, 64, 100, 128, 256, 512, 1024, 1040 }) {
        for (int64_t nh : { 1, 14, 40 }) {
            for (int64_t T : { 1, 3 }) {
                for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE }) {
                    for (int64_t nd : { hd, hd / 2, (int64_t) 32, (int64_t) 48 }) {
                        for (int ffm = 0; ffm < 2; ++ffm) {
                            gctx c;
                            ggml_tensor * x = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, hd, nh, T);
                            ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, mode == GGML_ROPE_TYPE_MROPE ? 4 * T : T);
                            ggml_tensor * ff = ffm ? ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, std::max<int64_t>(nd / 2, 1)) : nullptr;
                            int sections[GGML_MROPE_SECTIONS] = { 8, 8, 8, 8 };
                            ggml_tensor * t = mode == GGML_ROPE_TYPE_MROPE
                                ? ggml_rope_multi(c.ctx, x, pos, ff, (int) nd, sections, mode, 4096, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)
                                : ggml_rope_ext(c.ctx, x, pos, ff, (int) nd, mode, 4096, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                            const uint32_t H = (uint32_t) (hd * nh / 16);
                            const bool lines_ok = (hd * 4) % 64 == 0;     // heads on lines (the token rows then are too)
                            const uint32_t w[] = { 0, H, 0, H, 0, ffm ? 0u : opl::HANDLE_NONE, 0, 0, 0, (uint32_t) hd, (uint32_t) nd,
                                                   (uint32_t) nh, (uint32_t) T, mode == GGML_ROPE_TYPE_NEOX ? opl::rope::MODE_NEOX : 0u };
                            const bool want = mode != GGML_ROPE_TYPE_MROPE && (T == 1 || lines_ok) && plans(opl::K_ROPE, w, 14);
                            sweep_check(tsr_build_supports(env, t, &why), want, "ROPE", hd, nh * 1000 + T, mode * 100000 + nd * 10 + ffm);
                        }
                    }
                }
            }
        }
    }
    // SET_ROWS into KV caches of several E; into a plain tensor (R1: never)
    for (int64_t E : { 64, 96, 128, 576, 1024, 8192, 32704, 32768 }) {
        gctx c;
        ggml_tensor * cache = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, 512, 1);
        ggml_set_name(cache, "cache_k_l3");
        ggml_tensor * src = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, E, 4);
        ggml_tensor * idx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, 4);
        ggml_tensor * t = ggml_set_rows(c.ctx, cache, src, idx);
        tsr_kv_shape s;
        const bool is_kv = tsr_kv_identify("cache_k_l3", true, cache->ne, cache->nb, 4, 32768, &s, nullptr);
        const uint32_t w[] = { 0, 0, 0, (uint32_t) (E * 4 / 64), 0, 4, (uint32_t) E, 0, 0, opl::geom_word((uint32_t) E / 64, s.LG), 0, 0 };
        sweep_check(tsr_build_supports(env, t, &why), is_kv && plans(opl::K_SET_ROWS_KV, w, 12), "SET_ROWS", E, 512, 0);
        ggml_tensor * plain = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, E, 512);
        sweep_check(tsr_build_supports(env, ggml_set_rows(c.ctx, plain, src, idx), &why), false, "SET_ROWS plain", E, 512, 0);
    }
    // FLASH_ATTN_EXT on KV-cache views: D, KV heads, GQA ratio, tokens, cells
    for (int64_t D : { 64, 96, 128, 256, 512 }) {
        for (int64_t nkv : { 1, 2, 8 }) {
            for (int64_t G : { 1, 2, 7, 16, 65 }) {
                for (int64_t T : { 1, 8 }) {
                    for (int64_t cells : { 256, 4096 }) {
                        if (D * nkv > 32768) continue;
                        gctx c;
                        const int64_t E = D * nkv;
                        ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
                        ggml_set_name(ck, "cache_k_l0");
                        ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
                        ggml_set_name(cv, "cache_v_l0");
                        ggml_tensor * q = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, G * nkv, T);
                        const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, D), es = ggml_row_size(GGML_TYPE_Q8_0, E);
                        ggml_tensor * k = ggml_view_4d(c.ctx, ck, D, nkv, cells, 1, rs, es, es * cells, 0);
                        ggml_tensor * v = ggml_view_4d(c.ctx, cv, D, nkv, cells, 1, rs, es, es * cells, 0);
                        ggml_tensor * m = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, cells, T);
                        ggml_tensor * fa = ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, k, 0, 2, 1, 3),
                                                               ggml_permute(c.ctx, v, 0, 2, 1, 3), m, 0.125f, 0.0f, 0.0f);
                        tsr_kv_shape s;
                        const bool is_kv = tsr_kv_identify("cache_k_l0", true, ck->ne, ck->nb, 4, 32768, &s, nullptr);
                        const uint32_t K = (uint32_t) (G * nkv * D);
                        opl::flash_attn_args f{};
                        f.dst_stride = K / 16; f.q_head_stride = (uint32_t) D / 16; f.q_token_stride = K / 16; f.n_kv = (uint32_t) cells;
                        f.head_dim = (uint32_t) D; f.n_head = (uint32_t) (G * nkv); f.n_head_kv = (uint32_t) nkv; f.n_tokens = (uint32_t) T;
                        f.mask = opl::HANDLE_NONE; f.scale = opl::writer::f32_bits(0.125f); f.geom = opl::geom_word((uint32_t) E / 64, s.LG);
                        f.d = (uint32_t) D; f.g = (uint32_t) G;
                        uint32_t w[opl::fa::NARGS];
                        opl::put_args(f, w);
                        const bool want = is_kv && (D == 64 || D == 128 || D == 256 || D == 512) && plans(opl::K_FLASH_ATTN, w, 22);
                        sweep_check(tsr_build_supports(env, fa, &why), want, "FLASH_ATTN", D, nkv * 100 + G, T * 100000 + cells);
                    }
                }
            }
        }
    }
    // the no-ops are supported; DUP is not (R1)
    {
        gctx c;
        ggml_tensor * a = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 64, 4);
        CHECK(tsr_build_supports(env, ggml_reshape_1d(c.ctx, a, 256), &why) && tsr_build_supports(env, ggml_transpose(c.ctx, a), &why));
        CHECK(!tsr_build_supports(env, ggml_dup(c.ctx, a), &why));
        // a view at a non-64-byte offset (the 64-byte rule) and a device-format weight as an operand
        ggml_tensor * vv = ggml_view_2d(c.ctx, a, 32, 2, a->nb[1], 32);
        CHECK(!tsr_build_supports(env, ggml_scale(c.ctx, vv, 2.0f), &why));
        ggml_tensor * dw = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 64, 4);
        ggml_set_name(dw, "devw");
        CHECK(!tsr_build_supports(env, ggml_get_rows(c.ctx, dw, ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 2)), &why));
    }
    printf("  supports_op sweep: %d cases against the planners, %d supported\n", g_sweep_cases, g_sweep_ok);
    CHECK(g_sweep_ok > g_sweep_cases / 4 && g_sweep_ok < g_sweep_cases);
}

// Rules of supports_op that the shape sweep does not reach.
static void test_supports_rules() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    {
        // the stride rule (SW §9.3): rows 80 bytes apart ([16 x 4] of a [20 x 4] f32), as an operand and
        // as the result, are refused although every row is one whole line
        gctx c;
        ggml_tensor * big = c.f32(20, 4, 0x0, "big");
        ggml_tensor * other = c.f32(16, 4, 0x1000, "other");
        ggml_tensor * sv = ggml_view_2d(c.ctx, big, 16, 4, big->nb[1], 0);
        CHECK(!tsr_build_supports(env, ggml_add(c.ctx, sv, other), &why));          // operand a
        CHECK(!tsr_build_supports(env, ggml_add(c.ctx, other, sv), &why));          // operand b
        CHECK(!tsr_build_supports(env, ggml_add_inplace(c.ctx, sv, other), &why));  // result (and a)
        CHECK(!tsr_build_supports(env, ggml_cpy(c.ctx, other, sv), &why));          // CPY into it
        CHECK(!tsr_build_supports(env, ggml_cpy(c.ctx, sv, other), &why));          // CPY from it
        CHECK(tsr_build_supports(env, ggml_add(c.ctx, other, other), &why));        // the control
    }
    {
        // a result that is a view must have rows of whole lines: [17 x 4] of a [32 x 4] f32 (rows 128
        // bytes apart; the whole-line stores of rows of 68 bytes would overwrite columns 17-31)
        gctx c;
        ggml_tensor * A = c.f32(32, 4, 0x0, "A");
        ggml_tensor * S = c.f32(32, 4, 0x1000, "S");
        ggml_tensor * vA = ggml_view_2d(c.ctx, A, 17, 4, A->nb[1], 0);
        ggml_tensor * vS = ggml_view_2d(c.ctx, S, 17, 4, S->nb[1], 0);
        CHECK(!tsr_build_supports(env, ggml_cpy(c.ctx, vS, vA), &why));
        CHECK(!tsr_build_supports(env, ggml_add_inplace(c.ctx, vA, vS), &why));
        CHECK(!tsr_build_supports(env, ggml_scale_inplace(c.ctx, vA, 2.0f), &why));
        CHECK(!tsr_build_supports(env, ggml_tanh_inplace(c.ctx, vA), &why));
        ggml_tensor * vA1 = ggml_view_2d(c.ctx, A, 17, 1, A->nb[1], 0);              // one row of 68 bytes
        CHECK(tsr_build_supports(env, ggml_scale(c.ctx, vA1, 2.0f), &why));        // a view read, a new result
        CHECK(!tsr_build_supports(env, ggml_scale_inplace(c.ctx, vA1, 2.0f), &why));
        // whole-line rows of a view: [16 x 4] of [32 x 4]
        ggml_tensor * wA = ggml_view_2d(c.ctx, A, 16, 4, A->nb[1], 0);
        ggml_tensor * wS = ggml_view_2d(c.ctx, S, 16, 4, S->nb[1], 0);
        CHECK(tsr_build_supports(env, ggml_cpy(c.ctx, wS, wA), &why) && tsr_build_supports(env, ggml_add_inplace(c.ctx, wA, wS), &why));
        // a single row of a tensor of its own may end inside a line (ggml-alloc pads it)
        CHECK(tsr_build_supports(env, ggml_scale(c.ctx, c.f32(17, 1, 0x2000, "r"), 2.0f), &why));
    }
    {
        // KV views the builder cannot encode (SW-41: supports_op refuses them too): K / V starting at
        // cell 16, K / V with other strides, a SET_ROWS into a view of the cache at cell 16 or of every
        // other cell
        gctx c;
        const int64_t D = 64, nkvh = 2, E = D * nkvh, cells = 256, n_kv = 128;
        ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
        ggml_set_name(ck, "cache_k_l0");
        ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
        ggml_set_name(cv, "cache_v_l0");
        const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, D), es = ggml_row_size(GGML_TYPE_Q8_0, E);
        auto fa_of = [&](size_t off, bool swap, int64_t T) {
            ggml_tensor * q = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, 2 * nkvh, T);
            ggml_tensor * k = swap ? ggml_view_4d(c.ctx, ck, D, nkvh, n_kv, 1, es, rs, es * cells, off)
                                   : ggml_view_4d(c.ctx, ck, D, nkvh, n_kv, 1, rs, es, es * cells, off);
            ggml_tensor * v = ggml_view_4d(c.ctx, cv, D, nkvh, n_kv, 1, rs, es, es * cells, off);
            ggml_tensor * m = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, n_kv, T);
            return ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, k, 0, 2, 1, 3),
                                       ggml_permute(c.ctx, v, 0, 2, 1, 3), m, 0.125f, 0.0f, 0.0f);
        };
        CHECK(tsr_build_supports(env, fa_of(0, false, 1), &why));
        CHECK(!tsr_build_supports(env, fa_of(16 * es, false, 1), &why));
        CHECK(!tsr_build_supports(env, fa_of(0, true, 1), &why));
        ggml_tensor * src = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, E, 4);
        ggml_tensor * idx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, 4);
        CHECK(tsr_build_supports(env, ggml_set_rows(c.ctx, ck, src, idx), &why));
        CHECK(!tsr_build_supports(env, ggml_set_rows(c.ctx, ggml_view_2d(c.ctx, ck, E, 64, es, 16 * es), src, idx), &why));
        CHECK(!tsr_build_supports(env, ggml_set_rows(c.ctx, ggml_view_2d(c.ctx, ck, E, 64, 2 * es, 0), src, idx), &why));   // every other cell
        // the preload area (SW-43): a FLASH_ATTN of T tokens needs ceil((32 + 16 T) / 64) lines of MSUM
        // and ceil(8 T / 64) of FA_NEW indices in one list: T = 680 fits (171 + 85 = 256), T = 681 not
        ggml_tensor * ck2 = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, 1024, 1);
        ggml_set_name(ck2, "cache_k_l1");
        ggml_tensor * cv2 = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, 1024, 1);
        ggml_set_name(cv2, "cache_v_l1");
        for (int64_t T : { 680, 681, 1022 }) {
            ggml_tensor * q = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, 2 * nkvh, T);
            ggml_tensor * k = ggml_view_4d(c.ctx, ck2, D, nkvh, 1024, 1, rs, es, es * 1024, 0);
            ggml_tensor * v = ggml_view_4d(c.ctx, cv2, D, nkvh, 1024, 1, rs, es, es * 1024, 0);
            ggml_tensor * m = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, 1024, T);
            ggml_tensor * fa = ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, k, 0, 2, 1, 3),
                                                   ggml_permute(c.ctx, v, 0, 2, 1, 3), m, 0.125f, 0.0f, 0.0f);
            const bool got = tsr_build_supports(env, fa, &why);
            if (got != (T <= 680)) {
                fprintf(stderr, "  FLASH_ATTN T=%lld: supports_op %d (%s)\n", (long long) T, (int) got, why.c_str());
            }
            CHECK(got == (T <= 680));
        }
    }
}

// The operands and flags of llama.cpp b13085 that the records do not carry are refused (docs/llama-pin.md): each
// case is first built in the accepted form, so the refusal names its own cause.
static void test_supports_refusals() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    // `why` is cleared before every call: a path that returns false without a reason must not show the last one
    const auto supported = [&](const tsr_build_env & e, const ggml_tensor * t) {
        why.clear();
        return tsr_build_supports(e, t, &why);
    };
    const auto refused = [&](const ggml_tensor * t, const char * what) {
        const bool ok = supported(env, t);
        if (ok || why.find(what) == std::string::npos) {
            fprintf(stderr, "refusal '%s': supported %d, reason '%s'\n", what, (int) ok, why.c_str());
            g_fail++;
        }
    };
    {
        // FLASH_ATTN_EXT: kv_rows (src[5]), bias (src[6]) and its indices (src[7])
        const int64_t D = 128, nkv = 2, G = 2, cells = 256, T = 1, E = D * nkv;
        const auto make = [&](gctx & c, ggml_tensor ** kv_rows) {
            ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
            ggml_set_name(ck, "cache_k_l0");
            ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
            ggml_set_name(cv, "cache_v_l0");
            ggml_tensor * q = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, G * nkv, T);
            const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, D), es = ggml_row_size(GGML_TYPE_Q8_0, E);
            ggml_tensor * k = ggml_view_4d(c.ctx, ck, D, nkv, cells, 1, rs, es, es * cells, 0);
            ggml_tensor * v = ggml_view_4d(c.ctx, cv, D, nkv, cells, 1, rs, es, es * cells, 0);
            ggml_tensor * m = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, cells, T);
            ggml_tensor * rows = kv_rows != nullptr ? ggml_new_tensor_2d(c.ctx, GGML_TYPE_I32, cells, 1) : nullptr;
            if (kv_rows != nullptr) *kv_rows = rows;
            return ggml_flash_attn_ext_rows(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, k, 0, 2, 1, 3),
                                            ggml_permute(c.ctx, v, 0, 2, 1, 3), m, rows, 0.125f, 0.0f, 0.0f);
        };
        {
            gctx c;
            CHECK(supported(env, make(c, nullptr)));                       // the accepted form
        }
        {
            gctx c;
            ggml_tensor * rows = nullptr;
            ggml_tensor * fa = make(c, &rows);
            CHECK(fa->src[5] == rows);
            refused(fa, "kv_rows");
        }
        for (int which : { 6, 7 }) {                                                        // set directly: the validator needs a DSA bias layout
            gctx c;
            ggml_tensor * fa = make(c, nullptr);
            fa->src[which] = ggml_new_tensor_2d(c.ctx, which == 6 ? GGML_TYPE_F32 : GGML_TYPE_I32, 16, 16);
            refused(fa, "bias");
        }
    }
    {
        // GATED_DELTA_NET: the replay form (ggml_gated_delta_net_ext with pending rows: src[6..9], op param 1)
        const int64_t S = 128, hk = 16, hv = 16, T = 1, n_pend = 2;
        gctx c;
        ggml_tensor * q = c.f32(S, hk, 0x100000, "q", T), * k = c.f32(S, hk, 0x200000, "k", T);
        ggml_tensor * v = c.f32(S, hv, 0x300000, "v", T);
        ggml_tensor * g = c.f32(1, hv, 0x400000, "g", T), * b = c.f32(1, hv, 0x410000, "beta", T);
        ggml_tensor * st = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, S, S, hv, 1);
        st->data = fake_at(0x1000000);
        ggml_tensor * plain = ggml_gated_delta_net_ext(c.ctx, q, k, v, g, b, st, nullptr, nullptr, nullptr, nullptr, false);
        plain->data = fake_at(0x8000000);
        CHECK(plain->src[6] == nullptr && ((const int32_t *) plain->op_params)[1] == 0);
        CHECK(supported(env, plain));                                       // the accepted form
        ggml_tensor * pk = c.f32(S, hk, 0x500000, "pend_k", n_pend), * pv = c.f32(S, hv, 0x600000, "pend_v", n_pend);
        ggml_tensor * pgb = c.f32(1, hv, 0x700000, "pend_gb", 2 * n_pend);
        ggml_tensor * nrep = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 1);
        nrep->data = fake_at(0x800000);
        for (bool keep : { false, true }) {
            ggml_tensor * rep = ggml_gated_delta_net_ext(c.ctx, q, k, v, g, b, st, pk, pv, pgb, nrep, keep);
            rep->data = fake_at(0x8000000);
            CHECK(rep->src[6] == pk && rep->src[9] == nrep && ((const int32_t *) rep->op_params)[1] == (int32_t) n_pend);
            CHECK(supported(env, rep));                                     // the replay form is two records of the kind (SW-112)
        }
        // half of the form (each part alone, or the pending count alone, op param 1) is refused
        for (int which = 6; which <= 9; ++which) {
            ggml_tensor * one = ggml_gated_delta_net_ext(c.ctx, q, k, v, g, b, st, nullptr, nullptr, nullptr, nullptr, false);
            one->data = fake_at(0x8000000);
            one->src[which] = nrep;
            refused(one, "replay");
        }
        ggml_tensor * cnt = ggml_gated_delta_net_ext(c.ctx, q, k, v, g, b, st, nullptr, nullptr, nullptr, nullptr, false);
        cnt->data = fake_at(0x8000000);
        const int32_t one = 1;
        memcpy((char *) cnt->op_params + 4, &one, 4);
        refused(cnt, "replay");
    }
    {
        // MUL_MAT_ID: a scale for the weights (src[3]: scalar, per expert, per channel and expert) and for x (src[4])
        const int64_t K = 64, N = 64, NE = 8, NU = 2;
        gctx c;
        ggml_tensor * W = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, K, N, NE);
        W->data = fake_at(0x1000000);
        ggml_tensor * x = c.f32(K, NU, 0x100000, "x");
        ggml_tensor * ids = ggml_new_tensor_2d(c.ctx, GGML_TYPE_I32, NU, 1);
        ids->data = fake_at(0x200000);
        ggml_tensor * ok = ggml_mul_mat_id(c.ctx, W, x, ids);
        ok->data = fake_at(0x300000);
        CHECK(supported(env, ok));                                           // the accepted form
        // the scale of the weights: F32 [n_expert] is the table the record reads; the probe of llama.cpp's loader passes it
        // unallocated, so the probe takes its shape alone. A scalar and [n_out, n_expert] are refused, so are a scale of other
        // length and a scale in a type ggml allows but the table is not (here F32 only: ggml asserts it)
        ggml_tensor * sc1 = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 1);
        ggml_tensor * sce = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, NE);
        ggml_tensor * scc = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, N, NE);
        CHECK(sce->buffer == nullptr && sce->data == nullptr);
        for (ggml_tensor * s : { sc1, sce, scc }) {
            ggml_tensor * t = ggml_mul_mat_id_ext(c.ctx, W, x, ids, s, nullptr);
            t->data = fake_at(0x300000);
            CHECK(t->src[3] == s && t->src[4] == nullptr);
            if (s == sce) {
                CHECK(supported(env, t));
            } else {
                refused(t, s == sc1 ? "a per-tensor scalar scale" : "per output channel");
            }
        }
        {
            // build mode: the record's SCALE word is the handle of the table where the device addresses it; a table the device
            // cannot address (no data) or of another length stops the lowering
            ggml_tensor * t = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t->data = fake_at(0x300000);
            const tsr_moe_w mw = { TSR_FMT_Q8_0, 0x1000u, 0x10u, (uint32_t) NE };
            tsr_rec r;
            std::string why2;
            CHECK(!tsr_lower_mul_mat_id(env, false, t, nullptr, &mw, &r, &why2) && why2.find("weight scale") != std::string::npos);
            sce->data = fake_at(0x500000);
            why2.clear();
            CHECK(tsr_lower_mul_mat_id(env, false, t, nullptr, &mw, &r, &why2));
            CHECK(r.kind == tsr::opl::K_MUL_MAT_ID && r.args[tsr::opl::mmid::SCALE] == tsr_dram_handle(1, 0x500000));
            const tsr_moe_scale chain;
            CHECK(!tsr_lower_mul_mat_id(env, false, t, &chain, &mw, &r, &why2));      // the operand and a chain together
            sce->data = nullptr;
            ggml_tensor * sc_n = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, NE + 1);
            ggml_tensor * t2 = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t2->src[3] = sc_n;
            t2->data = fake_at(0x300000);
            refused(t2, "elements for");
            ggml_tensor * h16 = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F16, NE);
            ggml_tensor * t3 = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t3->src[3] = h16;
            t3->data = fake_at(0x300000);
            refused(t3, "not F32");
            // elements 8 bytes apart (a permuted view, llama.cpp's test_mul_mat_id with a scale view), a view at 4 bytes
            ggml_tensor * big = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 2, NE);
            ggml_tensor * strided = ggml_view_1d(c.ctx, big, NE, 0);
            strided->nb[0] = 2 * sizeof(float);
            ggml_tensor * t4 = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t4->src[3] = strided;
            t4->data = fake_at(0x300000);
            refused(t4, "contiguous");
            ggml_tensor * off4 = ggml_view_1d(c.ctx, big, NE, sizeof(float));
            ggml_tensor * t5 = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t5->src[3] = off4;
            t5->data = fake_at(0x300000);
            refused(t5, "64-byte offset");
            ggml_tensor * off0 = ggml_view_1d(c.ctx, big, NE, 0);
            ggml_tensor * t6 = ggml_mul_mat_id_ext(c.ctx, W, x, ids, sce, nullptr);
            t6->src[3] = off0;
            t6->data = fake_at(0x300000);
            CHECK(supported(env, t6));
        }
        // the precision request for x: Q8 is what the device does, F32 is not met
        ggml_tensor * pq = ggml_mul_mat_id(c.ctx, W, x, ids);
        pq->data = fake_at(0x300000);
        CHECK(ggml_prec_set_src(pq, GGML_PREC_Q8, 1) && supported(env, pq));
        ggml_tensor * pf = ggml_mul_mat_id(c.ctx, W, x, ids);
        pf->data = fake_at(0x300000);
        CHECK(ggml_prec_set_src(pf, GGML_PREC_F32, 1));
        refused(pf, "precision above Q8");
        ggml_tensor * sb = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 1);
        ggml_tensor * tb = ggml_mul_mat_id_ext(c.ctx, W, x, ids, nullptr, sb);
        tb->data = fake_at(0x300000);
        CHECK(tb->src[4] == sb);
        refused(tb, "scale for x");
    }
    {
        // MUL_MAT_ID fold (SW-136): the MUL by the router's weights, the views of its rows and the ADD chain of build_moe_ffn
        const int64_t K = 64, N = 64, NE = 8, NU = 3;
        auto build = [&](gctx & c, int order, bool extra_reader, ggml_tensor ** mm_out, ggml_tensor ** last_out, ggml_tensor ** w_out) {
            ggml_tensor * W = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, K, N, NE);
            W->data = fake_at(0x1000000);
            ggml_tensor * x = c.f32(K, NU, 0x100000, "x");
            ggml_tensor * ids = ggml_new_tensor_2d(c.ctx, GGML_TYPE_I32, NU, 1);
            ids->data = fake_at(0x200000);
            ggml_tensor * wts = c.f32(1, NU, 0x500000, "weights");
            ggml_tensor * mm = ggml_mul_mat_id(c.ctx, W, x, ids);
            mm->data = fake_at(0x300000);
            // order 3: the weights reach the MUL through a view of the router's result, which Tesseract Pivot puts between the MUL_MAT_ID and the MUL (PV-23)
            ggml_tensor * ex = ggml_mul(c.ctx, mm, order == 3 ? ggml_view_2d(c.ctx, wts, 1, NU, wts->nb[1], 0) : wts);
            ex->data = fake_at(0x310000);
            ggml_cgraph * cg = ggml_new_graph(c.ctx);
            ggml_build_forward_expand(cg, ex);
            ggml_tensor * v[NU];
            for (int i = 0; i < NU; ++i) {
                v[i] = ggml_view_2d(c.ctx, ex, N, 1, ex->nb[2], i * ex->nb[1]);
                ggml_build_forward_expand(cg, v[i]);
            }
            ggml_tensor * acc;
            if (order == 2) ggml_build_forward_expand(cg, ggml_scale(c.ctx, x, 2.0f));   // a node of its own between the views and the adds
            if (order == 0 || order == 2 || order == 3) {      // ((v0 + v1) + v2): the slot order
                acc = ggml_add(c.ctx, v[0], v[1]);
                ggml_build_forward_expand(cg, acc);
                acc = ggml_add(c.ctx, acc, v[2]);
            } else {                                           // ((v0 + v2) + v1): not the slot order
                acc = ggml_add(c.ctx, v[0], v[2]);
                ggml_build_forward_expand(cg, acc);
                acc = ggml_add(c.ctx, acc, v[1]);
            }
            acc->data = fake_at(0x600000);
            ggml_build_forward_expand(cg, acc);
            if (extra_reader) ggml_build_forward_expand(cg, ggml_scale(c.ctx, ex, 2.0f));
            *mm_out = mm;
            *last_out = acc;
            *w_out = wts;
            return cg;
        };
        {
            gctx c;
            ggml_tensor *mm, *last, *w;
            ggml_cgraph * cg = build(c, 0, false, &mm, &last, &w);
            const int im = node_index(cg, mm);
            tsr_moe_fold fo;
            CHECK(tsr_moe_fold_match(cg, im, &fo) && fo.mmid == im && fo.adds.size() == (size_t) NU - 1 && fo.weights == w);
            CHECK(fo.mul >= 0 && ggml_graph_node(cg, fo.mul)->op == GGML_OP_MUL && ggml_graph_node(cg, fo.adds.back()) == last);
            const tsr_moe_w mw = { TSR_FMT_Q8_0, 0x1000u, 0x10u, (uint32_t) NE };
            tsr_rec r;
            std::string why2;
            CHECK(tsr_lower_mul_mat_id(env, false, mm, nullptr, &mw, &r, &why2, &fo, cg));
            CHECK(r.kind == tsr::opl::K_MUL_MAT_ID && r.args[tsr::opl::mmid::FLAGS] == tsr::opl::mmid::FLAG_FOLD &&
                  r.args[tsr::opl::mmid::DST] == tsr_dram_handle(1, 0x600000) && r.args[tsr::opl::mmid::DST_STRIDE] == tsr_dram_handle(1, 0x500000) &&
                  r.args[tsr::opl::mmid::T] == 1u && r.args[tsr::opl::mmid::N_USED] == (uint32_t) NU);
            CHECK(tsr_lower_mul_mat_id(env, false, mm, nullptr, &mw, &r, &why2) && r.args[tsr::opl::mmid::FLAGS] == 0u);   // the plain record
        }
        {
            gctx c;                                            // the adds in another order than the slots': no group
            ggml_tensor *mm, *last, *w;
            ggml_cgraph * cg = build(c, 1, false, &mm, &last, &w);
            tsr_moe_fold fo;
            CHECK(!tsr_moe_fold_match(cg, node_index(cg, mm), &fo));
        }
        {
            gctx c;                                            // another node between the MUL_MAT_ID and the sum: no group (the sum would overwrite what it reads)
            ggml_tensor *mm, *last, *w;
            ggml_cgraph * cg = build(c, 2, false, &mm, &last, &w);
            tsr_moe_fold fo;
            CHECK(!tsr_moe_fold_match(cg, node_index(cg, mm), &fo));
        }
        {
            gctx c;                                            // a view node between the MUL_MAT_ID and the MUL does no work: the group stays
            ggml_tensor *mm, *last, *w;
            ggml_cgraph * cg = build(c, 3, false, &mm, &last, &w);
            const int im = node_index(cg, mm);
            CHECK(ggml_graph_node(cg, im + 1)->op == GGML_OP_VIEW && ggml_graph_node(cg, im + 2)->op == GGML_OP_MUL);
            tsr_moe_fold fo;
            CHECK(tsr_moe_fold_match(cg, im, &fo) && fo.mmid == im && fo.mul == im + 2 && fo.adds.size() == (size_t) NU - 1 && ggml_graph_node(cg, fo.adds.back()) == last);
        }
        {
            gctx c;                                            // the MUL's result has another reader: no group
            ggml_tensor *mm, *last, *w;
            ggml_cgraph * cg = build(c, 0, true, &mm, &last, &w);
            tsr_moe_fold fo;
            CHECK(!tsr_moe_fold_match(cg, node_index(cg, mm), &fo));
        }
    }
    {
        // ROPE: op param 3 (ggml_rope_set_truncate(false)) only changes the YaRN correction dims, which ext_factor = 0 never
        // reads, so it stays on the device; with a YaRN factor the node is refused whatever the flag says
        const int64_t hd = 128, nh = 4, T = 1;
        for (bool truncate : { true, false }) {
            gctx c;
            ggml_tensor * x = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, hd, nh, T);
            ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, T);
            ggml_tensor * plain = ggml_rope_ext(c.ctx, x, pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 4096, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_rope_set_truncate(plain, truncate);
            CHECK(((const int32_t *) plain->op_params)[3] == (truncate ? 0 : 1));
            CHECK(supported(env, plain));
            ggml_tensor * yarn = ggml_rope_ext(c.ctx, x, pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 4096, 1e6f, 1.0f, 0.5f, 1.0f, 32.0f, 1.0f);
            ggml_rope_set_truncate(yarn, truncate);
            refused(yarn, "YaRN");
        }
    }
    {
        // the types that need a scale operand (NVFP4, F8_E4M3) are not loadable as device weights; the others keep their answer
        CHECK(ggml_needs_scale(GGML_TYPE_NVFP4) && ggml_needs_scale(GGML_TYPE_F8_E4M3));
        CHECK(!tsr_type_loadable(GGML_TYPE_NVFP4) && !tsr_type_loadable(GGML_TYPE_F8_E4M3));
        for (enum ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q6_K }) {
            CHECK(tsr_type_loadable(t));
        }
    }
    {
        // the replay buffers of the recurrent cache end in k / v like a KV cache but are not one
        CHECK(tsr_kv_parse_name("cache_k_l3", nullptr, nullptr) && tsr_kv_parse_name("cache_v_l12", nullptr, nullptr));
        CHECK(tsr_kv_parse_name("cache_idx_k_l3", nullptr, nullptr));
        CHECK(!tsr_kv_parse_name("cache_spk_l3", nullptr, nullptr) && !tsr_kv_parse_name("cache_spv_l3", nullptr, nullptr));
        CHECK(!tsr_kv_parse_name("cache_spgb_l3", nullptr, nullptr) && !tsr_kv_parse_name("cache_r_l3", nullptr, nullptr));
    }
    {
        // SSM_CONV whose conv state is a view of the cache (b13085's build_rs reads it in place): the cache must be in a
        // Tesseract buffer. The group is built as llama.cpp does: reshape(view(reshape(cache))) -> CONCAT -> SSM_CONV
        const int64_t C = 6144, dc = 4, T = 1;
        for (bool in_device : { true, false }) {
            gctx c;
            ggml_tensor * cache = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, (dc - 1) * C, 4);
            cache->data = fake_at(0x700000);
            ggml_set_name(cache, "cache_r_l0");
            ggml_tensor * states = ggml_reshape_2d(c.ctx, cache, (dc - 1) * C, cache->ne[1]);
            ggml_tensor * out = ggml_view_2d(c.ctx, states, (dc - 1) * C, 1, states->nb[1], 1 * states->nb[1]);
            ggml_tensor * state = ggml_reshape_3d(c.ctx, out, dc - 1, C, 1);
            ggml_tensor * x = c.f32(C, T, 0x200000, "qkv");
            ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
            cat->data = fake_at(0x300000);
            ggml_tensor * w = c.f32(dc, C, 0x400000, "taps");
            ggml_tensor * conv = ggml_ssm_conv(c.ctx, cat, w);
            conv->data = fake_at(0x500000);
            tsr_build_env e = env;
            e.on_device = [in_device](const ggml_tensor * t) { return in_device || strncmp(t->name, "cache_", 6) != 0; };
            cache->buffer = (decltype(cache->buffer)) (uintptr_t) 0x1000;    // allocated; the hook decides where
            const bool ok = supported(e, conv);
            if (ok != in_device) {
                fprintf(stderr, "SSM_CONV on a cache %s a Tesseract buffer: supported %d (%s)\n", in_device ? "in" : "not in", (int) ok, why.c_str());
                g_fail++;
            }
            cache->buffer = nullptr;                                         // not allocated yet: judged later, accepted
            CHECK(supported(e, conv));
        }
        // the CONCAT alone (llama.cpp's own test-backend-ops cases, no SSM_CONV after it): the conv window only on a
        // recurrent state cache, any other leaf takes the generic CONCAT, which refuses rows of 12 bytes
        for (const char * name : { "cache_r_l0", "a" }) {
            gctx c;
            ggml_tensor * state = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, dc - 1, C, 1);
            state->data = fake_at(0x700000);
            ggml_set_name(state, name);
            ggml_tensor * x = c.f32(C, T, 0x200000, "qkv");
            ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
            cat->data = fake_at(0x300000);
            const bool want = strcmp(name, "a") != 0;
            if (supported(env, cat) != want) {
                fprintf(stderr, "CONCAT of a '%s' leaf and tokens: supported %d (%s)\n", name, (int) !want, why.c_str());
                g_fail++;
            }
        }
    }
}


// Gated DeltaNet (SW §7.10): SOFTPLUS / SIGMOID on gate vectors (flat rows), GATED_DELTA_NET at the 2B and 27B shapes,
// the SSM_CONV group (the CONCAT fills a window, the SSM_CONV record reads it, the state CPY is absorbed) and the
// regrouped CPY of the new state into a cache cell.
static void test_gdn_lowering() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    tsr_rec r;
    {
        // gate vectors [1, H_v]: one flat row of H_v values, also below one line
        gctx c;
        for (int64_t hv : { 4, 16, 48 }) {
            ggml_tensor * a = c.f32(1, hv, 0x0, "alpha");
            ggml_tensor * sp = ggml_softplus(c.ctx, a);
            sp->data = fake_at(0x1000);
            CHECK(tsr_lower_m7(env, false, sp, nullptr, &r, &why));
            CHECK(r.kind == opl::K_SOFTPLUS && r.args[opl::softplus::N] == (uint32_t) hv && r.args[opl::softplus::ROWS] == 1u);
            ggml_tensor * sg = ggml_sigmoid(c.ctx, a);
            sg->data = fake_at(0x2000);
            CHECK(tsr_lower_m7(env, false, sg, nullptr, &r, &why));
            CHECK(r.kind == opl::K_UNARY && r.args[opl::unary::FUNC] == opl::unary::SIGMOID);
        }
        // several tokens of [64, 5] rows keep their rows
        ggml_tensor * x = c.f32(64, 5, 0x3000, "x");
        ggml_tensor * sp = ggml_softplus(c.ctx, x);
        sp->data = fake_at(0x4000);
        CHECK(tsr_lower_m7(env, false, sp, nullptr, &r, &why));
        CHECK(r.args[opl::softplus::N] == 64u && r.args[opl::softplus::ROWS] == 5u);
    }
    {
        // GATED_DELTA_NET: 2B (S_v 128, 16 / 16 heads) and 27B (16 key, 48 value heads), decode and a prefill ubatch
        for (int64_t T : { 1, 7 }) {
            for (int64_t hv : { 16, 48 }) {
                gctx c;
                const int64_t S = 128, hk = 16;
                ggml_tensor * q = c.f32(S, hk, 0x100000, "q", T), * k = c.f32(S, hk, 0x200000, "k", T);
                ggml_tensor * v = c.f32(S, hv, 0x300000, "v", T);
                ggml_tensor * g = c.f32(1, hv, 0x400000, "g", T), * b = c.f32(1, hv, 0x410000, "beta", T);
                ggml_tensor * st = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, S, S, hv, 1);
                st->data = fake_at(0x1000000);
                ggml_tensor * n = ggml_gated_delta_net(c.ctx, q, k, v, g, b, st, 1);
                n->data = fake_at(0x8000000);
                CHECK(tsr_lower_m7(env, false, n, nullptr, &r, &why));
                namespace gd = opl::gdn;
                CHECK(r.kind == opl::K_GATED_DELTA_NET && r.args[gd::S_V] == 128u && r.args[gd::H_K] == (uint32_t) hk &&
                      r.args[gd::H_V] == (uint32_t) hv && r.args[gd::N_TOKENS] == (uint32_t) T && r.args[gd::N_SEQS] == 1u);
                CHECK(r.args[gd::Q_HEAD_STRIDE] == 8u && r.args[gd::V_HEAD_STRIDE] == 8u && r.args[gd::G_TOKEN_STRIDE] == (uint32_t) ((hv + 15) / 16));
                // the new state follows the attention rows of the result
                CHECK(r.args[gd::STATE_OUT] == r.args[gd::DST] + (uint32_t) (T * hv * 8));
                CHECK(r.args[gd::STATE_IN] == tsr_dram_handle(1, 0x1000000));
                CHECK(tsr_build_supports(env, n, &why));
            }
        }
        gctx c;
        const int64_t S = 128, hk = 16, hv = 4;
        ggml_tensor * st = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, S, S, hv, 1);
        st->data = fake_at(0x1000000);
        auto build = [&](int64_t T, int64_t K, int64_t gne0) {
            ggml_tensor * q = c.f32(S, hk, 0x100000, "q", T), * k = c.f32(S, hk, 0x200000, "k", T);
            ggml_tensor * v = c.f32(S, hv, 0x300000, "v", T);
            ggml_tensor * g = c.f32(gne0, hv, 0x400000, "g", T), * b = c.f32(1, hv, 0x410000, "beta", T);
            ggml_tensor * n = ggml_gated_delta_net(c.ctx, q, k, v, g, b, st, K);
            n->data = fake_at(0x8000000);
            return n;
        };
        for (int64_t T : { 1, 4 }) {                                       // rollback snapshots (SW-83): K slots
            for (int64_t K : { 2, 4 }) {
                gctx c2;
                const int64_t hv2 = 16, hk2 = 4;
                ggml_tensor * st2 = ggml_new_tensor_4d(c2.ctx, GGML_TYPE_F32, S, S, hv2, 1);
                st2->data = fake_at(0x1000000);
                ggml_tensor * q = c2.f32(S, hk2, 0x100000, "q", T), * k = c2.f32(S, hk2, 0x200000, "k", T);
                ggml_tensor * v = c2.f32(S, hv2, 0x300000, "v", T);
                ggml_tensor * g = c2.f32(1, hv2, 0x400000, "g", T), * b = c2.f32(1, hv2, 0x410000, "beta", T);
                ggml_tensor * n = ggml_gated_delta_net(c2.ctx, q, k, v, g, b, st2, K);
                n->data = fake_at(0x8000000);
                CHECK(tsr_build_supports(env, n, &why));
            }
        }
        CHECK(!tsr_build_supports(env, build(1, 1, S), &why) && why.find("per-row gate") != std::string::npos);   // KDA gate
        CHECK(!tsr_build_supports(env, build(5, 1, 1), &why));            // H_v = 4 rows of 16 bytes between tokens
    }
    {
        // the SSM_CONV group at the 2B shape: CONCAT(state, x^T) -> SSM_CONV -> SILU and the state CPY
        gctx c;
        const int64_t C = 6144, dc = 4;
        for (int64_t T : { 1, 5 }) {
            ggml_tensor * state = c.f32(dc - 1, C, 0x100000, "cache_r_l0");
            ggml_tensor * x = c.f32(C, T, 0x200000, "qkv");
            ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
            cat->data = fake_at(0x300000);
            ggml_tensor * w = c.f32(dc, C, 0x400000, "taps");
            ggml_tensor * conv = ggml_ssm_conv(c.ctx, cat, w);
            conv->data = fake_at(0x500000);
            ggml_tensor * silu = ggml_silu(c.ctx, conv);
            silu->data = fake_at(0x600000);
            ggml_tensor * last = ggml_view_3d(c.ctx, cat, dc - 1, C, 1, cat->nb[1], cat->nb[2], (size_t) (cat->ne[0] - (dc - 1)) * 4);
            ggml_tensor * cache = c.f32((dc - 1) * C, 1, 0x700000, "cache_r_l0");
            ggml_tensor * cpy = ggml_cpy(c.ctx, last, cache);
            ggml_cgraph * g = ggml_new_graph(c.ctx);
            ggml_build_forward_expand(g, cpy);
            ggml_build_forward_expand(g, silu);
            const int ic = node_index(g, cat), is = node_index(g, conv), icp = node_index(g, cpy), isl = node_index(g, silu);
            const tsr_fusion f = tsr_build_fusion(env, g);
            CHECK(f.conv_concat[is] == ic && f.conv_cpy[is] == icp && f.conv_silu[is] == isl);
            CHECK(tsr_build_supports(env, cat, &why) && tsr_build_supports(env, conv, &why) && tsr_build_supports(env, cpy, &why));
            tsr_rec win[2];
            uint32_t nw = 0;
            CHECK(tsr_lower_conv_window(env, false, cat, win, &nw, &why) && nw == 2);
            const uint32_t Lc = (uint32_t) (C / 16), wh = tsr_dram_handle(1, 0x300000);
            namespace cp = opl::cpy;
            CHECK(win[0].kind == opl::K_CPY && win[0].args[cp::DST] == wh && win[0].args[cp::SRC] == tsr_dram_handle(1, 0x100000) &&
                  win[0].args[cp::ROW_LINES] == Lc && win[0].args[cp::ROWS] == (uint32_t) (dc - 1));
            CHECK(win[1].kind == opl::K_CPY && win[1].args[cp::DST] == wh + (uint32_t) (dc - 1) * Lc &&
                  win[1].args[cp::SRC] == tsr_dram_handle(1, 0x200000) && win[1].args[cp::ROWS] == (uint32_t) T);
            CHECK(tsr_lower_conv_group(env, false, conv, silu, cpy, &r, &why));
            namespace sc = opl::sconv;
            CHECK(r.kind == opl::K_SSM_CONV && r.args[sc::STATE_IN] == wh && r.args[sc::X] == wh + (uint32_t) (dc - 1) * Lc &&
                  r.args[sc::X_TOKEN_STRIDE] == Lc && r.args[sc::STATE_OUT] == tsr_dram_handle(1, 0x700000) &&
                  r.args[sc::DST] == tsr_dram_handle(1, 0x600000) && r.args[sc::FLAGS] == sc::FLAG_SILU &&
                  r.args[sc::N_CH] == (uint32_t) C && r.args[sc::D_CONV] == (uint32_t) dc && r.args[sc::N_TOKENS] == (uint32_t) T);
        }
    }
    {
        // the L2 norm of q (a [128, 16, T] view into the convolution output, token stride of the whole channel row):
        // one record per token, in time linear in T (a copy of the record list inside the loop doubled it per token)
        gctx c;
        const int64_t S = 128, H = 16, C = 6144;
        for (int64_t T : { 2, 26, 64 }) {
            ggml_tensor * conv = c.f32(C, T, 0x100000, "conv_out");
            ggml_tensor * q = ggml_view_3d(c.ctx, conv, S, H, T, S * 4, conv->nb[1], 0);
            ggml_tensor * n = ggml_rms_norm(c.ctx, q, 1e-6f);
            n->data = fake_at(0x4000000);
            CHECK(tsr_lower_m7(env, false, n, nullptr, &r, &why));
            CHECK(r.kind == opl::K_RMS_NORM && r.args[opl::rms::ROWS] == (uint32_t) H && r.more.size() == (size_t) (T - 1));
            if (T > 2) {
                CHECK(r.more.back().args[opl::rms::SRC] == r.args[opl::rms::SRC] + (uint32_t) ((T - 1) * (C / 16)) &&
                      r.more.back().more.empty());
            }
        }
    }
    {
        // IMROPE (Qwen3.5 / 3.8 text positions [p, p, p, 0]) runs as NEOX, but only on llama.cpp's own position input
        gctx c;
        const int64_t D = 256, H = 8, T = 3;
        int sections[GGML_MROPE_SECTIONS] = { 11, 11, 10, 0 };
        ggml_tensor * x = c.f32(D, H, 0x100000, "x", T);
        for (const char * nm : { "inp_pos", "Tesseract0#inp_pos#0", "positions" }) {
            ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 4 * T);
            pos->data = fake_at(0x200000);
            ggml_set_name(pos, nm);
            ggml_tensor * rp = ggml_rope_multi(c.ctx, x, pos, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE, 4096, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            rp->data = fake_at(0x300000);
            const bool ok = tsr_build_supports(env, rp, &why);
            CHECK(ok == (strcmp(nm, "positions") != 0));
            if (ok) {
                CHECK(tsr_lower_m7(env, false, rp, nullptr, &r, &why) && r.kind == opl::K_ROPE &&
                      (r.args[opl::rope::MODE] & opl::rope::MODE_NEOX) != 0);
            }
        }
    }
    {
        // the new state into its cache cell: the GATED_DELTA_NET result's state rows (a view of 128 x 128 x 48), one run
        gctx c;
        const int64_t S = 128, hv = 48;
        ggml_tensor * res = c.f32(S * hv, S + 1, 0x1000000, "gdn_out");
        ggml_tensor * ns = ggml_view_3d(c.ctx, res, S, S, hv, S * 4, S * S * 4, (size_t) res->nb[1]);
        ggml_tensor * cache = c.f32(S * S * hv, 1, 0x4000000, "cache_s_l0");
        ggml_tensor * cpy = ggml_cpy(c.ctx, ns, ggml_view_1d(c.ctx, cache, S * S * hv, 0));
        CHECK(tsr_lower_m7(env, false, cpy, nullptr, &r, &why));
        CHECK(r.kind == opl::K_CPY && r.args[opl::cpy::ROW_LINES] == 8u && r.args[opl::cpy::ROWS] == (uint32_t) (S * hv));
    }
}


// Host groundwork of qwen4exp (SW-118, SW-119, SW-120): REPEAT [n, 1, T] -> [n, hc, T], FLASH_ATTN_EXT with n_kv_max, and the PLE
// convolution (4 taps at dilation 3 over a history of 9 columns) as one SSM_CONV record of d_conv 10.
static void test_qwen4_host() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    const auto supported = [&](const tsr_build_env & e, const ggml_tensor * t) {
        why.clear();
        return tsr_build_supports(e, t, &why);
    };
    namespace cp = opl::cpy;
    {
        // REPEAT: the combines of the hyper-connection layers. Record s writes stream s of every token
        const int64_t n = 2048, hc = 4;
        for (int64_t T : { 1, 7 }) {
            gctx c;
            ggml_tensor * b = c.f32(n, T, 0x100000, "block_out");
            ggml_tensor * b3 = ggml_reshape_3d(c.ctx, b, n, 1, T);
            ggml_tensor * rp = ggml_repeat_4d(c.ctx, b3, n, hc, T, 1);
            rp->data = fake_at(0x4000000);
            CHECK(supported(env, rp));
            tsr_rec r;
            CHECK(tsr_lower_m7(env, false, rp, nullptr, &r, &why));
            CHECK(r.kind == opl::K_CPY && r.more.size() == (size_t) (hc - 1));
            const uint32_t L = (uint32_t) (n / 16);
            for (int64_t s = 0; s < hc; ++s) {
                const tsr_rec & q = s == 0 ? r : r.more[(size_t) s - 1];
                CHECK(q.kind == opl::K_CPY && q.args[cp::DST] == tsr_dram_handle(1, 0x4000000) + (uint32_t) s * L &&
                      q.args[cp::DST_STRIDE] == (uint32_t) hc * L && q.args[cp::SRC] == tsr_dram_handle(1, 0x100000) &&
                      q.args[cp::SRC_STRIDE] == L && q.args[cp::ROW_LINES] == L && q.args[cp::ROWS] == (uint32_t) T);
            }
        }
        {   // a source whose token rows are two rows apart (a strided view): the record's source stride is the view's
            gctx c;
            const int64_t T = 5;
            ggml_tensor * b = c.f32(n, 2 * T, 0x100000, "block_out");
            ggml_tensor * sv = ggml_view_3d(c.ctx, b, n, 1, T, b->nb[1], 2 * b->nb[1], 0);
            ggml_tensor * rp = ggml_repeat_4d(c.ctx, sv, n, hc, T, 1);
            rp->data = fake_at(0x4000000);
            CHECK(supported(env, rp));
            tsr_rec r;
            CHECK(tsr_lower_m7(env, false, rp, nullptr, &r, &why) && r.more.size() == (size_t) (hc - 1));
            const uint32_t L = (uint32_t) (n / 16);
            for (int64_t s = 0; s < hc; ++s) {
                const tsr_rec & q = s == 0 ? r : r.more[(size_t) s - 1];
                CHECK(q.args[cp::SRC] == tsr_dram_handle(1, 0x100000) && q.args[cp::SRC_STRIDE] == 2u * L &&
                      q.args[cp::DST_STRIDE] == (uint32_t) hc * L && q.args[cp::ROWS] == (uint32_t) T);
            }
        }
        // the refusals: a row that is not whole lines, one stream, another type, a view as the result, the wrong shape
        gctx c;
        ggml_tensor * b = c.f32(2040, 3, 0x100000, "block_out");
        ggml_tensor * odd = ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, b, 2040, 1, 3), 2040, hc, 3, 1);
        odd->data = fake_at(0x4000000);
        CHECK(!supported(env, odd) && why.find("REPEAT") != std::string::npos);
        ggml_tensor * b2 = c.f32(n, 3, 0x100000, "block_out");
        ggml_tensor * one = ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, b2, n, 1, 3), n, 1, 3, 1);
        one->data = fake_at(0x4000000);
        CHECK(!supported(env, one));
        ggml_tensor * wide = ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, b2, n, 1, 3), n, 17, 3, 1);
        wide->data = fake_at(0x4000000);
        CHECK(!supported(env, wide));
        ggml_tensor * bf = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, n, 1, 3);
        ggml_tensor * rf = ggml_repeat_4d(c.ctx, bf, n, hc, 3, 1);
        CHECK(!supported(env, rf));
        ggml_tensor * big = ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, b2, n, 1, 3), n, hc, 3, 1);
        big->data = fake_at(0x4000000);
        ggml_tensor * vw = ggml_view_3d(c.ctx, big, n, hc, 3, big->nb[1], big->nb[2], 0);
        vw->op = GGML_OP_REPEAT;                                       // a view as the result of a REPEAT
        vw->src[0] = big->src[0];
        CHECK(!supported(env, vw));
        // the per-expert scale of a MoE layer (ne[0] == 1) is the other shape: not a hyper-connection combine
        ggml_tensor * sc = c.f32(1, 4, 0x200000, "scale");
        ggml_tensor * sc3 = ggml_reshape_3d(c.ctx, sc, 1, 4, 1);
        ggml_tensor * sr = ggml_repeat_4d(c.ctx, sc3, 1, 4, 5, 1);
        sr->data = fake_at(0x4000000);
        CHECK(!supported(env, sr));
    }
    {
        // FLASH_ATTN_EXT with n_kv_max (qwen4exp's QSA attention): accepted, the record is the one without it
        const int64_t D = 128, nkv = 2, G = 2, cells = 256, T = 1, E = D * nkv;
        kv.add("cache_k_l0", TSR_KV_K, (uint32_t) E, (uint32_t) cells, 0x40000000);
        kv.add("cache_v_l0", TSR_KV_V, (uint32_t) E, (uint32_t) cells, 0x40100000);
        for (int32_t nmax : { 0, 64 }) {
            gctx c;
            ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
            ggml_set_name(ck, "cache_k_l0");
            ck->data = fake_at(0x1000000);
            ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, cells, 1);
            ggml_set_name(cv, "cache_v_l0");
            cv->data = fake_at(0x1100000);
            ggml_tensor * q = c.f32(D, G * nkv, 0x600000, "q", T);
            const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, D), es = ggml_row_size(GGML_TYPE_Q8_0, E);
            ggml_tensor * k = ggml_view_4d(c.ctx, ck, D, nkv, cells, 1, rs, es, es * cells, 0);
            ggml_tensor * v = ggml_view_4d(c.ctx, cv, D, nkv, cells, 1, rs, es, es * cells, 0);
            ggml_tensor * m = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, cells, T);
            ggml_set_name(m, "kq_mask_qsa-3");
            m->data = fake_at(0x700000);
            ggml_tensor * fa = ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, k, 0, 2, 1, 3),
                                                   ggml_permute(c.ctx, v, 0, 2, 1, 3), m, 0.125f, 0.0f, 0.0f);
            fa->data = fake_at(0x800000);
            if (nmax != 0) {
                ggml_flash_attn_ext_set_n_kv_max(fa, nmax);
                CHECK(((const int32_t *) fa->op_params)[4] == nmax);
            }
            tsr_rec r;
            CHECK(supported(env, fa));
            const bool low_ok = tsr_lower_m7(env, false, fa, nullptr, &r, &why);
            if (!low_ok) fprintf(stderr, "FLASH_ATTN lowering: %s\n", why.c_str());
            CHECK(low_ok && r.kind == opl::K_FLASH_ATTN);
            CHECK(r.args[opl::fa::N_KV] == (uint32_t) cells && r.args[opl::fa::D] == (uint32_t) D);
        }
    }
    // the PLE convolution of build_ple (qwen4exp.cpp), with its tail and the state store of build_conv_state_store
    namespace sc = opl::sconv;
    const int64_t C = 8192, hist = 9, K = 4, dil = 3;
    struct ple_graph {
        gctx c;
        ggml_tensor * state, * x, * cat, * pad, * im, * x4, * w, * mm, * perm, * cont, * res, * silu, * last, * cpy, * cache;
        ggml_cgraph * g;
        int64_t T;
    };
    const auto build = [&](ple_graph & p, int64_t T, ggml_type wt, int32_t d0, int64_t hist_cols, uint64_t silu_at, bool with_silu) {
        p.T = T;
        p.state = p.c.f32(hist_cols, C, 0x100000, "cache_ple_r_l1");
        p.x = p.c.f32(C, T, 0x2000000, "ple_x");
        p.cat = ggml_concat(p.c.ctx, p.state, ggml_transpose(p.c.ctx, p.x), 0);
        p.cat->data = fake_at(0x4000000);
        p.pad = ggml_reshape_3d(p.c.ctx, p.cat, p.cat->ne[0], 1, C);
        ggml_tensor * kshape = ggml_new_tensor_2d(p.c.ctx, GGML_TYPE_F32, K, 1);
        p.im = ggml_im2col(p.c.ctx, kshape, p.pad, 1, 0, 0, 0, d0, 0, false, GGML_TYPE_F32);
        p.im->data = fake_at(0x6000000);
        p.x4 = ggml_reshape_4d(p.c.ctx, p.im, K, T, C, 1);
        p.w = ggml_new_tensor_3d(p.c.ctx, wt, K, 1, C);
        ggml_set_name(p.w, "blk.1.ple_conv1d.weight");
        p.w->data = fake_at(0x8000000);
        p.mm = ggml_mul_mat(p.c.ctx, p.w, p.x4);
        p.mm->data = fake_at(0xA000000);
        p.perm = ggml_permute(p.c.ctx, p.mm, 2, 1, 0, 3);
        p.cont = ggml_cont(p.c.ctx, p.perm);
        p.cont->data = fake_at(0xC000000);
        ggml_tensor * conv_out = ggml_reshape_3d(p.c.ctx, p.cont, C, T, 1);
        p.silu = with_silu ? ggml_silu(p.c.ctx, conv_out) : nullptr;
        if (p.silu != nullptr) p.silu->data = fake_at(silu_at);
        p.res = p.silu != nullptr ? ggml_reshape_3d(p.c.ctx, p.silu, C, T, 1) : conv_out;
        p.last = ggml_view_3d(p.c.ctx, p.cat, hist_cols, C, 1, p.cat->nb[1], p.cat->nb[2], (size_t) (p.cat->ne[0] - hist_cols) * 4);
        p.cache = p.c.f32(hist_cols * C, 1, 0x9000000, "cache_ple_r_l1");
        p.cpy = ggml_cpy(p.c.ctx, p.last, p.cache);
        p.g = ggml_new_graph(p.c.ctx);
        ggml_build_forward_expand(p.g, p.cpy);              // build_conv_state_store comes first, as in llama.cpp
        ggml_build_forward_expand(p.g, p.res);
    };
    for (ggml_type wt : { GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        for (int64_t T : { 1, 5 }) {
            ple_graph p;
            build(p, T, wt, (int32_t) dil, hist, 0xE000000, true);
            const int imm = node_index(p.g, p.mm), ic = node_index(p.g, p.cat), iim = node_index(p.g, p.im), icont = node_index(p.g, p.cont),
                      isl = node_index(p.g, p.silu), icpy = node_index(p.g, p.cpy);
            CHECK(imm > 0 && ic > 0 && iim > 0 && icont > 0 && isl > 0 && icpy > 0);
            // every node of the group is accepted (the placement probe of the weight too: a MUL_MAT with an F32 leaf [4, 512, C])
            CHECK(supported(env, p.cat) && supported(env, p.im) && supported(env, p.mm) && supported(env, p.cont) && supported(env, p.cpy));
            ggml_tensor * probe_x = ggml_new_tensor_4d(p.c.ctx, GGML_TYPE_F32, K, 512, C, 1);
            ggml_tensor * probe = ggml_mul_mat(p.c.ctx, p.w, probe_x);
            CHECK(supported(env, probe));
            // the structure
            const tsr_fusion f = tsr_build_fusion(env, p.g);
            CHECK(f.conv_concat[imm] == ic && f.conv_cpy[imm] == icpy && f.conv_silu[imm] == isl && f.conv_ple_im2col[imm] == iim &&
                  f.conv_ple_cont[imm] == icont && f.into[iim] == imm && f.into[icont] == imm && f.into[isl] == imm && f.into[icpy] == imm);
            tsr_conv_shape cs;
            CHECK(tsr_conv_group_shape(p.g, imm, &cs) && cs.ple && cs.im2col == iim && cs.ple_cont == icont && cs.silu == isl && cs.concat == ic);
            // the record: the window is the CONCAT's, the taps the weight's rows, the result the SILU's tensor
            tsr_rec r, hop;
            bool hopped = true;
            CHECK(tsr_lower_ple_conv(env, false, p.mm, p.cont, p.silu, p.cpy, &r, &hop, &hopped, &why));
            const uint32_t Lc = (uint32_t) (C / 16), wh = tsr_dram_handle(1, 0x4000000);
            CHECK(!hopped);
            CHECK(r.kind == opl::K_SSM_CONV && r.args[sc::STATE_IN] == wh && r.args[sc::X] == wh + (uint32_t) hist * Lc &&
                  r.args[sc::X_TOKEN_STRIDE] == Lc && r.args[sc::STATE_OUT] == tsr_dram_handle(1, 0x9000000) &&
                  r.args[sc::W] == tsr_dram_handle(1, 0x8000000) && r.args[sc::DST] == tsr_dram_handle(1, 0xE000000) &&
                  r.args[sc::FLAGS] == sc::FLAG_SILU && r.args[sc::N_CH] == (uint32_t) C && r.args[sc::D_CONV] == 10u &&
                  r.args[sc::N_TOKENS] == (uint32_t) T && r.args[sc::N_SEQS] == 1u);
            // the result over the window: through the scratch, a CPY at the last node moves it
            tsr_build_env e2 = env;
            e2.scratch = [](uint64_t bytes, tsr_tloc * l) {
                if (bytes > (64ull << 20)) return false;
                l->ch = 2;
                l->off = 0x10000000;
                return true;
            };
            for (int mode = 0; mode < 2; ++mode) {
                ple_graph q;
                build(q, T, wt, (int32_t) dil, hist, mode == 0 ? 0x4000000 + 64 : 0xE000000, true);
                tsr_build_env e3 = e2;
                e3.ple_hop = mode == 1;                                    // forced, with the result clear of the window
                hopped = false;
                CHECK(tsr_lower_ple_conv(e3, false, q.mm, q.cont, q.silu, q.cpy, &r, &hop, &hopped, &why) && hopped);
                CHECK(r.args[sc::DST] == tsr_dram_handle(2, 0x10000000) && r.args[sc::DST_TOKEN_STRIDE] == (T > 1 ? Lc : Lc) &&
                      hop.kind == opl::K_CPY && hop.args[cp::SRC] == tsr_dram_handle(2, 0x10000000) &&
                      hop.args[cp::DST] == tsr_dram_handle(1, mode == 0 ? 0x4000000 + 64 : 0xE000000) &&
                      hop.args[cp::ROW_LINES] == Lc && hop.args[cp::ROWS] == (uint32_t) T);
            }
            {   // no scratch room: the lowering says so
                ple_graph q;
                build(q, T, wt, (int32_t) dil, hist, 0x4000000 + 64, true);
                tsr_build_env e3 = env;
                e3.scratch = [](uint64_t, tsr_tloc *) { return false; };
                CHECK(!tsr_lower_ple_conv(e3, false, q.mm, q.cont, q.silu, q.cpy, &r, &hop, &hopped, &why) &&
                      why.find("scratch") != std::string::npos);
            }
            // without the SILU: the CONT's tensor is the result, the flag is off
            ple_graph n;
            build(n, T, wt, (int32_t) dil, hist, 0, false);
            const int nmm = node_index(n.g, n.mm), nct = node_index(n.g, n.cont);
            const tsr_fusion fn = tsr_build_fusion(env, n.g);
            CHECK(fn.conv_ple_cont[nmm] == nct && fn.conv_silu[nmm] < 0);
            CHECK(tsr_lower_ple_conv(env, false, n.mm, n.cont, nullptr, n.cpy, &r, &hop, &hopped, &why) && !hopped &&
                  r.args[sc::FLAGS] == 0u && r.args[sc::DST] == tsr_dram_handle(1, 0xC000000));
        }
    }
    {
        // what is not the PLE convolution stays off the device, with the CONCAT and the state CPY of the same shape
        // another model's dilation (the history is (4 - 1) x dilation columns): its window is not d_conv 10, so neither the CONCAT and the
        // state CPY nor the rest of the group is the device's
        for (int d0 : { 1, 2, 4 }) {
            ple_graph p;
            build(p, 1, GGML_TYPE_BF16, d0, (K - 1) * d0, 0xE000000, true);
            CHECK(!supported(env, p.cat) && !supported(env, p.cpy) && !supported(env, p.im) && !supported(env, p.mm) &&
                  !supported(env, p.cont));
        }
        // a GDN conv with d_conv 9 and 10 is a conv group of the device now; 11 is not
        for (int64_t dc : { 9, 10, 11 }) {
            gctx c;
            const int64_t Cg = 6144;
            ggml_tensor * state = c.f32(dc - 1, Cg, 0x100000, "cache_r_l0");
            ggml_tensor * x = c.f32(Cg, 2, 0x200000, "qkv");
            ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
            cat->data = fake_at(0x300000);
            ggml_tensor * w = c.f32(dc, Cg, 0x400000, "taps");
            ggml_tensor * conv = ggml_ssm_conv(c.ctx, cat, w);
            conv->data = fake_at(0x500000);
            ggml_tensor * last = ggml_view_3d(c.ctx, cat, dc - 1, Cg, 1, cat->nb[1], cat->nb[2], (size_t) (cat->ne[0] - (dc - 1)) * 4);
            ggml_tensor * cache = c.f32((dc - 1) * Cg, 1, 0x700000, "cache_r_l0");
            ggml_tensor * cpy = ggml_cpy(c.ctx, last, cache);
            const bool want = dc <= 10;
            CHECK(supported(env, cat) == want && supported(env, conv) == want && supported(env, cpy) == want);
            // the loader's probe of the weight (llama-model-loader.cpp weight_buft_supported): ggml_ssm_conv on a plain F32
            // [d_conv - 1 + 512, C, 3] input without data, with the F32 weight [d_conv, C]
            ggml_tensor * probe_in = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, dc - 1 + 512, Cg, 3);
            ggml_tensor * probe_w = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, dc, Cg);
            ggml_tensor * probe = ggml_ssm_conv(c.ctx, probe_in, probe_w);
            CHECK(probe_in->data == nullptr && supported(env, probe) == want);
        }
        {
            // a conv group whose C is not a multiple of 16: the device refuses the CONCAT (the window), so it must refuse the state
            // CPY too (the CPY would otherwise run on a window that no record wrote)
            const int64_t Cg = 6136;
            for (int64_t dc : { 4, 10 }) {
                gctx c;
                ggml_tensor * state = c.f32(dc - 1, Cg, 0x100000, "cache_r_l0");
                ggml_tensor * x = c.f32(Cg, 2, 0x200000, "qkv");
                ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
                cat->data = fake_at(0x300000);
                ggml_tensor * last = ggml_view_3d(c.ctx, cat, dc - 1, Cg, 1, cat->nb[1], cat->nb[2], (size_t) (cat->ne[0] - (dc - 1)) * 4);
                ggml_tensor * cache = c.f32((dc - 1) * Cg, 1, 0x700000, "cache_r_l0");
                ggml_tensor * cpy = ggml_cpy(c.ctx, last, cache);
                CHECK(!supported(env, cat));
                CHECK(!supported(env, cpy) && why.find("conv state CPY") != std::string::npos);
            }
        }
        {
            // a node of another computation between the IM2COL and the group's last node: it could be given the bytes of the window,
            // which are dead for ggml-alloc after the IM2COL, so the group is refused (tsr_conv_group_shape)
            for (int foreign = 0; foreign < 2; ++foreign) {
                ple_graph p;
                build(p, 3, GGML_TYPE_BF16, (int32_t) dil, hist, 0xE000000, true);
                ggml_tensor * other = p.c.f32(2048, 1, 0x3000000, "other");
                ggml_tensor * fn = ggml_scale(p.c.ctx, other, 2.0f);
                fn->data = fake_at(0x3100000);
                p.g = ggml_new_graph(p.c.ctx);
                ggml_build_forward_expand(p.g, p.cpy);
                ggml_build_forward_expand(p.g, p.im);
                if (foreign != 0) ggml_build_forward_expand(p.g, fn);
                ggml_build_forward_expand(p.g, p.res);
                const int imm = node_index(p.g, p.mm);
                tsr_conv_shape cs;
                const tsr_fusion f = tsr_build_fusion(env, p.g);
                CHECK(imm > 0 && (node_index(p.g, fn) > node_index(p.g, p.im)) == (foreign != 0));
                CHECK(tsr_conv_group_shape(p.g, imm, &cs) == (foreign == 0));
                CHECK((f.conv_ple_cont[imm] >= 0) == (foreign == 0));
            }
        }
        // the state CPY of a conv whose CONCAT is not a recurrent cache's window is left to the generic CPY, which refuses it
        gctx c;
        ggml_tensor * state = c.f32(3, 6144, 0x100000, "other_state");
        ggml_tensor * x = c.f32(6144, 2, 0x200000, "qkv");
        ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
        cat->data = fake_at(0x300000);
        ggml_tensor * last = ggml_view_3d(c.ctx, cat, 3, 6144, 1, cat->nb[1], cat->nb[2], (size_t) (cat->ne[0] - 3) * 4);
        ggml_tensor * cache = c.f32(3 * 6144, 1, 0x700000, "cache_x");
        ggml_tensor * cpy = ggml_cpy(c.ctx, last, cache);
        CHECK(!supported(env, cpy) && why.find("conv state CPY") != std::string::npos);
    }
}

// The state cell of a GATED_DELTA_NET (SW-82): llama.cpp's build_rs gathers the layer's state rows by the ids of rs_s_copy
// (GET_ROWS), build_recurrent_attn runs the recurrence and a CPY moves the new state into the sequences' cache cells. When the
// ids are the identity the record reads and writes the cell itself and the gather and the CPY are absorbed. The group is built
// as the pinned graph does (qwen35.cpp, delta-net-base.cpp) and the cases that must keep the three passes are checked.
static void test_gdn_state_cell() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    std::vector<int32_t> ids_now;
    env.read_i32 = [&](const ggml_tensor *, std::vector<int32_t> * v) {
        *v = ids_now;
        return true;
    };
    std::string why;
    namespace gd = opl::gdn;
    struct shape_t { int64_t S, hk, hv, T, ns, n_rs, head; };
    struct extras_t { bool other_gather_reader, other_state_reader, clash; };
    auto run = [&](const shape_t & sh, const extras_t & ex, std::vector<int32_t> ids, tsr_fusion * fout, int * ig, int * in, int * ic,
                   tsr_rec * rec, ggml_cgraph ** gout, gctx * c) {
        ids_now = ids;
        const int64_t S = sh.S, hk = sh.hk, hv = sh.hv, T = sh.T, ns = sh.ns, D = S * S * hv;
        ggml_tensor * cache = c->f32(D, 8, 0x4000000, "cache_s_l0");
        ggml_tensor * idt = ggml_new_tensor_1d(c->ctx, GGML_TYPE_I32, sh.n_rs);
        idt->data = fake_at(0x500000);
        ggml_set_name(idt, "rs_s_copy");
        ggml_tensor * states = ggml_reshape_2d(c->ctx, cache, D, cache->ne[1]);
        ggml_tensor * gather = ggml_get_rows(c->ctx, states, idt);
        gather->data = fake_at(0x6000000);
        ggml_tensor * out_states = ggml_view_2d(c->ctx, gather, D, ns, gather->nb[1], 0);
        ggml_tensor * st4 = ggml_reshape_4d(c->ctx, out_states, S, S, hv, ns);
        ggml_tensor * q = c->f32(S, hk, 0x100000, "q", T * ns), * k = c->f32(S, hk, 0x200000, "k", T * ns);
        ggml_tensor * v = c->f32(S, hv, 0x300000, "v", T * ns);
        ggml_tensor * g = c->f32(1, hv, 0x400000, "g", T * ns), * b = c->f32(1, hv, 0x410000, "beta", T * ns);
        q = ggml_reshape_4d(c->ctx, q, S, hk, T, ns);
        k = ggml_reshape_4d(c->ctx, k, S, hk, T, ns);
        v = ggml_reshape_4d(c->ctx, v, S, hv, T, ns);
        g = ggml_reshape_4d(c->ctx, g, 1, hv, T, ns);
        b = ggml_reshape_4d(c->ctx, b, 1, hv, T, ns);
        ggml_tensor * gdn = ggml_gated_delta_net(c->ctx, q, k, v, g, b, st4, 1);
        gdn->data = fake_at(0x8000000);
        ggml_tensor * ns_view = ggml_view_4d(c->ctx, gdn, S, S, hv, ns, S * 4, S * S * 4, S * S * hv * 4, (size_t) (S * hv * T * ns * 4));
        ggml_tensor * dst = ggml_view_2d(c->ctx, cache, D, ns, cache->nb[1], (size_t) sh.head * cache->nb[1]);
        ggml_tensor * cpy = ggml_cpy(c->ctx, ns_view, dst);
        ggml_cgraph * graph = ggml_new_graph(c->ctx);
        ggml_tensor * out_view = ggml_view_4d(c->ctx, gdn, S, hv, T, ns, S * 4, S * hv * 4, S * hv * T * 4, 0);
        ggml_build_forward_expand(graph, gather);
        if (ex.other_gather_reader) {
            ggml_build_forward_expand(graph, ggml_scale(c->ctx, out_states, 2.0f));
        }
        ggml_build_forward_expand(graph, gdn);
        ggml_build_forward_expand(graph, ggml_scale(c->ctx, out_view, 1.0f));
        if (ex.other_state_reader) {
            ggml_tensor * sc = ggml_scale(c->ctx, ns_view, 0.5f);
            sc->data = fake_at(0x9000000);
            ggml_build_forward_expand(graph, sc);
        }
        if (ex.clash) {                                   // a node writing the cell between the gather and the copy
            ggml_tensor * w = ggml_fill_inplace(c->ctx, ggml_view_1d(c->ctx, cache, D, (size_t) sh.head * cache->nb[1]), 0.0f);
            ggml_build_forward_expand(graph, w);
        }
        ggml_build_forward_expand(graph, cpy);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_graph_node(graph, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
        }
        *ig = node_index(graph, gather);
        *in = node_index(graph, gdn);
        *ic = node_index(graph, cpy);
        *fout = tsr_build_fusion(env, graph);
        *gout = graph;
        if (rec != nullptr) {
            const bool ok = tsr_lower_m7(env, false, gdn, fout->gdn_cell[(size_t) *in].in_place ? cpy : nullptr, rec, &why);
            CHECK(ok);
        }
    };
    const shape_t decode{ 64, 2, 4, 1, 1, 1, 3 }, prefill{ 128, 2, 16, 5, 1, 1, 3 }, two{ 64, 2, 16, 2, 2, 2, 3 }, extras{ 64, 2, 4, 1, 1, 3, 3 };
    const extras_t plain{ false, false, false };
    for (const shape_t & sh : { decode, prefill, two }) {
        // the sequences keep their cells: the record works on the cell; the gather and the CPY are absorbed
        {
            gctx c;
            tsr_fusion f;
            int ig = -1, in = -1, ic = -1;
            ggml_cgraph * g = nullptr;
            tsr_rec r;
            std::vector<int32_t> ids;
            for (int64_t j = 0; j < sh.ns; ++j) ids.push_back((int32_t) (sh.head + j));
            run(sh, plain, ids, &f, &ig, &in, &ic, &r, &g, &c);
            const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
            CHECK(gc.in_place && gc.gather == ig && gc.cpy == ic && gc.n == (uint32_t) sh.ns && gc.cell0 == (int32_t) sh.head);
            CHECK(f.into[(size_t) ig] == in && f.into[(size_t) ic] == in);
            const uint32_t cell = tsr_dram_handle(1, 0x4000000 + (uint64_t) sh.head * 4ull * (uint64_t) (sh.S * sh.S * sh.hv));
            CHECK(r.kind == opl::K_GATED_DELTA_NET && r.args[gd::STATE_IN] == cell && r.args[gd::STATE_OUT] == cell);
            CHECK(r.args[gd::DST] == tsr_dram_handle(1, 0x8000000) && r.args[gd::N_SEQS] == (uint32_t) sh.ns);
        }
        // ids that move a state to another cell, or a swap: the gather and the copy stay (the group is known, not in place)
        {
            gctx c;
            tsr_fusion f;
            int ig = -1, in = -1, ic = -1;
            ggml_cgraph * g = nullptr;
            std::vector<int32_t> ids;
            for (int64_t j = 0; j < sh.ns; ++j) ids.push_back((int32_t) (sh.head + (sh.ns - 1 - j) + (sh.ns == 1 ? 2 : 0)));
            run(sh, plain, ids, &f, &ig, &in, &ic, nullptr, &g, &c);
            const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
            CHECK(gc.ids != nullptr && gc.cpy == ic && !gc.in_place && f.into[(size_t) ig] < 0 && f.into[(size_t) ic] < 0);
        }
    }
    // the plan check the backend makes on reuse: the same ids give the same decision, another id flips it
    {
        gctx c;
        tsr_fusion f;
        int ig = -1, in = -1, ic = -1;
        ggml_cgraph * g = nullptr;
        run(decode, plain, { 3 }, &f, &ig, &in, &ic, nullptr, &g, &c);
        const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
        CHECK(gc.in_place && gc.ids != nullptr && gc.n == 1u && gc.cell0 == 3);
    }
    // shapes that must not form a group
    {
        gctx c0;
        tsr_fusion f;
        int ig = -1, in = -1, ic = -1;
        ggml_cgraph * g = nullptr;
        run(extras, plain, { 3, 4, 5 }, &f, &ig, &in, &ic, nullptr, &g, &c0);       // extra states behind the sequence's own
        CHECK(f.gdn_cell[(size_t) in].ids == nullptr && f.into[(size_t) ig] < 0);
        gctx c1;
        run(decode, extras_t{ true, false, false }, { 3 }, &f, &ig, &in, &ic, nullptr, &g, &c1);   // another reader of the gathered copy
        CHECK(f.gdn_cell[(size_t) in].ids == nullptr && f.into[(size_t) ig] < 0);
        gctx c2;
        run(decode, extras_t{ false, true, false }, { 3 }, &f, &ig, &in, &ic, nullptr, &g, &c2);   // another reader of the new state
        CHECK(f.gdn_cell[(size_t) in].ids == nullptr && f.into[(size_t) ic] < 0);
        gctx c3;
        run(decode, extras_t{ false, false, true }, { 3 }, &f, &ig, &in, &ic, nullptr, &g, &c3);   // a node writes the cell in between
        CHECK(f.gdn_cell[(size_t) in].ids == nullptr && f.into[(size_t) ic] < 0);
    }
    // without a reader of the values (a host that cannot read the ids), no group is made
    {
        gctx c;
        tsr_fusion f;
        int ig = -1, in = -1, ic = -1;
        ggml_cgraph * g = nullptr;
        tsr_build_env saved = env;
        env.read_i32 = nullptr;
        run(decode, plain, { 3 }, &f, &ig, &in, &ic, nullptr, &g, &c);
        CHECK(f.gdn_cell[(size_t) in].ids == nullptr);
        env = saved;
    }
    (void) why;
}

// The state of a GATED_DELTA_NET read from the cache (SW-82, llama.cpp's build_rs from_cache): the state operand is a view of the
// cells the sequences own, behind the gather and the move of the rows of a new sequence (no rows while every sequence keeps its
// cell); the new state is copied into the same cells. The record reads and writes the cell whatever the graph moved there: the group is
// in place by structure, with no index values read and no ids kept. The cases that must not form a group are checked.
static void test_gdn_state_view() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    env.read_i32 = nullptr;                            // the matcher reads no values
    std::string why;
    namespace gd = opl::gdn;
    struct shape_t { int64_t S, hk, hv, T, ns, n_move, head; };
    // what is wrong with the graph: another reader of the cell view, of the new state, a node writing the cell in between, a CPY into
    // other cells than the state is read from, the replay form
    struct extras_t { bool other_view_reader, other_state_reader, clash, other_cell, replay; };
    auto run = [&](const shape_t & sh, const extras_t & ex, tsr_fusion * fout, int * in, int * ic, int * imove, tsr_rec * rec, gctx * c, ggml_cgraph ** gout) {
        const int64_t S = sh.S, hk = sh.hk, hv = sh.hv, T = sh.T, ns = sh.ns, D = S * S * hv;
        ggml_tensor * cache = c->f32(D, 8, 0x4000000, "cache_s_l0");
        ggml_tensor * idt = ggml_new_tensor_1d(c->ctx, GGML_TYPE_I32, 8);
        idt->data = fake_at(0x500000);
        ggml_set_name(idt, "rs_s_copy");
        ggml_tensor * states = ggml_reshape_2d(c->ctx, cache, D, cache->ne[1]);
        ggml_tensor * rows = ggml_view_1d(c->ctx, idt, sh.n_move, 0);
        ggml_tensor * all = ggml_get_rows(c->ctx, states, rows);
        all->data = fake_at(0x6000000);
        ggml_tensor * move = ggml_cpy(c->ctx, ggml_view_2d(c->ctx, all, D, sh.n_move, all->nb[1], 0),
                                      ggml_view_2d(c->ctx, states, D, sh.n_move, states->nb[1], (size_t) sh.head * states->nb[1]));
        ggml_tensor * out_states = ggml_view_2d(c->ctx, states, D, ns, states->nb[1], (size_t) sh.head * states->nb[1]);
        ggml_tensor * st4 = ggml_reshape_4d(c->ctx, out_states, S, S, hv, ns);
        ggml_tensor * q = c->f32(S, hk, 0x100000, "q", T * ns), * k = c->f32(S, hk, 0x200000, "k", T * ns);
        ggml_tensor * v = c->f32(S, hv, 0x300000, "v", T * ns);
        ggml_tensor * g = c->f32(1, hv, 0x400000, "g", T * ns), * b = c->f32(1, hv, 0x410000, "beta", T * ns);
        q = ggml_reshape_4d(c->ctx, q, S, hk, T, ns);
        k = ggml_reshape_4d(c->ctx, k, S, hk, T, ns);
        v = ggml_reshape_4d(c->ctx, v, S, hv, T, ns);
        g = ggml_reshape_4d(c->ctx, g, 1, hv, T, ns);
        b = ggml_reshape_4d(c->ctx, b, 1, hv, T, ns);
        ggml_tensor * gdn = ggml_gated_delta_net(c->ctx, q, k, v, g, b, st4, 1);
        gdn->data = fake_at(0x8000000);
        if (ex.replay) {
            gdn->op_params[1] = 1;                     // the count of pending tokens: the replay form
        }
        ggml_tensor * ns_view = ggml_view_4d(c->ctx, gdn, S, S, hv, ns, S * 4, S * S * 4, S * S * hv * 4, (size_t) (S * hv * T * ns * 4));
        ggml_tensor * dst = ggml_view_2d(c->ctx, cache, D, ns, cache->nb[1], (size_t) (sh.head + (ex.other_cell ? 1 : 0)) * cache->nb[1]);
        ggml_tensor * cpy = ggml_cpy(c->ctx, ns_view, dst);
        ggml_cgraph * graph = ggml_new_graph(c->ctx);
        ggml_tensor * out_view = ggml_view_4d(c->ctx, gdn, S, hv, T, ns, S * 4, S * hv * 4, S * hv * T * 4, 0);
        ggml_build_forward_expand(graph, move);
        ggml_build_forward_expand(graph, out_states);
        if (ex.other_view_reader) {
            ggml_build_forward_expand(graph, ggml_scale(c->ctx, out_states, 2.0f));
        }
        ggml_build_forward_expand(graph, gdn);
        ggml_build_forward_expand(graph, ggml_scale(c->ctx, out_view, 1.0f));
        if (ex.other_state_reader) {
            ggml_tensor * sc = ggml_scale(c->ctx, ns_view, 0.5f);
            sc->data = fake_at(0x9000000);
            ggml_build_forward_expand(graph, sc);
        }
        if (ex.clash) {                                   // a node writing the cell between the recurrence and the copy
            ggml_build_forward_expand(graph, ggml_fill_inplace(c->ctx, ggml_view_1d(c->ctx, cache, D, (size_t) sh.head * cache->nb[1]), 0.0f));
        }
        ggml_build_forward_expand(graph, cpy);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_graph_node(graph, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
        }
        *in = node_index(graph, gdn);
        *ic = node_index(graph, cpy);
        *imove = node_index(graph, move);
        *fout = tsr_build_fusion(env, graph);
        *gout = graph;
        if (rec != nullptr) {
            const tsr_gdn_cell & gc = fout->gdn_cell[(size_t) *in];
            CHECK(tsr_lower_m7(env, false, gdn, gc.in_place ? cpy : nullptr, rec, &why));
        }
    };
    const shape_t decode_in_place{ 64, 2, 4, 1, 1, 0, 3 }, decode_new{ 64, 2, 4, 1, 1, 1, 3 }, prefill{ 128, 2, 16, 5, 1, 0, 3 },
        prefill_new{ 128, 2, 16, 5, 1, 1, 0 }, two{ 64, 2, 16, 2, 2, 0, 3 }, two_new{ 64, 2, 16, 2, 2, 2, 3 };
    const extras_t plain{ false, false, false, false, false };
    for (const shape_t & sh : { decode_in_place, decode_new, prefill, prefill_new, two, two_new }) {
        gctx c;
        tsr_fusion f;
        int in = -1, ic = -1, imove = -1;
        ggml_cgraph * g = nullptr;
        tsr_rec r;
        run(sh, plain, &f, &in, &ic, &imove, &r, &c, &g);
        const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
        // in place, whatever the move did: no gather, no ids
        CHECK(gc.in_place && gc.absorb_cpy && gc.gather == -1 && gc.cpy == ic && gc.ids == nullptr && gc.n == (uint32_t) sh.ns &&
              gc.cell0 == (int32_t) sh.head && gc.slots == 1u);
        CHECK(f.into[(size_t) ic] == in && f.into[(size_t) imove] < 0);            // the move stays a record of its own
        const uint32_t cell = tsr_dram_handle(1, 0x4000000 + (uint64_t) sh.head * 4ull * (uint64_t) (sh.S * sh.S * sh.hv));
        CHECK(r.kind == opl::K_GATED_DELTA_NET && r.args[gd::STATE_IN] == cell && r.args[gd::STATE_OUT] == cell);
        CHECK(r.args[gd::DST] == tsr_dram_handle(1, 0x8000000) && r.args[gd::N_SEQS] == (uint32_t) sh.ns);
        // the shape the pivot costs: the same group
        tsr_gdn_shape gs;
        CHECK(tsr_gdn_state_shape(g, in, &gs) && gs.from_cache && gs.gather == -1 && gs.cpy == ic && gs.ids == nullptr);
    }
    // what must not form a group
    {
        const shape_t sh = decode_new;
        const struct { extras_t ex; const char * what; } bad[] = {
            { { true, false, false, false, false }, "another reader of the cell view" },
            { { false, true, false, false, false }, "another reader of the new state" },
            { { false, false, true, false, false }, "a node writes the cell in between" },
            { { false, false, false, true, false }, "the CPY writes other cells than the state is read from" },
            { { false, false, false, false, true }, "the replay form" },
        };
        for (const auto & t : bad) {
            gctx c;
            tsr_fusion f;
            int in = -1, ic = -1, imove = -1;
            ggml_cgraph * g = nullptr;
            run(sh, t.ex, &f, &in, &ic, &imove, nullptr, &c, &g);
            const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
            if (gc.cpy != -1 || f.into[(size_t) ic] >= 0) {
                fprintf(stderr, "test_gdn_state_view: a group formed with %s\n", t.what);
            }
            CHECK(gc.cpy == -1 && !gc.in_place && f.into[(size_t) ic] < 0);
        }
    }
    // the knob that turns the groups off
    {
        gctx c;
        tsr_fusion f;
        int in = -1, ic = -1, imove = -1;
        ggml_cgraph * g = nullptr;
        env.gdn_cell = false;
        run(decode_in_place, plain, &f, &in, &ic, &imove, nullptr, &c, &g);
        CHECK(f.gdn_cell[(size_t) in].cpy == -1 && f.into[(size_t) ic] < 0);
        env.gdn_cell = true;
    }
    (void) why;
}

// The replay form of the Gated DeltaNet (SW-112, llama.cpp's rs_replay): the records of ggml_gated_delta_net_ext. A graph in the
// node order of llama.cpp's build_recurrent_attn_replay on fake device addresses: the state cache's cell (build_rs from the
// cache), the three gathers of the pending rows (FILL, GET_ROWS, the CPY of the extra states), the node and its state CPY.
struct rep_graph {
    gctx * c = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * gdn = nullptr, * cpy = nullptr, * nrep = nullptr, * pk = nullptr, * pv = nullptr, * pgb = nullptr, * st4 = nullptr,
                * q = nullptr, * ns_view = nullptr, * cell_view = nullptr;
    int in = -1, ic = -1, igather[3] = { -1, -1, -1 }, ifill_state = -1;
    int64_t S = 0, hk = 0, hv = 0, T = 0, n_pend = 0;
    uint64_t cell_off = 0;
};

struct rep_opts {
    int64_t S = 64, hk = 2, hv = 16, T = 2, n_pend = 2, head = 3;
    bool keep = true;
    bool late_state_fill = false;       // a node that clears the state cell after the gathers (the replay must then run at the node)
    bool other_reader_of_result = false;
    bool state_foreign = false;
};

static void make_rep_graph(gctx * c, const rep_opts & o, rep_graph * out) {
    const int64_t S = o.S, hk = o.hk, hv = o.hv, T = o.T, n_pend = o.n_pend, D = S * S * hv;
    rep_graph & g = *out;
    g.c = c;
    g.S = S; g.hk = hk; g.hv = hv; g.T = T; g.n_pend = n_pend;
    ggml_tensor * cache = c->f32(D, 8, 0x4000000, o.state_foreign ? "devw_cache_s_l0" : "cache_s_l0");
    ggml_tensor * ids = ggml_new_tensor_1d(c->ctx, GGML_TYPE_I32, 1);
    ids->data = fake_at(0x500000);
    ggml_set_name(ids, "rs_s_copy");
    g.nrep = ggml_new_tensor_1d(c->ctx, GGML_TYPE_I32, 1);
    g.nrep->data = fake_at(0x510000);
    ggml_set_name(g.nrep, "rs_rep_n");
    ggml_cgraph * graph = ggml_new_graph(c->ctx);
    // build_rs of the state from the cache: FILL of the cleared cell, the gather and the move of no rows, the view of the cell
    ggml_tensor * states = ggml_reshape_2d(c->ctx, cache, D, cache->ne[1]);
    ggml_tensor * state_zero = ggml_view_1d(c->ctx, states, D, 0);
    ggml_tensor * fill_s = ggml_fill_inplace(c->ctx, state_zero, 0.0f);
    ggml_build_forward_expand(graph, fill_s);
    ggml_tensor * rows0 = ggml_view_1d(c->ctx, ids, 0, 0);
    ggml_tensor * all0 = ggml_get_rows(c->ctx, states, rows0);
    all0->data = fake_at(0x5800000);
    ggml_tensor * move = ggml_cpy(c->ctx, ggml_view_2d(c->ctx, all0, D, 0, all0->nb[1], 0),
                                  ggml_view_2d(c->ctx, states, D, 0, states->nb[1], (size_t) o.head * states->nb[1]));
    ggml_build_forward_expand(graph, move);
    g.cell_view = ggml_view_2d(c->ctx, states, D, 1, states->nb[1], (size_t) o.head * states->nb[1]);
    ggml_build_forward_expand(graph, g.cell_view);
    g.st4 = ggml_reshape_4d(c->ctx, g.cell_view, S, S, hv, 1);
    // the three gathers: build_rs(inp, rows, size, 1, nullptr, gathered = true)
    struct { int64_t len; int64_t ne0, ne1, ne2; uint64_t cache_off, out_off; const char * name; } pe[3] = {
        { S * hk * n_pend, S, hk, n_pend, 0x4800000, 0x6000000, "cache_spk_l0" },
        { S * hv * n_pend, S, hv, n_pend, 0x4a00000, 0x6200000, "cache_spv_l0" },
        { hv * 2 * n_pend, 1, hv, 2 * n_pend, 0x4c00000, 0x6400000, "cache_spgb_l0" },
    };
    ggml_tensor * gathered[3];
    for (int q = 0; q < 3; ++q) {
        ggml_tensor * spc = c->f32(pe[q].len, 8, pe[q].cache_off, pe[q].name);
        ggml_tensor * sts = ggml_reshape_2d(c->ctx, spc, pe[q].len, 8);
        ggml_tensor * zero = ggml_view_1d(c->ctx, sts, pe[q].len, 0);
        ggml_build_forward_expand(graph, ggml_fill_inplace(c->ctx, zero, 0.0f));
        ggml_tensor * all = ggml_get_rows(c->ctx, sts, ids);
        all->data = fake_at(pe[q].out_off);
        ggml_build_forward_expand(graph, all);
        g.igather[q] = -2;
        ggml_tensor * first = ggml_view_2d(c->ctx, all, pe[q].len, 1, all->nb[1], 0);
        gathered[q] = ggml_reshape_4d(c->ctx, first, pe[q].ne0, pe[q].ne1, pe[q].ne2, 1);
        ggml_tensor * extra = ggml_cpy(c->ctx, ggml_view_2d(c->ctx, all, pe[q].len, 0, all->nb[1], 0),
                                       ggml_view_2d(c->ctx, spc, pe[q].len, 0, spc->nb[1], 9 * spc->nb[1]));
        ggml_build_forward_expand(graph, extra);
    }
    g.pk = gathered[0]; g.pv = gathered[1]; g.pgb = gathered[2];
    g.q = c->f32(S, hk, 0x100000, "q", T);
    ggml_tensor * k = c->f32(S, hk, 0x200000, "k", T), * v = c->f32(S, hv, 0x300000, "v", T);
    ggml_tensor * gt = c->f32(1, hv, 0x400000, "g", T), * bt = c->f32(1, hv, 0x410000, "beta", T);
    g.q = ggml_reshape_4d(c->ctx, g.q, S, hk, T, 1);
    k = ggml_reshape_4d(c->ctx, k, S, hk, T, 1);
    v = ggml_reshape_4d(c->ctx, v, S, hv, T, 1);
    gt = ggml_reshape_4d(c->ctx, gt, 1, hv, T, 1);
    bt = ggml_reshape_4d(c->ctx, bt, 1, hv, T, 1);
    if (o.late_state_fill) {
        ggml_build_forward_expand(graph, ggml_fill_inplace(c->ctx, ggml_view_1d(c->ctx, states, D, (size_t) o.head * states->nb[1]), 0.0f));
    }
    g.gdn = ggml_gated_delta_net_ext(c->ctx, g.q, k, v, gt, bt, g.st4, g.pk, g.pv, g.pgb, g.nrep, o.keep);
    g.gdn->data = fake_at(0x8000000);
    g.ns_view = ggml_view_4d(c->ctx, g.gdn, S, S, hv, 1, S * 4, S * S * 4, S * S * hv * 4, (size_t) (S * hv * T * 4));
    ggml_tensor * dst = ggml_view_2d(c->ctx, cache, D, 1, cache->nb[1], (size_t) o.head * cache->nb[1]);
    g.cpy = ggml_cpy(c->ctx, g.ns_view, dst);
    ggml_build_forward_expand(graph, g.gdn);
    if (o.other_reader_of_result) {
        ggml_tensor * sc = ggml_scale(c->ctx, g.ns_view, 0.5f);
        sc->data = fake_at(0x9000000);
        ggml_build_forward_expand(graph, sc);
    }
    ggml_build_forward_expand(graph, g.cpy);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_graph_node(graph, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }
    g.graph = graph;
    g.in = node_index(graph, g.gdn);
    g.ic = node_index(graph, g.cpy);
    g.cell_off = 0x4000000 + (uint64_t) o.head * 4ull * (uint64_t) D;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * n = ggml_graph_node(graph, i);
        if (n->op == GGML_OP_GET_ROWS) {
            for (int q = 0; q < 3; ++q) {
                if (n->data == fake_at(pe[q].out_off)) g.igather[q] = i;
            }
        }
    }
}

static void test_gdn_replay_lowering() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    std::string why;
    namespace gd = opl::gdn;
    int32_t rep_val = 0;
    env.read_i32 = [&](const ggml_tensor * t, std::vector<int32_t> * v) {
        if (strcmp(t->name, "rs_rep_n") != 0) return false;
        v->assign(1, rep_val);
        return true;
    };
    const uint64_t sink_base = 0x7000000;
    env.sink = [&](uint64_t bytes, tsr_tloc * l) {
        if (bytes > (1u << 24)) return false;
        l->ch = 1;
        l->off = sink_base;
        return true;
    };
    const auto H = [](uint64_t off) { return tsr_dram_handle(1, off); };
    for (bool keep : { false, true }) {
        for (int group = 0; group < 2; ++group) {
            for (int r = 0; r <= 2; ++r) {
                gctx c;
                rep_opts o;
                o.keep = keep;
                rep_graph g;
                make_rep_graph(&c, o, &g);
                rep_val = r;
                const int64_t S = g.S, hv = g.hv, hk = g.hk, T = g.T, n_pend = g.n_pend;
                const uint32_t L = (uint32_t) S / 16, Lg = (uint32_t) hv / 16;
                const uint64_t ybytes = (uint64_t) hv * S * L * 64;
                const uint32_t Hr = H(0x8000000) + (uint32_t) (T * hv * L), Hy = H(sink_base), Hx = H(sink_base + ybytes);
                const uint32_t cell = H(g.cell_off);
                const uint32_t Hpk = H(0x6000000), Hpv = H(0x6200000), Hpgb = H(0x6400000);
                tsr_fusion f = tsr_build_fusion(env, g.graph);
                const tsr_gdn_cell & gc = f.gdn_cell[(size_t) g.in];
                // the group: the state CPY is absorbed, the replay record runs after the last gather
                CHECK(gc.replay && gc.absorb_cpy && gc.in_place && gc.cpy == g.ic && gc.rep_n == g.nrep && gc.n_pend == (uint32_t) n_pend &&
                      gc.keep == keep && gc.slot == 0u);
                CHECK(gc.pend[0] == g.igather[0] && gc.pend[1] == g.igather[1] && gc.pend[2] == g.igather[2]);
                CHECK(gc.emit_at == std::max({ g.igather[0], g.igather[1], g.igather[2] }) && gc.emit_at < g.in);
                CHECK(f.into[(size_t) g.ic] == g.in);
                tsr_gdn_replay_recs rr;
                const bool ok = tsr_lower_gdn_replay(env, false, g.gdn, group ? g.cpy : nullptr, 0, &rr, &why);
                if (!ok) fprintf(stderr, "test_gdn_replay_lowering: %s\n", why.c_str());
                CHECK(ok);
                if (!ok) continue;
                const tsr_rec & b = rr.b;
                CHECK(b.kind == opl::K_GATED_DELTA_NET && b.args[gd::N_TOKENS] == (uint32_t) T && b.args[gd::DST] == H(0x8000000));
                CHECK(b.args[gd::Q] == H(0x100000) && b.args[gd::K] == H(0x200000) && b.args[gd::V] == H(0x300000) && b.args[gd::G] == H(0x400000) &&
                      b.args[gd::BETA] == H(0x410000) && b.args[gd::Q_HEAD_STRIDE] == L);
                CHECK(rr.a.size() == (r > 0 ? 1u : 0u));
                if (group) {
                    CHECK(rr.pre.empty());
                    CHECK(b.args[gd::STATE_IN] == cell && b.args[gd::STATE_OUT] == (keep ? Hr : cell));
                } else {
                    CHECK(rr.pre.size() == (keep && r == 0 ? 1u : 0u));
                    CHECK(b.args[gd::STATE_IN] == (r > 0 ? Hr : cell) && b.args[gd::STATE_OUT] == (keep ? Hy : Hr));
                    if (!rr.pre.empty()) {                    // the CPY of the graph moves R: copy the state there first
                        const tsr_rec & p = rr.pre[0];
                        CHECK(p.kind == opl::K_CPY && p.args[opl::cpy::DST] == Hr && p.args[opl::cpy::SRC] == cell &&
                              p.args[opl::cpy::ROWS] == (uint32_t) hv && p.args[opl::cpy::ROW_LINES] == (uint32_t) S * L);
                    }
                }
                if (r > 0) {
                    const tsr_rec & a = rr.a[0];
                    CHECK(a.kind == opl::K_GATED_DELTA_NET && a.args[gd::N_TOKENS] == (uint32_t) r && a.args[gd::N_SEQS] == 1u);
                    CHECK(a.args[gd::DST] == Hx);                                          // the layer's sink slot
                    CHECK(a.args[gd::Q] == Hpk && a.args[gd::K] == Hpk && a.args[gd::Q_TOKEN_STRIDE] == (uint32_t) hk * L &&
                          a.args[gd::K_TOKEN_STRIDE] == (uint32_t) hk * L && a.args[gd::Q_HEAD_STRIDE] == L && a.args[gd::K_HEAD_STRIDE] == L);
                    CHECK(a.args[gd::V] == Hpv && a.args[gd::V_TOKEN_STRIDE] == (uint32_t) hv * L && a.args[gd::V_HEAD_STRIDE] == L);
                    CHECK(a.args[gd::G] == Hpgb && a.args[gd::BETA] == Hpgb + (uint32_t) n_pend * Lg && a.args[gd::G_TOKEN_STRIDE] == Lg &&
                          a.args[gd::BETA_TOKEN_STRIDE] == Lg);
                    CHECK(a.args[gd::SCALE] == b.args[gd::SCALE] && a.args[gd::S_V] == (uint32_t) S && a.args[gd::H_V] == (uint32_t) hv &&
                          a.args[gd::H_K] == (uint32_t) hk);
                    CHECK(a.args[gd::STATE_IN] == (group ? cell : cell) && a.args[gd::STATE_OUT] == (group ? cell : Hr));
                }
                // through tsr_lower_m7 (a node without a group in the generic loop): the records in order, in one list
                if (!group) {
                    tsr_rec m;
                    env.gdn_slot = 0;
                    CHECK(tsr_lower_m7(env, false, g.gdn, nullptr, &m, &why));
                    CHECK(1 + m.more.size() == rr.pre.size() + rr.a.size() + 1);
                }
            }
        }
    }
    // SW-115, the snapshot slots: with env.snap_area a layer on its cell with keep runs its new tokens one record per token, token t
    // leaves its state in slot t, and with valid slots (env.snap_use) the r pending tokens are the copy of slot r - 1 into the cell
    {
        const uint64_t snap_base = 0x20000000;
        int snap_calls = 0;
        const ggml_tensor * snap_cache = nullptr;
        env.snap_area = [&](const ggml_tensor * cache, uint64_t bytes, tsr_tloc * l) {
            snap_calls++;
            snap_cache = cache;
            if (bytes > (1u << 22)) return false;
            l->ch = 1;
            l->off = snap_base;
            return true;
        };
        for (bool use : { false, true }) {
            for (int r = 0; r <= 2; ++r) {
                gctx c;
                rep_opts o;
                rep_graph g;
                make_rep_graph(&c, o, &g);
                rep_val = r;
                env.snap_use = use;
                const int64_t S = g.S, hv = g.hv, hk = g.hk, T = g.T, n_pend = g.n_pend;
                const uint32_t L = (uint32_t) S / 16, Lg = (uint32_t) hv / 16;
                const uint64_t sb = (uint64_t) hv * S * L * 64;
                const auto slot = [&](int k) { return H(snap_base + (uint64_t) k * sb); };
                const uint32_t cell = H(g.cell_off);
                tsr_gdn_replay_recs rr;
                snap_calls = 0;
                const bool ok = tsr_lower_gdn_replay(env, false, g.gdn, g.cpy, 0, &rr, &why);
                if (!ok) fprintf(stderr, "snapshot lowering: %s\n", why.c_str());
                CHECK(ok);
                if (!ok) continue;
                CHECK(snap_calls == 1 && snap_cache != nullptr && strcmp(snap_cache->name, "cache_s_l0") == 0);   // the cache tensor, not the view
                const bool take = use && r > 0;
                CHECK(rr.a.size() == (r > 0 && !take ? 1u : 0u) && rr.copy.size() == (take ? 1u : 0u) && rr.pre.empty());
                CHECK(rr.bs.size() == (size_t) (T - 1));
                const tsr_rec & b0 = rr.b;
                CHECK(b0.kind == opl::K_GATED_DELTA_NET && b0.args[gd::N_TOKENS] == 1u && b0.args[gd::STATE_OUT] == slot(0) &&
                      b0.args[gd::STATE_IN] == (take ? slot(r - 1) : cell) && b0.args[gd::DST] == H(0x8000000) &&
                      b0.args[gd::Q] == H(0x100000) && b0.args[gd::K] == H(0x200000) && b0.args[gd::V] == H(0x300000) &&
                      b0.args[gd::G] == H(0x400000) && b0.args[gd::BETA] == H(0x410000));
                for (int64_t t = 1; t < T; ++t) {
                    const tsr_rec & q = rr.bs[(size_t) (t - 1)];
                    CHECK(q.kind == opl::K_GATED_DELTA_NET && q.args[gd::N_TOKENS] == 1u && q.args[gd::STATE_IN] == slot((int) t - 1) &&
                          q.args[gd::STATE_OUT] == slot((int) t) && q.args[gd::DST] == H(0x8000000) + (uint32_t) t * (uint32_t) hv * L &&
                          q.args[gd::Q] == b0.args[gd::Q] + (uint32_t) t * b0.args[gd::Q_TOKEN_STRIDE] &&
                          q.args[gd::K] == b0.args[gd::K] + (uint32_t) t * b0.args[gd::K_TOKEN_STRIDE] &&
                          q.args[gd::V] == b0.args[gd::V] + (uint32_t) t * b0.args[gd::V_TOKEN_STRIDE] &&
                          q.args[gd::G] == b0.args[gd::G] + (uint32_t) t * Lg && q.args[gd::BETA] == b0.args[gd::BETA] + (uint32_t) t * Lg &&
                          q.args[gd::SCALE] == b0.args[gd::SCALE] && q.args[gd::H_V] == (uint32_t) hv && q.args[gd::H_K] == (uint32_t) hk);
                }
                if (take) {                                  // slot r - 1 into the cell: Hv rows of one head's state
                    const tsr_rec & cp = rr.copy[0];
                    CHECK(cp.kind == opl::K_CPY && cp.args[opl::cpy::DST] == cell && cp.args[opl::cpy::SRC] == slot(r - 1) &&
                          cp.args[opl::cpy::ROWS] == (uint32_t) hv && cp.args[opl::cpy::ROW_LINES] == (uint32_t) S * L &&
                          cp.args[opl::cpy::DST_STRIDE] == (uint32_t) S * L && cp.args[opl::cpy::SRC_STRIDE] == (uint32_t) S * L);
                } else if (r > 0) {                          // the replay record of SW-112, on the cell
                    const tsr_rec & a = rr.a[0];
                    CHECK(a.args[gd::N_TOKENS] == (uint32_t) r && a.args[gd::STATE_IN] == cell && a.args[gd::STATE_OUT] == cell &&
                          a.args[gd::Q] == a.args[gd::K]);
                }
                (void) n_pend;
            }
        }
        // no slots without keep (the state after the new tokens goes to the cell), for one token, in probe mode, and without the
        // callback: the records of SW-112
        for (int variant = 0; variant < 4; ++variant) {
            gctx c;
            rep_opts o;
            o.keep = variant != 0;
            o.T = variant == 1 ? 1 : 2;
            rep_graph g;
            make_rep_graph(&c, o, &g);
            rep_val = 1;
            env.snap_use = true;
            const auto saved = env.snap_area;
            if (variant == 3) env.snap_area = nullptr;
            tsr_gdn_replay_recs rr;
            const bool probe = variant == 2;
            CHECK(tsr_lower_gdn_replay(env, probe, g.gdn, g.cpy, 0, &rr, &why));
            CHECK(rr.bs.empty() && rr.copy.empty() && rr.a.size() == 1 && rr.b.args[opl::gdn::N_TOKENS] == (uint32_t) o.T);
            env.snap_area = saved;
        }
        // a snapshot area that is not there (the backend set up no slots for the layer): the records of SW-112
        {
            gctx c;
            rep_opts o;
            rep_graph g;
            make_rep_graph(&c, o, &g);
            rep_val = 1;
            const auto saved = env.snap_area;
            env.snap_area = [](const ggml_tensor *, uint64_t, tsr_tloc *) { return false; };
            tsr_gdn_replay_recs rr;
            CHECK(tsr_lower_gdn_replay(env, false, g.gdn, g.cpy, 0, &rr, &why));
            CHECK(rr.a.size() == 1 && rr.bs.empty() && rr.copy.empty() && rr.b.args[opl::gdn::N_TOKENS] == (uint32_t) o.T);
            env.snap_area = saved;
        }
        env.snap_area = nullptr;
        env.snap_use = false;
    }
    // the replay may run after the last gather only when every node that touches the state cell is before it
    {
        gctx c;
        rep_opts o;
        o.late_state_fill = true;
        rep_graph g;
        make_rep_graph(&c, o, &g);
        tsr_fusion f = tsr_build_fusion(env, g.graph);
        const tsr_gdn_cell & gc = f.gdn_cell[(size_t) g.in];
        CHECK(gc.replay && gc.absorb_cpy && gc.emit_at == g.in);
    }
    // what must not form a group: another reader of the result's state rows (the node still lowers, with a CPY of its own)
    {
        gctx c;
        rep_opts o;
        o.other_reader_of_result = true;
        rep_graph g;
        make_rep_graph(&c, o, &g);
        tsr_fusion f = tsr_build_fusion(env, g.graph);
        const tsr_gdn_cell & gc = f.gdn_cell[(size_t) g.in];
        CHECK(!gc.absorb_cpy && gc.cpy == -1 && f.into[(size_t) g.ic] < 0);
        CHECK(tsr_build_supports(env, g.gdn, &why));
    }
    // TSR_GDN_CELL = 0
    {
        gctx c;
        rep_opts o;
        rep_graph g;
        make_rep_graph(&c, o, &g);
        env.gdn_cell = false;
        tsr_fusion f = tsr_build_fusion(env, g.graph);
        CHECK(!f.gdn_cell[(size_t) g.in].absorb_cpy && f.gdn_cell[(size_t) g.in].slot == 0u);
        env.gdn_cell = true;
    }
    // slots: two layers get two slots; the sink area they need
    {
        gctx c;
        rep_graph a, b;
        rep_opts o;
        make_rep_graph(&c, o, &a);
        make_rep_graph(&c, o, &b);
        ggml_cgraph * both = ggml_new_graph(c.ctx);
        for (ggml_cgraph * x : { a.graph, b.graph }) {
            for (int i = 0; i < ggml_graph_n_nodes(x); ++i) ggml_build_forward_expand(both, ggml_graph_node(x, i));
        }
        for (int i = 0; i < ggml_graph_n_nodes(both); ++i) ggml_graph_node(both, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
        tsr_fusion f = tsr_build_fusion(env, both);
        const int ia = node_index(both, a.gdn), ib = node_index(both, b.gdn);
        CHECK(f.gdn_cell[(size_t) ia].slot == 0u && f.gdn_cell[(size_t) ib].slot == 1u);
        const uint64_t ybytes = tsr_gdn_sink_y_bytes(a.gdn), xbytes = tsr_gdn_sink_x_bytes(a.gdn);
        CHECK(ybytes == (uint64_t) a.hv * a.S * (a.S / 16) * 64 && xbytes == (uint64_t) a.n_pend * a.hv * (a.S / 16) * 64);
        CHECK(tsr_graph_sink_bytes(both) == ybytes + 2 * xbytes);
        CHECK(tsr_replay_inputs(both).size() == 2);                 // two different count tensors here
        rep_val = 1;
        tsr_gdn_replay_recs rb;
        CHECK(tsr_lower_gdn_replay(env, false, b.gdn, b.cpy, 1, &rb, &why));
        CHECK(rb.a.size() == 1 && rb.a[0].args[gd::DST] == tsr_dram_handle(1, sink_base + ybytes + xbytes));   // slot 1
        // the plan key depends on the counts, not on how often they are read
        const uint64_t k0 = tsr_graph_key(both, 7);
        CHECK(tsr_graph_key_values(k0, { 1, 1 }) == tsr_graph_key_values(k0, { 1, 1 }));
        CHECK(tsr_graph_key_values(k0, { 1, 1 }) != tsr_graph_key_values(k0, { 2, 1 }));
        CHECK(tsr_graph_key_values(k0, { 1 }) != tsr_graph_key_values(k0, { 1, 1 }));
    }
    // refusals: a probe says no and names the replay (the node then runs on the CPU)
    {
        const auto probe = [&](const char * what, auto && mutate, const char * reason) {
            gctx c;
            const int64_t S = 128, hk = 16, hv = 16, T = 1, n_pend = 2;
            struct P { int64_t S, Sk, hk, hv, ns, n_pend, g0; bool foreign, count_leaf; } p = { S, S, hk, hv, 1, n_pend, 1, false, true };
            mutate(p);
            const int64_t Sv = p.S, ns = p.ns, np = p.n_pend;
            ggml_tensor * q = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, p.Sk, p.hk, T, ns);
            ggml_tensor * k = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, p.Sk, p.hk, T, ns);
            ggml_tensor * v = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, Sv, p.hv, T, ns);
            ggml_tensor * g = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, p.g0, p.hv, T, ns);
            ggml_tensor * b = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 1, p.hv, T, ns);
            ggml_tensor * st = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, Sv, Sv, p.hv, ns);
            ggml_tensor * pk = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, p.Sk, p.hk, np, ns);
            ggml_tensor * pv = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, Sv, p.hv, np, ns);
            ggml_tensor * pgb = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, p.g0, p.hv, 2 * np, ns);
            ggml_tensor * nr = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, ns);
            uint64_t off = 0x100000;
            for (ggml_tensor * t : { q, k, v, g, b, st, pk, pv, pgb, nr }) {
                t->data = fake_at(off);
                off += (ggml_nbytes(t) + 0xFFFFF) & ~0xFFFFFull;
            }
            if (p.foreign) ggml_set_name(st, "devw_state");
            ggml_tensor * rn = p.count_leaf ? nr : ggml_add(c.ctx, nr, nr);
            if (!p.count_leaf) rn->data = fake_at(off);
            ggml_tensor * n = ggml_gated_delta_net_ext(c.ctx, q, k, v, g, b, st, pk, pv, pgb, rn, true);
            n->data = fake_at(0x8000000);
            why.clear();
            const bool ok = tsr_build_supports(env, n, &why);
            if (reason == nullptr ? !ok : (ok || why.find(reason) == std::string::npos)) {
                fprintf(stderr, "replay refusal '%s': supported %d, reason '%s'\n", what, (int) ok, why.c_str());
                g_fail++;
            }
        };
        probe("two sequences", [](auto & p) { p.ns = 2; }, "one sequence only");
        probe("a per-row gate (KDA)", [](auto & p) { p.g0 = p.S; }, "scalar gate");
        probe("eight value heads", [](auto & p) { p.hk = 4; p.hv = 8; }, "multiple of 16");
        probe("17 pending tokens", [](auto & p) { p.n_pend = 17; }, "pending tokens");
        probe("S_k different from S_v", [](auto & p) { p.Sk = 64; }, "S_k = S_v");
        probe("a state in another backend's memory", [](auto & p) { p.foreign = true; }, "state");
        probe("a count that is computed", [](auto & p) { p.count_leaf = false; }, "pending count");
        probe("the accepted form", [](auto &) {}, nullptr);       // no reason: this one must be supported
    }
}

// The window of the replay conv (SW-113): llama.cpp's build_conv_state_replay with n_seqs = 1, then the SSM_CONV and its SILU.
struct conv_graph {
    gctx * c = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * cache = nullptr, * ids = nullptr, * w = nullptr, * x = nullptr, * cols = nullptr, * cont = nullptr, * conv = nullptr,
                * silu = nullptr, * tail_cpy = nullptr, * taps = nullptr;
    int64_t C = 0, n_conv = 0, T = 0, n_hist = 0, n_dst = 0, head = 0;
};

struct conv_opts {
    int64_t C = 128, n_conv = 3, T = 2, n_pend = 2, head = 1;
    bool keep = true, other_cont_reader = false, ids_computed = false, concat_dim0 = false, two_seqs = false;
};

static void make_conv_graph(gctx * c, const conv_opts & o, conv_graph * out) {
    conv_graph & g = *out;
    g.c = c;
    g.C = o.C; g.n_conv = o.n_conv; g.T = o.T; g.head = o.head;
    const int64_t C = o.C, n_conv = o.n_conv, T = o.T, n_hist = n_conv + o.n_pend, ns = o.two_seqs ? 2 : 1;
    g.n_hist = n_hist;
    g.n_dst = o.keep ? n_conv + T : n_conv;
    g.cache = c->f32(C * n_hist, 4, 0x4000000, "cache_r_l0");
    ggml_tensor * states = ggml_reshape_2d(c->ctx, g.cache, C * n_hist, 4);
    ggml_tensor * hist_rows = ggml_view_2d(c->ctx, states, C * n_hist, ns, states->nb[1], (size_t) o.head * states->nb[1]);
    ggml_tensor * hist = ggml_reshape_3d(c->ctx, hist_rows, C, n_hist, ns);
    g.ids = ggml_new_tensor_2d(c->ctx, GGML_TYPE_I32, n_conv, ns);
    g.ids->data = fake_at(0x500000);
    ggml_set_name(g.ids, "rs_rep_cols");
    ggml_tensor * ids = g.ids;
    if (o.ids_computed) {
        ids = ggml_add(c->ctx, g.ids, g.ids);
        ids->data = fake_at(0x510000);
    }
    g.w = ggml_get_rows(c->ctx, hist, ids);
    g.w->data = fake_at(0x6000000);
    g.x = ggml_new_tensor_3d(c->ctx, GGML_TYPE_F32, C, T, ns);
    g.x->data = fake_at(0x200000);
    ggml_set_name(g.x, "x");
    g.cols = ggml_concat(c->ctx, g.w, g.x, o.concat_dim0 ? 0 : 1);
    g.cols->data = fake_at(0x6200000);
    ggml_tensor * tr = ggml_transpose(c->ctx, g.cols);
    g.cont = ggml_cont(c->ctx, tr);
    g.cont->data = fake_at(0x6400000);
    g.taps = c->f32(n_conv + 1, C, 0x300000, "taps");
    g.conv = ggml_ssm_conv(c->ctx, g.cont, g.taps);
    g.conv->data = fake_at(0x6600000);
    g.silu = ggml_silu(c->ctx, g.conv);
    g.silu->data = fake_at(0x6800000);
    ggml_tensor * tail = ggml_view_3d(c->ctx, g.cols, C, g.n_dst, ns, g.cols->nb[1], g.cols->nb[2], (size_t) (n_conv + T - g.n_dst) * g.cols->nb[1]);
    ggml_tensor * hist_all = ggml_reshape_3d(c->ctx, g.cache, C, n_hist, 4);
    ggml_tensor * hist_dst = ggml_view_3d(c->ctx, hist_all, C, g.n_dst, ns, hist_all->nb[1], hist_all->nb[2], (size_t) o.head * hist_all->nb[2]);
    g.tail_cpy = ggml_cpy(c->ctx, tail, hist_dst);
    g.graph = ggml_new_graph(c->ctx);
    ggml_build_forward_expand(g.graph, g.tail_cpy);
    ggml_build_forward_expand(g.graph, g.silu);
    if (o.other_cont_reader) {
        ggml_tensor * sc = ggml_scale(c->ctx, g.cont, 2.0f);
        sc->data = fake_at(0x6a00000);
        ggml_build_forward_expand(g.graph, sc);
    }
    for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) {
        ggml_graph_node(g.graph, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }
}

static void test_conv_replay_group() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    std::string why;
    namespace sc = opl::sconv;
    const auto H = [](uint64_t off) { return tsr_dram_handle(1, off); };
    for (bool keep : { false, true }) {
        gctx c;
        conv_opts o;
        o.keep = keep;
        conv_graph g;
        make_conv_graph(&c, o, &g);
        const uint32_t Lc = (uint32_t) g.C / 16u;
        const uint64_t cell = 0x4000000 + (uint64_t) g.head * (uint64_t) g.C * g.n_hist * 4;
        for (const ggml_tensor * t : { g.w, g.cols, g.cont, g.conv, g.tail_cpy }) {
            why.clear();
            if (!tsr_build_supports(env, t, &why)) fprintf(stderr, "test_conv_replay_group: %s refused: %s\n", t->name, why.c_str());
            CHECK(tsr_build_supports(env, t, &why));
        }
        CHECK(tsr_is_conv_window_cont(g.cont) && !tsr_is_conv_window_cont(g.w));
        tsr_fusion f = tsr_build_fusion(env, g.graph);
        const int icv = node_index(g.graph, g.conv), ict = node_index(g.graph, g.cont), isl = node_index(g.graph, g.silu);
        CHECK(f.conv_cont[(size_t) icv] == ict && f.conv_silu[(size_t) icv] == isl && f.into[(size_t) isl] == icv);
        CHECK(f.conv_concat[(size_t) icv] == -1 && f.conv_cpys[(size_t) icv].empty());
        tsr_conv_shape cs;
        CHECK(tsr_conv_group_shape(g.graph, icv, &cs) && cs.cont == ict && cs.silu == isl && cs.cpys.empty());
        // W = GET_ROWS of the cell's history by the leaf of column ids: the whole history is declared read
        tsr_rec r;
        CHECK(tsr_lower_m7(env, false, g.w, nullptr, &r, &why));
        CHECK(r.kind == opl::K_GET_ROWS && r.args[opl::getrows::DST] == H(0x6000000) && r.args[opl::getrows::SRC] == H(cell) &&
              r.args[opl::getrows::N_IDS] == (uint32_t) g.n_conv && r.args[opl::getrows::ROW_LINES] == Lc &&
              r.args[opl::getrows::SRC_STRIDE] == Lc && r.aux == (uint64_t) g.n_hist && r.pre.size() == 1);
        // cols = CONCAT(W, x, 1): the window rows, then the token rows
        CHECK(tsr_lower_m7(env, false, g.cols, nullptr, &r, &why));
        CHECK(r.kind == opl::K_CPY && r.args[opl::cpy::DST] == H(0x6200000) && r.args[opl::cpy::SRC] == H(0x6000000) &&
              r.args[opl::cpy::ROWS] == (uint32_t) g.n_conv && r.args[opl::cpy::ROW_LINES] == Lc && r.more.size() == 1);
        CHECK(r.more[0].args[opl::cpy::DST] == H(0x6200000) + (uint32_t) g.n_conv * Lc && r.more[0].args[opl::cpy::SRC] == H(0x200000) &&
              r.more[0].args[opl::cpy::ROWS] == (uint32_t) g.T);
        // the commit: the last n_conv columns (keep: all n_conv + T) of cols into the cell
        CHECK(tsr_lower_m7(env, false, g.tail_cpy, nullptr, &r, &why));
        CHECK(r.kind == opl::K_CPY && r.args[opl::cpy::DST] == H(cell) &&
              r.args[opl::cpy::SRC] == H(0x6200000) + (uint32_t) (g.n_conv + g.T - g.n_dst) * Lc &&
              r.args[opl::cpy::ROWS] == (uint32_t) g.n_dst && r.args[opl::cpy::ROW_LINES] == Lc && r.more.empty());
        // the CONT: the window as rows of channels, n_conv + T of them
        CHECK(tsr_lower_m7(env, false, g.cont, nullptr, &r, &why));
        CHECK(r.kind == opl::K_CPY && r.args[opl::cpy::DST] == H(0x6400000) && r.args[opl::cpy::SRC] == H(0x6200000) &&
              r.args[opl::cpy::ROWS] == (uint32_t) (g.n_conv + g.T) && r.args[opl::cpy::ROW_LINES] == Lc);
        // the SSM_CONV: reads the CONT's tensor, writes its state output over the same lines, the SILU folded in
        CHECK(tsr_lower_conv_group(env, false, g.conv, g.silu, nullptr, &r, &why));
        CHECK(r.kind == opl::K_SSM_CONV && r.args[sc::X] == H(0x6400000) + (uint32_t) g.n_conv * Lc && r.args[sc::X_TOKEN_STRIDE] == Lc &&
              r.args[sc::STATE_IN] == H(0x6400000) && r.args[sc::STATE_OUT] == H(0x6400000) && r.args[sc::DST] == H(0x6800000) &&
              r.args[sc::D_CONV] == (uint32_t) g.n_conv + 1 && r.args[sc::N_TOKENS] == (uint32_t) g.T && r.args[sc::N_SEQS] == 1u &&
              r.args[sc::N_CH] == (uint32_t) g.C && (r.args[sc::FLAGS] & sc::FLAG_SILU) != 0 && r.args[sc::W] == H(0x300000));
        CHECK(tsr_lower_conv_group(env, false, g.conv, nullptr, nullptr, &r, &why) && (r.args[sc::FLAGS] & sc::FLAG_SILU) == 0);
    }
    // d_conv 9 and 10 (the PLE convolution's size, SW-120) are in the record's range: the replay window of 8 and 9 columns is a group
    for (int n_conv : { 8, 9 }) {
        gctx c;
        conv_opts o;
        o.n_conv = n_conv;
        conv_graph g;
        make_conv_graph(&c, o, &g);
        const tsr_fusion f = tsr_build_fusion(env, g.graph);
        const int icv = node_index(g.graph, g.conv);
        CHECK(tsr_build_supports(env, g.cont, &why) && tsr_build_supports(env, g.conv, &why) && f.conv_cont[(size_t) icv] >= 0);
        tsr_rec r;
        CHECK(tsr_lower_conv_group(env, false, g.conv, g.silu, nullptr, &r, &why) && r.args[sc::D_CONV] == (uint32_t) n_conv + 1);
    }
    // near misses
    const struct { conv_opts o; const char * what; bool cont_supported, group; } bad[] = {
        { [] { conv_opts o; o.concat_dim0 = false; o.other_cont_reader = true; return o; }(), "another reader of the CONT", true, false },
        { [] { conv_opts o; o.ids_computed = true; return o; }(), "ids that are not a leaf", false, false },
        { [] { conv_opts o; o.two_seqs = true; return o; }(), "two sequences", false, false },
        { [] { conv_opts o; o.n_conv = 10; return o; }(), "a history of 10 columns (d_conv 11)", false, false },
        { [] { conv_opts o; o.C = 100; return o; }(), "channels that are not a multiple of 16", false, false },
    };
    for (const auto & t : bad) {
        gctx c;
        conv_graph g;
        make_conv_graph(&c, t.o, &g);
        why.clear();
        const bool cont_ok = tsr_build_supports(env, g.cont, &why);
        const bool conv_ok = tsr_build_supports(env, g.conv, &why);
        if (cont_ok != t.cont_supported || conv_ok != t.cont_supported) {
            fprintf(stderr, "test_conv_replay_group: %s: CONT %d, SSM_CONV %d, wanted %d\n", t.what, (int) cont_ok, (int) conv_ok, (int) t.cont_supported);
            g_fail++;
        }
        tsr_fusion f = tsr_build_fusion(env, g.graph);
        const int icv = node_index(g.graph, g.conv);
        if ((f.conv_cont[(size_t) icv] >= 0) != t.group) {
            fprintf(stderr, "test_conv_replay_group: %s: group %d, wanted %d\n", t.what, (int) (f.conv_cont[(size_t) icv] >= 0), (int) t.group);
            g_fail++;
        }
    }
    // a CONCAT along dim 0 in place of dim 1: not the window (the SSM_CONV and the CONT are not of the replay form)
    {
        gctx c;
        conv_graph g;
        conv_opts o;
        make_conv_graph(&c, o, &g);
        g.cols->op_params[0] = 0;
        CHECK(!tsr_is_conv_window_cont(g.cont));
        CHECK(!tsr_build_supports(env, g.conv, &why));
    }
}

// CPY with dense rows (SW-114): the views llama.cpp's build_recurrent_attn_replay stores into the pending caches, and the old rules'
// words for the copies they already took.
static void test_cpy_collapse() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    std::string why;
    const auto H = [](uint64_t off) { return tsr_dram_handle(1, off); };
    namespace cp = opl::cpy;
    const int64_t S = 128, hk = 16, hv = 16, T = 2, n_pend = 2, n_st = 2;
    const int64_t Cc = 2 * hk * S + hv * S;                   // channels of the convolution output
    // v: a view of the convolution output (heads S apart, tokens C apart) into the cells' v rows [S, H, n_pend, cells]
    {
        gctx c;
        ggml_tensor * conv = c.f32(Cc, T, 0x100000, "conv_out");
        ggml_tensor * v = ggml_view_4d(c.ctx, conv, S, hv, T, 1, S * 4, (size_t) Cc * 4, (size_t) Cc * 4 * T, (size_t) (2 * hk * S) * 4);
        ggml_tensor * cache = c.f32(S * hv * n_pend, 8, 0x4000000, "cache_spv_l0");
        ggml_tensor * cv = ggml_reshape_4d(c.ctx, cache, S, hv, n_pend, 8);
        ggml_tensor * x_st = ggml_view_4d(c.ctx, v, S, hv, n_st, 1, v->nb[1], v->nb[2], v->nb[3], 0);
        ggml_tensor * dst = ggml_view_4d(c.ctx, cv, S, hv, n_st, 1, cv->nb[1], cv->nb[2], cv->nb[3], (size_t) 3 * cv->nb[3]);
        ggml_tensor * cp_v = ggml_cpy(c.ctx, x_st, dst);
        tsr_rec r;
        CHECK(tsr_build_supports(env, cp_v, &why));
        CHECK(tsr_lower_m7(env, false, cp_v, nullptr, &r, &why));
        CHECK(r.kind == opl::K_CPY && r.args[cp::ROWS] == (uint32_t) n_st && r.args[cp::ROW_LINES] == (uint32_t) (hv * S / 16) &&
              r.args[cp::SRC_STRIDE] == (uint32_t) (Cc / 16) && r.args[cp::DST_STRIDE] == (uint32_t) (hv * S / 16) &&
              r.args[cp::SRC] == H(0x100000) + (uint32_t) (2 * hk * S / 16) && r.args[cp::DST] == H(0x4000000) + (uint32_t) (3 * hv * S * n_pend / 16) && r.more.empty());
    }
    // g and beta: [1, H, T] contiguous into slot 0 and slot n_pend of the cells' [1, H, 2 n_pend] rows: one row of n_st·H values
    for (int64_t slot : { (int64_t) 0, n_pend }) {
        gctx c;
        ggml_tensor * gt = c.f32(1, hv, 0x100000, "gate", T);
        ggml_tensor * g4 = ggml_reshape_4d(c.ctx, gt, 1, hv, T, 1);
        ggml_tensor * cache = c.f32(hv * 2 * n_pend, 8, 0x4000000, "cache_spgb_l0");
        ggml_tensor * cgb = ggml_reshape_4d(c.ctx, cache, 1, hv, 2 * n_pend, 8);
        ggml_tensor * x_st = ggml_view_4d(c.ctx, g4, 1, hv, n_st, 1, g4->nb[1], g4->nb[2], g4->nb[3], 0);
        ggml_tensor * dst = ggml_view_4d(c.ctx, cgb, 1, hv, n_st, 1, cgb->nb[1], cgb->nb[2], cgb->nb[3], (size_t) 5 * cgb->nb[3] + (size_t) slot * cgb->nb[2]);
        ggml_tensor * cp_g = ggml_cpy(c.ctx, x_st, dst);
        tsr_rec r;
        CHECK(tsr_build_supports(env, cp_g, &why));
        CHECK(tsr_lower_m7(env, false, cp_g, nullptr, &r, &why));
        CHECK(r.args[cp::ROWS] == 1u && r.args[cp::ROW_LINES] == (uint32_t) (n_st * hv / 16) && r.args[cp::SRC] == H(0x100000) &&
              r.args[cp::DST] == H(0x4000000) + (uint32_t) ((5 * hv * 2 * n_pend + slot * hv) / 16));
    }
    // two sequences: dimension 3 steps by a cell in the cache and by a sequence in the source; the window of a conv (tail rows of cols
    // in the cells of 2 sequences) steps by a window in the source and a cell in the cache: one record of two rows
    {
        gctx c;
        const int64_t C = 128, n_conv = 3, nd = 3, n_hist = 5;
        ggml_tensor * cols = c.f32(C, n_conv + T, 0x100000, "cols", 2);
        ggml_tensor * tail = ggml_view_3d(c.ctx, cols, C, nd, 2, cols->nb[1], cols->nb[2], (size_t) (n_conv + T - nd) * cols->nb[1]);
        ggml_tensor * cache = c.f32(C * n_hist, 4, 0x4000000, "cache_r_l0");
        ggml_tensor * hist_all = ggml_reshape_3d(c.ctx, cache, C, n_hist, 4);
        ggml_tensor * dst = ggml_view_3d(c.ctx, hist_all, C, nd, 2, hist_all->nb[1], hist_all->nb[2], hist_all->nb[2]);
        ggml_tensor * cp2 = ggml_cpy(c.ctx, tail, dst);
        tsr_rec r;
        CHECK(tsr_build_supports(env, cp2, &why));
        CHECK(tsr_lower_m7(env, false, cp2, nullptr, &r, &why));
        const uint32_t Lc = (uint32_t) C / 16;
        // the nd window rows of a sequence are one dense row of nd·C values, a window of the cols / a cell apart
        CHECK(r.args[cp::ROWS] == 2u && r.args[cp::ROW_LINES] == (uint32_t) nd * Lc && r.more.empty());
        CHECK(r.args[cp::DST] == H(0x4000000) + (uint32_t) (n_hist * Lc) && r.args[cp::SRC] == H(0x100000) + (uint32_t) ((n_conv + T - nd) * Lc));
        CHECK(r.args[cp::DST_STRIDE] == (uint32_t) (n_hist * Lc) && r.args[cp::SRC_STRIDE] == (uint32_t) ((n_conv + T) * Lc));
    }
    // what the old rules took gives the old words: equal row lengths with equally spaced rows, and a dense destination of regrouped rows
    {
        gctx c;
        ggml_tensor * a = c.f32(256, 5, 0x100000, "a"), * d = c.f32(256, 5, 0x200000, "d");
        ggml_tensor * cp1 = ggml_cpy(c.ctx, a, d);
        tsr_rec r;
        CHECK(tsr_lower_m7(env, false, cp1, nullptr, &r, &why));
        CHECK(r.args[cp::DST] == H(0x200000) && r.args[cp::DST_STRIDE] == 16u && r.args[cp::SRC] == H(0x100000) && r.args[cp::SRC_STRIDE] == 16u &&
              r.args[cp::ROW_LINES] == 16u && r.args[cp::ROWS] == 5u);
    }
    // refusals: a row of values that is not whole lines, rows that are not 64-byte spaced, too many slices
    {
        gctx c;
        ggml_tensor * a = c.f32(1, 33, 0x100000, "a"), * d = c.f32(1, 33, 0x200000, "d");
        CHECK(!tsr_build_supports(env, ggml_cpy(c.ctx, a, d), &why));
        // dimension 1 is every other row, dimension 2 does not continue it: no length of row fits, 20 slices are too many
        ggml_tensor * big = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 128, 8, 5, 4);
        big->data = fake_at(0x1000000);
        ggml_tensor * t1 = ggml_view_4d(c.ctx, big, 128, 3, 5, 4, 1024, big->nb[2], big->nb[3], 0);
        ggml_tensor * big2 = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 128, 8, 5, 4);
        big2->data = fake_at(0x4000000);
        ggml_tensor * t2 = ggml_view_4d(c.ctx, big2, 128, 3, 5, 4, 1024, big2->nb[2], big2->nb[3], 0);
        CHECK(!tsr_build_supports(env, ggml_cpy(c.ctx, t1, t2), &why));
        // 4 slices are copied one at a time
        ggml_tensor * u1 = ggml_view_4d(c.ctx, big, 128, 3, 2, 2, 1024, big->nb[2], big->nb[3], 0);
        ggml_tensor * u2 = ggml_view_4d(c.ctx, big2, 128, 3, 2, 2, 1024, big2->nb[2], big2->nb[3], 0);
        ggml_tensor * cp4 = ggml_cpy(c.ctx, u1, u2);
        tsr_rec r4;
        CHECK(tsr_build_supports(env, cp4, &why) && tsr_lower_m7(env, false, cp4, nullptr, &r4, &why));
        CHECK(r4.more.size() == 3 && r4.args[opl::cpy::ROWS] == 3u && r4.args[opl::cpy::SRC_STRIDE] == 16u && r4.args[opl::cpy::ROW_LINES] == 8u);
    }
}

// Rollback snapshots (SW-83). With n_rs_seq = K - 1 llama.cpp's graph keeps K snapshot groups per recurrent cache:
//   GATED_DELTA_NET with K slots (the state after each of the last min(T, K) tokens, most recent first) and ONE CPY of the
//   slots, a 3D view of the cache with one group (mem_size cells) between slots, behind the gather of the sequence's state;
//   SSM_CONV: K CPYs, slot s a view of the CONCAT's window that starts at column T - s (clamped to 0).
// The record of a node with several slots is a chain of min(T, K) records, each the K = 1 record of its tokens.
// FILL (SW-109): llama.cpp's build_rs clears the cell of a new sequence with an in-place FILL of a one-cell view of the cache (zero
// rows when the sequence goes on). The record is a raw store of the value into the cell's lines; an empty view makes no record
// and is supported; what the kind cannot store (F16, a view that ends inside a line, a tensor with no device address) is
// refused with a reason. A cell larger than 4,096 lines is rows of 4,096 lines and a record for the rest.
static void test_fill_lowering() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    tsr_rec r;
    namespace fl = opl::fill;
    auto bits = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    {
        // the conv state cell of a Qwen3.5 9B layer (3 x 8192 values) and a small one, the cell number as the view's offset
        for (int64_t D : { 4096, 24576 }) {
            for (int64_t head : { 0, 3 }) {
                for (float v : { 0.0f, 1.5f, -0.0f, std::nanf("0x123") }) {
                    gctx c;
                    ggml_tensor * cache = c.f32(D, 8, 0x4000000, "cache_r_l0");
                    ggml_tensor * states = ggml_reshape_2d(c.ctx, cache, D, cache->ne[1]);
                    ggml_tensor * cell = ggml_view_1d(c.ctx, states, D, (size_t) head * states->nb[1]);
                    ggml_tensor * f = ggml_fill_inplace(c.ctx, cell, v);
                    CHECK(f->view_src == cache && f->op == GGML_OP_FILL);
                    CHECK(tsr_build_supports(env, f, &why));
                    CHECK(tsr_lower_m7(env, false, f, nullptr, &r, &why) && r.more.empty());
                    CHECK(r.kind == opl::K_FILL && r.n_args == fl::NARGS && r.args[fl::VALUE] == bits(v));
                    CHECK(r.args[fl::DST] == tsr_dram_handle(1, 0x4000000 + (uint64_t) head * D * 4) &&
                          r.args[fl::N] == (uint32_t) D && r.args[fl::ROWS] == 1u && r.args[fl::DST_STRIDE] == (uint32_t) (D / 16));
                    // the words the planner and the writer accept; the same record through the framework-free encoder
                    tsr_kd_fill d{};
                    d.dst = { r.args[fl::DST], r.args[fl::DST_STRIDE] };
                    d.n = (uint32_t) D;
                    d.rows = 1;
                    d.value = bits(v);
                    tsr_kenv ke;
                    ke.cfg = env.cfg;
                    ke.pl = env.pl;
                    ke.num_ch = 4;
                    tsr_rec e2;
                    CHECK(tsr_k_fill(ke, d, &e2, &why) && e2.kind == r.kind && memcmp(e2.args, r.args, 4 * fl::NARGS) == 0);
                }
            }
        }
    }
    {
        // zero rows (the sequence goes on): an empty view is supported and makes no record
        gctx c;
        ggml_tensor * cache = c.f32(4096, 8, 0x4000000, "cache_r_l0");
        ggml_tensor * f = ggml_fill_inplace(c.ctx, ggml_view_1d(c.ctx, cache, 0, 0), 0.0f);
        CHECK(ggml_is_empty(f) && tsr_build_supports(env, f, &why));
    }
    {
        // a recurrent state of S x S x H values (Qwen3.5 9B: 524,288, 32,768 lines): rows of 4,096 lines
        gctx c;
        const int64_t D = 128 * 128 * 32;
        ggml_tensor * cache = c.f32(D, 4, 0x8000000, "cache_s_l0");
        ggml_tensor * f = ggml_fill_inplace(c.ctx, ggml_view_1d(c.ctx, cache, D, (size_t) cache->nb[1]), 0.0f);
        CHECK(tsr_lower_m7(env, false, f, nullptr, &r, &why) && r.more.empty());
        CHECK(r.args[fl::N] == 65536u && r.args[fl::ROWS] == 8u && r.args[fl::DST_STRIDE] == 4096u &&
              r.args[fl::DST] == tsr_dram_handle(1, 0x8000000 + (uint64_t) D * 4));
        // 5 rows and a rest (an own tensor: no line rule): the rest is one more record after the rows
        ggml_tensor * own = c.f32(5 * 65536 + 1000, 1, 0x20000000, "own");
        ggml_tensor * g = ggml_fill(c.ctx, own, 2.0f);
        g->data = fake_at(0x30000000);
        CHECK(tsr_lower_m7(env, false, g, nullptr, &r, &why) && r.more.size() == 1);
        if (r.more.size() == 1) CHECK(r.args[fl::ROWS] == 5u && r.args[fl::N] == 65536u && r.more[0].kind == opl::K_FILL &&
              r.more[0].args[fl::N] == 1000u && r.more[0].args[fl::ROWS] == 1u &&
              r.more[0].args[fl::DST] == r.args[fl::DST] + 5u * 4096u && r.more[0].args[fl::VALUE] == bits(2.0f));
        CHECK(tsr_build_supports(env, g, &why));
    }
    {
        // a tensor of its own (ggml_fill): any length, the allocator pads to a line
        gctx c;
        ggml_tensor * own = c.f32(100, 1, 0x1000, "own");
        ggml_tensor * f = ggml_fill(c.ctx, own, -3.0f);
        f->data = fake_at(0x2000);
        CHECK(tsr_lower_m7(env, false, f, nullptr, &r, &why) && r.args[fl::N] == 100u && r.args[fl::ROWS] == 1u);
        CHECK(tsr_build_supports(env, f, &why));
    }
    {
        // what is refused: F16, a view that ends inside a line, a view that does not start on a line
        gctx c;
        ggml_tensor * h16 = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F16, 64);
        h16->data = fake_at(0x1000);
        ggml_tensor * f16 = ggml_fill(c.ctx, h16, 1.0f);
        f16->data = fake_at(0x2000);
        CHECK(!tsr_build_supports(env, f16, &why) && why.find("F32") != std::string::npos);
        ggml_tensor * cache = c.f32(1000, 8, 0x4000000, "cache_r_l0");
        ggml_tensor * f = ggml_fill_inplace(c.ctx, ggml_view_1d(c.ctx, cache, 1000, 0), 0.0f);
        CHECK(!tsr_build_supports(env, f, &why) && why.find("ends inside a line") != std::string::npos);
        ggml_tensor * odd = ggml_fill_inplace(c.ctx, ggml_view_1d(c.ctx, cache, 64, 16), 0.0f);     // 16 bytes in: not a line
        CHECK(!tsr_build_supports(env, odd, &why) && why.find("64-byte") != std::string::npos);
    }
}

static void test_gdn_snapshots() {
    fake_kv kv;
    tsr_build_env env = fake_env(&kv);
    std::vector<int32_t> ids_now;
    env.read_i32 = [&](const ggml_tensor *, std::vector<int32_t> * v) {
        *v = ids_now;
        return true;
    };
    std::string why;
    namespace gd = opl::gdn;
    const int64_t S = 64, hk = 2, hv = 16, D = S * S * hv, mem = 2, head = 1;
    const uint64_t cache_off = 0x4000000;
    const uint32_t cell_lines = (uint32_t) (D * 4 / 64), group_lines = (uint32_t) mem * cell_lines;
    struct cfg_t { int64_t T, K; };
    for (const cfg_t & cf : { cfg_t{ 4, 4 }, cfg_t{ 2, 4 }, cfg_t{ 6, 4 }, cfg_t{ 1, 4 }, cfg_t{ 3, 3 } }) {
        for (int identity = 0; identity < 2; ++identity) {
            const int64_t T = cf.T, K = cf.K, nw = std::min(T, K);
            gctx c;
            ggml_tensor * cache = c.f32(D, mem * K, cache_off, "cache_s_l0");
            ggml_tensor * idt = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 1);
            idt->data = fake_at(0x500000);
            ggml_set_name(idt, "rs_s_copy");
            ggml_tensor * states = ggml_reshape_2d(c.ctx, cache, D, cache->ne[1]);
            ggml_tensor * gather = ggml_get_rows(c.ctx, states, idt);
            gather->data = fake_at(0x6000000);
            ggml_tensor * out_states = ggml_view_2d(c.ctx, gather, D, 1, gather->nb[1], 0);
            ggml_tensor * st4 = ggml_reshape_4d(c.ctx, out_states, S, S, hv, 1);
            ggml_tensor * q = c.f32(S, hk, 0x100000, "q", T), * k = c.f32(S, hk, 0x200000, "k", T);
            ggml_tensor * v = c.f32(S, hv, 0x300000, "v", T);
            ggml_tensor * g = c.f32(1, hv, 0x400000, "g", T), * b = c.f32(1, hv, 0x410000, "beta", T);
            q = ggml_reshape_4d(c.ctx, q, S, hk, T, 1);
            k = ggml_reshape_4d(c.ctx, k, S, hk, T, 1);
            v = ggml_reshape_4d(c.ctx, v, S, hv, T, 1);
            g = ggml_reshape_4d(c.ctx, g, 1, hv, T, 1);
            b = ggml_reshape_4d(c.ctx, b, 1, hv, T, 1);
            ggml_tensor * gdn = ggml_gated_delta_net(c.ctx, q, k, v, g, b, st4, K);
            gdn->data = fake_at(0x8000000);
            CHECK(gdn->ne[1] == T + K * S);
            const size_t att = (size_t) (4 * S * hv * T);
            ggml_tensor * src = ggml_view_3d(c.ctx, gdn, D, 1, nw, (size_t) D * 4, (size_t) D * 4, att);
            ggml_tensor * dst = ggml_view_3d(c.ctx, cache, D, 1, nw, cache->nb[1], (size_t) mem * cache->nb[1], (size_t) head * cache->nb[1]);
            ggml_tensor * cpy = ggml_cpy(c.ctx, src, dst);
            ggml_cgraph * graph = ggml_new_graph(c.ctx);
            ggml_tensor * out_view = ggml_view_4d(c.ctx, gdn, S, hv, T, 1, S * 4, S * hv * 4, S * hv * T * 4, 0);
            ggml_build_forward_expand(graph, gather);
            ggml_build_forward_expand(graph, gdn);
            ggml_build_forward_expand(graph, ggml_scale(c.ctx, out_view, 1.0f));
            ggml_build_forward_expand(graph, cpy);
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                ggml_graph_node(graph, i)->flags |= GGML_TENSOR_FLAG_COMPUTE;
            }
            ids_now = { identity ? (int32_t) head : (int32_t) (mem * 2 + head) };         // the cell, or a snapshot of group 2
            const int ig = node_index(graph, gather), in = node_index(graph, gdn), ic = node_index(graph, cpy);
            const tsr_fusion f = tsr_build_fusion(env, graph);
            const tsr_gdn_cell & gc = f.gdn_cell[(size_t) in];
            CHECK(tsr_build_supports(env, gdn, &why) && tsr_build_supports(env, cpy, &why));
            CHECK(gc.ids != nullptr && gc.cpy == ic && gc.gather == ig && gc.slots == (uint32_t) nw && gc.in_place == (identity != 0) &&
                  gc.absorb_cpy == (identity != 0 || nw > 1));
            CHECK(f.into[(size_t) ic] == (gc.absorb_cpy ? in : -1) && f.into[(size_t) ig] == (identity ? in : -1));
            if (!gc.absorb_cpy) {
                continue;
            }
            tsr_rec r;
            CHECK(tsr_lower_gdn_group(env, gdn, cpy, gc.in_place, &r, &why));
            CHECK(r.more.size() == (size_t) nw - 1u);
            const uint32_t cache_h = tsr_dram_handle(1, cache_off);
            const uint32_t cell0 = cache_h + (uint32_t) head * cell_lines;                 // slot 0: the cell of the sequence
            const uint32_t gin = identity ? cell0 : tsr_dram_handle(1, 0x6000000);        // the gather's copy when the ids move
            const uint32_t Lg = (uint32_t) ((hv + 15) / 16), L = (uint32_t) (S / 16), tok_stride_q = (uint32_t) (4 * S * hk / 64);
            uint32_t prev = gin, tok0 = 0;
            for (int64_t j = 0; j < nw; ++j) {
                const tsr_rec & rj = j == 0 ? r : r.more[(size_t) j - 1];
                const int64_t t1 = T - nw + j + 1, t0 = j == 0 ? 0 : T - nw + j;
                CHECK(rj.kind == opl::K_GATED_DELTA_NET && rj.args[gd::N_TOKENS] == (uint32_t) (t1 - t0) && rj.args[gd::N_SEQS] == 1u);
                CHECK(rj.args[gd::STATE_IN] == prev);
                CHECK(rj.args[gd::STATE_OUT] == cell0 + (uint32_t) (nw - 1 - j) * group_lines);
                CHECK(rj.args[gd::DST] == tsr_dram_handle(1, 0x8000000) + (uint32_t) t0 * (uint32_t) hv * L);
                CHECK(rj.args[gd::G] == tsr_dram_handle(1, 0x400000) + (uint32_t) t0 * Lg);
                CHECK(rj.args[gd::Q] == tsr_dram_handle(1, 0x100000) + (uint32_t) t0 * rj.args[gd::Q_TOKEN_STRIDE]);
                (void) tok_stride_q;
                CHECK(t0 == tok0);
                prev = rj.args[gd::STATE_OUT];
                tok0 = (uint32_t) t1;
            }
            CHECK(tok0 == (uint32_t) T);                                                   // the chain covers every token once
            // slot 0 is the last record's output: the cell the CPY writes first
            const tsr_rec & last = nw == 1 ? r : r.more.back();
            CHECK(last.args[gd::STATE_OUT] == cell0);
        }
    }
    // a record of several slots for more than one sequence is refused (one sequence only)
    {
        gctx c;
        ggml_tensor * st = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, S, S, hv, 2);
        st->data = fake_at(0x1000000);
        ggml_tensor * q = c.f32(S, hk, 0x100000, "q", 4), * k = c.f32(S, hk, 0x200000, "k", 4), * v = c.f32(S, hv, 0x300000, "v", 4);
        ggml_tensor * g = c.f32(1, hv, 0x400000, "g", 4), * b = c.f32(1, hv, 0x410000, "beta", 4);
        q = ggml_reshape_4d(c.ctx, q, S, hk, 2, 2);
        k = ggml_reshape_4d(c.ctx, k, S, hk, 2, 2);
        v = ggml_reshape_4d(c.ctx, v, S, hv, 2, 2);
        g = ggml_reshape_4d(c.ctx, g, 1, hv, 2, 2);
        b = ggml_reshape_4d(c.ctx, b, 1, hv, 2, 2);
        ggml_tensor * gdn = ggml_gated_delta_net(c.ctx, q, k, v, g, b, st, 2);
        gdn->data = fake_at(0x8000000);
        tsr_rec r;
        CHECK(!tsr_lower_m7(env, false, gdn, nullptr, &r, &why) && why.find("one sequence only") != std::string::npos);
    }
    // SSM_CONV with K state CPYs: slot 0 in the record, the other slots by CPY records of the window rows
    {
        const int64_t C = 6144, dc = 4;
        for (const cfg_t & cf : { cfg_t{ 4, 4 }, cfg_t{ 1, 4 }, cfg_t{ 2, 4 }, cfg_t{ 6, 3 }, cfg_t{ 3, 4 } }) {
            const int64_t T = cf.T, K = cf.K, nw = std::min(T, K);
            gctx c;
            ggml_tensor * state = c.f32(dc - 1, C, 0x100000, "cache_r_l0");
            ggml_tensor * x = c.f32(C, T, 0x200000, "qkv");
            ggml_tensor * cat = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
            cat->data = fake_at(0x300000);
            ggml_tensor * w = c.f32(dc, C, 0x400000, "taps");
            ggml_tensor * conv = ggml_ssm_conv(c.ctx, cat, w);
            conv->data = fake_at(0x500000);
            ggml_tensor * silu = ggml_silu(c.ctx, conv);
            silu->data = fake_at(0x600000);
            const int64_t cmem = 2;
            ggml_tensor * cache = c.f32((dc - 1) * C, cmem * K, 0x700000, "cache_r_l0");
            ggml_cgraph * g = ggml_new_graph(c.ctx);
            std::vector<ggml_tensor *> cpys;
            for (int64_t t = 1; t <= K; ++t) {                          // llama.cpp's order: slot K - t
                const int64_t s_idx = std::max<int64_t>(0, cat->ne[0] - (dc - 1) - K + t), slot = K - t;
                ggml_tensor * last = ggml_view_3d(c.ctx, cat, dc - 1, C, 1, cat->nb[1], cat->nb[2], (size_t) s_idx * 4);
                ggml_tensor * dstv = ggml_view_2d(c.ctx, cache, (dc - 1) * C, 1, cache->nb[1], (size_t) (slot * cmem + 1) * cache->nb[1]);
                cpys.push_back(ggml_cpy(c.ctx, last, dstv));
                ggml_build_forward_expand(g, cpys.back());
            }
            ggml_build_forward_expand(g, silu);
            const int is = node_index(g, conv), ic = node_index(g, cat);
            const tsr_fusion f = tsr_build_fusion(env, g);
            CHECK(f.conv_concat[is] == ic && f.conv_silu[is] == node_index(g, silu) && f.conv_cpys[(size_t) is].size() == (size_t) K);
            CHECK(f.conv_cpy[is] == node_index(g, cpys.back()));            // t = K: slot 0, the last columns
            for (ggml_tensor * cp : cpys) {
                CHECK(tsr_build_supports(env, cp, &why));
            }
            std::vector<const ggml_tensor *> slots;
            for (int32_t i : f.conv_cpys[(size_t) is]) slots.push_back(ggml_graph_node(g, i));
            tsr_rec r;
            CHECK(tsr_lower_conv_group(env, false, conv, silu, cpys.back(), &r, &why, &slots));
            const uint32_t Lc = (uint32_t) (C / 16), wh = tsr_dram_handle(1, 0x300000), cell_lines = (uint32_t) (dc - 1) * Lc;
            namespace cp = opl::cpy;
            CHECK(r.args[opl::sconv::STATE_OUT] == tsr_dram_handle(1, 0x700000) + (uint32_t) (1 * cell_lines));
            // slot s >= 1 (s < nw) copies the window rows from column T - s: state-block rows first (rows < d_conv - 1), then token rows
            size_t at = 0;
            for (int64_t s2 = nw - 1; s2 >= 1; --s2) {                  // llama.cpp expands the slots from K - 1 down to 0
                const uint32_t s_idx = (uint32_t) (T - s2), dst = tsr_dram_handle(1, 0x700000) + (uint32_t) (s2 * cmem + 1) * cell_lines;
                const uint32_t c1 = s_idx < (uint32_t) (dc - 1) ? (uint32_t) (dc - 1) - s_idx : 0u, c2 = (uint32_t) (dc - 1) - c1;
                if (c1 > 0) {
                    CHECK(at < r.more.size() && r.more[at].kind == opl::K_CPY && r.more[at].args[cp::DST] == dst &&
                          r.more[at].args[cp::SRC] == wh + s_idx * Lc && r.more[at].args[cp::ROWS] == c1 && r.more[at].args[cp::ROW_LINES] == Lc);
                    ++at;
                }
                if (c2 > 0) {
                    const uint32_t tok0 = c1 > 0 ? 0u : s_idx - (uint32_t) (dc - 1);
                    CHECK(at < r.more.size() && r.more[at].kind == opl::K_CPY && r.more[at].args[cp::DST] == dst + c1 * Lc &&
                          r.more[at].args[cp::SRC] == wh + ((uint32_t) (dc - 1) + tok0) * Lc && r.more[at].args[cp::ROWS] == c2);
                    ++at;
                }
            }
            CHECK(at == r.more.size());                                  // no record for the slots behind min(T, K)
        }
    }
    // CONCAT of two matrices along the row: two CPY records
    {
        gctx c;
        const int64_t E = 2048;
        for (int64_t T : { 1, 4 }) {
            ggml_tensor * a = c.f32(E, T, 0x100000, "e_norm"), * b = c.f32(E, T, 0x200000, "h_norm");
            ggml_tensor * cat = ggml_concat(c.ctx, a, b, 0);
            cat->data = fake_at(0x300000);
            tsr_rec r;
            CHECK(tsr_build_supports(env, cat, &why));
            CHECK(tsr_lower_m7(env, false, cat, nullptr, &r, &why));
            namespace cp = opl::cpy;
            const uint32_t L = (uint32_t) (E / 16);
            CHECK(r.kind == opl::K_CPY && r.more.size() == 1u && r.args[cp::DST] == tsr_dram_handle(1, 0x300000) &&
                  r.args[cp::SRC] == tsr_dram_handle(1, 0x100000) && r.args[cp::ROW_LINES] == L && r.args[cp::ROWS] == (uint32_t) T &&
                  (T == 1 || r.args[cp::DST_STRIDE] == 2 * L));
            CHECK(r.more[0].args[cp::DST] == tsr_dram_handle(1, 0x300000) + L && r.more[0].args[cp::SRC] == tsr_dram_handle(1, 0x200000) &&
                  r.more[0].args[cp::ROW_LINES] == L && r.more[0].args[cp::ROWS] == (uint32_t) T);
        }
        ggml_tensor * odd = c.f32(40, 2, 0x100000, "odd");
        ggml_tensor * cat = ggml_concat(c.ctx, odd, odd, 0);
        cat->data = fake_at(0x300000);
        CHECK(!tsr_build_supports(env, cat, &why));                    // rows that end inside a line
    }
    (void) why;
}

// ---- drift guard between the two encoders (SW-102) ----
// The ggml backend lowers a node with tsr_lower_m7; the graph runtime (PyTorch) encodes the same op from handles and shapes
// with tsr_k_* (tsr-kinds.cpp). Both must write the same kind and argument words, and the same preload entries. Each case
// builds the ggml node on fake addresses, lowers it, builds the tsr_kd_* descriptor from the same handles and shapes, encodes
// it and compares. Two forms differ by design and are compared where they coincide: ROPE with the ATAB table (the runtime's
// form; the ggml path uses the angle recurrence, TS) is compared in the recurrence form; MUL_MAT is not lowered by
// tsr_lower_m7 (the backend tiles it with tsr-lower and the builder), so its words are not compared here.
static tsr_kenv kenv_of(const tsr_build_env & env) {
    tsr_kenv k;
    k.cfg = env.cfg;
    k.pl = env.pl;
    k.num_ch = env.num_ch;
    return k;
}

static bool same_record(const char * what, const tsr_rec & a, const tsr_rec & b) {
    bool ok = a.kind == b.kind && a.n_args == b.n_args && a.pre.size() == b.pre.size() && a.kv_plane == b.kv_plane &&
              a.kv_idx_src == b.kv_idx_src && a.kv_idx_n == b.kv_idx_n && a.more.size() == b.more.size();
    for (uint32_t i = 0; ok && i < a.n_args; ++i) {
        if (a.args[i] != b.args[i]) {
            fprintf(stderr, "  %s: word %u: ggml %u (0x%x), kinds %u (0x%x)\n", what, i, a.args[i], a.args[i], b.args[i], b.args[i]);
            ok = false;
        }
    }
    for (size_t i = 0; ok && i < a.pre.size(); ++i) {
        if (a.pre[i].word != b.pre[i].word || a.pre[i].src != b.pre[i].src || a.pre[i].bytes != b.pre[i].bytes) {
            fprintf(stderr, "  %s: preload entry %zu differs\n", what, i);
            ok = false;
        }
    }
    if (!ok) {
        fprintf(stderr, "  %s: kind %u / %u, %u / %u words, %zu / %zu preload entries\n", what, a.kind, b.kind, a.n_args, b.n_args,
                a.pre.size(), b.pre.size());
    }
    return ok;
}

static tsr_k_rows rows_at(uint64_t off, uint32_t stride_lines) {
    return { tsr_dram_handle(1, off), stride_lines };
}

static void test_encoders_agree() {
    fake_kv kv;
    kv.add("cache_k_l0", TSR_KV_K, 128, 256, 0x40000000);
    kv.add("cache_v_l0", TSR_KV_V, 128, 256, 0x40100000);
    const tsr_build_env env = fake_env(&kv);
    const tsr_kenv ke = kenv_of(env);
    std::string why;
    tsr_rec g, k;
    const int64_t n = 256, rows = 3;
    const uint32_t L = tsr_k_lines((uint64_t) n);
    auto lower = [&](ggml_tensor * node, ggml_tensor * fused = nullptr) {
        CHECK(tsr_lower_m7(env, false, node, fused, &g, &why));
    };
    // ADD / MUL: b is one row for every row; b with its own rows (period 3)
    for (int mul = 0; mul < 2; ++mul) {
        for (int64_t bp : { 1, 3 }) {
            gctx c;
            ggml_tensor * a = c.f32(n, rows, 0x100000, "a");
            ggml_tensor * b = c.f32(n, bp, 0x110000, "b");
            ggml_tensor * y = mul ? ggml_mul(c.ctx, a, b) : ggml_add(c.ctx, a, b);
            y->data = fake_at(0x120000);
            lower(y);
            tsr_kd_ew d;
            d.kind = mul ? opl::K_MUL : opl::K_ADD;
            d.dst = rows_at(0x120000, L);
            d.a = rows_at(0x100000, L);
            d.b = rows_at(0x110000, L);
            d.n = (uint32_t) n;
            d.rows = (uint32_t) rows;
            d.b_period = (uint32_t) bp;
            CHECK(tsr_k_add(ke, d, &k, &why));
            CHECK(same_record(mul ? "MUL" : "ADD", g, k));
        }
    }
    {   // SCALE, without and with a bias
        for (float bias : { 0.0f, 0.25f }) {
            gctx c;
            ggml_tensor * x = c.f32(n, rows, 0x100000, "x");
            ggml_tensor * y = ggml_scale_bias(c.ctx, x, 0.5f, bias);
            y->data = fake_at(0x120000);
            lower(y);
            tsr_kd_scale d;
            d.dst = rows_at(0x120000, L);
            d.src = rows_at(0x100000, L);
            d.n = (uint32_t) n;
            d.rows = (uint32_t) rows;
            d.s = 0.5f;
            d.b = bias;
            CHECK(tsr_k_scale(ke, d, &k, &why));
            CHECK(same_record("SCALE", g, k));
        }
    }
    {   // RMS_NORM alone and with the weight multiplication folded in
        for (int w = 0; w < 2; ++w) {
            gctx c;
            ggml_tensor * x = c.f32(n, rows, 0x100000, "x");
            ggml_tensor * y = ggml_rms_norm(c.ctx, x, 1e-5f);
            y->data = fake_at(0x120000);
            ggml_tensor * wt = c.f32(n, 1, 0x130000, "w");
            ggml_tensor * ym = ggml_mul(c.ctx, y, wt);
            ym->data = fake_at(0x140000);
            lower(y, w ? ym : nullptr);
            tsr_kd_rms d;
            d.dst = rows_at(w ? 0x140000 : 0x120000, L);
            d.src = rows_at(0x100000, L);
            d.n = (uint32_t) n;
            d.rows = (uint32_t) rows;
            d.eps = 1e-5f;
            d.weight = w ? tsr_dram_handle(1, 0x130000) : opl::HANDLE_NONE;
            d.w_period = 1;
            CHECK(tsr_k_rms_norm(ke, d, &k, &why));
            CHECK(same_record(w ? "RMS_NORM * w" : "RMS_NORM", g, k));
        }
    }
    {   // GLU: both variants
        for (int geglu = 0; geglu < 2; ++geglu) {
            gctx c;
            ggml_tensor * gate = c.f32(n, rows, 0x100000, "gate");
            ggml_tensor * up = c.f32(n, rows, 0x110000, "up");
            ggml_tensor * y = ggml_glu_split(c.ctx, gate, up, geglu ? GGML_GLU_OP_GEGLU : GGML_GLU_OP_SWIGLU);
            y->data = fake_at(0x120000);
            lower(y);
            tsr_kd_glu d;
            d.dst = rows_at(0x120000, L);
            d.gate = rows_at(0x100000, L);
            d.up = rows_at(0x110000, L);
            d.n = (uint32_t) n;
            d.rows = (uint32_t) rows;
            d.variant = geglu ? opl::glu::GEGLU16 : opl::glu::SWIGLU;
            CHECK(tsr_k_glu(ke, d, &k, &why));
            CHECK(same_record("GLU", g, k));
        }
    }
    {   // UNARY
        const std::pair<ggml_unary_op, uint32_t> fns[] = { { GGML_UNARY_OP_SILU, opl::unary::SILU },
                                                           { GGML_UNARY_OP_TANH, opl::unary::TANH },
                                                           { GGML_UNARY_OP_SIGMOID, opl::unary::SIGMOID },
                                                           { GGML_UNARY_OP_GELU, opl::unary::GELU16 } };
        for (const auto & f : fns) {
            gctx c;
            ggml_tensor * x = c.f32(n, rows, 0x100000, "x");
            ggml_tensor * y = ggml_unary(c.ctx, x, f.first);
            y->data = fake_at(0x120000);
            lower(y);
            tsr_kd_unary d;
            d.dst = rows_at(0x120000, L);
            d.src = rows_at(0x100000, L);
            d.n = (uint32_t) n;
            d.rows = (uint32_t) rows;
            d.func = f.second;
            CHECK(tsr_k_unary(ke, d, &k, &why));
            CHECK(same_record("UNARY", g, k));
        }
    }
    {   // ROPE, NEOX, the angle recurrence (no table)
        gctx c;
        const int64_t D = 64, H = 4, T = 3;
        ggml_tensor * x = c.f32(D, H, 0x100000, "x", T);
        ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, T);
        pos->data = fake_at(0x200000);
        ggml_tensor * y = ggml_rope_ext(c.ctx, x, pos, nullptr, (int) D, GGML_ROPE_TYPE_NEOX, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        y->data = fake_at(0x300000);
        lower(y);
        tsr_kd_rope d;
        d.dst = rows_at(0x300000, (uint32_t) (H * D / 16));
        d.src = rows_at(0x100000, (uint32_t) (H * D / 16));
        d.n_heads = (uint32_t) H;
        d.head_dim = d.n_dims = (uint32_t) D;
        d.T = (uint32_t) T;
        d.pos_src = tsr_dram_handle(1, 0x200000);
        d.neox = true;
        d.freq_base = 1e6f;
        CHECK(tsr_k_rope(ke, d, &k, &why));
        CHECK(same_record("ROPE", g, k));
    }
    {   // CPY, f32 to f32
        gctx c;
        ggml_tensor * x = c.f32(n, rows, 0x100000, "x");
        ggml_tensor * dst = c.f32(n, rows, 0x120000, "dst");
        ggml_tensor * y = ggml_cpy(c.ctx, x, dst);
        y->data = dst->data;
        lower(y);
        tsr_kd_cpy d;
        d.dst = rows_at(0x120000, L);
        d.src = rows_at(0x100000, L);
        d.row_lines = L;
        d.rows = (uint32_t) rows;
        CHECK(tsr_k_cpy(ke, d, &k, &why));
        CHECK(same_record("CPY", g, k));
    }
    {   // SET_ROWS into the K and the V plane, then FLASH_ATTN over them
        gctx c;
        const int64_t T = 2, D = 64, E = 128;
        tsr_k_kv geom;
        CHECK(tsr_k_kv_geom((uint32_t) E, 256, 4, &geom, &why));
        ggml_tensor * ck = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, 256, 1);
        ggml_set_name(ck, "cache_k_l0");
        ck->data = fake_at(0x1000000);
        ggml_tensor * cv = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q8_0, E, 256, 1);
        ggml_set_name(cv, "cache_v_l0");
        cv->data = fake_at(0x1100000);
        ggml_tensor * ksrc = c.f32(E, T, 0x400000, "kcur");
        ggml_tensor * vsrc = c.f32(E, T, 0x410000, "vcur");
        ggml_tensor * kidx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, T);
        kidx->data = fake_at(0x500000);
        ggml_tensor * vidx = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I64, T);
        vidx->data = fake_at(0x500100);
        for (int v = 0; v < 2; ++v) {
            ggml_tensor * sr = ggml_set_rows(c.ctx, v ? cv : ck, v ? vsrc : ksrc, v ? vidx : kidx);
            lower(sr);
            tsr_kd_set_rows d;
            d.src = rows_at(v ? 0x410000 : 0x400000, tsr_k_lines((uint64_t) E));
            d.n_rows = (uint32_t) T;
            d.kv = geom;
            d.which = v ? opl::setrows::WHICH_V : opl::setrows::WHICH_K;
            d.plane = (uint32_t) ((v ? 0x40100000u : 0x40000000u) / 64);
            d.idx_src = tsr_dram_handle(1, v ? 0x500100 : 0x500000);
            CHECK(tsr_k_set_rows_kv(ke, d, &k, &why));
            CHECK(same_record(v ? "SET_ROWS V" : "SET_ROWS K", g, k));
        }
        ggml_tensor * q = c.f32(D, 4, 0x600000, "q", T);
        const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, D), es = ggml_row_size(GGML_TYPE_Q8_0, E);
        ggml_tensor * kview = ggml_view_4d(c.ctx, ck, D, 2, 256, 1, rs, es, es * 256, 0);
        ggml_tensor * vview = ggml_view_4d(c.ctx, cv, D, 2, 256, 1, rs, es, es * 256, 0);
        ggml_tensor * mask = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, 256, T);
        ggml_set_name(mask, "attn_inp_kq_mask");
        mask->data = fake_at(0x700000);
        ggml_tensor * fa = ggml_flash_attn_ext(c.ctx, ggml_permute(c.ctx, q, 0, 2, 1, 3), ggml_permute(c.ctx, kview, 0, 2, 1, 3),
                                               ggml_permute(c.ctx, vview, 0, 2, 1, 3), mask, 0.125f, 0.0f, 0.0f);
        fa->data = fake_at(0x800000);
        lower(fa);
        tsr_kd_flash_attn d;
        d.dst = rows_at(0x800000, (uint32_t) (4 * D / 16));
        d.q = rows_at(0x600000, (uint32_t) (4 * D / 16));
        d.n_kv = 256;
        d.D = (uint32_t) D;
        d.n_head = 4;
        d.n_head_kv = 2;
        d.T = (uint32_t) T;
        d.scale = 0.125f;
        d.kv = geom;
        d.k_plane = 0x40000000u / 64;
        d.v_plane = 0x40100000u / 64;
        d.msum_h = tsr_dram_handle(1, 0x3F000000);       // what fake_env's fa_mask names
        d.mask_h = tsr_dram_handle(1, 0x3E000000);
        CHECK(tsr_k_flash_attn(ke, d, &k, &why));
        CHECK(same_record("FLASH_ATTN", g, k));
    }
}

// TSR_KINDS (tsr_kinds_parse): m6, all, additions and removals from left to right, NOP and JOIN always
// kept, and the words it refuses.
// ---------------------------------------------------------------------------------------------
// The Qwen4 groups (SW-122, SW-123): graphs shaped as llama.cpp's qwen4exp builds them (build_hc_mix, build_hc_combine, build_ple)
// ---------------------------------------------------------------------------------------------
// The split of a scheduler: a view of the graph's nodes [i0, i1) that shares its use counts (ggml_graph_view, which ggml-base does not export).
static ggml_cgraph q4_graph_view(ggml_cgraph * g, int i0, int i1) {
    ggml_cgraph v = *g;
    v.size = 0;
    v.n_nodes = i1 - i0;
    v.n_leafs = 0;
    v.nodes = g->nodes + i0;
    v.grads = nullptr;
    v.grad_accs = nullptr;
    v.leafs = nullptr;
    v.uid = 0;
    return v;
}
static uint64_t g_q4_bump = 0x1000000;
static ggml_tensor * q4_at(ggml_tensor * t) {                // a node of the graph gets its own lines of fake device memory; views keep their base's
    if (t->view_src == nullptr && t->data == nullptr) {
        t->data = fake_at(g_q4_bump);
        g_q4_bump += (ggml_nbytes(t) + 127) / 64 * 64;
    }
    return t;
}
static ggml_tensor * q4_leaf(gctx * c, int64_t n0, int64_t n1, const char * name, int64_t n2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(c->ctx, GGML_TYPE_F32, n0, n1, n2);
    ggml_set_name(t, name);
    return q4_at(t);
}
static uint32_t q4_h(const ggml_tensor * t) { return tsr_dram_handle(1, (uint64_t) ((const char *) t->data - (const char *) FAKE)); }
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

struct q4_mix_opts {
    int64_t n = 256, hc = 4, n_lo = 64, T = 1;
    ggml_type wtype = GGML_TYPE_F32;
    bool read_rms = false;           // another node reads the RMS_NORM's result
    bool read_product = false;       // another node reads the whole product of the down matrix (not through the two views)
    bool read_up = false;            // another node reads the gate
    bool bad_scale = false;          // the SCALE is not 1/hc... as a bias: SCALE with a bias
    bool no_inject = false;          // down matrix of n_lo rows (the final mixer's form: not a group)
    float pre = 0.0f;                // the scale of the DSV4_HC_PRE node (0: 1/hc; llama.cpp passes 1/hc, a test takes another so that the two scales can be told apart)
    float eps = 1e-6f;               // the RMS_NORM's epsilon (the record carries it)
    int hazard = 0;                  // a node between the members and the head whose result lies on: 1 x, 2 the down weight, 3 the product, 4 the mixed row
                                     // (the mixer); 5 the block's output, 6 the inject words, 7 the combined streams (the combine)
    bool gate_view = false;          // the head reads the gate through a VIEW of the matrix product, not a RESHAPE
    bool read_inj = false;           // the last node of the graph reads the inject words (the crop of the last layer is such a reader)
    bool extra_last = false;         // the node that reads a member is the last of the graph (a split that does not hold it)
    bool hz_alias = false;           // the hazard node's result lies on its target's bytes (the allocator reuses the memory of dead tensors); else elsewhere
    int64_t crop = 0;                // the last layer's crop: the combine takes this many rows of the inject words, the block output and the residual (GET_ROWS by ids)
};
struct q4_mix {
    ggml_tensor * x, * gamma, * wd, * wu, * rms, * mul, * down, * sc, * lo, * inj, * silu, * up, * pre, * sig, * w, * post, * blk, * extra = nullptr;
    ggml_tensor * ids = nullptr, * gr = nullptr, * blk_c = nullptr, * x_c = nullptr;      // the crop
    ggml_cgraph * g;
    int ipre, irms, imul, idown, isc, isilu, iup, isig, iw, ipost, igr = -1;
};
static void make_q4_mix(gctx * c, const q4_mix_opts & o, q4_mix * out) {
    q4_mix & m = *out;
    const int64_t n = o.n, hc = o.hc, nt = o.T, n_dn = o.n_lo + (o.no_inject ? 0 : hc);
    m.x = q4_leaf(c, n, hc, "x", nt);
    m.gamma = q4_leaf(c, n, hc, "gamma");
    ggml_tensor * wd = ggml_new_tensor_2d(c->ctx, o.wtype, hc * n, n_dn);
    ggml_tensor * wu = ggml_new_tensor_2d(c->ctx, o.wtype, o.n_lo, hc * n);
    wd->data = fake_at(0x30000000);
    wu->data = fake_at(0x38000000);
    m.wd = wd;
    m.wu = wu;
    m.rms = q4_at(ggml_rms_norm(c->ctx, m.x, o.eps));
    m.mul = q4_at(ggml_mul(c->ctx, m.rms, m.gamma));
    ggml_tensor * xn2 = ggml_reshape_2d(c->ctx, m.mul, hc * n, nt);
    m.down = q4_at(ggml_mul_mat(c->ctx, wd, xn2));
    m.sc = q4_at(ggml_scale_bias(c->ctx, m.down, 1.0f / (float) hc, o.bad_scale ? 0.5f : 0.0f));
    m.lo = ggml_view_2d(c->ctx, m.sc, o.n_lo, nt, m.sc->nb[1], 0);
    m.inj = o.no_inject ? nullptr : ggml_view_2d(c->ctx, m.sc, hc, nt, m.sc->nb[1], (size_t) o.n_lo * 4);
    m.silu = q4_at(ggml_silu(c->ctx, m.lo));
    m.up = q4_at(ggml_mul_mat(c->ctx, wu, m.silu));
    ggml_tensor * gate3 = o.gate_view ? ggml_view_3d(c->ctx, m.up, n, hc, nt, (size_t) n * 4, (size_t) hc * n * 4, 0) : ggml_reshape_3d(c->ctx, m.up, n, hc, nt);
    m.pre = q4_at(ggml_dsv4_hc_pre_gated(c->ctx, ggml_reshape_3d(c->ctx, xn2, n, hc, nt), gate3, o.pre != 0.0f ? o.pre : 1.0f / (float) hc));
    m.blk = q4_at(ggml_scale(c->ctx, m.pre, 0.5f));          // the block (attention or MoE) stands in as one op
    m.sig = m.w = m.post = nullptr;
    ggml_tensor * tail = m.blk;
    if (!o.no_inject) {
        ggml_tensor * inj_src = m.inj, * blk = m.blk, * res = m.x;
        if (o.crop > 0) {                                    // GET_ROWS of the inject view, of the block output and of the residual by the output ids
            m.ids = ggml_new_tensor_1d(c->ctx, GGML_TYPE_I32, o.crop);
            ggml_set_name(m.ids, "out_ids");
            m.ids->flags |= GGML_TENSOR_FLAG_INPUT;
            q4_at(m.ids);
            m.gr = q4_at(ggml_get_rows(c->ctx, m.inj, m.ids));
            m.blk_c = q4_at(ggml_get_rows(c->ctx, m.blk, m.ids));
            m.x_c = q4_at(ggml_reshape_3d(c->ctx, q4_at(ggml_get_rows(c->ctx, ggml_reshape_2d(c->ctx, m.x, hc * n, nt), m.ids)), n, hc, o.crop));
            inj_src = m.gr;
            blk = m.blk_c;
            res = m.x_c;
        }
        m.sig = q4_at(ggml_sigmoid(c->ctx, inj_src));
        m.w = q4_at(ggml_scale(c->ctx, m.sig, 2.0f));
        m.post = q4_at(ggml_dsv4_hc_post(c->ctx, blk, res, m.w, nullptr));
        tail = m.post;
    }
    m.g = ggml_new_graph(c->ctx);
    if (o.hazard != 0) {                                      // the graph's order: the members before the hazard node, the head and the rest after it
        ggml_tensor * hz = ggml_scale(c->ctx, q4_leaf(c, 16, 1, "hz_in"), 1.0f);
        const ggml_tensor * target = o.hazard == 1 ? m.x : o.hazard == 2 ? m.wd : o.hazard == 3 ? m.sc : o.hazard == 4 ? m.pre : o.hazard == 5 ? m.blk :
                                     o.hazard == 6 ? m.inj : m.post;
        if (o.hazard <= 2) {
            ggml_build_forward_expand(m.g, m.mul);
        } else if (o.hazard <= 4) {
            ggml_build_forward_expand(m.g, m.sc);
        } else {
            ggml_build_forward_expand(m.g, m.blk);
            ggml_build_forward_expand(m.g, m.w);
        }
        hz->data = o.hz_alias ? target->data : fake_at(0x70000000 + 0x1000u * (uint64_t) o.hazard);
        ggml_build_forward_expand(m.g, hz);
    }
    if (o.read_rms) {
        m.extra = q4_at(ggml_scale(c->ctx, m.rms, 3.0f));
        if (!o.extra_last) ggml_build_forward_expand(m.g, m.extra);
    }
    if (o.read_product) {
        m.extra = q4_at(ggml_scale(c->ctx, m.sc, 3.0f));
        ggml_build_forward_expand(m.g, m.extra);
    }
    if (o.read_up) {
        m.extra = q4_at(ggml_scale(c->ctx, m.up, 3.0f));
        ggml_build_forward_expand(m.g, m.extra);
    }
    ggml_build_forward_expand(m.g, tail);
    if (o.read_rms && o.extra_last) ggml_build_forward_expand(m.g, m.extra);
    if (o.read_inj) {
        m.extra = q4_at(ggml_scale(c->ctx, m.inj, 3.0f));
        ggml_build_forward_expand(m.g, m.extra);
    }
    m.ipre = node_index(m.g, m.pre);
    m.irms = node_index(m.g, m.rms);
    m.imul = node_index(m.g, m.mul);
    m.idown = node_index(m.g, m.down);
    m.isc = node_index(m.g, m.sc);
    m.isilu = node_index(m.g, m.silu);
    m.iup = node_index(m.g, m.up);
    m.isig = m.sig != nullptr ? node_index(m.g, m.sig) : -1;
    m.iw = m.w != nullptr ? node_index(m.g, m.w) : -1;
    m.ipost = m.post != nullptr ? node_index(m.g, m.post) : -1;
    m.igr = m.gr != nullptr ? node_index(m.g, m.gr) : -1;
}

static void test_qwen4_hc_groups() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    tsr_rec r;
    namespace hm = opl::hcmix;
    namespace hp = opl::hcpost;
    // the Qwen4 shapes (n_embd 2048, N_LO 256, N 260 and K 8192), a small one, a weight in each of the formats, with and without prefill tokens
    int variant = 0;
    for (q4_mix_opts base : { q4_mix_opts{ 2048, 4, 256, 1, GGML_TYPE_Q8_0 }, q4_mix_opts{ 256, 4, 64, 1, GGML_TYPE_F32 },
                              q4_mix_opts{ 256, 3, 32, 1, GGML_TYPE_Q8_0 } }) {
        base.pre = variant == 1 ? 0.3f : 0.0f;
        base.eps = variant == 1 ? 1e-5f : variant == 2 ? 1e-7f : 1e-6f;       // the epsilon is the RMS_NORM's own
        variant++;
        const float s_pre = base.pre != 0.0f ? base.pre : 1.0f / (float) base.hc;
        gctx c;
        q4_mix m;
        make_q4_mix(&c, base, &m);
        const int64_t n = base.n, hc = base.hc;
        tsr_hc_mix_group mx;
        CHECK(tsr_hc_mix_match(m.g, m.ipre, &mx));
        CHECK(tsr_graph_hc_bytes(m.g) == 0);                    // one token: no area (the mixer's inject words are the product's own rows)
        CHECK(mx.pre == m.ipre && mx.rms == m.irms && mx.mul == m.imul && mx.mm_down == m.idown && mx.scale == m.isc && mx.silu == m.isilu &&
              mx.mm_up == m.iup);
        const uint32_t fmt_up = base.n_lo % 256 == 0 ? TSR_FMT_Q4_K : TSR_FMT_Q8_0;      // Q4_K blocks are 256 values
        CHECK(tsr_lower_hc_mix(env, false, m.g, mx, { TSR_FMT_Q8_0, 0x1000u }, { fmt_up, 0x2000u }, &r, &why));
        if (r.kind != opl::K_HC_MIX) fprintf(stderr, "  n %lld hc %lld n_lo %lld: %s\n", (long long) n, (long long) hc, (long long) base.n_lo, why.c_str());
        CHECK(r.kind == opl::K_HC_MIX && r.n_args == hm::NARGS && r.more.empty());
        // the words, from the tensors' addresses
        CHECK(r.args[hm::DST] == q4_h(m.pre) && r.args[hm::X] == q4_h(m.x) && r.args[hm::X_STRIDE] == (uint32_t) (hc * n / 16) &&
              r.args[hm::W_NORM] == q4_h(m.gamma) && r.args[hm::EPS] == f32_bits(base.eps));
        CHECK(r.args[hm::W_DOWN] == 0x1000u && r.args[hm::FMT_DOWN] == (uint32_t) TSR_FMT_Q8_0 && r.args[hm::N_DOWN] == (uint32_t) (base.n_lo + hc) &&
              r.args[hm::W_UP] == 0x2000u && r.args[hm::FMT_UP] == fmt_up && r.args[hm::N_LO] == (uint32_t) base.n_lo);
        CHECK(r.args[hm::INJ] == q4_h(m.sc) + (uint32_t) (base.n_lo / 16) && r.args[hm::INJ_STRIDE] == 1u);
        CHECK(r.args[hm::S_DOWN] == f32_bits(1.0f / (float) hc) && r.args[hm::S_PRE] == f32_bits(s_pre) &&
              r.args[hm::INV_N] == f32_bits(1.0f / (float) n));
        CHECK(r.args[hm::N_EMBD] == (uint32_t) n && r.args[hm::HC] == (uint32_t) hc && r.args[hm::T] == 1u && r.args[hm::FLAGS] == 0u);
        CHECK(r.args[hm::GATE] == opl::HANDLE_NONE && r.args[hm::W_DOWN_LO] == opl::HANDLE_NONE && r.args[hm::W_UP_LO] == opl::HANDLE_NONE);
        // the record through the framework-free encoder
        tsr_kd_hc_mix d{};
        d.dst = { r.args[hm::DST], r.args[hm::DST_STRIDE] };
        d.x = { r.args[hm::X], r.args[hm::X_STRIDE] };
        d.inj = { r.args[hm::INJ], r.args[hm::INJ_STRIDE] };
        d.w_norm = r.args[hm::W_NORM];
        d.eps = base.eps;
        d.w_down = 0x1000u;
        d.w_up = 0x2000u;
        d.fmt_down = TSR_FMT_Q8_0;
        d.fmt_up = fmt_up;
        d.n_embd = (uint32_t) n;
        d.hc = (uint32_t) hc;
        d.n_lo = (uint32_t) base.n_lo;
        d.T = 1;
        d.s_down = 1.0f / (float) hc;
        d.s_pre = s_pre;
        tsr_rec e2;
        CHECK(tsr_k_hc_mix(kenv_of(env), d, &e2, &why));
        if (e2.kind != opl::K_HC_MIX) {
            fprintf(stderr, "  encoder: %s; words:", why.c_str());
            for (uint32_t q = 0; q < hm::NARGS; ++q) fprintf(stderr, " %u:%x", q, r.args[q]);
            fprintf(stderr, "\n");
        }
        CHECK(same_record("HC_MIX", r, e2));
        // the fusion: the members are into the head, and the weights' types decide whether the group is taken
        tsr_fusion f = tsr_build_fusion(env, m.g);
        CHECK(f.hc_mix_of[m.ipre] == 0 && f.hc_mixes.size() == 1);
        for (int k : { m.irms, m.imul, m.idown, m.isc, m.isilu, m.iup }) CHECK(f.into[k] == m.ipre);
        CHECK(f.hc_post_of[m.ipost] == 0 && f.into[m.isig] == m.ipost && f.into[m.iw] == m.ipost);
        tsr_build_env off = env;
        off.kinds &= ~(1ull << opl::K_HC_MIX);
        f = tsr_build_fusion(off, m.g);
        CHECK(f.hc_mix_of[m.ipre] < 0 && f.into[m.idown] != m.ipre && f.hc_post_of[m.ipost] == 0);
        off.kinds &= ~(1ull << opl::K_HC_POST);
        f = tsr_build_fusion(off, m.g);
        CHECK(f.hc_post_of[m.ipost] < 0 && f.into[m.isig] < 0);
        // the combine
        tsr_hc_post_group po;
        CHECK(tsr_hc_post_match(m.g, m.ipost, &po) && po.sigmoid == m.isig && po.scale == m.iw);
        CHECK(tsr_lower_hc_post(env, false, m.g, po, &r, &why));
        CHECK(r.kind == opl::K_HC_POST && r.n_args == hp::NARGS && r.args[hp::DST] == q4_h(m.post) && r.args[hp::RES] == q4_h(m.x) &&
              r.args[hp::X] == q4_h(m.blk) && r.args[hp::INJ] == q4_h(m.inj) &&
              r.args[hp::N_EMBD] == (uint32_t) n && r.args[hp::HC] == (uint32_t) hc && r.args[hp::T] == 1u && r.args[hp::S_POST] == f32_bits(2.0f) &&
              r.args[hp::FLAGS] == 0u);
        // the node alone (w given): the standalone DSV4_HC_POST, and the gated DSV4_HC_PRE alone (PRE_ONLY)
        CHECK(tsr_build_supports(env, m.post, &why));
        CHECK(tsr_lower_m7(env, false, m.post, nullptr, &r, &why) && r.kind == opl::K_HC_POST && r.args[hp::FLAGS] == hp::FLAG_POST &&
              r.args[hp::INJ] == q4_h(m.w));
        CHECK(tsr_build_supports(env, m.pre, &why));
        CHECK(tsr_lower_m7(env, false, m.pre, nullptr, &r, &why) && r.kind == opl::K_HC_MIX && r.args[hm::FLAGS] == hm::FLAG_PRE_ONLY &&
              r.args[hm::X] == q4_h(m.mul) && r.args[hm::GATE] == q4_h(m.up) && r.args[hm::W_NORM] == opl::HANDLE_NONE &&
              r.args[hm::W_DOWN] == opl::HANDLE_NONE && r.args[hm::INJ] == opl::HANDLE_NONE && r.args[hm::S_PRE] == f32_bits(s_pre));
        tsr_kd_hc_mix p{};
        p.mode = hm::FLAG_PRE_ONLY;
        p.dst = { r.args[hm::DST], r.args[hm::DST_STRIDE] };
        p.x = { r.args[hm::X], r.args[hm::X_STRIDE] };
        p.gate = { r.args[hm::GATE], r.args[hm::GATE_STRIDE] };
        p.n_embd = (uint32_t) n;
        p.hc = (uint32_t) hc;
        p.n_lo = 0;
        p.eps = 0.0f;
        p.s_down = 0.0f;
        p.T = 1;
        p.s_pre = s_pre;
        CHECK(tsr_k_hc_mix(kenv_of(env), p, &e2, &why));
        CHECK(same_record("HC_MIX PRE_ONLY", r, e2));
    }
    // what is not a group: the members have other readers, the product is read as a whole, a scale with a bias, the form without inject words
    for (int what = 0; what < 6; ++what) {
        gctx c;
        q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
        o.read_rms = what == 0;
        o.read_product = what == 1;
        o.read_up = what == 2;
        o.bad_scale = what == 3;
        o.no_inject = what == 4;
        o.gate_view = what == 5;
        q4_mix m;
        make_q4_mix(&c, o, &m);
        tsr_hc_mix_group mx;
        CHECK(!tsr_hc_mix_match(m.g, m.ipre, &mx));
        const tsr_fusion f = tsr_build_fusion(env, m.g);
        CHECK(f.hc_mix_of[m.ipre] < 0);
        CHECK(tsr_build_supports(env, m.pre, &why));            // the node alone is still on the device
    }
    // more than one token (SW-127): the product's rows are 1,040 bytes apart, so the mixer writes the inject words as one line per token into the
    // hyper-connection area and the combine reads them there. The members of both chains are accepted by their producers when both kinds are in the image.
    const uint32_t area_h = tsr_dram_handle(2, 0x4000000);
    for (q4_mix_opts shape : { q4_mix_opts{ 256, 4, 64, 1, GGML_TYPE_F32 }, q4_mix_opts{ 2048, 4, 256, 1, GGML_TYPE_Q8_0 } })
    for (int64_t T : { 2, 5, 8 }) {
        for (int64_t crop : { 0, 1, 2 }) {
            if (crop > T) continue;
            gctx c;
            q4_mix_opts o = shape;
            o.T = T;
            o.crop = crop;
            const int64_t sn = shape.n, snlo = shape.n_lo;
            q4_mix m;
            make_q4_mix(&c, o, &m);
            tsr_hc_mix_group mx;
            CHECK(tsr_hc_mix_match(m.g, m.ipre, &mx));
            // the size of the area (the backend takes it before it lowers the graph): two lines per token of the largest mixer or combine of more than
            // one token, so the whole graph, the split of the mixer alone and the split of the combine alone all name their own token count
            {
                const uint64_t line = TSR_LINE_BYTES;
                const int64_t tp = crop > 0 ? crop : T;                       // the tokens of the combine: the crop's rows
                ggml_cgraph v_pre = q4_graph_view(m.g, m.ipre, m.ipre + 1), v_post = q4_graph_view(m.g, m.ipost, m.ipost + 1);
                CHECK(tsr_graph_hc_bytes(m.g) == (uint64_t) T * 2u * line);
                CHECK(tsr_graph_hc_bytes(&v_pre) == (uint64_t) T * 2u * line);
                CHECK(tsr_graph_hc_bytes(&v_post) == (tp > 1 ? (uint64_t) tp * 2u * line : 0u));
            }
            const uint32_t fmt_up = snlo % 256 == 0 ? TSR_FMT_Q4_K : TSR_FMT_Q8_0;
            CHECK(tsr_lower_hc_mix(env, false, m.g, mx, { TSR_FMT_Q8_0, 0x1000u }, { fmt_up, 0x2000u }, &r, &why));
            CHECK(r.kind == opl::K_HC_MIX && r.args[hm::T] == (uint32_t) T && r.args[hm::X_STRIDE] == (uint32_t) (4 * sn / 16) &&
                  r.args[hm::DST_STRIDE] == (uint32_t) (sn / 16) && r.args[hm::INJ] == area_h && r.args[hm::INJ_STRIDE] == 1u &&
                  r.args[hm::N_DOWN] == (uint32_t) snlo + 4u && r.args[hm::FLAGS] == 0u);
            // the record through the framework-free encoder
            tsr_kd_hc_mix d{};
            d.dst = { r.args[hm::DST], r.args[hm::DST_STRIDE] };
            d.x = { r.args[hm::X], r.args[hm::X_STRIDE] };
            d.inj = { area_h, 1u };
            d.w_norm = r.args[hm::W_NORM];
            d.eps = 1e-6f;
            d.w_down = 0x1000u;
            d.w_up = 0x2000u;
            d.fmt_down = TSR_FMT_Q8_0;
            d.fmt_up = fmt_up;
            d.n_embd = (uint32_t) sn;
            d.hc = 4;
            d.n_lo = (uint32_t) snlo;
            d.T = (uint32_t) T;
            d.s_down = 0.25f;
            d.s_pre = 0.25f;
            tsr_rec e2;
            CHECK(tsr_k_hc_mix(kenv_of(env), d, &e2, &why));
            CHECK(same_record("HC_MIX T > 1", r, e2));
            // the groups form, with the crop as a member of neither (its own record) and the combine reading the lines after the view's
            const tsr_fusion f = tsr_build_fusion(env, m.g);
            CHECK(f.hc_mix_of[m.ipre] == 0 && f.hc_post_of[m.ipost] == 0 && f.into[m.isc] == m.ipre && f.into[m.isilu] == m.ipre &&
                  f.into[m.isig] == m.ipost && f.into[m.iw] == m.ipost);
            tsr_hc_post_group po;
            CHECK(tsr_hc_post_match(m.g, m.ipost, &po) && tsr_lower_hc_post(env, false, m.g, po, &r, &why));
            CHECK(r.kind == opl::K_HC_POST && r.args[hp::T] == (uint32_t) (crop > 0 ? crop : T) && r.args[hp::INJ_STRIDE] == 1u &&
                  r.args[hp::INJ] == area_h + (crop > 0 ? (uint32_t) T : 0u) && r.args[hp::FLAGS] == 0u && r.args[hp::X] == q4_h(crop > 0 ? m.blk_c : m.blk));
            // supports_op: the nodes that have no record of their own, and the crop's GET_ROWS (a record that picks the rows into the lines after the view's)
            CHECK(tsr_build_supports(env, m.silu, &why));
            CHECK(tsr_build_supports(env, m.sig, &why));
            CHECK(tsr_build_supports(env, m.w, &why));
            CHECK(tsr_build_supports(env, m.post, &why));
            CHECK(!tsr_lower_m7(env, false, m.silu, nullptr, &r, &why) && why.find("did not fuse") != std::string::npos);
            CHECK(!tsr_lower_m7(env, false, m.post, nullptr, &r, &why) && why.find("did not fuse") != std::string::npos);
            if (crop > 0) {
                CHECK(tsr_build_supports(env, m.gr, &why));
                CHECK(tsr_lower_m7(env, false, m.gr, nullptr, &r, &why) && r.kind == opl::K_GET_ROWS && r.args[opl::getrows::DST] == area_h + (uint32_t) T &&
                      r.args[opl::getrows::DST_STRIDE] == 1u && r.args[opl::getrows::SRC] == area_h && r.args[opl::getrows::SRC_STRIDE] == 1u &&
                      r.args[opl::getrows::N_IDS] == (uint32_t) crop && r.args[opl::getrows::ROW_LINES] == 1u && r.aux == (uint32_t) T);
            }
            // without a kind of the pair nothing of the chain is accepted: the members run on the CPU, which reads the product the SCALE wrote
            for (uint32_t k : { opl::K_HC_MIX, opl::K_HC_POST }) {
                tsr_build_env off = env;
                off.kinds &= ~(1ull << k);
                CHECK(!tsr_build_supports(off, m.silu, &why));
                CHECK(!tsr_build_supports(off, m.sig, &why));
                CHECK(!tsr_build_supports(off, m.post, &why));
                if (crop > 0) CHECK(!tsr_build_supports(off, m.gr, &why));
                const tsr_fusion fo = tsr_build_fusion(off, m.g);
                CHECK(fo.hc_mix_of[m.ipre] < 0 && fo.hc_post_of[m.ipost] < 0);
                CHECK(!tsr_lower_hc_mix(off, true, m.g, mx, { TSR_FMT_Q8_0, 0u }, { fmt_up, 0u }, &r, &why));
            }
            // a graph without the area (the backend could not take it): the groups do not form, and the build refuses
            tsr_build_env noarea = env;
            noarea.hc_area = nullptr;
            CHECK(!tsr_lower_hc_mix(noarea, false, m.g, mx, { TSR_FMT_Q8_0, 0u }, { fmt_up, 0u }, &r, &why));
        }
    }
    // the same ops at one token are lowered as before: the inject words at the product's line n_lo / 16, no area
    {
        gctx c;
        q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
        o.crop = 1;
        q4_mix m;
        make_q4_mix(&c, o, &m);
        CHECK(tsr_build_supports(env, m.gr, &why) && tsr_lower_m7(env, false, m.gr, nullptr, &r, &why) && r.kind == opl::K_GET_ROWS &&
              r.args[opl::getrows::SRC] != area_h);
        tsr_hc_mix_group mx;
        CHECK(tsr_hc_mix_match(m.g, m.ipre, &mx));
        CHECK(tsr_lower_hc_mix(env, false, m.g, mx, { TSR_FMT_Q8_0, 0x1000u }, { TSR_FMT_Q8_0, 0x2000u }, &r, &why) &&
              r.args[hm::INJ] == q4_h(m.sc) + 4u && r.args[hm::T] == 1u);
    }
    // a node between the members and the head whose result lies on what the record reads or writes is no group (the control: the same node elsewhere)
    for (int hz = 1; hz <= 7; ++hz) {
        for (int alias = 0; alias < 2; ++alias) {
            gctx c;
            q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
            o.hazard = hz;
            o.hz_alias = alias != 0;
            q4_mix m;
            make_q4_mix(&c, o, &m);
            tsr_hc_mix_group mx;
            tsr_hc_post_group po;
            if (hz <= 4) {
                CHECK(tsr_hc_mix_match(m.g, m.ipre, &mx) == (alias == 0));
                CHECK((tsr_build_fusion(env, m.g).hc_mix_of[m.ipre] >= 0) == (alias == 0));
            } else {
                CHECK(tsr_hc_post_match(m.g, m.ipost, &po) == (alias == 0));
                CHECK((tsr_build_fusion(env, m.g).hc_post_of[m.ipost] >= 0) == (alias == 0));
            }
        }
    }
    // the readers of a member are those of the whole graph, and a member is not an output: a graph view that holds the members but not the reader (the
    // reader is the last node), and an output
    for (int what = 0; what < 3; ++what) {
        gctx c;
        q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
        o.read_rms = what == 0;
        o.extra_last = true;
        q4_mix m;
        make_q4_mix(&c, o, &m);
        if (what == 1) ggml_set_output(m.up);
        if (what == 2) ggml_set_output(m.w);
        const bool cut = what == 0;
        ggml_cgraph view = q4_graph_view(m.g, 0, m.g->n_nodes - (cut ? 1 : 0));
        tsr_hc_mix_group mx;
        tsr_hc_post_group po;
        if (what == 2) {
            CHECK(!tsr_hc_post_match(&view, m.ipost, &po));
        } else {
            CHECK(!tsr_hc_mix_match(&view, m.ipre, &mx));      // the view alone would take the group: the reader or the output makes the difference
        }
        if (what == 0) CHECK(!tsr_hc_mix_match(m.g, m.ipre, &mx));      // and the whole graph, which holds the reader
    }
    {                                                          // the product: an output, a reader of the inject words that the split does not hold
        gctx c;
        q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
        q4_mix m;
        make_q4_mix(&c, o, &m);
        ggml_set_output(m.sc);
        tsr_hc_mix_group mx;
        CHECK(!tsr_hc_mix_match(m.g, m.ipre, &mx));
        gctx c2;
        o.read_inj = true;
        q4_mix m2;
        make_q4_mix(&c2, o, &m2);
        ggml_cgraph whole = q4_graph_view(m2.g, 0, m2.g->n_nodes), cut = q4_graph_view(m2.g, 0, m2.g->n_nodes - 1);
        CHECK(tsr_hc_mix_match(&whole, m2.ipre, &mx));         // a reader of the inject words is allowed: the record stores them
        CHECK(!tsr_hc_mix_match(&cut, m2.ipre, &mx));          // not when it is in another split
    }
    {                                                          // the control: the same view of a graph with no reader and no output
        gctx c;
        q4_mix_opts o = { 256, 4, 64, 1, GGML_TYPE_F32 };
        q4_mix m;
        make_q4_mix(&c, o, &m);
        ggml_cgraph view = q4_graph_view(m.g, 0, m.g->n_nodes);
        tsr_hc_mix_group mx;
        tsr_hc_post_group po;
        CHECK(tsr_hc_mix_match(&view, m.ipre, &mx) && tsr_hc_post_match(&view, m.ipost, &po));
    }
}

struct q4_ple {
    ggml_tensor * key, * query, * value, * kq, * sr, * s, * ab, * cl, * sq, * sgn, * msg, * sg, * v3, * rep, * gated, * extra = nullptr;
    ggml_cgraph * g;
};
// One operand of the dot product, as build_ple makes it: MUL(RMS_NORM(x [n, hc, T]), weight [n, hc]).
static ggml_tensor * q4_grouped_norm(gctx * c, int64_t n, int64_t hc, int64_t T, const char * name) {
    ggml_tensor * x = q4_leaf(c, n, hc, name, T), * w = q4_leaf(c, n, hc, "norm_weight");
    return q4_at(ggml_mul(c->ctx, q4_at(ggml_rms_norm(c->ctx, x, 1e-6f)), w));
}
// what: 1 another reader of the gate, 2 a clamp with another floor, 3 a clamp with a ceiling, 4 the sign of another SCALE; hz 1 .. 3: a node between the
// members and the head lies on the key, the value, the result (alias: on their bytes).
static void make_q4_ple(gctx * c, int64_t n, int64_t hc, int64_t T, int what, q4_ple * out, int hz = 0, bool alias = false) {
    q4_ple & p = *out;
    p.key = q4_grouped_norm(c, n, hc, T, "key");
    p.query = q4_grouped_norm(c, n, hc, T, "query");
    ggml_tensor * emb = q4_leaf(c, 64, T, "emb");
    ggml_tensor * wv = ggml_new_tensor_2d(c->ctx, GGML_TYPE_Q8_0, 64, n);
    wv->data = fake_at(0x30000000);
    p.value = q4_at(ggml_mul_mat(c->ctx, wv, emb));
    p.kq = q4_at(ggml_mul(c->ctx, p.key, p.query));
    p.sr = q4_at(ggml_sum_rows(c->ctx, p.kq));
    p.s = q4_at(ggml_scale(c->ctx, p.sr, 1.0f / sqrtf((float) n)));
    p.ab = q4_at(ggml_abs(c->ctx, p.s));
    p.cl = ggml_clamp(c->ctx, p.ab, what == 2 ? 1e-5f : 1e-6f, what == 3 ? 1.0f : INFINITY);     // in place: a view of the ABS
    p.sq = q4_at(ggml_sqrt(c->ctx, p.cl));
    ggml_tensor * s_sign = p.s;                                              // what 4: the sign of another SCALE of the same dot product
    if (what == 4) s_sign = q4_at(ggml_scale(c->ctx, p.sr, 1.0f / sqrtf((float) n)));
    p.sgn = q4_at(ggml_sgn(c->ctx, s_sign));
    p.msg = q4_at(ggml_mul(c->ctx, p.sgn, p.sq));
    p.sg = q4_at(ggml_sigmoid(c->ctx, p.msg));
    p.v3 = ggml_reshape_3d(c->ctx, p.value, n, 1, T);
    p.rep = q4_at(ggml_repeat_4d(c->ctx, p.v3, n, hc, T, 1));
    p.gated = q4_at(ggml_mul(c->ctx, p.rep, p.sg));
    p.g = ggml_new_graph(c->ctx);
    if (what == 1) {                                                         // another reader of the gate
        p.extra = q4_at(ggml_scale(c->ctx, p.sg, 3.0f));
        ggml_build_forward_expand(p.g, p.extra);
    }
    if (hz != 0) {
        ggml_build_forward_expand(p.g, p.rep);
        ggml_build_forward_expand(p.g, p.sg);
        ggml_tensor * node = ggml_scale(c->ctx, q4_leaf(c, 16, 1, "hz_in"), 1.0f);
        const ggml_tensor * target = hz == 1 ? p.key : hz == 2 ? p.rep : p.gated;
        node->data = alias ? target->data : fake_at(0x70000000 + 0x1000u * (uint64_t) hz);
        ggml_build_forward_expand(p.g, node);
    }
    ggml_build_forward_expand(p.g, p.gated);
}

// Element-wise nodes of the Gated DeltaNet layers of qwen4exp at T > 1 (SW-127): the sigmoid of the beta view of the merged beta / alpha product
// ([1, H, T, 1] with rows of H values one product row (2 H values) apart) and of the z view of the merged projection ([d, H, T, 1], rows of H d
// values one projection row apart) and the scale of such views: rows of the leading dimensions joined, each side with its own stride.
static void test_ew_joined_rows() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    tsr_rec r;
    for (int64_t T : { 2, 7, 16 }) {
        for (int64_t Hv : { 4, 8, 16, 32 }) {
            gctx c;
            ggml_tensor * ba = q4_leaf(&c, 2 * Hv, T, "ba");
            ggml_tensor * beta = ggml_view_4d(c.ctx, ba, 1, Hv, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
            ggml_tensor * sg = q4_at(ggml_sigmoid(c.ctx, beta));
            const bool rows_ok = (2 * Hv * 4) % 64 == 0 && (Hv * 4) % 64 == 0;       // the product's rows and the result's rows are whole lines
            CHECK(tsr_build_supports(env, sg, &why) == rows_ok);
            if (rows_ok) {
                CHECK(tsr_lower_m7(env, false, sg, nullptr, &r, &why) && r.kind == opl::K_UNARY && r.args[opl::unary::N] == (uint32_t) Hv &&
                      r.args[opl::unary::ROWS] == (uint32_t) T && r.args[opl::unary::SRC_STRIDE] == (uint32_t) (2 * Hv * 4 / 64) &&
                      r.args[opl::unary::DST_STRIDE] == (uint32_t) (Hv * 4 / 64) && r.args[opl::unary::SRC] == q4_h(ba));
            }
            ggml_tensor * sc = q4_at(ggml_scale(c.ctx, beta, 0.5f));
            CHECK(tsr_build_supports(env, sc, &why) == rows_ok);
            if (rows_ok) {
                CHECK(tsr_lower_m7(env, false, sc, nullptr, &r, &why) && r.kind == opl::K_SCALE && r.args[opl::scl::N] == (uint32_t) Hv &&
                      r.args[opl::scl::ROWS] == (uint32_t) T && r.args[opl::scl::SRC_STRIDE] == (uint32_t) (2 * Hv * 4 / 64));
            }
        }
        const int64_t d = 128, H = 8, n_qkv = 512;
        gctx c;
        ggml_tensor * qkvz = q4_leaf(&c, n_qkv + d * H, T, "qkvz");
        ggml_tensor * z = ggml_view_2d(c.ctx, qkvz, d * H, T, qkvz->nb[1], (size_t) n_qkv * 4);
        ggml_tensor * z2 = ggml_view_4d(c.ctx, z, d, H, T, 1, ggml_row_size(z->type, d), z->nb[1], z->nb[1] * T, 0);
        ggml_tensor * sg = q4_at(ggml_sigmoid(c.ctx, z2));
        CHECK(tsr_build_supports(env, sg, &why));
        CHECK(tsr_lower_m7(env, false, sg, nullptr, &r, &why) && r.kind == opl::K_UNARY && r.args[opl::unary::N] == (uint32_t) (d * H) &&
              r.args[opl::unary::ROWS] == (uint32_t) T && r.args[opl::unary::SRC_STRIDE] == (uint32_t) (qkvz->nb[1] / 64) &&
              r.args[opl::unary::DST_STRIDE] == (uint32_t) (d * H * 4 / 64) && r.args[opl::unary::SRC] == q4_h(qkvz) + (uint32_t) (n_qkv * 4 / 64));
        // a source whose product rows are not whole lines apart stays on the CPU
        ggml_tensor * odd = q4_leaf(&c, n_qkv + d * H + 4, T, "qkvz_odd");
        ggml_tensor * zo = ggml_view_2d(c.ctx, odd, d * H, T, odd->nb[1], (size_t) n_qkv * 4);
        ggml_tensor * zo2 = ggml_view_4d(c.ctx, zo, d, H, T, 1, ggml_row_size(zo->type, d), zo->nb[1], zo->nb[1] * T, 0);
        CHECK(!tsr_build_supports(env, q4_at(ggml_sigmoid(c.ctx, zo2)), &why));
    }
}

static void test_qwen4_ple_group() {
    fake_kv kv;
    const tsr_build_env env = fake_env(&kv);
    std::string why;
    tsr_rec r;
    namespace pg = opl::plegate;
    for (const int64_t n : { 2048, 256 }) {
        for (const int64_t T : { 1, 3, 16 }) {
            gctx c;
            q4_ple p;
            make_q4_ple(&c, n, 4, T, 0, &p);
            const int ig = node_index(p.g, p.gated);
            tsr_ple_gate_group gr;
            CHECK(tsr_ple_gate_match(p.g, ig, &gr));
            CHECK(gr.gated == ig && gr.mul_kq == node_index(p.g, p.kq) && gr.sum_rows == node_index(p.g, p.sr) && gr.scale == node_index(p.g, p.s) &&
                  gr.abs == node_index(p.g, p.ab) && gr.clamp == node_index(p.g, p.cl) && gr.sqrt == node_index(p.g, p.sq) &&
                  gr.sgn == node_index(p.g, p.sgn) && gr.mul_sg == node_index(p.g, p.msg) && gr.sigmoid == node_index(p.g, p.sg));
            CHECK(tsr_lower_ple_gate(env, false, p.g, gr, &r, &why));
            CHECK(r.kind == opl::K_PLE_GATE && r.n_args == pg::NARGS && r.more.empty());
            CHECK(r.args[pg::DST] == q4_h(p.gated) && r.args[pg::A] == q4_h(p.key) && r.args[pg::B] == q4_h(p.query) && r.args[pg::VALUE] == q4_h(p.rep) &&
                  r.args[pg::A_STRIDE] == (uint32_t) (4 * n / 16) && r.args[pg::B_STRIDE] == (uint32_t) (4 * n / 16) &&
                  r.args[pg::DST_STRIDE] == (uint32_t) (4 * n / 16) && r.args[pg::N] == (uint32_t) n && r.args[pg::HC] == 4u &&
                  r.args[pg::T] == (uint32_t) T && r.args[pg::SCALE] == f32_bits(1.0f / sqrtf((float) n)) &&
                  r.args[pg::CLAMP_MIN] == f32_bits(1e-6f) && r.args[pg::FLAGS] == 0u);
            tsr_kd_ple_gate d{};
            d.dst = { r.args[pg::DST], r.args[pg::DST_STRIDE] };
            d.a = { r.args[pg::A], r.args[pg::A_STRIDE] };
            d.b = { r.args[pg::B], r.args[pg::B_STRIDE] };
            d.value = { r.args[pg::VALUE], r.args[pg::VALUE_STRIDE] };
            d.n = (uint32_t) n;
            d.hc = 4;
            d.T = (uint32_t) T;
            d.scale = 1.0f / sqrtf((float) n);
            d.clamp_min = 1e-6f;
            tsr_rec e2;
            CHECK(tsr_k_ple_gate(kenv_of(env), d, &e2, &why));
            CHECK(same_record("PLE_GATE", r, e2));
            // the fusion takes the ten members; the nodes of the chain that have no record of their own are on the device (by their producers)
            tsr_fusion f = tsr_build_fusion(env, p.g);
            CHECK(f.ple_of[ig] == 0);
            for (const ggml_tensor * t : { p.kq, p.sr, p.s, p.ab, p.cl, p.sq, p.sgn, p.msg, p.sg }) CHECK(f.into[node_index(p.g, t)] == ig);
            CHECK(f.into[node_index(p.g, p.rep)] < 0);
            for (const ggml_tensor * t : { p.s, p.sr, p.ab, p.cl, p.sq, p.sgn, p.msg, p.sg, p.gated }) CHECK(tsr_build_supports(env, t, &why));
            tsr_build_env off = env;
            off.kinds &= ~(1ull << opl::K_PLE_GATE);
            f = tsr_build_fusion(off, p.g);
            CHECK(f.ple_of[ig] < 0);
            CHECK(!tsr_build_supports(off, p.sr, &why) && why.find("PLE_GATE") != std::string::npos);
            // a chain node that the group did not take cannot be lowered alone
            CHECK(!tsr_lower_m7(env, false, p.sr, nullptr, &r, &why) && why.find("PLE gate chain") != std::string::npos);
        }
    }
    // what is not the chain: another reader of the gate, a clamp with another floor (a different record word: the floor is read), a clamp with a ceiling,
    // a sign of another SCALE
    for (int what = 1; what < 5; ++what) {
        gctx c;
        q4_ple p;
        make_q4_ple(&c, 256, 4, 1, what, &p);
        const int ig = node_index(p.g, p.gated);
        tsr_ple_gate_group gr;
        if (what == 1 || what == 3 || what == 4) {
            CHECK(!tsr_ple_gate_match(p.g, ig, &gr));
        } else {
            CHECK(tsr_ple_gate_match(p.g, ig, &gr) && tsr_lower_ple_gate(env, false, p.g, gr, &r, &why) && r.args[pg::CLAMP_MIN] == f32_bits(1e-5f));
        }
        CHECK(tsr_build_fusion(env, p.g).ple_of[ig] < (what == 2 ? 1 : 0));
    }
    // a node between the members and the head whose result lies on what the record reads or writes is no group (the control: the same node elsewhere)
    for (int hz = 1; hz <= 3; ++hz) {
        for (int alias = 0; alias < 2; ++alias) {
            gctx c;
            q4_ple p;
            make_q4_ple(&c, 256, 4, 1, 0, &p, hz, alias != 0);
            const int ig = node_index(p.g, p.gated);
            tsr_ple_gate_group gr;
            CHECK(tsr_ple_gate_match(p.g, ig, &gr) == (alias == 0));
            CHECK((tsr_build_fusion(env, p.g).ple_of[ig] >= 0) == (alias == 0));
        }
    }
    // a member that the whole graph reads elsewhere, or an output: the view of the graph without the reader
    for (int what = 0; what < 2; ++what) {
        gctx c;
        q4_ple p;
        make_q4_ple(&c, 256, 4, 1, 0, &p);
        ggml_tensor * extra = nullptr;
        if (what == 0) {
            extra = q4_at(ggml_scale(c.ctx, p.ab, 3.0f));
            ggml_build_forward_expand(p.g, extra);
        } else {
            ggml_set_output(p.sr);
        }
        ggml_cgraph view = q4_graph_view(p.g, 0, p.g->n_nodes - (what == 0 ? 1 : 0));
        tsr_ple_gate_group gr;
        CHECK(!tsr_ple_gate_match(&view, node_index(p.g, p.gated), &gr));
    }
    // the value of a split cut after the REPEAT: the scheduler's copy of it, and no other leaf; a REPEAT along the streams of [n, 1, T] only
    {
        gctx c;
        q4_ple p;
        make_q4_ple(&c, 256, 4, 1, 0, &p);
        const int ig = node_index(p.g, p.gated);
        tsr_ple_gate_group gr;
        CHECK(tsr_ple_gate_match(p.g, ig, &gr));
        ggml_tensor * copy = q4_leaf(&c, 256, 4, "Tesseract0#ple_rep#0");       // as the scheduler names an input's copy
        ggml_tensor * leaf = q4_leaf(&c, 256, 4, "blk.0.some_weight");
        for (const ggml_tensor * v : { copy, leaf }) {
            ggml_tensor * gated = q4_at(ggml_mul(c.ctx, const_cast<ggml_tensor *>(v), p.sg));
            ggml_cgraph * g2 = ggml_new_graph(c.ctx);
            ggml_build_forward_expand(g2, gated);
            CHECK(tsr_ple_gate_match(g2, node_index(g2, gated), &gr) == (v == copy));
        }
        ggml_tensor * wide = q4_leaf(&c, 256, 2, "wide");                       // a REPEAT of [n, 2, T]: not a broadcast of one row
        ggml_tensor * rep2 = q4_at(ggml_repeat_4d(c.ctx, wide, 256, 4, 1, 1));
        ggml_tensor * gated2 = q4_at(ggml_mul(c.ctx, rep2, p.sg));
        ggml_cgraph * g3 = ggml_new_graph(c.ctx);
        ggml_build_forward_expand(g3, gated2);
        CHECK(!tsr_ple_gate_match(g3, node_index(g3, gated2), &gr));
    }
    // other graphs are not touched. The first node of the chain is accepted by its producers, so it is not by a product of other operands: a product of two
    // plain tensors, and the engram gate of DeepSeek V4 and Hy V4, whose chain is the same up to the sign (STEP and SCALE_BIAS instead of SGN)
    {
        gctx c;
        ggml_tensor * a = c.f32(256, 4, 0x100000, "a"), * b = c.f32(256, 4, 0x200000, "b");
        ggml_tensor * sr = ggml_sum_rows(c.ctx, ggml_mul(c.ctx, a, b));
        sr->data = fake_at(0x300000);
        CHECK(!tsr_build_supports(env, sr, &why));               // by its producers a SUM_ROWS of a product is not the chain: it runs on the CPU
        ggml_tensor * ab = ggml_abs(c.ctx, a);
        ab->data = fake_at(0x400000);
        CHECK(!tsr_build_supports(env, ab, &why));
        ggml_tensor * sq = ggml_sqrt(c.ctx, a);
        sq->data = fake_at(0x500000);
        CHECK(!tsr_build_supports(env, sq, &why));
    }
    for (const int64_t T : { 1, 4 }) {
        gctx c;
        const int64_t n = 256, hc = 4;
        ggml_tensor * x = q4_leaf(&c, n, hc, "x", T), * key = q4_leaf(&c, n, hc, "key", T), * egate = q4_leaf(&c, n, hc, "egate");
        ggml_tensor * dot = q4_at(ggml_mul(c.ctx, q4_at(ggml_mul(c.ctx, q4_at(ggml_rms_norm(c.ctx, x, 1e-6f)), q4_at(ggml_rms_norm(c.ctx, key, 1e-6f)))), egate));
        ggml_tensor * sr = q4_at(ggml_sum_rows(c.ctx, dot));
        ggml_tensor * ds = q4_at(ggml_scale(c.ctx, sr, 1.0f / sqrtf((float) n)));
        ggml_tensor * ab = q4_at(ggml_abs(c.ctx, ds));
        ggml_tensor * cl = ggml_clamp(c.ctx, ab, 1e-6f, INFINITY);
        ggml_tensor * sq = q4_at(ggml_sqrt(c.ctx, cl));
        ggml_tensor * sign = q4_at(ggml_scale_bias(c.ctx, q4_at(ggml_step(c.ctx, q4_at(ggml_neg(c.ctx, ds)))), -2.0f, 1.0f));
        ggml_tensor * gate = q4_at(ggml_sigmoid(c.ctx, q4_at(ggml_mul(c.ctx, sq, sign))));
        ggml_tensor * value = q4_leaf(&c, n, 1, "value", T);
        ggml_tensor * rep = q4_at(ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, value, n, 1, T), n, hc, T, 1));
        ggml_tensor * out = q4_at(ggml_mul(c.ctx, rep, gate));
        ggml_cgraph * g = ggml_new_graph(c.ctx);
        ggml_build_forward_expand(g, out);
        CHECK(!tsr_build_supports(env, sr, &why));
        for (const ggml_tensor * t : { sr, ds, ab, cl, sq, sign, gate, out }) {              // every node is refused or lowerable (a refused one runs on the CPU)
            if (tsr_build_supports(env, t, &why)) CHECK(tsr_lower_m7(env, false, t, nullptr, &r, &why));
        }
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECK(f.ple_of[node_index(g, out)] < 0);
    }
}

static void test_kinds_parse() {
    const uint64_t NOP = 1ull << opl::K_NOP, JOIN = 1ull << opl::K_JOIN, MM = 1ull << opl::K_MUL_MAT;
    const uint64_t FA = 1ull << opl::K_FLASH_ATTN, RMS = 1ull << opl::K_RMS_NORM, KV = 1ull << opl::K_SET_ROWS_KV;
    uint64_t m = 0;
    std::string why;
    CHECK(tsr_kinds_parse(nullptr, &m, &why) && m == ~0ull);
    CHECK(tsr_kinds_parse("", &m, &why) && m == ~0ull);
    CHECK(tsr_kinds_parse("all", &m, &why) && m == ~0ull);
    CHECK(tsr_kinds_parse("m6", &m, &why) && m == (NOP | JOIN | MM));
    CHECK(tsr_kinds_parse("all,-FLASH_ATTN,-RMS_NORM", &m, &why) && m == (~0ull & ~FA & ~RMS));
    CHECK(tsr_kinds_parse("-FLASH_ATTN,-set_rows_kv", &m, &why) && m == (~0ull & ~FA & ~KV));   // starts from all
    CHECK(tsr_kinds_parse("m6,+RMS_NORM", &m, &why) && m == (NOP | JOIN | MM | RMS));
    CHECK(tsr_kinds_parse("MUL_MAT,FLASH_ATTN", &m, &why) && m == (NOP | JOIN | MM | FA));      // starts from NOP, JOIN
    CHECK(tsr_kinds_parse("MUL_MAT,-ROPE", &m, &why) && m == (NOP | JOIN | MM));                // a later removal alone does not start from all
    CHECK(tsr_kinds_parse("+RMS_NORM", &m, &why) && m == (NOP | JOIN | RMS));
    CHECK(tsr_kinds_parse("-RMS_NORM,+RMS_NORM", &m, &why) && m == ~0ull);
    CHECK(tsr_kinds_parse("m6,-MUL_MAT", &m, &why) && m == (NOP | JOIN));
    m = 7;
    CHECK(!tsr_kinds_parse("m7", &m, &why) && m == 7 && why.find("'m7'") != std::string::npos);
    CHECK(!tsr_kinds_parse("all,-FLASHATTN", &m, &why) && why.find("FLASHATTN") != std::string::npos);
    CHECK(!tsr_kinds_parse("all,", &m, &why));
    CHECK(!tsr_kinds_parse("all,-JOIN", &m, &why) && why.find("cannot be removed") != std::string::npos);
    CHECK(!tsr_kinds_parse("-NOP", &m, &why));
    CHECK(!tsr_kinds_parse("?", &m, &why));          // kind_name of an undefined kind
    CHECK(!tsr_kinds_parse("all, -ROPE", &m, &why));  // no spaces
}

// ---- Qwen4's indexer as a group of the builder (SW-124 to SW-126) ----
// every tensor of the graph gets a fake device address (views follow their base)
static uint64_t g_place_next = 0x20000000ull;
static void place_fake(const ggml_tensor * t) {
    if (t == nullptr || t->data != nullptr) return;
    ggml_tensor * m = const_cast<ggml_tensor *>(t);
    if (t->view_src != nullptr) {
        place_fake(t->view_src);
        m->data = (char *) t->view_src->data + t->view_offs;
        return;
    }
    m->data = fake_at(g_place_next);
    g_place_next += (ggml_nbytes(t) + 4095) / 4096 * 4096 + 4096;
}
static void place_graph(const ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; ++i) {
        for (const ggml_tensor * src : g->nodes[i]->src) place_fake(src);
        place_fake(g->nodes[i]);
    }
}
static const uint64_t QSA_AREA = 0x2f000000ull;       // the fake area of the indexer records, a window of channel 1

static tsr_build_env qsa_env(fake_kv * kv, uint32_t t_max) {
    tsr_build_env e = fake_env(kv, t_max);
    e.qsa_area = [](uint32_t T, uint32_t n_kv, uint32_t n_pool, uint32_t n_new, bool full, tsr_qsa_areas * a) {
        const tsr_qsa_layout L = tsr_qsa_layout_of(T, n_kv, n_pool, n_new, full);
        const auto h = [](uint64_t o) { return tsr_dram_handle(1, QSA_AREA + o); };
        *a = tsr_qsa_areas();
        a->layout = L;
        a->ch = 1;
        a->pdesc = h(L.pdesc_off);
        a->score = full ? h(L.score_off) : a->pdesc;
        a->mask = full ? h(L.mask_off) : a->pdesc;
        a->msum = full ? h(L.msum_off) : a->pdesc;
        a->kidx = h(L.kidx_off);
        a->newp = h(L.newp_off);
        a->newpos = h(L.newpos_off);
        a->pcells = full ? h(L.pcells_off) : a->kidx;
        a->pidxs = full ? h(L.pidxs_off) : a->kidx;
        a->kraw = h(L.kraw_off);
        a->score_stride = L.score_stride;
        a->mask_stride = L.mask_stride;
        return true;
    };
    return e;
}

static void test_qwen4_qsa_group() {
    namespace q = opl::qsas;
    namespace ql = opl::qsel;
    const uint64_t RAW = 0x30000000ull, MEM = 0x38000000ull;          // plane offsets (4 KiB aligned), channel bytes
    fake_kv kv;
    fake_kv_add_idx(&kv, "cache_idx_k_l3", 512, RAW, MEM);
    const tsr_build_env env = qsa_env(&kv, 8);
    // -- the full form: T = 3 <= T_MAX (8)
    {
        qsa_knobs k;                                            // T = 3, G = 4, n_new = 2, n_pool = 64, n_kv = 512, K = 4, IMROPE
        qsa_built b = build_qsa_graph(k);
        place_graph(b.g);
        ggml_cgraph * g = b.g;
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECK(f.qsa_refused.empty() && f.qsas.size() == 1 && !f.qsas[0].pool_only);
        if (f.qsas.size() == 1) {
            const tsr_qsa_group & grp = f.qsas[0];
            const int sel = b.i_sel;
            CHECK(grp.head_sel == sel && g->nodes[grp.head_score]->op == GGML_OP_LIGHTNING_INDEXER);
            CHECK(f.qsa_sel_of[sel] == 0 && f.qsa_score_of[grp.head_score] == 0 && f.qsa_gathers.empty());
            // every other node of the region is a member of the head
            size_t n_into = 0;
            for (int m : grp.r.absorbed) {
                if (m == sel || m == grp.head_score) continue;
                CHECKM(f.into[m] == sel, "node %d (%s) is not folded into the selection", m, ggml_op_name(g->nodes[m]->op));
                n_into++;
            }
            CHECKM(n_into + 2 == grp.r.absorbed.size() && n_into >= 20, "%zu members", n_into);
            // the two records' words: the planes of the cache, the cells of the tokens, the areas
            tsr_rec a, c;
            std::string why;
            CHECKM(tsr_lower_qsa(env, false, grp, &a, &c, &why), "%s", why.c_str());
            const tsr_qsa_layout L = tsr_qsa_layout_of(3, 512, 64, 2, true);
            CHECK(a.kind == opl::K_QSA_SCORE && c.kind == opl::K_QSA_SELECT);
            CHECKM(a.args[q::RAW_PLANE] == (uint32_t) (RAW / 64) && a.args[q::MEM_PLANE] == (uint32_t) (MEM / 64), "planes %u %u", a.args[q::RAW_PLANE], a.args[q::MEM_PLANE]);
            CHECK(a.args[q::T_HEADS] == (3u | 4u << 16) && a.args[q::N_NEW] == 2u && a.args[q::N_KV] == 512u && a.args[q::FLAGS] == 0u);
            CHECK(a.args[q::SCORE] == tsr_dram_handle(1, QSA_AREA + L.score_off) && a.args[q::SCORE_STRIDE] == L.score_stride);
            CHECK(c.args[ql::MASK] == tsr_dram_handle(1, QSA_AREA + L.mask_off) && c.args[ql::MASK_STRIDE] == L.mask_stride && c.args[ql::K] == 4u &&
                  c.args[ql::N_POOL] == 64u && c.args[ql::T] == 3u);
            // the records read the copies of the inputs and of the raw keys that the area holds, never the tensors themselves (ggml-alloc may reuse them)
            CHECK(a.pre.size() == 2 && a.pre[0].src == tsr_dram_handle(1, QSA_AREA + L.kidx_off) && a.pre[1].src == tsr_dram_handle(1, QSA_AREA + L.pdesc_off) &&
                  c.pre.size() == 1 && c.pre[0].src == a.pre[1].src);
            CHECK(a.args[q::NEWP] == tsr_dram_handle(1, QSA_AREA + L.newp_off) && a.args[q::NEWPOS] == tsr_dram_handle(1, QSA_AREA + L.newpos_off));
            CHECK(a.args[q::KRAW] == tsr_dram_handle(1, QSA_AREA + L.kraw_off) && a.args[q::KRAW_STRIDE] == 8u);
            CHECK(c.args[ql::POOL_CELLS] == tsr_dram_handle(1, QSA_AREA + L.pcells_off) && c.args[ql::POOL_IDXS] == tsr_dram_handle(1, QSA_AREA + L.pidxs_off));
            // the raw keys are copied into the area at the first absorbed node that reads them, by a CPY record
            CHECK(grp.kraw_at >= 0 && f.qsa_kraw_of[grp.kraw_at] == 0 && g->nodes[grp.kraw_at]->op == GGML_OP_CONCAT);
            tsr_rec kc;
            CHECKM(tsr_lower_qsa_kraw(env, false, grp, &kc, &why), "%s", why.c_str());
            CHECK(kc.kind == opl::K_CPY && kc.args[opl::cpy::DST] == a.args[q::KRAW] && kc.args[opl::cpy::ROWS] == 3u);
            // the descriptor's inputs: the IMROPE positions of the new pools are checked (the device rotates with section 0)
            const tsr_qsa_set set = tsr_qsa_set_of(grp.r, true);
            CHECK(set.new_pool_pos == grp.r.new_pool_pos && set.new_pool_pos != nullptr && set.T == 3 && set.n_pool == 64 && set.n_new == 2 && set.K == 4);
            // FLASH_ATTN's mask summary names the area: tsr_lower_fa reads it through env.fa_mask (the backend answers for a mask that
            // views a TOP_K_MASK); here only that the selection's result is the layer's mask
            CHECK(grp.r.sel->type == GGML_TYPE_F16 && grp.r.sel->ne[0] == 512 && grp.r.sel->ne[1] == 3);
        }
        // a NEOX rotation has no positions to check
        qsa_knobs kn;
        kn.rope_mode = GGML_ROPE_TYPE_NEOX;
        qsa_built bn = build_qsa_graph(kn);
        place_graph(bn.g);
        const tsr_fusion fn = tsr_build_fusion(env, bn.g);
        CHECK(fn.qsas.size() == 1 && tsr_qsa_set_of(fn.qsas[0].r, true).new_pool_pos == nullptr);
        ggml_free(bn.ctx);
        // no kinds: no group, and the stores are refused with the reason
        tsr_build_env none = env;
        none.kinds &= ~(1ull << opl::K_QSA_SCORE);
        const tsr_fusion f0 = tsr_build_fusion(none, g);
        CHECK(f0.qsas.empty() && f0.qsa_refused.empty());
        ggml_free(b.ctx);
    }
    // -- the pool-only form: T = 16 > T_MAX (8). The graph the backend gets has the stores, the pooling and the gather of the pooled keys
    {
        qsa_knobs k;
        k.T = 16;
        qsa_built b = build_qsa_graph(k);
        ggml_cgraph * g = ggml_new_graph(b.ctx);
        // the nodes that the device keeps: everything up to and including the pooled store and the GET_ROWS of the pooled keys
        for (int i = 0; i < b.g->n_nodes; ++i) {
            const ggml_tensor * n = b.g->nodes[i];
            if (n->op == GGML_OP_LIGHTNING_INDEXER || n->op == GGML_OP_TOP_K || n->op == GGML_OP_TOP_K_MASK || n->op == GGML_OP_FILL) continue;
            ggml_build_forward_expand(g, b.g->nodes[i]);
        }
        place_graph(g);
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECKM(f.qsa_refused.empty() && f.qsas.size() == 1 && f.qsas[0].pool_only, "pool-only group (%zu groups, %zu refused)", f.qsas.size(), f.qsa_refused.size());
        CHECK(f.qsa_gathers.size() == 1 && g->nodes[f.qsa_gathers[0]]->op == GGML_OP_GET_ROWS && g->nodes[f.qsa_gathers[0]]->src[0]->view_offs == 136);
        if (f.qsas.size() == 1) {
            tsr_rec a, c;
            std::string why;
            CHECKM(tsr_lower_qsa(env, false, f.qsas[0], &a, &c, &why), "%s", why.c_str());
            CHECK(a.kind == opl::K_QSA_SCORE && (a.args[q::FLAGS] & q::FLAG_POOL_ONLY) != 0 && a.args[q::T_HEADS] == (16u | 1u << 16) && c.kind == 0);
            CHECKM(a.pre.size() == 2 && a.pre[1].bytes == 4u * opl::PDESC_HDR_WORDS, "the descriptor entry is the header (%u bytes)", a.pre.size() == 2 ? a.pre[1].bytes : 0u);
        }
        ggml_free(b.ctx);
    }
    // -- the pool-only form of a ubatch longer than one record's cell-index preload (2,000 tokens): records of at most 2,000 tokens, the stores first and
    // the pooling in the last; each record's preload entries fit a list (256 lines)
    {
        qsa_knobs k;
        k.T = 4500;
        qsa_built b = build_qsa_graph(k);
        ggml_cgraph * g = ggml_new_graph(b.ctx);
        for (int i = 0; i < b.g->n_nodes; ++i) {
            const ggml_tensor * n = b.g->nodes[i];
            if (n->op == GGML_OP_LIGHTNING_INDEXER || n->op == GGML_OP_TOP_K || n->op == GGML_OP_TOP_K_MASK || n->op == GGML_OP_FILL) continue;
            ggml_build_forward_expand(g, b.g->nodes[i]);
        }
        place_graph(g);
        const tsr_fusion f = tsr_build_fusion(env, g);
        CHECKM(f.qsa_refused.empty() && f.qsas.size() == 1 && f.qsas[0].pool_only, "pool-only group of 4,500 tokens (%zu groups, %zu refused)", f.qsas.size(), f.qsa_refused.size());
        if (f.qsas.size() == 1) {
            tsr_rec a, c;
            std::string why;
            CHECKM(tsr_lower_qsa(env, false, f.qsas[0], &a, &c, &why), "%s", why.c_str());
            CHECK(a.more.size() == 2);
            if (a.more.size() == 2) {
                const tsr_rec * rs[3] = { &a, &a.more[0], &a.more[1] };
                const uint32_t want_t[3] = { 2000u, 2000u, 500u };
                for (int i = 0; i < 3; ++i) {
                    CHECKM(rs[i]->kind == opl::K_QSA_SCORE && (rs[i]->args[q::FLAGS] & q::FLAG_POOL_ONLY) != 0 && rs[i]->args[q::T_HEADS] == (want_t[i] | 1u << 16),
                           "record %d: T_HEADS 0x%x", i, rs[i]->args[q::T_HEADS]);
                    CHECKM(rs[i]->args[q::N_NEW] == (i == 2 ? 2u : 0u), "record %d: %u new pools (the pooling is in the last record)", i, rs[i]->args[q::N_NEW]);
                    CHECK(rs[i]->pre.size() == 2 && rs[i]->pre[0].bytes == opl::PRE_KVIDX_BYTES * want_t[i] && rs[i]->pre[1].bytes == 4u * opl::PDESC_HDR_WORDS);
                    if (i > 0) {      // the cell indices and the raw keys of the tokens after the earlier chunks (a handle counts 64-byte lines)
                        CHECK(rs[i]->pre[0].src == rs[i - 1]->pre[0].src + want_t[i - 1] * opl::PRE_KVIDX_BYTES / 64u);
                        CHECK(rs[i]->args[q::KRAW] == rs[i - 1]->args[q::KRAW] + want_t[i - 1] * rs[i - 1]->args[q::KRAW_STRIDE]);
                    }
                }
            }
        }
        ggml_free(b.ctx);
    }
    // -- supports_op: the probe of patch 0003 and the nodes of the layer
    {
        qsa_knobs k;
        k.T = 3;
        qsa_built b = build_qsa_graph(k);
        place_graph(b.g);
        std::string why;
        const auto find = [&](ggml_op op, int offs) -> const ggml_tensor * {
            for (int i = 0; i < b.g->n_nodes; ++i) {
                if (b.g->nodes[i]->op == op && (offs < 0 || (int) b.g->nodes[i]->view_offs == offs)) return b.g->nodes[i];
            }
            return nullptr;
        };
        const ggml_tensor * pooled_store = find(GGML_OP_SET_ROWS, 136), * raw_store = find(GGML_OP_SET_ROWS, 0), * li = find(GGML_OP_LIGHTNING_INDEXER, -1);
        const ggml_tensor * sel = find(GGML_OP_TOP_K_MASK, -1), * top_k = find(GGML_OP_TOP_K, -1);
        CHECK(pooled_store && raw_store && li && sel && top_k);
        for (const ggml_tensor * n : { pooled_store, raw_store, li, sel, top_k }) {
            CHECKM(tsr_build_supports(env, n, &why), "%s %s: %s", ggml_op_name(n->op), n->name, why.c_str());
        }
        // the ROPE of the pooled key (positions kpool_new_pool_pos) and the gathers of the cache
        int n_rope = 0, n_get = 0;
        for (int i = 0; i < b.g->n_nodes; ++i) {
            const ggml_tensor * n = b.g->nodes[i];
            if (n->op == GGML_OP_ROPE && strstr(n->src[1]->name, "new_pool_pos") != nullptr) {
                n_rope++;
                CHECKM(tsr_build_supports(env, n, &why), "ROPE of the pooled key: %s", why.c_str());
            }
            if (n->op == GGML_OP_GET_ROWS) {
                n_get++;
                CHECKM(tsr_build_supports(env, n, &why), "GET_ROWS of the cache: %s", why.c_str());
            }
        }
        CHECK(n_rope == 1 && n_get == 2);
        // without QSA_SCORE (TSR_KINDS) or QSA_SELECT: the probe's answer and every node say no
        tsr_build_env none = env;
        none.kinds &= ~(1ull << opl::K_QSA_SCORE);
        for (const ggml_tensor * n : { pooled_store, raw_store, li, sel, top_k }) {
            CHECKM(!tsr_build_supports(none, n, &why), "%s without QSA_SCORE", ggml_op_name(n->op));
        }
        CHECK(why.find("QSA") != std::string::npos);
        // the score, the top-k and the selection stay on the CPU above T_MAX tokens; the stores and the gathers do not
        const tsr_build_env small = qsa_env(&kv, 2);
        for (const ggml_tensor * n : { li, sel, top_k }) {
            CHECKM(!tsr_build_supports(small, n, &why) && why.find("T_MAX") != std::string::npos, "%s above T_MAX: %s", ggml_op_name(n->op), why.c_str());
        }
        CHECK(tsr_build_supports(small, pooled_store, &why) && tsr_build_supports(small, raw_store, &why));
        // a context whose worst shape the planners refuse (below)
        ggml_free(b.ctx);
        qsa_knobs big;
        big.kv_size = 1 << 21;                      // more cells than the planes' geometry (2^20 at most) takes
        big.n_kv = 512;
        qsa_built bb = build_qsa_graph(big);
        place_graph(bb.g);
        fake_kv kv2;
        fake_kv_add_idx(&kv2, "cache_idx_k_l3", 1 << 21, RAW, MEM);
        for (int i = 0; i < bb.g->n_nodes; ++i) {
            if (bb.g->nodes[i]->op == GGML_OP_SET_ROWS && bb.g->nodes[i]->view_offs == 136) {
                CHECKM(!tsr_build_supports(qsa_env(&kv2, 8), bb.g->nodes[i], &why), "a cache of 2^21 cells");
            }
        }
        ggml_free(bb.ctx);
    }
    // -- FILL of an F16 tensor of zeros is a FILL record of zero words (the keep value of the top-k mask)
    {
        gctx g;
        ggml_tensor * keep = ggml_fill(g.ctx, ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, 512), 0.0f);
        keep->data = fake_at(0x1000);
        tsr_rec r;
        std::string why;
        fake_kv none_kv;
        CHECKM(tsr_lower_m7(fake_env(&none_kv), false, keep, nullptr, &r, &why), "%s", why.c_str());
        CHECKM(r.kind == opl::K_FILL && r.args[opl::fill::N] == 512u / 2u && r.args[opl::fill::VALUE] == 0u, "n %u", r.args[opl::fill::N]);
        ggml_tensor * one = ggml_fill(g.ctx, ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, 512), 1.0f);
        one->data = fake_at(0x3000);
        CHECKM(!tsr_lower_m7(fake_env(&none_kv), false, one, nullptr, &r, &why), "an F16 FILL of another value stays on the CPU");
    }
}

#endif   // TSR_UNITS_BUILD

int main() {
    test_alloc_basic();
    test_alloc_random();
    test_shape_ok();
    test_tiling();
    test_stage_plan();
    test_opl_encoding();
    test_opl_ranges();
    test_range_overlap();
    test_opl_hazards();
    test_opl_joins();
    test_opl_failed_op();
    test_opl_capacity();
    test_opl_defer();
    test_opl_defer_random();
    test_opl_random();
    test_opl_cache();
    test_kind_ranges();
    test_builder_preload();
#if defined(TSR_UNITS_BUILD)
    test_build_fusion();
    test_build_deps_views();
    test_build_key();
    test_supports_sweep();
    test_supports_rules();
    test_supports_refusals();
    test_gdn_lowering();
    test_qwen4_host();
    test_gdn_state_cell();
    test_gdn_state_view();
    test_gdn_replay_lowering();
    test_conv_replay_group();
    test_cpy_collapse();
    test_fill_lowering();
    test_gdn_snapshots();
    test_encoders_agree();
    test_qwen4_hc_groups();
    test_ew_joined_rows();
    test_qwen4_ple_group();
    test_qwen4_qsa_group();
    test_kinds_parse();
#else
    printf("test-tsr-backend-units: built without ggml: the M7 builder's ggml tests are skipped\n");
#endif
    if (g_fail) {
        fprintf(stderr, "test-tsr-backend-units: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-backend-units: OK\n");
    return 0;
}
