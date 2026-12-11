// test-tsr-qsa-match.cpp — the matcher of Qwen4's indexer region (tsr-qsa-match.h) on graphs built with ggml exactly as llama.cpp
// b13085's build_qsa_sel builds them (src/models/qwen4exp.cpp:825-907, src/llama-memory-hybrid-idx.cpp kpool_access), at the shapes of
// the tiny Qwen4 models and of the real one, in the node order llama.cpp expands them; and the refusals (a changed constant, a
// consumer outside the region, a wrong cache, too many heads, the unfused chain's missing fused node). No device.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ggml.h"
#include "tsr-qsa-match.h"
#include "tsr/plan.hpp"
#include "tsr_isa.h"
#include "tsr_sim.h"
#include "tsr_transport.h"

static int g_fail = 0;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            ++g_fail;                                                                              \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);                          \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fputc('\n', stderr);                                                                   \
        }                                                                                          \
    } while (0)

#include "qsa-graph.h"

static void ok_case(const char * what, const qsa_knobs & k) {
    qsa_built b = build_qsa_graph(k);
    tsr_qsa_region r;
    std::string why;
    const bool ok = tsr_qsa_match(b.g, b.i_sel, &r, &why);
    CHECK(ok, "%s: %s", what, why.c_str());
    if (ok) {
        CHECK(r.T == k.T && r.G == k.G && r.n_new == k.n_new && r.n_pool == k.n_pool && r.n_kv == k.n_kv && r.K == (uint32_t) std::min(k.K, k.n_pool), "%s: shapes", what);
        CHECK(r.imrope == (k.rope_mode == GGML_ROPE_TYPE_IMROPE), "%s: the rotation's mode (IMROPE %d)", what, (int) r.imrope);
        CHECK(r.n_dims == 64 && r.freq_base == 1.0e7f && r.attn_factor == 1.0f && r.eps == 1e-6f, "%s: numbers", what);
        CHECK(r.k_raw != nullptr && r.k_raw->op == GGML_OP_MUL_MAT && r.q != nullptr && r.q->op == GGML_OP_ROPE && r.cache != nullptr &&
                  strcmp(r.cache->name, k.cache_name) == 0 && r.sel == ggml_graph_node(b.g, b.i_sel),
              "%s: tensors", what);
        CHECK(ggml_nelements(r.new_pool_idxs) == 4 * k.n_new && r.pool_mask->type == GGML_TYPE_F16 && r.tail_idxs->ne[0] == 3, "%s: inputs", what);
        // the region does not include the two projections nor the q chain; it includes the stores and the selection
        bool has_sel = false, has_mm = false, has_q = false;
        for (int i : r.absorbed) {
            has_sel = has_sel || ggml_graph_node(b.g, i) == r.sel;
            has_mm = has_mm || ggml_graph_node(b.g, i)->op == GGML_OP_MUL_MAT;
            has_q = has_q || ggml_graph_node(b.g, i) == r.q;
        }
        CHECK(has_sel && !has_mm && !has_q && !r.absorbed.empty() && r.absorbed.back() == b.i_sel, "%s: absorbed nodes (%zu)", what, r.absorbed.size());
        int n_ops[GGML_OP_COUNT] = {};
        for (int i : r.absorbed) ++n_ops[ggml_graph_node(b.g, i)->op];
        CHECK(n_ops[GGML_OP_SET_ROWS] == 2 && n_ops[GGML_OP_GET_ROWS] == 2 && n_ops[GGML_OP_ADD] == 3 && n_ops[GGML_OP_FILL] == 3 + 0 &&
                  n_ops[GGML_OP_LIGHTNING_INDEXER] == 1 && n_ops[GGML_OP_TOP_K_MASK] == 1 && n_ops[GGML_OP_ROPE] == 1,
              "%s: the node mix: set_rows %d get_rows %d add %d fill %d", what, n_ops[GGML_OP_SET_ROWS], n_ops[GGML_OP_GET_ROWS], n_ops[GGML_OP_ADD], n_ops[GGML_OP_FILL]);
        // the records of the region: the words follow the region's numbers; refused when a tensor has no address
        tsr_kenv env;
        env.cfg.spm_lines = 65536u; env.cfg.t_max = 4u; env.cfg.k_max = 32768u; env.cfg.num_ch = 4u; env.cfg.pcap = 9344u; env.cfg.vl = 16u;
        env.cfg.caps = tsr::plan::CAPS_VU | tsr::plan::CAPS_ATT;
        env.pl = tsr::plan::plan_limits_of(env.cfg);
        env.num_ch = 4u;
        tsr_qsa_dev dev;
        uint32_t next = 0x1000u;
        dev.addr = [&](const ggml_tensor *, uint32_t * h) { *h = next; next += 0x1000u; return true; };
        std::string lwhy;
        CHECK(tsr_k_kv_geom(128, (uint32_t) std::max<int64_t>(k.kv_size, 256), 4u, &dev.kv, &lwhy), "%s: geometry: %s", what, lwhy.c_str());
        dev.raw_plane = 0x10000u; dev.mem_plane = 0x20000u; dev.kidx_src = 0x40u; dev.pdesc_src = 0x80u;
        dev.score = { 0x7000u, tsr::plan::qsa::score_row_lines(r.n_kv) };
        dev.mask = { 0x8000u, tsr::plan::qsa::score_lines(r.n_kv) };
        tsr_rec sc, se;
        namespace qs = tsr::opl::qsas;
        namespace ql = tsr::opl::qsel;
        const bool lowered = tsr_qsa_lower(env, r, dev, &sc, &se, &lwhy);
        CHECK(lowered, "%s: lowering: %s", what, lwhy.c_str());
        if (lowered) {
            CHECK(sc.kind == tsr::opl::K_QSA_SCORE && se.kind == tsr::opl::K_QSA_SELECT, "%s: kinds", what);
            CHECK(sc.args[qs::N_KV] == r.n_kv && (sc.args[qs::T_HEADS] & 0xFFFFu) == r.T && (sc.args[qs::T_HEADS] >> 16) == r.G &&
                      sc.args[qs::N_NEW] == r.n_new && sc.args[qs::KRAW_STRIDE] == r.k_raw->nb[1] / 64 &&
                      sc.args[qs::QIDX_STRIDE] == r.q->nb[2] / 64 && sc.args[qs::ROPE_DIMS] == (64u | (128u << 16)),
                  "%s: QSA_SCORE words", what);
            CHECK(se.args[ql::K] == r.K && se.args[ql::N_KV] == r.n_kv && se.args[ql::T] == r.T && se.args[ql::N_POOL] == r.n_pool &&
                      se.args[ql::MASK] == 0x8000u && se.args[ql::SCORE] == sc.args[qs::SCORE],
                  "%s: QSA_SELECT words", what);
        }
        dev.addr = [](const ggml_tensor *, uint32_t *) { return false; };
        CHECK(!tsr_qsa_lower(env, r, dev, &sc, &se, &lwhy) && lwhy.find("not addressable") != std::string::npos, "%s: no address", what);
    }
    ggml_free(b.ctx);
}

static void refuse_case(const char * what, const qsa_knobs & k, const char * needle) {
    qsa_built b = build_qsa_graph(k);
    tsr_qsa_region r;
    std::string why;
    CHECK(!tsr_qsa_match(b.g, b.i_sel, &r, &why), "%s: matched", what);
    CHECK(why.find(needle) != std::string::npos, "%s: the reason '%s' lacks '%s'", what, why.c_str(), needle);
    ggml_free(b.ctx);
}

int main() {
    ok_case("tiny (G 4, 3 tokens, 2 new pools)", qsa_knobs{});
    { qsa_knobs k; k.T = 1; k.n_new = 1; k.n_pool = 64; k.n_kv = 8192; k.kv_size = 8192; k.K = 512; ok_case("decode at 8K cells, K 512", k); }
    { qsa_knobs k; k.T = 4; k.n_new = 5; k.n_pool = 1024; k.n_kv = 4096; k.kv_size = 4096; k.K = 512; ok_case("a 4-token ubatch", k); }
    { qsa_knobs k; k.G = 8; ok_case("8 heads", k); }
    { qsa_knobs k; k.rope_mode = GGML_ROPE_TYPE_NEOX; ok_case("a NEOX rotation", k); }
    { qsa_knobs k; k.quarter = 0.5f; refuse_case("the mean scaled by 1/2", k, "1/4"); }
    { qsa_knobs k; k.w = 0.1f; refuse_case("head weights", k, "head weights"); }
    { qsa_knobs k; k.zero = 1.0f; refuse_case("a non-zero pad", k, "zero half"); }
    { qsa_knobs k; k.keep = -1.0f; refuse_case("a non-zero keep value", k, "TOP_K_MASK"); }
    { qsa_knobs k; k.cache_name = "cache_k_l3"; refuse_case("a cache that is not the idx one", k, "cache_idx_k_l"); }
    { qsa_knobs k; k.extra_consumer = true; refuse_case("a consumer of the mean", k, "reads a node of the region"); }
    { qsa_knobs k; k.G = 9; refuse_case("9 heads", k, "ROPE result"); }
    { qsa_knobs k; k.rope_mode = GGML_ROPE_TYPE_NORMAL; refuse_case("a normal rotation", k, "plain NEOX"); }
    // what the kinds do not do in the pooled key's rotation, the slices and the mask (the backend refuses the layer on the same predicate)
    { qsa_knobs k; k.ext_factor = 1.0f; refuse_case("a YaRN rotation (ext_factor)", k, "plain NEOX"); }
    { qsa_knobs k; k.freq_factors = true; refuse_case("frequency factors", k, "plain NEOX"); }
    { qsa_knobs k; k.bad_stride = true; refuse_case("member slices with another stride", k, "stride of the pools"); }
    { qsa_knobs k; k.mask_type = GGML_TYPE_F32; refuse_case("an F32 mask", k, "F16"); }
    // not a TOP_K_MASK node
    {
        qsa_built b = build_qsa_graph(qsa_knobs{});
        tsr_qsa_region r;
        std::string why;
        CHECK(!tsr_qsa_match(b.g, 0, &r, &why) && why.find("selection") != std::string::npos, "node 0 is not the selection: %s", why.c_str());
        ggml_free(b.ctx);
    }
    if (g_fail != 0) {
        fprintf(stderr, "test-tsr-qsa-match: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-qsa-match: OK\n");
    return 0;
}
