// test_fw_qsa_plan.cpp — fw_qsa_plan: the planners of QSA_SCORE and QSA_SELECT (sw/ctrl/include/tsr/plan_qsa.hpp) on the U200:
// the shapes of the Qwen4 layers and of the two graphs llama.cpp reserves (the fused-op probe and the worst-case ubatch),
// the layout of the block, and every refusal (docs/design/06-software-verification.md "SW" §7.5, SW-125, SW-126).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "tsr/opl.hpp"
#include "tsr/plan.hpp"
#include "tsr/plan_qsa.hpp"

namespace {
int g_fail = 0, g_checks = 0;
#define EXPECT(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

namespace qs = tsr::opl::qsas;
namespace ql = tsr::opl::qsel;
namespace pq = tsr::plan::qsa;
using tsr::plan::LIMITS_U200;

uint32_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

void score_words(uint32_t * a, uint32_t T, uint32_t G, uint32_t n_kv, uint32_t n_new, uint32_t flags, uint32_t lg) {
    memset(a, 0, sizeof(uint32_t) * qs::NARGS);
    a[qs::SCORE_STRIDE] = pq::score_row_lines(n_kv);
    a[qs::KRAW_STRIDE] = 8;
    a[qs::QIDX_STRIDE] = 8 * G;
    a[qs::GEOM] = tsr::opl::geom_word(2, lg);
    a[qs::N_NEW] = n_new;
    a[qs::EPS] = f2b(1e-6f);
    a[qs::INV_D] = f2b(1.0f / 128.0f);
    a[qs::ROPE_DIMS] = 64u | (128u << 16);
    a[qs::N_KV] = n_kv;
    a[qs::T_HEADS] = T | (G << 16);
    a[qs::FLAGS] = flags;
}
void select_words(uint32_t * a, uint32_t T, uint32_t n_kv, uint32_t K, uint32_t n_pool) {
    memset(a, 0, sizeof(uint32_t) * ql::NARGS);
    a[ql::MASK_STRIDE] = pq::score_lines(n_kv);
    a[ql::SCORE_STRIDE] = pq::score_row_lines(n_kv);
    a[ql::K] = K;
    a[ql::N_KV] = n_kv;
    a[ql::T] = T;
    a[ql::N_POOL] = n_pool;
}
tsr::plan::kind_plan plan(uint32_t kind, const uint32_t * a, uint32_t n) {
    tsr::plan::kind_plan kp{};
    tsr::plan::plan_kind(LIMITS_U200, kind, a, n, &kp);
    return kp;
}
}  // namespace

int main() {
    using tsr::opl::RET_OK, tsr::opl::RET_BAD_RECORD, tsr::opl::RET_SCRATCH;
    uint32_t a[qs::NARGS];
    // decode at 4K and 32K cells and at -c 131072 (n_kv up to 131,072 cells: LG = 2,048 per channel)
    for (uint32_t n_kv : { 4096u, 32768u, 131072u }) {
        const uint32_t lg = (n_kv + 63u) / 64u;
        score_words(a, 1, 4, n_kv, 1, 0, lg);
        auto kp = plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS);
        EXPECT(kp.status == RET_OK, "decode score n_kv %u: status 0x%x", n_kv, kp.status);
        EXPECT(kp.aux[0] == 512u, "n_kv %u: chunk of %u groups", n_kv, kp.aux[0]);
        EXPECT(kp.scratch_lines <= LIMITS_U200.budget, "n_kv %u: %u lines", n_kv, kp.scratch_lines);
        // the probe at T = n_seq_max with every pool new, and the worst-case ubatch with no scoring
        score_words(a, 4, 4, n_kv, n_kv / 4u, 0, lg);
        kp = plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS);
        EXPECT(kp.status == RET_OK && kp.n_tiles == (n_kv / 4u + 15u) / 16u, "probe n_kv %u: status 0x%x tiles %u", n_kv, kp.status, kp.n_tiles);
        score_words(a, 512, 4, n_kv, n_kv / 4u, qs::FLAG_POOL_ONLY, lg);
        kp = plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS);
        EXPECT(kp.status == RET_OK && kp.aux[0] == 0u, "reserve n_kv %u: status 0x%x chunk %u", n_kv, kp.status, kp.aux[0]);
        score_words(a, 512, 4, n_kv, n_kv / 4u, 0, lg);                       // T > T_MAX with scoring
        EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "n_kv %u: T 512 with a score", n_kv);
        uint32_t s[ql::NARGS];
        select_words(s, 4, n_kv, 512, n_kv / 4u);
        auto sp = plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS);
        EXPECT(sp.status == RET_OK && sp.scratch_lines <= LIMITS_U200.budget, "select n_kv %u: status 0x%x lines %u", n_kv, sp.status, sp.scratch_lines);
        select_words(s, 512, n_kv, 512, n_kv / 4u);
        EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_OK, "select T 512 n_kv %u", n_kv);
        // -np 4: the sequences share the cache, so the pool lists have a pool for every cell (n_pool_max = pad64(n_kv + 1)) and
        // every pool may be new in the probe
        const uint32_t n_pool4 = (n_kv + 1u + 63u) & ~63u;
        score_words(a, 4, 4, n_kv, n_pool4, 0, lg);
        kp = plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS);
        EXPECT(kp.status == RET_OK && kp.scratch_lines <= LIMITS_U200.budget, "-np 4 probe score n_kv %u: status 0x%x lines %u", n_kv, kp.status, kp.scratch_lines);
        for (uint32_t T4 : { 1u, 4u, 512u }) {
            select_words(s, T4, n_kv, 512, n_pool4);
            sp = plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS);
            EXPECT(sp.status == RET_OK && sp.scratch_lines <= LIMITS_U200.budget, "-np 4 select T %u n_kv %u: status 0x%x lines %u", T4, n_kv, sp.status, sp.scratch_lines);
        }
    }
    // refusals of QSA_SCORE
    score_words(a, 1, 4, 4096, 1, 0, 64);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS - 1).status == RET_BAD_RECORD, "n_args");
    a[qs::FLAGS] = 4;
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "unknown flag");
    score_words(a, 1, 9, 4096, 1, 0, 64);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "9 heads");
    score_words(a, 1, 0, 4096, 1, 0, 64);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "0 heads");
    score_words(a, 0, 4, 4096, 1, 0, 64);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "0 tokens");
    score_words(a, 1, 4, 4096, 1, 0, 64);
    a[qs::GEOM] = tsr::opl::geom_word(4, 64);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "E 256");
    score_words(a, 1, 4, 4096, 1, 0, 63);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "n_kv above the plane");
    score_words(a, 1, 4, 4096, 1, 0, 64);
    a[qs::ROPE_DIMS] = 48u | (128u << 16);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "n_dims 48");
    a[qs::ROPE_DIMS] = 64u | (64u << 16);
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "head_dim 64");
    score_words(a, 1, 4, 4096, 1, 0, 64);
    a[qs::SCORE_STRIDE] = 10;
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "score stride below a row");
    score_words(a, 1, 4, 4096, 1, 0, 64);
    a[qs::EPS] = 0;
    EXPECT(plan(tsr::opl::K_QSA_SCORE, a, qs::NARGS).status == RET_BAD_RECORD, "eps 0");
    score_words(a, 1, 4, 4096, 1, 0, 64);
    tsr::plan::plan_limits tight = LIMITS_U200;
    tight.budget = 400;
    tsr::plan::kind_plan kp{};
    tsr::plan::plan_kind(tight, tsr::opl::K_QSA_SCORE, a, qs::NARGS, &kp);
    EXPECT(kp.status == RET_SCRATCH, "a budget of 400 lines: 0x%x", kp.status);
    tight.budget = 1500;
    tsr::plan::plan_kind(tight, tsr::opl::K_QSA_SCORE, a, qs::NARGS, &kp);
    EXPECT(kp.status == RET_SCRATCH, "a budget of 1500 lines: 0x%x", kp.status);
    tight.budget = 5500;
    tsr::plan::plan_kind(tight, tsr::opl::K_QSA_SCORE, a, qs::NARGS, &kp);
    EXPECT(kp.status == RET_OK && kp.aux[0] < 512u && kp.aux[0] >= 16u, "a budget of 5500 lines: 0x%x chunk %u", kp.status, kp.aux[0]);
    // QSA_SELECT refusals
    uint32_t s[ql::NARGS];
    select_words(s, 1, 4096, 4, 100);
    EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_OK, "plain select");
    s[ql::K] = 0;
    EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_BAD_RECORD, "K 0");
    select_words(s, 1, 4096, 4, 100);
    s[ql::FLAGS] = 1;
    EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_BAD_RECORD, "flags");
    select_words(s, 3, 4096, 4, 100);
    s[ql::MASK_STRIDE] = 200;
    EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_BAD_RECORD, "mask stride below a row");
    select_words(s, 1, 0, 4, 100);
    EXPECT(plan(tsr::opl::K_QSA_SELECT, s, ql::NARGS).status == RET_BAD_RECORD, "n_kv 0");
    select_words(s, 1, 4096, 4, 100);
    tsr::plan::plan_kind(tight, tsr::opl::K_QSA_SELECT, s, ql::NARGS, &kp);
    EXPECT(kp.status == RET_OK, "select at 5500 lines");
    tight.budget = 300;
    tsr::plan::plan_kind(tight, tsr::opl::K_QSA_SELECT, s, ql::NARGS, &kp);
    EXPECT(kp.status == RET_SCRATCH, "select at 300 lines: 0x%x", kp.status);
    // the table
    EXPECT(tsr::opl::kind_nargs(tsr::opl::K_QSA_SCORE) == 25u && tsr::opl::kind_nargs(tsr::opl::K_QSA_SELECT) == 12u, "nargs");
    EXPECT(tsr::opl::kind_rev(tsr::opl::K_QSA_SCORE) == 1u && tsr::opl::kind_rev(tsr::opl::K_QSA_SELECT) == 1u, "rev");
    EXPECT(strcmp(tsr::opl::kind_name(tsr::opl::K_QSA_SCORE), "QSA_SCORE") == 0, "name");
    if (g_fail) {
        fprintf(stderr, "test_fw_qsa_plan: %d FAILED of %d checks\n", g_fail, g_checks);
        return 1;
    }
    printf("test_fw_qsa_plan: all %d checks passed\n", g_checks);
    return 0;
}
