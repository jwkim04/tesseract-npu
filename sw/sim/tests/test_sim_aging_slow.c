// test_sim_aging_slow.c — ctest sim_aging_slow (label slow): the clear point of the dispatcher ages out (CC §8.3, SW-144)
// with no test hook, by pushing 2^27 real LDs after a QCLEAR. After 2^27 - 1 and 2^27 LDs a QACT that depends on the LD just
// pushed is fine; after 2^27 + 1 it is BAD_DEP with ERR_INFO 0; a QCLEAR makes it fine again. (test_sim_queue's
// test_clear_point_aging does the same at once with tsr_q_test_seq_skip; this one pins that the skip stands for real pushes.)
#include "test_sim_util.h"
#include "tsr_sim_int.h"

static const uint32_t ALL = 0xFF00u;   // ISSUE_PUSH: send all eight words

static uint32_t push(tsr_sim * s, tsr_insn i, uint32_t d0) { return tsr_sim_push(s, i.w, d0, TSR_TICKET_NONE, ALL); }
static void idle(tsr_sim * s) { CHECK(tsr_sim_run_until_idle(s, ~0ull), "run until idle"); }

// An LD and a QACT on it; the QACT unit's ERR_CODE afterwards.
static uint32_t probe(tsr_sim * s) {
    const uint32_t t = push(s, tsr_enc_ld(0, 0, 0, 1), TSR_TICKET_NONE);
    push(s, tsr_enc_qact(0, 64, 0, 32, 1, 0), t);
    idle(s);
    return tsr_sim_cw_read(s, TSR_CW_ERR_CODE(TSR_UNIT_QACT));
}

int main(void) {
    const uint64_t HALF = 1ull << 27;
    tsr_config c = TSR_CONFIG_U200;
    tsr_sim * s = tsr_sim_create(&c, NULL);
    CHECK(s != NULL, "create");
    if (s == NULL) return 1;
    const tsr_insn ld = tsr_enc_ld(0, 0, 0, 1);
    tsr_sim_qctrl(s, TSR_QCTRL_QCLEAR);
    idle(s);
    for (uint64_t k = 0; k < HALF - 1; ++k) push(s, ld, TSR_TICKET_NONE);   // the LDs 0 .. 2^27 - 2 after the QCLEAR
    idle(s);
    CHECK(probe(s) == TSR_ERR_NONE, "a QACT on the LD 2^27 - 1 after the QCLEAR is fine");
    CHECK(probe(s) == TSR_ERR_NONE, "a QACT on the LD 2^27 is fine");
    CHECK(probe(s) == TSR_ERR_BAD_DEP, "a QACT on the LD 2^27 + 1 is BAD_DEP");
    CHECK(tsr_sim_cw_read(s, TSR_CW_ERR_INFO(TSR_UNIT_QACT)) == 0, "BAD_DEP records no ERR_INFO");
    tsr_sim_qctrl(s, TSR_QCTRL_QCLEAR);
    idle(s);
    CHECK(probe(s) == TSR_ERR_NONE, "after a QCLEAR the QACT is fine");
    tsr_sim_destroy(s);
    return test_finish("sim_aging_slow");
}
