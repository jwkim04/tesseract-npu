// test-tsr-mtp.cpp — ctest ggml_tesseract_mtp_* (docs/design/06-software-verification.md §7.11, SW-83, SW-112): the verification
// batch of multi-token prediction on the device. A context with n_rs_seq = K keeps the inputs of the last K + 1 tokens of every
// recurrent cell as pending (llama.cpp's rs_replay), so one decode of [id_last, d_0 .. d_{K-1}] returns the logits of K + 1
// positions, and the decode after a rollback first replays the pending tokens that the rollback kept. The test drives llama.cpp's
// own protocol (llama_decode of the batch with every output flagged, llama_memory_seq_rm of the rejected tail, the next decode
// replaying what is left) with drafts that are the true continuation up to a chosen position and a wrong token after it, so that
// every accepted length 0 .. K and every rollback runs, on a model that has no MTP head to draw drafts from. Besides: a plain
// one-token decode between verifications (replay, no keep), a prompt that continues a sequence that has pending tokens (a prefill
// that replays first), and a sequence copy of a sequence with pending tokens followed by a step on the copy (a cell move).
//
// It checks, on the device (the simulator or the card, TSR_DEVICE):
//   - the logits of every row of a verification batch against the logits of plain decoding on the same device (one token per
//     decode; the device's numerics per token do not depend on T) and against the CPU backend (cosine, top-1);
//   - after a rollback, the next steps against the same reference: the rollback restored the state that plain decoding
//     would have had (for the recurrent state: bit for bit, which is what the logits of the following rows show);
//   - that the whole verification graph is one launch (TSR_STATS-free: the backend's counters hook);
//   - SW-115: that the steps after a verification take their pending tokens from the snapshot slots of the backend (the counters of
//     the hook) and that every write of a cell the slots do not know about makes the next step replay: a state reload, a new sequence
//     on a used cell, a second sequence, a sequence copy. In every case the rows are those of plain decoding, bit for bit. A ubatch
//     of two sequences runs its conv and recurrence on the CPU, so its rows and those after it are checked by cosine, and bit for
//     bit against the ubatch with the sequences in the other order and against a second context that loaded the states after it
//     (joint_case).
//   - the snapshot area running out (TSR_TEST_SNAP_CAP_KIB, a test knob of the backend that caps the area): the backend turns the
//     slots off (the counters hook reports it once; the backend prints one warning) and runs the replay without them, no abort, the
//     rows those of plain decoding, Pivot's cost form unchanged. With the
//     knob set in the environment the whole run is capped from the first launch; with the argument `late` the cap is set after
//     a context has taken its slots, and a second context's layers do not fit (cap_late_case); with `grow` the cap lets the window
//     double, the slots stay on and serve both contexts.
//   test-tsr-mtp <model.gguf> [K] [steps] [late|grow]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

static int g_fail = 0;

#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);     \
            fprintf(stderr, __VA_ARGS__);                                         \
            fprintf(stderr, "\n");                                                \
            g_fail++;                                                             \
        }                                                                         \
    } while (0)

typedef bool (*counters_fn)(ggml_backend_dev_t, uint64_t *, size_t);
typedef bool (*gdn_counters_fn)(ggml_backend_dev_t, uint64_t *, size_t);

static llama_context * make_ctx(llama_model * m, bool device, uint32_t n_rs_seq, uint32_t n_seq_max = 1) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = 64;
    p.n_ubatch = 16;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k = GGML_TYPE_Q8_0;
    p.type_v = GGML_TYPE_Q8_0;
    p.offload_kqv = device;
    p.n_rs_seq = n_rs_seq;
    p.n_seq_max = n_seq_max;
    p.kv_unified = n_seq_max > 1;               // one KV stream: the device's attention takes one (SW §8 R10)
    return llama_init_from_model(m, p);
}

// decode tokens at positions pos0 .. with the logits of every row
static int decode_rows(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int seq = 0, bool all_logits = true) {
    llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
    b.n_tokens = (int) toks.size();
    for (int i = 0; i < b.n_tokens; ++i) {
        b.token[i] = toks[(size_t) i];
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = all_logits || i + 1 == b.n_tokens ? 1 : 0;
    }
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

static std::vector<float> row_of(llama_context * ctx, int i, int nv) {
    const float * l = llama_get_logits_ith(ctx, i);
    return std::vector<float>(l, l + nv);
}

static int argmax(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

static double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / std::sqrt(na * nb);
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A sequence copy of a sequence that has pending tokens, then a step on the copy (llama.cpp gives the copy a cell of its own: the
// state, the conv history and the pending rows are moved there before the step, a cell move with pending tokens), then a step on
// the original again. Every row is the row of plain decoding at its position, bit for bit.
static void seq_copy_case(llama_model * dev_model, int nv, int K) {
    const int len = 9, steps = 6;
    llama_context * ref = make_ctx(dev_model, true, 0);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K, 2);
    CHECK(ref && sp, "seq_cp contexts");
    if (!ref || !sp) return;
    std::vector<llama_token> seq((size_t) len);
    for (int i = 0; i < len; ++i) seq[(size_t) i] = (llama_token) ((i * 7 + 3 + len) % std::max(nv - 4, 1) + 2);
    std::vector<std::vector<float>> ref_rows;
    CHECK(decode_rows(ref, std::vector<llama_token>(seq.begin(), seq.end() - 1), 0) == 0, "reference prefill");
    {
        int pos = len - 1;
        llama_token cur = seq.back();
        for (int s = 0; s < steps * (K + 1) + 4; ++s) {
            CHECK(decode_rows(ref, { cur }, pos) == 0, "reference decode");
            ref_rows.push_back(row_of(ref, 0, nv));
            cur = (llama_token) argmax(ref_rows.back());
            seq.push_back(cur);
            ++pos;
        }
    }
    CHECK(decode_rows(sp, std::vector<llama_token>(seq.begin(), seq.begin() + len - 1), 0, 0) == 0, "prefill");
    llama_memory_t mem = llama_get_memory(sp);
    int pos[2] = { len - 1, len - 1 };          // the position of id_last of each sequence
    int n_equal = 0, n_rows = 0;
    // verification of K drafts on a sequence with p of them accepted (p = -1: all of them, the true continuation); rolls the rest back
    const auto step = [&](int sq, int p) {
        std::vector<llama_token> batch = { seq[(size_t) pos[sq]] };
        for (int i = 0; i < K; ++i) {
            llama_token d = seq[(size_t) (pos[sq] + 1 + i)];
            if (p >= 0 && i >= p) d = (llama_token) ((d + 5 + i) % nv);
            batch.push_back(d);
        }
        CHECK(decode_rows(sp, batch, pos[sq], sq) == 0, "verify decode (sequence %d)", sq);
        const int acc = p < 0 ? K : p;
        for (int i = 0; i <= acc; ++i) {
            const size_t ri = (size_t) (pos[sq] + i - (len - 1));
            const std::vector<float> r = row_of(sp, i, nv);
            const bool eq = ri < ref_rows.size() && same_bits(r, ref_rows[ri]);
            n_rows++;
            n_equal += eq ? 1 : 0;
            CHECK(eq, "seq_cp: sequence %d, row %d at position %d differs from plain decoding", sq, i, pos[sq] + i);
        }
        llama_memory_seq_rm(mem, sq, pos[sq] + acc + 1, -1);
        pos[sq] += acc + 1;
    };
    step(0, -1);                                 // pending tokens on sequence 0
    llama_memory_seq_cp(mem, 0, 1, -1, -1);      // the copy has them too
    pos[1] = pos[0];
    step(1, std::min(1, K));                     // a step on the copy (its cell is a copy of the original's)
    step(0, 0);                                  // and the original goes on from the same position, with its own pending tokens
    step(1, -1);
    step(0, -1);
    printf("  sequence copy, K %d: %d of %d rows bit-identical to plain decoding\n", K, n_equal, n_rows);
    llama_free(ref);
    llama_free(sp);
}

// ---- SW-115: the snapshot slots and what invalidates them ----------------------------------------------------------------------
static ggml_backend_dev_t g_tdev = nullptr;
static gdn_counters_fn g_gc = nullptr;

// [0] layer steps that took their pending tokens from a slot, [1] layer steps that had pending tokens and replayed them
static void snap_counts(uint64_t * use, uint64_t * miss) {
    uint64_t g[8] = {};
    *use = *miss = 0;
    if (g_gc != nullptr && g_gc(g_tdev, g, 8)) {
        *use = g[4];
        *miss = g[5];
    }
}

// the plain decoding of a prompt and its continuation: the tokens and the logits after seq[0 .. i] for i >= len - 1
struct plain_ref {
    int len = 0;
    std::vector<llama_token> seq;
    std::vector<std::vector<float>> rows;
};

static std::vector<llama_token> make_prompt(int len, int nv, int salt) {
    std::vector<llama_token> p((size_t) len);
    for (int i = 0; i < len; ++i) p[(size_t) i] = (llama_token) ((i * (7 + salt) + 3 + len + salt * 5) % std::max(nv - 4, 1) + 2);
    return p;
}

static plain_ref make_ref(llama_model * m, int nv, const std::vector<llama_token> & prompt, int n) {
    plain_ref r;
    r.len = (int) prompt.size();
    r.seq = prompt;
    llama_context * c = make_ctx(m, true, 0);
    CHECK(c != nullptr, "reference context");
    if (c == nullptr) return r;
    CHECK(decode_rows(c, std::vector<llama_token>(prompt.begin(), prompt.end() - 1), 0) == 0, "reference prefill");
    int pos = r.len - 1;
    llama_token cur = prompt.back();
    for (int s = 0; s < n; ++s) {
        CHECK(decode_rows(c, { cur }, pos) == 0, "reference decode");
        r.rows.push_back(row_of(c, 0, nv));
        cur = (llama_token) argmax(r.rows.back());
        r.seq.push_back(cur);
        ++pos;
    }
    llama_free(c);
    return r;
}

struct spec_seq {
    const plain_ref * ref = nullptr;
    int id = 0;
    int pos = 0;                  // the position of id_last
    int n_rows = 0, n_equal = 0;
};

// One verification step of K drafts on a sequence with p of them accepted (p = -1: all, the true continuation), then the rollback.
// Every accepted row is checked against plain decoding.
static void spec_step(llama_context * sp, spec_seq & S, int K, int nv, int p, const char * what) {
    const plain_ref & R = *S.ref;
    std::vector<llama_token> batch = { R.seq[(size_t) S.pos] };
    for (int i = 0; i < K; ++i) {
        llama_token d = R.seq[(size_t) (S.pos + 1 + i)];
        if (p >= 0 && i >= p) d = (llama_token) ((d + 5 + i) % nv);
        batch.push_back(d);
    }
    CHECK(decode_rows(sp, batch, S.pos, S.id) == 0, "%s: verify decode (sequence %d)", what, S.id);
    const int acc = p < 0 ? K : p;
    for (int i = 0; i <= acc; ++i) {
        const size_t ri = (size_t) (S.pos + i - (R.len - 1));
        const bool eq = ri < R.rows.size() && same_bits(row_of(sp, i, nv), R.rows[ri]);
        S.n_rows++;
        S.n_equal += eq ? 1 : 0;
        CHECK(eq, "%s: sequence %d, row %d at position %d differs from plain decoding", what, S.id, i, S.pos + i);
    }
    llama_memory_seq_rm(llama_get_memory(sp), S.id, S.pos + acc + 1, -1);
    S.pos += acc + 1;
}

// The counters of a step: how many layer steps took a slot and how many replayed.
struct snap_delta {
    uint64_t u0, m0;
    snap_delta() { snap_counts(&u0, &m0); }
    void get(uint64_t * u, uint64_t * m) const {
        uint64_t u1, m1;
        snap_counts(&u1, &m1);
        *u = u1 - u0;
        *m = m1 - m0;
    }
};

// A state reload: the sequence is saved after a step, goes on for two more steps (the slots now belong to those), and is loaded back
// (llama.cpp writes the cells of the state, the conv history and the pending rows through the backend). The step after the load must
// replay (the slots are not those of the loaded state) and must give the rows of plain decoding.
static void reload_case(llama_model * dev_model, int nv, int K) {
    const int len = 9;
    const plain_ref R = make_ref(dev_model, nv, make_prompt(len, nv, 0), 8 * (K + 1) + 4);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K);
    CHECK(sp != nullptr, "reload context");
    if (sp == nullptr) return;
    CHECK(decode_rows(sp, std::vector<llama_token>(R.seq.begin(), R.seq.begin() + len - 1), 0) == 0, "prefill");
    spec_seq S;
    S.ref = &R;
    S.pos = len - 1;
    spec_step(sp, S, K, nv, -1, "reload");
    snap_delta d1;
    spec_step(sp, S, K, nv, -1, "reload");                      // a step after a step: the slots serve it
    uint64_t u = 0, m = 0;
    d1.get(&u, &m);
    CHECK(u > 0 && m == 0, "a step after a verification takes the slots (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    std::vector<uint8_t> blob(llama_state_seq_get_size(sp, 0));
    const size_t got = llama_state_seq_get_data(sp, blob.data(), blob.size(), 0);
    CHECK(got == blob.size() && got > 0, "state save (%zu of %zu bytes)", got, blob.size());
    const int pos_saved = S.pos;
    spec_step(sp, S, K, nv, 0, "reload");                       // the sequence goes on (rejects its drafts: other tokens pending)
    spec_step(sp, S, K, nv, -1, "reload");
    llama_memory_seq_rm(llama_get_memory(sp), 0, -1, -1);
    const size_t set = llama_state_seq_set_data(sp, blob.data(), blob.size(), 0);
    CHECK(set == blob.size(), "state load (%zu of %zu bytes)", set, blob.size());
    S.pos = pos_saved;
    snap_delta d2;
    spec_step(sp, S, K, nv, -1, "reload");
    d2.get(&u, &m);
    CHECK(m > 0 && u == 0, "the step after a state load replays (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    snap_delta d3;
    spec_step(sp, S, K, nv, std::min(1, K), "reload");          // and the slots of that step serve the next
    spec_step(sp, S, K, nv, -1, "reload");
    d3.get(&u, &m);
    CHECK(u > 0, "after the reload the slots serve again (took %llu)", (unsigned long long) u);
    printf("  state reload, K %d: %d of %d rows bit-identical to plain decoding\n", K, S.n_equal, S.n_rows);
    llama_free(sp);
}

// A new sequence on a used cell: the sequence is removed and another prompt takes its id (and its cell: a FILL clears it). Then the
// first replaying step of the new sequence must not take the old slots, and the rows are those of plain decoding of the new prompt.
static void new_seq_case(llama_model * dev_model, int nv, int K) {
    const int len1 = 11, len2 = 7;
    const plain_ref R1 = make_ref(dev_model, nv, make_prompt(len1, nv, 1), 6 * (K + 1) + 4);
    const plain_ref R2 = make_ref(dev_model, nv, make_prompt(len2, nv, 2), 6 * (K + 1) + 4);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K);
    CHECK(sp != nullptr, "new sequence context");
    if (sp == nullptr) return;
    CHECK(decode_rows(sp, std::vector<llama_token>(R1.seq.begin(), R1.seq.begin() + len1 - 1), 0) == 0, "prefill");
    spec_seq A;
    A.ref = &R1;
    A.pos = len1 - 1;
    spec_step(sp, A, K, nv, -1, "new sequence");
    spec_step(sp, A, K, nv, -1, "new sequence");
    llama_memory_seq_rm(llama_get_memory(sp), 0, -1, -1);
    CHECK(decode_rows(sp, std::vector<llama_token>(R2.seq.begin(), R2.seq.begin() + len2 - 1), 0) == 0, "second prefill");
    spec_seq B;
    B.ref = &R2;
    B.pos = len2 - 1;
    snap_delta d;
    spec_step(sp, B, K, nv, -1, "new sequence");                // r = 0: nothing is replayed
    spec_step(sp, B, K, nv, std::min(1, K), "new sequence");    // replays the first step's tokens: from that step's slots
    spec_step(sp, B, K, nv, -1, "new sequence");
    uint64_t u = 0, m = 0;
    d.get(&u, &m);
    CHECK(u > 0 && m == 0, "the new sequence takes its own slots (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    printf("  new sequence on a used cell, K %d: %d of %d rows bit-identical to plain decoding\n", K, A.n_equal + B.n_equal, A.n_rows + B.n_rows);
    llama_free(sp);
}

// Two sequences in one context, a step of one after a step of the other: a cell of its own each, one set of slots that the last step
// wrote. Alternating steps never find their slots (the other sequence's step wrote them), so they replay; two steps of one sequence
// in a row do not. The rows are those of plain decoding of each sequence.
static void two_seq_case(llama_model * dev_model, int nv, int K) {
    const int len1 = 9, len2 = 12;
    const plain_ref R1 = make_ref(dev_model, nv, make_prompt(len1, nv, 3), 8 * (K + 1) + 4);
    const plain_ref R2 = make_ref(dev_model, nv, make_prompt(len2, nv, 4), 8 * (K + 1) + 4);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K, 2);
    CHECK(sp != nullptr, "two sequence context");
    if (sp == nullptr) return;
    CHECK(decode_rows(sp, std::vector<llama_token>(R1.seq.begin(), R1.seq.begin() + len1 - 1), 0, 0) == 0, "prefill of sequence 0");
    CHECK(decode_rows(sp, std::vector<llama_token>(R2.seq.begin(), R2.seq.begin() + len2 - 1), 0, 1) == 0, "prefill of sequence 1");
    spec_seq A, B;
    A.ref = &R1;
    A.id = 0;
    A.pos = len1 - 1;
    B.ref = &R2;
    B.id = 1;
    B.pos = len2 - 1;
    spec_step(sp, A, K, nv, -1, "two sequences");
    spec_step(sp, B, K, nv, -1, "two sequences");
    snap_delta d1;
    spec_step(sp, A, K, nv, -1, "two sequences");               // the pending tokens of A: B's step wrote the slots since
    spec_step(sp, B, K, nv, std::min(1, K), "two sequences");
    spec_step(sp, A, K, nv, 0, "two sequences");
    uint64_t u = 0, m = 0;
    d1.get(&u, &m);
    CHECK(u == 0 && m > 0, "alternating sequences replay (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    snap_delta d2;
    spec_step(sp, A, K, nv, -1, "two sequences");               // two steps of one sequence in a row: the second takes the slots
    spec_step(sp, A, K, nv, -1, "two sequences");
    d2.get(&u, &m);
    CHECK(u > 0, "two steps of one sequence in a row take the slots (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    spec_step(sp, B, K, nv, -1, "two sequences");
    spec_step(sp, B, K, nv, -1, "two sequences");
    printf("  two sequences, K %d: %d of %d rows bit-identical to plain decoding\n", K, A.n_equal + B.n_equal, A.n_rows + B.n_rows);
    llama_free(sp);
}

// A cell that is overwritten by a copy: sequence 0 steps last (the slots and the record are its cell's), is removed, and the state of
// sequence 1 is copied to sequence 0 (llama.cpp gives it the cell that was just freed: a move of cells into the cell of the record).
// The step on the copy has pending tokens and runs on the same cell as the step that wrote the slots; only the move in its graph shows
// that the cell is not the one they belong to.
static void copy_over_case(llama_model * dev_model, int nv, int K) {
    const int len1 = 9, len2 = 12;
    const plain_ref R1 = make_ref(dev_model, nv, make_prompt(len1, nv, 5), 6 * (K + 1) + 4);
    const plain_ref R2 = make_ref(dev_model, nv, make_prompt(len2, nv, 6), 6 * (K + 1) + 4);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K, 2);
    CHECK(sp != nullptr, "copy over context");
    if (sp == nullptr) return;
    CHECK(decode_rows(sp, std::vector<llama_token>(R1.seq.begin(), R1.seq.begin() + len1 - 1), 0, 0) == 0, "prefill of sequence 0");
    CHECK(decode_rows(sp, std::vector<llama_token>(R2.seq.begin(), R2.seq.begin() + len2 - 1), 0, 1) == 0, "prefill of sequence 1");
    spec_seq A, B;
    A.ref = &R1;
    A.id = 0;
    A.pos = len1 - 1;
    B.ref = &R2;
    B.id = 1;
    B.pos = len2 - 1;
    spec_step(sp, B, K, nv, -1, "copy over");
    spec_step(sp, A, K, nv, -1, "copy over");                    // the last step: its slots and record are cell 0's
    llama_memory_t mem = llama_get_memory(sp);
    llama_memory_seq_rm(mem, 0, -1, -1);
    llama_memory_seq_cp(mem, 1, 0, -1, -1);
    spec_seq C;                                                  // sequence 0 now holds what sequence 1 holds
    C.ref = &R2;
    C.id = 0;
    C.pos = B.pos;
    snap_delta d;
    spec_step(sp, C, K, nv, -1, "copy over");
    uint64_t u = 0, m = 0;
    d.get(&u, &m);
    CHECK(u == 0 && m > 0, "the step on a cell that a copy overwrote replays (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
    spec_step(sp, C, K, nv, -1, "copy over");
    printf("  copy over a cell, K %d: %d of %d rows bit-identical to plain decoding\n", K, A.n_equal + B.n_equal + C.n_equal, A.n_rows + B.n_rows + C.n_rows);
    llama_free(sp);
}

// One verification step of K true drafts (all accepted) on a sequence, checked against plain decoding by cosine only: the rows.
static std::vector<std::vector<float>> loose_step(llama_context * ctx, spec_seq & S, int K, int nv, const char * what, double * worst) {
    const plain_ref & R = *S.ref;
    std::vector<llama_token> batch;
    for (int i = 0; i <= K; ++i) batch.push_back(R.seq[(size_t) (S.pos + i)]);
    CHECK(decode_rows(ctx, batch, S.pos, S.id) == 0, "%s: verify decode (sequence %d)", what, S.id);
    std::vector<std::vector<float>> rows;
    for (int i = 0; i <= K; ++i) {
        rows.push_back(row_of(ctx, i, nv));
        const size_t ri = (size_t) (S.pos + i - (R.len - 1));
        const bool have = ri < R.rows.size();
        const bool eq = have && same_bits(rows.back(), R.rows[ri]);
        const double cs = have ? cosine(rows.back(), R.rows[ri]) : 0.0;
        S.n_rows++;
        S.n_equal += eq ? 1 : 0;
        *worst = std::min(*worst, cs);
        CHECK(have && (eq || cs > 0.999), "%s: sequence %d, row %d at position %d: cosine %.8f against plain decoding", what, S.id, i, S.pos + i, cs);
    }
    S.pos += K + 1;
    return rows;
}

// A ubatch of two sequences between two steps of sequence 0 (llama.cpp puts the sequences of one decode into one ubatch). The device
// takes the replay form of one sequence only (SW-112, SW-113): in a ubatch of two, the conv window, the SSM_CONV, the q and k norms and the
// replay GATED_DELTA_NET run on the CPU, and only the state, history and pending CPYs into the cells and the element-wise ops run on the
// device: no replay layer of the graph, yet the cell of sequence 0 is written. The step after it must replay.
// The rows of that ubatch, and of every step after it, are not those of plain decoding bit for bit: ggml-cpu's SSM_CONV, as built here,
// sums the taps with fused multiply-adds (the compiler contracts its loop), where the SSM_CONV kind rounds each product (SW §7.10), so a
// conv output can differ in its last bit. The q8_0 activations of the next MUL_MAT absorb most such differences, not all of them. These
// rows are checked against plain decoding by cosine. Two bit-exact checks: (1) the ubatch with the sequences in the other order, from the
// same states, gives the same rows for each sequence (a per-sequence mix-up of the device writes would show); (2) a second context loads
// the states of both sequences after the ubatch (a state load, so its first steps replay) and takes the same steps. Its rows must equal
// this context's bit for bit, which a step that took stale slots would break.
// p: the drafts of the joint ubatch that are accepted (-1: all). count: assert on the snapshot counters (off without slots).
// salt0, salt1: the prompts of the two sequences.
static void joint_case(llama_model * dev_model, int nv, int K, int p, bool count, int salt0 = 3, int salt1 = 4) {
    const int len1 = 9, len2 = 12;
    const plain_ref R1 = make_ref(dev_model, nv, make_prompt(len1, nv, salt0), 8 * (K + 1) + 4);
    const plain_ref R2 = make_ref(dev_model, nv, make_prompt(len2, nv, salt1), 8 * (K + 1) + 4);
    llama_context * sp = make_ctx(dev_model, true, (uint32_t) K, 2);
    llama_context * cp = make_ctx(dev_model, true, (uint32_t) K, 2);
    CHECK(sp != nullptr && cp != nullptr, "joint contexts");
    if (sp == nullptr || cp == nullptr) return;
    CHECK(decode_rows(sp, std::vector<llama_token>(R1.seq.begin(), R1.seq.begin() + len1 - 1), 0, 0) == 0, "prefill of sequence 0");
    CHECK(decode_rows(sp, std::vector<llama_token>(R2.seq.begin(), R2.seq.begin() + len2 - 1), 0, 1) == 0, "prefill of sequence 1");
    spec_seq A, B;
    A.ref = &R1;
    A.id = 0;
    A.pos = len1 - 1;
    B.ref = &R2;
    B.id = 1;
    B.pos = len2 - 1;
    spec_step(sp, B, K, nv, -1, "joint");
    spec_step(sp, A, K, nv, -1, "joint");
    spec_step(sp, A, K, nv, -1, "joint");                        // the slots and the record are those of cell 0
    double worst = 1.0;
    // a third context takes the states of both sequences before the ubatch and decodes the same ubatch with the sequences in the other
    // order: the rows of a sequence do not depend on its place in the ubatch, bit for bit (a per-sequence mix-up of the device writes shows)
    llama_context * cr = make_ctx(dev_model, true, (uint32_t) K, 2);
    CHECK(cr != nullptr, "joint order context");
    if (cr == nullptr) {
        llama_free(sp);
        llama_free(cp);
        return;
    }
    for (const spec_seq * s : { &A, &B }) {
        std::vector<uint8_t> blob(llama_state_seq_get_size(sp, s->id));
        const size_t got = llama_state_seq_get_data(sp, blob.data(), blob.size(), s->id);
        const size_t set = llama_state_seq_set_data(cr, blob.data(), blob.size(), s->id);
        CHECK(got == blob.size() && got > 0 && set == got, "state copy of sequence %d into the order context (%zu, %zu of %zu bytes)", s->id,
              got, set, blob.size());
    }
    // the joint decode: place[s] is the place of sequence s in the ubatch
    const auto joint_decode = [&](llama_context * ctx, const int place[2]) {
        llama_batch b = llama_batch_init(2 * (K + 1), 0, 1);
        b.n_tokens = 2 * (K + 1);
        const spec_seq * S[2] = { &A, &B };
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i <= K; ++i) {
                const int j = place[s] * (K + 1) + i;
                llama_token d = S[s]->ref->seq[(size_t) (S[s]->pos + i)];
                if (i >= 1 && p >= 0 && i - 1 >= p) d = (llama_token) ((d + 5 + i) % nv);
                b.token[j] = d;
                b.pos[j] = S[s]->pos + i;
                b.n_seq_id[j] = 1;
                b.seq_id[j][0] = S[s]->id;
                b.logits[j] = 1;
            }
        }
        CHECK(llama_decode(ctx, b) == 0, "joint decode");
        llama_batch_free(b);
    };
    {
        spec_seq * S[2] = { &A, &B };
        const int fwd[2] = { 0, 1 }, rev[2] = { 1, 0 };
        joint_decode(cr, rev);
        std::vector<std::vector<float>> rrows;                     // the rows of the reversed ubatch, by sequence and row
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i <= K; ++i) rrows.push_back(row_of(cr, rev[s] * (K + 1) + i, nv));
        }
        joint_decode(sp, fwd);
        int n_ord = 0;
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i <= K; ++i) n_ord += same_bits(rrows[(size_t) (s * (K + 1) + i)], row_of(sp, s * (K + 1) + i, nv)) ? 1 : 0;
        }
        CHECK(n_ord == 2 * (K + 1), "joint ubatch: %d of %d rows equal those of the ubatch with the sequences in the other order", n_ord, 2 * (K + 1));
        llama_free(cr);
        const int acc = p < 0 ? K : p;
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i <= acc; ++i) {
                const size_t ri = (size_t) (S[s]->pos + i - (S[s]->ref->len - 1));
                const std::vector<float> r = row_of(sp, s * (K + 1) + i, nv);
                const bool have = ri < S[s]->ref->rows.size();
                const bool eq = have && same_bits(r, S[s]->ref->rows[ri]);
                const double cs = have ? cosine(r, S[s]->ref->rows[ri]) : 0.0;
                S[s]->n_rows++;
                S[s]->n_equal += eq ? 1 : 0;
                worst = std::min(worst, cs);
                CHECK(have && (eq || cs > 0.999), "joint ubatch: sequence %d, row %d: cosine %.8f against plain decoding", S[s]->id, i, cs);
            }
            llama_memory_seq_rm(llama_get_memory(sp), S[s]->id, S[s]->pos + acc + 1, -1);
            S[s]->pos += acc + 1;
        }
    }
    // the second context: the states of both sequences after the joint ubatch (cells, conv history, pending rows, KV)
    for (const spec_seq * s : { &A, &B }) {
        std::vector<uint8_t> blob(llama_state_seq_get_size(sp, s->id));
        const size_t got = llama_state_seq_get_data(sp, blob.data(), blob.size(), s->id);
        const size_t set = llama_state_seq_set_data(cp, blob.data(), blob.size(), s->id);
        CHECK(got == blob.size() && got > 0 && set == got, "state copy of sequence %d (%zu, %zu of %zu bytes)", s->id, got, set, blob.size());
    }
    spec_seq A2 = A, B2 = B;
    std::vector<std::vector<float>> rows, rows2;
    const auto steps = [&](llama_context * ctx, spec_seq & a, spec_seq & bq, std::vector<std::vector<float>> & out, bool first) {
        uint64_t u = 0, m = 0;
        snap_delta d;
        for (const auto & r : loose_step(ctx, a, K, nv, "after the joint ubatch", &worst)) out.push_back(r);   // the pending tokens of the joint ubatch
        d.get(&u, &m);
        if (first) {
            CHECK(!count || (u == 0 && m > 0), "the step after a joint ubatch replays (took %llu, replayed %llu)", (unsigned long long) u, (unsigned long long) m);
        }
        for (const auto & r : loose_step(ctx, a, K, nv, "after the joint ubatch", &worst)) out.push_back(r);
        for (const auto & r : loose_step(ctx, bq, K, nv, "after the joint ubatch", &worst)) out.push_back(r);
        for (const auto & r : loose_step(ctx, bq, K, nv, "after the joint ubatch", &worst)) out.push_back(r);
    };
    steps(sp, A, B, rows, true);
    steps(cp, A2, B2, rows2, false);
    int n_same = 0;
    for (size_t i = 0; i < rows.size() && i < rows2.size(); ++i) n_same += same_bits(rows[i], rows2[i]) ? 1 : 0;
    CHECK(rows.size() == rows2.size() && n_same == (int) rows.size(),
          "joint ubatch: %d of %zu rows after it equal those of a context that loaded the states after it", n_same, rows.size());
    printf("  joint ubatch, K %d, %d accepted, prompts %d/%d: %d of %d rows bit-identical to plain decoding (worst cosine %.8f); "
           "%d of %zu rows after it bit-identical to the state-loaded context\n", K, p < 0 ? K : p, salt0, salt1, A.n_equal + B.n_equal,
           A.n_rows + B.n_rows, worst, n_same, rows.size());
    llama_free(sp);
    llama_free(cp);
}

// [6] the times the backend turned the snapshot slots off, [7] 1 when Pivot costs the replay layer as a state copy (fixed at the open)
static uint64_t counter_of(int idx) {
    uint64_t g[8] = {};
    if (g_gc != nullptr && g_gc(g_tdev, g, 8)) return g[idx];
    return ~0ull;
}

// The snapshot area runs out in the middle of a run: a context takes its slots (the steps after a verification use them), then the cap
// is set and a second context's layers do not fit. The backend turns the slots off for the device with one warning; both contexts go
// on with the rows of plain decoding, bit for bit (the first one's slots are gone, its next steps replay), and no step takes a slot.
static void cap_late_case(llama_model * dev_model, int nv, int K, bool grow) {
    const int len1 = 9, len2 = 11;
    const plain_ref R1 = make_ref(dev_model, nv, make_prompt(len1, nv, 4), 8 * (K + 1) + 4);
    const plain_ref R2 = make_ref(dev_model, nv, make_prompt(len2, nv, 5), 8 * (K + 1) + 4);
    llama_context * c1 = make_ctx(dev_model, true, (uint32_t) K);
    CHECK(c1 != nullptr, "cap context 1");
    if (c1 == nullptr) return;
    CHECK(decode_rows(c1, std::vector<llama_token>(R1.seq.begin(), R1.seq.begin() + len1 - 1), 0) == 0, "prefill 1");
    spec_seq A;
    A.ref = &R1;
    A.pos = len1 - 1;
    snap_delta before;
    const uint64_t pivot_form = counter_of(7);
    CHECK(counter_of(6) == 0, "the slots are on before the cap");
    spec_step(c1, A, K, nv, -1, "cap");
    spec_step(c1, A, K, nv, std::min(1, K), "cap");
    spec_step(c1, A, K, nv, -1, "cap");
    uint64_t u = 0, m = 0;
    before.get(&u, &m);
    CHECK(u > 0, "before the cap the slots serve (took %llu)", (unsigned long long) u);
    // grow: the cap lets a window twice the one in use replace it (64 MiB), so the second context's layers fit and the slots stay on (the first
    // context's slots are lost once). Else the cap is the window in use: the area that would replace it is no larger, so the slots turn
    // off (they must not be cleared at every switch between the contexts).
    setenv("TSR_TEST_SNAP_CAP_KIB", grow ? "65536" : "1024", 1);
    llama_context * c2 = make_ctx(dev_model, true, (uint32_t) K);
    CHECK(c2 != nullptr, "cap context 2");
    if (c2 == nullptr) {
        llama_free(c1);
        return;
    }
    CHECK(decode_rows(c2, std::vector<llama_token>(R2.seq.begin(), R2.seq.begin() + len2 - 1), 0) == 0, "prefill 2");
    spec_seq B;
    B.ref = &R2;
    B.pos = len2 - 1;
    snap_delta after;
    spec_step(c2, B, K, nv, -1, "cap");
    spec_step(c2, B, K, nv, std::min(1, K), "cap");
    spec_step(c1, A, K, nv, -1, "cap");
    spec_step(c2, B, K, nv, -1, "cap");
    spec_step(c1, A, K, nv, std::min(1, K), "cap");
    spec_step(c1, A, K, nv, -1, "cap");
    after.get(&u, &m);
    if (grow) {
        CHECK(u > 0, "after the larger window the slots serve (took %llu)", (unsigned long long) u);
        CHECK(counter_of(6) == 0, "the slots were turned off (%llu)", (unsigned long long) counter_of(6));
    } else {
        CHECK(u == 0, "after the cap no step takes a slot (took %llu)", (unsigned long long) u);
        CHECK(counter_of(6) == 1, "the slots were turned off once (%llu)", (unsigned long long) counter_of(6));
    }
    CHECK(counter_of(7) == pivot_form, "Pivot's cost form changed with the turn-off (%llu, at the open %llu)", (unsigned long long) counter_of(7),
          (unsigned long long) pivot_form);
    unsetenv("TSR_TEST_SNAP_CAP_KIB");
    printf("  snapshot area %s in the middle of a run, K %d: %d of %d rows bit-identical to plain decoding\n", grow ? "grown" : "capped", K,
           A.n_equal + B.n_equal, A.n_rows + B.n_rows);
    llama_free(c1);
    llama_free(c2);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test-tsr-mtp <model.gguf> [K] [steps] [late|grow]\n");
        return 2;
    }
    const int K = argc > 2 ? atoi(argv[2]) : 3;
    const int steps = argc > 3 ? atoi(argv[3]) : 12;
    const bool cap_grow = argc > 4 && strcmp(argv[4], "grow") == 0;
    const bool cap_late = argc > 4 && (strcmp(argv[4], "late") == 0 || cap_grow);
    const bool cap_all = getenv("TSR_TEST_SNAP_CAP_KIB") != nullptr;           // capped from the first launch
    if (cap_late && cap_all) {
        fprintf(stderr, "late: TSR_TEST_SNAP_CAP_KIB must not be set\n");
        return 2;
    }
    setenv("TSR_STATS", "1", 0);                 // the counters of the GATED_DELTA_NET records that the test asserts on
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * dev_model = llama_model_load_from_file(argv[1], mp);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t only_cpu[2] = { cpu, nullptr };
    llama_model_params mc = llama_model_default_params();
    mc.n_gpu_layers = 0;
    mc.devices = only_cpu;
    llama_model * cpu_model = llama_model_load_from_file(argv[1], mc);
    if (dev_model == nullptr || cpu_model == nullptr) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 2;
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(cpu_model));
    ggml_backend_dev_t tdev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "Tesseract", 9) == 0) {
            tdev = ggml_backend_dev_get(i);
        }
    }
    counters_fn counters = tdev ? (counters_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(tdev), "ggml_backend_tesseract_counters") : nullptr;
    auto launches = [&]() {
        uint64_t c[8] = {};
        return counters && counters(tdev, c, 8) ? c[6] : 0;
    };

    // prompt lengths: shorter than K + 1, one ubatch, several ubatches (n_ubatch 16)
    const int lens[] = { 3, 9, 37 };
    for (int len : lens) {
        std::vector<llama_token> prompt((size_t) len);
        for (int i = 0; i < len; ++i) {
            prompt[(size_t) i] = (llama_token) ((i * 7 + 3 + len) % std::max(nv - 4, 1) + 2);
        }
        // the reference: plain decoding on the device (one token per decode), the true continuation and every row's logits
        llama_context * ref = make_ctx(dev_model, true, 0);
        llama_context * cc = make_ctx(cpu_model, false, 0);
        llama_context * sp = make_ctx(dev_model, true, (uint32_t) K);
        CHECK(ref && cc && sp, "contexts");
        if (!ref || !cc || !sp) return 2;
        // a target without recurrent layers keeps no snapshots (llama.cpp clamps n_rs_seq to 0) and rolls back by KV removal
        const bool recurrent = llama_model_is_recurrent(dev_model) || llama_model_is_hybrid(dev_model);
        CHECK(llama_n_rs_seq(sp) == (recurrent ? (uint32_t) K : 0u), "n_rs_seq %u", llama_n_rs_seq(sp));
        std::vector<llama_token> seq = prompt;                       // prompt, then the plain continuation
        std::vector<std::vector<float>> ref_rows;                    // logits after seq[0 .. i] for i >= len - 1
        std::vector<std::vector<float>> cpu_rows;
        {
            std::vector<llama_token> head(prompt.begin(), prompt.end() - 1);
            if (!head.empty()) {
                CHECK(decode_rows(ref, head, 0) == 0 && decode_rows(cc, head, 0) == 0, "prefill");
            }
            int pos = (int) head.size();
            llama_token cur = prompt.back();
            for (int s = 0; s < steps * (K + 1) + 2; ++s) {
                CHECK(decode_rows(ref, { cur }, pos) == 0 && decode_rows(cc, { cur }, pos) == 0, "plain decode");
                ref_rows.push_back(row_of(ref, 0, nv));
                cpu_rows.push_back(row_of(cc, 0, nv));
                cur = (llama_token) argmax(ref_rows.back());
                seq.push_back(cur);
                ++pos;
            }
        }
        // the speculative context: the prompt but its last token in one go (n_batch 64, ubatches of 16: more than K + 1 tokens
        // in a ubatch, so the snapshots cover only the trailing K + 1), then verification batches
        {
            std::vector<llama_token> head(prompt.begin(), prompt.end() - 1);
            if (!head.empty()) CHECK(decode_rows(sp, head, 0) == 0, "prefill (n_rs_seq %d)", K);
        }
        int pos = len - 1;                    // position of id_last = seq[pos]
        int n_equal_rows = 0, n_rows = 0, tmiss = 0, hist[16] = {}, n_plain_between = 0;
        double worst_cos_cpu = 1.0;
        const uint64_t l0 = launches();
        uint64_t n_verify = 0;
        for (int s = 0; s < steps && pos + K + 1 < (int) seq.size(); ++s) {
            if (recurrent && s % 5 == 4 && pos + 1 < (int) seq.size()) {
                // a plain one-token decode between two verifications: it replays what the rollback kept and keeps nothing (T = 1)
                CHECK(decode_rows(sp, { seq[(size_t) pos] }, pos) == 0, "plain decode between verifications (step %d)", s);
                const std::vector<float> r1 = row_of(sp, 0, nv);
                const size_t ri1 = (size_t) (pos - (len - 1));
                CHECK(ri1 < ref_rows.size() && same_bits(r1, ref_rows[ri1]), "step %d: a plain decode between verifications differs from plain decoding", s);
                n_plain_between++;
                pos += 1;
                continue;
            }
            const int nd = (s % 4 == 3 && K > 1) ? K - 1 : K;                      // a shorter draft now and then
            const int p = s % (nd + 1);                                            // accepted drafts: 0 .. nd
            std::vector<llama_token> batch = { seq[(size_t) pos] };
            for (int i = 0; i < nd; ++i) {
                llama_token d = seq[(size_t) (pos + 1 + i)];
                if (i >= p && i == p) d = (llama_token) ((d + 5 + s) % nv);        // the first wrong draft; the rest after it is as good as wrong
                else if (i > p) d = (llama_token) ((d + 11 + s) % nv);
                batch.push_back(d);
            }
            const uint64_t a = launches();
            CHECK(decode_rows(sp, batch, pos) == 0, "verify decode (step %d, T %zu)", s, batch.size());
            const uint64_t b = launches();
            n_verify++;
            if (counters && b - a != 1) {
                CHECK(false, "step %d: the verification took %llu launches, want 1", s, (unsigned long long) (b - a));
            }
            // rows 0 .. p are the logits of contexts that plain decoding had too: after seq[0 .. pos + i]
            int acc = 0;
            for (int i = 0; i <= nd; ++i) {
                const std::vector<float> r = row_of(sp, i, nv);
                if (i > p) break;                                                  // behind the first wrong draft: not a plain context
                const size_t ri = (size_t) (pos + i - (len - 1));
                CHECK(ri < ref_rows.size(), "reference row");
                if (ri >= ref_rows.size()) break;
                const bool eq = same_bits(r, ref_rows[ri]);
                n_equal_rows += eq ? 1 : 0;
                n_rows++;
                const double cs = cosine(r, ref_rows[ri]);
                worst_cos_cpu = std::min(worst_cos_cpu, cosine(r, cpu_rows[ri]));
                tmiss += argmax(r) != argmax(ref_rows[ri]) ? 1 : 0;
                CHECK(cs > 0.99999 || eq, "step %d row %d (T %zu, accepted %d): cosine %.8f against plain decoding", s, i, batch.size(), p, cs);
                acc = i;
            }
            hist[std::min(p, 15)]++;
            // the target accepts the drafts before the wrong one and takes its own token there; roll the rest back
            const int n_acc_tokens = p + 1;                                        // id_last and p drafts stay: positions pos .. pos + p
            llama_memory_seq_rm(llama_get_memory(sp), 0, pos + n_acc_tokens, -1);
            pos += n_acc_tokens;
            (void) acc;
        }
        (void) l0;
        // a prompt that continues the sequence: a batch of more than K + 1 tokens on a cell that has pending tokens (a prefill that
        // replays first; it keeps nothing). The reference: plain decoding of the same tokens in a context without rollback.
        if (recurrent) {
            llama_context * ref2 = make_ctx(dev_model, true, 0);
            CHECK(ref2 != nullptr, "context");
            if (ref2 != nullptr) {
                std::vector<llama_token> history(seq.begin(), seq.begin() + pos);
                CHECK(decode_rows(ref2, history, 0, 0, false) == 0, "reference history");
                std::vector<llama_token> cont;
                for (int i = 0; i < 9 + K; ++i) cont.push_back((llama_token) ((i * 13 + 5 + len) % std::max(nv - 4, 1) + 2));
                CHECK(decode_rows(sp, cont, pos, 0, false) == 0 && decode_rows(ref2, cont, pos, 0, false) == 0, "continuation prompt");
                const float * la = llama_get_logits_ith(sp, -1), * lb = llama_get_logits_ith(ref2, -1);
                CHECK(memcmp(la, lb, sizeof(float) * (size_t) nv) == 0, "prompt %d: the continuation prompt after pending tokens differs from the context without rollback", len);
                llama_free(ref2);
            }
        }
        printf("  prompt %2d tokens, K %d: %llu verify decodes, %d of %d rows bit-identical to plain decoding, top-1 misses %d, "
               "worst cosine against the CPU %.6f, accepted-length histogram", len, K, (unsigned long long) n_verify, n_equal_rows, n_rows,
               tmiss, worst_cos_cpu);
        for (int i = 0; i <= K; ++i) printf(" %d:%d", i, hist[i]);
        printf(", %d plain decodes in between\n", n_plain_between);
        CHECK(tmiss == 0, "prompt %d: %d top-1 misses against plain decoding", len, tmiss);
        // the tiny Gemma 4 (soft-capped logits, Q8_0 on the device against the CPU's rounding) sits a little lower than the Qwen ones
        CHECK(worst_cos_cpu >= (recurrent ? 0.9995 : 0.995), "prompt %d: cosine %.6f against the CPU", len, worst_cos_cpu);
        llama_free(ref);
        llama_free(cc);
        llama_free(sp);
    }
    g_tdev = tdev;
    g_gc = tdev ? (gdn_counters_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(tdev), "ggml_backend_tesseract_gdn_counters") : nullptr;
    const char * snap_env = getenv("TSR_GDN_SNAP");
    const bool snaps = (snap_env == nullptr || strcmp(snap_env, "0") != 0) && !cap_all;
    const char * cell_env0 = getenv("TSR_GDN_CELL");
    const bool snap_check = snaps && (cell_env0 == nullptr || strcmp(cell_env0, "0") != 0) && g_gc != nullptr;
    if (llama_model_is_recurrent(dev_model) || llama_model_is_hybrid(dev_model)) {
        seq_copy_case(dev_model, nv, K);
        if (snap_check && K >= 1) {
            reload_case(dev_model, nv, K);
            new_seq_case(dev_model, nv, K);
            two_seq_case(dev_model, nv, K);
            copy_over_case(dev_model, nv, K);
        }
        if (K >= 1) {
            joint_case(dev_model, nv, K, -1, snap_check);
            joint_case(dev_model, nv, K, 0, snap_check);
            // other prompts: on the tiny Qwen 3.5 model at K = 3 the rows of sequence 0 after the ubatch differ from plain decoding
            joint_case(dev_model, nv, K, -1, snap_check, 1, 11);
        }
        // the replay records ran (the pending tokens were replayed) and the Gated DeltaNet records worked on their state cache cell
        // (SW-82), unless TSR_GDN_CELL = 0 turned the groups off
        gdn_counters_fn gc = tdev ? (gdn_counters_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(tdev), "ggml_backend_tesseract_gdn_counters") : nullptr;
        uint64_t g[4] = {};
        if (gc != nullptr && gc(tdev, g, 4)) {
            const char * cell_env = getenv("TSR_GDN_CELL");
            const bool cells = cell_env == nullptr || strcmp(cell_env, "0") != 0;
            printf("  GATED_DELTA_NET records %llu, on their cell %llu, replay records %llu, replayed tokens %llu\n", (unsigned long long) g[0],
                   (unsigned long long) g[1], (unsigned long long) g[2], (unsigned long long) g[3]);
            CHECK(g[0] > 0 && g[2] > 0 && g[3] >= g[2], "the replay records ran: %llu of %llu records", (unsigned long long) g[2], (unsigned long long) g[0]);
            CHECK(cells ? g[1] == g[0] : g[1] == 0, "GATED_DELTA_NET records on their cell: %llu of %llu (cells %d)", (unsigned long long) g[1],
                  (unsigned long long) g[0], (int) cells);
        } else {
            CHECK(false, "no GATED_DELTA_NET counters");
        }
        if (cap_late) {
            cap_late_case(dev_model, nv, K, cap_grow);
        }
    }
    if (cap_late || cap_all) {
        const bool recurrent_model = llama_model_is_recurrent(dev_model) || llama_model_is_hybrid(dev_model);
        const uint64_t offs = counter_of(6);
        CHECK(offs == (recurrent_model && !cap_grow ? 1u : 0u), "the snapshot slots were turned off %llu times", (unsigned long long) offs);
        printf("  snapshot slots off for lack of room: %llu time(s)\n", (unsigned long long) offs);
    }
    llama_model_free(dev_model);
    llama_model_free(cpu_model);
    llama_backend_free();
    if (g_fail) {
        fprintf(stderr, "test-tsr-mtp: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-mtp: OK\n");
    return 0;
}
