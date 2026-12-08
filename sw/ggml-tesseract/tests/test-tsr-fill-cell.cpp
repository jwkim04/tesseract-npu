// test-tsr-fill-cell.cpp — ctest ggml_tesseract_fill_cell_* (docs/design/06-software-verification.md §7.10, §7.5 FILL,
// SW-109): llama.cpp clears the recurrent-state cell of a new sequence with an in-place FILL of the cell's view of the cache
// (build_rs: ggml_fill_inplace). The cell holds whatever the sequence before it left, or what an xclbin download left in the
// DRAM, so the device must store the zero, not multiply the old content by it. A Qwen3.5-style tiny model on the device:
//
//   poison    one cell (n_seq_max 1). A sequence ends; the cell is rewritten with NaN in every conv-state and every
//             Gated DeltaNet state value (llama_state_seq_set_data_ext, partial state only), and the content is read back to
//             prove that it is there. A control step that continues the sequence from the cell shows NaN in the logits.
//             (the attention cache of the sequence stays). Then the cell is freed and a new sequence starts on it: its logits must be finite and bit-identical to the same
//             prompt in a context that never held anything (the state starts at zero in both).
//   two       two sequences in one batch (two cells, the clearing of both), single-token steps of both, a finished sequence
//             whose cell is cleared again for a new prompt while the other continues; the logits of every step against the
//             CPU backend (cosine, largest difference against the logit range, as test-tsr-gdn-logits), and the restarted
//             prompt bit-identical to the same prompt in a fresh device context.
//
//   test-tsr-fill-cell <model.gguf> poison|two
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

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

static llama_context * make_ctx(llama_model * m, bool device, uint32_t n_seq) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 256;
    p.n_batch = 64;
    p.n_ubatch = 16;
    p.n_seq_max = n_seq;
    p.kv_unified = true;                 // one KV stream: the device KV planes do not take several (SW §8 R10)
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k = GGML_TYPE_Q8_0;
    p.type_v = GGML_TYPE_Q8_0;
    p.offload_kqv = device;
    return llama_init_from_model(m, p);
}

struct item {
    llama_seq_id seq;
    llama_pos pos0;
    std::vector<llama_token> toks;
};

// One decode of the items (logits of the last token of each); the logits copied out, in the order of the items.
static bool decode(llama_context * ctx, const std::vector<item> & items, int nv, std::vector<std::vector<float>> * out) {
    int n = 0;
    for (const item & it : items) n += (int) it.toks.size();
    llama_batch b = llama_batch_init(n, 0, 1);
    std::vector<int> last;
    b.n_tokens = 0;
    for (const item & it : items) {
        for (size_t i = 0; i < it.toks.size(); ++i) {
            const int k = b.n_tokens++;
            b.token[k] = it.toks[i];
            b.pos[k] = it.pos0 + (llama_pos) i;
            b.n_seq_id[k] = 1;
            b.seq_id[k][0] = it.seq;
            b.logits[k] = i + 1 == it.toks.size();
        }
        last.push_back(b.n_tokens - 1);
    }
    const bool ok = llama_decode(ctx, b) == 0;
    out->clear();
    if (ok) {
        for (int k : last) {
            const float * l = llama_get_logits_ith(ctx, k);
            out->emplace_back(l, l + nv);
        }
    }
    llama_batch_free(b);
    return ok;
}

static int argmax(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

static bool finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct cmp_t {
    double cosine, rel;
    bool top1;
};
static cmp_t compare(const std::vector<float> & a, const std::vector<float> & c) {
    double dot = 0, na = 0, nc = 0, maxd = 0, spread = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * c[i];
        na += (double) a[i] * a[i];
        nc += (double) c[i] * c[i];
        maxd = std::max(maxd, std::fabs((double) a[i] - c[i]));
        spread = std::max(spread, std::fabs((double) c[i]));
    }
    return { dot / std::sqrt(na * nc), maxd / std::max(spread, 1e-9), argmax(a) == argmax(c) };
}

static std::vector<llama_token> prompt(int len, int nv, int salt) {
    std::vector<llama_token> t(len);
    for (int i = 0; i < len; ++i) t[i] = (llama_token) ((i * 7 + 3 + salt * 11 + len) % std::max(nv - 4, 1) + 2);
    return t;
}

// The recurrent part of a sequence's state (partial state only): [magic u32][seq_id i32][cell_count u32][per cell: pos i32,
// n_seq_id u32][s_trans u32][n_layer u32] then, per recurrent layer and per tensor (the conv state, then the Gated DeltaNet
// state), [type i32][row bytes u64][rows of F32]. Calls fn(values, n) on the F32 values of every tensor. False when the buffer
// does not parse to its end (the layout changed).
template <class F> static bool walk_state(std::vector<uint8_t> & buf, F fn) {
    size_t p = 0;
    auto rd = [&](void * dst, size_t n) {
        if (p + n > buf.size()) return false;
        memcpy(dst, buf.data() + p, n);
        p += n;
        return true;
    };
    uint32_t magic = 0, cells = 0, s_trans = 0, n_layer = 0;
    int32_t seq = 0;
    if (!rd(&magic, 4) || magic != 0xaf143cd8u || !rd(&seq, 4) || !rd(&cells, 4)) return false;
    p += (size_t) cells * 8u;
    if (!rd(&s_trans, 4) || !rd(&n_layer, 4) || s_trans != 0) return false;
    size_t n_tensors = 0;
    while (p < buf.size()) {
        int32_t type = 0;
        uint64_t row = 0;
        if (!rd(&type, 4) || !rd(&row, 8) || type != GGML_TYPE_F32 || row == 0 || row % 4 != 0) return false;
        const size_t bytes = (size_t) cells * row;
        if (p + bytes > buf.size()) return false;
        std::vector<float> v(bytes / 4);
        memcpy(v.data(), buf.data() + p, bytes);
        fn(v);
        memcpy(buf.data() + p, v.data(), bytes);
        p += bytes;
        n_tensors++;
    }
    return n_tensors > 0;
}

// Every value of every state tensor becomes NaN.
static bool poison_state(std::vector<uint8_t> & buf, size_t * n_values) {
    const float nan = std::nanf("0x123");
    *n_values = 0;
    return walk_state(buf, [&](std::vector<float> & v) {
        std::fill(v.begin(), v.end(), nan);
        *n_values += v.size();
    });
}

// The number of values that are not finite.
static size_t count_nonfinite(std::vector<uint8_t> buf) {
    size_t n = 0;
    CHECK(walk_state(buf, [&](std::vector<float> & v) {
        for (float x : v) n += !std::isfinite(x);
    }), "the sequence state does not parse as the recurrent layout");
    return n;
}

static std::vector<uint8_t> get_state(llama_context * ctx, llama_seq_id seq) {
    const size_t n = llama_state_seq_get_size_ext(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    std::vector<uint8_t> b(n);
    const size_t w = llama_state_seq_get_data_ext(ctx, b.data(), b.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    b.resize(w);
    return b;
}

static int test_poison(llama_model * dev_model, int nv) {
    const std::vector<llama_token> a = prompt(5, nv, 1), c = prompt(4, nv, 2);
    std::vector<std::vector<float>> out;
    // the reference: the prompt in a context that never held anything
    llama_context * fresh = make_ctx(dev_model, true, 1);
    CHECK(fresh != nullptr, "context");
    if (fresh == nullptr) return 2;
    CHECK(decode(fresh, { { 0, 0, c } }, nv, &out) && out.size() == 1, "fresh decode");
    const std::vector<float> want = out[0];
    CHECK(finite(want), "the reference logits are not finite");

    llama_context * ctx = make_ctx(dev_model, true, 1);
    CHECK(ctx != nullptr, "context");
    if (ctx == nullptr) return 2;
    CHECK(decode(ctx, { { 0, 0, a } }, nv, &out), "prompt A");
    std::vector<uint8_t> st = get_state(ctx, 0);
    size_t nvals = 0;
    CHECK(poison_state(st, &nvals), "the sequence state (%zu bytes) does not parse as the recurrent layout", st.size());
    llama_memory_t mem = llama_get_memory(ctx);
    CHECK(llama_state_seq_set_data_ext(ctx, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == st.size(),
          "the poisoned state was not accepted");
    const std::vector<uint8_t> back = get_state(ctx, 0);
    CHECK(back.size() == st.size() && memcmp(back.data(), st.data(), st.size()) == 0,
          "the cell does not hold the poison (read back %zu of %zu bytes)", back.size(), st.size());
    printf("  poisoned %zu state values of the cell (%zu bytes of sequence state)\n", nvals, st.size());
    // the control: continuing from the poisoned cell, the graph reads it. The logits may stay finite (the quantization of the
    // activations before every matrix product turns a NaN into a number), but the state the step writes back is made of it.
    CHECK(decode(ctx, { { 0, (llama_pos) a.size(), { a.back() } } }, nv, &out) && out.size() == 1, "control step");
    const size_t bad = count_nonfinite(get_state(ctx, 0));
    printf("  a step from the poisoned cell leaves %zu of %zu state values not finite\n", bad, nvals);
    CHECK(bad > nvals / 2, "a step from the NaN state wrote %zu non-finite state values of %zu: the poison did not reach the graph", bad,
          nvals);
    // the cell is freed (llama.cpp keeps its bytes) and a new sequence starts on it: the FILL stores the zero
    CHECK(llama_state_seq_set_data_ext(ctx, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == st.size(), "poison again");
    llama_memory_seq_rm(mem, 0, -1, -1);
    CHECK(decode(ctx, { { 0, 0, c } }, nv, &out) && out.size() == 1, "prompt C on the poisoned cell");
    if (!out.empty()) {
        CHECK(finite(out[0]), "the logits of a new sequence on a NaN cell are not finite: the cell was not cleared");
        CHECK(same_bits(out[0], want), "the logits of a new sequence on a NaN cell differ from the same prompt in a fresh context");
    }
    // the state the new sequence left in the cell is made of the zero it started from, not of the NaN: the same bytes as the
    // fresh context's cell
    const std::vector<uint8_t> cell = get_state(ctx, 0), cell_fresh = get_state(fresh, 0);
    CHECK(count_nonfinite(cell) == 0, "the state of a new sequence on a NaN cell holds non-finite values: the cell was not cleared");
    CHECK(cell.size() == cell_fresh.size() && memcmp(cell.data(), cell_fresh.data(), cell.size()) == 0,
          "the state of a new sequence on a NaN cell differs from the same prompt's in a fresh context");
    // and once more, the sequence goes on from the cleared cell (no clearing)
    const llama_token next = out.empty() ? 2 : (llama_token) argmax(out[0]);
    std::vector<std::vector<float>> o2, w2;
    CHECK(decode(ctx, { { 0, (llama_pos) c.size(), { next } } }, nv, &o2) && decode(fresh, { { 0, (llama_pos) c.size(), { next } } }, nv, &w2),
          "step after the new sequence");
    if (!o2.empty() && !w2.empty()) {
        CHECK(same_bits(o2[0], w2[0]), "the step after the new sequence differs from the fresh context's");
    }
    llama_free(ctx);
    llama_free(fresh);
    return 0;
}

static int test_two(llama_model * dev_model, llama_model * cpu_model, int nv) {
    llama_context * dc = make_ctx(dev_model, true, 2);
    llama_context * cc = make_ctx(cpu_model, false, 2);
    CHECK(dc != nullptr && cc != nullptr, "context");
    if (dc == nullptr || cc == nullptr) return 2;
    double worst_cos = 1.0, worst_rel = 0.0;
    int top1_miss = 0, steps = 0;
    auto run = [&](const std::vector<item> & items, const char * what, std::vector<std::vector<float>> * dev_out) {
        std::vector<std::vector<float>> d, c;
        const bool ok = decode(dc, items, nv, &d) && decode(cc, items, nv, &c);
        CHECK(ok, "decode (%s)", what);
        if (!ok) return false;
        for (size_t i = 0; i < d.size(); ++i) {
            CHECK(finite(d[i]), "%s: sequence %d: the device logits are not finite", what, items[i].seq);
            const cmp_t m = compare(d[i], c[i]);
            worst_cos = std::min(worst_cos, m.cosine);
            worst_rel = std::max(worst_rel, m.rel);
            top1_miss += !m.top1;
            steps++;
            CHECK(m.cosine >= 0.9995 && m.rel <= 0.03, "%s: sequence %d: cosine %.6f, largest difference %.3f of the range", what,
                  items[i].seq, m.cosine, m.rel);
        }
        if (dev_out != nullptr) *dev_out = d;
        return true;
    };
    std::vector<llama_token> pa = prompt(5, nv, 1), pb = prompt(3, nv, 3);
    std::vector<std::vector<float>> o;
    // both sequences are new: two cells are cleared in one graph
    if (!run({ { 0, 0, pa }, { 1, 0, pb } }, "two new sequences", &o)) return 1;
    llama_pos pos[2] = { (llama_pos) pa.size(), (llama_pos) pb.size() };
    llama_token cur[2] = { (llama_token) argmax(o[0]), (llama_token) argmax(o[1]) };
    for (int s = 0; s < 3; ++s) {
        if (!run({ { 0, pos[0], { cur[0] } }, { 1, pos[1], { cur[1] } } }, "both continue", &o)) return 1;
        pos[0]++;
        pos[1]++;
        cur[0] = (llama_token) argmax(o[0]);
        cur[1] = (llama_token) argmax(o[1]);
    }
    // sequence 0 ends; a new prompt takes its cell (cleared again) while sequence 1 goes on in the same batch
    llama_memory_seq_rm(llama_get_memory(dc), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(cc), 0, -1, -1);
    std::vector<llama_token> pc = prompt(4, nv, 2);
    if (!run({ { 0, 0, pc }, { 1, pos[1], { cur[1] } } }, "a new sequence beside a continuing one", &o)) return 1;
    pos[0] = (llama_pos) pc.size();
    pos[1]++;
    cur[0] = (llama_token) argmax(o[0]);
    cur[1] = (llama_token) argmax(o[1]);
    if (!run({ { 0, pos[0], { cur[0] } }, { 1, pos[1], { cur[1] } } }, "both continue after the restart", &o)) return 1;
    printf("  %d logit rows against the CPU: worst cosine %.6f, largest difference %.3f%% of the logit range, top-1 misses %d\n", steps,
           worst_cos, 100.0 * worst_rel, top1_miss);

    // the restarted prompt on a cell that held another sequence, bit for bit against a context that never held anything
    llama_context * fresh = make_ctx(dev_model, true, 2);
    CHECK(fresh != nullptr, "context");
    if (fresh != nullptr) {
        std::vector<std::vector<float>> w, r;
        llama_memory_seq_rm(llama_get_memory(dc), 1, -1, -1);
        llama_memory_seq_rm(llama_get_memory(dc), 0, -1, -1);
        CHECK(decode(dc, { { 0, 0, pc } }, nv, &r) && decode(fresh, { { 0, 0, pc } }, nv, &w), "prompt C alone");
        if (!r.empty() && !w.empty()) {
            CHECK(same_bits(r[0], w[0]), "prompt C on a used cell differs from the same prompt in a fresh context");
        }
        const std::vector<uint8_t> cell = get_state(dc, 0), cell_fresh = get_state(fresh, 0);
        CHECK(cell.size() == cell_fresh.size() && memcmp(cell.data(), cell_fresh.data(), cell.size()) == 0,
              "the state of prompt C on a used cell differs from the same prompt's in a fresh context");
        llama_free(fresh);
    }
    llama_free(dc);
    llama_free(cc);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test-tsr-fill-cell <model.gguf> poison|two\n");
        return 2;
    }
    const std::string mode = argv[2];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * dev_model = llama_model_load_from_file(argv[1], mp);
    llama_model * cpu_model = nullptr;
    if (mode == "two") {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t only_cpu[2] = { cpu, nullptr };
        llama_model_params mc = llama_model_default_params();
        mc.n_gpu_layers = 0;
        mc.devices = only_cpu;
        cpu_model = llama_model_load_from_file(argv[1], mc);
    }
    if (dev_model == nullptr || (mode == "two" && cpu_model == nullptr)) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 2;
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(dev_model));
    int rc;
    if (mode == "poison") rc = test_poison(dev_model, nv);
    else if (mode == "two") rc = test_two(dev_model, cpu_model, nv);
    else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    llama_model_free(dev_model);
    if (cpu_model != nullptr) llama_model_free(cpu_model);
    llama_backend_free();
    if (rc != 0 || g_fail) {
        fprintf(stderr, "test-tsr-fill-cell %s: %d check(s) FAILED\n", mode.c_str(), g_fail);
        return 1;
    }
    printf("test-tsr-fill-cell %s: OK\n", mode.c_str());
    return 0;
}
