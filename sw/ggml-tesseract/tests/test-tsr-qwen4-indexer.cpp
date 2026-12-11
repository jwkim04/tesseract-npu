// test-tsr-qwen4-indexer.cpp — llama.cpp's own API on a tiny Qwen4 model (llama.cpp "qwen4exp", tests/gen_tiny_models.py) with the
// indexer of the sparse-attention layer on the device (docs/design/06-software-verification.md SW-124 to SW-126, §7.5;
// docs/design/03-attention-kv.md AT-23). M7 settings: -fa on, -ctk / -ctv q8_0, offload_kqv, LLAMA_ATTN_ROT_DISABLE=1.
//
//   test-tsr-qwen4-indexer <model.gguf> state
//     The index cache holds the raw key of every token and the pooled key of every pool (AT-23). A state saved on the device loads into
//     another device context (the same bytes again, the next logits of the uninterrupted run bit for bit); llama.cpp re-pools every pool
//     after a state read, so what the pooled half held at the cells that are not a pool's last member does not matter. The same for the
//     state of one sequence, and a sequence removed and decoded again. A state does not cross to the CPU backend with Gated DeltaNet layers in
//     the model: the device keeps the convolution state in its own layout (SW-68), so the cross-backend direction is covered at the level of the
//     cache's bytes by ggml_tesseract_kvbuf (tests/test-tsr-kvbuf.cpp) and not by this model.
//   test-tsr-qwen4-indexer <model.gguf> ctx <n_ctx> <n_seq_max> [prompt_len [n_ubatch]]
//     A context of n_ctx cells and n_seq_max sequences (ubatches of n_ubatch tokens, 16 unless given: a longer prompt decodes in ubatches of
//     more tokens than T_MAX, whose stores run in the pool-only form, in records of at most 2,000 tokens). The shapes of the probe and of the reserve (n_new up to one new pool per
//     four cells, T = n_ubatch) must plan on the device: the log says "fused top-k mask enabled" and that the indexer cache lives on
//     the device. Every sequence decodes a prompt and a few single-token steps; no logit is non-finite. With TSR_KINDS without
//     QSA_SCORE the cache stays on the host (the log says so) and the run goes through.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

namespace {

std::string g_log;      // llama.cpp's log, for the lines a test looks for

void log_cb(enum ggml_log_level level, const char * text, void *) {
    g_log += text;
    if (level >= GGML_LOG_LEVEL_WARN || getenv("TSR_TEST_LOG") != nullptr) {
        fputs(text, stderr);
    }
}

bool log_has(const char * s) {
    return g_log.find(s) != std::string::npos;
}

llama_context * make_ctx(llama_model * m, bool on_device, uint32_t n_ctx, uint32_t n_seq, uint32_t n_ub = 16) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = n_ctx;
    p.n_batch = std::max<uint32_t>(std::max<uint32_t>(256u, n_ub), std::min<uint32_t>(n_ctx, 4096u));
    p.n_ubatch = n_ub;
    p.n_seq_max = n_seq;
    p.kv_unified = true;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k = GGML_TYPE_Q8_0;
    p.type_v = GGML_TYPE_Q8_0;
    p.offload_kqv = on_device;
    return llama_init_from_model(m, p);
}

std::vector<uint8_t> state_of(llama_context * c) {
    std::vector<uint8_t> s(llama_state_get_size(c));
    s.resize(llama_state_get_data(c, s.data(), s.size()));
    return s;
}

// Decode the tokens of one sequence (positions continue from the sequence's memory), return the last logits.
std::vector<float> decode(llama_context * c, const llama_model * m, const std::vector<llama_token> & toks, int seq = 0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    const llama_pos p0 = llama_memory_seq_pos_max(llama_get_memory(c), seq) + 1;
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = p0 + (llama_pos) i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = i + 1 == toks.size();
    }
    b.n_tokens = (int32_t) toks.size();
    CHECK(llama_decode(c, b) == 0, "llama_decode of %zu tokens", toks.size());
    llama_batch_free(b);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    const float * l = llama_get_logits_ith(c, -1);
    return l ? std::vector<float>(l, l + nv) : std::vector<float>();
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && !a.empty() && memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// the model's device-vs-CPU level: normalized mean square error, and the argmax of each
double nmse(const std::vector<float> & x, const std::vector<float> & ref, int * am_x, int * am_ref) {
    double num = 0, den = 0;
    int ax = 0, ar = 0;
    for (size_t i = 0; i < x.size() && i < ref.size(); ++i) {
        num += ((double) x[i] - ref[i]) * ((double) x[i] - ref[i]);
        den += (double) ref[i] * ref[i];
        if (x[i] > x[ax]) ax = (int) i;
        if (ref[i] > ref[ar]) ar = (int) i;
    }
    *am_x = ax;
    *am_ref = ar;
    return den > 0 ? num / den : num;
}

std::vector<llama_token> prompt_of(int n_vocab, size_t n, size_t salt) {
    std::vector<llama_token> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = (llama_token) ((i * 7 + 3 + salt * 11) % (size_t) n_vocab);
    return p;
}

int run_state(llama_model * mdev) {
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(mdev));
    const std::vector<llama_token> prompt = prompt_of(nv, 120, 0);     // 30 pools of 4 cells: the indexer selects (the narrow model keeps 4)
    llama_context * A = make_ctx(mdev, true, 512, 1);      // the device decodes the prompt
    llama_context * B = make_ctx(mdev, true, 512, 1);      // the device, from A's state
    CHECK(A && B, "contexts");
    CHECK(log_has("indexer KV cache stays in host memory") == false, "the indexer cache of the device contexts lives on the device");
    decode(A, mdev, prompt);
    const std::vector<uint8_t> sa = state_of(A);
    printf("state after %zu tokens: %zu bytes\n", prompt.size(), sa.size());
    // The state of the whole context: the index cache is saved as ggml's rows (the raw half and the pooled half of each row), loaded into the
    // planes of B, and llama.cpp re-pools every pool after the read (the pooled half at the cells that are not a pool's last member is not
    // read). B's saved state is the same bytes, and its next tokens are A's bit for bit: the pooled keys of the planes are the same.
    CHECK(llama_state_set_data(B, sa.data(), sa.size()) == sa.size(), "B: state load");
    CHECK(state_of(B) == sa, "B's saved state differs from the state it loaded");
    int bad = 0;
    for (int step = 0; step < 8; ++step) {
        const llama_token x = (llama_token) ((step * 5 + 1) % nv);
        bad += bit_equal(decode(A, mdev, { x }), decode(B, mdev, { x })) ? 0 : 1;
    }
    CHECK(bad == 0, "%d of 8 next-token logits differ from the uninterrupted run after the state load", bad);
    printf("next 8 tokens after the load: %d differ from the uninterrupted run\n", bad);
    // the state of one sequence (a cell range: partial rows of the cache tensors) into a cleared context
    std::vector<uint8_t> ss(llama_state_seq_get_size(A, 0));
    ss.resize(llama_state_seq_get_data(A, ss.data(), ss.size(), 0));
    llama_memory_clear(llama_get_memory(B), true);
    CHECK(llama_state_seq_set_data(B, ss.data(), ss.size(), 0) == ss.size(), "B: sequence state load");
    const llama_token y = 11 % nv;
    const bool same = bit_equal(decode(A, mdev, { y }), decode(B, mdev, { y }));
    CHECK(same, "sequence state: logits differ after the load");
    printf("sequence state: %zu bytes, reloaded into a cleared context: logits %s\n", ss.size(), same ? "bit-identical" : "DIFFER");
    // a sequence removed and decoded again from position 0 (the whole sequence is pooled again): the next logits equal those of a fresh context
    llama_context * F = make_ctx(mdev, true, 512, 1);
    CHECK(F != nullptr, "context");
    llama_memory_seq_rm(llama_get_memory(B), 0, -1, -1);
    decode(B, mdev, prompt);
    decode(F, mdev, prompt);
    const llama_token z = 17 % nv;
    int a1 = 0, a2 = 0;
    const double n = nmse(decode(B, mdev, { z }), decode(F, mdev, { z }), &a1, &a2);
    CHECK(n < 1e-6, "a sequence decoded again after seq_rm: NMSE %.3e against a fresh context", n);
    printf("a sequence removed and decoded again: NMSE %.3e against a fresh context\n", n);
    llama_free(F);
    llama_free(A);
    llama_free(B);
    return 0;
}

// every sequence decodes a prompt, then single-token steps for all of them in one batch; the logits of the last step of each sequence
std::vector<std::vector<float>> run_sequences(llama_context * c, const llama_model * m, uint32_t n_seq, size_t plen, int * non_finite) {
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    for (uint32_t s = 0; s < n_seq; ++s) decode(c, m, prompt_of(nv, plen, s), (int) s);
    std::vector<std::vector<float>> last(n_seq);
    for (int step = 0; step < 6; ++step) {
        llama_batch b = llama_batch_init((int32_t) n_seq, 0, 1);
        for (uint32_t s = 0; s < n_seq; ++s) {
            b.token[s] = (llama_token) ((step * 5 + (int) s) % nv);
            b.pos[s] = llama_memory_seq_pos_max(llama_get_memory(c), (int) s) + 1;
            b.n_seq_id[s] = 1;
            b.seq_id[s][0] = (int) s;
            b.logits[s] = true;
        }
        b.n_tokens = (int32_t) n_seq;
        CHECK(llama_decode(c, b) == 0, "decode of %u sequences, step %d", n_seq, step);
        for (uint32_t s = 0; s < n_seq; ++s) {
            const float * l = llama_get_logits_ith(c, (int) s);
            if (l != nullptr) last[s].assign(l, l + nv);
            for (int i = 0; l != nullptr && i < nv; ++i) *non_finite += std::isfinite(l[i]) ? 0 : 1;
        }
        llama_batch_free(b);
    }
    return last;
}

int run_ctx(llama_model * mdev, llama_model * mcpu, uint32_t n_ctx, uint32_t n_seq, size_t plen, uint32_t n_ub) {
    g_log.clear();
    llama_context * A = make_ctx(mdev, true, n_ctx, n_seq, n_ub);
    CHECK(A != nullptr, "a context of %u cells and %u sequences", n_ctx, n_seq);
    if (A == nullptr) return 0;
    // the indexer cache stays on the host without QSA_SCORE, and with llama.cpp's attention rotation on (LLAMA_ATTN_ROT_DISABLE unset or 0: its
    // CPU products split the indexer's nodes over two devices, patch 0003)
    const char * rot_off = getenv("LLAMA_ATTN_ROT_DISABLE");
    const bool rot_on = rot_off == nullptr || atoi(rot_off) == 0;
    const bool host = rot_on || (getenv("TSR_KINDS") != nullptr && strstr(getenv("TSR_KINDS"), "-QSA_SCORE") != nullptr);
    CHECK(log_has("fused top-k mask enabled"), "the log has no \"fused top-k mask enabled\" (the probe and reserve shapes of %u cells)", n_ctx);
    CHECK(log_has("indexer KV cache stays in host memory") == host, "the indexer cache is on the %s (TSR_KINDS: %s, attention rotation %s)", host ? "host" : "device",
          getenv("TSR_KINDS") ? getenv("TSR_KINDS") : "unset", rot_on ? "on" : "off");
    int bad = 0;
    const std::vector<std::vector<float>> dev = run_sequences(A, mdev, n_seq, plen, &bad);
    CHECK(bad == 0, "%d non-finite logits", bad);
    // the logits of the run with the indexer on the CPU against these (TSR_TEST_DUMP / TSR_TEST_COMPARE, the header)
    if (const char * f = getenv("TSR_TEST_DUMP")) {
        FILE * fp = fopen(f, "wb");
        CHECK(fp != nullptr, "cannot write %s", f);
        for (size_t s = 0; fp != nullptr && s < dev.size(); ++s) fwrite(dev[s].data(), 4, dev[s].size(), fp);
        if (fp != nullptr) fclose(fp);
    }
    if (const char * f = getenv("TSR_TEST_COMPARE")) {
        FILE * fp = fopen(f, "rb");
        CHECK(fp != nullptr, "cannot read %s", f);
        double same = 0;
        for (size_t s = 0; fp != nullptr && s < dev.size(); ++s) {
            std::vector<float> ref(dev[s].size());
            CHECK(fread(ref.data(), 4, ref.size(), fp) == ref.size(), "%s is shorter than the logits", f);
            int a1 = 0, a2 = 0;
            const double n = nmse(dev[s], ref, &a1, &a2);
            CHECK(n <= 1e-9 && a1 == a2, "sequence %zu: the logits with the indexer on the CPU differ from the dumped ones: NMSE %.3e", s, n);
            same = std::max(same, n);
        }
        if (fp != nullptr) fclose(fp);
        printf("against the dumped logits of the run with the indexer on the device: NMSE at most %.3e\n", same);
    }
    // the same sequences on the CPU: the logits agree at the model's device-vs-CPU level (the sequences of a batch do not mix)
    llama_context * C = make_ctx(mcpu, false, n_ctx, n_seq, n_ub);
    CHECK(C != nullptr, "a CPU context");
    double worst = 0;
    if (C != nullptr) {
        const std::vector<std::vector<float>> cpu = run_sequences(C, mcpu, n_seq, plen, &bad);
        for (uint32_t s = 0; s < n_seq; ++s) {
            int a1 = 0, a2 = 0;
            worst = std::max(worst, nmse(dev[s], cpu[s], &a1, &a2));
        }
        CHECK(worst < 0.1, "the device against the CPU: NMSE %.3e", worst);
        llama_free(C);
    }
    printf("n_ctx %u, n_seq_max %u: %zu-token prompts and 6 steps, no non-finite logit, NMSE against the CPU at most %.3e; the indexer cache is on the %s\n", n_ctx,
           n_seq, plen, worst, host ? "host" : "device");
    llama_free(A);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> state | ctx <n_ctx> <n_seq_max> [prompt_len [n_ubatch]]\n", argv[0]);
        return 2;
    }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * mdev = llama_model_load_from_file(argv[1], mp);
    mp.n_gpu_layers = 0;
    llama_model * mcpu = llama_model_load_from_file(argv[1], mp);
    if (mdev == nullptr || mcpu == nullptr) {
        fprintf(stderr, "test-tsr-qwen4-indexer: cannot load %s\n", argv[1]);
        return 1;
    }
    if (!strcmp(argv[2], "state")) {
        run_state(mdev);
    } else if (!strcmp(argv[2], "ctx") && argc >= 5) {
        run_ctx(mdev, mcpu, (uint32_t) atoi(argv[3]), (uint32_t) atoi(argv[4]), argc >= 6 ? (size_t) atoi(argv[5]) : 40,
                argc >= 7 ? (uint32_t) atoi(argv[6]) : 16u);
    } else {
        fprintf(stderr, "unknown mode\n");
        return 2;
    }
    llama_model_free(mcpu);
    llama_model_free(mdev);
    llama_backend_free();
    if (g_fail) {
        fprintf(stderr, "test-tsr-qwen4-indexer: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-qwen4-indexer: OK\n");
    return 0;
}
