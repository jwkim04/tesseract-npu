// test-tsr-gdn-logits.cpp — ctest ggml_tesseract_gdn_logits (docs/design/06-software-verification.md §7.10
// "Gated DeltaNet", SW-74): the logits of a Gated DeltaNet model (llama.cpp's qwen35 graph: the conv state, the
// SSM_CONV group, the recurrent state in a device cache) on the device against the CPU, for short prompts and
// single-token steps. klcheck's KL criterion has a floor and a mean over 24 rows; a wrong hidden state of a
// random tiny model can hide inside it. This test checks the logits of every step directly: cosine and the
// largest difference against the logit spread. It exists because ggml-alloc frees the CONCAT's inputs after the
// CONCAT: an SSM_CONV record that read them later got zeros when a node in between reused their memory (found
// on the 2B model with prompts of one token; the tiny model's klcheck passed with the same defect).
// A third context on the device has n_rs_seq = 1 (llama.cpp's rs_replay graph: the pending tokens of the cell are replayed, SW-112):
// plain decoding in it, with the prompts as one batch and then one token a step, must give the logits of the context without
// rollback bit for bit (a replay is the same per-token steps of the same kind).
//   test-tsr-gdn-logits <model.gguf> [steps]
#include <algorithm>
#include <cmath>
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

static llama_context * make_ctx(llama_model * m, bool device, uint32_t n_rs_seq = 0, uint32_t n_seq_max = 1) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 256;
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
    p.kv_unified = n_seq_max > 1;              // one KV stream: the device's attention takes one (SW §8 R10)
    return llama_init_from_model(m, p);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test-tsr-gdn-logits <model.gguf> [steps]\n");
        return 2;
    }
    const int steps = argc > 2 ? atoi(argv[2]) : 3;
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
    // prompts of 1, 2, 5 and 17 tokens (17 crosses a ubatch of 16): the decode graphs of the first token have
    // the shapes (one token, a zero state) that the allocator packs tightest
    const int lens[] = { 1, 2, 5, 17 };
    for (int len : lens) {
        llama_context * dc = make_ctx(dev_model, true);
        llama_context * cc = make_ctx(cpu_model, false);
        llama_context * rc = make_ctx(dev_model, true, 1);
        CHECK(dc != nullptr && cc != nullptr && rc != nullptr, "context");
        if (dc == nullptr || cc == nullptr || rc == nullptr) {
            return 2;
        }
        int replay_rows = 0, replay_same = 0;
        std::vector<llama_token> toks(len);
        for (int i = 0; i < len; ++i) {
            toks[i] = (llama_token) ((i * 7 + 3 + len) % std::max(nv - 4, 1) + 2);
        }
        double worst_cos = 1.0, worst_rel = 0.0;
        int top1_miss = 0;
        for (int step = 0; step <= steps; ++step) {
            std::vector<llama_token> in = step == 0 ? toks : std::vector<llama_token>{ toks.back() };
            llama_batch b1 = llama_batch_get_one(in.data(), (int) in.size());
            llama_batch b2 = llama_batch_get_one(in.data(), (int) in.size());
            llama_batch b3 = llama_batch_get_one(in.data(), (int) in.size());
            if (const char * only = getenv("TSR_TEST_ONLY")) {      // a debugging aid: decode in one context (node dumps of one graph)
                CHECK(llama_decode(only[0] == 'r' ? rc : dc, only[0] == 'r' ? b3 : b1) == 0, "decode (only %s)", only);
                if (step == 0) { llama_free(dc); llama_free(cc); llama_free(rc); return 0; }
            }
            CHECK(llama_decode(dc, b1) == 0 && llama_decode(cc, b2) == 0 && llama_decode(rc, b3) == 0, "decode (prompt %d, step %d)", len, step);
            const float * a = llama_get_logits_ith(dc, -1);
            replay_rows++;
            replay_same += memcmp(a, llama_get_logits_ith(rc, -1), sizeof(float) * (size_t) nv) == 0 ? 1 : 0;
            if (getenv("TSR_TEST_VERBOSE")) {
                const float * r2 = llama_get_logits_ith(rc, -1);
                double md = 0;
                for (int i = 0; i < nv; ++i) md = std::max(md, std::fabs((double) a[i] - r2[i]));
                fprintf(stderr, "    prompt %d step %d: replay graph vs plain max diff %.6g\n", len, step, md);
            }
            const float * c = llama_get_logits_ith(cc, -1);
            double dot = 0, na = 0, nc = 0, maxd = 0, spread = 0;
            int ia = 0, ic = 0;
            for (int i = 0; i < nv; ++i) {
                dot += (double) a[i] * c[i];
                na += (double) a[i] * a[i];
                nc += (double) c[i] * c[i];
                maxd = std::max(maxd, std::fabs((double) a[i] - c[i]));
                spread = std::max(spread, std::fabs((double) c[i]));
                ia = a[i] > a[ia] ? i : ia;
                ic = c[i] > c[ic] ? i : ic;
            }
            const double cs = dot / std::sqrt(na * nc);
            worst_cos = std::min(worst_cos, cs);
            worst_rel = std::max(worst_rel, maxd / std::max(spread, 1e-9));
            top1_miss += ia != ic;
            toks.push_back(ic);
        }
        printf("  prompt %2d tokens, %d steps: worst cosine %.6f, largest logit difference %.3f%% of the logit range, top-1 misses %d\n",
               len, steps + 1, worst_cos, 100.0 * worst_rel, top1_miss);
        printf("  prompt %2d tokens: %d of %d steps bit-identical with n_rs_seq 1 (the replay graph) and without\n", len, replay_same, replay_rows);
        CHECK(replay_same == replay_rows, "prompt %d: the replay graph gave other logits than the graph without rollback in %d of %d steps",
              len, replay_rows - replay_same, replay_rows);
        CHECK(worst_cos >= 0.9995, "prompt %d: cosine %.6f", len, worst_cos);
        CHECK(worst_rel <= 0.03, "prompt %d: largest logit difference %.3f of the range", len, worst_rel);
        llama_free(dc);
        llama_free(cc);
        llama_free(rc);
    }
    // A3 (SW-112): two sequences in one ubatch with n_rs_seq = 1. The replay GATED_DELTA_NET (and the conv window) of two sequences is
    // not on the device: the nodes run on the CPU, the cache copies and the pending rows are device operations. No scheduler abort, and
    // the logits of the device agree with the CPU's.
    {
        llama_context * dc = make_ctx(dev_model, true, 1, 2);
        llama_context * cc = make_ctx(cpu_model, false, 1, 2);
        CHECK(dc != nullptr && cc != nullptr, "two-sequence contexts");
        if (dc != nullptr && cc != nullptr) {
            double worst_cos = 1.0;
            int top1_miss = 0, n_rows = 0;
            const int per_seq[] = { 2, 1, 2, 1, 1 };       // tokens of each sequence per step: a kept window, plain steps
            int pos[2] = { 0, 0 };
            for (int step = 0; step < (int) (sizeof(per_seq) / sizeof(per_seq[0])); ++step) {
                const int n = per_seq[step];
                llama_batch b1 = llama_batch_init(2 * n, 0, 1), b2 = llama_batch_init(2 * n, 0, 1);
                for (llama_batch * b : { &b1, &b2 }) {
                    b->n_tokens = 2 * n;
                    for (int sq = 0; sq < 2; ++sq) {
                        for (int t = 0; t < n; ++t) {
                            const int i = sq * n + t;
                            b->token[i] = (llama_token) (((pos[sq] + t) * 5 + sq * 11 + 3) % std::max(nv - 4, 1) + 2);
                            b->pos[i] = pos[sq] + t;
                            b->n_seq_id[i] = 1;
                            b->seq_id[i][0] = sq;
                            b->logits[i] = 1;
                        }
                    }
                }
                CHECK(llama_decode(dc, b1) == 0 && llama_decode(cc, b2) == 0, "two-sequence decode (step %d)", step);
                for (int i = 0; i < 2 * n; ++i) {
                    const float * a = llama_get_logits_ith(dc, i);
                    const float * c = llama_get_logits_ith(cc, i);
                    double dot = 0, na = 0, nc = 0;
                    int ia = 0, ic = 0;
                    for (int j = 0; j < nv; ++j) {
                        dot += (double) a[j] * c[j];
                        na += (double) a[j] * a[j];
                        nc += (double) c[j] * c[j];
                        ia = a[j] > a[ia] ? j : ia;
                        ic = c[j] > c[ic] ? j : ic;
                    }
                    worst_cos = std::min(worst_cos, dot / std::sqrt(na * nc));
                    top1_miss += ia != ic;
                    n_rows++;
                }
                pos[0] += n;
                pos[1] += n;
                llama_batch_free(b1);
                llama_batch_free(b2);
            }
            printf("  two sequences, n_rs_seq 1: %d rows, worst cosine %.6f, top-1 misses %d\n", n_rows, worst_cos, top1_miss);
            CHECK(worst_cos >= 0.9995, "two sequences: cosine %.6f", worst_cos);
            CHECK(top1_miss == 0, "two sequences: %d top-1 misses", top1_miss);
        }
        llama_free(dc);
        llama_free(cc);
    }
    llama_model_free(dev_model);
    llama_model_free(cpu_model);
    llama_backend_free();
    if (g_fail) {
        fprintf(stderr, "test-tsr-gdn-logits: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-gdn-logits: OK\n");
    return 0;
}
