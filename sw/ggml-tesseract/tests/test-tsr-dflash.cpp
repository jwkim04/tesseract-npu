// test-tsr-dflash.cpp — ctest ggml_tesseract_dflash_* (docs/design/06-software-verification.md §7.11, SW-145): a DFlash2 drafter next to its
// target, with the default settings of llama.cpp's speculative decoding (no LLAMA_DFLASH_DEV).
//
// llama.cpp hands the target's layer inputs to a DFlash drafter in a buffer on the target's device that the target graph fills with
// SET_ROWS (llama_set_embeddings_layer_inp_dev). The Tesseract backend runs a SET_ROWS only into a device KV cache, so on the device
// that buffer cannot be written by a graph: the context must notice it when it allocates the buffer and the drafter must take the
// features through host copies, the same as with LLAMA_DFLASH_DEV=0. Before the check the scheduler stopped on the first target
// graph ("pre-allocated tensor (layer_inp_dev) in a buffer (Tesseract0) that cannot run the operation (SET_ROWS)").
//
// The test runs the loop of llama.cpp's speculative-simple example (greedy, the drafts verified by the target) twice in one process,
// once with the default settings and once with LLAMA_DFLASH_DEV=0, and checks
//   - that the first run does not abort and that the drafter ends in the mode the argument names: `host` when the backend cannot write
//     the buffer (the device), `dev` when it can (the CPU backend, which keeps the device buffer path covered);
//   - that every drafted token and every generated token of the two runs are identical.
//   test-tsr-dflash <target.gguf> <draft.gguf> <host|dev> [n_predict]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"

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

struct run_result {
    bool                          ok = false;
    bool                          dev_features = false;   // the drafter reads the features from the target's device buffer
    std::vector<llama_tokens>     drafts;                 // the draft of every step
    llama_tokens                  generated;              // the target's tokens
    int                           n_accepted = 0;
};

static run_result run(const std::string & target, const std::string & draft, int n_predict) {
    run_result res;

    std::vector<std::string> args = { "test-tsr-dflash", "-m", target, "-md", draft, "--spec-type", "draft-dflash2",
        "-ngl", "99", "-ngld", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ctkd", "q8_0", "-ctvd", "q8_0",
        "-c", "512", "-b", "64", "-ub", "16", "-np", "1", "--temp", "0", "-n", std::to_string(n_predict),
        "-p", "the river starts high in the hills", "--spec-draft-n-max", "3" };
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }

    common_params params;
    if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        fprintf(stderr, "  cannot parse the arguments\n");
        return res;
    }

    const auto limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max         = limits.total;
    params.n_outputs_max_per_seq = limits.per_seq;

    auto init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = init_tgt->model();
    llama_context * ctx_tgt   = init_tgt->context();
    if (model_tgt == nullptr || ctx_tgt == nullptr) {
        fprintf(stderr, "  cannot load the target\n");
        return res;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    common_speculative_init_result_ptr spec_init;
    {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }
    llama_context * ctx_dft = params.speculative.draft.ctx_dft;
    if (ctx_dft == nullptr) {
        fprintf(stderr, "  cannot create the draft context\n");
        return res;
    }

    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    common_speculative * spec = common_speculative_init(params.speculative, 1);
    if (spec == nullptr) {
        fprintf(stderr, "  cannot initialize the drafter\n");
        return res;
    }
    // the drafter has chosen its mode (device buffer or host copies) when it was created
    res.dev_features = llama_supports_embd_row(ctx_dft);

    const llama_seq_id seq_id = 0;
    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i + 1 < inp.size(); ++i) {
            batch_prompt.add(inp[i], (llama_pos) i, seq_id, false);
        }
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
        if (!common_speculative_process(spec, batch_prompt)) {
            fprintf(stderr, "  cannot process the prompt\n");
            return res;
        }
    }

    llama_token  id_last = inp.back();
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    int          n_past = (int) inp.size() - 1;
    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);
    llama_tokens draft_tokens;

    while ((int) res.generated.size() <= n_predict) {
        draft_tokens.clear();
        common_speculative_get_draft_params(spec, seq_id) = {
            /* .drafting = */ true,
            /* .n_max    = */ std::max(0, std::min((int) llama_n_ctx(ctx_tgt) - n_past - 2, n_predict - (int) res.generated.size() - 1)),
            /* .pos0     = */ n_past,
            /* .id_last  = */ id_last,
            /* .prompt   = */ &prompt_tgt,
            /* .result   = */ &draft_tokens,
        };
        common_speculative_draft(spec);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
        res.drafts.push_back(draft_tokens);

        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);
        for (size_t i = 0; i < draft_tokens.size(); ++i) {
            batch_tgt.add(draft_tokens[i], n_past + (llama_pos) i, seq_id, true);
        }
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
        if (!common_speculative_process(spec, batch_tgt)) {
            fprintf(stderr, "  cannot process a target batch\n");
            return res;
        }

        const size_t n_draft = draft_tokens.size();
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft_tokens);
        GGML_ASSERT(!ids.empty());
        common_speculative_accept(spec, seq_id, (uint16_t) (ids.size() - 1));
        res.n_accepted += (int) ids.size() - 1;
        (void) n_draft;

        n_past += (int) ids.size() - 1;
        bool eog = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);
            id_last = ids[i];
            res.generated.push_back(id_last);
            if (llama_vocab_is_eog(vocab, id_last)) {
                eog = true;
                break;
            }
        }
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
        if (eog) {
            break;
        }
    }

    common_speculative_free(spec);
    res.ok = true;
    return res;
}

static std::string join(const llama_tokens & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? " " : "") + std::to_string(v[i]);
    }
    return s;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <target.gguf> <draft.gguf> <host|dev> [n_predict]\n", argv[0]);
        return 2;
    }
    const std::string target = argv[1], draft = argv[2], expect = argv[3];
    const int n_predict = argc > 4 ? atoi(argv[4]) : 24;
    if (expect != "host" && expect != "dev") {
        fprintf(stderr, "the third argument is host or dev\n");
        return 2;
    }

    llama_backend_init();
    common_init();

    // the default settings
    unsetenv("LLAMA_DFLASH_DEV");
    run_result a = run(target, draft, n_predict);
    CHECK(a.ok, "the run with the default settings did not finish");
    printf("default: features via %s, %zu steps, %zu generated, %d accepted\n", a.dev_features ? "the device buffer" : "host copies",
           a.drafts.size(), a.generated.size(), a.n_accepted);
    CHECK(a.dev_features == (expect == "dev"), "the drafter took its features via %s, expected %s", a.dev_features ? "the device buffer" : "host copies",
          expect == "dev" ? "the device buffer" : "host copies");

    // host copies, as LLAMA_DFLASH_DEV=0 asks
    setenv("LLAMA_DFLASH_DEV", "0", 1);
    run_result b = run(target, draft, n_predict);
    CHECK(b.ok, "the run with LLAMA_DFLASH_DEV=0 did not finish");
    printf("LLAMA_DFLASH_DEV=0: features via %s, %zu steps, %zu generated, %d accepted\n", b.dev_features ? "the device buffer" : "host copies",
           b.drafts.size(), b.generated.size(), b.n_accepted);
    CHECK(!b.dev_features, "LLAMA_DFLASH_DEV=0 left the device buffer on");

    if (a.ok && b.ok) {
        CHECK(a.generated == b.generated, "generated tokens differ: [%s] against [%s]", join(a.generated).c_str(), join(b.generated).c_str());
        CHECK(a.drafts.size() == b.drafts.size(), "%zu steps against %zu", a.drafts.size(), b.drafts.size());
        size_t n_diff = 0;
        for (size_t i = 0; i < std::min(a.drafts.size(), b.drafts.size()); ++i) {
            if (a.drafts[i] != b.drafts[i]) {
                if (n_diff++ == 0) {
                    fprintf(stderr, "  step %zu drafts [%s] against [%s]\n", i, join(a.drafts[i]).c_str(), join(b.drafts[i]).c_str());
                }
            }
        }
        CHECK(n_diff == 0, "%zu steps drafted other tokens", n_diff);
        size_t n_drafted = 0;
        for (const auto & d : a.drafts) {
            n_drafted += d.size();
        }
        CHECK(n_drafted > 0, "the drafter proposed no token");
        printf("%zu drafted tokens in %zu steps\n", n_drafted, a.drafts.size());
    }

    llama_backend_free();
    printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
