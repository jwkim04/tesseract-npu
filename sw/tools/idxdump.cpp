// tsr-idxdump — the selection of the QSA indexer of a Qwen4 model (llama.cpp arch "qwen4exp"), token by token.
//
// A sparse-attention (QSA) layer scores the pools of `kpool` cells of the KV cache with its indexer, keeps the best
// top_k / kpool pools (plus the incomplete pool at the end of the sequence) and attends to those cells only. This tool runs
// one prompt on the CPU and writes, for every QSA layer and every prompt and generated token, the pools the indexer
// picked. report.py (idxdump_report.py) turns the file into the number of 16-cell groups of the KV cache that the
// selection touches per token and layer, against the number of groups the token can see.
//
// Usage: tsr-idxdump -m MODEL.gguf --prompt-file FILE [--n-prompt N] [-n NGEN] [-ub N] [-t N] [--group CELLS]
//                    [--no-observe] -o DUMP
//        tsr-idxdump -m MODEL.gguf --load-only
//   --prompt-file  the prompt as raw text (tokenized as klcheck does; the first --n-prompt tokens are used, the file must
//                  hold at least that many)
//   -n NGEN        greedy-generated tokens after the prompt (default 8); the first NGEN - 1 are fed back, so their
//                  selections are dumped too
//   -ub N          tokens per ubatch (default 512); every llama_decode is one ubatch
//   --group CELLS  KV cells per group of the report (default 16: the unit of the device's KV streams)
//   --no-observe   run without the callback (the generated tokens must be the same: the observation changes nothing)
//   --load-only    load the model with its multi-token-prediction layers (a sidecar file), print its layer counts and exit
// The sequence is the only one in the context, starting at position 0, with no cache edit: cell c holds position c, and
// pool p holds the cells [kpool p, kpool p + kpool). The mask of the selection (indexer_sel) is dumped as well, as the
// count of its groups and cells, so that the report can check that mapping against what the attention really keeps.
// The context is the CPU's with flash attention on and a q8_0 K and V cache, as klcheck's M7 settings.
//
// The nodes are those of src/models/qwen4exp.cpp (build_qsa_sel): indexer_score [n_pool, n_tokens] (F32; -inf for a pool
// the token cannot see), indexer_top_k [n_top_pool, n_tokens] (I32, unordered; a short selection is filled with invisible
// pools), indexer_sel [n_kv, n_tokens] (0 for a kept cell, -inf elsewhere). Names carry the layer: "indexer_top_k-3".
//
// File (little-endian): header of 64 bytes
//   char magic[8] = "TQSIDX01"; u32 version = 1; u32 kpool; u32 top_k; u32 group_cells; u32 n_prompt; u32 n_gen;
//   u32 n_layer; u32 n_qsa; u32 reserved[6]
// then one record per (layer, token), in the order the graph computes them:
//   u16 layer; u16 n_live; u32 pos; u32 n_vis; u32 mask_groups; u32 mask_cells; u32 n_tied; u32 n_tied_picked; u16 pool[n_live]
//   pos          position of the token (pos >= n_prompt: a generated token's input)
//   n_live       pools the indexer picked that the token can see
//   n_vis        pools the token can see
//   mask_groups  groups with a kept cell in indexer_sel; mask_cells: kept cells; both 0xFFFFFFFF without the mask
//   n_tied       visible pools whose score equals the lowest score of a picked pool (the score at the cut); n_tied_picked: of
//                them the picked ones. A selection with 0 < n_tied_picked < n_tied is not unique: TOP_K breaks the tie as its
//                implementation does (the rectified score is exactly 0 for a pool that no head likes, so ties are common)

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("tsr-idxdump: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

// what the metadata of the GGUF says (read with the gguf API: no model is loaded for it)
struct qsa_meta {
    uint32_t n_layer_all = 0, n_nextn = 0, top_k = 0, kpool = 0;
    std::vector<int> qsa_layers;           // the trunk layers with a compress ratio
};

static qsa_meta read_meta(const std::string & path) {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) die("%s: cannot read the GGUF header", path.c_str());
    auto key = [&](const char * k) {
        const int64_t i = gguf_find_key(g, k);
        if (i < 0) die("%s: no key %s (a qwen4exp GGUF?)", path.c_str(), k);
        return i;
    };
    const int64_t ka = key("general.architecture");
    if (strcmp(gguf_get_val_str(g, ka), "qwen4exp") != 0) die("%s: architecture %s, want qwen4exp", path.c_str(), gguf_get_val_str(g, ka));
    qsa_meta m;
    m.n_layer_all = gguf_get_val_u32(g, key("qwen4exp.block_count"));
    const int64_t kn = gguf_find_key(g, "qwen4exp.nextn_predict_layers");
    m.n_nextn = kn < 0 ? 0 : gguf_get_val_u32(g, kn);
    m.top_k = gguf_get_val_u32(g, key("qwen4exp.attention.indexer.top_k"));
    const int64_t kc = key("qwen4exp.attention.compress_ratios");
    if (gguf_get_arr_type(g, kc) != GGUF_TYPE_INT32 || gguf_get_arr_n(g, kc) != m.n_layer_all) {
        die("%s: compress_ratios is not an int32 array of block_count entries", path.c_str());
    }
    const int32_t * ratios = (const int32_t *) gguf_get_arr_data(g, kc);
    for (uint32_t il = 0; il + m.n_nextn < m.n_layer_all; ++il) {
        if (ratios[il] == 0) continue;
        if (m.kpool != 0 && (uint32_t) ratios[il] != m.kpool) die("QSA layers with different compress ratios");
        m.kpool = (uint32_t) ratios[il];
        m.qsa_layers.push_back((int) il);
    }
    gguf_free(g);
    if (m.kpool == 0) die("%s: no QSA layer (every compress ratio is 0)", path.c_str());
    return m;
}

#pragma pack(push, 1)
struct file_header {
    char     magic[8];
    uint32_t version, kpool, top_k, group_cells, n_prompt, n_gen, n_layer, n_qsa, reserved[6];
};
struct rec_header {
    uint16_t layer, n_live;
    uint32_t pos, n_vis, mask_groups, mask_cells, n_tied, n_tied_picked;
};
#pragma pack(pop)
static_assert(sizeof(file_header) == 64, "file header layout");
static_assert(sizeof(rec_header) == 28, "record header layout");

// the nodes of one layer in the ubatch being computed
struct layer_nodes {
    std::vector<float>   score;            // [n_pool, n_tokens]
    std::vector<int32_t> top;              // [n_top, n_tokens]
    int64_t n_pool = 0, n_top = 0, n_tokens = 0;
    bool have_score = false, have_top = false;
};

struct observer {
    FILE *   out = nullptr;
    uint32_t group_cells = 16;
    uint32_t pos0 = 0;                     // position of the first token of the ubatch
    uint32_t n_tokens = 0;                 // tokens of the ubatch
    uint64_t n_records = 0;
    std::map<int, layer_nodes> layers;

    // the layer of a node named "<base>-<layer>", or -1
    static int layer_of(const char * name, const char * base) {
        const size_t n = strlen(base);
        if (strncmp(name, base, n) != 0 || name[n] != '-') return -1;
        char * end = nullptr;
        const long il = strtol(name + n + 1, &end, 10);
        return (*end == '\0' && il >= 0) ? (int) il : -1;
    }

    void write_layer(int il, const std::vector<uint8_t> * mask, int64_t n_kv, ggml_type mask_type, size_t mask_row_bytes) {
        layer_nodes & L = layers[il];
        if (!L.have_score || !L.have_top) die("layer %d: indexer_sel without indexer_score and indexer_top_k", il);
        std::vector<uint16_t> live;
        std::vector<uint8_t> seen;
        for (int64_t j = 0; j < L.n_tokens; ++j) {
            const float * sc = L.score.data() + (size_t) j * L.n_pool;
            const int32_t * tk = L.top.data() + (size_t) j * L.n_top;
            uint32_t n_vis = 0;
            for (int64_t p = 0; p < L.n_pool; ++p) n_vis += std::isfinite(sc[p]) ? 1 : 0;   // a visible score is a rectified sum, an invisible one -inf
            live.clear();
            float lowest = INFINITY;                  // the score at the cut
            for (int64_t i = 0; i < L.n_top; ++i) {
                const int32_t p = tk[i];
                if (p < 0 || p >= L.n_pool) die("layer %d: picked pool %d outside [0, %lld)", il, p, (long long) L.n_pool);
                if (std::isfinite(sc[p])) {
                    if (p > 0xFFFF) die("pool index %d does not fit 16 bits", p);
                    live.push_back((uint16_t) p);
                    lowest = std::min(lowest, sc[p]);
                }
            }
            uint32_t n_tied = 0, n_tied_picked = 0;
            if (!live.empty()) {
                for (int64_t p = 0; p < L.n_pool; ++p) n_tied += std::isfinite(sc[p]) && sc[p] == lowest ? 1 : 0;
                for (uint16_t p : live) n_tied_picked += sc[p] == lowest ? 1 : 0;
            }
            uint32_t groups = 0xFFFFFFFFu, cells = 0xFFFFFFFFu;
            if (mask) {
                seen.assign((size_t) (n_kv + group_cells - 1) / group_cells, 0);
                groups = cells = 0;
                const uint8_t * row = mask->data() + (size_t) j * mask_row_bytes;
                for (int64_t c = 0; c < n_kv; ++c) {
                    bool kept;                            // a finite entry (0): the cell is attended to; -inf: it is not
                    if (mask_type == GGML_TYPE_F16) {
                        uint16_t h;
                        memcpy(&h, row + (size_t) c * 2, 2);
                        kept = (h & 0x7C00) != 0x7C00;    // exponent not all ones
                    } else {
                        float v;
                        memcpy(&v, row + (size_t) c * 4, 4);
                        kept = std::isfinite(v);
                    }
                    if (!kept) continue;
                    ++cells;
                    if (!seen[(size_t) c / group_cells]) { seen[(size_t) c / group_cells] = 1; ++groups; }
                }
            }
            rec_header r = { (uint16_t) il, (uint16_t) live.size(), pos0 + (uint32_t) j, n_vis, groups, cells, n_tied, n_tied_picked };
            if (fwrite(&r, sizeof(r), 1, out) != 1 || fwrite(live.data(), 2, live.size(), out) != live.size()) {
                die("write failed: %s", strerror(errno));
            }
            ++n_records;
        }
        L = layer_nodes();
    }

    // layers whose mask never came (the mask node is absent): written without it
    void flush() {
        std::vector<int> open;
        for (auto & kv : layers) if (kv.second.have_top) open.push_back(kv.first);
        for (int il : open) write_layer(il, nullptr, 0, GGML_TYPE_F32, 0);
        layers.clear();
    }
};

static void read_tensor(const ggml_tensor * t, std::vector<uint8_t> & buf) {
    if (!ggml_is_contiguous(t)) die("%s is not contiguous", t->name);
    buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
}

// ggml_backend_sched_eval_callback: ask = true once per node before it is computed (true: "I want this node"),
// then ask = false after it ran.
static bool observe_cb(ggml_tensor * t, bool ask, void * ud) {
    observer & o = *(observer *) ud;
    const int il_score = observer::layer_of(t->name, "indexer_score");
    const int il_top   = observer::layer_of(t->name, "indexer_top_k");
    const int il_sel   = observer::layer_of(t->name, "indexer_sel");
    if (il_score < 0 && il_top < 0 && il_sel < 0) return false;
    if (ask) return true;
    if (t->ne[1] != (int64_t) o.n_tokens) die("%s has %lld columns, the ubatch %u tokens", t->name, (long long) t->ne[1], o.n_tokens);
    std::vector<uint8_t> buf;
    if (il_score >= 0) {
        if (t->type != GGML_TYPE_F32) die("%s is %s, want f32", t->name, ggml_type_name(t->type));
        layer_nodes & L = o.layers[il_score];
        read_tensor(t, buf);
        L.score.resize(buf.size() / 4);
        memcpy(L.score.data(), buf.data(), buf.size());
        L.n_pool = t->ne[0];
        L.n_tokens = t->ne[1];
        L.have_score = true;
    } else if (il_top >= 0) {
        if (t->type != GGML_TYPE_I32) die("%s is %s, want i32", t->name, ggml_type_name(t->type));
        layer_nodes & L = o.layers[il_top];
        read_tensor(t, buf);
        L.top.resize(buf.size() / 4);
        memcpy(L.top.data(), buf.data(), buf.size());
        L.n_top = t->ne[0];
        L.have_top = true;
    } else {
        if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) die("%s is %s, want f16 or f32", t->name, ggml_type_name(t->type));
        read_tensor(t, buf);
        o.write_layer(il_sel, &buf, t->ne[0], t->type, (size_t) t->ne[0] * ggml_type_size(t->type));
    }
    return true;
}

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static std::string read_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("%s: %s", path.c_str(), strerror(errno));
    std::string s;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

static void usage() {
    fputs("usage: tsr-idxdump -m MODEL.gguf --prompt-file FILE [--n-prompt N] [-n NGEN] [-ub N] [-t N] [--group CELLS]\n"
          "                   [--no-observe] -o DUMP\n"
          "       tsr-idxdump -m MODEL.gguf --load-only\n"
          "  see the header of sw/tools/idxdump.cpp for the file format and idxdump_report.py for the report\n", stderr);
}

int main(int argc, char ** argv) {
    std::string model, prompt_file, out_path;
    int n_prompt = 0, n_gen = 8, n_ub = 512, threads = 4, group = 16;
    bool observe = true, load_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        auto num = [&](int lo) {
            const int v = atoi(val());
            if (v < lo) die("%s: want at least %d", a.c_str(), lo);
            return v;
        };
        if      (a == "-m" || a == "--model")  model = val();
        else if (a == "--prompt-file")         prompt_file = val();
        else if (a == "--n-prompt")            n_prompt = num(1);
        else if (a == "-n" || a == "--n-gen")  n_gen = num(0);
        else if (a == "-ub" || a == "--ubatch-size") n_ub = num(1);
        else if (a == "-t" || a == "--threads") threads = num(1);
        else if (a == "--group")               group = num(1);
        else if (a == "--no-observe")          observe = false;
        else if (a == "--load-only")           load_only = true;
        else if (a == "-o" || a == "--out")    out_path = val();
        else if (a == "-h" || a == "--help")   { usage(); return 0; }
        else { usage(); die("unknown option %s", a.c_str()); }
    }
    if (load_only) {
        if (model.empty()) { usage(); die("-m is required"); }
    } else if (model.empty() || prompt_file.empty() || out_path.empty()) {
        usage();
        die("-m, --prompt-file and -o are required");
    }
    const qsa_meta meta = load_only ? qsa_meta() : read_meta(model);

    setenv("TSR_DEVICE", "none", 1);          // the CPU backend alone; read when the backend registry is created
    setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1); // as klcheck's settings
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t no_devs[1] = { nullptr };
    mp.n_gpu_layers = 0;
    mp.devices = no_devs;
    mp.load_mtp = load_only;
    llama_model * lm = llama_model_load_from_file(model.c_str(), mp);
    if (!lm) die("%s: failed to load the model", model.c_str());
    if (load_only) {
        printf("loaded: n_layer %d n_layer_nextn %d\n", llama_model_n_layer(lm), llama_model_n_layer_nextn(lm));
        llama_model_free(lm);
        llama_backend_free();
        return 0;
    }
    const llama_vocab * vocab = llama_model_get_vocab(lm);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::string text = read_file(prompt_file);
    int nt = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, true, true);
    std::vector<llama_token> toks(std::max(nt, 0));
    if (nt <= 0 || llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), nt, true, true) != nt) {
        die("%s: tokenization failed", prompt_file.c_str());
    }
    if (n_prompt > 0) {
        if ((int) toks.size() < n_prompt) die("%s holds %zu tokens, --n-prompt %d", prompt_file.c_str(), toks.size(), n_prompt);
        toks.resize((size_t) n_prompt);
    }
    n_prompt = (int) toks.size();

    observer obs;
    obs.group_cells = (uint32_t) group;
    obs.out = fopen(out_path.c_str(), "wb");
    if (!obs.out) die("%s: %s", out_path.c_str(), strerror(errno));
    file_header fh;
    memset(&fh, 0, sizeof(fh));
    memcpy(fh.magic, "TQSIDX01", 8);
    fh.version = 1;
    fh.kpool = meta.kpool;
    fh.top_k = meta.top_k;
    fh.group_cells = (uint32_t) group;
    fh.n_prompt = (uint32_t) n_prompt;
    fh.n_gen = (uint32_t) n_gen;
    fh.n_layer = meta.n_layer_all - meta.n_nextn;
    fh.n_qsa = (uint32_t) meta.qsa_layers.size();
    if (fwrite(&fh, sizeof(fh), 1, obs.out) != 1) die("write failed: %s", strerror(errno));

    llama_context_params cp = llama_context_default_params();
    const int n_total = n_prompt + n_gen;
    cp.n_ctx           = (uint32_t) std::max(256, (n_total + 255) / 256 * 256);
    cp.n_batch         = (uint32_t) std::min(n_ub, (int) cp.n_ctx);
    cp.n_ubatch        = cp.n_batch;          // one llama_decode is one ubatch: the callback knows the position of its first token
    cp.n_seq_max       = 1;
    cp.n_outputs_max   = 1;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.no_perf         = true;
    cp.cb_eval           = observe ? observe_cb : nullptr;
    cp.cb_eval_user_data = observe ? &obs : nullptr;
    llama_context * ctx = llama_init_from_model(lm, cp);
    if (!ctx) die("failed to create the llama context");

    llama_batch b = llama_batch_init((int32_t) cp.n_batch, 0, 1);
    auto decode = [&](int pos0, int n) {
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i]     = toks[(size_t) pos0 + i];
            b.pos[i]       = pos0 + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = i == n - 1;       // the last token's logits pick the next token
        }
        obs.pos0 = (uint32_t) pos0;
        obs.n_tokens = (uint32_t) n;
        if (llama_decode(ctx, b) != 0) die("llama_decode failed at position %d", pos0);
        obs.flush();
    };
    for (int p = 0; p < n_prompt; p += (int) cp.n_batch) decode(p, std::min<int>((int) cp.n_batch, n_prompt - p));
    std::vector<llama_token> gen;
    for (int g = 0; g < n_gen; ++g) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        if (!lg) die("no logits");
        int best = 0;
        for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;
        gen.push_back(best);
        toks.push_back(best);
        if (g + 1 < n_gen) decode(n_prompt + g, 1);     // the last generated token is not fed back
    }
    fclose(obs.out);

    printf("generated:");
    for (llama_token t : gen) printf(" %d", t);
    printf("\n");
    fprintf(stderr, "tsr-idxdump: %s: %d prompt tokens, %d generated, %zu QSA layers, kpool %u, top_k %u, %llu records%s\n",
            out_path.c_str(), n_prompt, n_gen, meta.qsa_layers.size(), meta.kpool, meta.top_k, (unsigned long long) obs.n_records,
            observe ? "" : " (not observed: none written)");
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(lm);
    return 0;
}
