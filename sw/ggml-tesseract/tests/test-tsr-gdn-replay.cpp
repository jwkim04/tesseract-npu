// test-tsr-gdn-replay.cpp — ctest ggml_tesseract_gdn_replay_cpu (docs/design/06-software-verification.md §7.11, SW-112): what
// llama.cpp's replay node means. ggml_gated_delta_net_ext (the pending rows of a cell as operands, their count r, keep) on the CPU
// backend against the plain recurrence ggml_gated_delta_net (K = 1) run over the pending tokens and then over the new ones:
//   - the attention rows of the node are the rows of the plain run over the new tokens, from the state after the replay;
//   - the state rows of the node are the state after the replay (keep) or after the new tokens (not keep);
//   - the pending gates and betas are laid out as the node reads them: the gates in the rows 0 .. n_pend - 1 of the gate / beta
//     operand, the betas in the rows n_pend .. 2 n_pend - 1.
// Every comparison is bit for bit: the kernel runs the same per-token step in the same order. The backend lowers the node as two
// records (A over the pending tokens with Q = K, B over the new tokens) on this reading. The tests of the backend check the
// records against it, and fw_gdn_rv checks that the two records equal one record over the tokens.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

static ggml_backend_t g_cpu = nullptr;

struct tens {
    int64_t ne[4];
    std::vector<float> d;
};

static tens rnd(std::mt19937 & g, int64_t n0, int64_t n1, int64_t n2, int64_t n3, float lo, float hi) {
    tens t;
    t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2; t.ne[3] = n3;
    t.d.resize((size_t) (n0 * n1 * n2 * n3));
    std::uniform_real_distribution<float> u(lo, hi);
    for (float & x : t.d) x = u(g);
    return t;
}

// the rows [r0, r0 + n) of the third dimension
static tens slice(const tens & a, int64_t r0, int64_t n) {
    tens t;
    t.ne[0] = a.ne[0]; t.ne[1] = a.ne[1]; t.ne[2] = n; t.ne[3] = a.ne[3];
    const size_t row = (size_t) (a.ne[0] * a.ne[1]);
    t.d.assign(a.d.begin() + (size_t) r0 * row, a.d.begin() + (size_t) (r0 + n) * row);
    return t;
}

// Computes graph(ctx, leaves) on the CPU backend and returns the result's values.
template <typename F>
static std::vector<float> run(const std::vector<tens> & in, F build, int n_rep = -1) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> t;
    for (const tens & x : in) t.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x.ne[0], x.ne[1], x.ne[2], x.ne[3]));
    ggml_tensor * nrep = n_rep >= 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
    ggml_tensor * out = build(ctx, t, nrep);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_cpu);
    for (size_t i = 0; i < in.size(); ++i) ggml_backend_tensor_set(t[i], in[i].d.data(), 0, in[i].d.size() * sizeof(float));
    if (nrep != nullptr) {
        const int32_t r = n_rep;
        ggml_backend_tensor_set(nrep, &r, 0, sizeof(r));
    }
    ggml_backend_graph_compute(g_cpu, g);
    std::vector<float> v((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, v.data(), 0, v.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return v;
}

static bool same(const float * a, const float * b, size_t n) {
    return memcmp(a, b, n * sizeof(float)) == 0;
}

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"   // the plain recurrence is the reference here

static void test_case(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t n_pend, int64_t r, bool keep, uint32_t seed) {
    std::mt19937 g(seed);
    const tens q = rnd(g, S, Hk, T, 1, -0.2f, 0.2f), k = rnd(g, S, Hk, T, 1, -0.2f, 0.2f), v = rnd(g, S, Hv, T, 1, -1.0f, 1.0f);
    const tens gt = rnd(g, 1, Hv, T, 1, -0.5f, -0.01f), bt = rnd(g, 1, Hv, T, 1, 0.1f, 0.9f);
    const tens s0 = rnd(g, S, S, Hv, 1, -0.5f, 0.5f);
    const tens pk = rnd(g, S, Hk, n_pend, 1, -0.2f, 0.2f), pv = rnd(g, S, Hv, n_pend, 1, -1.0f, 1.0f);
    const tens pgb = rnd(g, 1, Hv, 2 * n_pend, 1, 0.1f, 0.9f);       // gates (made negative below) then betas
    tens pg = pgb;
    for (int64_t t = 0; t < n_pend; ++t) {
        for (int64_t h = 0; h < Hv; ++h) pg.d[(size_t) (t * Hv + h)] = -0.5f + 0.49f * pgb.d[(size_t) (t * Hv + h)];   // in (-0.5, -0.01)
    }
    const int64_t att = S * Hv * T, st = S * S * Hv;
    // the node
    const std::vector<float> node = run({ q, k, v, gt, bt, s0, pk, pv, pg }, [&](ggml_context * c, std::vector<ggml_tensor *> & x, ggml_tensor * nrep) {
        return ggml_gated_delta_net_ext(c, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], nrep, keep);
    }, (int) r);
    CHECK((int64_t) node.size() == att + st);
    // the reference: the plain recurrence over the first r pending tokens (q = their keys), then over the new tokens
    std::vector<float> s_r = s0.d;
    if (r > 0) {
        const tens ppk = slice(pk, 0, r), ppv = slice(pv, 0, r), ppg = slice(pg, 0, r), ppb = slice(pg, n_pend, r);
        const std::vector<float> a = run({ ppk, ppk, ppv, ppg, ppb, s0 }, [&](ggml_context * c, std::vector<ggml_tensor *> & x, ggml_tensor *) {
            return ggml_gated_delta_net(c, x[0], x[1], x[2], x[3], x[4], x[5], 1);
        });
        s_r.assign(a.begin() + S * Hv * r, a.end());
    }
    tens sr = s0;
    sr.d = s_r;
    const std::vector<float> b = run({ q, k, v, gt, bt, sr }, [&](ggml_context * c, std::vector<ggml_tensor *> & x, ggml_tensor *) {
        return ggml_gated_delta_net(c, x[0], x[1], x[2], x[3], x[4], x[5], 1);
    });
    CHECK(same(node.data(), b.data(), (size_t) att));                                                        // the attention rows
    const float * want_state = keep ? s_r.data() : b.data() + att;
    CHECK(same(node.data() + att, want_state, (size_t) st));                                                 // the state rows
    if (!same(node.data(), b.data(), (size_t) att) || !same(node.data() + att, want_state, (size_t) st)) {
        fprintf(stderr, "  S %lld Hk %lld Hv %lld T %lld n_pend %lld r %lld keep %d\n", (long long) S, (long long) Hk, (long long) Hv,
                (long long) T, (long long) n_pend, (long long) r, (int) keep);
    }
}

int main() {
    g_cpu = ggml_backend_cpu_init();
    int n = 0;
    for (int64_t T : { 1, 2, 3, 5 }) {
        for (int64_t n_pend : { 1, 2, 4 }) {
            for (int64_t r = 0; r <= n_pend; ++r) {
                for (bool keep : { false, true }) {
                    test_case(32, 2, 4, T, n_pend, r, keep, 1000u + (uint32_t) (n * 7 + 3));
                    ++n;
                }
            }
        }
    }
    test_case(64, 4, 8, 2, 2, 2, true, 77);
    test_case(128, 2, 16, 2, 2, 1, true, 78);
    test_case(128, 2, 16, 3, 4, 3, false, 79);
    ggml_backend_free(g_cpu);
    if (g_fail != 0) {
        fprintf(stderr, "test-tsr-gdn-replay: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test-tsr-gdn-replay: ok (%d + 3 cases)\n", n);
    return 0;
}
