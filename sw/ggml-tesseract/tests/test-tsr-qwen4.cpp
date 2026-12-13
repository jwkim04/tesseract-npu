// test-tsr-qwen4.cpp — ctest ggml_tesseract_qwen4_* (docs/design/06-software-verification.md SW-117, SW-118, SW-119, SW-120):
// the pieces of llama.cpp's qwen4exp graph that the device takes through the public ggml API, against the CPU backend, on the
// transport TSR_DEVICE selects (default sim).
//
//   repeat   REPEAT [n, 1, T] -> [n, hc, T] (the combine of the hyper-connection layers, hc_init, the PLE value broadcast): the
//            device copies every stream, bit for bit against the CPU backend. Placement: a float weight of the grouped norms
//            ([n_embd, hc], N below 16 rows) stays raw in device memory and a MUL by it runs on the device (SW-117).
//   ple      build_ple's convolution (4 taps at dilation 3 over the 9-column history, IM2COL + MUL_MAT + PERMUTE + CONT + SILU
//            and the state store) with the history in a device cache named cache_ple_r_l1, F32 and BF16 weights, several steps of
//            1 and of 5 tokens one after the other so that the carried history is part of the result: the device's output against
//            the CPU backend's. With the weight in a weights buffer (llama.cpp's loader places it there after asking supports_op
//            with a MUL_MAT of a [4, 512, C] leaf), read back it is the bytes that went in. TSR_PLE_CONV_HOP=1 (ggml_tesseract_
//            qwen4_ple_hop) takes the form that writes the result through the device scratch: the same output.
//
//   conv     the Gated DeltaNet convolution group (SSM_CONV + SILU + state CPY) with d_conv 4, 9 and 10 against the CPU backend.
//
//   qkvz     the merged qkvz weight of a Gated DeltaNet layer (blk.N.attn_qkv_gate.weight, [K, qkv rows + z rows], with the layer's
//            blk.N.ssm_conv1d.weight naming the qkv rows) is stored in two blocks of rows (SW-130, TSR_QKVZ_SPLIT; the ctest greps the
//            debug log for the split). In a weights buffer, written whole, written in pieces that cut rows, and updated in part, it
//            is read back as the bytes that went in: whole, inside each block and across the block boundary, at row and at byte offsets.
//
//   test-tsr-qwen4 repeat|ple|conv|qkvz
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-tesseract.h"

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

static ggml_backend_t g_tsr = nullptr;
static ggml_backend_t g_cpu = nullptr;
static std::mt19937 g_rng(20261211);

static float urand(float lo, float hi) {
    return lo + (hi - lo) * (float) ((g_rng() >> 8) * (1.0 / 16777216.0));
}

static ggml_context * new_ctx(size_t n_tensors) {
    ggml_init_params p = { ggml_tensor_overhead() * n_tensors + ggml_graph_overhead() * 2, nullptr, true };
    return ggml_init(p);
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return den == 0 ? num : num / den;
}

// ---------------------------------------------------------------------------------------------------------------------------
// repeat
// ---------------------------------------------------------------------------------------------------------------------------
static void test_repeat() {
    printf("REPEAT [n, 1, T] -> [n, hc, T]\n");
    for (int64_t n : { 256, 2048 }) {
        for (int64_t T : { 1, 3, 7 }) {
            const int64_t hc = 4;
            std::vector<float> in((size_t) (n * T)), out[2];
            for (auto & x : in) x = urand(-2.0f, 2.0f);
            for (int b = 0; b < 2; ++b) {
                ggml_context * ctx = new_ctx(8);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
                ggml_set_input(x);
                ggml_tensor * rp = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, n, 1, T), n, hc, T, 1);
                ggml_set_output(rp);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, rp);
                ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
                if (b == 0) {
                    CHECK(ggml_backend_supports_op(be, rp), "REPEAT n %lld T %lld is not supported by the device", (long long) n, (long long) T);
                }
                ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
                CHECK(ggml_gallocr_alloc_graph(ga, gf), "gallocr");
                ggml_backend_tensor_set(x, in.data(), 0, in.size() * 4);
                CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
                out[b].resize((size_t) (n * hc * T));
                ggml_backend_tensor_get(rp, out[b].data(), 0, out[b].size() * 4);
                ggml_gallocr_free(ga);
                ggml_free(ctx);
            }
            CHECK(memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0, "REPEAT n %lld T %lld differs from the CPU's", (long long) n,
                  (long long) T);
        }
    }
    // a source that is a strided view (the token rows are two rows apart): the record reads it with its own row stride
    for (int64_t T : { 3, 7 }) {
        const int64_t n = 512, hc = 4;
        std::vector<float> in((size_t) (n * 2 * T)), out[2];
        for (auto & x : in) x = urand(-2.0f, 2.0f);
        for (int b = 0; b < 2; ++b) {
            ggml_context * ctx = new_ctx(8);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 2 * T);
            ggml_set_input(x);
            ggml_tensor * sv = ggml_view_3d(ctx, x, n, 1, T, x->nb[1], 2 * x->nb[1], 0);
            ggml_tensor * rp = ggml_repeat_4d(ctx, sv, n, hc, T, 1);
            ggml_set_output(rp);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, rp);
            ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
            if (b == 0) {
                CHECK(ggml_backend_supports_op(be, rp), "strided REPEAT T %lld is not supported by the device", (long long) T);
            }
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            CHECK(ggml_gallocr_alloc_graph(ga, gf), "gallocr");
            ggml_backend_tensor_set(x, in.data(), 0, in.size() * 4);
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
            out[b].resize((size_t) (n * hc * T));
            ggml_backend_tensor_get(rp, out[b].data(), 0, out[b].size() * 4);
            ggml_gallocr_free(ga);
            ggml_free(ctx);
        }
        CHECK(memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0, "strided REPEAT T %lld differs from the CPU's", (long long) T);
    }
    printf("  device == CPU bit for bit: ok\n");
}

// a float [n_embd, hc] weight (the grouped norm's gamma) stays raw; a MUL by it with the RMS_NORM runs as one record on the device
static void test_gamma() {
    printf("grouped-norm gamma [n, 4]\n");
    const int64_t n = 2048, hc = 4, T = 3;
    std::vector<float> in((size_t) (n * hc * T)), g((size_t) (n * hc)), out[2];
    for (auto & x : in) x = urand(-2.0f, 2.0f);
    for (auto & x : g) x = urand(0.5f, 1.5f);
    for (int b = 0; b < 2; ++b) {
        ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
        ggml_context * cw = new_ctx(2);
        ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_F32, n, hc);
        ggml_set_name(w, "blk.1.hc_attn_norm.weight");
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, g.data(), 0, g.size() * 4);
        std::vector<float> back(g.size());
        ggml_backend_tensor_get(w, back.data(), 0, back.size() * 4);
        CHECK(memcmp(back.data(), g.data(), g.size() * 4) == 0, "the gamma is read back as it was written (not rounded to Q8_0)");
        ggml_context * ctx = new_ctx(8);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, hc, T);
        ggml_set_input(x);
        ggml_tensor * y = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        if (b == 0) {
            CHECK(ggml_backend_supports_op(be, y), "MUL by the gamma is not supported by the device");
        }
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "gallocr");
        ggml_backend_tensor_set(x, in.data(), 0, in.size() * 4);
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
        out[b].resize(in.size());
        ggml_backend_tensor_get(y, out[b].data(), 0, out[b].size() * 4);
        ggml_gallocr_free(ga);
        ggml_free(ctx);
        ggml_backend_buffer_free(wb);
        ggml_free(cw);
    }
    const double e = nmse(out[0], out[1]);
    CHECK(e <= 1e-10, "RMS_NORM x gamma: NMSE %.3e", e);
    printf("  gamma raw, RMS_NORM x gamma NMSE %.3e: ok\n", e);
}

// ---------------------------------------------------------------------------------------------------------------------------
// ple
// ---------------------------------------------------------------------------------------------------------------------------
static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

struct ple_net {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * x = nullptr, * out = nullptr, * conv = nullptr;
};

// build_ple's convolution and the state store (src/models/qwen4exp.cpp, build_conv_state_at and build_ple), one sequence
static ple_net build_net(ggml_tensor * cache, ggml_tensor * w, int64_t C, int64_t T, int64_t ns, int cell) {
    const int64_t hist = 9, K = 4, dil = 3;
    ple_net n;
    n.ctx = new_ctx(64);
    ggml_context * ctx = n.ctx;
    n.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T * ns);
    ggml_set_input(n.x);
    ggml_tensor * x3 = ggml_reshape_3d(ctx, n.x, C, T, ns);
    ggml_tensor * rows = ggml_view_2d(ctx, cache, hist * C, ns, cache->nb[1], (size_t) cell * cache->nb[1]);
    ggml_tensor * state = ggml_reshape_3d(ctx, rows, hist, C, ns);
    ggml_tensor * padded = ggml_concat(ctx, state, ggml_transpose(ctx, x3), 0);
    ggml_tensor * last = ggml_view_3d(ctx, padded, hist, C, ns, padded->nb[1], padded->nb[2], (size_t) (padded->ne[0] - hist) * 4);
    ggml_tensor * store = ggml_cpy(ctx, last, ggml_view_2d(ctx, cache, hist * C, ns, cache->nb[1], (size_t) cell * cache->nb[1]));
    ggml_tensor * padded2 = ggml_reshape_3d(ctx, padded, padded->ne[0], 1, C * ns);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * im = ggml_im2col(ctx, kshape, padded2, 1, 0, 0, 0, (int) dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x4 = ggml_reshape_4d(ctx, im, K, T, C, ns);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x4);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx, y, C, T, ns);
    conv_out = ggml_silu(ctx, conv_out);
    conv_out = ggml_reshape_3d(ctx, conv_out, C / 4, 4, T * ns);
    n.out = ggml_scale(ctx, conv_out, 1.0f);        // a consumer, as the residual's ADD in build_ple
    ggml_set_output(n.out);
    n.gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(n.gf, store);          // build_conv_state_store expands first
    ggml_build_forward_expand(n.gf, n.out);
    return n;
}

static void test_ple(ggml_type wtype, int64_t ns) {
    printf("PLE convolution, %s weights, %lld sequence(s)\n", ggml_type_name(wtype), (long long) ns);
    const int64_t C = 8192, K = 4;
    std::vector<float> wf((size_t) (K * C));
    for (auto & x : wf) x = urand(-1.0f, 1.0f);
    std::vector<uint8_t> wbytes(wf.size() * ggml_type_size(wtype));
    if (wtype == GGML_TYPE_BF16) {
        std::vector<uint16_t> h(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            const float r = bf16_round(wf[i]);
            uint32_t u;
            memcpy(&u, &r, 4);
            h[i] = (uint16_t) (u >> 16);
        }
        memcpy(wbytes.data(), h.data(), wbytes.size());
    } else {
        memcpy(wbytes.data(), wf.data(), wbytes.size());
    }

    ggml_context * cc[2], * cw[2];
    ggml_tensor * cache[2], * w[2];
    ggml_backend_buffer_t cb[2], wb[2];
    for (int b = 0; b < 2; ++b) {
        ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
        cw[b] = new_ctx(2);
        w[b] = ggml_new_tensor_3d(cw[b], wtype, K, 1, C);
        ggml_set_name(w[b], "blk.1.ple_conv1d.weight");
        if (b == 0) {
            // llama.cpp's loader asks first: a MUL_MAT of the weight and a leaf [4, 512, C]
            ggml_context * cp = new_ctx(4);
            ggml_tensor * leaf = ggml_new_tensor_4d(cp, GGML_TYPE_F32, K, 512, C, 1);
            ggml_tensor * probe = ggml_mul_mat(cp, w[b], leaf);
            CHECK(ggml_backend_supports_op(be, probe), "the placement probe of the weight is refused");
            ggml_free(cp);
        }
        wb[b] = ggml_backend_alloc_ctx_tensors(cw[b], be);
        ggml_backend_buffer_set_usage(wb[b], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w[b], wbytes.data(), 0, wbytes.size());
        std::vector<uint8_t> back(wbytes.size());
        ggml_backend_tensor_get(w[b], back.data(), 0, back.size());
        CHECK(back == wbytes, "the weight is read back as it was written");
        cc[b] = new_ctx(2);
        cache[b] = ggml_new_tensor_2d(cc[b], GGML_TYPE_F32, 9 * C, 3);
        ggml_set_name(cache[b], "cache_ple_r_l1");
        cb[b] = ggml_backend_alloc_ctx_tensors(cc[b], be);
        ggml_backend_buffer_clear(cb[b], 0);
    }
    const int steps[] = { 5, 1, 1, 3, 1, 7, 1 };
    double worst = 0;
    int step_no = 0;
    for (int T : steps) {
        std::vector<float> in((size_t) (C * T * ns)), out[2];
        for (auto & x : in) x = urand(-1.0f, 1.0f);
        for (int b = 1; b >= 0; --b) {
            ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
            ple_net n = build_net(cache[b], w[b], C, T, ns, 0);
            if (b == 0) {
                for (int i = 0; i < ggml_graph_n_nodes(n.gf); ++i) {
                    ggml_tensor * node = ggml_graph_node(n.gf, i);
                    CHECK(ggml_backend_supports_op(be, node), "the device refuses %s '%s' of the PLE convolution (T %d)", ggml_op_desc(node),
                          node->name, T);
                }
            }
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            CHECK(ggml_gallocr_alloc_graph(ga, n.gf), "gallocr");
            ggml_backend_tensor_set(n.x, in.data(), 0, in.size() * 4);
            CHECK(ggml_backend_graph_compute(be, n.gf) == GGML_STATUS_SUCCESS, "compute (T %d)", T);
            out[b].resize((size_t) (C * T * ns));
            ggml_backend_tensor_get(n.out, out[b].data(), 0, out[b].size() * 4);
            ggml_gallocr_free(ga);
            ggml_free(n.ctx);
        }
        const double e = nmse(out[0], out[1]);
        worst = std::max(worst, e);
        // F32 weights: the same products in the same order (the zero taps add exact zeros): equal up to the CPU's dot order. BF16: the
        // CPU rounds the activations to BF16 (its vec_dot_type), the device keeps them F32
        const double tol = wtype == GGML_TYPE_F32 ? 1e-10 : 3e-4;
        CHECK(e <= tol, "step %d (T %d): NMSE %.3e against the CPU, limit %.1e", step_no, T, e, tol);
        printf("  step %d, %d token(s): NMSE vs CPU %.3e\n", step_no, T, e);
        step_no++;
    }
    printf("  worst NMSE %.3e\n", worst);
    for (int b = 0; b < 2; ++b) {
        ggml_backend_buffer_free(cb[b]);
        ggml_backend_buffer_free(wb[b]);
        ggml_free(cc[b]);
        ggml_free(cw[b]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// conv: the Gated DeltaNet convolution with d_conv 4, 9 and 10 (SW-120: D_CONV_MAX is 10 now): the taps (ssm_conv1d, F32 [d_conv, C]) are
// stored as tap rows, the CONCAT / SSM_CONV / SILU / state CPY group runs as one record, over several steps with the history carried
// ---------------------------------------------------------------------------------------------------------------------------
static void test_conv(int dc) {
    printf("SSM_CONV group, d_conv %d\n", dc);
    const int64_t C = 2048;
    std::vector<float> wf((size_t) (dc * C));
    for (auto & x : wf) x = urand(-1.0f, 1.0f);
    ggml_context * cc[2], * cw[2];
    ggml_tensor * cache[2], * w[2];
    ggml_backend_buffer_t cb[2], wb[2];
    for (int b = 0; b < 2; ++b) {
        ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
        cw[b] = new_ctx(2);
        w[b] = ggml_new_tensor_2d(cw[b], GGML_TYPE_F32, dc, C);
        ggml_set_name(w[b], "blk.0.ssm_conv1d.weight");
        wb[b] = ggml_backend_alloc_ctx_tensors(cw[b], be);
        ggml_backend_buffer_set_usage(wb[b], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w[b], wf.data(), 0, wf.size() * 4);
        std::vector<float> back(wf.size());
        ggml_backend_tensor_get(w[b], back.data(), 0, back.size() * 4);
        CHECK(back == wf, "the taps are read back as they were written (d_conv %d)", dc);
        cc[b] = new_ctx(2);
        cache[b] = ggml_new_tensor_2d(cc[b], GGML_TYPE_F32, (dc - 1) * C, 2);
        ggml_set_name(cache[b], "cache_r_l0");
        cb[b] = ggml_backend_alloc_ctx_tensors(cc[b], be);
        ggml_backend_buffer_clear(cb[b], 0);
    }
    double worst = 0;
    int step_no = 0;
    for (int T : { 3, 1, 1, 5, 1 }) {
        std::vector<float> in((size_t) (C * T)), out[2];
        for (auto & x : in) x = urand(-1.0f, 1.0f);
        for (int b = 1; b >= 0; --b) {
            ggml_backend_t be = b == 0 ? g_tsr : g_cpu;
            ggml_context * ctx = new_ctx(32);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
            ggml_set_input(x);
            ggml_tensor * cell = ggml_view_2d(ctx, cache[b], (dc - 1) * C, 1, cache[b]->nb[1], cache[b]->nb[1]);
            ggml_tensor * state = ggml_reshape_3d(ctx, cell, dc - 1, C, 1);
            ggml_tensor * cat = ggml_concat(ctx, state, ggml_transpose(ctx, ggml_reshape_3d(ctx, x, C, T, 1)), 0);
            ggml_tensor * last = ggml_view_3d(ctx, cat, dc - 1, C, 1, cat->nb[1], cat->nb[2], (size_t) (cat->ne[0] - (dc - 1)) * 4);
            ggml_tensor * store = ggml_cpy(ctx, last, ggml_view_2d(ctx, cache[b], (dc - 1) * C, 1, cache[b]->nb[1], cache[b]->nb[1]));
            ggml_tensor * y = ggml_silu(ctx, ggml_ssm_conv(ctx, cat, w[b]));
            ggml_tensor * outn = ggml_scale(ctx, y, 1.0f);
            ggml_set_output(outn);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, store);
            ggml_build_forward_expand(gf, outn);
            if (b == 0) {
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    ggml_tensor * node = ggml_graph_node(gf, i);
                    CHECK(ggml_backend_supports_op(be, node), "the device refuses %s '%s' (d_conv %d, T %d)", ggml_op_desc(node), node->name, dc, T);
                }
            }
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            CHECK(ggml_gallocr_alloc_graph(ga, gf), "gallocr");
            ggml_backend_tensor_set(x, in.data(), 0, in.size() * 4);
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
            out[b].resize((size_t) (C * T));
            ggml_backend_tensor_get(outn, out[b].data(), 0, out[b].size() * 4);
            ggml_gallocr_free(ga);
            ggml_free(ctx);
        }
        const double e = nmse(out[0], out[1]);
        worst = std::max(worst, e);
        CHECK(e <= 1e-10, "d_conv %d step %d (T %d): NMSE %.3e against the CPU", dc, step_no, T, e);
        step_no++;
    }
    printf("  worst NMSE vs CPU %.3e\n", worst);
    for (int b = 0; b < 2; ++b) {
        ggml_backend_buffer_free(cb[b]);
        ggml_backend_buffer_free(wb[b]);
        ggml_free(cc[b]);
        ggml_free(cw[b]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// qkvz: the read back of a merged qkvz weight stored in two blocks of rows (SW-130)
// ---------------------------------------------------------------------------------------------------------------------------
static void test_qkvz(ggml_type wtype) {
    const int64_t K = 256, CQ = 512, VZ = 256, N = CQ + VZ;
    printf("merged qkvz weight, %s, [%lld, %lld] = %lld qkv rows + %lld z rows\n", ggml_type_name(wtype), (long long) K, (long long) N,
           (long long) CQ, (long long) VZ);
    std::vector<float> wf((size_t) (K * N));
    for (auto & x : wf) x = urand(-2.0f, 2.0f);
    const size_t rb = ggml_row_size(wtype, K);
    std::vector<uint8_t> wbytes(rb * (size_t) N);
    for (int64_t r = 0; r < N; ++r) {
        ggml_quantize_chunk(wtype, wf.data() + r * K, wbytes.data() + (size_t) r * rb, 0, 1, K, nullptr);
    }
    std::vector<float> taps((size_t) (4 * CQ), 0.5f);
    auto fresh = [&](ggml_context ** cx, ggml_tensor ** w, ggml_backend_buffer_t * buf) {
        *cx = new_ctx(3);
        ggml_tensor * c = ggml_new_tensor_2d(*cx, GGML_TYPE_F32, 4, CQ);          // the taps first: they name the qkv rows
        ggml_set_name(c, "blk.3.ssm_conv1d.weight");
        *w = ggml_new_tensor_2d(*cx, wtype, K, N);
        ggml_set_name(*w, "blk.3.attn_qkv_gate.weight");
        *buf = ggml_backend_alloc_ctx_tensors(*cx, g_tsr);
        ggml_backend_buffer_set_usage(*buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(c, taps.data(), 0, taps.size() * 4);
        ggml_context * cp = new_ctx(4);
        ggml_tensor * leaf = ggml_new_tensor_2d(cp, GGML_TYPE_F32, K, 1);
        CHECK(ggml_backend_supports_op(g_tsr, ggml_mul_mat(cp, *w, leaf)), "the placement probe of the weight is refused");
        ggml_free(cp);
    };
    // a range [off, off + n) of the weight read back: row-aligned and not, inside each block and across the boundary
    const size_t bnd = (size_t) CQ * rb;
    auto check_reads = [&](ggml_tensor * w, const std::vector<uint8_t> & want, const char * what) {
        const struct { size_t off, n; const char * name; } rd[] = {
            { 0, want.size(), "whole" },
            { 10 * rb, 7 * rb, "qkv rows" },
            { 3, rb + 5, "qkv, unaligned" },
            { (size_t) (CQ - 3) * rb, 8 * rb, "across the boundary, rows" },
            { bnd - 5, 11, "across the boundary, bytes" },
            { bnd - rb - 7, 2 * rb + 9, "across the boundary, unaligned" },
            { bnd, rb, "first z row" },
            { bnd + 7 * rb, 33 * rb, "z rows" },
            { bnd + 2 * rb + 13, rb, "z, unaligned" },
            { want.size() - rb, rb, "last row" },
            { want.size() - 3, 3, "last bytes" },
        };
        for (const auto & q : rd) {
            std::vector<uint8_t> got(q.n);
            ggml_backend_tensor_get(w, got.data(), q.off, q.n);
            CHECK(memcmp(got.data(), want.data() + q.off, q.n) == 0, "%s: read of %zu bytes at %zu (%s) differs", what, q.n, q.off, q.name);
        }
    };
    ggml_context * cx;
    ggml_tensor * w;
    ggml_backend_buffer_t buf;
    // written whole
    fresh(&cx, &w, &buf);
    ggml_backend_tensor_set(w, wbytes.data(), 0, wbytes.size());
    check_reads(w, wbytes, "whole write");
    ggml_backend_buffer_free(buf);
    ggml_free(cx);
    // written in pieces that cut rows, in a shuffled order, one piece across the block boundary
    fresh(&cx, &w, &buf);
    {
        std::vector<std::pair<size_t, size_t>> pieces;
        const size_t chunk = rb * 5 + 37;
        for (size_t off = 0; off < wbytes.size(); off += chunk) pieces.push_back({ off, std::min(chunk, wbytes.size() - off) });
        for (size_t i = pieces.size(); i > 1; --i) std::swap(pieces[i - 1], pieces[g_rng() % i]);
        for (const auto & p : pieces) ggml_backend_tensor_set(w, wbytes.data() + p.first, p.first, p.second);
    }
    check_reads(w, wbytes, "piecewise write");
    // a part of the complete weight written again: across the boundary, and inside the z block
    std::vector<uint8_t> want = wbytes;
    for (const auto & u : { std::pair<size_t, size_t>{ bnd - 2 * rb - 11, 4 * rb + 29 }, std::pair<size_t, size_t>{ bnd + 9 * rb + 5, rb + 3 } }) {
        std::vector<uint8_t> upd(u.second);
        for (size_t i = 0; i < upd.size(); ++i) upd[i] = wbytes[(wbytes.size() - u.first - 1 - i) % wbytes.size()];
        ggml_backend_tensor_set(w, upd.data(), u.first, upd.size());
        memcpy(want.data() + u.first, upd.data(), upd.size());
    }
    check_reads(w, want, "partial update");
    ggml_backend_buffer_free(buf);
    ggml_free(cx);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test-tsr-qwen4 repeat|ple|conv|qkvz\n");
        return 2;
    }
    g_tsr = ggml_backend_tesseract_init();
    if (g_tsr == nullptr) {
        fprintf(stderr, "test-tsr-qwen4: no Tesseract device (TSR_DEVICE=%s)\n", getenv("TSR_DEVICE") ? getenv("TSR_DEVICE") : "");
        return 1;
    }
    g_cpu = ggml_backend_cpu_init();
    printf("test-tsr-qwen4 %s on %s\n", argv[1], ggml_backend_dev_description(ggml_backend_get_device(g_tsr)));
    if (strcmp(argv[1], "repeat") == 0) {
        test_repeat();
        test_gamma();
    } else if (strcmp(argv[1], "conv") == 0) {
        for (int dc : { 4, 9, 10 }) test_conv(dc);
    } else if (strcmp(argv[1], "qkvz") == 0) {
        test_qkvz(GGML_TYPE_Q8_0);
        test_qkvz(GGML_TYPE_Q4_K);
    } else if (strcmp(argv[1], "ple") == 0) {
        test_ple(GGML_TYPE_F32, 1);
        test_ple(GGML_TYPE_BF16, 1);
        test_ple(GGML_TYPE_F32, 2);           // two sequences in one ubatch (llama.cpp -np 2), a state row each
        test_ple(GGML_TYPE_BF16, 2);
    } else {
        fprintf(stderr, "unknown mode %s\n", argv[1]);
        return 2;
    }
    ggml_backend_free(g_cpu);
    ggml_backend_free(g_tsr);
    if (g_fail) {
        fprintf(stderr, "test-tsr-qwen4: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-tsr-qwen4: OK\n");
    return 0;
}
