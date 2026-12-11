// test_fw_hc_ggml.cpp — fw_kernels_hc_ggml: the numerics of the Qwen4 kinds (sw/ctrl/ref/hc_ref.cpp, bit-exact with the firmware by fw_kernels_hc_rv_*)
// against the pinned ggml-cpu on the graphs llama.cpp builds (docs/design/06-software-verification.md "SW" §7.5, SW-122, SW-123; VU §6.9). Built
// with TSR_WITH_LLAMA only (links ggml-cpu).
//
//   HC_POST   DSV4_HC_POST(x, residual, 2 sigmoid(inject)) against the record, inject words of every kind (the signed zeros, tiny and large values,
//             +-inf, NaN); bound |ours - cpu| <= 2^-22 (|x w| + |residual|): the CPU's x w + r may be one fused operation, the VU's FA(FM(x, w), r) rounds
//             twice; a NaN is a NaN on both sides, an infinity the same infinity.
//   HC_MIX    PRE_ONLY: DSV4_HC_PRE (gated) against the record (the sigmoid and the sum order); bound |ours - cpu| <= 2^-18 sum_h |xn_h sigmoid(g_h)| |scale|
//             (a few ulp of the VU's sigmoid, SILU 2.87 ulp, times the terms). The matrix products of FULL and HEAD run against quantised activations
//             (QACT) and are compared bit for bit with the records they replace in test-tsr-kinds (ggml_tesseract_kinds).
//   PLE_GATE  the gate chain of build_ple (MUL, SUM_ROWS, SCALE, ABS, CLAMP, SQRT, SGN, MUL, SIGMOID, REPEAT, MUL) against the record, dot products s of
//             every kind (random, +0, -0, |s| below the clamp floor of either sign, +-inf, and a NaN in the key); bound |ours - cpu| <= 2^-20 |value|
//             + 1e-30 (the gate's error: the CPU sums in double, the VU in a float tree, which moves s by up to 2^-23 of the terms; the clamp
//             floor of 1e-6 makes a gate that differs by 2.5e-4 where |s| is below it); a NaN is a NaN on both sides; the gate of a +-0 and of a tiny s is the
//             sigmoid of the signed floor root; the gate of +-inf is 1 and 0.
// The figures printed: the largest error in the unit of each bound. Inputs have no subnormals (DAZ / FTZ are VU §4.1's, by design). Exit 0 / 1.
#undef _GNU_SOURCE
#include "test_util.h"

#include <cmath>
#include <cstring>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"

#include "../ref/hc_ref.hpp"
#include "tsr/opl.hpp"

namespace {

namespace opl = tsr::opl;

constexpr uint64_t CH_BYTES = 1ull << 24;

struct dev {
    std::vector<uint8_t> mem = std::vector<uint8_t>(CH_BYTES, 0);
    uint8_t * ch[1];
    uint32_t bump = 1;                                           // lines
    tsr::ref::dram_view view() {
        ch[0] = mem.data();
        return tsr::ref::dram_view{ ch, 1, CH_BYTES };
    }
    // `lines` lines for a tensor of the given words; returns the handle (the line number on channel 0)
    uint32_t put(const std::vector<float> & v, uint32_t lines = 0) {
        const uint32_t h = bump;
        const uint32_t need = lines != 0 ? lines : (uint32_t) ((v.size() + 15) / 16);
        memcpy(mem.data() + (uint64_t) h * 64, v.data(), v.size() * 4);
        bump += need;
        return h;
    }
    uint32_t alloc(uint32_t lines) {
        const uint32_t h = bump;
        bump += lines;
        return h;
    }
    std::vector<float> get(uint32_t h, size_t words) const {
        std::vector<float> v(words);
        memcpy(v.data(), mem.data() + (uint64_t) h * 64, words * 4);
        return v;
    }
};

struct gg {
    ggml_context * ctx = nullptr;
    gg() {
        ggml_init_params p{ size_t(256) << 20, nullptr, false };
        ctx = ggml_init(p);
    }
    ~gg() { ggml_free(ctx); }
    ggml_tensor * t3(int ne0, int ne1, int ne2, const std::vector<float> & v) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        memcpy(t->data, v.data(), sizeof(float) * v.size());
        return t;
    }
    void run(ggml_tensor * out) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_graph_compute_with_ctx(ctx, gf, 1);
    }
};

std::vector<float> gen(rng_t * r, size_t n, float sigma) {
    std::vector<float> v(n);
    for (auto & x : v) x = float(rng_normal(r)) * sigma;
    return v;
}
uint32_t bits(float f) { return f2u(f); }

// Compares one element: both NaN, or the same infinity, or the finite difference against `bound` (the unit of the bound is returned in *worst).
bool same(float ours, float cpu, double bound, double * worst) {
    if (std::isnan(ours) || std::isnan(cpu)) return std::isnan(ours) && std::isnan(cpu);
    if (std::isinf(ours) || std::isinf(cpu)) return ours == cpu;
    const double d = std::fabs(double(ours) - double(cpu));
    if (bound > 0.0) *worst = std::max(*worst, d / bound);
    return d <= bound;
}

// ---------------------------------------------------------------------------------------------
void test_post(const char * what, uint32_t n, uint32_t hc, uint32_t T, const std::vector<float> & inj_in, rng_t * rg) {
    const uint32_t L = n / 16, hl = hc * L;
    const std::vector<float> res = gen(rg, size_t(T) * hc * n, 2.0f), x = gen(rg, size_t(T) * n, 2.0f);
    dev d;
    const uint32_t hr = d.put(res), hx = d.put(x);
    std::vector<float> inj_lines(size_t(T) * 16, 0.0f);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < hc; ++s) inj_lines[size_t(t) * 16 + s] = inj_in[size_t(t) * hc + s];
    const uint32_t hj = d.put(inj_lines), hd = d.alloc(T * hl);
    uint32_t a[opl::hcpost::NARGS];
    const opl::hc_post_args w{ hd, hl, hr, hl, hx, L, hj, 1u, n, hc, T, bits(2.0f), 0u };
    opl::put_args(w, a);
    CHECK(tsr::ref::hc_post_ref(d.view(), a, opl::hcpost::NARGS) == tsr::ref::HC_OK, "%s: hc_post_ref", what);
    const std::vector<float> ours = d.get(hd, size_t(T) * hc * n);
    gg g;
    ggml_tensor * inj = g.t3(hc, T, 1, inj_in);
    ggml_tensor * wt = ggml_scale(g.ctx, ggml_sigmoid(g.ctx, inj), 2.0f);
    ggml_tensor * out = ggml_dsv4_hc_post(g.ctx, g.t3(n, T, 1, x), g.t3(n, hc, T, res), wt, nullptr);
    g.run(out);
    const float * cpu = static_cast<const float *>(out->data);
    size_t bad = 0;
    double worst = 0;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t i = 0; i < n; ++i) {
                const size_t o = (size_t(t) * hc + s) * n + i;
                const double wv = 2.0 / (1.0 + std::exp(-double(inj_in[size_t(t) * hc + s])));
                const double mag = std::fabs(double(x[size_t(t) * n + i]) * wv) + std::fabs(double(res[o]));
                bad += !same(ours[o], cpu[o], std::ldexp(mag, -22), &worst);
            }
    printf("  HC_POST   %-34s largest error %.3f of the bound\n", what, worst);
    CHECK(bad == 0, "%s: %zu elements outside the bound", what, bad);
}

void test_pre(const char * what, uint32_t n, uint32_t hc, uint32_t T, float scale, float gate_sigma, rng_t * rg) {
    const uint32_t L = n / 16, hl = hc * L;
    const std::vector<float> xn = gen(rg, size_t(T) * hc * n, 2.0f), gate = gen(rg, size_t(T) * hc * n, gate_sigma);
    dev d;
    const uint32_t hx = d.put(xn), hg = d.put(gate), hd = d.alloc(T * L);
    const uint32_t none = opl::HANDLE_NONE;
    opl::hc_mix_args w{};
    w.dst = hd; w.dst_stride = L; w.x = hx; w.x_stride = hl; w.w_norm = none; w.w_down = none; w.w_up = none; w.inj = none; w.s_pre = bits(scale);
    w.n_embd = n; w.hc = hc; w.t = T; w.flags = opl::hcmix::FLAG_PRE_ONLY; w.gate = hg; w.gate_stride = hl; w.w_down_lo = none; w.w_up_lo = none;
    uint32_t a[opl::hcmix::NARGS];
    opl::put_args(w, a);
    CHECK(tsr::ref::hc_mix_ref(d.view(), a, opl::hcmix::NARGS) == tsr::ref::HC_OK, "%s: hc_mix_ref", what);
    const std::vector<float> ours = d.get(hd, size_t(T) * L * 16);
    gg g;
    ggml_tensor * out = ggml_dsv4_hc_pre_gated(g.ctx, g.t3(n, hc, T, xn), g.t3(n, hc, T, gate), scale);
    g.run(out);
    const float * cpu = static_cast<const float *>(out->data);
    size_t bad = 0;
    double worst = 0;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < n; ++i) {
            double mag = 0;
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t o = (size_t(t) * hc + s) * n + i;
                mag += std::fabs(double(xn[o])) / (1.0 + std::exp(-double(gate[o])));
            }
            bad += !same(ours[size_t(t) * L * 16 + i], cpu[size_t(t) * n + i], std::ldexp(mag * std::fabs(double(scale)), -18), &worst);
        }
    printf("  HC_MIX    %-34s largest error %.3f of the bound\n", what, worst);
    CHECK(bad == 0, "%s: %zu elements outside the bound", what, bad);
}

// Category of the dot product of (token t, stream r): 0 and 1 random, 2 +0, 3 -0, 4 tiny positive, 5 tiny negative, 6 +inf, 7 -inf, 8 NaN.
void test_ple(const char * what, uint32_t n, uint32_t hc, uint32_t T, int ncat, rng_t * rg) {
    const uint32_t L = n / 16, hl = hc * L;
    std::vector<float> k(size_t(T) * hc * n), q(size_t(T) * hc * n);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t r = 0; r < hc; ++r) {
            const int cat = int((t + r) % uint32_t(ncat));
            float * kp = &k[(size_t(t) * hc + r) * n];
            float * qp = &q[(size_t(t) * hc + r) * n];
            for (uint32_t i = 0; i < n; ++i) {
                kp[i] = float(rng_normal(rg));
                qp[i] = float(rng_normal(rg));
                if (cat == 2) kp[i] = 0.0f;
                if (cat == 3) { kp[i] = -0.0f; qp[i] = 1.0f; }
                if (cat == 4) { kp[i] = 1e-5f; qp[i] = 1e-5f; }
                if (cat == 5) { kp[i] = 1e-5f; qp[i] = -1e-5f; }
                if (cat == 6 || cat == 7) { kp[i] = i == 0 ? INFINITY : 0.0f; qp[i] = cat == 6 ? 1.0f : -1.0f; }
                if (cat == 8) { kp[i] = i == 0 ? NAN : 1.0f; qp[i] = 1.0f; }
            }
        }
    const std::vector<float> value = gen(rg, size_t(T) * n, 2.0f);
    dev d;
    const uint32_t ha = d.put(k), hb = d.put(q), hv = d.put(value), hd = d.alloc(T * hl);
    const float scale = 1.0f / std::sqrt(float(n)), floor_v = 1e-6f;
    uint32_t a[opl::plegate::NARGS];
    const opl::ple_gate_args w{ hd, hl, ha, hl, hb, hl, hv, L, n, hc, T, bits(scale), bits(floor_v), 0u };
    opl::put_args(w, a);
    CHECK(tsr::ref::ple_gate_ref(d.view(), a, opl::plegate::NARGS) == tsr::ref::HC_OK, "%s: ple_gate_ref", what);
    const std::vector<float> ours = d.get(hd, size_t(T) * hc * n);
    gg g;
    ggml_tensor * kt = g.t3(n, hc, T, k), * qt = g.t3(n, hc, T, q);
    ggml_tensor * s = ggml_scale(g.ctx, ggml_sum_rows(g.ctx, ggml_mul(g.ctx, kt, qt)), scale);
    ggml_tensor * mag = ggml_sqrt(g.ctx, ggml_clamp(g.ctx, ggml_abs(g.ctx, s), floor_v, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(g.ctx, ggml_mul(g.ctx, ggml_sgn(g.ctx, s), mag));
    ggml_tensor * v3 = ggml_reshape_3d(g.ctx, g.t3(n, T, 1, value), n, 1, T);
    ggml_tensor * out = ggml_mul(g.ctx, ggml_repeat_4d(g.ctx, v3, n, hc, T, 1), gate);
    g.run(out);
    const float * cpu = static_cast<const float *>(out->data);
    size_t bad = 0;
    double worst = 0;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t r = 0; r < hc; ++r)
            for (uint32_t i = 0; i < n; ++i) {
                const size_t o = (size_t(t) * hc + r) * n + i;
                const double v = std::fabs(double(value[size_t(t) * n + i]));
                const bool ok = same(ours[o], cpu[o], std::ldexp(v, -20) + 1e-30, &worst);
                bad += !ok;
                if (!ok && bad < 4)
                    fprintf(stderr, "  %s: token %u stream %u cat %d elem %u: ours %.9g cpu %.9g\n", what, t, r, int((t + r) % uint32_t(ncat)), i, ours[o], cpu[o]);
            }
    printf("  PLE_GATE  %-34s largest error %.3f of the bound\n", what, worst);
    CHECK(bad == 0, "%s: %zu elements outside the bound", what, bad);
}

}  // namespace

int main() {
    printf("fw_kernels_hc_ggml: hc_ref (the firmware's numerics) against ggml-cpu\n");
    rng_t rg = { 0xC0FFEEu };
    // HC_POST: random inject words, then the special ones
    for (uint32_t T : { 1u, 5u }) test_post("random inject", 256, 4, T, gen(&rg, size_t(T) * 4, 3.0f), &rg);
    test_post("Qwen4 shape", 2048, 4, 3, gen(&rg, 12, 3.0f), &rg);
    test_post("inject +-0, tiny, large", 256, 4, 4,
              { 0.0f, -0.0f, 1e-8f, -1e-8f, 30.0f, -30.0f, 88.0f, -88.0f, 1.0f, -1.0f, 0.5f, -0.5f, 100.0f, -100.0f, 2.0f, 0.25f }, &rg);
    test_post("inject +-inf", 256, 4, 2, { INFINITY, -INFINITY, 1.0f, -1.0f, -INFINITY, INFINITY, 0.0f, 3.0f }, &rg);
    test_post("inject NaN", 256, 4, 2, { NAN, 1.0f, 2.0f, 3.0f, 0.5f, NAN, 1.0f, 2.0f }, &rg);
    // HC_MIX PRE_ONLY
    for (uint32_t T : { 1u, 4u }) {
        test_pre("gate sigma 1, scale 1/hc", 256, 4, T, 0.25f, 1.0f, &rg);
        test_pre("gate sigma 6, scale 0.3", 128, 4, T, 0.3f, 6.0f, &rg);
    }
    test_pre("Qwen4 shape", 2048, 4, 1, 0.25f, 2.0f, &rg);
    test_pre("hc 3", 256, 3, 2, 1.0f / 3.0f, 1.0f, &rg);
    // PLE_GATE
    test_ple("random dot products", 256, 4, 5, 2, &rg);
    test_ple("Qwen4 shape", 2048, 4, 3, 2, &rg);
    test_ple("+-0, below the floor, +-inf", 256, 4, 8, 8, &rg);
    test_ple("NaN in the key", 256, 4, 9, 9, &rg);
    return test_finish("fw_kernels_hc_ggml");
}
