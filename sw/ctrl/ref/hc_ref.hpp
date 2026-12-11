// hc_ref.hpp — host C++ reference of the Qwen4 kinds HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27) (docs/design/
// 06-software-verification.md "SW" §7.5, SW-122, SW-123): it composes the tsr_ref calls the kernels' tile ops execute (sw/ctrl/kernels/k_hc.cpp), so
// the kernel tests compare the firmware against it bit for bit. Argument words: tsr::opl::hcmix / hcpost / plegate.
//
// Every element of a VU op is computed on its own, so the reference runs one token at a time; a record's tiles never change a value.
//   HC_MIX   x = the token's hc stream rows (n words each); xn_s = FM(FM(x_s, f_s), w_s) with f_s = RC(SQ(FA(FM(sumsq tree, inv_n), eps)))
//            (RED.SUMSQ post RMS, VOP.MULCB), y = FM(MVM(W_DOWN, QACT(xn)), S_DOWN) (n_down words), inject = y[n_lo, n_lo + hc),
//            lo = SILU(y[0, n_lo)), g = MVM(W_UP, QACT(lo)) (hc n words), p_s = FM(xn_s, SIGMOID(g_s)), then
//            FULL    out = FM(FA(FA(...FA(FA(p_0, +0), p_1)..., p_(hc-2)), p_(hc-1)), S_PRE)
//            HEAD    out = FM(FA(...FA(FA(p_0, p_1), p_2)..., p_(hc-1)), S_PRE)
//            PRE_ONLY the same sums with xn = X and g = GATE.
//   HC_POST  w_s = FM(SIGMOID(inject_s), S_POST) (FLAG_POST: the inject words), dst_s = FA(FM(x, w_s), res_s).
//   PLE_GATE s_r = FM(sum_tree(FM(k_r, q_r)), SCALE), gate_r = SIGMOID(FM(sgn_r, SQ(MAXT(MAXT(s_r, FM(s_r, -1)), CLAMP)))) with
//            sgn_r = MINT(MAXT(FM(s_r, 2^127), -1), 1) (|FM(s_r, 2^127)| >= 2 for a normal s_r: +-1, +-inf included; 0 for 0 and a subnormal), dst_s,i = FM(value_i, gate_s).
// Output rows are whole lines (n a multiple of 16); the inject and gate-only lines hold the hc words and a zero tail.
#pragma once

#include <cstddef>
#include <cstdint>

#include "mulmat_ref.hpp"   // dram_view

namespace tsr {
namespace ref {

constexpr int HC_OK = 0;
constexpr int HC_BAD_RECORD = -1;   // arguments the kernel rejects (tsr/plan_hc.hpp)
constexpr int HC_RANGE = -2;        // a row outside the DRAM view

// Applies one record (the kind's argument words) to the DRAM view as the kernel does: every source row of a token is read before its output
// rows are written, tokens in order.
int hc_mix_ref(const dram_view & d, const uint32_t * args, uint32_t n_args);
int hc_post_ref(const dram_view & d, const uint32_t * args, uint32_t n_args);
int ple_gate_ref(const dram_view & d, const uint32_t * args, uint32_t n_args);

}  // namespace ref
}  // namespace tsr
