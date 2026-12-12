// tsr-build.h — the M7 part of the op-list builder of the ggml-tesseract backend
// (docs/design/06-software-verification.md "SW" §9.3 M7: builder passes 1-6, supports_op (M7), mask
// summaries, KV buffers; §8 R1-R10 one launch per decode token; §7.2 OPL kinds and their argument
// words; docs/design/03-attention-kv.md "AT" §2.6 the supports_op contract, §12 the FA flags word).
//
// ggml-aware and device-free: the backend (ggml-tesseract.cpp) supplies where tensors live through
// tsr_build_env's callbacks, the unit tests (tests/test-tsr-backend-units.cpp) supply fake ones.
//
//   tsr_lower_m7        a ggml node of an M7 kind -> one OPL record (kind, argument words, preload
//                       references, the GET_ROWS source extent): pass 2 (each tensor resolved to a
//                       handle and a row stride in lines) and the encoding words of pass 6. The same
//                       function serves supports_op in "probe" mode (no device locations: handles 0,
//                       alignment from the tensor's address or view offset) followed by the kind's
//                       planner (tsr/plan.hpp plan_kind, SW-20), so the host refuses exactly what
//                       the firmware cannot plan and what the builder cannot encode.
//   tsr_build_supports  supports_op for every op but MUL_MAT (whose rules stay the backend's); a kind
//                       the booted image does not provide is refused (env.kinds, SW §6.9).
//   tsr_build_fusion    pass 3: MUL_MAT + ADD of a bias or the residual (through the MUL_MAT
//                       addend, SW §7.4) and RMS_NORM + MUL by a weight (the fused weight word).
//   tsr_encode          (tsr-rec.h, ggml-free) passes 4-6 for one record: preload entries (deduplicated per list, the
//                       FA_NEW word of FLASH_ATTN), DRAM ranges (tsr_opl_builder::kind_ranges), RAW /
//                       WAR / WAW dependencies with transitive reduction and JOINs (tsr_opl_builder).
//   tsr_graph_key       the identity of a graph for the per-graph cache (R7): nodes, flags, shapes,
//                       strides, addresses and op parameters, not the tensors' values, so a decode
//                       token's list is reused while its inputs change (positions, KV indices and
//                       masks reach the device through the preload table).
//
// Pass 1 (drop NONE / VIEW / RESHAPE / PERMUTE / TRANSPOSE and nodes without GGML_TENSOR_FLAG_COMPUTE)
// is tsr_node_is_noop / the backend's loop.
//
// Decisions (recorded in SW §9.3 / §13):
//   - supports_op does not test GGML_TENSOR_FLAG_COMPUTE (SW §8 R1 / SW-33 say it should):
//     test-backend-ops asks supports_op before ggml_build_forward_expand sets the flag
//     (tests/test-backend-ops.cpp:1415-1421), so the rule would refuse every op there. The nodes
//     the rule is for are refused anyway (DUP, a SET_ROWS whose destination is not a KV cache, the
//     token-embedding GET_ROWS of a quantized table) and graph_compute skips flagless nodes; a split
//     made only of flagless nodes costs no launch.
//   - Fusion places the fused record at the MUL_MAT's / RMS_NORM's position when the second node
//     is its only user (ggml use count 1 over the whole graph, not a view, not an output: ggml's own
//     ggml_node_has_n_uses rule, so a consumer in another split or an observed node is never
//     fused away), its other operand is not written and its result is not read or written by a
//     node in between (byte ranges of the tensors' addresses), and every operand is addressable in
//     place. Bit-identical to the unfused device pair: ACC adds y = addend + W·x in one f32
//     addition (commutative, SW §7.4), and RMS_NORM's VOP.MULCB multiplies (x·s)·w as the separate
//     MULC then MUL (checked by ggml_tesseract_opl_launch).
//   - FA_NEW (SW §7.2 word 21, AT §12): the FLASH_ATTN record names the indices of the SET_ROWS_KV
//     that wrote its K plane earlier in the same graph_compute (the same preload entry when both are
//     in one list; added to the FA's list otherwise), so the chunk order, hence the output bits, do
//     not depend on where the builder cut its lists. supports_op therefore refuses a FLASH_ATTN of
//     more than 680 tokens: its MSUM and the indices must fit one fresh list's 256 preload lines.
//     The FLASH_ATTN is not a ggml consumer of the K indices, so ggml-alloc may reuse their bytes
//     after the last SET_ROWS_KV that reads them. When a cut separates the two, the FA's list
//     preloads them from DRAM at its start, which is right only while no node between them has
//     written those bytes. In a layer with its own KV only the V SET_ROWS_KV lies between the
//     two. A layer that shares KV (Gemma 3n and 4 E-series) reads a plane that an earlier layer
//     wrote, with the rest of the layers' nodes between, and those nodes' results can lie on the
//     indices. The backend then copies the indices to a device area of its own right after the
//     SET_ROWS_KV (tsr_lower_kidx_snapshot) and every FLASH_ATTN in a later list preloads FA_NEW
//     from the copy; one in the list of the copy reads the original, which is intact at the start
//     of that list. The backend aborts naming the nodes only when it cannot take the copy.
//   - FA rule-5 refusals (AT §6.6 rule 5: data-dependent, invisible to supports_op): the mask
//     producer (tsr-msum.h) plans every query tile of every registered reader and promotes
//     the MSUM to GENERAL with the f32 copy when a tile would be refused; the builder registers each
//     FLASH_ATTN as a reader (env.fa_mask -> tsr_msum_store::attach) on every build and every cached
//     reuse, so the executor never refuses a tile for mask data.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"

#include "tsr-kvbuf.h"
#include "tsr-msum.h"
#include "tsr-opl.h"
#include "tsr-qsa-match.h"
#include "tsr-qsa.h"
#include "tsr-rec.h"

// An expert weight tensor as MUL_MAT_ID addresses it (SW-60): the device format, the W_OFF of expert 0 and the
// per-channel stride of one expert (both in beats), and the number of experts. Probe mode passes none.
struct tsr_moe_w {
    uint32_t fmt = 0;
    uint32_t w_off = 0;
    uint32_t exp_stride = 0;
    uint32_t n_expert = 0;
};

// Where a tensor's first byte lives on the device.
struct tsr_tloc {
    uint32_t ch = 0;
    uint64_t off = 0;     // channel byte offset
};

// The device area of the QSA records, as handles (tsr-qsa.h tsr_qsa_layout_of): the scores, the f32 mask, the descriptor and the mask summary
// (the same for every layer of a graph), and the lines between two rows of the scores and of the mask.
struct tsr_qsa_areas {
    uint32_t score = tsr::opl::HANDLE_NONE, mask = tsr::opl::HANDLE_NONE, pdesc = tsr::opl::HANDLE_NONE, msum = tsr::opl::HANDLE_NONE;
    uint32_t kidx = tsr::opl::HANDLE_NONE, newp = tsr::opl::HANDLE_NONE, newpos = tsr::opl::HANDLE_NONE, pcells = tsr::opl::HANDLE_NONE;
    uint32_t pidxs = tsr::opl::HANDLE_NONE, kraw = tsr::opl::HANDLE_NONE;
    uint32_t score_stride = 0, mask_stride = 0;
    uint32_t ch = 0;
    tsr_qsa_layout layout;
};

struct tsr_build_env {
    tsr::plan::dev_cfg     cfg = {};     // the device (tsr_plan_cfg)
    tsr::plan::plan_limits pl = {};      // plan_limits_of(cfg): what the firmware plans against
    uint32_t num_ch = 1;
    // The op list kinds the booted image provides (SW §6.9: bit k set iff its .tsr_kinds has kind k;
    // TSR_KINDS narrows it, tsr_kinds_parse) and the image named in the reason of a refusal
    // ("Tesseract Basis 1.0.0, image <id>"). A record of another kind (or any record when JOIN is
    // missing) is refused while lowering, in probe and build mode.
    uint64_t kinds = ~0ull;
    std::string image;

    // Build mode: where the device addresses the tensor's bytes in place (a compute buffer's window
    // in IO or the compute heap; a raw tensor of a weight buffer in AUX or the heap). False when it
    // cannot (host memory, a device-format weight, not allocated).
    std::function<bool(const ggml_tensor *, tsr_tloc *)> loc;
    // Build mode: the plane of a view of a placed KV-cache tensor (tsr_kv_view_of).
    std::function<bool(const ggml_tensor *, tsr_kv_view *)> kv_view;
    // Build mode: a FLASH_ATTN's mask words (tsr_fa_mask_ref, i.e. tsr_msum_store::attach /
    // nomask); valid = false: no summary.
    std::function<tsr_msum_ref(const ggml_tensor *)> fa_mask;

    // Probe and build mode: t (or the tensor it views) has a buffer, and it is a Tesseract buffer. An allocated tensor of
    // another backend (a CPU recurrent-state cache with -nkvo) keeps the ops that read or write it in place off the device.
    std::function<bool(const ggml_tensor *)> on_device;
    // Probe mode (supports_op): whether the bytes of t can be read / written as raw rows by the device
    // (false: a device-format weight, a KV cache); t may be unallocated.
    std::function<bool(const ggml_tensor *)> raw_ok;
    // Probe mode: t (or the tensor it views) is a KV-cache tensor in a Tesseract buffer that is or will
    // be a KV buffer (tsr_kv_tensor_supported); its shape (tsr_kv_identify) in *out.
    std::function<bool(const ggml_tensor *, tsr_kv_shape *)> kv_probe;
    // Probe mode: a FLASH_ATTN's mask can be summarized (tsr_msum_mask_supported); no mask is
    // always fine (nomask).
    std::function<bool(const ggml_tensor *)> fa_mask_probe;
    // Probe mode: t is a weight MUL_MAT_ID can address: the type loads (a device format or convertible), the
    // buffer holds weights or raw bytes the backend converts lazily (the rules of MUL_MAT's src0).
    std::function<bool(const ggml_tensor *)> moe_w_probe;
    // Build mode: the device scratch area of at least `bytes` bytes (64-byte aligned, in device memory the kinds address in
    // place; the same area for every call, grown when needed, never part of a graph's tensors). Only the records of one
    // op sequence use it at a time: its users write it, read it back and are done before the next user starts (SW-76).
    // False when the device has no room for it.
    std::function<bool(uint64_t bytes, tsr_tloc *)> scratch;
    // Build mode: the handles of the device area of the indexer records (QSA_SCORE, QSA_SELECT) of a graph with T tokens and n_kv cells,
    // the layout tsr_qsa_layout_of puts there. False when the area is not there or too small.
    std::function<bool(uint32_t T, uint32_t n_kv, uint32_t n_pool, uint32_t n_new, bool full, tsr_qsa_areas *)> qsa_area;
    // Build mode: the handle of the device area of the hyper-connection inject lines (SW-127) and the lines it holds. False when the area is
    // not there or has fewer than `lines` lines. The area is taken before the graph is lowered (the backend's hc_prepare); every layer of a
    // graph shares it: a mixer's HC_MIX record writes one line per token at its start, the combine's HC_POST record reads them, and the
    // crop of the last layer picks rows of them into the next lines.
    std::function<bool(uint32_t lines, uint32_t * handle)> hc_area;
    // The PLE convolution group (SW-120) writes its result into its last node's tensor directly, or through the device scratch and
    // a CPY when that tensor overlaps the window the record reads (ggml-alloc has freed the window by then). TSR_PLE_CONV_HOP=1
    // takes the second form always (a test of it).
    bool ple_hop = false;
    // Build mode: the values of an I32 graph input as the next launch will see them (the backend reads them from its
    // buffer). False when they cannot be read. A graph whose plan depends on the values (the recurrent-state gather of a
    // GATED_DELTA_NET, tsr_gdn_cell) is built only with it, and the backend checks the values again before it reuses
    // the plan.
    std::function<bool(const ggml_tensor *, std::vector<int32_t> *)> read_i32;
    // Build mode: the replay sinks (SW-112): a device area of at least `bytes` bytes (64-byte aligned, never part of a graph's
    // tensors, taken before the build: the backend never grows it while a graph is lowered). Its first tsr_gdn_sink_y_bytes hold the
    // state sink Y, then one slot of tsr_gdn_sink_x_bytes per replay GATED_DELTA_NET layer of the graph. False when the area is
    // not there or too small.
    std::function<bool(uint64_t bytes, tsr_tloc *)> sink;
    // Whether tsr_build_fusion may put a GATED_DELTA_NET on its state cache cell (tsr_gdn_cell). TSR_GDN_CELL=0 turns it off
    // (the state passes through DRAM as the graph says, in a record of its own and a CPY: the same results, for a comparison).
    bool gdn_cell = true;
    // The replay GATED_DELTA_NET being lowered through tsr_lower_m7: its sink slot (the layer's number among the replay nodes of the
    // graph, tsr_gdn_cell::slot). The backend sets it before it lowers such a node.
    uint32_t gdn_slot = 0;
    // Build mode: the snapshot slots of the replay GATED_DELTA_NET layers (SW-115): the device area of at least `bytes` bytes (64-byte
    // aligned, one area per state cache tensor `cache`, the same for every call, never part of a graph's tensors, taken before the
    // build) in which the records of the new tokens keep the state after each token. Empty: no snapshots, the replay records of
    // SW-112 as they are.
    std::function<bool(const ggml_tensor * cache, uint64_t bytes, tsr_tloc *)> snap_area;
    // Build mode: the slots are valid for this launch (the backend tracked every write of the cell since the step that wrote them), so
    // a layer with r > 0 pending tokens copies slot r - 1 into its cell instead of replaying them. Part of the plan's identity.
    bool snap_use = false;
};

// Pass 1: nodes that cost nothing on the device.
bool tsr_node_is_noop(const ggml_tensor * node);

// The K plane (base beat, as tsr_rec::kv_plane) that the FLASH_ATTN node reads; false when its K is not a view of a placed
// KV plane. Build mode (env.kv_view).
bool tsr_fa_k_plane(const tsr_build_env & env, const ggml_tensor * fa, uint32_t * plane);

// FA_NEW across a cut when the K indices were overwritten (the assumption of FA_NEW below): the CPY record that copies the n I64
// indices at DRAM handle `src` (ceil(8 n / 64) lines, one row) to `dst`, a 64-byte-aligned area the graphs do not use. The
// backend puts it right after the SET_ROWS_KV and lets later lists preload FA_NEW's entry from `dst`. False with *why when the
// image has no CPY kind or the planner refuses the copy.
bool tsr_lower_kidx_snapshot(const tsr_build_env & env, uint32_t src, uint32_t n, uint32_t dst, tsr_rec * out, std::string * why);

// Pass 2 / 6: the record of an M7 node (every op of the SW §9.3 table but MUL_MAT; the no-ops have
// none). probe: supports_op's question (handles 0, preload offsets 0, the KV shape from kv_probe, no
// side effects); else the device's words (env.loc / kv_view / fa_mask). fused: the MUL that
// tsr_build_fusion folded into this RMS_NORM (its weight and its result), or the state CPY of a
// GATED_DELTA_NET in place (tsr_gdn_cell: its destination is the cell the record reads and writes), else nullptr. False with
// *why when the node cannot be expressed as a record of its kind.
bool tsr_lower_m7(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * fused,
                  tsr_rec * out, std::string * why);

// The records of a GATED_DELTA_NET node with its state group (tsr_gdn_cell): the node's record, or for K > 1 state snapshots the
// chain of min(T, K) records (SW-83), in out and out->more. The CPY writes the cache's groups: in_place says whether the first
// record also reads its state from the cell the CPY writes (the ids are the identity), else it reads the state tensor.
bool tsr_lower_gdn_group(const tsr_build_env & env, const ggml_tensor * node, const ggml_tensor * cpy, bool in_place, tsr_rec * out,
                         std::string * why);

// The replay form of the Gated DeltaNet (SW-112): llama.cpp's rs_replay (ggml_gated_delta_net_ext) runs the r pending tokens of
// the cell's inputs (src[6..8], the gathered copies; r = the I32 src[9] of one sequence) before the T new tokens. Two records of
// the one GATED_DELTA_NET kind: `a` (only for r > 0) replays them with Q = K and the attention rows into a sink; `b` runs the T
// new tokens; keep (op param 2) says whether the cell keeps the state after the replay (the new tokens stay pending) or after the
// new tokens. With cell (the state group's CPY: the cache cell the records read and write) both work on the cell in place; without
// it a writes the node's state rows R and b continues from there (b's final state goes to the sink Y when keep, and with r = 0
// and keep `pre` copies the state into R, so that the graph's CPY of R is right). slot: the layer's sink slot. Probe mode answers
// supports_op for any r. Build mode reads r with env.read_i32.
constexpr uint32_t TSR_GDN_REPLAY_PEND_MAX = 16;
//
// With env.snap_area (SW-115), a layer on its cell with keep runs the new tokens one record per token: b is the first, `bs` the
// others, and token t leaves its state in slot t of the layer's snapshot area. With env.snap_use and r > 0 the state after the r
// pending tokens is slot r - 1 of the step before: `a` is empty, `copy` copies that slot into the cell, and b reads it from the slot.
struct tsr_gdn_replay_recs {
    std::vector<tsr_rec> pre;
    std::vector<tsr_rec> a;
    std::vector<tsr_rec> copy;
    tsr_rec b;
    std::vector<tsr_rec> bs;
};
bool tsr_lower_gdn_replay(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * cell, uint32_t slot,
                          tsr_gdn_replay_recs * out, std::string * why);
// Whether node is a GATED_DELTA_NET of the replay form (any of src[6..9] or op param 1 set).
bool tsr_gdn_is_replay(const ggml_tensor * node);
// The sinks of a replay layer (SW-112): bytes of the state sink Y, and of one slot X (n_pend token rows of attention output).
uint64_t tsr_gdn_sink_y_bytes(const ggml_tensor * node);
uint64_t tsr_gdn_sink_x_bytes(const ggml_tensor * node);
// The bytes of sink area a graph needs (0 without a replay GATED_DELTA_NET with the COMPUTE flag).
uint64_t tsr_graph_sink_bytes(const ggml_cgraph * cg);
// The distinct count inputs (src[9]) of the replay GATED_DELTA_NET nodes of a graph, in node order, and the graph key mixed with their
// values (the plan depends on r: tsr_lower_gdn_replay).
std::vector<const ggml_tensor *> tsr_replay_inputs(const ggml_cgraph * cg);
uint64_t tsr_graph_key_values(uint64_t key, const std::vector<int32_t> & values);

// Whether node is the CONT of a replay conv window (SW-113): the device holds that tensor as rows of channels, so only the SSM_CONV
// record of its group may read it.
bool tsr_is_conv_window_cont(const ggml_tensor * node);

// The MUL_MAT half of a fused MUL_MAT + ADD (pass 3): sets args' Y / Y_STRIDE to the ADD's result and
// ADD / ADD_STRIDE to its other operand (a bias row: stride 0; the residual: its row stride).
// False with *why if they cannot be addressed (the record is then left as it was).
bool tsr_fuse_mm_add(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * add, uint32_t * mm_args,
                     std::string * why);

bool tsr_fuse_mm_scale(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * scale,
                       uint32_t * mm_args);
bool tsr_fuse_mm_softcap(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * first,
                         const ggml_tensor * last, uint32_t * mm_args);

// supports_op for every op but MUL_MAT (SW §9.3 table; AT §2.6): lowers in probe mode and asks the
// kind's planner (plan_kind with env.pl), then the 64-byte rule (every operand's base offset and row
// stride a multiple of 64 bytes, and a result that is a view has rows of whole lines; checked while
// lowering). The no-ops are supported; DUP and a SET_ROWS that does not write a KV cache are not (R1).
bool tsr_build_supports(const tsr_build_env & env, const ggml_tensor * op, std::string * why);

// MoE (SW-60 to SW-65; docs/spec.md §13). llama.cpp's build_moe_ffn emits, for softmax gating with a normalized top-k:
//     ffn_moe_probs  SOFT_MAX(logits)                 [n_expert, T]
//     ffn_moe_argsort  ARGSORT(probs, DESC), ffn_moe_topk  VIEW [k, T]
//     ffn_moe_weights  GET_ROWS(RESHAPE(probs) [1, n, T], topk) [1, k, T]   (+ RESHAPE [k, T])
//     SUM_ROWS, CLAMP(6.1035e-5, inf), DIV            [k, T] (+ RESHAPE [1, k, T])
// one MOE_ROUTE record absorbs the six nodes (the group of the SOFT_MAX): the ids are written into the first line of
// each row of the ARGSORT tensor, the weights into the DIV tensor (for more than 64 tokens through a device scratch and two
// CPY records, SW-76). A per-expert output scale of a MUL_MAT_ID (Gemma 4's ffn_down_exps.scale) is the node's own operand
// src[3] (ggml_mul_mat_id_ext, llama.cpp b13085): an F32 vector of n_expert in the weights buffer, and the MUL_MAT_ID record takes
// its address (y = FM(dot, scale[id])). An older llama.cpp built the scale as a chain after the MUL_MAT_ID:
//     RESHAPE(scale) [1, E], REPEAT [1, E, T], GET_ROWS(repeat, topk) [1, k, T], MUL(MUL_MAT_ID, gathered)
// the synthetic graphs of the tests still have that chain: the MUL_MAT_ID record takes the scale table and a CPY record moves its
// result into the MUL's tensor; REPEAT, GET_ROWS and MUL are absorbed. A node of either chain that the fusion did not absorb
// has no device kind. The operand forms that are not on the device (a per-tensor scalar, [n_out, n_expert], src[4]) are refused.
struct tsr_moe_route {
    int softmax = -1, argsort = -1, get_rows = -1, sum_rows = -1, clamp = -1, div = -1;
    const ggml_tensor * topk = nullptr;      // the VIEW [k, T] of the ARGSORT tensor (ids of the experts)
};
struct tsr_moe_scale {
    int mmid = -1, repeat = -1, get_rows = -1, mul = -1;
    const ggml_tensor * table = nullptr;     // the F32 tensor of n_expert elements (a leaf: the weight, or the scheduler's copy of its reshaped view)
};
// The fold group (SW-136) of the down MUL_MAT_ID `mmid` of build_moe_ffn: the MUL by the router's weights (`mul`, ffn_moe_weighted), the
// n_used VIEWs of its result (no device work) and the ADD chain over them, ((v_0 + v_1) + v_2) ... (`adds`, in order; the last one's
// tensor is ffn_moe_out). The MUL_MAT_ID record with FLAG_FOLD computes all of it for one token: its DST is the last ADD's tensor.
struct tsr_moe_fold {
    int mmid = -1, mul = -1;
    std::vector<int> adds;
    const ggml_tensor * weights = nullptr;   // the MUL's src[1]: F32 [1, n_used, T], contiguous
};

// The SSM_CONV record of a Gated DeltaNet layer (SW §7.10): the SSM_CONV node with its CONCAT absorbed, the state CPY
// (nullptr in probe mode) and an optional SILU. False with *why if the group cannot be expressed as one record.
// slots (SW-83, build mode): every state CPY of the group when the graph keeps rollback snapshots, `cpy` being the one of slot 0
// (the final state): the record writes slot 0 itself and CPY records (r->more) copy the window rows of the other slots into
// the cache's groups.
bool tsr_lower_conv_group(const tsr_build_env & env, bool probe, const ggml_tensor * conv, const ggml_tensor * silu,
                          const ggml_tensor * cpy, tsr_rec * r, std::string * why,
                          const std::vector<const ggml_tensor *> * slots = nullptr);

// The window of an SSM_CONV group, at its CONCAT: two CPY records (the conv state rows, the token rows) into the CONCAT's
// result buffer (SW §7.10; ggml-alloc frees the CONCAT's inputs after it, the SSM_CONV record reads the window).
bool tsr_lower_conv_window(const tsr_build_env & env, bool probe, const ggml_tensor * concat, tsr_rec * recs, uint32_t * n,
                           std::string * why);

// qwen4exp's PLE convolution (SW-120): 4 taps at dilation 3 over the 9 columns of history and the T new columns of a window,
//   CONCAT(state, x^T) -> RESHAPE -> IM2COL -> RESHAPE -> MUL_MAT(ple_conv1d [4, 1, C], .) -> PERMUTE -> CONT -> RESHAPE -> SILU
// is one SSM_CONV record of d_conv 10 whose taps are the weight's at columns 0, 3, 6 and 9 and zero elsewhere. The MUL_MAT is the
// group's anchor: the IM2COL and the CONT have no record, the state CPY and the SILU fold into the SSM_CONV record. The record writes
// the result into the tensor of the group's last node (the SILU, else the CONT); or, when that tensor lies over the window the record
// reads, into the device scratch, and a CPY record `hop` at the last node moves it (*hopped).
constexpr int64_t TSR_PLE_KERN = 4, TSR_PLE_DIL = 3;
constexpr uint32_t TSR_PLE_DCONV = (uint32_t) ((TSR_PLE_KERN - 1) * TSR_PLE_DIL + 1);
// Whether w is the weight of the PLE convolution: [4, 1, C] F32 or BF16, C a multiple of 16, named *ple_conv1d*.
bool tsr_is_ple_conv_weight(const ggml_tensor * w);
// mm: the MUL_MAT. cont, silu, cpy: the group's nodes (all nullptr in probe mode, supports_op asks the MUL_MAT alone).
bool tsr_lower_ple_conv(const tsr_build_env & env, bool probe, const ggml_tensor * mm, const ggml_tensor * cont, const ggml_tensor * silu,
                        const ggml_tensor * cpy, tsr_rec * r, tsr_rec * hop, bool * hopped, std::string * why,
                        const std::vector<const ggml_tensor *> * slots = nullptr);

// Pass 3: fusion pairs of a graph (decisions above). with[i] = k: node i's record absorbs node k
// (MUL_MAT + ADD or RMS_NORM + MUL); into[k] = i. Pairs need build-mode locations (env.loc).
// route_of[i] / scale_of[i]: the index into routes / scales of the group headed by node i (SOFT_MAX / MUL_MAT_ID), else -1;
// into[k] = the head for every absorbed member of a group.
// The state cell of a GATED_DELTA_NET (SW-82). The recurrence writes a new state into its own result, and a CPY moves the
// result into the cache cell of the sequence (kv_head + j). Two graph shapes lead to the same record:
//   - llama.cpp's build_rs reads the state from the cache (a view of the cells, the graph without rollback snapshots): the
//     GATED_DELTA_NET reads the cell the CPY writes, the moves of a new sequence are nodes of their own before it. The record
//     reads the cell and writes the new state back into it (STATE_IN = STATE_OUT = the cell), one pass over the state, whatever
//     the ids; the group is in place by structure (`gather` = -1, `ids` = nullptr, `in_place`).
//   - build_rs gathers the layer's state rows from the cache by the ids of `rs_s_copy` (GET_ROWS; the rollback snapshots), the
//     recurrence reads that copy. When the ids say that every sequence keeps its cell (ids[j] = cell0 + j, the CPY's
//     destination) and nothing else reads the copy or the result's state rows, the gather and the CPY change nothing the graph
//     can see: the record reads the cell and writes the new state back into it, one pass over the state instead of three. The
//     group is made when the graph has the gather and the CPY in this shape (`gather`, `cpy` >= 0; `ids` the index input, `n` its
//     length, `cell0` the cell of the CPY's first row) and `in_place` when the ids of this launch are the identity; the plan keeps
//     the ids tensor and the decision and is rebuilt when they disagree (tsr_plan_state_holds).
struct tsr_gdn_cell {
    int32_t gather = -1, cpy = -1;
    const ggml_tensor * ids = nullptr;
    uint32_t n = 0;
    int32_t cell0 = 0;
    bool in_place = false;
    // SW-83: the snapshot slots the CPY writes (min(T, K); the CPY is then a 3D view of the cache, one group per slot), and
    // whether the record absorbs the CPY (in place, or more than one slot: the record writes the cache's groups itself and the
    // gather, if the ids are not the identity, still runs and the record reads its copy)
    uint32_t slots = 1;
    bool absorb_cpy = false;
    // SW-112: the replay form of llama.cpp's rs_replay (ggml_gated_delta_net_ext). rep_n: the I32 input with the number r of
    // pending tokens the node replays; n_pend, keep: op params 1 and 2; pend[0..2]: the nodes of the GET_ROWS that gather the
    // pending k, v and gate / beta rows (-1 when an operand is not a gather); emit_at: the node after which the replay record runs
    // (the last gather when every state node of the layer is before it, else the GATED_DELTA_NET itself); slot: the layer's
    // number among the replay GATED_DELTA_NET nodes of the graph (its sink slot).
    bool replay = false;
    const ggml_tensor * rep_n = nullptr;
    uint32_t n_pend = 0;
    bool keep = false;
    int32_t pend[3] = { -1, -1, -1 };
    int32_t emit_at = -1;
    uint32_t slot = 0;
};

// The Qwen4 groups (SW-122, SW-123). llama.cpp's qwen4exp graph builds
//   hyper-connection mixer (build_hc_mix, il >= 0, fused_dsv4_hc_pre):
//     RMS_NORM(x) [n, hc, T], MUL by the grouped gamma [n, hc], RESHAPE, MUL_MAT(down_inject [hc n -> n_lo + hc]), SCALE 1/hc, a VIEW of the
//     first n_lo rows (lo) and a VIEW of the last hc (inject), UNARY SILU(lo), MUL_MAT(up [n_lo -> hc n]), RESHAPE, DSV4_HC_PRE(xn, gate, 1/hc)
//   combine (build_hc_combine, fused_dsv4_hc_post):
//     UNARY SIGMOID(inject), SCALE 2, DSV4_HC_POST(x, residual, w)
//   per-layer embedding gate (build_ple):
//     MUL(key, query) [n, hc, T], SUM_ROWS, SCALE 1/sqrt(n), UNARY ABS, CLAMP(1e-6, inf), SQRT, UNARY SGN, MUL, UNARY SIGMOID, REPEAT of the value
//     [n, T] -> [n, hc, T], MUL by the gate
// one HC_MIX record takes the mixer (at the DSV4_HC_PRE node, T = 1: the inject words go to the line of the SCALE's tensor where its inject view
// reads them), one HC_POST record the combine (at the DSV4_HC_POST node), one PLE_GATE record the gate chain (at the last MUL; the REPEAT is not a
// member: the record reads its result, the first stream's row of each token). The members are the nodes before the head that have no other
// user in the whole graph (the use counts of the graph the split views) and are no output; no node between them and the head writes what the record
// reads or lies on what it writes. Shapes only; the device, the addresses and the weights are the lowering's.
struct tsr_hc_mix_group {
    int rms = -1, mul = -1, mm_down = -1, scale = -1, silu = -1, mm_up = -1, pre = -1;
};
struct tsr_hc_post_group {
    int sigmoid = -1, scale = -1, post = -1;
};
struct tsr_ple_gate_group {
    int mul_kq = -1, sum_rows = -1, scale = -1, abs = -1, clamp = -1, sqrt = -1, sgn = -1, mul_sg = -1, sigmoid = -1, gated = -1;
};
// The weights of an HC_MIX record as the backend placed them (resolved weights): the device format and W_OFF in beats.
struct tsr_mm_w {
    uint32_t fmt = 0;
    uint32_t w_off = 0;
};
bool tsr_hc_mix_match(const ggml_cgraph * cg, int pre, tsr_hc_mix_group * out);
bool tsr_hc_post_match(const ggml_cgraph * cg, int post, tsr_hc_post_group * out);
// SW-127: the bytes of the hyper-connection area a graph needs (0: none): two lines per token of its largest mixer or combine of more than one token.
uint64_t tsr_graph_hc_bytes(const ggml_cgraph * cg);
bool tsr_ple_gate_match(const ggml_cgraph * cg, int gated, tsr_ple_gate_group * out);
// The records of the groups. probe: supports_op's question (handles 0; the weights' formats are the callers'). False with *why when the group
// cannot be expressed as one record or the planner refuses it. A tsr_hc_post_group with sigmoid = scale = -1 is the standalone DSV4_HC_POST (w given).
bool tsr_lower_hc_mix(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_hc_mix_group & g, const tsr_mm_w & wd,
                      const tsr_mm_w & wu, tsr_rec * out, std::string * why);
bool tsr_lower_hc_post(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_hc_post_group & g, tsr_rec * out, std::string * why);
bool tsr_lower_ple_gate(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_ple_gate_group & g, tsr_rec * out,
                        std::string * why);

// The indexer of a Qwen4 sparse-attention layer (SW-124 to SW-126). Full form (a ubatch of at most T_MAX tokens): the raw store, the pooling, the
// pooled store, the score and the selection are two records, QSA_SCORE at the LIGHTNING_INDEXER node and QSA_SELECT at the TOP_K_MASK node, and the
// FLASH_ATTN that reads the selection takes the mask summary of the layer's descriptor. Pool-only form (more tokens: the selection runs on the CPU):
// the stores and the pooling are one QSA_SCORE record at the pooled store, and the GET_ROWS of the pooled keys, which the CPU's indexer reads, is
// filled by the host after the launch (tsr_fusion::qsa_gathers). The members are the nodes of the matched region (tsr_qsa_match).
struct tsr_qsa_group {
    bool pool_only = false;
    tsr_qsa_region r;
    int kraw_at = -1;          // the absorbed node that first reads the raw keys: a CPY record copies them into the area there
    int head_score = -1;       // the node at which QSA_SCORE is emitted
    int head_sel = -1;         // the node at which QSA_SELECT is emitted (full form)
};
// The inputs of the full form's records of a graph that the backend reads before every launch to make the descriptor and the mask summary (tsr-qsa.h
// tsr_qsa_build): llama.cpp's pool lists and mask, and the positions of the new pools when the pooled key is rotated with IMROPE (the device rotates
// with section 0 only, so the sections 0 to 2 of every position must be equal). The layers share them.
struct tsr_qsa_set {
    bool full = true;                                   // the full form (every list below) or the stores alone (kidx, newp and newpos only)
    const ggml_tensor * pool_cells = nullptr, * pool_idxs = nullptr, * pool_mask = nullptr, * tail_idxs = nullptr;
    const ggml_tensor * new_pool_pos = nullptr;         // IMROPE only: the positions to check
    const ggml_tensor * pos = nullptr, * new_pool_idxs = nullptr, * k_idxs = nullptr, * cache = nullptr;   // the positions, the lists of the new pools, the cells of the tokens
    uint32_t T = 0, n_kv = 0, n_pool = 0, n_new = 0, K = 0;
};
tsr_qsa_set tsr_qsa_set_of(const tsr_qsa_region & r, bool full);
// Whether a ubatch of T tokens takes the full form (the device selects) or the pool-only form: T <= T_MAX. QSA_SCORE scores one query row per token in
// a ring block, the descriptor and the mask summary of every row are preload entries (SW §7.5).
bool tsr_qsa_full(const tsr_build_env & env, uint32_t T);
// The records of a group. probe: supports_op's question (handles 0). The second record is left empty in the pool-only form.
bool tsr_lower_qsa(const tsr_build_env & env, bool probe, const tsr_qsa_group & g, tsr_rec * score, tsr_rec * sel, std::string * why);
// The CPY record that copies the raw keys of the group into the area (emitted at group.kraw_at: ggml-alloc may reuse their memory before the records run)
bool tsr_lower_qsa_kraw(const tsr_build_env & env, bool probe, const tsr_qsa_group & g, tsr_rec * out, std::string * why);

struct tsr_fusion {
    std::vector<int32_t> with, into, softcap_mid, softcap_tail;
    // The Qwen4 groups, by the index of the head node (the DSV4_HC_PRE, the DSV4_HC_POST, the last MUL of the gate): -1 for none; the members have
    // into[member] = head
    std::vector<int32_t> hc_mix_of, hc_post_of, ple_of;
    std::vector<tsr_hc_mix_group> hc_mixes;
    std::vector<tsr_hc_post_group> hc_posts;
    std::vector<tsr_ple_gate_group> ples;
    // The indexer groups (tsr_qsa_group), by the index of the node at which a record is emitted (-1 for none; both heads of a full group name it)
    std::vector<int32_t> qsa_score_of, qsa_sel_of, qsa_kraw_of;
    std::vector<tsr_qsa_group> qsas;
    // The GET_ROWS nodes of pooled keys of an index cache that no full group absorbed (the CPU's indexer reads their results): the host fills them after the launch
    std::vector<int32_t> qsa_gathers;
    // A pooled store of an index cache that no group took (the indexer's graph is not what the matcher knows): its node and why
    std::vector<std::pair<int, std::string>> qsa_refused;
    // SW-97: the structure of a logit soft cap behind the MUL_MAT i (SCALE, TANH, SCALE: tsr_softcap_shape, each node free to move
    // to the MUL_MAT's position), whether or not the image has the fused kind: a head stored in row blocks lowers the chain per
    // block. -1 for none. softcap_mid / softcap_tail above are set only when the image has MUL_MAT_SOFTCAP.
    std::vector<int32_t> cap_first, cap_mid, cap_tail;
    std::vector<int32_t> route_of, scale_of, fold_of;
    std::vector<tsr_moe_route> routes;
    std::vector<tsr_moe_scale> scales;
    std::vector<tsr_moe_fold> folds;                      // fold_of[i]: the index of the group of the MUL_MAT_ID i (SW-136), else -1
    // SSM_CONV groups (tsr_lower_conv_group): for the SSM_CONV node i, the CONCAT, the state CPY (both earlier in the
    // graph) and the SILU (later) that its record absorbs; -1 for no group (silu: the group without SILU)
    std::vector<int32_t> conv_concat, conv_cpy, conv_silu;
    // SW-83: every state CPY of an SSM_CONV group (conv_cpy[i] is the one of slot 0, the final state)
    std::vector<std::vector<int32_t>> conv_cpys;
    // SW-113: the replay form of the conv group: for the SSM_CONV node i, the CONT (earlier) whose copy of the window it reads; -1
    // for none. conv_silu holds its SILU as for the other form.
    std::vector<int32_t> conv_cont;
    // SW-120: the PLE convolution group, anchored at its MUL_MAT i: its IM2COL and CONT (the SILU, if any, is conv_silu; the CONCAT,
    // conv_concat; the state CPYs, conv_cpys); -1 for none.
    std::vector<int32_t> conv_ple_im2col, conv_ple_cont;
    // GATED_DELTA_NET nodes with their state gather and state CPY (tsr_gdn_cell): by node index
    std::vector<tsr_gdn_cell> gdn_cell;
    uint32_t n_pairs = 0;
};
tsr_fusion tsr_build_fusion(const tsr_build_env & env, const ggml_cgraph * cg);

// The structure of the fusion groups, the part of their conditions that does not depend on the device, the addresses or the
// token count. tsr_build_fusion applies it and adds what the device and the addresses decide; Tesseract Pivot
// (tsr-pivot-graph.h) takes the same groups as the units it must keep together, so the two cannot disagree on a group's shape.
// A node that matches may still not fuse (placement, a node written in between): the unit then holds nodes the builder lowers
// separately, which costs nothing.
//   tsr_fusion_user     the first node after i that lists node i as a source, or -1 (a user in another graph)
//   tsr_fuse_pair_shape u, the first user of the MUL_MAT or RMS_NORM `node`, is the SCALE or the ADD (a bias or the residual of
//                       the MUL_MAT's shape) that its record absorbs, or the MUL by a weight that an RMS_NORM record absorbs
//   tsr_softcap_shape   behind the SCALE k of a MUL_MAT: the TANH and the closing SCALE of a softcap, each the only user of the
//                       one before (*mid, *tail)
//   tsr_moe_route_match the routing group headed by the SOFT_MAX i (group above), tsr_moe_scale_match the scale group of the
//                       MUL_MAT_ID i
//   tsr_conv_group_shape the SSM_CONV node i (or the MUL_MAT of the PLE convolution) with its CONCAT, state CPYs and SILU (the SILU is -1
//                       when there is none)
//   tsr_gdn_state_shape the GATED_DELTA_NET node i with its state view of the cache or its state gather, and its state CPY
struct tsr_conv_shape {
    int concat = -1, cpy = -1, silu = -1;
    std::vector<int32_t> cpys;            // every state CPY (cpy is the one of the final state)
    int cont = -1;                        // the replay form (SW-113): the CONT of the window (concat, cpy and cpys are then unset)
    // The PLE convolution (SW-120, node i is its MUL_MAT): the IM2COL (earlier) and the CONT (later; the SILU after it, if the CONT's
    // only user, is silu). concat, cpy, cpys are those of the window and the state. cont is not used.
    int im2col = -1, ple_cont = -1;
    bool ple = false;
};
struct tsr_gdn_shape {
    int gather = -1, cpy = -1;            // gather = -1 when the state is read from the cache (from_cache)
    uint32_t slots = 1, n_seq = 0;
    int32_t cell0 = 0;
    const ggml_tensor * ids = nullptr;    // the gather's index input
    bool from_cache = false;              // the state operand is a view of the cells the CPY writes: in place by structure
    // the replay form (SW-112): src[6..9] of the node and the nodes of the gathers of its pending rows (-1: not a gather)
    bool replay = false;
    int pend[3] = { -1, -1, -1 };
};
int  tsr_fusion_user(const ggml_cgraph * cg, int i);
bool tsr_fuse_pair_shape(const ggml_tensor * node, const ggml_tensor * u);
bool tsr_softcap_shape(const ggml_cgraph * cg, int k, int * mid, int * tail);
bool tsr_moe_route_match(const ggml_cgraph * cg, int i, tsr_moe_route * out);
bool tsr_moe_scale_match(const ggml_cgraph * cg, int i, tsr_moe_scale * out);
// The fold group of the MUL_MAT_ID i, by structure (no token count, no address): the MUL, the VIEWs and the ADD chain of build_moe_ffn with
// the use counts that make the MUL and the ADDs but the last unobserved. The builder takes it for one token (T = 1, n_used >= 2).
bool tsr_moe_fold_match(const ggml_cgraph * cg, int i, tsr_moe_fold * out);
bool tsr_conv_group_shape(const ggml_cgraph * cg, int i, tsr_conv_shape * out);
bool tsr_gdn_state_shape(const ggml_cgraph * cg, int i, tsr_gdn_shape * out);


// MoE lowering. tsr_lower_moe_route: the records of a router group, recs[0 .. *n) (at most TSR_MOE_ROUTE_RECS): for up to
// 64 tokens (one tile) the one MOE_ROUTE record, which writes the ids and the weights where the graph has them; for more
// tokens (SW-76) the MOE_ROUTE record writes them to the device scratch (env.scratch) and two CPY records move them into
// the ARGSORT and DIV tensors, because the allocator may have put those where the logits of a later tile still are;
// tsr_lower_mul_mat_id: the MUL_MAT_ID record of a node, with the table of its src[3] scale or of the scale group (sc != nullptr,
// the record then writes the MUL_MAT_ID's own tensor); fold (with the graph cg): the fold group, the record then writes its last ADD's
// tensor (SW-136); w: the resolved weights (nullptr in probe mode). False with *why if a record cannot
// be expressed or the firmware's planner refuses it.
constexpr uint32_t TSR_MOE_ROUTE_RECS = 3;
bool tsr_lower_moe_route(const tsr_build_env & env, const ggml_cgraph * cg, const tsr_moe_route & g, tsr_rec * recs, uint32_t * n,
                         std::string * why);
bool tsr_lower_mul_mat_id(const tsr_build_env & env, bool probe, const ggml_tensor * node, const tsr_moe_scale * sc,
                          const tsr_moe_w * w, tsr_rec * out, std::string * why, const tsr_moe_fold * fold = nullptr,
                          const ggml_cgraph * cg = nullptr);
// The CPY record that moves the scaled MUL_MAT_ID result into the MUL's tensor (src: the MUL_MAT_ID's tensor).
bool tsr_lower_moe_scale_copy(const tsr_build_env & env, const ggml_tensor * mmid, const ggml_tensor * mul, tsr_rec * out,
                              std::string * why);

// The identity of a graph for the per-graph cache (R7): every node's address, op, flags, type,
// shape, strides, data address, op parameters and sources (address, data, type, shape, strides),
// mixed into a 64-bit hash with `salt` (the backend's placement epoch). Values are not part of it.
uint64_t tsr_graph_key(const ggml_cgraph * cg, uint64_t salt);

// Name of a kind for logs and statistics ("MUL_MAT", "FLASH_ATTN", ...): tsr/opl.hpp kind_name.
const char * tsr_kind_name(uint32_t kind);

// The booted image provides kind (and JOIN, which every list may need): env.kinds (SW §6.9).
inline bool tsr_kind_in_image(uint64_t kinds, uint32_t kind) {
    return kind < tsr::opl::N_KINDS && ((kinds >> kind) & 1u) != 0 && ((kinds >> tsr::opl::K_JOIN) & 1u) != 0;
}

// TSR_KINDS (SW-14, SW-49): the kinds supports_op may route, as a mask the backend intersects with the
// booted image's. A comma-separated list read from left to right: "all" (every kind), "m6" (NOP, JOIN and
// MUL_MAT), "NAME" or "+NAME" adds a kind, "-NAME" removes one (names as tsr/opl.hpp kind_name, any
// case). The list starts from every kind if its first word removes one, else from NOP and JOIN, which
// cannot be removed. Unset or empty: every kind. Examples: "m6", "-FLASH_ATTN,-SET_ROWS_KV",
// "all,-RMS_NORM", "m6,+RMS_NORM". False with *why on an unknown word.
bool tsr_kinds_parse(const char * spec, uint64_t * mask, std::string * why);
