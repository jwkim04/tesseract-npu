// tsr/opl.hpp — op list format (docs/design/06-software-verification.md "SW" §7.2, SW-12,
// SW-15, SW-29): constants, the header / preload / record layouts, the graph executor's
// return codes (SW §7.3), CRC-32/ISO-HDLC, a freestanding record reader and a header-only host
// writer.
//
// Shared by the firmware (freestanding C++20, SW-8: graph.cpp and the kind handlers), the host
// build of the kernels (SW §6.8), the backend's OPL builder (C++17) and the tests. Everything
// above the "host writer" section is freestanding and C++17-compatible (no libstdc++, no heap);
// the writer is compiled only in hosted builds (__STDC_HOSTED__ = 1) and uses the standard library.
//
// Blob layout (little-endian, one 64-byte-aligned blob in device DRAM, SW §7.2):
//
//     [0, 64)               header (struct header)
//     [pre_off, +16 n_pre)  preload table (struct pre_entry), 64-aligned start (the writer puts it
//                           right after the header; the executor requires it inside the first
//                           OPL_AREA_LINES lines, SW §7.3)
//     [ops_off, +64 n_slots) op area: records in 64-byte slots, record i starting on a slot
//     total_bytes           = ops_off + 64 n_slots (a multiple of 64)
//
// Record (one or more slots):
//     word0: [7:0] kind, [11:8] n_slots - 1, [15:12] 0, [23:16] kind flags, [31:24] n_args
//     word1: [15:0] dep0, [31:16] dep1   (op indices < own index; 0xFFFF = none)
//     word2..: args[n_args]              (n_args <= 16 n_slots - 2)
// The op index is the record's position in the list (JOIN and NOP records count). An op with more
// than two predecessors is preceded by JOIN records (the writer emits them, add()).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace tsr {
namespace opl {

// ---------------------------------------------------------------------------------------------
// Constants (SW §7.2, §7.3)
// ---------------------------------------------------------------------------------------------
constexpr uint32_t MAGIC          = 0x4C504F54u;  // "TOPL" as a little-endian u32
constexpr uint32_t VERSION        = 1u;
constexpr uint32_t HDR_BYTES      = 64u;
constexpr uint32_t SLOT_BYTES     = 64u;
constexpr uint32_t SLOT_WORDS     = 16u;
constexpr uint32_t MAX_OPS        = 4096u;        // SW-29: records per list (DTCM tables)
constexpr uint32_t MAX_REC_SLOTS  = 16u;          // word0 [11:8] = n_slots - 1
constexpr uint32_t PRE_ENTRY_BYTES = 16u;
constexpr uint32_t PRE_ALIGN      = 64u;          // pre_byte alignment
constexpr uint32_t PRE_MAX_LINES  = 256u;         // SW §7.3: preload area <= 256 lines
constexpr uint32_t DEP_NONE       = 0xFFFFu;
constexpr uint32_t HANDLE_NONE    = 0xFFFFFFFFu;  // "no tensor" in an argument word (addend, weight, ...)

// Header flags (SW §7.2).
constexpr uint32_t F_REC           = 1u << 0;     // completion records (ISSUE_PUSH.REC) on every push
constexpr uint32_t F_MARK          = 1u << 1;     // TRACE_MARK NODE_BEGIN (op index) before each op
constexpr uint32_t F_SERIAL        = 1u << 2;     // join after every op (debugging)
constexpr uint32_t F_STOP_ON_ERROR = 1u << 3;     // stop pushing once an error is seen (backend: always)
constexpr uint32_t F_KNOWN         = 0xFu;        // other bits must be 0 (else BAD_VERSION, see graph.cpp)

// `graph` kernel launch arguments (SW §7.1): a0 OPL handle, a1 OPL bytes, a2 flags.
constexpr uint32_t LF_VERIFY_CRC = 1u << 0;

// Executor return codes (SW §7.3; RET of the DONE record, SW §6.4). 1 ... 4096: the failing op is
// RET - 1 (DONE STATUS TILE_ERR). Codes >= 0x8000_0000 are negative as int32: KERNEL_ERR.
constexpr uint32_t RET_OK             = 0u;
constexpr uint32_t RET_BAD_MAGIC      = 0x80000001u;
constexpr uint32_t RET_BAD_VERSION    = 0x80000002u;
constexpr uint32_t RET_TOO_MANY_OPS   = 0x80000003u;
constexpr uint32_t RET_BAD_RECORD     = 0x80000004u;  // unknown kind, wrong n_args, slot overflow, layout
constexpr uint32_t RET_BAD_DEP        = 0x80000005u;  // dep >= own index
constexpr uint32_t RET_SCRATCH        = 0x80000006u;  // the op cannot be planned in the ring
constexpr uint32_t RET_CRC            = 0x80000007u;

// ---------------------------------------------------------------------------------------------
// Kinds (SW §7.2). M6 implements NOP, JOIN and MUL_MAT; M7 the rest; 0x1E and 0x1F are the MoE kinds (the
// lowest free numbers); 0x20 and 0x21 are the split MUL_MAT (the lowest free numbers after those);
// 0x22 is FILL (the lowest free number after those); 0x2D-0x2F are the Gated DeltaNet kinds (numbered downward
// from the top of the free range); 0x23 is HC_MIX, 0x24 HC_POST and 0x27 PLE_GATE (the Qwen4 kinds), 0x25 and 0x26 are the
// QSA kinds; 0x28-0x2C are free and 0x30-0x3F are test kinds.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t K_NOP         = 0x00u;   // no tile ops; its ticket is "none"
constexpr uint32_t K_JOIN        = 0x01u;   // SYNC NOP over dep0, dep1
constexpr uint32_t K_MUL_MAT     = 0x10u;
constexpr uint32_t K_ADD         = 0x11u;
constexpr uint32_t K_MUL         = 0x12u;
constexpr uint32_t K_SCALE       = 0x13u;
constexpr uint32_t K_RMS_NORM    = 0x14u;
constexpr uint32_t K_GLU         = 0x15u;
constexpr uint32_t K_ROPE        = 0x16u;
constexpr uint32_t K_GET_ROWS    = 0x17u;
constexpr uint32_t K_SET_ROWS_KV = 0x18u;
constexpr uint32_t K_FLASH_ATTN  = 0x19u;
constexpr uint32_t K_CPY         = 0x1Au;
constexpr uint32_t K_UNARY       = 0x1Bu;
constexpr uint32_t K_MUL_MAT_SCALE = 0x1Cu;  // local pointwise epilogue and final DDR export
constexpr uint32_t K_MUL_MAT_SOFTCAP = 0x1Du;  // scale, TANH, scale before export
constexpr uint32_t K_MOE_ROUTE   = 0x1Eu;   // MoE: softmax over the router logits, top-k, renormalized weights (SW §7.5)
constexpr uint32_t K_MUL_MAT_ID  = 0x1Fu;   // MoE: MUL_MAT with the weight chosen per (token, slot) by an expert id (SW §7.5)
constexpr uint32_t K_MUL_MAT_BEGIN = 0x20u; // MUL_MAT up to the MVM, one T-tile: its ST comes with the MUL_MAT_END (SW §7.4)
constexpr uint32_t K_MUL_MAT_END = 0x21u;   // the ST of a MUL_MAT_BEGIN's y rows
constexpr uint32_t K_FILL        = 0x22u;   // rows of one constant f32 word: a store with no source (SW §7.5, SW-109)
constexpr uint32_t K_HC_MIX      = 0x23u;   // the hyper-connection mixer of one layer: norm, two MVMs, gate, stream mean (SW §7.5, SW-122)
constexpr uint32_t K_HC_POST     = 0x24u;   // the hyper-connection combine: res_s + x * 2 sigmoid(inject_s) (SW §7.5, SW-122)
constexpr uint32_t K_PLE_GATE    = 0x27u;   // the per-layer-embedding gate: signed sqrt of a stream dot product, sigmoid, times the value (SW-123)
constexpr uint32_t K_QSA_SCORE   = 0x25u;   // Qwen4's indexer: raw key store, pooling, pooled-key store, per-cell scores (SW §7.5, SW-125)
constexpr uint32_t K_QSA_SELECT  = 0x26u;   // the selection of the best pools and the attention mask it gives (SW §7.5, SW-126)
// Gated DeltaNet kinds (GDN software baseline; SW §7.10). Numbered from the top of the free range
// downward: 0x30-0x3F stay the test kinds, 0x1E upward belongs to the next kinds of the other
// extensions (MoE).
constexpr uint32_t K_SOFTPLUS    = 0x2Du;   // log(1 + exp(x)), composed from VU functions
constexpr uint32_t K_SSM_CONV    = 0x2Eu;   // causal conv1d with a rolling state (+ SILU), channel-vector layout
constexpr uint32_t K_GATED_DELTA_NET = 0x2Fu;   // the delta-rule recurrence of one layer
constexpr uint32_t N_KINDS       = 0x40u;   // kind table size (0x00-0x3F); a larger kind is BAD_RECORD

// Argument count of each defined kind (the table of SW §7.2), or NARGS_UNDEF for a kind without a
// definition (the executor answers BAD_RECORD). A record must carry exactly this many arguments.
constexpr uint32_t NARGS_UNDEF = 0xFFu;
constexpr uint32_t kind_nargs(uint32_t kind) {
    switch (kind) {
        case K_NOP:         return 0u;
        case K_JOIN:        return 0u;
        case K_MUL_MAT:     return 12u;
        case K_ADD:         return 10u;
        case K_MUL:         return 10u;
        case K_SCALE:       return 8u;
        case K_RMS_NORM:    return 10u;
        case K_GLU:         return 9u;
        case K_ROPE:        return 14u;
        case K_GET_ROWS:    return 7u;
        case K_SET_ROWS_KV: return 12u;
        case K_FLASH_ATTN:  return 22u;
        case K_CPY:         return 6u;
        case K_UNARY:       return 7u;
        case K_MUL_MAT_SCALE: return 13u;
        case K_MUL_MAT_SOFTCAP: return 14u;
        case K_MOE_ROUTE:   return 9u;
        case K_MUL_MAT_ID:  return 17u;
        case K_MUL_MAT_BEGIN: return 12u;
        case K_MUL_MAT_END: return 1u;
        case K_FILL:        return 5u;
        case K_HC_MIX:      return 25u;
        case K_HC_POST:     return 13u;
        case K_PLE_GATE:    return 14u;
        case K_QSA_SCORE:   return 25u;
        case K_QSA_SELECT:  return 12u;
        case K_SOFTPLUS:    return 6u;
        case K_SSM_CONV:    return 12u;
        case K_GATED_DELTA_NET: return 22u;
        default:            return NARGS_UNDEF;
    }
}
// The argument words of the longest record the host builds (two slots: 16 words each, two of them header words); the host's record type
// holds this many (ggml-tesseract/tsr-rec.h). Every kind's count is at most this.
constexpr uint32_t MAX_KIND_ARGS = 2u * SLOT_WORDS - 2u;
constexpr bool kind_nargs_fit() {
    for (uint32_t k = 0; k < N_KINDS; ++k)
        if (kind_nargs(k) != NARGS_UNDEF && kind_nargs(k) > MAX_KIND_ARGS) return false;
    return true;
}
static_assert(kind_nargs_fit(), "opl.hpp: a kind has more argument words than MAX_KIND_ARGS");
// Smallest slot count holding n_args argument words.
constexpr uint32_t slots_for_nargs(uint32_t n_args) { return (n_args + 2u + SLOT_WORDS - 1u) / SLOT_WORDS; }

// Numerics revision of each defined kind (SW §6.9, SW-54), 0 for a kind without a definition. A
// result is reproducible by (Tesseract Core capability, configuration CFG0-CFG3 / CAPS, kind,
// revision). Bump a kind's revision in the change that can alter any output bit for the same record
// words, input bytes and configuration (not for push order, scheduling or scratch use, nor for
// accepting new inputs: that is a Basis minor), together with its digest in
// sw/ctrl/tests/kind_revs.txt (test_fw_kind_revs --update) and a line in the CHANGELOG's unreleased section. A new
// kind starts at 1; revisions never decrease and are never reused. Images declare the kinds they
// provide with TSR_KIND (tsr/rt.hpp), which records these values in .tsr_kinds.
constexpr uint32_t kind_rev(uint32_t kind) {
    switch (kind) {
        case K_NOP:         return 1u;
        case K_JOIN:        return 1u;
        case K_MUL_MAT:     return 1u;
        case K_ADD:         return 1u;
        case K_MUL:         return 1u;
        case K_SCALE:       return 1u;
        case K_RMS_NORM:    return 1u;
        case K_GLU:         return 1u;
        case K_ROPE:        return 1u;
        case K_GET_ROWS:    return 1u;
        case K_SET_ROWS_KV: return 1u;
        case K_FLASH_ATTN:  return 1u;
        case K_CPY:         return 1u;
        case K_UNARY:       return 1u;
        case K_MUL_MAT_SCALE: return 1u;
        case K_MUL_MAT_SOFTCAP: return 1u;
        case K_MOE_ROUTE:   return 1u;
        case K_MUL_MAT_ID:  return 1u;
        case K_MUL_MAT_BEGIN: return 1u;
        case K_MUL_MAT_END: return 1u;
        case K_FILL:        return 1u;
        case K_HC_MIX:      return 1u;
        case K_HC_POST:     return 1u;
        case K_PLE_GATE:    return 1u;
        case K_QSA_SCORE:   return 1u;
        case K_QSA_SELECT:  return 1u;
        case K_SOFTPLUS:    return 1u;
        case K_SSM_CONV:    return 1u;
        case K_GATED_DELTA_NET: return 2u;   // r2 (SW-78): with CAPS bit 8 (the VU's GDN op) and S_v >= 64 the fused path; else r1's bits
        default:            return 0u;
    }
}
// Name of a kind for logs, tools and statistics ("MUL_MAT", "FLASH_ATTN", ...); "?" if undefined.
constexpr const char * kind_name(uint32_t kind) {
    switch (kind) {
        case K_NOP:         return "NOP";
        case K_JOIN:        return "JOIN";
        case K_MUL_MAT:     return "MUL_MAT";
        case K_ADD:         return "ADD";
        case K_MUL:         return "MUL";
        case K_SCALE:       return "SCALE";
        case K_RMS_NORM:    return "RMS_NORM";
        case K_GLU:         return "GLU";
        case K_ROPE:        return "ROPE";
        case K_GET_ROWS:    return "GET_ROWS";
        case K_SET_ROWS_KV: return "SET_ROWS_KV";
        case K_FLASH_ATTN:  return "FLASH_ATTN";
        case K_CPY:         return "CPY";
        case K_UNARY:       return "UNARY";
        case K_MUL_MAT_SCALE: return "MUL_MAT_SCALE";
        case K_MUL_MAT_SOFTCAP: return "MUL_MAT_SOFTCAP";
        case K_MOE_ROUTE:   return "MOE_ROUTE";
        case K_MUL_MAT_ID:  return "MUL_MAT_ID";
        case K_MUL_MAT_BEGIN: return "MUL_MAT_BEGIN";
        case K_MUL_MAT_END: return "MUL_MAT_END";
        case K_FILL:        return "FILL";
        case K_HC_MIX:      return "HC_MIX";
        case K_HC_POST:     return "HC_POST";
        case K_PLE_GATE:    return "PLE_GATE";
        case K_QSA_SCORE:   return "QSA_SCORE";
        case K_QSA_SELECT:  return "QSA_SELECT";
        case K_SOFTPLUS:    return "SOFTPLUS";
        case K_SSM_CONV:    return "SSM_CONV";
        case K_GATED_DELTA_NET: return "GATED_DELTA_NET";
        default:            return "?";
    }
}
// The kind table signature (HELLO r4[31:16], SW §6.9): FNV-1a 32 over the 64 revision bytes rev[k]
// (the image's revision of kind k, 0 if absent), folded to 16 bits. It does not depend on the order
// of .tsr_kinds. No kinds: 0xB51B; NOP, JOIN and MUL_MAT at revision 1: 0x512E.
constexpr uint32_t kinds_sig(const uint8_t (&rev)[N_KINDS]) {
    uint32_t h = 2166136261u;
    for (uint32_t k = 0; k < N_KINDS; ++k) h = (h ^ rev[k]) * 16777619u;
    return (h ^ (h >> 16)) & 0xFFFFu;
}

// MUL_MAT (0x10) argument words (SW §7.2). Handles are {ch[31:28], beat[27:0]}; strides in lines.
namespace mm {
constexpr uint32_t X = 0, X_STRIDE = 1, Y = 2, Y_STRIDE = 3, W_OFF = 4, FMT = 5, N = 6, K = 7, T = 8,
                   ADD = 9, ADD_STRIDE = 10, FLAGS = 11, NARGS = 12;
constexpr uint32_t FLAG_ACC_DST = 1u << 0;   // y += W x (y is read and written)
}  // namespace mm

// MUL_MAT_BEGIN (0x20) and MUL_MAT_END (0x21): MUL_MAT whose ST comes with a later record (SW §7.4).
// BEGIN has MUL_MAT's twelve words (mm::*) with the same meaning and checks, and T <= the T-tile (one
// tile). END has one word: the op index of the BEGIN record whose y rows it stores.
namespace mmend {
constexpr uint32_t BEGIN = 0, NARGS = 1;
}  // namespace mmend

// Same input and final output layout as MUL_MAT. One f32 multiplication
// follows the completed dot product. The initial kind has no addend or ACC.
namespace mm_scale {
constexpr uint32_t SCALE = mm::NARGS, NARGS = SCALE + 1u;
constexpr uint32_t POST_SCALE = NARGS, SOFTCAP_NARGS = POST_SCALE + 1u;
constexpr bool operands_ok(uint32_t add, uint32_t add_stride, uint32_t flags) {
    return add == HANDLE_NONE && add_stride == 0u && flags == 0u;
}
}

// M7 kinds 0x11-0x1B (SW §7.2 table, word for word). Shapes are flattened to rows; handles are
// {ch[31:28], beat[27:0]} of 64-byte-aligned beats; strides are in lines; f32 parameters are bit
// patterns the host computed (SW §6.1, SW-8: the firmware has no float). "preload byte offset"
// words are byte offsets inside the list's preload area (SW §7.2 "Preload entry", §7.3), which the
// executor loaded and joined before op 0: the kind reads them with the RISC-V (GET_ROWS ids,
// SET_ROWS_KV indices, FLASH_ATTN's MSUM) or lets a VU op read them (ROPE positions).
// ADD (0x11) and MUL (0x12): dst = a (+|x) b per element; b row r mod B_PERIOD (p >= 1), or the
// one f32 scalar at b with FLAG_B_SCALAR.
namespace ew {
constexpr uint32_t DST = 0, DST_STRIDE = 1, A = 2, A_STRIDE = 3, B = 4, B_STRIDE = 5, N = 6, ROWS = 7,
                   B_PERIOD = 8, FLAGS = 9, NARGS = 10;
constexpr uint32_t FLAG_B_SCALAR = 1u << 0;     // b is one f32 scalar (a DRAM word, line-aligned)
constexpr uint32_t FLAGS_KNOWN = FLAG_B_SCALAR;
}  // namespace ew
// SCALE (0x13): dst = src * s, then + b when b != 0 (b compared as bits: +0.0 only).
namespace scl {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, N = 4, ROWS = 5, S = 6, B = 7, NARGS = 8;
}  // namespace scl
// RMS_NORM (0x14), optionally fused with MUL by a weight (row r mod W_PERIOD of the weight tensor).
namespace rms {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, N = 4, ROWS = 5, EPS = 6, INV_N = 7, W = 8,
                   W_PERIOD = 9, NARGS = 10;
}  // namespace rms
// GLU (0x15), split form: dst = act(gate) * up.
namespace glu {
constexpr uint32_t DST = 0, DST_STRIDE = 1, GATE = 2, GATE_STRIDE = 3, UP = 4, UP_STRIDE = 5, N = 6, ROWS = 7,
                   VARIANT = 8, NARGS = 9;
constexpr uint32_t SWIGLU = 0u, GEGLU16 = 1u, GEGLU = 2u, VARIANT_MAX = GEGLU;
}  // namespace glu
// ROPE (0x16): positions are I32 per token in the preload area (POS, line-aligned: the VU's ROPE
// reads them as an SPM operand, VU §5.4); TABLE: AUX f32 x n_dims/2 (freq factors, or the A table
// with MODE_ATAB), HANDLE_NONE for none.
namespace rope {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, POS = 4, TABLE = 5, TS = 6, M = 7,
                   FREQ_SCALE = 8, HEAD_DIM = 9, N_DIMS = 10, N_HEADS = 11, N_TOKENS = 12, MODE = 13, NARGS = 14;
constexpr uint32_t MODE_NEOX = 1u << 0, MODE_ATAB = 1u << 1, MODE_KNOWN = MODE_NEOX | MODE_ATAB;
}  // namespace rope
// GET_ROWS (0x17): dst row i = src row ids[i] (I32 ids in the preload area, read by the RISC-V).
namespace getrows {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, IDS = 4, N_IDS = 5, ROW_LINES = 6, NARGS = 7;
}  // namespace getrows
// SET_ROWS_KV (0x18): src rows into a KV plane at the cells idx[r] (I64 in the preload area, read by
// the RISC-V; the host checks idx < 2^31); GEOM = E/64 | LG << 16 (AT §4, §12).
namespace setrows {
constexpr uint32_t CACHE = 0, CACHE_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, IDX = 4, N_ROWS = 5, ROW_ELEMS = 6,
                   WHICH = 7, PLANE = 8, GEOM = 9, PLANE_KIND = 10, STREAM = 11, NARGS = 12;
constexpr uint32_t WHICH_K = 0u, WHICH_V = 1u;
}  // namespace setrows
// FLASH_ATTN (0x19, two slots): K/V in KV planes, the mask as its summary MSUM in the preload area
// (AT §7.3; the f32 mask copy MASK only when the MSUM is GENERAL); SOFTCAP must be 0.
namespace fa {
constexpr uint32_t DST = 0, DST_STRIDE = 1, Q = 2, Q_HEAD_STRIDE = 3, Q_TOKEN_STRIDE = 4, K_CACHE = 5, V_CACHE = 6,
                   N_KV = 7, HEAD_DIM = 8, N_HEAD = 9, N_HEAD_KV = 10, N_TOKENS = 11, MSUM = 12, MASK = 13,
                   SCALE = 14, SOFTCAP = 15, K_PLANE = 16, V_PLANE = 17, GEOM = 18, D = 19, G = 20, FLAGS = 21,
                   NARGS = 22;
}  // namespace fa
// CPY (0x1A): f32 -> f32 rows of ROW_LINES lines.
namespace cpy {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, ROW_LINES = 4, ROWS = 5, NARGS = 6;
}  // namespace cpy
// UNARY (0x1B).
namespace unary {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, N = 4, ROWS = 5, FUNC = 6, NARGS = 7;
constexpr uint32_t TANH = 0u, GELU16 = 1u, SILU = 2u, EXP = 3u, GELU = 4u, SIGMOID = 5u, FUNC_MAX = SIGMOID;
}  // namespace unary
// FILL (0x22): every word of `rows` rows of n f32 is the 32 bits VALUE, copied raw (VOP.SETC: no rounding, no NaN
// canonicalization, no read of the old content, so a cell that holds NaN or garbage becomes the value). A row is
// L(n) lines; the words [n, 16 L) of each row are 0, as for every f32 store (VU §4.2). Rows are dst-stride lines
// apart (stride at least L for more than one row).
namespace fill {
constexpr uint32_t DST = 0, DST_STRIDE = 1, N = 2, ROWS = 3, VALUE = 4, NARGS = 5;
}  // namespace fill

// The Qwen4 kinds (SW §7.5, SW-122, SW-123). Handles are DRAM handles {ch[31:28], beat[27:0]}; strides are in lines between tokens; f32
// parameters are bit patterns; a weight is a W_OFF (beats on every channel) and a format (opl FMT_*: 0 Q8_0, 1 Q4_K); n_embd is a multiple
// of 16, so that a stream row is whole lines (L = n_embd / 16) and a token's hc streams are hc L dense lines.
//
// HC_MIX: per token, x = the hc residual streams (hc L lines at X + t X_STRIDE):
//   FULL (flags 0)   xn = norm(x) with the grouped weight W_NORM (hc rows of L lines, dense: RMS_NORM with a weight of period hc, EPS and
//                    INV_N = 1 / n_embd the f32 bits the host computes);
//                    y = S_DOWN (W_DOWN . QACT(xn)) (N_DOWN = N_LO + hc rows: the lo part, then the hc inject words);
//                    the inject words go to the line at INJ + t INJ_STRIDE (4 words, zero tail);
//                    g = W_UP . QACT(SILU(lo)) (hc n_embd rows, K = N_LO); p_s = xn_s sigmoid(g_s);
//                    DST + t DST_STRIDE = S_PRE (((+0 + p_0) + p_1) + ...) (the order of ggml-cpu's hc_pre).
//   HEAD (flag 1)    the final mixer: N_DOWN = N_LO, no inject (INJ = HANDLE_NONE), the sum ((p_0 + p_1) + p_2) + ... as the decomposed graph.
//   PRE_ONLY (flag 2) ggml's DSV4_HC_PRE node alone: the streams of GATE (hc L lines per token, strides GATE_STRIDE) are the
//                    gate, X is xn already: DST = S_PRE (((+0 + xn_0 sigmoid(g_0)) + ...). W_NORM, W_DOWN, W_UP, INJ and the two
//                    lo-weight words are HANDLE_NONE.
// W_DOWN_LO and W_UP_LO are reserved (a second weight matrix per MVM): HANDLE_NONE in this revision.
namespace hcmix {
constexpr uint32_t DST = 0, DST_STRIDE = 1, X = 2, X_STRIDE = 3, W_NORM = 4, EPS = 5, W_DOWN = 6, FMT_DOWN = 7, N_DOWN = 8, W_UP = 9,
                   FMT_UP = 10, N_LO = 11, INJ = 12, INJ_STRIDE = 13, S_DOWN = 14, S_PRE = 15, N_EMBD = 16, HC = 17, T = 18, FLAGS = 19,
                   GATE = 20, GATE_STRIDE = 21, W_DOWN_LO = 22, W_UP_LO = 23, INV_N = 24, NARGS = 25;
constexpr uint32_t FLAG_HEAD = 1u, FLAG_PRE_ONLY = 2u, FLAGS_KNOWN = 3u;
}  // namespace hcmix
// HC_POST: per token, DST (hc L lines) = RES + X * w, w_s = 2 sigmoid(inject_s) (the 4 words at INJ + t INJ_STRIDE; FLAG_POST: they are w
// already), X = the block output (L lines): per stream VOP.MULCADD, FA(FM(x, w_s), res_s). S_POST is 2.0.
namespace hcpost {
constexpr uint32_t DST = 0, DST_STRIDE = 1, RES = 2, RES_STRIDE = 3, X = 4, X_STRIDE = 5, INJ = 6, INJ_STRIDE = 7, N_EMBD = 8, HC = 9, T = 10,
                   S_POST = 11, FLAGS = 12, NARGS = 13;
constexpr uint32_t FLAG_POST = 1u, FLAGS_KNOWN = 1u;
}  // namespace hcpost
// PLE_GATE: per token, with k and q the hc stream rows of A and B (L lines each, dense per token), s_r = SCALE sum_i k_r,i q_r,i (VOP.MUL,
// RED.SUM), gate_r = sigmoid(sgn(s_r) sqrt(max(|s_r|, CLAMP_MIN))), DST + t DST_STRIDE (hc L lines) = VALUE (L lines at VALUE + t
// VALUE_STRIDE) * gate_r per stream r. FLAG_GATE_ONLY: VALUE is HANDLE_NONE and DST + t DST_STRIDE is one line, the hc gates then a zero tail.
namespace plegate {
constexpr uint32_t DST = 0, DST_STRIDE = 1, A = 2, A_STRIDE = 3, B = 4, B_STRIDE = 5, VALUE = 6, VALUE_STRIDE = 7, N = 8, HC = 9, T = 10,
                   SCALE = 11, CLAMP_MIN = 12, FLAGS = 13, NARGS = 14;
constexpr uint32_t FLAG_GATE_ONLY = 1u, FLAGS_KNOWN = 1u;
}  // namespace plegate

// MoE kinds (SW §7.5, SW-60 to SW-65; docs/spec.md §13). Both read device-computed data with the RISC-V (the
// handler joins once per tile or ids chunk: the one place a kind waits inside the op stream).
//
// MOE_ROUTE (0x1E): per token, the softmax over the router logits (row of N_EXPERT f32 at LOGITS +
// token * LOGITS_STRIDE lines), the N_USED largest probabilities (value descending, ties by the smaller
// index, NaN first: the order of VU TOPK, selection by integer compares on the RISC-V) and their weights
// renormalized by the tree sum (tsr_ref_moe_route). Writes the expert numbers as I32 into the first
// line of row token of the IDS tensor (IDS + token * IDS_STRIDE lines; words N_USED .. 15 of the line
// are 0, the rest of the row is not touched) and the weights as f32 packed, N_USED words per token, at
// W (whole lines; the tail of the last line is 0). FLAGS must be 0.
namespace moer {
constexpr uint32_t LOGITS = 0, LOGITS_STRIDE = 1, IDS = 2, IDS_STRIDE = 3, W = 4, N_EXPERT = 5, N_USED = 6, T = 7,
                   FLAGS = 8, NARGS = 9;
constexpr uint32_t MAX_EXPERTS = 512u, MAX_USED = 16u;    // = TSR_MOE_MAX_EXPERTS, TSR_TOPK_MAX_K
constexpr uint32_t TILE_TOKENS = 64u;                     // tokens per tile (the c vector of a tile is up to 4 lines)
}  // namespace moer
// MUL_MAT_ID (0x1F): y[token, slot] = W[ids[token][slot]] . x[token, slot] for every (token, slot), each
// an MUL_MAT of T = 1 against the expert's weights at W_OFF + id * EXP_STRIDE (beats; the per-channel
// expert stride of an expert tensor, spec §4), optionally scaled by SCALE[id] (one f32 multiply after the
// dot product, ggml's `res * s`). x row (token, slot) is at X + token * X_TOK_STRIDE + slot * X_SLOT_STRIDE
// lines (X_SLOT_STRIDE 0: one row per token for every slot, the gate and up projections); y row
// (token, slot) is row token * N_USED + slot of the dst tensor, DST_STRIDE lines apart. IDS is an I32
// matrix of N_USED words per token, rows IDS_STRIDE bytes apart (a multiple of 4), at a line-aligned
// handle. An id outside [0, N_EXPERT) makes the op fail with DRAM_RANGE on its MVM (TILE_ERR on this
// op, never a panic). SCALE: HANDLE_NONE or an f32 table of N_EXPERT words at a line-aligned handle.
// FLAGS: see FLAG_FOLD (others must be 0).
namespace mmid {
constexpr uint32_t DST = 0, DST_STRIDE = 1, X = 2, X_SLOT_STRIDE = 3, X_TOK_STRIDE = 4, IDS = 5, IDS_STRIDE = 6,
                   W_OFF = 7, EXP_STRIDE = 8, FMT = 9, N = 10, K = 11, T = 12, N_USED = 13, N_EXPERT = 14,
                   SCALE = 15, FLAGS = 16, NARGS = 17;
constexpr uint32_t MAX_USED = 16u, MAX_EXPERTS = 4096u;
// FLAGS bit 0, FOLD (T = 1, N_USED >= 2): the record also forms the weighted sum of the slots, y = ((e_0 + e_1) + e_2) ...
// with e_j = FM(y_j, w_j) (build_moe_ffn's `ffn_moe_weighted` MUL and ADD chain). DST is one row of N elements and
// DST_STRIDE the handle (line-aligned) of the weights: N_USED packed f32 of the token, what MOE_ROUTE writes.
constexpr uint32_t FLAG_FOLD = 1u, FLAGS_KNOWN = FLAG_FOLD;
}  // namespace mmid

// The GDN kinds (SW §7.10): composed from existing VU operations and the DMA.
// Handles are {ch[31:28], beat[27:0]}; strides are in lines; f32 parameters are bit patterns.
//
// SOFTPLUS (0x2D): dst = softplus(src) = log(1 + exp(x)) for `rows` rows of n f32, by the stable
// composition max(x, 0) + log1p(exp(-|x|)) of VU functions (SW §7.10, decision SW-69).
namespace softplus {
constexpr uint32_t DST = 0, DST_STRIDE = 1, SRC = 2, SRC_STRIDE = 3, N = 4, ROWS = 5, NARGS = 6;
// The f32 constants of the composition (bit patterns; the firmware has no float): COEF[k] =
// RNE_f32(2 / (2k + 1)), k = 0 .. 5, then -1, 2 (= COEF[0]) and 1/2.
constexpr uint32_t COEF[6] = {0x40000000u, 0x3F2AAAABu, 0x3ECCCCCDu, 0x3E924925u, 0x3E638E39u, 0x3E3A2E8Cu};
constexpr uint32_t NEG_ONE = 0xBF800000u, TWO = 0x40000000u, HALF = 0x3F000000u;
}  // namespace softplus
// SSM_CONV (0x2E): the causal depthwise conv1d of a Gated DeltaNet layer on channel vectors.
// Token n (n = seq * T + t) is a row of C channels (C a multiple of 16) at X + n * X_TS; the
// kernel taps are d_conv rows of C words at W (row w = tap w, dense); the state is d_conv - 1 rows
// of C words per sequence, dense, at STATE_IN + seq * (d_conv - 1) * C / 16 (STATE_OUT likewise;
// the same lines are allowed). y[n][c] = sum over w of window[t + w][c] * W[w][c], summed in the
// order w = 0 .. d_conv - 1, where window rows 0 .. d_conv - 2 are the state and the rest the
// tokens; the new state is the last d_conv - 1 window rows. FLAG_SILU applies SILU to y.
namespace sconv {
constexpr uint32_t DST = 0, DST_TOKEN_STRIDE = 1, X = 2, X_TOKEN_STRIDE = 3, STATE_IN = 4, STATE_OUT = 5, W = 6,
                   N_CH = 7, D_CONV = 8, N_TOKENS = 9, N_SEQS = 10, FLAGS = 11, NARGS = 12;
constexpr uint32_t FLAG_SILU = 1u << 0, FLAGS_KNOWN = FLAG_SILU;
constexpr uint32_t D_CONV_MAX = 10u;
}  // namespace sconv
// GATED_DELTA_NET (0x2F, two slots): the recurrence of ggml_gated_delta_net (scalar gate, K = 1) for
// n_seqs sequences of T tokens (flattened token n = seq * T + t) and H_v heads of S_v x S_v f32 state.
// Rows are L = S_v / 16 lines. Head h of token n reads its q and k row of head h mod H_k at
// {Q,K} + (h mod H_k) * HEAD_STRIDE + n * TOKEN_STRIDE and its v row at V + h * V_HEAD_STRIDE +
// n * V_TOKEN_STRIDE; the gate g and beta of token n are H_v f32 at G + n * G_TOKEN_STRIDE and
// BETA + n * BETA_TOKEN_STRIDE. State of (seq, head): S_v rows of L lines at STATE_{IN,OUT} +
// (seq * H_v + h) * S_v * L (row j holds S[.][j]: the ggml-cpu layout). Output row (n, h) at
// DST + (n * H_v + h) * L. Per token: S *= exp(g); delta_j = (v_j - S_j . k) * beta;
// S_j += k * delta_j; o_j = (S_j . q) * SCALE (SW §7.10, decision SW-67). The firmware composes this from VU
// operations (revision 1) or, on a device with CAPS bit 8 and for S_v >= 64, runs the VU's GDN op (revision 2,
// block fixed-point dot products, SW-78); the record is the same.
namespace gdn {
constexpr uint32_t DST = 0, STATE_OUT = 1, STATE_IN = 2, Q = 3, Q_HEAD_STRIDE = 4, Q_TOKEN_STRIDE = 5, K = 6,
                   K_HEAD_STRIDE = 7, K_TOKEN_STRIDE = 8, V = 9, V_HEAD_STRIDE = 10, V_TOKEN_STRIDE = 11, G = 12,
                   G_TOKEN_STRIDE = 13, BETA = 14, BETA_TOKEN_STRIDE = 15, S_V = 16, H_K = 17, H_V = 18,
                   N_TOKENS = 19, N_SEQS = 20, SCALE = 21, NARGS = 22;
constexpr uint32_t S_V_MAX = 256u;
}  // namespace gdn

// The GEOM word of SET_ROWS_KV / FLASH_ATTN.
constexpr uint32_t geom_word(uint32_t e_div64, uint32_t lg) { return (e_div64 & 0xFFFFu) | (lg << 16); }
constexpr uint32_t geom_e64(uint32_t g) { return g & 0xFFFFu; }
constexpr uint32_t geom_lg(uint32_t g) { return g >> 16; }

// Preload data the M7 kinds read (SW §7.2; AT §7.3): element sizes and the MSUM image
// (= tsr_ref_at.h TSR_MSUM_*: header {'MSUM', n_q, n_kv, flags (bit0 GENERAL), f32-mask handle,
// 3 x 0}, then per query row {lo0, hi0, lo1, hi1}).
constexpr uint32_t PRE_POS_BYTES   = 4u;    // ROPE position (I32)
constexpr uint32_t PRE_ID_BYTES    = 4u;    // GET_ROWS id (I32)
constexpr uint32_t PRE_KVIDX_BYTES = 8u;    // SET_ROWS_KV cell index (I64)
constexpr uint32_t MSUM_MAGIC = 0x4D55534Du, MSUM_GENERAL = 1u, MSUM_HDR_WORDS = 8u, MSUM_ROW_WORDS = 4u;
constexpr uint32_t msum_bytes(uint32_t n_q) { return 4u * (MSUM_HDR_WORDS + MSUM_ROW_WORDS * n_q); }

// Qwen4's sparse-attention indexer (SW §7.5, SW-124 to SW-126; docs/design/03-attention-kv.md AT-23). The index
// cache of a layer is two device planes of E = 128 values per cell: RAW (the V layout: the raw key of every token,
// quantized as q8_0) and MEM (the K layout: the pooled key of the pool a cell belongs to, at all four member cells).
// Handles, strides in lines, f32 parameters as bit patterns, as for the kinds above.
//
// QSA_SCORE (0x25, two slots), per launch:
//   1. the raw store: the T rows of KRAW (128 f32 each, KRAW_STRIDE lines apart) are quantized (QACT A32) and stored
//      into RAW at the cells of the I64 indices at the preload byte KIDX (T of them), in token order;
//   2. pooling: for each of the N_NEW entries i of NEWP (I32 [4, N_NEW], dense, a device tensor: entry i = the four
//      member cells of a new pool) and NEWPOS (I32, the first N_NEW words: the position of the pool's first member):
//      an entry whose four cells are equal is padding and is skipped; otherwise the pooled key is the mean of the
//      four raw keys, RMS-normalized with the weight KNORM_W (n = 128, EPS, INV_D = 1/128), rotated (NEOX, ROPE_DIMS =
//      n_dims | head_dim << 16, theta scale ROPE_TS, attention factor ROPE_M, frequency scale ROPE_FS) at its position,
//      quantized, and stored into MEM at the four member cells;
//   3. the score (unless a no-score flag is set): the query QIDX (G heads of 128 f32 per token, QIDX_STRIDE lines
//      apart; normed and rotated by the records before it) against MEM: per cell, sum over the heads in order of
//      max(q_h . k, 0) * W_HEAD. A token row of the output is n_kv f32 scores (ceil(n_kv/16) lines), then the
//      maxima of each 16-cell group (ceil(that/16) lines); rows are SCORE_STRIDE lines apart. Which cells are scored is
//      the token's PDESC row. The record is a no-op for cells outside it.
// GEOM = E/64 (2) | LG << 16. T_HEADS = T | G << 16.
namespace qsas {
constexpr uint32_t SCORE = 0, SCORE_STRIDE = 1, KRAW = 2, KRAW_STRIDE = 3, QIDX = 4, QIDX_STRIDE = 5, RAW_PLANE = 6,
                   MEM_PLANE = 7, GEOM = 8, KIDX = 9, NEWP = 10, NEWPOS = 11, N_NEW = 12, KNORM_W = 13, EPS = 14,
                   INV_D = 15, ROPE_TS = 16, ROPE_M = 17, ROPE_FS = 18, ROPE_DIMS = 19, W_HEAD = 20, PDESC = 21,
                   N_KV = 22, T_HEADS = 23, FLAGS = 24, NARGS = 25;
constexpr uint32_t FLAG_POOL_ONLY = 1u << 0;     // steps 1 and 2 only (the selection is not this record's)
constexpr uint32_t FLAG_SKIP_SCORE = 1u << 1;    // steps 1 and 2 only (every visible pool is selected by shape)
constexpr uint32_t FLAGS_KNOWN = FLAG_POOL_ONLY | FLAG_SKIP_SCORE;
constexpr uint32_t KPOOL = 4u;                   // cells per pool
constexpr uint32_t D_IDX = 128u;                 // indexer head size = E of the planes
constexpr uint32_t G_MAX = 8u;                   // indexer heads
}  // namespace qsas
// QSA_SELECT (0x26, one slot): the pools to keep, and the f32 mask FLASH_ATTN reads (its MASK handle: row t at MASK +
// t * MASK_STRIDE lines, N_KV words and -inf up to a whole line). Per token row of the PDESC at the preload byte PDESC:
// the visible pools are p0 .. p0 + nv - 1; with nv <= K every visible pool is kept, else the K best by score (the
// SCORE rows of QSA_SCORE, SCORE_STRIDE lines apart; ties to the smaller pool number). The mask row is +0.0 at the
// cells of the kept pools and at the tail cells, -inf elsewhere. Nothing is written when the PDESC header does not
// ask for the mask (its rows are then all linear with nv <= K, and FLASH_ATTN reads them from its MSUM).
// POOL_IDXS (I32 [4, N_POOL], dense) and POOL_CELLS (I32 [N_POOL]) are device tensors; only a row that is not
// linear reads them.
namespace qsel {
constexpr uint32_t MASK = 0, MASK_STRIDE = 1, SCORE = 2, SCORE_STRIDE = 3, PDESC = 4, K = 5, N_KV = 6, T = 7,
                   POOL_IDXS = 8, POOL_CELLS = 9, N_POOL = 10, FLAGS = 11, NARGS = 12;
}  // namespace qsel
// The pool descriptor (preload data, 64-byte aligned): a header of 8 words {PDESC_MAGIC, n_rows, n_kv, flags
// (bit0 MASK), 4 x 0}, then per token row 8 words {flags (bit0 LINEAR), p0, nv, a, n_tail, tail0, tail1, tail2}.
// LINEAR: pool p (p0 <= p < p0 + nv) has the member cells a + 4 (p - p0) + k (k < 4) and the tail cells are
// a + 4 nv + j (j < n_tail <= 3); the tail cells t0 .. t2 are then informative. Not LINEAR: the cells of pool p
// are POOL_IDXS[p][k], and the tail cells are tail0 .. tail(n_tail - 1).
constexpr uint32_t PDESC_MAGIC = 0x43445351u, PDESC_MASK = 1u, PDESC_HDR_WORDS = 8u, PDESC_ROW_WORDS = 8u;
constexpr uint32_t PDESC_LINEAR = 1u;
constexpr uint32_t pdesc_bytes(uint32_t n_q) { return 4u * (PDESC_HDR_WORDS + PDESC_ROW_WORDS * n_q); }
// The bytes of the descriptor that a QSA_SCORE record's preload entry must cover: the rows only when the record scores (it reads them then); with
// FLAG_POOL_ONLY or FLAG_SKIP_SCORE the descriptor is not read and the entry is its header, so that a ubatch of many tokens fits the preload area.
constexpr uint32_t pdesc_score_bytes(uint32_t n_q, uint32_t flags) {
    return (flags & (qsas::FLAG_POOL_ONLY | qsas::FLAG_SKIP_SCORE)) != 0u ? 4u * PDESC_HDR_WORDS : pdesc_bytes(n_q);
}

// ---------------------------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------------------------
struct header {
    uint32_t magic;        // MAGIC
    uint16_t version;      // 1
    uint16_t hdr_bytes;    // 64
    uint32_t n_ops;        // 1 ... 4096
    uint32_t n_slots;      // 64-byte slots in the op area
    uint32_t ops_off;      // byte offset of the op area (64-aligned)
    uint32_t flags;        // F_*
    uint32_t n_pre;        // preload entries
    uint32_t pre_off;      // byte offset of the preload table (64-aligned when n_pre > 0)
    uint32_t pre_lines;    // SPM lines of the preload area (<= 256)
    uint32_t graph_id;     // host hash, logged by the executor
    uint32_t total_bytes;  // blob size (a multiple of 64)
    uint32_t crc32;        // CRC-32/ISO-HDLC of bytes [64, total_bytes)
    uint32_t rsvd[4];      // 0
};
static_assert(sizeof(header) == HDR_BYTES, "OPL header is 64 bytes");

struct pre_entry {
    uint32_t src;          // DRAM handle (64-byte-aligned beat)
    uint32_t bytes;        // size in bytes (> 0)
    uint32_t pre_byte;     // byte offset inside the preload area, 64-aligned
    uint32_t rsvd;         // 0
};
static_assert(sizeof(pre_entry) == PRE_ENTRY_BYTES, "OPL preload entry is 16 bytes");

// Header word offsets (for readers that load words, e.g. through the SPM window).
namespace hw {
constexpr uint32_t MAGIC = 0, VER = 1, N_OPS = 2, N_SLOTS = 3, OPS_OFF = 4, FLAGS = 5, N_PRE = 6,
                   PRE_OFF = 7, PRE_LINES = 8, GRAPH_ID = 9, TOTAL = 10, CRC = 11;
}  // namespace hw

// Record word0 / word1 fields.
constexpr uint32_t w0_kind(uint32_t w0)   { return w0 & 0xFFu; }
constexpr uint32_t w0_slots(uint32_t w0)  { return ((w0 >> 8) & 0xFu) + 1u; }
constexpr uint32_t w0_rsvd(uint32_t w0)   { return (w0 >> 12) & 0xFu; }
constexpr uint32_t w0_kflags(uint32_t w0) { return (w0 >> 16) & 0xFFu; }
constexpr uint32_t w0_nargs(uint32_t w0)  { return w0 >> 24; }
constexpr uint32_t w1_dep0(uint32_t w1)   { return w1 & 0xFFFFu; }
constexpr uint32_t w1_dep1(uint32_t w1)   { return w1 >> 16; }
constexpr uint32_t make_w0(uint32_t kind, uint32_t n_slots, uint32_t kflags, uint32_t n_args) {
    return (kind & 0xFFu) | (((n_slots - 1u) & 0xFu) << 8) | ((kflags & 0xFFu) << 16) | ((n_args & 0xFFu) << 24);
}
constexpr uint32_t make_w1(uint32_t dep0, uint32_t dep1) { return (dep0 & 0xFFFFu) | ((dep1 & 0xFFFFu) << 16); }

// Summary of the last `graph` launch, kept by the executor in DTCM (__tsr_exec_state, exec.hpp)
// for the debugger and the tests (host tools read it from the image's DTCM by symbol). Not ABI
// beyond this SDK version.
struct exec_state {
    uint32_t n_ops;          // ops of the list (header n_ops; 0 if the header was refused)
    uint32_t n_done;         // ops whose pushes started (< n_ops after a stop or a refusal)
    uint32_t stopped;        // 1: pushing stopped (STOP_ON_ERROR saw an error, or an executor load failed)
    uint32_t graph_id;       // header graph_id
    uint32_t flags;          // header flags (| F_MARK for a PROF launch)
    uint32_t pidx0;          // ISSUE_PIDX of op 0's first push (pidx_end if no op started)
    uint32_t pidx_end;       // ISSUE_PIDX after the last pushed op (before join_all)
    uint32_t chunks;         // 128 KiB chunks of a streamed list (0: not streamed)
    uint32_t late_chunks;    // chunk loads pushed only when their first record was needed (not
                             // prefetched; 0 unless the prefetch rule is broken)
    uint32_t ret;            // the kernel's return value
    // Executor-optimization diagnostics (counted off the hot path; SW §7.8): MUL_MAT records the
    // decode fast path handed to kind_mulmat (T != 1, a wrap, non-DMA ring deps, a refused record),
    // the scratch ring's software joins (table full, skipped tail, more than two units) and its
    // allocations by the full algorithm (spm_ring::alloc_slow).
    uint32_t mm_fallback;
    uint32_t ring_joins;
    uint32_t ring_slow;
};

// ---------------------------------------------------------------------------------------------
// Validation helpers (pure; used by the executor and by the reader below)
// ---------------------------------------------------------------------------------------------
// Header checks of SW §7.3 step 1, in this order: magic (BAD_MAGIC); version, hdr_bytes, unknown
// flag bits and nonzero reserved words 48-63 (BAD_VERSION: fields an executor of this format does not know); n_ops in [1, 4096] (TOO_MANY_OPS; 0 ops is malformed: BAD_RECORD);
// layout (BAD_RECORD): total_bytes a multiple of 64, at least 64 and at most `blob_bytes` (the
// launch's a1), ops_off 64-aligned and >= 64, the op area [ops_off, ops_off + 64 n_slots) equal to
// the rest of the blob, n_ops <= n_slots <= 4096 x 16, the preload table 64-aligned inside [64, ops_off),
// pre_lines <= 256 (0 iff n_pre = 0). The CRC is the caller's (it needs the bytes).
constexpr uint32_t check_header(const header & h, uint32_t blob_bytes) {
    if (h.magic != MAGIC) return RET_BAD_MAGIC;
    if (h.version != VERSION || h.hdr_bytes != HDR_BYTES || (h.flags & ~F_KNOWN) != 0u ||
        (h.rsvd[0] | h.rsvd[1] | h.rsvd[2] | h.rsvd[3]) != 0u)
        return RET_BAD_VERSION;
    if (h.n_ops > MAX_OPS) return RET_TOO_MANY_OPS;
    if (h.n_ops == 0u) return RET_BAD_RECORD;
    const uint32_t tb = h.total_bytes;
    if (tb % SLOT_BYTES != 0u || tb < HDR_BYTES || tb > blob_bytes) return RET_BAD_RECORD;
    if (h.ops_off % SLOT_BYTES != 0u || h.ops_off < HDR_BYTES || h.ops_off > tb) return RET_BAD_RECORD;
    if (h.n_slots != (tb - h.ops_off) / SLOT_BYTES || h.n_slots < h.n_ops || h.n_slots > MAX_OPS * MAX_REC_SLOTS)
        return RET_BAD_RECORD;
    if (h.n_pre != 0u) {
        if (h.pre_off % SLOT_BYTES != 0u || h.pre_off < HDR_BYTES || h.pre_off > h.ops_off ||
            h.n_pre > (h.ops_off - h.pre_off) / PRE_ENTRY_BYTES)
            return RET_BAD_RECORD;
        if (h.pre_lines == 0u || h.pre_lines > PRE_MAX_LINES) return RET_BAD_RECORD;
    } else if (h.pre_lines != 0u) {
        return RET_BAD_RECORD;
    }
    return RET_OK;
}

// One preload entry against the header's preload area: bytes > 0, pre_byte 64-aligned, the entry
// inside [0, 64 pre_lines), rsvd 0. BAD_RECORD otherwise.
constexpr uint32_t check_pre(const pre_entry & e, uint32_t pre_lines) {
    if (e.bytes == 0u || e.pre_byte % PRE_ALIGN != 0u || e.rsvd != 0u) return RET_BAD_RECORD;
    const uint64_t end = uint64_t(e.pre_byte) + e.bytes;
    return end <= uint64_t(pre_lines) * SLOT_BYTES ? RET_OK : RET_BAD_RECORD;
}

// Record checks for op `idx` whose first slot is slot `slot` of an op area of `n_slots` slots:
// word0 [15:12] = 0, the record inside the op area (slot overflow), n_args <= 16 n_slots - 2
// (BAD_RECORD); a defined kind with exactly kind_nargs() arguments (BAD_RECORD); deps < idx or
// DEP_NONE (BAD_DEP). Kinds defined but not built into this image are the executor's business
// (no handler: BAD_RECORD).
// check_record_n takes the required argument count (NARGS_UNDEF: no such kind) from the caller
// (the executor's test kinds, exec.hpp).
constexpr uint32_t check_record_n(uint32_t w0, uint32_t w1, uint32_t idx, uint32_t slot, uint32_t n_slots,
                                  uint32_t want) {
    const uint32_t ns = w0_slots(w0);
    if (w0_rsvd(w0) != 0u || slot >= n_slots || ns > n_slots - slot || w0_nargs(w0) + 2u > ns * SLOT_WORDS)
        return RET_BAD_RECORD;
    if (want == NARGS_UNDEF || w0_nargs(w0) != want) return RET_BAD_RECORD;
    const uint32_t d0 = w1_dep0(w1), d1 = w1_dep1(w1);
    if ((d0 != DEP_NONE && d0 >= idx) || (d1 != DEP_NONE && d1 >= idx)) return RET_BAD_DEP;
    return RET_OK;
}
constexpr uint32_t check_record(uint32_t w0, uint32_t w1, uint32_t idx, uint32_t slot, uint32_t n_slots) {
    return check_record_n(w0, w1, idx, slot, n_slots, kind_nargs(w0_kind(w0)));
}

// ---------------------------------------------------------------------------------------------
// M7 argument records (SW §7.2): one struct per argument layout, the fields in word order
// (field i = argument word i, the indices of the namespaces above), and the words <-> struct
// conversions (args_of<A>::F lists the fields in word order). The host writer, the reader and the
// tests use them; the firmware's handlers read the words in place by index (exec.hpp).
// ---------------------------------------------------------------------------------------------
struct ew_args {         // ADD (0x11), MUL (0x12)
    uint32_t dst, dst_stride, a, a_stride, b, b_stride, n, rows, b_period, flags;
};
struct scale_args {      // SCALE (0x13); s, b: f32 bits
    uint32_t dst, dst_stride, src, src_stride, n, rows, s, b;
};
struct rms_norm_args {   // RMS_NORM (0x14); eps, inv_n: f32 bits
    uint32_t dst, dst_stride, src, src_stride, n, rows, eps, inv_n, w, w_period;
};
struct glu_args {        // GLU (0x15)
    uint32_t dst, dst_stride, gate, gate_stride, up, up_stride, n, rows, variant;
};
struct rope_args {       // ROPE (0x16); ts, m, freq_scale: f32 bits
    uint32_t dst, dst_stride, src, src_stride, pos, table, ts, m, freq_scale, head_dim, n_dims, n_heads, n_tokens,
        mode;
};
struct get_rows_args {   // GET_ROWS (0x17)
    uint32_t dst, dst_stride, src, src_stride, ids, n_ids, row_lines;
};
struct set_rows_kv_args {   // SET_ROWS_KV (0x18)
    uint32_t cache, cache_stride, src, src_stride, idx, n_rows, row_elems, which, plane, geom, plane_kind, stream;
};
struct flash_attn_args {    // FLASH_ATTN (0x19); scale, softcap: f32 bits
    uint32_t dst, dst_stride, q, q_head_stride, q_token_stride, k_cache, v_cache, n_kv, head_dim, n_head, n_head_kv,
        n_tokens, msum, mask, scale, softcap, k_plane, v_plane, geom, d, g, flags;
};
struct cpy_args {        // CPY (0x1A)
    uint32_t dst, dst_stride, src, src_stride, row_lines, rows;
};
struct unary_args {      // UNARY (0x1B)
    uint32_t dst, dst_stride, src, src_stride, n, rows, func;
};
struct fill_args {       // FILL (0x22); value: f32 bits
    uint32_t dst, dst_stride, n, rows, value;
};
struct hc_mix_args {     // HC_MIX (0x23)
    uint32_t dst, dst_stride, x, x_stride, w_norm, eps, w_down, fmt_down, n_down, w_up, fmt_up, n_lo, inj, inj_stride, s_down, s_pre,
        n_embd, hc, t, flags, gate, gate_stride, w_down_lo, w_up_lo, inv_n;
};
struct hc_post_args {    // HC_POST (0x24)
    uint32_t dst, dst_stride, res, res_stride, x, x_stride, inj, inj_stride, n_embd, hc, t, s_post, flags;
};
struct ple_gate_args {   // PLE_GATE (0x27)
    uint32_t dst, dst_stride, a, a_stride, b, b_stride, value, value_stride, n, hc, t, scale, clamp_min, flags;
};
struct qsa_score_args {  // QSA_SCORE (0x25); eps, inv_d, rope_ts, rope_m, rope_fs, w_head: f32 bits
    uint32_t score, score_stride, kraw, kraw_stride, qidx, qidx_stride, raw_plane, mem_plane, geom, kidx, newp, newpos,
        n_new, knorm_w, eps, inv_d, rope_ts, rope_m, rope_fs, rope_dims, w_head, pdesc, n_kv, t_heads, flags;
};
struct qsa_select_args { // QSA_SELECT (0x26)
    uint32_t mask, mask_stride, score, score_stride, pdesc, k, n_kv, t, pool_idxs, pool_cells, n_pool, flags;
};
struct moe_route_args {  // MOE_ROUTE (0x1E)
    uint32_t logits, logits_stride, ids, ids_stride, w, n_expert, n_used, t, flags;
};
struct mul_mat_id_args { // MUL_MAT_ID (0x1F)
    uint32_t dst, dst_stride, x, x_slot_stride, x_tok_stride, ids, ids_stride, w_off, exp_stride, fmt, n, k, t,
        n_used, n_expert, scale, flags;
};

template <class A> struct args_of;
template <> struct args_of<ew_args> {
    static constexpr uint32_t NARGS = ew::NARGS;
    static constexpr uint32_t ew_args::* F[NARGS] = {&ew_args::dst, &ew_args::dst_stride, &ew_args::a,
        &ew_args::a_stride, &ew_args::b, &ew_args::b_stride, &ew_args::n, &ew_args::rows, &ew_args::b_period,
        &ew_args::flags};
};
template <> struct args_of<scale_args> {
    static constexpr uint32_t NARGS = scl::NARGS;
    static constexpr uint32_t scale_args::* F[NARGS] = {&scale_args::dst, &scale_args::dst_stride, &scale_args::src,
        &scale_args::src_stride, &scale_args::n, &scale_args::rows, &scale_args::s, &scale_args::b};
};
template <> struct args_of<rms_norm_args> {
    static constexpr uint32_t NARGS = rms::NARGS;
    static constexpr uint32_t rms_norm_args::* F[NARGS] = {&rms_norm_args::dst, &rms_norm_args::dst_stride,
        &rms_norm_args::src, &rms_norm_args::src_stride, &rms_norm_args::n, &rms_norm_args::rows, &rms_norm_args::eps,
        &rms_norm_args::inv_n, &rms_norm_args::w, &rms_norm_args::w_period};
};
template <> struct args_of<glu_args> {
    static constexpr uint32_t NARGS = glu::NARGS;
    static constexpr uint32_t glu_args::* F[NARGS] = {&glu_args::dst, &glu_args::dst_stride, &glu_args::gate,
        &glu_args::gate_stride, &glu_args::up, &glu_args::up_stride, &glu_args::n, &glu_args::rows, &glu_args::variant};
};
template <> struct args_of<rope_args> {
    static constexpr uint32_t NARGS = rope::NARGS;
    static constexpr uint32_t rope_args::* F[NARGS] = {&rope_args::dst, &rope_args::dst_stride, &rope_args::src,
        &rope_args::src_stride, &rope_args::pos, &rope_args::table, &rope_args::ts, &rope_args::m,
        &rope_args::freq_scale, &rope_args::head_dim, &rope_args::n_dims, &rope_args::n_heads, &rope_args::n_tokens,
        &rope_args::mode};
};
template <> struct args_of<get_rows_args> {
    static constexpr uint32_t NARGS = getrows::NARGS;
    static constexpr uint32_t get_rows_args::* F[NARGS] = {&get_rows_args::dst, &get_rows_args::dst_stride,
        &get_rows_args::src, &get_rows_args::src_stride, &get_rows_args::ids, &get_rows_args::n_ids,
        &get_rows_args::row_lines};
};
template <> struct args_of<set_rows_kv_args> {
    static constexpr uint32_t NARGS = setrows::NARGS;
    static constexpr uint32_t set_rows_kv_args::* F[NARGS] = {&set_rows_kv_args::cache,
        &set_rows_kv_args::cache_stride, &set_rows_kv_args::src, &set_rows_kv_args::src_stride, &set_rows_kv_args::idx,
        &set_rows_kv_args::n_rows, &set_rows_kv_args::row_elems, &set_rows_kv_args::which, &set_rows_kv_args::plane,
        &set_rows_kv_args::geom, &set_rows_kv_args::plane_kind, &set_rows_kv_args::stream};
};
template <> struct args_of<flash_attn_args> {
    static constexpr uint32_t NARGS = fa::NARGS;
    static constexpr uint32_t flash_attn_args::* F[NARGS] = {&flash_attn_args::dst, &flash_attn_args::dst_stride,
        &flash_attn_args::q, &flash_attn_args::q_head_stride, &flash_attn_args::q_token_stride,
        &flash_attn_args::k_cache, &flash_attn_args::v_cache, &flash_attn_args::n_kv, &flash_attn_args::head_dim,
        &flash_attn_args::n_head, &flash_attn_args::n_head_kv, &flash_attn_args::n_tokens, &flash_attn_args::msum,
        &flash_attn_args::mask, &flash_attn_args::scale, &flash_attn_args::softcap, &flash_attn_args::k_plane,
        &flash_attn_args::v_plane, &flash_attn_args::geom, &flash_attn_args::d, &flash_attn_args::g,
        &flash_attn_args::flags};
};
template <> struct args_of<cpy_args> {
    static constexpr uint32_t NARGS = cpy::NARGS;
    static constexpr uint32_t cpy_args::* F[NARGS] = {&cpy_args::dst, &cpy_args::dst_stride, &cpy_args::src,
        &cpy_args::src_stride, &cpy_args::row_lines, &cpy_args::rows};
};
template <> struct args_of<unary_args> {
    static constexpr uint32_t NARGS = unary::NARGS;
    static constexpr uint32_t unary_args::* F[NARGS] = {&unary_args::dst, &unary_args::dst_stride, &unary_args::src,
        &unary_args::src_stride, &unary_args::n, &unary_args::rows, &unary_args::func};
};
template <> struct args_of<fill_args> {
    static constexpr uint32_t NARGS = fill::NARGS;
    static constexpr uint32_t fill_args::* F[NARGS] = {&fill_args::dst, &fill_args::dst_stride, &fill_args::n,
        &fill_args::rows, &fill_args::value};
};
template <> struct args_of<hc_mix_args> {
    static constexpr uint32_t NARGS = hcmix::NARGS;
    static constexpr uint32_t hc_mix_args::* F[NARGS] = {&hc_mix_args::dst, &hc_mix_args::dst_stride, &hc_mix_args::x,
        &hc_mix_args::x_stride, &hc_mix_args::w_norm, &hc_mix_args::eps, &hc_mix_args::w_down, &hc_mix_args::fmt_down,
        &hc_mix_args::n_down, &hc_mix_args::w_up, &hc_mix_args::fmt_up, &hc_mix_args::n_lo, &hc_mix_args::inj,
        &hc_mix_args::inj_stride, &hc_mix_args::s_down, &hc_mix_args::s_pre, &hc_mix_args::n_embd, &hc_mix_args::hc,
        &hc_mix_args::t, &hc_mix_args::flags, &hc_mix_args::gate, &hc_mix_args::gate_stride, &hc_mix_args::w_down_lo,
        &hc_mix_args::w_up_lo, &hc_mix_args::inv_n};
};
template <> struct args_of<hc_post_args> {
    static constexpr uint32_t NARGS = hcpost::NARGS;
    static constexpr uint32_t hc_post_args::* F[NARGS] = {&hc_post_args::dst, &hc_post_args::dst_stride, &hc_post_args::res,
        &hc_post_args::res_stride, &hc_post_args::x, &hc_post_args::x_stride, &hc_post_args::inj, &hc_post_args::inj_stride,
        &hc_post_args::n_embd, &hc_post_args::hc, &hc_post_args::t, &hc_post_args::s_post, &hc_post_args::flags};
};
template <> struct args_of<ple_gate_args> {
    static constexpr uint32_t NARGS = plegate::NARGS;
    static constexpr uint32_t ple_gate_args::* F[NARGS] = {&ple_gate_args::dst, &ple_gate_args::dst_stride, &ple_gate_args::a,
        &ple_gate_args::a_stride, &ple_gate_args::b, &ple_gate_args::b_stride, &ple_gate_args::value, &ple_gate_args::value_stride,
        &ple_gate_args::n, &ple_gate_args::hc, &ple_gate_args::t, &ple_gate_args::scale, &ple_gate_args::clamp_min,
        &ple_gate_args::flags};
};
template <> struct args_of<qsa_score_args> {
    static constexpr uint32_t NARGS = qsas::NARGS;
    static constexpr uint32_t qsa_score_args::* F[NARGS] = {&qsa_score_args::score, &qsa_score_args::score_stride,
        &qsa_score_args::kraw, &qsa_score_args::kraw_stride, &qsa_score_args::qidx, &qsa_score_args::qidx_stride,
        &qsa_score_args::raw_plane, &qsa_score_args::mem_plane, &qsa_score_args::geom, &qsa_score_args::kidx,
        &qsa_score_args::newp, &qsa_score_args::newpos, &qsa_score_args::n_new, &qsa_score_args::knorm_w,
        &qsa_score_args::eps, &qsa_score_args::inv_d, &qsa_score_args::rope_ts, &qsa_score_args::rope_m,
        &qsa_score_args::rope_fs, &qsa_score_args::rope_dims, &qsa_score_args::w_head, &qsa_score_args::pdesc,
        &qsa_score_args::n_kv, &qsa_score_args::t_heads, &qsa_score_args::flags};
};
template <> struct args_of<qsa_select_args> {
    static constexpr uint32_t NARGS = qsel::NARGS;
    static constexpr uint32_t qsa_select_args::* F[NARGS] = {&qsa_select_args::mask, &qsa_select_args::mask_stride,
        &qsa_select_args::score, &qsa_select_args::score_stride, &qsa_select_args::pdesc, &qsa_select_args::k,
        &qsa_select_args::n_kv, &qsa_select_args::t, &qsa_select_args::pool_idxs, &qsa_select_args::pool_cells,
        &qsa_select_args::n_pool, &qsa_select_args::flags};
};
template <> struct args_of<moe_route_args> {
    static constexpr uint32_t NARGS = moer::NARGS;
    static constexpr uint32_t moe_route_args::* F[NARGS] = {&moe_route_args::logits, &moe_route_args::logits_stride,
        &moe_route_args::ids, &moe_route_args::ids_stride, &moe_route_args::w, &moe_route_args::n_expert,
        &moe_route_args::n_used, &moe_route_args::t, &moe_route_args::flags};
};
template <> struct args_of<mul_mat_id_args> {
    static constexpr uint32_t NARGS = mmid::NARGS;
    static constexpr uint32_t mul_mat_id_args::* F[NARGS] = {&mul_mat_id_args::dst, &mul_mat_id_args::dst_stride,
        &mul_mat_id_args::x, &mul_mat_id_args::x_slot_stride, &mul_mat_id_args::x_tok_stride, &mul_mat_id_args::ids,
        &mul_mat_id_args::ids_stride, &mul_mat_id_args::w_off, &mul_mat_id_args::exp_stride, &mul_mat_id_args::fmt,
        &mul_mat_id_args::n, &mul_mat_id_args::k, &mul_mat_id_args::t, &mul_mat_id_args::n_used,
        &mul_mat_id_args::n_expert, &mul_mat_id_args::scale, &mul_mat_id_args::flags};
};
template <class A> constexpr void put_args(const A & a, uint32_t * w) {
    for (uint32_t i = 0; i < args_of<A>::NARGS; ++i) w[i] = a.*args_of<A>::F[i];
}
template <class A> constexpr A get_args(const uint32_t * w) {
    A a{};
    for (uint32_t i = 0; i < args_of<A>::NARGS; ++i) a.*args_of<A>::F[i] = w[i];
    return a;
}
// Every field once, in word order, at the index the namespaces above give it.
template <class A> constexpr bool args_layout_ok() {
    if (sizeof(A) != 4u * args_of<A>::NARGS) return false;
    for (uint32_t i = 0; i < args_of<A>::NARGS; ++i) {
        uint32_t w[args_of<A>::NARGS] = {};
        A a{};
        a.*args_of<A>::F[i] = 1u;
        put_args(a, w);
        for (uint32_t k = 0; k < args_of<A>::NARGS; ++k)
            if (w[k] != (k == i ? 1u : 0u)) return false;
    }
    return true;
}
static_assert(args_layout_ok<ew_args>() && args_layout_ok<scale_args>() && args_layout_ok<rms_norm_args>() &&
                  args_layout_ok<glu_args>() && args_layout_ok<rope_args>() && args_layout_ok<get_rows_args>() &&
                  args_layout_ok<set_rows_kv_args>() && args_layout_ok<flash_attn_args>() &&
                  args_layout_ok<cpy_args>() && args_layout_ok<unary_args>() && args_layout_ok<fill_args>() && args_layout_ok<hc_mix_args>() && args_layout_ok<hc_post_args>() &&
                  args_layout_ok<ple_gate_args>() &&
                  args_layout_ok<qsa_score_args>() && args_layout_ok<qsa_select_args>() &&
                  args_layout_ok<moe_route_args>() && args_layout_ok<mul_mat_id_args>(),
              "opl.hpp: M7 argument structs: one field per word, each once");
static_assert(args_of<ew_args>::F[ew::B_PERIOD] == &ew_args::b_period && args_of<scale_args>::F[scl::B] == &scale_args::b &&
                  args_of<rms_norm_args>::F[rms::W_PERIOD] == &rms_norm_args::w_period &&
                  args_of<glu_args>::F[glu::VARIANT] == &glu_args::variant &&
                  args_of<rope_args>::F[rope::N_TOKENS] == &rope_args::n_tokens &&
                  args_of<rope_args>::F[rope::MODE] == &rope_args::mode &&
                  args_of<get_rows_args>::F[getrows::ROW_LINES] == &get_rows_args::row_lines &&
                  args_of<set_rows_kv_args>::F[setrows::GEOM] == &set_rows_kv_args::geom &&
                  args_of<set_rows_kv_args>::F[setrows::STREAM] == &set_rows_kv_args::stream &&
                  args_of<flash_attn_args>::F[fa::MSUM] == &flash_attn_args::msum &&
                  args_of<flash_attn_args>::F[fa::SOFTCAP] == &flash_attn_args::softcap &&
                  args_of<flash_attn_args>::F[fa::FLAGS] == &flash_attn_args::flags &&
                  args_of<cpy_args>::F[cpy::ROWS] == &cpy_args::rows &&
                  args_of<unary_args>::F[unary::FUNC] == &unary_args::func &&
                  args_of<fill_args>::F[fill::VALUE] == &fill_args::value &&
                  args_of<hc_mix_args>::F[hcmix::INV_N] == &hc_mix_args::inv_n &&
                  args_of<hc_post_args>::F[hcpost::FLAGS] == &hc_post_args::flags &&
                  args_of<ple_gate_args>::F[plegate::FLAGS] == &ple_gate_args::flags &&
                  args_of<qsa_score_args>::F[qsas::FLAGS] == &qsa_score_args::flags &&
                  args_of<qsa_score_args>::F[qsas::SCORE] == &qsa_score_args::score &&
                  args_of<qsa_select_args>::F[qsel::FLAGS] == &qsa_select_args::flags &&
                  args_of<qsa_select_args>::F[qsel::K] == &qsa_select_args::k &&
                  args_of<moe_route_args>::F[moer::T] == &moe_route_args::t &&
                  args_of<moe_route_args>::F[moer::FLAGS] == &moe_route_args::flags &&
                  args_of<mul_mat_id_args>::F[mmid::EXP_STRIDE] == &mul_mat_id_args::exp_stride &&
                  args_of<mul_mat_id_args>::F[mmid::SCALE] == &mul_mat_id_args::scale &&
                  args_of<mul_mat_id_args>::F[mmid::FLAGS] == &mul_mat_id_args::flags,
              "opl.hpp: argument struct fields sit at their SW §7.2 word index");
static_assert(ew::NARGS == kind_nargs(K_ADD) && ew::NARGS == kind_nargs(K_MUL) && scl::NARGS == kind_nargs(K_SCALE) &&
                  rms::NARGS == kind_nargs(K_RMS_NORM) && glu::NARGS == kind_nargs(K_GLU) &&
                  rope::NARGS == kind_nargs(K_ROPE) && getrows::NARGS == kind_nargs(K_GET_ROWS) &&
                  setrows::NARGS == kind_nargs(K_SET_ROWS_KV) && fa::NARGS == kind_nargs(K_FLASH_ATTN) &&
                  cpy::NARGS == kind_nargs(K_CPY) && unary::NARGS == kind_nargs(K_UNARY) &&
                  moer::NARGS == kind_nargs(K_MOE_ROUTE) && mmid::NARGS == kind_nargs(K_MUL_MAT_ID) &&
                  mm::NARGS == kind_nargs(K_MUL_MAT) && mm::NARGS == kind_nargs(K_MUL_MAT_BEGIN) &&
                  mmend::NARGS == kind_nargs(K_MUL_MAT_END) && fill::NARGS == kind_nargs(K_FILL) && hcmix::NARGS == kind_nargs(K_HC_MIX) &&
                  hcpost::NARGS == kind_nargs(K_HC_POST) && plegate::NARGS == kind_nargs(K_PLE_GATE) &&
                  qsas::NARGS == kind_nargs(K_QSA_SCORE) && qsel::NARGS == kind_nargs(K_QSA_SELECT) &&
                  softplus::NARGS == kind_nargs(K_SOFTPLUS) &&
                  sconv::NARGS == kind_nargs(K_SSM_CONV) && gdn::NARGS == kind_nargs(K_GATED_DELTA_NET),
              "opl.hpp: argument counts = the SW §7.2 table");
static_assert(slots_for_nargs(fa::NARGS) == 2u && slots_for_nargs(rope::NARGS) == 1u &&
                  slots_for_nargs(gdn::NARGS) == 2u && slots_for_nargs(sconv::NARGS) == 1u &&
                  slots_for_nargs(hcmix::NARGS) == 2u && slots_for_nargs(hcpost::NARGS) == 1u && slots_for_nargs(plegate::NARGS) == 1u,
              "FLASH_ATTN, GATED_DELTA_NET and HC_MIX take two slots, ROPE, SSM_CONV, HC_POST and PLE_GATE one");
static_assert(slots_for_nargs(qsas::NARGS) == 2u && slots_for_nargs(qsel::NARGS) == 1u,
              "QSA_SCORE takes two slots, QSA_SELECT one");

// A preload reference [off, off + bytes) inside a preload area of pre_lines lines, off a multiple
// of `align` (a power of two).
constexpr bool pre_range_ok(uint32_t off, uint64_t bytes, uint32_t align, uint32_t pre_lines) {
    return (off & (align - 1u)) == 0u && uint64_t(off) + bytes <= uint64_t(pre_lines) * SLOT_BYTES;
}
// Alignment of each kind's preload reference: line-aligned where a unit reads it as
// an SPM operand (ROPE positions) or where the kind addresses it by lines (the MSUM image); the
// element size where only the RISC-V reads it (GET_ROWS ids, SET_ROWS_KV indices).
constexpr uint32_t PRE_POS_ALIGN = 64u, PRE_ID_ALIGN = 4u, PRE_KVIDX_ALIGN = 8u, PRE_MSUM_ALIGN = 64u;
constexpr uint32_t PRE_PDESC_ALIGN = 64u;   // the QSA pool descriptor (line-aligned; its rows are read by the RISC-V)

// Structural checks of an M7 record's argument words that hold on every device (SW §7.2), with the
// list's preload area of pre_lines lines: the enumerations (GLU variant, UNARY func, ROPE mode bits,
// SET_ROWS_KV which), ADD / MUL flag bits and b row period >= 1, RMS_NORM weight row period >= 1
// with a weight, FLASH_ATTN softcap = +0.0, and every preload reference inside the area with its
// alignment (ROPE 4 n_tokens bytes, GET_ROWS 4 n_ids, SET_ROWS_KV 8 n_rows, FLASH_ATTN the MSUM of
// n_tokens rows). RET_OK or RET_BAD_RECORD (also for n_args != the kind's count). Shapes and device
// limits (row lengths, head_dim, T_MAX, the ring budget, ...) are the kind planners' (plan.hpp
// plan_<kind>); NOP, JOIN, MUL_MAT (mm_plan), MUL_MAT_BEGIN, MUL_MAT_END and kinds without a definition return
// RET_OK here.
// The host reader applies it (reader::check_args); a kind handler applies what its kind needs.
constexpr uint32_t check_args(uint32_t kind, const uint32_t * a, uint32_t n_args, uint32_t pre_lines) {
    const uint32_t want = kind_nargs(kind);
    if (want == NARGS_UNDEF) return RET_OK;
    if (n_args != want) return RET_BAD_RECORD;
    bool ok = true;
    switch (kind) {
        case K_ADD:
        case K_MUL:
            ok = (a[ew::FLAGS] & ~ew::FLAGS_KNOWN) == 0u && a[ew::B_PERIOD] >= 1u;
            break;
        case K_RMS_NORM:
            ok = a[rms::W] == HANDLE_NONE || a[rms::W_PERIOD] >= 1u;
            break;
        case K_GLU:
            ok = a[glu::VARIANT] <= glu::VARIANT_MAX;
            break;
        case K_ROPE:
            ok = (a[rope::MODE] & ~rope::MODE_KNOWN) == 0u &&
                 pre_range_ok(a[rope::POS], uint64_t(PRE_POS_BYTES) * a[rope::N_TOKENS], PRE_POS_ALIGN, pre_lines);
            break;
        case K_GET_ROWS:
            ok = pre_range_ok(a[getrows::IDS], uint64_t(PRE_ID_BYTES) * a[getrows::N_IDS], PRE_ID_ALIGN, pre_lines);
            break;
        case K_SET_ROWS_KV:
            ok = a[setrows::WHICH] <= setrows::WHICH_V &&
                 pre_range_ok(a[setrows::IDX], uint64_t(PRE_KVIDX_BYTES) * a[setrows::N_ROWS], PRE_KVIDX_ALIGN, pre_lines);
            break;
        case K_FLASH_ATTN:
            ok = a[fa::SOFTCAP] == 0u &&
                 pre_range_ok(a[fa::MSUM], 4ull * (MSUM_HDR_WORDS + uint64_t(MSUM_ROW_WORDS) * a[fa::N_TOKENS]),
                              PRE_MSUM_ALIGN, pre_lines);
            break;
        case K_MUL_MAT_SCALE:
        case K_MUL_MAT_SOFTCAP:
            ok = mm_scale::operands_ok(a[mm::ADD], a[mm::ADD_STRIDE], a[mm::FLAGS]);
            break;
        case K_UNARY:
            ok = a[unary::FUNC] <= unary::FUNC_MAX;
            break;
        case K_QSA_SCORE:
            ok = (a[qsas::FLAGS] & ~qsas::FLAGS_KNOWN) == 0u &&
                 pre_range_ok(a[qsas::KIDX], uint64_t(PRE_KVIDX_BYTES) * (a[qsas::T_HEADS] & 0xFFFFu), PRE_KVIDX_ALIGN,
                              pre_lines) &&
                 pre_range_ok(a[qsas::PDESC], pdesc_score_bytes(a[qsas::T_HEADS] & 0xFFFFu, a[qsas::FLAGS]), PRE_PDESC_ALIGN, pre_lines);
            break;
        case K_QSA_SELECT:
            ok = a[qsel::FLAGS] == 0u && pre_range_ok(a[qsel::PDESC], pdesc_bytes(a[qsel::T]), PRE_PDESC_ALIGN, pre_lines);
            break;
        case K_MOE_ROUTE:
            ok = a[moer::FLAGS] == 0u;
            break;
        case K_MUL_MAT_ID:
            ok = (a[mmid::FLAGS] & ~mmid::FLAGS_KNOWN) == 0u && (a[mmid::IDS_STRIDE] & 3u) == 0u;
            break;
        case K_SSM_CONV:
            ok = (a[sconv::FLAGS] & ~sconv::FLAGS_KNOWN) == 0u;
            break;
        case K_HC_MIX:
            ok = (a[hcmix::FLAGS] & ~hcmix::FLAGS_KNOWN) == 0u;
            break;
        case K_HC_POST:
            ok = (a[hcpost::FLAGS] & ~hcpost::FLAGS_KNOWN) == 0u;
            break;
        case K_PLE_GATE:
            ok = (a[plegate::FLAGS] & ~plegate::FLAGS_KNOWN) == 0u;
            break;
        default:
            break;
    }
    return ok ? RET_OK : RET_BAD_RECORD;
}

// ---------------------------------------------------------------------------------------------
// CRC-32/ISO-HDLC (= zlib crc32: reflected 0xEDB88320, init and final XOR 0xFFFFFFFF; check value
// crc32("123456789") = 0xCBF43926). Nibble table: 64 bytes of .rodata in the firmware.
// Use: c = CRC_INIT; c = crc_bytes(c, p, n) / crc_word(c, w) ...; result = crc_final(c).
// ---------------------------------------------------------------------------------------------
constexpr uint32_t CRC_INIT = 0xFFFFFFFFu;
struct crc_nibble_table { uint32_t t[16]; };
constexpr crc_nibble_table make_crc_nibble_table() {
    crc_nibble_table r{};
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 4; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        r.t[i] = c;
    }
    return r;
}
inline constexpr crc_nibble_table CRC_NIBBLE = make_crc_nibble_table();

constexpr uint32_t crc_byte(uint32_t c, uint8_t b) {
    c ^= b;
    c = (c >> 4) ^ CRC_NIBBLE.t[c & 0xFu];
    c = (c >> 4) ^ CRC_NIBBLE.t[c & 0xFu];
    return c;
}
// Four bytes of a little-endian word, low byte first.
constexpr uint32_t crc_word(uint32_t c, uint32_t w) {
    c ^= w;
    for (int k = 0; k < 8; ++k) c = (c >> 4) ^ CRC_NIBBLE.t[c & 0xFu];
    return c;
}
constexpr uint32_t crc_bytes(uint32_t c, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) c = crc_byte(c, p[i]);
    return c;
}
constexpr uint32_t crc_final(uint32_t c) { return ~c; }
static_assert(crc_final(crc_word(crc_word(crc_byte(CRC_INIT, '1'), 0x35343332u), 0x39383736u)) == 0xCBF43926u,
              "CRC-32/ISO-HDLC check value");

// ---------------------------------------------------------------------------------------------
// Freestanding reader over a blob in addressable memory (host tools, tests, the backend's dumps;
// the executor reads through the SPM window with the same checks, graph.cpp). Copies, no heap.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t rd32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

struct record {
    uint32_t idx;          // op index
    uint32_t slot;         // first slot in the op area
    uint32_t kind, n_slots, kflags, n_args, dep0, dep1;
    const uint8_t * args;  // n_args little-endian words
    uint32_t arg(uint32_t i) const { return rd32(args + 4u * i); }
    // The first n argument words (n <= n_args).
    void words(uint32_t * out, uint32_t n) const {
        for (uint32_t i = 0; i < n; ++i) out[i] = arg(i);
    }
    // The argument words as an M7 argument struct (opl.hpp args_of); false (and *out untouched) if
    // n_args is not the layout's count.
    template <class A> bool args_as(A * out) const {
        if (n_args != args_of<A>::NARGS) return false;
        uint32_t w[args_of<A>::NARGS] = {};
        words(w, args_of<A>::NARGS);
        *out = get_args<A>(w);
        return true;
    }
};

class reader {
public:
    // Parses and checks the header (check_header with blob_bytes = bytes) and, if verify_crc, the
    // CRC. Returns RET_OK or the executor's code for the same blob.
    uint32_t open(const void * blob, uint32_t bytes, bool verify_crc) {
        p_ = static_cast<const uint8_t *>(blob);
        next_idx_ = 0;
        next_slot_ = 0;
        if (bytes < HDR_BYTES) return RET_BAD_MAGIC;
        h_.magic = rd32(p_ + 0);
        h_.version = uint16_t(rd32(p_ + 4) & 0xFFFFu);
        h_.hdr_bytes = uint16_t(rd32(p_ + 4) >> 16);
        h_.n_ops = rd32(p_ + 8);
        h_.n_slots = rd32(p_ + 12);
        h_.ops_off = rd32(p_ + 16);
        h_.flags = rd32(p_ + 20);
        h_.n_pre = rd32(p_ + 24);
        h_.pre_off = rd32(p_ + 28);
        h_.pre_lines = rd32(p_ + 32);
        h_.graph_id = rd32(p_ + 36);
        h_.total_bytes = rd32(p_ + 40);
        h_.crc32 = rd32(p_ + 44);
        for (uint32_t i = 0; i < 4u; ++i) h_.rsvd[i] = rd32(p_ + 48u + 4u * i);
        const uint32_t e = check_header(h_, bytes);
        if (e != RET_OK) return e;
        for (uint32_t i = 0; i < h_.n_pre; ++i) {
            const uint32_t pe = check_pre(pre(i), h_.pre_lines);
            if (pe != RET_OK) return pe;
        }
        if (verify_crc &&
            crc_final(crc_bytes(CRC_INIT, p_ + HDR_BYTES, h_.total_bytes - HDR_BYTES)) != h_.crc32)
            return RET_CRC;
        return RET_OK;
    }
    const header & hdr() const { return h_; }
    pre_entry pre(uint32_t i) const {
        const uint8_t * q = p_ + h_.pre_off + PRE_ENTRY_BYTES * i;
        pre_entry e{rd32(q), rd32(q + 4), rd32(q + 8), rd32(q + 12)};
        return e;
    }
    // Next record with the executor's record checks. Returns RET_OK, a check_record code, or
    // RET_BAD_RECORD after the last op (idx == n_ops). any_kind: a kind without a definition in
    // SW §7.2 (e.g. the executor tests' kinds 0x30-0x3F) is accepted with any argument count.
    uint32_t next(record & r, bool any_kind = false) {
        if (next_idx_ >= h_.n_ops) return RET_BAD_RECORD;
        const uint8_t * q = p_ + h_.ops_off + SLOT_BYTES * next_slot_;
        if (next_slot_ >= h_.n_slots) return RET_BAD_RECORD;
        const uint32_t w0 = rd32(q), w1 = rd32(q + 4);
        const uint32_t want = kind_nargs(w0_kind(w0));
        const uint32_t e = check_record_n(w0, w1, next_idx_, next_slot_, h_.n_slots,
                                          (want == NARGS_UNDEF && any_kind) ? w0_nargs(w0) : want);
        r.idx = next_idx_;
        r.slot = next_slot_;
        r.kind = w0_kind(w0);
        r.n_slots = w0_slots(w0);
        r.kflags = w0_kflags(w0);
        r.n_args = w0_nargs(w0);
        r.dep0 = w1_dep0(w1);
        r.dep1 = w1_dep1(w1);
        r.args = q + 8;
        if (e != RET_OK) return e;
        next_idx_ += 1u;
        next_slot_ += r.n_slots;
        return RET_OK;
    }
    // check_args (above) of a record next() returned, with this list's preload area: RET_OK or
    // RET_BAD_RECORD.
    uint32_t check_args(const record & r) const {
        uint32_t w[255] = {};
        if (r.n_args > 255u) return RET_BAD_RECORD;
        r.words(w, r.n_args);
        return opl::check_args(r.kind, w, r.n_args, h_.pre_lines);
    }

private:
    const uint8_t * p_ = nullptr;
    header h_{};
    uint32_t next_idx_ = 0, next_slot_ = 0;
};

}  // namespace opl
}  // namespace tsr

// =============================================================================================
// Host writer (hosted builds only): the backend's OPL builder and the tests.
// =============================================================================================
#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ && !defined(TSR_OPL_NO_WRITER)
#include <cstring>
#include <vector>

namespace tsr {
namespace opl {

// Builds one blob. Records are appended in order; add() returns the op index of the new record
// (after any JOIN records it inserted). Layout by finish(): header, preload table at 64 (rounded
// to a slot), op area, CRC over [64, total). Preload entries get 64-aligned pre_byte offsets in
// the order they are added; pre_lines covers the last one. Errors (more than 4096 ops, more than
// 256 preload lines, a dep that is not an earlier op) set ok() = false with a message.
class writer {
public:
    explicit writer(uint32_t flags = F_STOP_ON_ERROR, uint32_t graph_id = 0) : flags_(flags), graph_id_(graph_id) {}

    void set_flags(uint32_t f) { flags_ = f; }
    void set_graph_id(uint32_t id) { graph_id_ = id; }
    bool ok() const { return err_ == nullptr; }
    const char * error() const { return err_ ? err_ : ""; }
    uint32_t n_ops() const { return n_ops_; }
    uint32_t n_slots() const { return uint32_t(ops_.size() / SLOT_WORDS); }
    uint32_t pre_lines() const { return (pre_end_ + SLOT_BYTES - 1u) / SLOT_BYTES; }

    // A preload entry: returns its pre_byte (offset inside the preload area), or HANDLE_NONE.
    uint32_t add_preload(uint32_t src_handle, uint32_t bytes) {
        const uint32_t at = (pre_end_ + PRE_ALIGN - 1u) / PRE_ALIGN * PRE_ALIGN;
        if (bytes == 0u || uint64_t(at) + bytes > uint64_t(PRE_MAX_LINES) * SLOT_BYTES) {
            fail("preload area exceeds 256 lines (or an empty entry)");
            return HANDLE_NONE;
        }
        pre_.push_back(pre_entry{src_handle, bytes, at, 0u});
        pre_end_ = at + bytes;
        return at;
    }

    // Low level: one record with explicit word0 fields and deps (no JOIN folding, no checks beyond
    // the slot count; tests use it for malformed records). n_slots = 0 takes the minimum.
    uint32_t add_raw(uint32_t kind, const uint32_t * args, uint32_t n_args, uint32_t dep0, uint32_t dep1,
                     uint32_t kflags = 0, uint32_t n_slots = 0, uint32_t rsvd_bits = 0) {
        if (n_slots == 0u) n_slots = slots_for_nargs(n_args);
        if (n_slots == 0u || n_slots > MAX_REC_SLOTS || n_args > 255u) {
            fail("record slot count out of range");
            return HANDLE_NONE;
        }
        const size_t base = ops_.size();
        ops_.resize(base + size_t(n_slots) * SLOT_WORDS, 0u);
        ops_[base] = make_w0(kind, n_slots, kflags, n_args) | ((rsvd_bits & 0xFu) << 12);
        ops_[base + 1] = make_w1(dep0, dep1);
        for (uint32_t i = 0; i < n_args && 2u + i < n_slots * SLOT_WORDS; ++i) ops_[base + 2 + i] = args[i];
        return n_ops_++;
    }

    // One op with any number of predecessors (op indices; DEP_NONE and duplicates are dropped).
    // More than two are folded by JOIN records emitted before the op (SW §7.2): the first two
    // predecessors go into a JOIN, whose index replaces them at the end of the list, until two
    // remain. Returns the op's index.
    uint32_t add(uint32_t kind, const uint32_t * args, uint32_t n_args, const uint32_t * deps = nullptr,
                 uint32_t n_deps = 0, uint32_t kflags = 0, uint32_t n_slots = 0) {
        std::vector<uint32_t> q;
        for (uint32_t i = 0; i < n_deps; ++i) {
            const uint32_t d = deps[i];
            if (d == DEP_NONE) continue;
            if (d >= n_ops_) {
                fail("dependency on an op that is not earlier");
                return HANDLE_NONE;
            }
            bool dup = false;
            for (uint32_t x : q) dup = dup || x == d;
            if (!dup) q.push_back(d);
        }
        while (q.size() > 2u) {
            const uint32_t j = add_raw(K_JOIN, nullptr, 0, q[0], q[1]);
            q.erase(q.begin(), q.begin() + 2);
            q.push_back(j);
        }
        const uint32_t d0 = q.size() > 0 ? q[0] : DEP_NONE, d1 = q.size() > 1 ? q[1] : DEP_NONE;
        return add_raw(kind, args, n_args, d0, d1, kflags, n_slots);
    }
    uint32_t add(uint32_t kind, std::initializer_list<uint32_t> args, std::initializer_list<uint32_t> deps = {},
                 uint32_t kflags = 0) {
        std::vector<uint32_t> a(args), d(deps);
        return add(kind, a.data(), uint32_t(a.size()), d.data(), uint32_t(d.size()), kflags);
    }

    // MUL_MAT record (SW §7.2 argument words, mm::*).
    uint32_t mul_mat(uint32_t x, uint32_t x_stride, uint32_t y, uint32_t y_stride, uint32_t w_off, uint32_t fmt,
                     uint32_t N, uint32_t K, uint32_t T, uint32_t addend = HANDLE_NONE, uint32_t addend_stride = 0,
                     uint32_t mm_flags = 0, const uint32_t * deps = nullptr, uint32_t n_deps = 0) {
        const uint32_t a[mm::NARGS] = {x, x_stride, y, y_stride, w_off, fmt, N, K, T, addend, addend_stride, mm_flags};
        return add(K_MUL_MAT, a, mm::NARGS, deps, n_deps);
    }

    // MUL_MAT_BEGIN record: the arguments of mul_mat(); its END is a later record that names it.
    uint32_t mul_mat_begin(uint32_t x, uint32_t x_stride, uint32_t y, uint32_t y_stride, uint32_t w_off, uint32_t fmt,
                           uint32_t N, uint32_t K, uint32_t T, uint32_t addend = HANDLE_NONE,
                           uint32_t addend_stride = 0, uint32_t mm_flags = 0, const uint32_t * deps = nullptr,
                           uint32_t n_deps = 0) {
        const uint32_t a[mm::NARGS] = {x, x_stride, y, y_stride, w_off, fmt, N, K, T, addend, addend_stride, mm_flags};
        return add(K_MUL_MAT_BEGIN, a, mm::NARGS, deps, n_deps);
    }
    // MUL_MAT_END record of the BEGIN at op index `begin`; the host also lists the BEGIN as a dependency.
    uint32_t mul_mat_end(uint32_t begin, const uint32_t * deps = nullptr, uint32_t n_deps = 0) {
        const uint32_t a[mmend::NARGS] = {begin};
        return add(K_MUL_MAT_END, a, mmend::NARGS, deps, n_deps);
    }

    // M7 records (SW §7.2 argument words, the structs of opl.hpp in word order). deps as for
    // add() (more than two predecessors: JOIN records first). The argument words are written as
    // given (check_args / the kind planners judge them; tests build malformed records this way).
    uint32_t add_add(const ew_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_ADD, a, deps, n_deps, kflags);
    }
    uint32_t add_mul(const ew_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_MUL, a, deps, n_deps, kflags);
    }
    uint32_t add_scale(const scale_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_SCALE, a, deps, n_deps, kflags);
    }
    uint32_t add_rms_norm(const rms_norm_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                          uint32_t kflags = 0) {
        return add_kind(K_RMS_NORM, a, deps, n_deps, kflags);
    }
    uint32_t add_glu(const glu_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_GLU, a, deps, n_deps, kflags);
    }
    uint32_t add_rope(const rope_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_ROPE, a, deps, n_deps, kflags);
    }
    uint32_t add_get_rows(const get_rows_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                          uint32_t kflags = 0) {
        return add_kind(K_GET_ROWS, a, deps, n_deps, kflags);
    }
    uint32_t add_set_rows_kv(const set_rows_kv_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                             uint32_t kflags = 0) {
        return add_kind(K_SET_ROWS_KV, a, deps, n_deps, kflags);
    }
    uint32_t add_flash_attn(const flash_attn_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                            uint32_t kflags = 0) {
        return add_kind(K_FLASH_ATTN, a, deps, n_deps, kflags);
    }
    uint32_t add_cpy(const cpy_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_CPY, a, deps, n_deps, kflags);
    }
    uint32_t add_unary(const unary_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_UNARY, a, deps, n_deps, kflags);
    }
    uint32_t add_fill(const fill_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_FILL, a, deps, n_deps, kflags);
    }
    uint32_t add_hc_mix(const hc_mix_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_HC_MIX, a, deps, n_deps, kflags);
    }
    uint32_t add_hc_post(const hc_post_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_HC_POST, a, deps, n_deps, kflags);
    }
    uint32_t add_ple_gate(const ple_gate_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_PLE_GATE, a, deps, n_deps, kflags);
    }
    uint32_t add_qsa_score(const qsa_score_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0, uint32_t kflags = 0) {
        return add_kind(K_QSA_SCORE, a, deps, n_deps, kflags);
    }
    uint32_t add_qsa_select(const qsa_select_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                            uint32_t kflags = 0) {
        return add_kind(K_QSA_SELECT, a, deps, n_deps, kflags);
    }
    uint32_t add_moe_route(const moe_route_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                           uint32_t kflags = 0) {
        return add_kind(K_MOE_ROUTE, a, deps, n_deps, kflags);
    }
    uint32_t add_mul_mat_id(const mul_mat_id_args & a, const uint32_t * deps = nullptr, uint32_t n_deps = 0,
                            uint32_t kflags = 0) {
        return add_kind(K_MUL_MAT_ID, a, deps, n_deps, kflags);
    }
    // The same with an initializer list of predecessors: w.add_rms_norm(a, {prev}).
    uint32_t add_add(const ew_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_ADD, a, deps, kflags);
    }
    uint32_t add_mul(const ew_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_MUL, a, deps, kflags);
    }
    uint32_t add_scale(const scale_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_SCALE, a, deps, kflags);
    }
    uint32_t add_rms_norm(const rms_norm_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_RMS_NORM, a, deps, kflags);
    }
    uint32_t add_glu(const glu_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_GLU, a, deps, kflags);
    }
    uint32_t add_rope(const rope_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_ROPE, a, deps, kflags);
    }
    uint32_t add_get_rows(const get_rows_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_GET_ROWS, a, deps, kflags);
    }
    uint32_t add_set_rows_kv(const set_rows_kv_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_SET_ROWS_KV, a, deps, kflags);
    }
    uint32_t add_flash_attn(const flash_attn_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_FLASH_ATTN, a, deps, kflags);
    }
    uint32_t add_cpy(const cpy_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_CPY, a, deps, kflags);
    }
    uint32_t add_unary(const unary_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_UNARY, a, deps, kflags);
    }
    uint32_t add_fill(const fill_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_FILL, a, deps, kflags);
    }
    uint32_t add_hc_mix(const hc_mix_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_HC_MIX, a, deps, kflags);
    }
    uint32_t add_hc_post(const hc_post_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_HC_POST, a, deps, kflags);
    }
    uint32_t add_ple_gate(const ple_gate_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_PLE_GATE, a, deps, kflags);
    }
    uint32_t add_qsa_score(const qsa_score_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_QSA_SCORE, a, deps, kflags);
    }
    uint32_t add_qsa_select(const qsa_select_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_QSA_SELECT, a, deps, kflags);
    }
    uint32_t add_moe_route(const moe_route_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_MOE_ROUTE, a, deps, kflags);
    }
    uint32_t add_mul_mat_id(const mul_mat_id_args & a, std::initializer_list<uint32_t> deps, uint32_t kflags = 0) {
        return add_kind(K_MUL_MAT_ID, a, deps, kflags);
    }
    template <class A> uint32_t add_kind(uint32_t kind, const A & a, std::initializer_list<uint32_t> deps,
                                         uint32_t kflags = 0) {
        std::vector<uint32_t> d(deps);
        return add_kind(kind, a, d.data(), uint32_t(d.size()), kflags);
    }
    template <class A> uint32_t add_kind(uint32_t kind, const A & a, const uint32_t * deps, uint32_t n_deps,
                                         uint32_t kflags) {
        uint32_t w[args_of<A>::NARGS];
        put_args(a, w);
        return add(kind, w, args_of<A>::NARGS, deps, n_deps, kflags);
    }

    // Preload entries of the M7 kinds (SW §7.2 "Preload entry"): returns the entry's pre_byte (the
    // record's preload byte offset word; 64-aligned, so every kind's alignment holds), or
    // HANDLE_NONE. src: the DRAM handle of the data the host wrote (positions I32 per token, ids
    // I32, KV cell indices I64, the MSUM image of n_q rows, opl.hpp msum_bytes).
    uint32_t pre_positions(uint32_t src, uint32_t n_tokens) { return add_preload(src, PRE_POS_BYTES * n_tokens); }
    uint32_t pre_ids(uint32_t src, uint32_t n_ids) { return add_preload(src, PRE_ID_BYTES * n_ids); }
    uint32_t pre_kv_idx(uint32_t src, uint32_t n_rows) { return add_preload(src, PRE_KVIDX_BYTES * n_rows); }
    uint32_t pre_msum(uint32_t src, uint32_t n_q) { return add_preload(src, msum_bytes(n_q)); }
    uint32_t pre_pdesc(uint32_t src, uint32_t n_q) { return add_preload(src, pdesc_bytes(n_q)); }

    // An f32 parameter's argument word (SW §7.2: f32 parameters are bit patterns the host computed).
    static uint32_t f32_bits(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    }

    // The blob (header, preload table, op area; CRC filled). Empty if !ok() or there are no ops
    // (callers that want malformed headers patch the returned bytes and call patch_crc()).
    std::vector<uint8_t> finish() const {
        std::vector<uint8_t> out;
        if (!ok() || n_ops_ == 0u) return out;
        if (n_ops_ > MAX_OPS) {
            const_cast<writer *>(this)->fail("more than 4096 ops (the builder must split, SW-29)");
            return out;
        }
        const uint32_t pre_off = pre_.empty() ? 0u : HDR_BYTES;
        const uint32_t pre_bytes = uint32_t(pre_.size()) * PRE_ENTRY_BYTES;
        const uint32_t ops_off = HDR_BYTES + (pre_bytes + SLOT_BYTES - 1u) / SLOT_BYTES * SLOT_BYTES;
        const uint32_t total = ops_off + uint32_t(ops_.size()) * 4u;
        out.assign(total, 0u);
        header h{};
        h.magic = MAGIC;
        h.version = uint16_t(VERSION);
        h.hdr_bytes = uint16_t(HDR_BYTES);
        h.n_ops = n_ops_;
        h.n_slots = n_slots();
        h.ops_off = ops_off;
        h.flags = flags_;
        h.n_pre = uint32_t(pre_.size());
        h.pre_off = pre_off;
        h.pre_lines = pre_.empty() ? 0u : pre_lines();
        h.graph_id = graph_id_;
        h.total_bytes = total;
        h.crc32 = 0u;
        put_header(out.data(), h);
        for (size_t i = 0; i < pre_.size(); ++i) {
            uint8_t * q = out.data() + pre_off + PRE_ENTRY_BYTES * i;
            wr32(q, pre_[i].src); wr32(q + 4, pre_[i].bytes); wr32(q + 8, pre_[i].pre_byte); wr32(q + 12, 0u);
        }
        for (size_t i = 0; i < ops_.size(); ++i) wr32(out.data() + ops_off + 4u * i, ops_[i]);
        patch_crc(out);
        return out;
    }

    // Recomputes header.crc32 over [64, total_bytes) (total_bytes as stored, clamped to the blob).
    static void patch_crc(std::vector<uint8_t> & blob) {
        if (blob.size() < HDR_BYTES) return;
        uint32_t tb = rd32(blob.data() + 4u * hw::TOTAL);
        if (tb > blob.size()) tb = uint32_t(blob.size());
        const uint32_t c = tb > HDR_BYTES ? crc_final(crc_bytes(CRC_INIT, blob.data() + HDR_BYTES, tb - HDR_BYTES))
                                          : crc_final(CRC_INIT);
        wr32(blob.data() + 4u * hw::CRC, c);
    }
    static void wr32(uint8_t * p, uint32_t v) {
        p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
    }
    static void put_header(uint8_t * p, const header & h) {
        wr32(p + 0, h.magic);
        wr32(p + 4, uint32_t(h.version) | uint32_t(h.hdr_bytes) << 16);
        wr32(p + 8, h.n_ops);
        wr32(p + 12, h.n_slots);
        wr32(p + 16, h.ops_off);
        wr32(p + 20, h.flags);
        wr32(p + 24, h.n_pre);
        wr32(p + 28, h.pre_off);
        wr32(p + 32, h.pre_lines);
        wr32(p + 36, h.graph_id);
        wr32(p + 40, h.total_bytes);
        wr32(p + 44, h.crc32);
        for (uint32_t i = 0; i < 4u; ++i) wr32(p + 48u + 4u * i, h.rsvd[i]);
    }

private:
    void fail(const char * m) {
        if (err_ == nullptr) err_ = m;
    }
    uint32_t flags_, graph_id_;
    uint32_t n_ops_ = 0;
    std::vector<uint32_t> ops_;       // op area words
    std::vector<pre_entry> pre_;
    uint32_t pre_end_ = 0;            // bytes used in the preload area
    const char * err_ = nullptr;
};

}  // namespace opl
}  // namespace tsr
#endif  // hosted writer
