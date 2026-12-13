// tsr-build.cpp — see tsr-build.h: the M7 records of ggml nodes (probe and build mode), supports_op for
// the M7 kinds, the fusion pass, the encoding of one record and the graph key.
#include "tsr-build.h"
#include "tsr-graph-index.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <strings.h>

// ggml_node_has_n_uses (use counts of the whole graph), struct ggml_cgraph; its static helpers are
// not all used here
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"
#pragma GCC diagnostic pop

#include "tsr/plan.hpp"
#include "tsr-weights.h"

namespace opl = tsr::opl;

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

static inline void tsr_mix(uint64_t * h, uint64_t v);

static uint32_t tsr_l16(uint64_t n) {            // L(n): lines of n f32 values (VU §4.2)
    return (uint32_t) ((n + 15u) / 16u);
}

static uint32_t tsr_bits(float f) {
    return tsr::opl::writer::f32_bits(f);
}

static float tsr_param_f32(const ggml_tensor * t, int i) {
    float f;
    memcpy(&f, (const char *) t->op_params + 4 * i, 4);
    return f;
}

static int32_t tsr_param_i32(const ggml_tensor * t, int i) {
    int32_t v;
    memcpy(&v, (const char *) t->op_params + 4 * i, 4);
    return v;
}

static bool tsr_ple_member_probe(const tsr_build_env & env, const ggml_tensor * node, bool probe, bool * handled, std::string * why);
static bool tsr_hc_member_probe(const tsr_build_env & env, const ggml_tensor * node, bool * handled, std::string * why);
static int tsr_hc_inject_source(const ggml_tensor * t, int64_t * T);
static bool tsr_hc_product_view(const ggml_tensor * v, bool inject, const ggml_tensor ** sc);
static bool tsr_lower_dsv4_node(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * out, std::string * why);
static bool tsr_fail(std::string * why, const char * fmt, ...) __attribute__((format(printf, 2, 3)));
static bool tsr_fail(std::string * why, const char * fmt, ...) {
    if (why != nullptr) {
        char buf[384];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        *why = buf;
    }
    return false;
}

bool tsr_gdn_is_replay(const ggml_tensor * node) {
    return node->op == GGML_OP_GATED_DELTA_NET &&
           (node->src[6] != nullptr || node->src[7] != nullptr || node->src[8] != nullptr || node->src[9] != nullptr ||
            tsr_param_i32(node, 1) != 0);
}

bool tsr_node_is_noop(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

// The tensor a view reads from (itself if not a view).
static const ggml_tensor * tsr_base(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

// An allocated tensor that is not in a Tesseract buffer (the op would read or write another backend's memory
// in place). Unallocated tensors (graph planning) and tensors with no on_device hook pass.
static bool tsr_foreign_buffer(const tsr_build_env & env, const ggml_tensor * t) {
    const ggml_tensor * b = tsr_base(t);
    return env.on_device && b->buffer != nullptr && !env.on_device(b);
}

// A leaf: a graph input or data, written before the launch (never by a node of the graph). The preload
// table may only carry such tensors: the executor loads it before op 0 (SW §7.3, SW-15).
static bool tsr_is_leaf(const ggml_tensor * t) {
    return tsr_base(t)->op == GGML_OP_NONE;
}

// The rows of t (SW §7.2: shapes are flattened to rows, rows = ne1·ne2·ne3): its elements contiguous
// (nb0 = the element size), and each dimension above 0 continuing the row sequence (a dimension of 1
// is skipped). *stride: bytes between consecutive rows (0 for one row).
static bool tsr_rows_shape(const ggml_tensor * t, uint64_t * rows, uint64_t * stride) {
    if (t->nb[0] != ggml_type_size(t->type) || ggml_blck_size(t->type) != 1) {
        return false;
    }
    uint64_t n = 1, st = 0, next = 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] == 1) {
            continue;
        }
        if (st == 0) {
            st = t->nb[d];
        } else if ((uint64_t) t->nb[d] != next) {
            return false;
        }
        n *= (uint64_t) t->ne[d];
        next = (uint64_t) t->nb[d] * (uint64_t) t->ne[d];
    }
    *rows = n;
    *stride = n > 1 ? st : 0;
    return true;
}

// ggml's broadcast of b over a's rows (ggml_can_repeat) as one row period (SW §7.2: b row r mod p):
// b's row dimensions equal a's up to some dimension and are 1 above it. *p = b's row count.
static bool tsr_row_period(const ggml_tensor * a, const ggml_tensor * b, uint32_t * p) {
    bool ones = false;
    uint64_t n = 1;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (!ones && b->ne[d] == a->ne[d]) {
            n *= (uint64_t) b->ne[d];
            continue;
        }
        if (b->ne[d] != 1) {
            return false;
        }
        ones = true;
    }
    if (n == 0 || n > UINT32_MAX) {
        return false;
    }
    *p = (uint32_t) n;
    return true;
}

// One row operand of a record: the handle of row 0, the rows and their stride in lines.
struct tsr_rows {
    uint32_t h = 0;
    uint64_t rows = 0;
    uint32_t stride = 0;      // lines between rows; one row: L(ne0)
    uint64_t elems = 0;       // ne0
};

// The device address of t's first byte: build mode env.loc (64-aligned, a handle's beat field);
// probe mode only the alignment / raw-ness that env.raw_ok reports. *h = 0 in probe mode.
static bool tsr_addr(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, uint32_t * h,
                     std::string * why) {
    if (probe) {
        if (env.raw_ok && !env.raw_ok(t)) {
            return tsr_fail(why, "%s '%s' is not addressable in place as raw device rows (64-byte base, not a device-format "
                            "weight, not in host memory)", what, t->name);
        }
        *h = 0;
        return true;
    }
    tsr_tloc l;
    if (!env.loc || !env.loc(t, &l)) {
        return tsr_fail(why, "%s '%s' is not in device memory the kinds can address in place", what, t->name);
    }
    if (l.off % TSR_BEAT_BYTES != 0 || l.off / TSR_BEAT_BYTES > 0x0FFFFFFFull) {
        return tsr_fail(why, "%s '%s' at ch%u+0x%llx is not 64-byte aligned or beyond a handle", what, t->name, l.ch,
                        (unsigned long long) l.off);
    }
    *h = tsr_dram_handle(l.ch, l.off);
    return true;
}

// An F32 row operand (the 64-byte rule: base and row stride multiples of 64 bytes, SW §9.3).
static bool tsr_f32_rows(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, tsr_rows * o,
                         std::string * why) {
    if (t->type != GGML_TYPE_F32) {
        return tsr_fail(why, "%s '%s' is %s, not F32", what, t->name, ggml_type_name(t->type));
    }
    uint64_t rows = 0, stride = 0;
    if (!tsr_rows_shape(t, &rows, &stride)) {
        return tsr_fail(why, "%s '%s' is not a sequence of equally spaced contiguous rows", what, t->name);
    }
    if (rows > 1 && (stride % TSR_LINE_BYTES != 0 || stride / TSR_LINE_BYTES > UINT32_MAX)) {
        return tsr_fail(why, "%s '%s': row stride %llu bytes is not a multiple of 64", what, t->name, (unsigned long long) stride);
    }
    if (rows == 0 || rows > UINT32_MAX || t->ne[0] <= 0) {
        return tsr_fail(why, "%s '%s' is empty or has too many rows", what, t->name);
    }
    o->rows = rows;
    o->elems = (uint64_t) t->ne[0];
    o->stride = rows > 1 ? (uint32_t) (stride / TSR_LINE_BYTES) : tsr_l16(o->elems);
    return tsr_addr(env, probe, t, what, &o->h, why);
}

// A record's result rows: as tsr_f32_rows, and the kinds store whole lines (L(n) per row), so a row
// whose n·4 bytes end inside a line writes up to the line's end. Allowed for a tensor of its own (its
// rows are then one row, or rows of whole lines by the stride rule; ggml-alloc pads every block to the
// buffer's 64-byte alignment), not for a view: the bytes after each of its rows belong to the tensor
// it views and may be live (also for views of several rows, whose stride is the viewed
// tensor's).
static bool tsr_out_rows(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, tsr_rows * o,
                         std::string * why) {
    if (!tsr_f32_rows(env, probe, t, what, o, why)) {
        return false;
    }
    if ((o->elems * 4) % TSR_LINE_BYTES != 0 && t->view_src != nullptr) {
        return tsr_fail(why, "%s '%s' is a view whose rows end inside a line: the device's whole-line stores would "
                        "overwrite the viewed tensor's bytes after each row", what, t->name);
    }
    return true;
}

// An index input of the preload table (ROPE positions, GET_ROWS ids: I32; SET_ROWS_KV cells: I64):
// a contiguous leaf of n elements.
static bool tsr_index_input(const tsr_build_env & env, bool probe, const ggml_tensor * t, enum ggml_type type, uint64_t n,
                            const char * what, uint32_t * h, std::string * why) {
    if (t->type != type || !ggml_is_contiguous(t) || (uint64_t) ggml_nelements(t) != n) {
        return tsr_fail(why, "%s '%s' must be a contiguous %s vector of %llu elements", what, t->name, ggml_type_name(type),
                        (unsigned long long) n);
    }
    if (!tsr_is_leaf(t)) {
        return tsr_fail(why, "%s '%s' is computed in the graph: the preload table carries graph inputs only (SW-15)",
                        what, t->name);
    }
    return tsr_addr(env, probe, t, what, h, why);
}

// The planner of the kind on the record's words (SW-20), and the host reader's structural rules.
static bool tsr_plan_ok(const tsr_build_env & env, const tsr_rec & r, std::string * why) {
    const uint32_t e = opl::check_args(r.kind, r.args, r.n_args, tsr::plan::PRE_MAX_LINES);
    if (e != opl::RET_OK) {
        return tsr_fail(why, "%s record: argument rules (opl::check_args) refuse it", tsr_kind_name(r.kind));
    }
    tsr::plan::kind_plan kp{};
    if (!tsr::plan::plan_kind(env.pl, r.kind, r.args, r.n_args, &kp)) {
        return tsr_fail(why, "%s record: the firmware's planner refuses it (%s)", tsr_kind_name(r.kind),
                        kp.status == opl::RET_SCRATCH ? "SCRATCH: one tile does not fit the SPM ring" : "BAD_RECORD");
    }
    return true;
}

const char * tsr_kind_name(uint32_t kind) { return opl::kind_name(kind); }

bool tsr_kinds_parse(const char * spec, uint64_t * mask, std::string * why) {
    const uint64_t keep = 1ull << opl::K_NOP | 1ull << opl::K_JOIN;   // every list may need them
    if (spec == nullptr || *spec == '\0') {
        *mask = ~0ull;
        return true;
    }
    uint64_t m = spec[0] == '-' ? ~0ull : keep;
    const std::string s(spec);
    for (size_t i = 0; i <= s.size();) {
        size_t j = s.find(',', i);
        j = j == std::string::npos ? s.size() : j;
        const std::string w = s.substr(i, j - i);
        i = j + 1;
        if (w == "all") {
            m = ~0ull;
            continue;
        }
        if (w == "m6") {
            m = keep | 1ull << opl::K_MUL_MAT;
            continue;
        }
        const bool del = !w.empty() && w[0] == '-';
        const std::string name = !w.empty() && (w[0] == '-' || w[0] == '+') ? w.substr(1) : w;
        uint32_t k = 0;
        while (k < opl::N_KINDS && (opl::kind_nargs(k) == opl::NARGS_UNDEF || strcasecmp(name.c_str(), opl::kind_name(k)) != 0)) {
            ++k;
        }
        if (k == opl::N_KINDS) {
            return tsr_fail(why, "TSR_KINDS='%s': '%s' is not all, m6 or [+|-] a kind name (MUL_MAT, ADD, RMS_NORM, "
                            "FLASH_ATTN, ...)", spec, w.c_str());
        }
        if (del && ((keep >> k) & 1u) != 0) {
            return tsr_fail(why, "TSR_KINDS='%s': %s cannot be removed", spec, opl::kind_name(k));
        }
        m = del ? m & ~(1ull << k) : m | 1ull << k;
    }
    *mask = m;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Lowering, one function per kind (SW §7.2 argument words; the ggml semantics they implement)
// ---------------------------------------------------------------------------------------------

// ADD / MUL: dst = a (+|x) b, b broadcast by whole rows (a row period) or per-row scalars
// (FLAG_B_SCALAR: b.ne0 = 1, a vector of p f32 words; Gemma's inp_scale_rows [1, T] and its
// layer_output_scale [1], SW §8 table).
static bool tsr_lower_ew(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || b == nullptr || !ggml_are_same_shape(a, node)) {
        return tsr_fail(why, "%s: a and the result differ in shape", ggml_op_name(node->op));
    }
    tsr_rows D, A;
    if (!tsr_out_rows(env, probe, node, "result", &D, why) || !tsr_f32_rows(env, probe, a, "a", &A, why)) {
        return false;
    }
    if (b->type != GGML_TYPE_F32) {
        return tsr_fail(why, "b '%s' is %s, not F32", b->name, ggml_type_name(b->type));
    }
    uint32_t p = 0;
    if (!tsr_row_period(node, b, &p)) {
        return tsr_fail(why, "b '%s' is not broadcast by whole rows or as one scalar per row period", b->name);
    }
    namespace e = opl::ew;
    uint32_t bh = 0, bstride = 0, flags = 0;
    if (b->ne[0] == 1 && node->ne[0] > 1) {
        // per-row scalars: p dense f32 words from a 64-byte-aligned base
        if (!ggml_is_contiguous(b)) {
            return tsr_fail(why, "b '%s' (per-row scalars) is not contiguous", b->name);
        }
        if (!tsr_addr(env, probe, b, "b", &bh, why)) {
            return false;
        }
        flags = e::FLAG_B_SCALAR;
    } else if (b->ne[0] == node->ne[0]) {
        tsr_rows B;
        if (!tsr_f32_rows(env, probe, b, "b", &B, why)) {
            return false;
        }
        bh = B.h;
        bstride = p == 1 ? 0u : B.stride;
    } else {
        return tsr_fail(why, "b '%s' has %lld columns, neither %lld nor 1", b->name, (long long) b->ne[0], (long long) node->ne[0]);
    }
    r->kind = node->op == GGML_OP_ADD ? opl::K_ADD : opl::K_MUL;
    r->n_args = e::NARGS;
    const opl::ew_args w{ D.h, D.stride, A.h, A.stride, bh, bstride, (uint32_t) D.elems, (uint32_t) D.rows, p, flags };
    opl::put_args(w, r->args);
    return true;
}

static bool tsr_ew_operands(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * s, tsr_rows * D, tsr_rows * S,
                            std::string * why);

static bool tsr_lower_scale(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * s = node->src[0];
    if (s == nullptr || !ggml_are_same_shape(s, node)) {
        return tsr_fail(why, "SCALE: source and result differ in shape");
    }
    if (node->view_src != nullptr && tsr_foreign_buffer(env, node)) {
        return tsr_fail(why, "SCALE writes '%s', which is in another backend's memory", tsr_base(node)->name);
    }
    tsr_rows D, S;
    if (!tsr_ew_operands(env, probe, node, s, &D, &S, why)) {
        return false;
    }
    r->kind = opl::K_SCALE;
    r->n_args = opl::scl::NARGS;
    // y = x·s, then + b when b's bits are not 0 (SW §7.2; ggml-cpu: x·s, or x·s + b when b != 0)
    const opl::scale_args w{ D.h, D.stride, S.h, S.stride, (uint32_t) D.elems, (uint32_t) D.rows,
                             tsr_bits(tsr_param_f32(node, 0)), tsr_bits(tsr_param_f32(node, 1)) };
    opl::put_args(w, r->args);
    return true;
}

// RMS_NORM, optionally with the MUL by a weight folded in (fused: the MUL; its b is the weight, its
// result the record's dst). The weight rows are dense, L(n) lines apart (SW §7.2), row r mod p.
static bool tsr_lower_rms(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * fused,
                          tsr_rec * r, std::string * why) {
    const ggml_tensor * x = node->src[0];
    const ggml_tensor * out = fused != nullptr ? fused : node;
    if (x == nullptr || !ggml_are_same_shape(x, node) || !ggml_are_same_shape(out, node)) {
        return tsr_fail(why, "RMS_NORM: source and result differ in shape");
    }
    tsr_rows D, X;
    if (!tsr_out_rows(env, probe, out, "result", &D, why)) {
        return false;
    }
    // A source whose tokens are not spaced like its heads (a view into a wider row: Gated DeltaNet's q and k in the
    // convolution output [128, H, T] with the token stride of the whole channel row) is normalized one token at a
    // time: one record per token, without a weight (SW §7.10).
    bool per_token = false;
    std::string why_x;
    if (!tsr_f32_rows(env, probe, x, "source", &X, &why_x)) {
        per_token = fused == nullptr && x->type == GGML_TYPE_F32 && x->nb[0] == 4 && x->ne[3] == 1 && x->ne[2] > 1 &&
                    (x->ne[1] == 1 || x->nb[1] % TSR_LINE_BYTES == 0) && x->nb[2] % TSR_LINE_BYTES == 0 &&
                    (uint64_t) x->nb[1] * x->ne[1] <= (uint64_t) x->nb[2] && (x->ne[0] * 4) % TSR_LINE_BYTES == 0;
        if (!per_token) {
            return tsr_fail(why, "%s", why_x.c_str());
        }
        X.rows = (uint64_t) x->ne[1];
        X.elems = (uint64_t) x->ne[0];
        X.stride = x->ne[1] > 1 ? (uint32_t) (x->nb[1] / TSR_LINE_BYTES) : tsr_l16(X.elems);
        if (!tsr_addr(env, probe, x, "source", &X.h, why)) {
            return false;
        }
    }
    uint32_t wh = opl::HANDLE_NONE, wp = 1;
    if (fused != nullptr) {
        const ggml_tensor * w = fused->src[1];
        if (fused->src[0] != node || w == nullptr || w->type != GGML_TYPE_F32 || w->ne[0] != node->ne[0] ||
            !tsr_row_period(node, w, &wp)) {
            return tsr_fail(why, "RMS_NORM + MUL: the weight is not an F32 row (period) of the norm's width");
        }
        if (wp > 1 && (!ggml_is_contiguous(w) || (node->ne[0] * 4) % TSR_LINE_BYTES != 0)) {
            return tsr_fail(why, "RMS_NORM + MUL: per-row weights must be dense rows of whole lines");
        }
        if (!tsr_addr(env, probe, w, "weight", &wh, why)) {
            return false;
        }
    }
    r->kind = opl::K_RMS_NORM;
    r->n_args = opl::rms::NARGS;
    const uint32_t n = (uint32_t) D.elems;
    const uint32_t rows = per_token ? (uint32_t) X.rows : (uint32_t) D.rows;
    // eps as ggml stores it; inv_n = 1/n (correctly rounded, = tsr_fdiv(1, n): SW §7.2)
    const opl::rms_norm_args w{ D.h, D.stride, X.h, X.stride, n, rows, tsr_bits(tsr_param_f32(node, 0)),
                                tsr_bits(1.0f / (float) n), wh, wp };
    opl::put_args(w, r->args);
    if (per_token && !probe) {
        const tsr_rec first = *r;      // a copy of r with no `more` yet: copying r inside the loop would copy the records so far
        for (int64_t t = 1; t < x->ne[2]; ++t) {
            tsr_rec q = first;
            q.args[opl::rms::SRC] = X.h + (uint32_t) (t * (int64_t) (x->nb[2] / TSR_LINE_BYTES));
            q.args[opl::rms::DST] = D.h + (uint32_t) (t * (int64_t) rows * D.stride);
            r->more.push_back(q);
        }
    }
    return true;
}

// GLU: SWIGLU, or GEGLU as GEGLU16 (the CPU's fp16-table form, SW-31); split form (gate = src0,
// up = src1) or the non-swapped single form (gate = the first half of src0's row, up = the second).
static bool tsr_lower_glu(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const enum ggml_glu_op op = ggml_get_glu_op(node);
    uint32_t variant = 0;
    if (op == GGML_GLU_OP_SWIGLU) {
        variant = opl::glu::SWIGLU;
    } else if (op == GGML_GLU_OP_GEGLU) {
        variant = opl::glu::GEGLU16;
    } else {
        return tsr_fail(why, "GLU %s is not on the device (SWIGLU, GEGLU)", ggml_glu_op_name(op));
    }
    const ggml_tensor * g = node->src[0];
    const ggml_tensor * u = node->src[1];
    tsr_rows D, G, U;
    if (!tsr_out_rows(env, probe, node, "result", &D, why)) {
        return false;
    }
    if (u != nullptr) {
        if (!ggml_are_same_shape(g, node) || !ggml_are_same_shape(u, node)) {
            return tsr_fail(why, "GLU: gate, up and the result differ in shape");
        }
        if (!tsr_f32_rows(env, probe, g, "gate", &G, why) || !tsr_f32_rows(env, probe, u, "up", &U, why)) {
            return false;
        }
    } else {
        if (tsr_param_i32(node, 1) != 0) {
            return tsr_fail(why, "GLU: the swapped single form is not supported");
        }
        if (g->ne[0] != 2 * node->ne[0] || ggml_nrows(g) != ggml_nrows(node)) {
            return tsr_fail(why, "GLU: the single form's source is not [2n, rows]");
        }
        if ((node->ne[0] * 4) % TSR_LINE_BYTES != 0) {
            return tsr_fail(why, "GLU single form: the up half does not start on a line (n %% 16 != 0)");
        }
        if (!tsr_f32_rows(env, probe, g, "gate|up", &G, why)) {
            return false;
        }
        U = G;
        if (!probe) {
            U.h = G.h + (uint32_t) ((uint64_t) node->ne[0] * 4 / TSR_BEAT_BYTES);   // same channel, n·4 bytes on
        }
    }
    r->kind = opl::K_GLU;
    r->n_args = opl::glu::NARGS;
    const opl::glu_args w{ D.h, D.stride, G.h, G.stride, U.h, U.stride, (uint32_t) D.elems, (uint32_t) D.rows, variant };
    opl::put_args(w, r->args);
    return true;
}

// The ROPE view rule (SW §7.2): [head_dim, n_heads, n_tokens] with each token's heads
// contiguous (nb1 = 4·head_dim) and tokens a multiple of 64 bytes apart (a fused-qkv view's token
// stride is the qkv row). *h, *stride (lines between tokens). out: the result, stored in whole lines
// per token, so a view must have tokens of whole lines (tsr_out_rows; holds by itself while the
// planner requires head_dim % 16 = 0).
static bool tsr_rope_view(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, bool out, uint32_t * h,
                          uint32_t * stride, std::string * why) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != 4 || (uint64_t) t->nb[1] != 4 * (uint64_t) t->ne[0] || t->ne[3] != 1) {
        return tsr_fail(why, "ROPE %s '%s' is not F32 [head_dim, n_heads, n_tokens] with contiguous heads", what, t->name);
    }
    const uint64_t H = (uint64_t) t->ne[0] * (uint64_t) t->ne[1] * 4;     // bytes of one token's heads
    if (t->ne[2] > 1 && (t->nb[2] % TSR_LINE_BYTES != 0 || (uint64_t) t->nb[2] < H)) {
        return tsr_fail(why, "ROPE %s '%s': token stride %zu bytes is not a multiple of 64 (or overlaps)", what, t->name, t->nb[2]);
    }
    if (out && t->view_src != nullptr && H % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "ROPE %s '%s' is a view whose tokens end inside a line (whole-line stores)", what, t->name);
    }
    *stride = t->ne[2] > 1 ? (uint32_t) (t->nb[2] / TSR_LINE_BYTES) : (uint32_t) ((H + 63) / 64);
    return tsr_addr(env, probe, t, what, h, why);
}

static bool tsr_lower_rope(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * x = node->src[0];
    const ggml_tensor * pos = node->src[1];
    const ggml_tensor * ff = node->src[2];
    int32_t n_dims = tsr_param_i32(node, 1);
    const int32_t mode = tsr_param_i32(node, 2);
    const float freq_base = tsr_param_f32(node, 5), freq_scale = tsr_param_f32(node, 6), ext_factor = tsr_param_f32(node, 7);
    if (probe && n_dims == 0 && freq_base == 0.0f && ff != nullptr) {
        // llama.cpp's weight-placement probe (src/llama-model-loader.cpp:998-1008: ggml_rope_ext with
        // every parameter 0) asks whether the device reads a freq_factors weight (Gemma 4's
        // rope_freqs); planned as a full rotation, so the weight is placed on the device
        n_dims = (int32_t) node->ne[0];
    }
    const float attn_factor = tsr_param_f32(node, 8);
    // IMROPE (Qwen3.5 / 3.6 / 3.8 interleaved M-RoPE): for text tokens the position streams are [p, p, p, 0]
    // (llama-batch.cpp), the sections then pick the same position for every pair and the rotation is NEOX's;
    // the device reads the first n_tokens positions (the temporal stream). A batch with image or video
    // positions would differ: the backend checks the inp_pos input when it is written (tsr_buffer_set_tensor).
    const bool imrope = mode == GGML_ROPE_TYPE_IMROPE;
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !imrope) {
        return tsr_fail(why, "ROPE mode %d (multi-section / vision) is not on the device", mode);
    }
    if (ext_factor != 0.0f) {
        return tsr_fail(why, "ROPE with YaRN ext_factor %g (the device form needs the host-folded A table, not built)", ext_factor);
    }
    if (tsr_param_i32(node, 15) != 0) {
        return tsr_fail(why, "ROPE with a position offset (ggml_rope_set_offset)");
    }
    if (x == nullptr || !ggml_are_same_shape(x, node) || pos == nullptr) {
        return tsr_fail(why, "ROPE: source and result differ in shape");
    }
    const uint32_t hd = (uint32_t) node->ne[0], nh = (uint32_t) node->ne[1], T = (uint32_t) node->ne[2];
    uint32_t dh = 0, ds = 0, sh = 0, ss = 0, ph = 0, th = opl::HANDLE_NONE;
    if (!tsr_rope_view(env, probe, node, "result", true, &dh, &ds, why) ||
        !tsr_rope_view(env, probe, x, "source", false, &sh, &ss, why)) {
        return false;
    }
    if (!tsr_index_input(env, probe, pos, GGML_TYPE_I32, imrope ? 4ull * T : T, "positions", &ph, why)) {
        return false;
    }
    if (imrope && strstr(pos->name, "inp_pos") == nullptr) {     // also the scheduler's copy, "Tesseract0#inp_pos#0"
        // the guard (tsr_check_imrope_pos) can only check llama.cpp's own position input, whose text batches are
        // [p, p, p, 0]; positions of any other graph (test-backend-ops draws them at random) keep the ROPE on the CPU
        return tsr_fail(why, "IMROPE: the positions '%s' are not llama.cpp's inp_pos input", pos->name);
    }
    if (ff != nullptr) {
        if (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || (ff->ne[0] < n_dims / 2 && !probe)) {
            return tsr_fail(why, "ROPE freq_factors '%s' is not an F32 vector of n_dims/2", ff->name);
        }
        if (!tsr_addr(env, probe, ff, "freq_factors", &th, why)) {
            return false;
        }
    }
    r->kind = opl::K_ROPE;
    r->n_args = opl::rope::NARGS;
    // TS = powf(freq_base, -2/n_dims) with the host's libm, as ggml-cpu's theta_scale (SW §7.2)
    const opl::rope_args w{ dh, ds, sh, ss, 0u, th, tsr_bits(powf(freq_base, -2.0f / (float) n_dims)), tsr_bits(attn_factor),
                            tsr_bits(freq_scale), hd, (uint32_t) n_dims, nh, T,
                            (mode == GGML_ROPE_TYPE_NEOX || imrope) ? opl::rope::MODE_NEOX : 0u };
    opl::put_args(w, r->args);
    r->pre.push_back({ opl::rope::POS, ph, opl::PRE_POS_BYTES * T });
    return true;
}

// GET_ROWS on f32 rows (llama.cpp's inp_out_ids): ids I32, a graph input.
static bool tsr_lower_get_rows(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * s = node->src[0];
    const ggml_tensor * ids = node->src[1];
    if (s == nullptr || ids == nullptr || s->ne[2] != 1 || s->ne[3] != 1 || ids->ne[1] != 1 || ids->ne[2] != 1 ||
        s->ne[0] != node->ne[0]) {
        return tsr_fail(why, "GET_ROWS: only 2D sources with one id vector");
    }
    if (tsr_is_leaf(s) && tsr_foreign_buffer(env, s)) {
        return tsr_fail(why, "GET_ROWS reads '%s', which is in another backend's memory", tsr_base(s)->name);
    }
    // The crop of the last layer picks the output rows of the inject view (SW-127): at more than one token the rows are hc words apart in the
    // product, so the record picks them from the inject lines of the hyper-connection area into the lines after them.
    const ggml_tensor * isc = nullptr;
    if (tsr_hc_product_view(s, true, &isc) && isc->ne[1] > 1 && node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1) {
        const uint64_t T = (uint64_t) isc->ne[1], n = (uint64_t) ids->ne[0];
        uint32_t ih = 0, ah = 0;
        if (!tsr_kind_in_image(env.kinds, opl::K_HC_MIX) || !tsr_kind_in_image(env.kinds, opl::K_HC_POST)) {
            return tsr_fail(why, "GET_ROWS of the inject rows: kinds HC_MIX and HC_POST are not both in the booted image (%s)", env.image.c_str());
        }
        if (n > T || !tsr_index_input(env, probe, ids, GGML_TYPE_I32, n, "ids", &ih, why)) {
            return n > T ? tsr_fail(why, "GET_ROWS of the inject rows: %llu rows of %llu tokens", (unsigned long long) n, (unsigned long long) T) : false;
        }
        if (!probe && (!env.hc_area || !env.hc_area((uint32_t) (2 * T), &ah))) {
            return tsr_fail(why, "GET_ROWS of the inject rows: no device area of the hyper-connection lines for %llu tokens", (unsigned long long) T);
        }
        r->kind = opl::K_GET_ROWS;
        r->n_args = opl::getrows::NARGS;
        const opl::get_rows_args w{ probe ? 0u : ah + (uint32_t) T, 1u, ah, 1u, 0u, (uint32_t) n, 1u };
        opl::put_args(w, r->args);
        r->pre.push_back({ opl::getrows::IDS, ih, (uint32_t) (opl::PRE_ID_BYTES * n) });
        r->aux = (uint32_t) T;
        return true;
    }
    tsr_rows D, S;
    if (!tsr_out_rows(env, probe, node, "result", &D, why) || !tsr_f32_rows(env, probe, s, "source", &S, why)) {
        return false;
    }
    uint32_t ih = 0;
    const uint64_t n = (uint64_t) ids->ne[0];
    if (!tsr_index_input(env, probe, ids, GGML_TYPE_I32, n, "ids", &ih, why)) {
        return false;
    }
    r->kind = opl::K_GET_ROWS;
    r->n_args = opl::getrows::NARGS;
    const opl::get_rows_args w{ D.h, D.stride, S.h, S.stride, 0u, (uint32_t) n, tsr_l16(D.elems) };
    opl::put_args(w, r->args);
    r->pre.push_back({ opl::getrows::IDS, ih, (uint32_t) (opl::PRE_ID_BYTES * n) });
    r->aux = S.rows;
    return true;
}

// The plane words of a KV view (build: the placed plane; probe: the shape, base 0).
struct tsr_plane_words {
    uint32_t which = 0, stream = 0, base = 0, geom = 0, handle = 0, E = 0, LG = 0;
};
static bool tsr_kv_words(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, tsr_plane_words * o,
                         std::string * why) {
    if (probe) {
        tsr_kv_shape s;
        if (!env.kv_probe || !env.kv_probe(t, &s)) {
            return tsr_fail(why, "%s '%s' is not a view of a KV-cache tensor in a Tesseract KV buffer", what, t->name);
        }
        if (s.n_stream != 1) {
            return tsr_fail(why, "%s '%s': %u KV streams (M7: one, SW §8 R10)", what, t->name, s.n_stream);
        }
        // as the build branch below: the view starts at the plane's cell 0 (llama.cpp's get_k / get_v /
        // cpy_k / cpy_v with one stream), so supports_op refuses what the builder cannot encode
        if (t->view_src != nullptr && t->view_offs != 0) {
            return tsr_fail(why, "%s '%s' starts at byte %zu of the cache, not at the plane's cell 0", what, t->name, t->view_offs);
        }
        o->which = s.which;
        o->E = s.E;
        o->LG = s.LG;
        o->geom = opl::geom_word(s.E / 64u, s.LG);
        return true;
    }
    tsr_kv_view v;
    if (!env.kv_view || !env.kv_view(t, &v) || v.plane == nullptr) {
        return tsr_fail(why, "%s '%s' is not a view of a placed KV-cache tensor", what, t->name);
    }
    if (v.cell0 != 0 || v.byte_in_row != 0) {
        return tsr_fail(why, "%s '%s' starts at cell %u byte %u, not at the plane's cell 0", what, t->name, v.cell0, v.byte_in_row);
    }
    if (v.t != nullptr && v.t->shape.n_stream != 1) {
        return tsr_fail(why, "%s '%s': %u KV streams (M7: one, SW §8 R10)", what, t->name, v.t->shape.n_stream);
    }
    o->which = v.plane->which;
    o->stream = v.plane->stream;
    o->base = v.plane->base_beat();
    o->geom = v.plane->geom_word();
    o->handle = v.plane->handle();
    o->E = v.plane->geom.E;
    o->LG = v.plane->geom.LG;
    return true;
}

// SET_ROWS into a KV cache (llama.cpp's cpy_k / cpy_v): QACT A32 + KVST per run of cells (SW §7.5).
static bool tsr_lower_set_rows(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    // ggml_set_rows(a, b, c): src[0] = b (the rows), src[1] = c (the indices), src[2] = a (the
    // destination; the node is a view of it), ggml.c's legacy order
    const ggml_tensor * s = node->src[0];
    const ggml_tensor * idx = node->src[1];
    const ggml_tensor * cache = node->src[2] != nullptr ? node->src[2] : node->view_src;
    if (cache == nullptr || s == nullptr || idx == nullptr) {
        return tsr_fail(why, "SET_ROWS without operands");
    }
    tsr_plane_words pw;
    if (!tsr_kv_words(env, probe, cache, "destination", &pw, why)) {
        return false;     // R1: a SET_ROWS that does not write a KV cache stays on the CPU
    }
    if (cache->type != GGML_TYPE_Q8_0 || (uint32_t) s->ne[0] != pw.E) {
        return tsr_fail(why, "SET_ROWS: rows of %lld values into a q8_0 cache of E = %u", (long long) s->ne[0], pw.E);
    }
    // the destination's rows are the plane's cells (E values each), as cpy_k / cpy_v view the cache
    if (cache->ne[0] != (int64_t) pw.E || cache->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, pw.E)) {
        return tsr_fail(why, "SET_ROWS: the destination's rows are not the cache's cells of E = %u values", pw.E);
    }
    tsr_rows S;
    if (!tsr_f32_rows(env, probe, s, "source", &S, why)) {
        return false;
    }
    uint32_t ih = 0;
    if (!tsr_index_input(env, probe, idx, GGML_TYPE_I64, S.rows, "cell indices", &ih, why)) {
        return false;
    }
    r->kind = opl::K_SET_ROWS_KV;
    r->n_args = opl::setrows::NARGS;
    // words 0 / 1 / 11 informational (the cache's handle, row stride 0, stream), 8-10 the plane (SW §7.2)
    const opl::set_rows_kv_args w{ pw.handle, 0u, S.h, S.stride, 0u, (uint32_t) S.rows, pw.E, pw.which, pw.base, pw.geom,
                                   0u, pw.stream };
    opl::put_args(w, r->args);
    r->pre.push_back({ opl::setrows::IDX, ih, (uint32_t) (opl::PRE_KVIDX_BYTES * S.rows) });
    r->kv_plane = pw.base;
    r->kv_idx_src = ih;
    r->kv_idx_n = (uint32_t) S.rows;
    return true;
}

// FLASH_ATTN_EXT with K / V in KV planes (AT §2.6; SW §7.2 0x19).
static bool tsr_lower_fa(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (q == nullptr || k == nullptr || v == nullptr) {
        return tsr_fail(why, "FLASH_ATTN_EXT without q / k / v");
    }
    if (node->src[4] != nullptr) {
        return tsr_fail(why, "FLASH_ATTN_EXT with attention sinks");
    }
    if (node->src[5] != nullptr || node->src[6] != nullptr || node->src[7] != nullptr) {
        // ggml_flash_attn_ext_rows (src[5], the cells of the K / V rows: llama.cpp's -kvu with one sequence) and
        // ggml_flash_attn_ext_set_bias (src[6], src[7], the DSA bias): the record reads K / V cells 0..n_kv - 1 and no bias
        return tsr_fail(why, "FLASH_ATTN_EXT with a kv_rows (src[5]) or bias (src[6], src[7]) operand");
    }
    const float scale = tsr_param_f32(node, 0), max_bias = tsr_param_f32(node, 1), softcap = tsr_param_f32(node, 2);
    // n_kv_max (op_params[4]) is a hint that bounds the finite entries of a mask row (qwen4exp's QSA selection); the dense masked
    // attention that ggml-cpu computes does not read it, and neither does the record (SW-119, AT-24)
    const int32_t prec = tsr_param_i32(node, 3);
    if (max_bias != 0.0f || softcap != 0.0f || (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32)) {
        return tsr_fail(why, "FLASH_ATTN_EXT with ALiBi, a softcap or a precision other than F32 (AT §2.6)");
    }
    const uint32_t D = (uint32_t) q->ne[0], T = (uint32_t) q->ne[1], n_head = (uint32_t) q->ne[2];
    const uint32_t n_kv = (uint32_t) k->ne[1], n_head_kv = (uint32_t) k->ne[2];
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 || node->type != GGML_TYPE_F32) {
        return tsr_fail(why, "FLASH_ATTN_EXT: q F32, K / V q8_0 only");
    }
    if ((D != 64 && D != 128 && D != 256 && D != 512) || k->ne[0] != (int64_t) D || v->ne[0] != (int64_t) D ||
        v->ne[1] != (int64_t) n_kv || v->ne[2] != (int64_t) n_head_kv || n_head_kv == 0 || n_head % n_head_kv != 0 ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) {
        return tsr_fail(why, "FLASH_ATTN_EXT shape: D = DK = DV in {64, 128, 256, 512}, n_head %% n_head_kv = 0, one stream");
    }
    // q: [D, T, n_head] (ggml's permute of [D, n_head, T]): heads D values apart (contiguous per token)
    if (q->nb[0] != 4 || (uint64_t) q->nb[2] != 4ull * D || (T > 1 && q->nb[1] % TSR_LINE_BYTES != 0)) {
        return tsr_fail(why, "FLASH_ATTN_EXT: q's heads are not contiguous per token or its token stride is not 64-byte");
    }
    // the result: [D, n_head, T], heads contiguous, tokens a multiple of 64 bytes apart
    if (node->nb[0] != 4 || (uint64_t) node->nb[1] != 4ull * D || (T > 1 && node->nb[2] % TSR_LINE_BYTES != 0) ||
        node->ne[0] != (int64_t) D || node->ne[1] != (int64_t) n_head || node->ne[2] != (int64_t) T) {
        return tsr_fail(why, "FLASH_ATTN_EXT: the result's layout");
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[0] != (int64_t) n_kv || mask->ne[1] != (int64_t) T ||
                            mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return tsr_fail(why, "FLASH_ATTN_EXT: the mask is not F16 [n_kv, n_tokens]");
    }
    tsr_plane_words kp, vp;
    if (!tsr_kv_words(env, probe, k, "K", &kp, why) || !tsr_kv_words(env, probe, v, "V", &vp, why)) {
        return false;
    }
    if (kp.which != TSR_KV_K || vp.which != TSR_KV_V || kp.E != n_head_kv * D || vp.E != kp.E || vp.LG != kp.LG) {
        return tsr_fail(why, "FLASH_ATTN_EXT: K / V are not the K and V planes of one layer with E = n_head_kv·D");
    }
    // K / V as get_k / get_v view the cache (then permuted to [D, n_kv, n_head_kv]): blocks contiguous,
    // cells E values apart, heads D values apart (the record has no stride words for them)
    const size_t cell_b = ggml_row_size(GGML_TYPE_Q8_0, kp.E), head_b = ggml_row_size(GGML_TYPE_Q8_0, D);
    for (const ggml_tensor * t : { k, v }) {
        if (t->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || (n_kv > 1 && t->nb[1] != cell_b) || (n_head_kv > 1 && t->nb[2] != head_b)) {
            return tsr_fail(why, "FLASH_ATTN_EXT: '%s' is not the cache's cells (%zu bytes apart) with heads %zu bytes apart",
                            t->name, cell_b, head_b);
        }
    }
    // The preload entries of this record alone, as in a list cut just before it: the MSUM of T rows and
    // FA_NEW's K indices (the SET_ROWS_KV of the same ubatch: T cells) must fit the 256-line area
    // together, each entry from a 64-byte boundary: T <= 680 (the MSUM alone would allow 1022). A
    // longer ubatch's FLASH_ATTN stays on the CPU (SW-43).
    const uint64_t pre_lines = (4ull * (opl::MSUM_HDR_WORDS + (uint64_t) opl::MSUM_ROW_WORDS * T) + opl::PRE_ALIGN - 1) / opl::PRE_ALIGN +
                               ((uint64_t) opl::PRE_KVIDX_BYTES * T + opl::PRE_ALIGN - 1) / opl::PRE_ALIGN;
    if (pre_lines > opl::PRE_MAX_LINES) {
        return tsr_fail(why, "FLASH_ATTN_EXT of %u tokens: its MSUM and new-cell indices need %llu preload lines (at most %u: "
                        "T <= 680)", T, (unsigned long long) pre_lines, opl::PRE_MAX_LINES);
    }
    uint32_t qh = 0, dh = 0;
    if (!tsr_addr(env, probe, q, "q", &qh, why) || !tsr_addr(env, probe, node, "result", &dh, why)) {
        return false;
    }
    tsr_msum_ref m;
    if (probe) {
        if (mask != nullptr && env.fa_mask_probe && !env.fa_mask_probe(node)) {
            return tsr_fail(why, "FLASH_ATTN_EXT: the mask '%s' cannot be summarized (AT §7.3)", mask->name);
        }
        m.valid = true;
        m.n_q = T;
        m.n_kv = n_kv;
        m.msum_handle = 0;
        m.mask_handle = opl::HANDLE_NONE;
    } else {
        if (env.fa_mask) {
            m = env.fa_mask(node);
        }
        if (!m.valid || m.n_q != T || m.n_kv != n_kv) {
            return tsr_fail(why, "FLASH_ATTN_EXT: no mask summary for '%s' (n_q %u, n_kv %u)", mask ? mask->name : "(none)", m.n_q,
                            m.n_kv);
        }
    }
    const uint32_t token_lines = n_head * D / 16;
    r->kind = opl::K_FLASH_ATTN;
    r->n_args = opl::fa::NARGS;
    const opl::flash_attn_args w{ dh, T > 1 ? (uint32_t) (node->nb[2] / TSR_LINE_BYTES) : token_lines, qh, D / 16,
                                  T > 1 ? (uint32_t) (q->nb[1] / TSR_LINE_BYTES) : token_lines, kp.handle, vp.handle, n_kv, D,
                                  n_head, n_head_kv, T, 0u, m.mask_handle, tsr_bits(scale), 0u, kp.base, vp.base, kp.geom, D,
                                  n_head / n_head_kv, 0u };
    opl::put_args(w, r->args);
    r->pre.push_back({ opl::fa::MSUM, m.msum_handle, opl::msum_bytes(T) });
    r->kv_plane = kp.base;
    r->mask = m;
    return true;
}

// CPY (f32 -> f32, into src1) and CONT (f32, a new contiguous tensor): whole rows. A copy whose two sides
// have different row lengths but the same number of values is regrouped into the source's rows when the
// destination is one dense run (a CONT of a head-strided view, the Gated DeltaNet state into its cache
// cell): the rows are then the source's ne0 values, which are whole lines. A copy that neither rule takes
// is tried with dense rows (SW-114: tsr_lower_cpy_dense).
static bool tsr_lower_cpy_rules(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * s, tsr_rec * r,
                                std::string * why) {
    tsr_rows D, S;
    if (s->ne[0] == node->ne[0] && ggml_nrows(s) == ggml_nrows(node)) {
        if (!tsr_out_rows(env, probe, node, "destination", &D, why) || !tsr_f32_rows(env, probe, s, "source", &S, why)) {
            return false;
        }
        r->kind = opl::K_CPY;
        r->n_args = opl::cpy::NARGS;
        const opl::cpy_args w{ D.h, D.stride, S.h, S.stride, tsr_l16(D.elems), (uint32_t) D.rows };
        opl::put_args(w, r->args);
        return true;
    }
    if (!ggml_is_contiguous(node) || (s->ne[0] * 4) % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "%s: different row lengths need a dense destination and a source whose rows are whole lines",
                        ggml_op_name(node->op));
    }
    if (!tsr_f32_rows(env, probe, s, "source", &S, why)) {
        return false;
    }
    const uint32_t rl = (uint32_t) (s->ne[0] * 4 / TSR_LINE_BYTES);
    if (node->view_src != nullptr && (ggml_nelements(node) * 4) % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "%s: the destination view ends inside a line", ggml_op_name(node->op));
    }
    uint32_t dh = 0;
    if (!tsr_addr(env, probe, node, "destination", &dh, why)) {
        return false;
    }
    r->kind = opl::K_CPY;
    r->n_args = opl::cpy::NARGS;
    const opl::cpy_args w{ dh, rl, S.h, S.stride, rl, (uint32_t) S.rows };
    opl::put_args(w, r->args);
    return true;
}

// SW-114: the rows of a tensor after joining the first `joined` dimensions that follow each other (each joined dimension d has
// nb[d] = the elements so far times 4, a dimension of one element is skipped): the elements of one row, the rows (the rest of the
// dimensions must be equally spaced rows), and the bytes between rows (0 for one row).
struct tsr_dense {
    uint64_t row_elems = 0, rows = 0, stride = 0;
};
static bool tsr_dense_rows(const int64_t * ne, const size_t * nb, int joined, tsr_dense * o) {
    if (nb[0] != 4) {
        return false;
    }
    uint64_t elems = (uint64_t) ne[0];
    int d = 1;
    for (; d < joined; ++d) {
        if (ne[d] == 1) {
            continue;
        }
        if ((uint64_t) nb[d] != elems * 4ull) {
            return false;
        }
        elems *= (uint64_t) ne[d];
    }
    uint64_t rows = 1, st = 0, next = 0;
    for (; d < GGML_MAX_DIMS; ++d) {
        if (ne[d] == 1) {
            continue;
        }
        if (st == 0) {
            st = nb[d];
        } else if ((uint64_t) nb[d] != next) {
            return false;
        }
        rows *= (uint64_t) ne[d];
        next = (uint64_t) nb[d] * (uint64_t) ne[d];
    }
    o->row_elems = elems;
    o->rows = rows;
    o->stride = rows > 1 ? st : 0;
    return true;
}

// The same rows on both sides with the strides of each side of its own, whole lines, the longest rows first.
static bool tsr_dense_pair(const int64_t * ne, const size_t * nbd, const size_t * nbs, int max_joined, tsr_dense * D, tsr_dense * S) {
    for (int j = max_joined; j >= 1; --j) {
        if (!tsr_dense_rows(ne, nbd, j, D) || !tsr_dense_rows(ne, nbs, j, S) || D->row_elems != S->row_elems || D->rows != S->rows) {
            continue;
        }
        bool ok = D->row_elems != 0 && (D->row_elems * 4) % TSR_LINE_BYTES == 0 && D->row_elems * 4 / TSR_LINE_BYTES <= UINT32_MAX &&
                  D->rows <= UINT32_MAX;
        for (const tsr_dense * x : { D, S }) {
            ok = ok && (x->rows <= 1 || (x->stride % TSR_LINE_BYTES == 0 && x->stride >= x->row_elems * 4 &&
                                         x->stride / TSR_LINE_BYTES <= UINT32_MAX));
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

// A CPY of two views of the same shape whose rows (tsr_dense_rows) are whole lines, with the strides of each side of its own:
// Gated DeltaNet's pending rows (v: the token rows of a convolution output into the cells' dense rows; g and beta: the n tokens'
// gates as one row), the conv window (a window of the CONCAT into the cells of several sequences). When no length of row fits both
// sides, dimensions 2 and 3 are copied one slice at a time (a record each, at most 16).
static bool tsr_lower_cpy_dense(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * s, tsr_rec * r,
                                std::string * why) {
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (s->ne[d] != node->ne[d]) {
            return tsr_fail(why, "%s: the two sides differ in shape", ggml_op_name(node->op));
        }
    }
    const uint64_t slices = (uint64_t) node->ne[2] * (uint64_t) node->ne[3];
    tsr_dense D, S;
    bool whole = tsr_dense_pair(node->ne, node->nb, s->nb, GGML_MAX_DIMS, &D, &S);
    if (!whole) {
        const int64_t ne2[GGML_MAX_DIMS] = { node->ne[0], node->ne[1], 1, 1 };
        if (slices > 16) {
            return tsr_fail(why, "%s: %llu slices, at most 16", ggml_op_name(node->op), (unsigned long long) slices);
        }
        if (!tsr_dense_pair(ne2, node->nb, s->nb, 2, &D, &S)) {
            return tsr_fail(why, "%s: no length of row that is whole lines fits both sides", ggml_op_name(node->op));
        }
    }
    if (node->view_src != nullptr && tsr_foreign_buffer(env, node)) {
        return tsr_fail(why, "%s writes '%s', which is in another backend's memory", ggml_op_name(node->op), tsr_base(node)->name);
    }
    uint32_t dh = 0, sh = 0;
    if (!tsr_addr(env, probe, node, "destination", &dh, why) || !tsr_addr(env, probe, s, "source", &sh, why)) {
        return false;
    }
    const uint32_t rl = (uint32_t) (D.row_elems * 4 / TSR_LINE_BYTES);
    const uint32_t dst_stride = D.rows > 1 ? (uint32_t) (D.stride / TSR_LINE_BYTES) : rl;
    const uint32_t src_stride = S.rows > 1 ? (uint32_t) (S.stride / TSR_LINE_BYTES) : rl;
    const uint64_t n_rec = whole ? 1 : slices;
    for (uint64_t q = 0; q < n_rec; ++q) {
        const uint64_t i2 = whole ? 0 : q % (uint64_t) node->ne[2], i3 = whole ? 0 : q / (uint64_t) node->ne[2];
        const uint64_t doff = i2 * node->nb[2] + i3 * node->nb[3], soff = i2 * s->nb[2] + i3 * s->nb[3];
        if (doff % TSR_LINE_BYTES != 0 || soff % TSR_LINE_BYTES != 0) {
            return tsr_fail(why, "%s: a slice does not start on a line", ggml_op_name(node->op));
        }
        tsr_rec c;
        c.kind = opl::K_CPY;
        c.n_args = opl::cpy::NARGS;
        const opl::cpy_args w{ dh + (uint32_t) (doff / TSR_LINE_BYTES), dst_stride, sh + (uint32_t) (soff / TSR_LINE_BYTES), src_stride, rl,
                               (uint32_t) D.rows };
        opl::put_args(w, c.args);
        if (q == 0) {
            *r = c;
        } else if (!probe) {
            r->more.push_back(c);
        }
        if (!probe && !tsr_plan_ok(env, c, why)) {
            return false;
        }
    }
    return true;
}

static bool tsr_lower_cpy(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * s = node->src[0];
    if (s == nullptr || s->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 || ggml_nelements(s) != ggml_nelements(node)) {
        return tsr_fail(why, "%s: F32 -> F32 with the same number of values only", ggml_op_name(node->op));
    }
    if (node->view_src != nullptr && tsr_foreign_buffer(env, node)) {
        return tsr_fail(why, "%s writes '%s', which is in another backend's memory", ggml_op_name(node->op), tsr_base(node)->name);
    }
    std::string first;
    if (tsr_lower_cpy_rules(env, probe, node, s, r, &first)) {
        return true;
    }
    std::string second;
    *r = tsr_rec();
    if (tsr_lower_cpy_dense(env, probe, node, s, r, &second)) {
        return true;
    }
    *r = tsr_rec();
    return tsr_fail(why, "%s", first.c_str());
}

// REPEAT [n, 1, T] -> [n, hc, T] (SW-118): qwen4exp's hyper-connection combines, the first residual of a layer stack (hc_init), the PLE
// value broadcast and the MTP head's e_norm. Row (s, t) of the result is row t of the source: hc CPY records, record s writing stream s
// of every token (destination rows hc lines-runs apart). The MoE chain's REPEAT of a per-expert scale has ne[0] = 1: it is the
// other shape (tsr_moe_probe takes it first).
static bool tsr_lower_repeat(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * s = node->src[0];
    if (s == nullptr || s->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
        return tsr_fail(why, "REPEAT: F32 only");
    }
    if (s->ne[0] != node->ne[0] || s->ne[1] != 1 || node->ne[1] < 2 || node->ne[1] > 16 || s->ne[2] != node->ne[2] || s->ne[3] != 1 ||
        node->ne[3] != 1 || (node->ne[0] * 4) % TSR_LINE_BYTES != 0 || node->ne[0] < 16) {
        return tsr_fail(why, "REPEAT: only [n, 1, T] -> [n, hc, T], hc in 2 .. 16, n a multiple of 16 (the combines of a hyper-connection model)");
    }
    if (node->view_src != nullptr || !ggml_is_contiguous(node)) {
        return tsr_fail(why, "REPEAT: the result must be a tensor of its own");
    }
    tsr_rows S;
    uint32_t dh = 0;
    if (!tsr_f32_rows(env, probe, s, "source", &S, why) || !tsr_addr(env, probe, node, "result", &dh, why)) {
        return false;
    }
    const uint32_t hc = (uint32_t) node->ne[1], T = (uint32_t) node->ne[2], L = tsr_l16((uint64_t) node->ne[0]);
    if (S.rows != T || (T > 1 && S.stride < L)) {
        return tsr_fail(why, "REPEAT: the source rows are not one run of %u token rows", T);
    }
    for (uint32_t q = 0; q < hc; ++q) {
        tsr_rec c;
        c.kind = opl::K_CPY;
        c.n_args = opl::cpy::NARGS;
        const opl::cpy_args w{ dh + q * L, hc * L, S.h, S.stride, L, T };
        opl::put_args(w, c.args);
        if (q == 0) {
            *r = c;
        } else if (!probe) {
            r->more.push_back(c);
        }
        if (!probe && !tsr_plan_ok(env, c, why)) {
            return false;
        }
    }
    return true;
}

// FILL (ggml_fill, ggml_fill_inplace): every element of a contiguous F32 tensor becomes the f32 in op_params[0]. llama.cpp's
// build_rs clears the recurrent-state cell of a new sequence with an in-place FILL of a view of the cache. The record is a raw
// store (FILL, SW-109): it reads nothing, so a cell that holds NaN or garbage ends as the value, which a SCALE by 0 would not
// give. The destination is the tensor itself (a view of a Tesseract buffer, or a tensor of its own); the source operand of
// ggml_fill gives the shape only and is not read. A view must start and end on a line: the stores write whole lines, and the
// bytes beside a view belong to the tensor it views. A destination larger than a ring block is written as rows of at most
// 4,096 lines (the half budget bounds them) and a record for the rest.
static bool tsr_lower_fill(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    // F16 with the value 0 is words of zeros (qwen4exp's `keep` of the top-k mask: the CPU's selection reads it when the device does not take the layer)
    const bool zero16 = node->type == GGML_TYPE_F16 && tsr_bits(tsr_param_f32(node, 0)) == 0u && ggml_nbytes(node) % 4 == 0;
    if (node->type != GGML_TYPE_F32 && !zero16) {
        return tsr_fail(why, "FILL: F32, or F16 of zeros (this one is %s)", ggml_type_name(node->type));
    }
    if (!ggml_is_contiguous(node) || ggml_nelements(node) <= 0) {
        return tsr_fail(why, "FILL '%s' is not a non-empty contiguous tensor", node->name);
    }
    if (node->view_src != nullptr && tsr_foreign_buffer(env, node)) {
        return tsr_fail(why, "FILL writes '%s', which is in another backend's memory", tsr_base(node)->name);
    }
    const uint64_t n = zero16 ? (uint64_t) ggml_nbytes(node) / 4u : (uint64_t) ggml_nelements(node);
    if (node->view_src != nullptr && (n * 4) % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "FILL: the destination view '%s' ends inside a line: the device's whole-line stores would overwrite the "
                        "viewed tensor's bytes after it", node->name);
    }
    uint32_t dh = 0;
    if (!tsr_addr(env, probe, node, "destination", &dh, why)) {
        return false;
    }
    const uint32_t value = tsr_bits(tsr_param_f32(node, 0));
    const uint64_t lines = (n + 15u) / 16u;
    const uint64_t row_lines = std::max<uint64_t>(1, std::min<uint64_t>(4096, env.pl.budget / 2));
    r->kind = opl::K_FILL;
    r->n_args = opl::fill::NARGS;
    if (lines <= row_lines) {
        const opl::fill_args w{ dh, tsr_l16(n), (uint32_t) n, 1u, value };
        opl::put_args(w, r->args);
        return true;
    }
    const uint64_t row_elems = row_lines * 16u, full = n / row_elems, rest = n - full * row_elems;
    if (full > UINT32_MAX || (uint64_t) (dh & 0x0FFFFFFFu) + lines > 0x0FFFFFFFull) {
        return tsr_fail(why, "FILL '%s': too many rows", node->name);
    }
    const opl::fill_args w{ dh, (uint32_t) row_lines, (uint32_t) row_elems, (uint32_t) full, value };
    opl::put_args(w, r->args);
    if (rest != 0 && !probe) {
        tsr_rec q;
        q.kind = opl::K_FILL;
        q.n_args = opl::fill::NARGS;
        const opl::fill_args w2{ dh + (uint32_t) (full * row_lines), tsr_l16(rest), (uint32_t) rest, 1u, value };
        opl::put_args(w2, q.args);
        r->more.push_back(q);
    }
    return true;
}

// CONCAT of two F32 matrices along the row (dim 0): the MTP head's concat(e_norm, h_norm) in front of eh_proj (SW-83). Every row
// of the result is a row of the first operand followed by the row of the second, so two CPY records do it: the first operand's
// rows into the result's rows at line 0, the second's after them. Rows are whole lines (ne0 a multiple of 16) so the stores
// leave the neighbors alone. (The CONCAT of the conv state is another shape: tsr_conv_concat_ok.)
// CONCAT along dim 1 of two F32 matrices of one slice (ne2 = ne3 = 1; SW-113: the replay conv window [C, n_conv] and the tokens
// [C, T]): the result's rows are the first operand's rows and then the second's, so two CPY records do it. The rows are whole
// lines (ne0 a multiple of 16).
static bool tsr_lower_concat_rows(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const ggml_tensor * a = node->src[0], * b = node->src[1];
    if (a == nullptr || b == nullptr || node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return tsr_fail(why, "CONCAT: F32 only");
    }
    if (a->ne[0] % 16 != 0 || a->ne[0] <= 0 || b->ne[0] != a->ne[0] || node->ne[0] != a->ne[0] || a->ne[2] != 1 || a->ne[3] != 1 ||
        b->ne[2] != 1 || b->ne[3] != 1 || node->ne[2] != 1 || node->ne[3] != 1 || node->ne[1] != a->ne[1] + b->ne[1] ||
        a->ne[1] <= 0 || b->ne[1] <= 0) {
        return tsr_fail(why, "CONCAT along dim 1: one slice of rows that are whole lines (ne0 %lld, a multiple of 16) wanted",
                        (long long) a->ne[0]);
    }
    tsr_rows D, A, B;
    if (!tsr_out_rows(env, probe, node, "result", &D, why) || !tsr_f32_rows(env, probe, a, "first operand", &A, why) ||
        !tsr_f32_rows(env, probe, b, "second operand", &B, why)) {
        return false;
    }
    if (D.rows != (uint64_t) node->ne[1] || A.rows != (uint64_t) a->ne[1] || B.rows != (uint64_t) b->ne[1]) {
        return tsr_fail(why, "CONCAT along dim 1: the operands' rows do not match the result's");
    }
    const uint32_t la = tsr_l16(A.elems), dstride = D.rows > 1 ? D.stride : la;
    r->kind = opl::K_CPY;
    r->n_args = opl::cpy::NARGS;
    const opl::cpy_args w0{ D.h, dstride, A.h, A.rows > 1 ? A.stride : la, la, (uint32_t) A.rows };
    opl::put_args(w0, r->args);
    if (!probe && !tsr_plan_ok(env, *r, why)) {
        return false;
    }
    tsr_rec s;
    s.kind = opl::K_CPY;
    s.n_args = opl::cpy::NARGS;
    const opl::cpy_args w1{ D.h + (uint32_t) (A.rows * dstride), dstride, B.h, B.rows > 1 ? B.stride : la, la, (uint32_t) B.rows };
    opl::put_args(w1, s.args);
    if (!probe && !tsr_plan_ok(env, s, why)) {
        return false;
    }
    r->more.push_back(s);
    return true;
}

static bool tsr_lower_concat(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    if (tsr_param_i32(node, 0) == 1) {
        return tsr_lower_concat_rows(env, probe, node, r, why);
    }
    const ggml_tensor * a = node->src[0], * b = node->src[1];
    if (a == nullptr || b == nullptr || node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        tsr_param_i32(node, 0) != 0) {
        return tsr_fail(why, "CONCAT: F32 along dim 0 only");
    }
    if (a->ne[0] % 16 != 0 || b->ne[0] % 16 != 0 || a->ne[0] <= 0 || b->ne[0] <= 0) {
        return tsr_fail(why, "CONCAT: the rows are not whole lines (ne0 %lld and %lld, a multiple of 16 wanted)", (long long) a->ne[0],
                        (long long) b->ne[0]);
    }
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d] || node->ne[d] != a->ne[d]) {
            return tsr_fail(why, "CONCAT: the operands' rows do not match");
        }
    }
    tsr_rows D, A, B;
    if (!tsr_out_rows(env, probe, node, "result", &D, why) || !tsr_f32_rows(env, probe, a, "first operand", &A, why) ||
        !tsr_f32_rows(env, probe, b, "second operand", &B, why)) {
        return false;
    }
    if (A.rows != D.rows || B.rows != D.rows) {
        return tsr_fail(why, "CONCAT: the operands have another number of rows than the result");
    }
    const uint32_t la = tsr_l16(A.elems), lb = tsr_l16(B.elems);
    r->kind = opl::K_CPY;
    r->n_args = opl::cpy::NARGS;
    const opl::cpy_args w0{ D.h, D.stride, A.h, A.stride, la, (uint32_t) D.rows };
    opl::put_args(w0, r->args);
    tsr_rec s;
    s.kind = opl::K_CPY;
    s.n_args = opl::cpy::NARGS;
    const opl::cpy_args w1{ D.h + la, D.stride, B.h, B.stride, lb, (uint32_t) D.rows };
    opl::put_args(w1, s.args);
    if (!tsr_plan_ok(env, s, why)) {
        return false;
    }
    r->more.push_back(s);
    return true;
}

// A contiguous F32 tensor as one row of all its elements: the element-wise kinds (UNARY, SOFTPLUS) are
// indifferent to the shape, so a [1, H, T] gate tensor is one row of H·T values (its rows of one
// element would break the 64-byte row rule). out: the result (a view must end on a line, as tsr_out_rows).
static bool tsr_flat_rows(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, bool out,
                          tsr_rows * o, std::string * why) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) <= 0) {
        return tsr_fail(why, "%s '%s' is not a non-empty contiguous F32 tensor", what, t->name);
    }
    o->rows = 1;
    o->elems = (uint64_t) ggml_nelements(t);
    o->stride = tsr_l16(o->elems);
    if (out && t->view_src != nullptr && (o->elems * 4) % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "%s '%s' is a view whose row ends inside a line", what, t->name);
    }
    return tsr_addr(env, probe, t, what, &o->h, why);
}

// The source and result rows of an element-wise node: rows of ne0 when they satisfy the 64-byte row
// rule, else one flat row (contiguous tensors).
static bool tsr_ew_operands(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * s, tsr_rows * D,
                            tsr_rows * S, std::string * why) {
    std::string w1;
    if (tsr_out_rows(env, probe, node, "result", D, &w1) && tsr_f32_rows(env, probe, s, "source", S, &w1)) {
        return true;
    }
    if (tsr_flat_rows(env, probe, node, "result", true, D, nullptr) && tsr_flat_rows(env, probe, s, "source", false, S, nullptr)) {
        return true;
    }
    // Rows of several leading dimensions joined, each side with its own row stride: Gated DeltaNet's [1, H, T] beta view of the merged
    // beta / alpha product (rows of H values, tokens one product row apart) and its [d, H, T] z view of the merged projection (rows of
    // H d values). The rows are as long as the dimensions that follow each other on both sides allow, shortest first.
    if (node->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32) {
        for (int j = 2; j <= GGML_MAX_DIMS; ++j) {
            tsr_dense dd, ds;
            if (!tsr_dense_rows(node->ne, node->nb, j, &dd) || !tsr_dense_rows(s->ne, s->nb, j, &ds) || dd.row_elems != ds.row_elems ||
                dd.rows != ds.rows || dd.row_elems == 0 || dd.rows == 0 || dd.rows > UINT32_MAX) {
                continue;
            }
            bool ok = true;
            for (const tsr_dense * x : { &dd, &ds }) {
                ok = ok && (x->rows <= 1 || (x->stride % TSR_LINE_BYTES == 0 && x->stride >= x->row_elems * 4 && x->stride / TSR_LINE_BYTES <= UINT32_MAX));
            }
            if (!ok || (node->view_src != nullptr && (dd.row_elems * 4) % TSR_LINE_BYTES != 0)) {
                continue;
            }
            const uint32_t rl = tsr_l16(dd.row_elems);
            D->rows = S->rows = dd.rows;
            D->elems = S->elems = dd.row_elems;
            D->stride = dd.rows > 1 ? (uint32_t) (dd.stride / TSR_LINE_BYTES) : rl;
            S->stride = ds.rows > 1 ? (uint32_t) (ds.stride / TSR_LINE_BYTES) : rl;
            if (tsr_addr(env, probe, node, "result", &D->h, nullptr) && tsr_addr(env, probe, s, "source", &S->h, nullptr)) {
                return true;
            }
        }
    }
    return tsr_fail(why, "%s", w1.c_str());
}

static bool tsr_lower_unary(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * r, std::string * why) {
    const enum ggml_unary_op op = ggml_get_unary_op(node);
    uint32_t func = 0;
    bool softplus = false;
    if (op == GGML_UNARY_OP_TANH) {
        func = opl::unary::TANH;
    } else if (op == GGML_UNARY_OP_GELU) {
        func = opl::unary::GELU16;    // llama.cpp's GELU: ggml-cpu's fp16 table form (SW-31)
    } else if (op == GGML_UNARY_OP_SILU) {
        func = opl::unary::SILU;
    } else if (op == GGML_UNARY_OP_SIGMOID) {
        func = opl::unary::SIGMOID;
    } else if (op == GGML_UNARY_OP_SOFTPLUS) {
        softplus = true;              // composed from VU functions (SW §7.10, SW-69)
    } else {
        return tsr_fail(why, "UNARY %s is not on the device (TANH, GELU, SILU, SIGMOID, SOFTPLUS)", ggml_unary_op_name(op));
    }
    const ggml_tensor * s = node->src[0];
    if (s == nullptr || !ggml_are_same_shape(s, node)) {
        return tsr_fail(why, "UNARY: source and result differ in shape");
    }
    tsr_rows D, S;
    if (!tsr_ew_operands(env, probe, node, s, &D, &S, why)) {
        return false;
    }
    if (softplus) {
        r->kind = opl::K_SOFTPLUS;
        r->n_args = opl::softplus::NARGS;
        const uint32_t w[opl::softplus::NARGS] = { D.h, D.stride, S.h, S.stride, (uint32_t) D.elems, (uint32_t) D.rows };
        memcpy(r->args, w, sizeof(w));
        return true;
    }
    r->kind = opl::K_UNARY;
    r->n_args = opl::unary::NARGS;
    const opl::unary_args w{ D.h, D.stride, S.h, S.stride, (uint32_t) D.elems, (uint32_t) D.rows, func };
    opl::put_args(w, r->args);
    return true;
}


// ---------------------------------------------------------------------------------------------
// MoE (SW-60 to SW-65; docs/spec.md §13): MUL_MAT_ID, the routing group and the scale group (tsr-build.h)
// ---------------------------------------------------------------------------------------------

static bool tsr_param_inf(const ggml_tensor * t, int i) {
    const float f = tsr_param_f32(t, i);
    return std::isinf(f) && f > 0.0f;
}

// SOFT_MAX of the routing group: probabilities over the experts, plain (no mask, scale 1, no bias or sinks).
static bool tsr_moe_softmax_ok(const tsr_build_env & env, const ggml_tensor * sm, std::string * why) {
    if (!tsr_kind_in_image(env.kinds, opl::K_MOE_ROUTE)) {
        return tsr_fail(why, "kind MOE_ROUTE is not in the booted image (%s)", env.image.c_str());
    }
    const ggml_tensor * x = sm->src[0];
    if (x == nullptr || sm->src[1] != nullptr || sm->src[2] != nullptr || sm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        tsr_param_f32(sm, 0) != 1.0f || tsr_param_f32(sm, 1) != 0.0f) {
        return tsr_fail(why, "SOFT_MAX is not the plain softmax of a router (a mask, scale, bias or sinks)");
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != 4 || (uint64_t) x->nb[1] != 4 * (uint64_t) x->ne[0] ||
        x->ne[0] < 16 || x->ne[0] > opl::moer::MAX_EXPERTS || (x->ne[0] * 4) % TSR_LINE_BYTES != 0 || x->ne[1] < 1) {
        return tsr_fail(why, "SOFT_MAX: the router logits are not F32 [n_expert, T] rows with n_expert a multiple of 16, at most %u",
                        opl::moer::MAX_EXPERTS);
    }
    if (x->ne[1] > opl::moer::TILE_TOKENS && !tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "SOFT_MAX of %lld tokens: its outputs go through the CPY kind (SW-76), which the booted image (%s) lacks",
                        (long long) x->ne[1], env.image.c_str());
    }
    return true;
}

static bool tsr_is_moe_probs(const tsr_build_env & env, const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_SOFT_MAX && tsr_moe_softmax_ok(env, t, nullptr);
}
// The GET_ROWS of the routing group: probs [1, n, T] reshaped, rows picked by the top-k view.
static bool tsr_is_moe_weights(const tsr_build_env & env, const ggml_tensor * g) {
    return g != nullptr && g->op == GGML_OP_GET_ROWS && g->src[0] != nullptr && g->src[0]->op == GGML_OP_RESHAPE &&
           tsr_is_moe_probs(env, g->src[0]->src[0]) && g->src[1] != nullptr && g->src[1]->type == GGML_TYPE_I32 &&
           g->ne[0] == 1 && g->ne[1] == g->src[1]->ne[0] && g->ne[2] == g->src[1]->ne[1];
}

// A node of either MoE chain that the device accepts if the whole group is present (the fusion pass takes it).
// *handled: the node belongs to a chain (then the answer is final).
static bool tsr_moe_probe(const tsr_build_env & env, const ggml_tensor * node, bool * handled, std::string * why) {
    *handled = true;
    switch (node->op) {
        case GGML_OP_SOFT_MAX:
            return tsr_moe_softmax_ok(env, node, why);
        case GGML_OP_ARGSORT:
            if (!tsr_is_moe_probs(env, node->src[0]) || tsr_param_i32(node, 0) != GGML_SORT_ORDER_DESC || node->type != GGML_TYPE_I32) {
                *handled = tsr_is_moe_probs(env, node->src[0]);
                return tsr_fail(why, "ARGSORT is not the descending sort of the router probabilities");
            }
            return true;
        case GGML_OP_GET_ROWS:
            if (tsr_is_moe_weights(env, node)) {
                return true;
            }
            if (node->src[0] != nullptr && node->src[0]->op == GGML_OP_REPEAT) {      // the scale chain
                const ggml_tensor * rp = node->src[0];
                const ggml_tensor * ids = node->src[1];
                bool ok = tsr_kind_in_image(env.kinds, opl::K_MUL_MAT_ID) && tsr_kind_in_image(env.kinds, opl::K_CPY) &&
                          tsr_kind_in_image(env.kinds, opl::K_MUL) && ids != nullptr && ids->type == GGML_TYPE_I32 &&
                          ids->ne[2] == 1 && node->type == GGML_TYPE_F32 && node->ne[0] == 1 && node->ne[1] == ids->ne[0] &&
                          node->ne[2] == ids->ne[1] && rp->ne[0] == 1 && rp->ne[2] == ids->ne[1];
                return ok ? true : tsr_fail(why, "GET_ROWS of a REPEAT is not the per-expert scale gather of a MoE layer (or its kinds are off)");
            }
            *handled = false;
            return false;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_DIV: {
            const ggml_tensor * a = node->src[0];
            // SUM_ROWS(RESHAPE(weights)), CLAMP(SUM_ROWS), DIV(RESHAPE(weights), CLAMP)
            const ggml_tensor * g = a;
            if (node->op == GGML_OP_CLAMP) {
                g = a != nullptr && a->op == GGML_OP_SUM_ROWS ? a->src[0] : nullptr;
            }
            const bool ok = g != nullptr && g->op == GGML_OP_RESHAPE && tsr_is_moe_weights(env, g->src[0]);
            if (!ok) {
                *handled = false;
                return false;
            }
            if (node->op == GGML_OP_CLAMP && (!tsr_param_inf(node, 1) || !(tsr_param_f32(node, 0) > 0.0f))) {
                return tsr_fail(why, "CLAMP of the MoE weight sum has an unexpected range");
            }
            if (node->op == GGML_OP_DIV && !(node->src[1] != nullptr && node->src[1]->op == GGML_OP_CLAMP)) {
                *handled = false;
                return false;
            }
            return true;
        }
        case GGML_OP_REPEAT: {
            const ggml_tensor * t = node->src[0];
            const bool ok = t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] != nullptr && t->src[0]->op == GGML_OP_NONE &&
                            t->src[0]->type == GGML_TYPE_F32 && t->src[0]->ne[1] == 1 && t->ne[0] == 1 &&
                            t->ne[1] == t->src[0]->ne[0] && node->type == GGML_TYPE_F32 && node->ne[0] == 1 &&
                            node->ne[1] == t->ne[1] && node->ne[3] == 1 &&
                            tsr_kind_in_image(env.kinds, opl::K_MUL_MAT_ID) && tsr_kind_in_image(env.kinds, opl::K_CPY) &&
                            tsr_kind_in_image(env.kinds, opl::K_MUL);
            if (!ok) {
                *handled = false;
                return false;
            }
            return true;
        }
        default:
            *handled = false;
            return false;
    }
}

bool tsr_lower_mul_mat_id(const tsr_build_env & env, bool probe, const ggml_tensor * node, const tsr_moe_scale * sc,
                          const tsr_moe_w * w, tsr_rec * r, std::string * why, const tsr_moe_fold * fold, const ggml_cgraph * cg) {
    namespace m = opl::mmid;
    *r = tsr_rec();
    const ggml_tensor * W = node->src[0];
    const ggml_tensor * X = node->src[1];
    const ggml_tensor * IDS = node->src[2];
    if (W == nullptr || X == nullptr || IDS == nullptr) {
        return tsr_fail(why, "MUL_MAT_ID: a missing source");
    }
    if (node->src[4] != nullptr) {
        return tsr_fail(why, "MUL_MAT_ID with a scale for x (ggml_mul_mat_id_ext, src[4])");
    }
    if (const int32_t p1 = tsr_param_i32(node, 3); p1 > 0 && p1 < GGML_PREC_Q8) {
        // ggml_prec_set_src(node, prec, 1): the device quantizes x to 8 bits, so a request for more is not met
        return tsr_fail(why, "MUL_MAT_ID: src1 precision above Q8 requested (ggml_prec_set_src)");
    }
    const ggml_tensor * SC = node->src[3];
    if (SC != nullptr && sc != nullptr) {
        return tsr_fail(why, "MUL_MAT_ID with a weight scale operand (src[3]) and a scale chain after it");
    }
    if (!tsr_kind_in_image(env.kinds, opl::K_MUL_MAT_ID)) {
        return tsr_fail(why, "kind MUL_MAT_ID is not in the booted image (%s)", env.image.c_str());
    }
    if (node->type != GGML_TYPE_F32 || X->type != GGML_TYPE_F32 || IDS->type != GGML_TYPE_I32 || !tsr_type_loadable(W->type)) {
        return tsr_fail(why, "MUL_MAT_ID: the weights are %s, x %s, ids %s (a loadable weight, F32 x, I32 ids)", ggml_type_name(W->type),
                        ggml_type_name(X->type), ggml_type_name(IDS->type));
    }
    const int64_t K = W->ne[0], N = W->ne[1], NE = W->ne[2], NU = IDS->ne[0], T = IDS->ne[1];
    if (W->ne[3] != 1 || IDS->ne[2] != 1 || IDS->ne[3] != 1 || X->ne[0] != K || (X->ne[1] != 1 && X->ne[1] != NU) || X->ne[2] != T ||
        X->ne[3] != 1 || node->ne[0] != N || node->ne[1] != NU || node->ne[2] != T || node->ne[3] != 1) {
        return tsr_fail(why, "MUL_MAT_ID: shapes (weights %lld x %lld x %lld, x %lld x %lld x %lld, ids %lld x %lld) do not fit",
                        (long long) K, (long long) N, (long long) NE, (long long) X->ne[0], (long long) X->ne[1], (long long) X->ne[2],
                        (long long) NU, (long long) T);
    }
    if (NE < 1 || NE > opl::mmid::MAX_EXPERTS || NU < 1 || NU > opl::mmid::MAX_USED || T < 1 || T > INT32_MAX || N < 1 ||
        N > INT32_MAX || K < 1 || K > INT32_MAX) {
        return tsr_fail(why, "MUL_MAT_ID: %lld experts / %lld used / %lld tokens are beyond the kind's limits", (long long) NE,
                        (long long) NU, (long long) T);
    }
    if (probe && env.moe_w_probe && !env.moe_w_probe(W)) {
        return tsr_fail(why, "MUL_MAT_ID: the weights '%s' are not in a buffer the device can read", W->name);
    }
    // x rows: contiguous, whole lines; a token's slots (ne11 = n_used) a multiple of 64 bytes apart
    if (X->nb[0] != 4 || (K * 4) % TSR_LINE_BYTES != 0 || (X->ne[1] > 1 && (X->nb[1] % TSR_LINE_BYTES != 0 || (uint64_t) X->nb[1] < 4 * (uint64_t) K)) ||
        (T > 1 && X->nb[2] % TSR_LINE_BYTES != 0)) {
        return tsr_fail(why, "MUL_MAT_ID: x '%s' has rows that are not contiguous whole lines (K %% 16 = %lld, strides %zu / %zu)", X->name,
                        (long long) (K % 16), X->nb[1], X->nb[2]);
    }
    const bool shared = X->ne[1] == 1;
    const uint32_t xl = (uint32_t) (K / 16);
    if (T > 1 && (uint64_t) X->nb[2] < (shared ? 4 * (uint64_t) K : (uint64_t) NU * X->nb[1])) {
        return tsr_fail(why, "MUL_MAT_ID: x '%s' tokens overlap", X->name);
    }
    // ids: I32, a token's ids contiguous, rows a multiple of 4 bytes apart
    if (IDS->nb[0] != 4 || IDS->nb[1] % 4 != 0 || (T > 1 && (uint64_t) IDS->nb[1] < 4 * (uint64_t) NU)) {
        return tsr_fail(why, "MUL_MAT_ID: ids '%s' are not rows of %lld contiguous I32", IDS->name, (long long) NU);
    }
    // FOLD: the sum goes to the last ADD's tensor, the weights are read from the MUL's src[1]
    const ggml_tensor * out = node;
    uint32_t wth = 0;
    if (fold != nullptr) {
        if (cg == nullptr || fold->adds.empty() || sc != nullptr) {
            return tsr_fail(why, "MUL_MAT_ID fold: no group");
        }
        out = cg->nodes[fold->adds.back()];
        if (T != 1 || NU < 2 || out->type != GGML_TYPE_F32 || out->view_src != nullptr || out->ne[0] != N || out->ne[1] != 1 || out->ne[2] != 1 ||
            out->ne[3] != 1 || out->nb[0] != 4 || fold->weights == nullptr || fold->weights->type != GGML_TYPE_F32 ||
            fold->weights->ne[0] != 1 || fold->weights->ne[1] != NU || fold->weights->ne[2] != 1 || !ggml_is_contiguous(fold->weights) ||
            (fold->weights->view_src != nullptr && fold->weights->view_offs % TSR_LINE_BYTES != 0)) {
            return tsr_fail(why, "MUL_MAT_ID fold: one token, at least two slots, an F32 sum row of N and F32 weights of the slots in one line group");
        }
    }
    // dst: the node's own tensor, contiguous rows of whole lines
    if (node->view_src != nullptr || node->nb[0] != 4 || (uint64_t) node->nb[1] != 4 * (uint64_t) N ||
        (uint64_t) node->nb[2] != 4 * (uint64_t) N * (uint64_t) NU || (N * 4) % TSR_LINE_BYTES != 0) {
        return tsr_fail(why, "MUL_MAT_ID: the result '%s' is not contiguous rows of whole lines (N %% 16 = %lld)", node->name,
                        (long long) (N % 16));
    }
    uint32_t xh = 0, ih = 0, dh = 0, sh = opl::HANDLE_NONE;
    if (!tsr_addr(env, probe, X, "x", &xh, why) || !tsr_addr(env, probe, IDS, "ids", &ih, why) ||
        !tsr_addr(env, probe, out, "result", &dh, why) || (fold != nullptr && !tsr_addr(env, probe, fold->weights, "router weights", &wth, why))) {
        return false;
    }
    if (SC != nullptr) {
        // ggml_mul_mat_id_ext's scale for the weights (llama.cpp's ffn_down_exps.scale of Gemma 4 26B-A4B): the table the record
        // reads, F32 [n_expert]. A scalar and the per-output-channel form ([n_out, n_expert]) are not on the device. The
        // probe checks the shape, the strides and the raw_ok rule (which accepts the loader's unallocated tensor of the file's
        // shape) and plans with a table handle, so it plans the geometry of the build; a build resolves the table in the buffer
        // it lives in (the weights buffer: a raw tensor, tsr_addr).
        if (SC->type != GGML_TYPE_F32 || SC->ne[1] != 1 || SC->ne[2] != 1 || SC->ne[3] != 1) {
            return tsr_fail(why, "MUL_MAT_ID: the weight scale '%s' is %s [%lld, %lld] (per output channel and expert, or not F32): "
                            "only an F32 vector of n_expert is on the device", SC->name, ggml_type_name(SC->type), (long long) SC->ne[0],
                            (long long) SC->ne[1]);
        }
        if (SC->ne[0] != NE) {
            return tsr_fail(why, "MUL_MAT_ID: the weight scale '%s' has %lld elements for %lld experts (a per-tensor scalar scale is "
                            "not on the device)", SC->name, (long long) SC->ne[0], (long long) NE);
        }
        // contiguous elements, and a view at a 64-byte offset: the table is read as lines (the shape of the tensor, not its data,
        // says so, so the probe checks it too)
        if (!ggml_is_contiguous(SC) || (SC->view_src != nullptr && SC->view_offs % TSR_LINE_BYTES != 0)) {
            return tsr_fail(why, "MUL_MAT_ID: the weight scale '%s' is not a contiguous F32 vector of %lld experts at a 64-byte offset",
                            SC->name, (long long) NE);
        }
        if (!tsr_addr(env, probe, SC, "weight scale", &sh, why)) {
            return false;
        }
    }
    if (sc != nullptr) {
        const ggml_tensor * tab = sc->table;
        if (tab == nullptr || tab->type != GGML_TYPE_F32 || ggml_nelements(tab) != NE || !ggml_is_contiguous(tab) || !tsr_addr(env, probe, tab, "scale table", &sh, why)) {
            return tsr_fail(why, "MUL_MAT_ID: the scale table is not a contiguous F32 vector of %lld experts", (long long) NE);
        }
    }
    r->kind = opl::K_MUL_MAT_ID;
    r->n_args = m::NARGS;
    const uint32_t yl = (uint32_t) (N / 16);
    const opl::mul_mat_id_args a{ dh, fold != nullptr ? wth : yl, xh, shared ? 0u : (uint32_t) (X->nb[1] / TSR_LINE_BYTES),
                                  T > 1 ? (uint32_t) (X->nb[2] / TSR_LINE_BYTES) : (shared ? xl : (uint32_t) NU * (uint32_t) (X->nb[1] / TSR_LINE_BYTES)),
                                  ih, (uint32_t) IDS->nb[1], w != nullptr ? w->w_off : 0u, w != nullptr ? w->exp_stride : 1u,
                                  w != nullptr ? w->fmt : tsr_dev_fmt_for_type(W->type), (uint32_t) N, (uint32_t) K, (uint32_t) T,
                                  (uint32_t) NU, (uint32_t) NE, sh, fold != nullptr ? opl::mmid::FLAG_FOLD : 0u };
    opl::put_args(a, r->args);
    return tsr_plan_ok(env, *r, why);
}

bool tsr_lower_moe_scale_copy(const tsr_build_env & env, const ggml_tensor * mmid, const ggml_tensor * mul, tsr_rec * r,
                              std::string * why) {
    *r = tsr_rec();
    tsr_rows S, D;
    if (!tsr_out_rows(env, false, mmid, "MUL_MAT_ID result", &S, why) || !tsr_out_rows(env, false, mul, "scaled result", &D, why)) {
        return false;
    }
    if (S.h == D.h) {
        r->kind = opl::K_NOP;                         // the allocator put the MUL's result where the MUL_MAT_ID wrote: nothing to move
        return true;
    }
    if (!ggml_are_same_shape(mmid, mul) || S.rows != D.rows || S.elems != D.elems || (D.rows > 1 && (S.stride != D.stride))) {
        return tsr_fail(why, "MUL_MAT_ID scale copy: the tensors differ in shape");
    }
    r->kind = opl::K_CPY;
    r->n_args = opl::cpy::NARGS;
    const opl::cpy_args a{ D.h, D.stride, S.h, S.stride, tsr_l16(D.elems), (uint32_t) D.rows };
    opl::put_args(a, r->args);
    return tsr_plan_ok(env, *r, why);
}

bool tsr_lower_moe_route(const tsr_build_env & env, const ggml_cgraph * cg, const tsr_moe_route & g, tsr_rec * recs, uint32_t * nrec,
                         std::string * why) {
    namespace rt = opl::moer;
    *nrec = 0;
    tsr_rec * r = &recs[0];
    *r = tsr_rec();
    const ggml_tensor * sm = cg->nodes[g.softmax], * as = cg->nodes[g.argsort], * dv = cg->nodes[g.div], * cl = cg->nodes[g.clamp];
    if (!tsr_moe_softmax_ok(env, sm, why)) {
        return false;
    }
    const ggml_tensor * x = sm->src[0];
    const int64_t n = sm->ne[0], T = sm->ne[1], k = g.topk->ne[0];
    if (k < 1 || k > rt::MAX_USED || k > n || g.topk->ne[1] != T || dv->ne[0] != k || dv->ne[1] != T || dv->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dv) || as->nb[0] != 4 || as->nb[1] % TSR_LINE_BYTES != 0 || as->ne[0] != n || as->ne[1] != T ||
        (double) tsr_param_f32(cl, 0) * (double) n > (double) k) {
        return tsr_fail(why, "MOE_ROUTE: the routing tensors do not fit (n %lld, k %lld, T %lld, clamp %g)", (long long) n, (long long) k,
                        (long long) T, (double) tsr_param_f32(cl, 0));
    }
    tsr_rows L;
    uint32_t ih = 0, wh = 0;
    if (!tsr_f32_rows(env, false, x, "logits", &L, why) || !tsr_addr(env, false, as, "ids", &ih, why) ||
        !tsr_addr(env, false, dv, "weights", &wh, why)) {
        return false;
    }
    const uint32_t ids_stride = (uint32_t) (as->nb[1] / TSR_LINE_BYTES);
    r->kind = opl::K_MOE_ROUTE;
    r->n_args = rt::NARGS;
    if (T <= rt::TILE_TOKENS) {
        // one tile: its stores come after its loads, so the outputs may lie anywhere, over the logits too
        const opl::moe_route_args a{ L.h, T > 1 ? L.stride : tsr_l16((uint64_t) n), ih, ids_stride, wh, (uint32_t) n, (uint32_t) k,
                                     (uint32_t) T, 0u };
        opl::put_args(a, r->args);
        *nrec = 1;
        return tsr_plan_ok(env, *r, why);
    }
    // Several tiles (SW-76): tile t's stores come before tile t + 1's loads, and the allocator, which does not know that one record
    // reads the logits for a long time, may have put the ids or the weights over the logits of a later tile. The record
    // writes them to the device scratch (the ids one line per token, then the weights packed) and two CPY records move them
    // to their tensors once the record, and so every tile's load, is done.
    const uint64_t ids_lines = (uint64_t) T, w_lines = tsr_l16((uint64_t) T * (uint64_t) k);
    tsr_tloc sc;
    if (!tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "MOE_ROUTE with %lld tokens (several tiles) needs the CPY kind, which the booted image (%s) lacks",
                        (long long) T, env.image.c_str());
    }
    if (!env.scratch || !env.scratch((ids_lines + w_lines) * TSR_LINE_BYTES, &sc) || sc.off % TSR_BEAT_BYTES != 0 ||
        (sc.off / TSR_BEAT_BYTES) + ids_lines + w_lines > 0x0FFFFFFFull) {
        return tsr_fail(why, "MOE_ROUTE with %lld tokens (several tiles): no device scratch of %llu KiB for its outputs", (long long) T,
                        (unsigned long long) ((ids_lines + w_lines) * TSR_LINE_BYTES / 1024));
    }
    const uint32_t sih = tsr_dram_handle(sc.ch, sc.off), swh = tsr_dram_handle(sc.ch, sc.off + ids_lines * TSR_LINE_BYTES);
    const opl::moe_route_args a{ L.h, L.stride, sih, 1u, swh, (uint32_t) n, (uint32_t) k, (uint32_t) T, 0u };
    opl::put_args(a, r->args);
    if (!tsr_plan_ok(env, *r, why)) {
        return false;
    }
    tsr_rec * c = &recs[1];
    *c = tsr_rec();
    c->kind = opl::K_CPY;
    c->n_args = opl::cpy::NARGS;
    const opl::cpy_args ia{ ih, ids_stride, sih, 1u, 1u, (uint32_t) T };                 // the first line of each ids row
    opl::put_args(ia, c->args);
    if (!tsr_plan_ok(env, *c, why)) {
        return false;
    }
    c = &recs[2];
    *c = tsr_rec();
    c->kind = opl::K_CPY;
    c->n_args = opl::cpy::NARGS;
    const opl::cpy_args wa{ wh, (uint32_t) w_lines, swh, (uint32_t) w_lines, (uint32_t) w_lines, 1u };   // the packed weights
    opl::put_args(wa, c->args);
    *nrec = 3;
    return tsr_plan_ok(env, *c, why);
}

// GATED_DELTA_NET (ggml_gated_delta_net, scalar gate, K = 1): q, k [S, H_k, T, n_seqs], v [S, H_v, T, n_seqs],
// g, beta [1, H_v, T, n_seqs], the state [S, S, H_v, n_seqs]; the result [S H_v, T n_seqs + S n_seqs] holds the
// attention rows (S H_v per token) and then the new state (SW §7.10, opl::gdn). Token rows of q, k and v keep
// the heads S values apart or more (the record has a head stride), the tokens (and sequences) a constant
// stride; the gate rows are H_v values, so H_v is a multiple of 16 for more than one token.
static bool tsr_gdn_token_rows(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, uint32_t S,
                               uint32_t H, uint32_t * h, uint32_t * hs, uint32_t * ts, std::string * why) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != 4 || t->ne[0] != (int64_t) S || t->ne[1] != (int64_t) H) {
        return tsr_fail(why, "%s '%s' is not F32 [%u, %u, T, n_seqs] with contiguous rows", what, t->name, S, H);
    }
    if ((H > 1 && (t->nb[1] % TSR_LINE_BYTES != 0 || t->nb[1] < 4ull * S)) ||
        (t->ne[2] * t->ne[3] > 1 && t->nb[2] % TSR_LINE_BYTES != 0) ||
        (t->ne[2] > 1 && t->ne[3] > 1 && (uint64_t) t->nb[3] != (uint64_t) t->nb[2] * (uint64_t) t->ne[2])) {
        return tsr_fail(why, "%s '%s': heads / tokens are not 64-byte spaced rows (nb1 %zu, nb2 %zu, nb3 %zu)", what, t->name,
                        t->nb[1], t->nb[2], t->nb[3]);
    }
    *hs = H > 1 ? (uint32_t) (t->nb[1] / TSR_LINE_BYTES) : tsr_l16(S);
    *ts = t->ne[2] * t->ne[3] > 1 ? (uint32_t) (t->nb[2] / TSR_LINE_BYTES) : (uint32_t) ((H * 4ull * S + 63) / 64);
    return tsr_addr(env, probe, t, what, h, why);
}

// cell: the state CPY of a group (tsr_gdn_cell): the record writes the new state into the cache cell the CPY writes; with
// in_place it also reads its state from that cell, else from the state tensor (the gather's copy). nullptr: STATE_IN is the
// state tensor, STATE_OUT follows the result's rows. The record is the whole node's: all T tokens, the final state as slot 0
// (tsr_lower_gdn_slots splits it for K > 1 state snapshots).
static bool tsr_lower_gdn(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * cell, bool in_place,
                          tsr_rec * r, std::string * why, bool replay_ok = false) {
    const ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * g = node->src[3], * b = node->src[4],
                      * s = node->src[5];
    if (!q || !k || !v || !g || !b || !s) {
        return tsr_fail(why, "GATED_DELTA_NET without all six operands");
    }
    if (!replay_ok && tsr_gdn_is_replay(node)) {
        // ggml_gated_delta_net_ext, llama.cpp's rs_replay form (MTP drafts on the hybrid models): src[6..9] are the
        // pending K / V / g·beta rows and their count, op param 1 the pending token count (tsr_lower_gdn_replay)
        return tsr_fail(why, "GATED_DELTA_NET with a replay of pending tokens (src[6..9], op param 1) outside tsr_lower_gdn_replay");
    }
    if (node->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32) {
        return tsr_fail(why, "GATED_DELTA_NET: operands are not F32");
    }
    const int64_t K = tsr_param_i32(node, 0);
    if (K < 1) {
        return tsr_fail(why, "GATED_DELTA_NET with K = %d state snapshots", tsr_param_i32(node, 0));
    }
    if (g->ne[0] != 1) {
        return tsr_fail(why, "GATED_DELTA_NET with a per-row gate (KDA) is not on the device");
    }
    const int64_t Sv = v->ne[0], Hv = v->ne[1], T = v->ne[2], ns = v->ne[3], Hk = q->ne[1];
    if (Sv <= 0 || (Sv & 15) != 0 || Sv > opl::gdn::S_V_MAX || Hk <= 0 || Hv % Hk != 0 || T <= 0 || ns <= 0 ||
        k->ne[0] != Sv || k->ne[1] != Hk || q->ne[2] != T || k->ne[2] != T || q->ne[3] != ns || k->ne[3] != ns ||
        q->ne[0] != Sv) {
        return tsr_fail(why, "GATED_DELTA_NET shape: S_v = %lld (a multiple of 16 up to %u), H_k = %lld, H_v = %lld, T = %lld",
                        (long long) Sv, opl::gdn::S_V_MAX, (long long) Hk, (long long) Hv, (long long) T);
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(b) || g->ne[1] != Hv || b->ne[1] != Hv || g->ne[2] != T || b->ne[2] != T ||
        g->ne[3] != ns || b->ne[3] != ns || b->ne[0] != 1 || (T * ns > 1 && (Hv & 15) != 0)) {
        return tsr_fail(why, "GATED_DELTA_NET: g / beta are not contiguous [1, H_v, T, n_seqs] with H_v a multiple of 16");
    }
    if (!ggml_is_contiguous(s) || s->ne[0] != Sv || s->ne[1] != Sv || s->ne[2] != Hv || s->ne[3] != ns) {
        return tsr_fail(why, "GATED_DELTA_NET: the state is not contiguous [S_v, S_v, H_v, n_seqs]");
    }
    if (!ggml_is_contiguous(node) || node->ne[0] != Sv * Hv || node->ne[1] != T * ns + K * Sv * ns || node->view_src != nullptr ||
        node->ne[2] * node->ne[3] != 1) {
        return tsr_fail(why, "GATED_DELTA_NET: the result is not one contiguous [S_v H_v, rows] tensor");
    }
    uint32_t qh = 0, qhs = 0, qts = 0, kh = 0, khs = 0, kts = 0, vh = 0, vhs = 0, vts = 0, gh = 0, bh = 0, sh = 0, dh = 0;
    if (!tsr_gdn_token_rows(env, probe, q, "q", (uint32_t) Sv, (uint32_t) Hk, &qh, &qhs, &qts, why) ||
        !tsr_gdn_token_rows(env, probe, k, "k", (uint32_t) Sv, (uint32_t) Hk, &kh, &khs, &kts, why) ||
        !tsr_gdn_token_rows(env, probe, v, "v", (uint32_t) Sv, (uint32_t) Hv, &vh, &vhs, &vts, why) ||
        !tsr_addr(env, probe, g, "g", &gh, why) || !tsr_addr(env, probe, b, "beta", &bh, why) ||
        !tsr_addr(env, probe, node, "result", &dh, why)) {
        return false;
    }
    uint32_t ch = 0;
    if (cell != nullptr) {
        // the cache cell run of n_seqs states: F32 rows of S_v S_v H_v values, one cell after the other
        if (cell->type != GGML_TYPE_F32 || cell->nb[0] != 4 || cell->ne[0] != Sv * Sv * Hv || cell->ne[1] != ns ||
            (ns > 1 && (uint64_t) cell->nb[1] != 4ull * (uint64_t) (Sv * Sv * Hv)) || cell->ne[2] != std::min<int64_t>(T, K) ||
            cell->ne[3] != 1) {
            return tsr_fail(why, "GATED_DELTA_NET: the state cache run '%s' is not %lld F32 states of %lld values in cells of their size",
                            cell->name, (long long) ns, (long long) (Sv * Sv * Hv));
        }
        if (!tsr_addr(env, probe, cell, "state cache", &ch, why)) {
            return false;
        }
        sh = ch;
        if (!in_place && !tsr_addr(env, probe, s, "state", &sh, why)) {
            return false;
        }
    } else if (!tsr_addr(env, probe, s, "state", &sh, why)) {
        return false;
    }
    const uint32_t L = (uint32_t) Sv / 16u, nt = (uint32_t) (T * ns), Lg = tsr_l16((uint64_t) Hv);
    namespace gd = opl::gdn;
    r->kind = opl::K_GATED_DELTA_NET;
    r->n_args = gd::NARGS;
    uint32_t * a = r->args;
    a[gd::DST] = dh;
    // the state follows the attention rows, same channel; in place it is the cache cell, which the record also reads
    a[gd::STATE_OUT] = cell != nullptr ? ch : (probe ? 0u : dh + nt * (uint32_t) Hv * L);
    a[gd::STATE_IN] = sh;
    a[gd::Q] = qh; a[gd::Q_HEAD_STRIDE] = qhs; a[gd::Q_TOKEN_STRIDE] = qts;
    a[gd::K] = kh; a[gd::K_HEAD_STRIDE] = khs; a[gd::K_TOKEN_STRIDE] = kts;
    a[gd::V] = vh; a[gd::V_HEAD_STRIDE] = vhs; a[gd::V_TOKEN_STRIDE] = vts;
    a[gd::G] = gh; a[gd::G_TOKEN_STRIDE] = Lg;
    a[gd::BETA] = bh; a[gd::BETA_TOKEN_STRIDE] = Lg;
    a[gd::S_V] = (uint32_t) Sv; a[gd::H_K] = (uint32_t) Hk; a[gd::H_V] = (uint32_t) Hv;
    a[gd::N_TOKENS] = (uint32_t) T; a[gd::N_SEQS] = (uint32_t) ns;
    a[gd::SCALE] = tsr_bits(1.0f / sqrtf((float) Sv));          // ggml-cpu: the output is scaled by 1 / sqrtf(S_v)
    return true;
}

// The replay form of the Gated DeltaNet (SW-112, tsr-build.h). llama.cpp's rs_replay node (ggml_gated_delta_net_ext) runs the r kept
// pending tokens of the cell (their k, v, gate and beta rows, gathered into copies at src[6..8]) and then the T new tokens; with
// keep the cell keeps the state after the replay, else the state after the new tokens. The kind has no replay: two records of the
// one kind. A runs the r tokens with Q = K (q reaches the output only, and A's output is a sink) and B the new tokens. Each is the
// per-token step of the K = 1 record, with the state passing through DRAM as f32, so the chain is bit-identical to one record over
// r + T tokens (the chain of SW-83).
uint64_t tsr_gdn_sink_y_bytes(const ggml_tensor * node) {
    const ggml_tensor * v = node->src[2];
    return v == nullptr || v->ne[0] <= 0 ? 0 : (uint64_t) v->ne[1] * (uint64_t) v->ne[0] * (uint64_t) ((v->ne[0] + 15) / 16) * TSR_LINE_BYTES;
}

uint64_t tsr_gdn_sink_x_bytes(const ggml_tensor * node) {
    const ggml_tensor * v = node->src[2];
    const int64_t n_pend = tsr_param_i32(node, 1);
    return v == nullptr || v->ne[0] <= 0 || n_pend <= 0
               ? 0
               : (uint64_t) n_pend * (uint64_t) v->ne[1] * (uint64_t) ((v->ne[0] + 15) / 16) * TSR_LINE_BYTES;
}

uint64_t tsr_graph_sink_bytes(const ggml_cgraph * cg) {
    uint64_t need = 0;
    uint32_t slot = 0;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * n = cg->nodes[i];
        if (!tsr_gdn_is_replay(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        need = std::max<uint64_t>(need, tsr_gdn_sink_y_bytes(n) + (uint64_t) (slot + 1u) * tsr_gdn_sink_x_bytes(n));
        slot++;
    }
    return need;
}

std::vector<const ggml_tensor *> tsr_replay_inputs(const ggml_cgraph * cg) {
    std::vector<const ggml_tensor *> v;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * n = cg->nodes[i];
        if (!tsr_gdn_is_replay(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->src[9] == nullptr) {
            continue;
        }
        if (std::find(v.begin(), v.end(), n->src[9]) == v.end()) {
            v.push_back(n->src[9]);
        }
    }
    return v;
}

uint64_t tsr_graph_key_values(uint64_t key, const std::vector<int32_t> & values) {
    uint64_t h = key;
    tsr_mix(&h, values.size());
    for (int32_t x : values) {
        tsr_mix(&h, (uint64_t) (uint32_t) x);
    }
    return h;
}

bool tsr_lower_gdn_replay(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * cell, uint32_t slot,
                          tsr_gdn_replay_recs * out, std::string * why) {
    *out = tsr_gdn_replay_recs();
    const ggml_tensor * pk = node->src[6], * pv = node->src[7], * pgb = node->src[8], * nrep = node->src[9];
    if (pk == nullptr || pv == nullptr || pgb == nullptr || nrep == nullptr || node->src[2] == nullptr || node->src[0] == nullptr ||
        node->src[1] == nullptr || node->src[3] == nullptr) {
        return tsr_fail(why, "GATED_DELTA_NET: the replay form has all of src[6..9] or none");
    }
    const int64_t n_pend = tsr_param_i32(node, 1);
    const bool keep = tsr_param_i32(node, 2) != 0;
    const int64_t Sv = node->src[2]->ne[0], Hv = node->src[2]->ne[1], T = node->src[2]->ne[2], ns = node->src[2]->ne[3],
                  Hk = node->src[0]->ne[1];
    if (n_pend < 1 || n_pend > (int64_t) TSR_GDN_REPLAY_PEND_MAX) {
        return tsr_fail(why, "GATED_DELTA_NET replay of %lld pending tokens (1 .. %u)", (long long) n_pend, TSR_GDN_REPLAY_PEND_MAX);
    }
    if (ns != 1) {
        return tsr_fail(why, "GATED_DELTA_NET replay for %lld sequences in one ubatch: one sequence only (SW-112)", (long long) ns);
    }
    if (node->src[3]->ne[0] != 1 || Hv % 16 != 0 || node->src[1]->ne[0] != Sv) {
        return tsr_fail(why, "GATED_DELTA_NET replay: a scalar gate, H_v a multiple of 16 and S_k = S_v (H_v %lld, g0 %lld)",
                        (long long) Hv, (long long) node->src[3]->ne[0]);
    }
    if (pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 || pgb->type != GGML_TYPE_F32 || !ggml_is_contiguous(pk) ||
        !ggml_is_contiguous(pv) || !ggml_is_contiguous(pgb) || pk->ne[0] != Sv || pk->ne[1] != Hk || pk->ne[2] != n_pend ||
        pk->ne[3] != 1 || pv->ne[0] != Sv || pv->ne[1] != Hv || pv->ne[2] != n_pend || pv->ne[3] != 1 || pgb->ne[0] != 1 ||
        pgb->ne[1] != Hv || pgb->ne[2] != 2 * n_pend || pgb->ne[3] != 1) {
        return tsr_fail(why, "GATED_DELTA_NET replay: the pending rows are not contiguous F32 k [S, H_k, n_pend], v [S, H_v, n_pend], "
                             "gate and beta [1, H_v, 2 n_pend]");
    }
    if (nrep->type != GGML_TYPE_I32 || ggml_nelements(nrep) != 1 || !tsr_is_leaf(nrep) || !ggml_is_contiguous(nrep)) {
        return tsr_fail(why, "GATED_DELTA_NET replay: the pending count '%s' is not a leaf of one I32", nrep->name);
    }
    if (tsr_param_i32(node, 0) != 1) {
        return tsr_fail(why, "GATED_DELTA_NET replay with K = %d state snapshots", tsr_param_i32(node, 0));
    }
    if (!tsr_kind_in_image(env.kinds, opl::K_GATED_DELTA_NET) || !tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "GATED_DELTA_NET replay: GATED_DELTA_NET or CPY is not in the booted image (%s)", env.image.c_str());
    }
    // B: the node's own record (all the operands of the new tokens), on the cell if there is a group
    tsr_rec b;
    if (!tsr_lower_gdn(env, probe, node, cell, true, &b, why, true)) {
        return false;
    }
    int32_t r = 0;
    if (!probe) {
        std::vector<int32_t> rv;
        if (!env.read_i32 || !env.read_i32(nrep, &rv) || rv.size() != 1) {
            return tsr_fail(why, "GATED_DELTA_NET replay: the count of pending tokens '%s' cannot be read", nrep->name);
        }
        r = rv[0];
        if (r < 0 || r > n_pend) {
            return tsr_fail(why, "GATED_DELTA_NET replay: %d pending tokens to replay of at most %lld", r, (long long) n_pend);
        }
    }
    namespace gd = opl::gdn;
    const uint32_t L = (uint32_t) Sv / 16u, Lg = tsr_l16((uint64_t) Hv), Hk32 = (uint32_t) Hk, Hv32 = (uint32_t) Hv;
    const uint32_t nt = (uint32_t) (T * ns);
    const uint32_t dh = b.args[gd::DST];
    const uint32_t state_r = probe ? 0u : dh + nt * Hv32 * L;           // the node's state rows R
    uint32_t pkh = 0, pvh = 0, pgbh = 0, sh = 0;
    if (!tsr_addr(env, probe, pk, "pending k", &pkh, why) || !tsr_addr(env, probe, pv, "pending v", &pvh, why) ||
        !tsr_addr(env, probe, pgb, "pending gate / beta", &pgbh, why)) {
        return false;
    }
    if (cell == nullptr && !tsr_addr(env, probe, node->src[5], "state", &sh, why)) {
        return false;
    }
    // the sinks
    uint32_t xh = 0, yh = 0;
    if (!probe) {
        tsr_tloc loc;
        const uint64_t yb = tsr_gdn_sink_y_bytes(node), xb = tsr_gdn_sink_x_bytes(node), need = yb + (uint64_t) (slot + 1u) * xb;
        if (!env.sink || !env.sink(need, &loc) || loc.off % TSR_BEAT_BYTES != 0 ||
            (loc.off + need) / TSR_BEAT_BYTES > 0x0FFFFFFFull) {
            return tsr_fail(why, "GATED_DELTA_NET replay: the sink area of %llu bytes is not there", (unsigned long long) need);
        }
        yh = tsr_dram_handle(loc.ch, loc.off);
        xh = tsr_dram_handle(loc.ch, loc.off + yb + (uint64_t) slot * xb);
    }
    const uint32_t cell_h = b.args[gd::STATE_OUT];            // the cell, with a group (tsr_lower_gdn wrote it for both words)
    // SW-115: a layer on its cell with keep keeps the state after each new token in a snapshot slot; with valid slots the r pending
    // tokens are slot r - 1 of the step before
    // (a layer whose slots the backend did not set up keeps the SW-112 records)
    bool snap = !probe && cell != nullptr && keep && static_cast<bool>(env.snap_area) && T >= 2 && T <= n_pend;
    tsr_tloc sl;
    const uint64_t sb = (uint64_t) Hv * (uint64_t) Sv * (uint64_t) L * TSR_LINE_BYTES;       // one state
    if (snap && !env.snap_area(cell->view_src != nullptr ? cell->view_src : cell, (uint64_t) n_pend * sb, &sl)) {
        snap = false;
    }
    if (snap && (sl.off % TSR_BEAT_BYTES != 0 || (sl.off + (uint64_t) n_pend * sb) / TSR_BEAT_BYTES > 0x0FFFFFFFull)) {
        return tsr_fail(why, "GATED_DELTA_NET replay: the snapshot area of %llu bytes is misaligned or beyond a handle",
                        (unsigned long long) ((uint64_t) n_pend * sb));
    }
    const bool use = snap && env.snap_use && r > 0;
    // A (r > 0, always in probe mode): the r pending tokens, Q = K, the attention rows into the sink slot
    if (probe || (r > 0 && !use)) {
        tsr_rec a = b;
        uint32_t * w = a.args;
        w[gd::DST] = xh;
        w[gd::STATE_OUT] = cell != nullptr ? cell_h : state_r;
        w[gd::STATE_IN] = cell != nullptr ? cell_h : sh;
        w[gd::Q] = pkh; w[gd::Q_HEAD_STRIDE] = L; w[gd::Q_TOKEN_STRIDE] = Hk32 * L;
        w[gd::K] = pkh; w[gd::K_HEAD_STRIDE] = L; w[gd::K_TOKEN_STRIDE] = Hk32 * L;
        w[gd::V] = pvh; w[gd::V_HEAD_STRIDE] = L; w[gd::V_TOKEN_STRIDE] = Hv32 * L;
        w[gd::G] = pgbh; w[gd::G_TOKEN_STRIDE] = Lg;
        w[gd::BETA] = pgbh + (uint32_t) n_pend * Lg; w[gd::BETA_TOKEN_STRIDE] = Lg;
        w[gd::N_TOKENS] = probe ? 1u : (uint32_t) r;
        w[gd::N_SEQS] = 1u;
        if (!tsr_plan_ok(env, a, why)) {
            return false;
        }
        out->a.push_back(a);
    }
    // B's states: with a group both on the cell (keep: the cell stays at the state after the replay and B writes the node's dead
    // state rows); without, A wrote R, B continues from there, and with keep B's final state goes to the sink Y
    if (snap) {
        const auto slot_h = [&](int64_t k) { return tsr_dram_handle(sl.ch, sl.off + (uint64_t) k * sb); };
        if (use) {
            tsr_rec c;
            c.kind = opl::K_CPY;
            c.n_args = opl::cpy::NARGS;
            const uint32_t row = (uint32_t) Sv * L;
            const opl::cpy_args w{ cell_h, row, slot_h((int64_t) r - 1), row, row, Hv32 };
            opl::put_args(w, c.args);
            if (!tsr_plan_ok(env, c, why)) {
                return false;
            }
            out->copy.push_back(c);
        }
        // the new tokens one at a time: token t reads the state before it (the cell, or slot r - 1 after the replay, for t = 0; else
        // slot t - 1) and writes slot t; the chain is the one record's tokens with the state passing through DRAM as f32 (SW-83)
        const tsr_rec base = b;
        for (int64_t t = 0; t < T; ++t) {
            tsr_rec q = base;
            uint32_t * w = q.args;
            w[gd::STATE_IN] = t > 0 ? slot_h(t - 1) : (use ? slot_h((int64_t) r - 1) : cell_h);
            w[gd::STATE_OUT] = slot_h(t);
            w[gd::DST] = base.args[gd::DST] + (uint32_t) t * Hv32 * L;
            w[gd::Q] = base.args[gd::Q] + (uint32_t) t * base.args[gd::Q_TOKEN_STRIDE];
            w[gd::K] = base.args[gd::K] + (uint32_t) t * base.args[gd::K_TOKEN_STRIDE];
            w[gd::V] = base.args[gd::V] + (uint32_t) t * base.args[gd::V_TOKEN_STRIDE];
            w[gd::G] = base.args[gd::G] + (uint32_t) t * base.args[gd::G_TOKEN_STRIDE];
            w[gd::BETA] = base.args[gd::BETA] + (uint32_t) t * base.args[gd::BETA_TOKEN_STRIDE];
            w[gd::N_TOKENS] = 1u;
            if (!tsr_plan_ok(env, q, why)) {
                return false;
            }
            if (t == 0) {
                b = q;
            } else {
                out->bs.push_back(q);
            }
        }
    } else if (cell != nullptr) {
        b.args[gd::STATE_IN] = cell_h;
        b.args[gd::STATE_OUT] = keep ? state_r : cell_h;
    } else {
        b.args[gd::STATE_IN] = probe || r > 0 ? state_r : sh;
        b.args[gd::STATE_OUT] = keep ? yh : state_r;
        if (keep && (probe || r == 0)) {
            // the graph's CPY moves R into the cell: with nothing replayed R is the state the cell has, copy it there first
            tsr_rec c;
            c.kind = opl::K_CPY;
            c.n_args = opl::cpy::NARGS;
            const uint32_t row = (uint32_t) Sv * L;
            const opl::cpy_args w{ state_r, row, sh, row, row, Hv32 };
            opl::put_args(w, c.args);
            if (!tsr_plan_ok(env, c, why)) {
                return false;
            }
            out->pre.push_back(c);
        }
    }
    out->b = b;
    return tsr_plan_ok(env, b, why);
}

// GATED_DELTA_NET with K state snapshots (SW-83): ggml_gated_delta_net(..., K) writes the state after each of the last
// min(T, K) tokens, most recent first (slot 0 = the final state, slot s = the state after token T - 1 - s). The record keeps
// one state, so the node becomes a chain of nw = min(T, K) records on one sequence: the first runs tokens 0 .. T - nw and
// writes slot nw - 1, record j (j >= 1) runs token T - nw + j from the state the one before wrote and writes slot nw - 1 - j.
// Every record is the K = 1 record of its tokens (the same VU ops in the same order, the state passes through DRAM as f32), so
// the outputs and every snapshot are bit-identical to those of one record that stored its tile after each token. The slots
// are `slot_lines` apart: the cache's rollback groups with a group CPY (cell != nullptr), else the result tensor's
// state rows (n_seqs H_v S_v L lines).
static bool tsr_lower_gdn_slots(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * cell,
                                bool in_place, tsr_rec * r, std::string * why) {
    if (!tsr_lower_gdn(env, probe, node, cell, in_place, r, why)) {
        return false;
    }
    const int64_t K = tsr_param_i32(node, 0), T = node->src[2]->ne[2], ns = node->src[2]->ne[3];
    const int64_t nw = std::min<int64_t>(T, K);
    if (nw <= 1) {
        return true;
    }
    if (ns != 1) {
        return tsr_fail(why, "GATED_DELTA_NET with %lld state snapshots for %lld sequences in one ubatch: one sequence only (SW-83)",
                        (long long) nw, (long long) ns);
    }
    namespace gd = opl::gdn;
    const uint32_t Sv = (uint32_t) node->src[2]->ne[0], Hv = (uint32_t) node->src[2]->ne[1], L = Sv / 16u;
    uint64_t slot_lines = (uint64_t) Hv * Sv * L;
    if (cell != nullptr) {
        if (cell->ne[2] != nw || cell->ne[1] != 1 || (uint64_t) cell->nb[2] % TSR_LINE_BYTES != 0 || cell->nb[2] == 0) {
            return tsr_fail(why, "GATED_DELTA_NET: the state cache run '%s' is not %lld snapshot slots of one state", cell->name,
                            (long long) nw);
        }
        slot_lines = (uint64_t) cell->nb[2] / TSR_LINE_BYTES;
    }
    if (slot_lines * (uint64_t) nw >= 0x0FFFFFFFull) {
        return tsr_fail(why, "GATED_DELTA_NET: the snapshot slots are beyond a handle");
    }
    const tsr_rec base = *r;
    const uint32_t out0 = base.args[gd::STATE_OUT];
    std::vector<tsr_rec> recs((size_t) nw, base);
    uint32_t in = base.args[gd::STATE_IN];
    for (int64_t j = 0; j < nw; ++j) {
        const int64_t t0 = j == 0 ? 0 : T - nw + j, t1 = T - nw + j + 1;
        tsr_rec & q = recs[(size_t) j];
        uint32_t * a = q.args;
        a[gd::STATE_IN] = in;
        in = out0 + (uint32_t) ((uint64_t) (nw - 1 - j) * slot_lines);
        a[gd::STATE_OUT] = in;
        a[gd::DST] = base.args[gd::DST] + (uint32_t) t0 * Hv * L;
        a[gd::Q] = base.args[gd::Q] + (uint32_t) t0 * base.args[gd::Q_TOKEN_STRIDE];
        a[gd::K] = base.args[gd::K] + (uint32_t) t0 * base.args[gd::K_TOKEN_STRIDE];
        a[gd::V] = base.args[gd::V] + (uint32_t) t0 * base.args[gd::V_TOKEN_STRIDE];
        a[gd::G] = base.args[gd::G] + (uint32_t) t0 * base.args[gd::G_TOKEN_STRIDE];
        a[gd::BETA] = base.args[gd::BETA] + (uint32_t) t0 * base.args[gd::BETA_TOKEN_STRIDE];
        a[gd::N_TOKENS] = (uint32_t) (t1 - t0);
    }
    *r = recs[0];
    r->more.assign(recs.begin() + 1, recs.end());
    return true;
}

// ---------------------------------------------------------------------------------------------
// SSM_CONV with its state (SW §7.10): the pinned graph builds  CONCAT(conv state, qkv^T) -> SSM_CONV -> SILU  and
// copies the last d_conv - 1 columns of the CONCAT back into the state cache. The device keeps the state as
// d_conv - 1 rows of C channels (the channel-vector layout of the kind; the cache tensors of a Tesseract buffer
// belong to the device). The group is three steps at three places of the graph, because ggml-alloc frees the
// CONCAT's inputs after the CONCAT and may give their memory to the nodes between it and the SSM_CONV:
//   - at the CONCAT: two CPY records fill the CONCAT's result buffer (kept alive until the SSM_CONV and the state
//     CPY use it) with the window of rows: the n_seqs·(d_conv - 1) state rows, then the n_seqs·T token rows;
//   - at the SSM_CONV: one SSM_CONV record reads the window, writes the convolution (with a following SILU
//     folded in) and the new state rows into the state cache; the state CPY is absorbed;
//   - nothing reads the CONCAT's result but the SSM_CONV and the state CPY.
// ---------------------------------------------------------------------------------------------
struct tsr_conv_parts {
    const ggml_tensor * concat = nullptr;   // CONCAT(state, x^T)
    const ggml_tensor * state = nullptr;    // [d_conv - 1, C, n_seqs]: the gathered state rows
    const ggml_tensor * x = nullptr;        // [C, T, n_seqs]: the tokens' channel rows
    const ggml_tensor * w = nullptr;        // [d_conv, C] taps
    uint32_t dc = 0, C = 0, T = 0, ns = 0;
    // SW-113, the replay form: the SSM_CONV reads the CONT of the transposed window (concat is then the dim-1 CONCAT `cols`, state
    // is not used)
    bool replay = false;
    const ggml_tensor * cont = nullptr;
    // SW-120, the PLE convolution: the MUL_MAT is the group's anchor (w is its weight [4, 1, C]; concat the CONCAT of the window)
    bool ple = false;
    const ggml_tensor * im2col = nullptr;
};

// SW-113: llama.cpp's rs_replay builds the conv window channels first (build_conv_state_replay, n_seqs = 1):
//   W = GET_ROWS(hist, rs_rep_cols)          [C, n_conv]   hist: the cell's history rows, a reshape of a view of cache_r_l<N>
//   cols = CONCAT(W, x, dim 1)               [C, n_conv + T]
//   CPY(view of cols, view of the cell)      the n_conv (or n_conv + T) last columns: commits the window
//   conv_input = CONT(TRANSPOSE(cols))       [n_conv + T, C]; read by the SSM_CONV only
// W, the CONCAT and the commit are generic records (GET_ROWS, two CPYs, CPY). The CONT becomes one CPY that copies cols into
// conv_input as rows of C channels: the device's window layout, the tensor does not hold the transposed values. The SSM_CONV record
// reads its window from there. It does not read cols: ggml-alloc frees cols after the CONT, and the SSM_CONV's result may take its
// bytes. Its state output is the window's own first rows (STATE_OUT = STATE_IN, which the kind allows): the commit has been made.
struct tsr_conv_rep {
    const ggml_tensor * cont = nullptr, * cols = nullptr, * w = nullptr, * x = nullptr;   // w: the GET_ROWS of the window
    uint32_t n_conv = 0, C = 0, T = 0;
};

static bool tsr_conv_rep_of_cont(const ggml_tensor * cont, tsr_conv_rep * p, std::string * why) {
    if (cont == nullptr || cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || cont->view_src != nullptr ||
        cont->src[0] == nullptr || cont->src[0]->op != GGML_OP_TRANSPOSE || cont->src[0]->src[0] == nullptr) {
        return tsr_fail(why, "not a CONT of a transposed window");
    }
    const ggml_tensor * cols = cont->src[0]->src[0];
    if (cols->op != GGML_OP_CONCAT || tsr_param_i32(cols, 0) != 1 || cols->type != GGML_TYPE_F32 || cols->view_src != nullptr ||
        cols->src[0] == nullptr || cols->src[1] == nullptr) {
        return tsr_fail(why, "not a CONT of a CONCAT along dim 1");
    }
    const ggml_tensor * w = cols->src[0], * x = cols->src[1];
    if (w->op != GGML_OP_GET_ROWS || w->src[0] == nullptr || w->src[1] == nullptr || w->type != GGML_TYPE_F32) {
        return tsr_fail(why, "the window is not a GET_ROWS of the conv history");
    }
    const ggml_tensor * t = w->src[0];
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    const ggml_tensor * ids = w->src[1];
    if (t == nullptr || t->op != GGML_OP_NONE || strncmp(t->name, "cache_r_l", 9) != 0 || ids->type != GGML_TYPE_I32 ||
        ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || !ggml_is_contiguous(ids) || !tsr_is_leaf(ids)) {
        return tsr_fail(why, "the window rows are not those of a conv history cache by a leaf of one sequence's column ids");
    }
    const int64_t C = cols->ne[0], n_conv = w->ne[1], T = x->ne[1];
    if (C <= 0 || (C & 15) != 0 || n_conv < 1 || n_conv + 1 > (int64_t) opl::sconv::D_CONV_MAX || T < 1 || ids->ne[0] != n_conv ||
        w->ne[0] != C || w->ne[2] != 1 || w->ne[3] != 1 || w->src[0]->ne[0] != C || w->src[0]->ne[2] != 1 || w->src[0]->ne[3] != 1 ||
        x->type != GGML_TYPE_F32 || x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 || cols->ne[1] != n_conv + T || cols->ne[2] != 1 ||
        cols->ne[3] != 1 || cont->ne[0] != n_conv + T || cont->ne[1] != C || cont->ne[2] != 1 || cont->ne[3] != 1 ||
        !ggml_is_contiguous(cont)) {
        return tsr_fail(why, "the replay window's shape: one sequence, C a multiple of 16 (C %lld, d_conv %lld, T %lld)", (long long) C,
                        (long long) n_conv + 1, (long long) T);
    }
    if (p != nullptr) {
        p->cont = cont;
        p->cols = cols;
        p->w = w;
        p->x = x;
        p->n_conv = (uint32_t) n_conv;
        p->C = (uint32_t) C;
        p->T = (uint32_t) T;
    }
    return true;
}

// Where the CONCAT's conv state comes from: the cache itself (the build_rs of a cache that holds no snapshots reads a
// view of it in place) or the GET_ROWS gather of it (the snapshot form), through the reshapes and views of build_rs.
// The cache must be in a Tesseract buffer; a CPU cache (-nkvo) keeps the whole group on the CPU.
// Whether the conv state of the CONCAT is not a plain leaf: a recurrent cache of llama.cpp (cache_r_l<N>) or something
// computed. llama.cpp's own test-backend-ops builds the CONCAT of a conv window on a plain leaf with no SSM_CONV after
// it; the group's records would not exist there, so supports_op leaves such a CONCAT to the generic CONCAT.
static bool tsr_conv_state_is_cache(const ggml_tensor * concat) {
    const ggml_tensor * t = concat->src[0];
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    return t == nullptr || t->op != GGML_OP_NONE || strncmp(t->name, "cache_r_l", 9) == 0 || strncmp(t->name, "cache_ple_r_l", 13) == 0;
}

// Whether the conv state of the CONCAT is qwen4exp's PLE history (cache_ple_r_l<N>), whose window only the PLE convolution reads.
static bool tsr_conv_state_is_ple(const ggml_tensor * concat) {
    const ggml_tensor * t = concat->src[0];
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    return t != nullptr && t->op == GGML_OP_NONE && strncmp(t->name, "cache_ple_r_l", 13) == 0;
}

static bool tsr_conv_state_in_device(const tsr_build_env & env, const ggml_tensor * concat) {
    const ggml_tensor * t = concat->src[0];
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    if (t == nullptr) {
        return true;
    }
    if (t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr) {
        return !tsr_foreign_buffer(env, t->src[0]);
    }
    if (t->op == GGML_OP_NONE) {                  // the cache leaf the views end in
        return !tsr_foreign_buffer(env, t);
    }
    return true;       // not the build_rs form: the later checks decide
}

static bool tsr_conv_concat_ok(const ggml_tensor * concat, tsr_conv_parts * p, std::string * why) {
    if (concat == nullptr || concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 || tsr_param_i32(concat, 0) != 0) {
        return tsr_fail(why, "SSM_CONV: its input is not a CONCAT along the time axis");
    }
    const ggml_tensor * st = concat->src[0];
    const ggml_tensor * tr = concat->src[1];
    if (st == nullptr || tr == nullptr || st->type != GGML_TYPE_F32 || tr->type != GGML_TYPE_F32 || !ggml_is_contiguous(st) ||
        tr->op != GGML_OP_TRANSPOSE || tr->src[0] == nullptr || concat->ne[3] != 1 || st->ne[1] != concat->ne[1] ||
        st->ne[2] != concat->ne[2] || st->ne[3] != 1 || tr->ne[0] + st->ne[0] != concat->ne[0] || tr->ne[1] != concat->ne[1] ||
        tr->ne[2] != concat->ne[2]) {
        return tsr_fail(why, "SSM_CONV: the CONCAT is not (a contiguous conv state, a transposed token matrix)");
    }
    const ggml_tensor * x = tr->src[0];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != concat->ne[1] || x->ne[1] != tr->ne[0] || x->ne[2] != concat->ne[2] ||
        x->ne[3] != 1) {
        return tsr_fail(why, "SSM_CONV: the transposed operand is not [C, T, n_seqs]");
    }
    if (p != nullptr) {
        p->concat = concat;
        p->state = st;
        p->x = x;
        p->dc = (uint32_t) st->ne[0] + 1u;
        p->C = (uint32_t) concat->ne[1];
        p->T = (uint32_t) tr->ne[0];
        p->ns = (uint32_t) concat->ne[2];
    }
    return true;
}

static bool tsr_conv_parts_of(const ggml_tensor * conv, tsr_conv_parts * p, std::string * why) {
    if (conv->type != GGML_TYPE_F32 || conv->src[1] == nullptr || conv->src[1]->type != GGML_TYPE_F32) {
        return tsr_fail(why, "SSM_CONV: F32 operands only");
    }
    tsr_conv_parts local;
    if (p == nullptr) {
        p = &local;
    }
    if (conv->src[0] != nullptr && conv->src[0]->op == GGML_OP_CONT) {
        tsr_conv_rep rp;
        if (!tsr_conv_rep_of_cont(conv->src[0], &rp, why)) {
            return false;
        }
        p->concat = rp.cols;
        p->state = nullptr;
        p->x = rp.x;
        p->dc = rp.n_conv + 1u;
        p->C = rp.C;
        p->T = rp.T;
        p->ns = 1;
        p->replay = true;
        p->cont = rp.cont;
    } else if (!tsr_conv_concat_ok(conv->src[0], p, why)) {
        return false;
    }
    const ggml_tensor * w = conv->src[1];
    if (w->ne[0] != (int64_t) p->dc || w->ne[1] != (int64_t) p->C || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        conv->ne[0] != (int64_t) p->C || conv->ne[1] != (int64_t) p->T || conv->ne[2] != (int64_t) p->ns || conv->ne[3] != 1 ||
        !ggml_is_contiguous(conv) || p->dc < 2 || p->dc > opl::sconv::D_CONV_MAX || (p->C & 15u) != 0) {
        return tsr_fail(why, "SSM_CONV shape: d_conv %u (2 .. %u), C %u (a multiple of 16), T %u, n_seqs %u", p->dc, (unsigned) opl::sconv::D_CONV_MAX, p->C, p->T, p->ns);
    }
    p->w = w;
    return true;
}

// The state CPY of the group: copies the last d_conv - 1 columns of the CONCAT's result (a view of it) into
// d_conv - 1 rows of C values per sequence of a state cache.
static bool tsr_conv_state_cpy_ok(const ggml_tensor * cpy, const ggml_tensor ** concat) {
    const ggml_tensor * v = cpy->src[0];
    if (cpy->op != GGML_OP_CPY || v == nullptr || v->op != GGML_OP_VIEW || v->view_src == nullptr ||
        v->view_src->op != GGML_OP_CONCAT || v->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * c = v->view_src;
    if (!tsr_conv_concat_ok(c, nullptr, nullptr)) {
        return false;
    }
    // d_conv - 1 columns of every channel row of the CONCAT: the last ones (the new state), or with rollback snapshots
    // (SW-83) the window that starts s tokens earlier: the first column is column T - s of the CONCAT (clamped to 0)
    const int64_t keep = v->ne[0];
    if (v->ne[1] != c->ne[1] || v->ne[2] != c->ne[2] || v->ne[3] != 1 || keep != c->src[0]->ne[0] || v->view_offs % 4 != 0 ||
        (int64_t) (v->view_offs / 4) + keep > c->ne[0] || (size_t) v->nb[1] != (size_t) c->nb[1] || v->nb[2] != c->nb[2] ||
        ggml_nelements(cpy) != ggml_nelements(v) || !ggml_is_contiguous(cpy)) {
        return false;
    }
    if (concat != nullptr) {
        *concat = c;
    }
    return true;
}

// The window of a conv group, at the CONCAT: recs[0] copies the n_seqs·(d_conv - 1) state rows into the CONCAT's
// result buffer, recs[1] the n_seqs·T token rows after them. *n = 2.
bool tsr_lower_conv_window(const tsr_build_env & env, bool probe, const ggml_tensor * concat, tsr_rec * recs, uint32_t * n,
                           std::string * why) {
    tsr_conv_parts p;
    if (!tsr_conv_concat_ok(concat, &p, why)) {
        return false;
    }
    if (!tsr_conv_state_in_device(env, concat) || !tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) ||
        !tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "CONCAT of a conv state: SSM_CONV or CPY is not in the booted image (%s) or the state cache is "
                        "not in Tesseract memory", env.image.c_str());
    }
    if ((p.C & 15u) != 0 || p.dc < 2 || p.dc > opl::sconv::D_CONV_MAX) {
        return tsr_fail(why, "CONCAT of a conv state: d_conv %u (2 .. %u), C %u (a multiple of 16)", p.dc, (unsigned) opl::sconv::D_CONV_MAX, p.C);
    }
    const uint32_t Lc = p.C / 16u;
    tsr_rows X;
    uint32_t wh = 0, sh = 0;
    if (!tsr_addr(env, probe, concat, "conv window", &wh, why) || !tsr_addr(env, probe, p.state, "state", &sh, why) ||
        !tsr_f32_rows(env, probe, p.x, "tokens", &X, why)) {
        return false;
    }
    const uint64_t nt = uint64_t(p.T) * p.ns;
    if (nt > 1 && (X.rows != nt || X.stride < Lc)) {
        return tsr_fail(why, "CONCAT of a conv state: the token rows are not a single run of T·n_seqs rows");
    }
    const uint32_t srows = (p.dc - 1u) * p.ns;
    recs[0] = tsr_rec();
    recs[0].kind = opl::K_CPY;
    recs[0].n_args = opl::cpy::NARGS;
    const opl::cpy_args w0{ wh, Lc, sh, Lc, Lc, srows };
    opl::put_args(w0, recs[0].args);
    recs[1] = tsr_rec();
    recs[1].kind = opl::K_CPY;
    recs[1].n_args = opl::cpy::NARGS;
    const opl::cpy_args w1{ wh + srows * Lc, Lc, X.h, nt > 1 ? X.stride : Lc, Lc, (uint32_t) nt };
    opl::put_args(w1, recs[1].args);
    *n = 2;
    for (uint32_t i = 0; i < 2; ++i) {
        if (!tsr_plan_ok(env, recs[i], why)) {
            return false;
        }
    }
    return true;
}

bool tsr_is_conv_window_cont(const ggml_tensor * node) {
    return tsr_conv_rep_of_cont(node, nullptr, nullptr);
}

// The CPY of the replay window's CONT (tsr_conv_rep): cols into conv_input, n_conv + T rows of C channels.
static bool tsr_lower_conv_rep_cont(const tsr_build_env & env, bool probe, const ggml_tensor * cont, tsr_rec * r, std::string * why) {
    tsr_conv_rep p;
    if (!tsr_conv_rep_of_cont(cont, &p, why)) {
        return false;
    }
    if (!tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) || !tsr_kind_in_image(env.kinds, opl::K_CPY) || tsr_foreign_buffer(env, p.w->src[0])) {
        return tsr_fail(why, "CONT of a conv window: SSM_CONV or CPY is not in the booted image (%s) or the conv cache is not in "
                        "Tesseract memory", env.image.c_str());
    }
    uint32_t dh = 0, sh = 0;
    if (!tsr_addr(env, probe, cont, "conv window", &dh, why) || !tsr_addr(env, probe, p.cols, "window columns", &sh, why)) {
        return false;
    }
    const uint32_t Lc = p.C / 16u;
    r->kind = opl::K_CPY;
    r->n_args = opl::cpy::NARGS;
    const opl::cpy_args w{ dh, Lc, sh, Lc, Lc, p.n_conv + p.T };
    opl::put_args(w, r->args);
    return true;
}

// The SSM_CONV record of the replay form: it reads the window from conv_input (the CONT's tensor; n_conv rows of history, then the
// T token rows) and writes the new state over the same lines (the commit is the window's own CPY).
static bool tsr_lower_conv_rep(const tsr_build_env & env, bool probe, const tsr_conv_parts & p, const ggml_tensor * conv,
                               const ggml_tensor * silu, tsr_rec * r, std::string * why) {
    if (!tsr_conv_state_in_device(env, p.concat) || tsr_foreign_buffer(env, p.w) || !tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "SSM_CONV: its conv cache or taps are in another backend's memory, or CPY is not in the booted image");
    }
    const ggml_tensor * out = silu != nullptr ? silu : conv;
    if (silu != nullptr && (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
                            !ggml_are_same_shape(silu, conv))) {
        return tsr_fail(why, "SSM_CONV + SILU: not a SILU of the convolution");
    }
    tsr_rows D;
    uint32_t win = 0, wh = 0;
    if (!tsr_out_rows(env, probe, out, "result", &D, why) || !tsr_addr(env, probe, p.cont, "conv window", &win, why) ||
        !tsr_addr(env, probe, p.w, "taps", &wh, why)) {
        return false;
    }
    const uint32_t Lc = p.C / 16u;
    if (p.T > 1 && (D.rows != (uint64_t) p.T || D.stride < Lc)) {
        return tsr_fail(why, "SSM_CONV: the token rows are not a single run of T rows");
    }
    namespace c = opl::sconv;
    r->kind = opl::K_SSM_CONV;
    r->n_args = c::NARGS;
    uint32_t * a = r->args;
    a[c::DST] = D.h; a[c::DST_TOKEN_STRIDE] = p.T > 1 ? D.stride : Lc;
    a[c::X] = win + (p.dc - 1u) * Lc; a[c::X_TOKEN_STRIDE] = Lc;
    a[c::STATE_IN] = win; a[c::STATE_OUT] = win; a[c::W] = wh;
    a[c::N_CH] = p.C; a[c::D_CONV] = p.dc; a[c::N_TOKENS] = p.T; a[c::N_SEQS] = 1u;
    a[c::FLAGS] = silu != nullptr ? c::FLAG_SILU : 0u;
    return true;
}

// The record of a conv group of the dim-0 form (the SSM_CONV node or the PLE convolution): the window of `p` (its CONCAT's result), the
// taps p.w, the state CPY `cpy` (nullptr in probe mode), the result rows of `out` or, given, `dst` (the device scratch of the PLE
// group), `silu` the SILU folded in.
static bool tsr_conv_group_record(const tsr_build_env & env, bool probe, const tsr_conv_parts & p, const ggml_tensor * out,
                                  const tsr_rows * dst, bool silu, const ggml_tensor * cpy, tsr_rec * r, std::string * why,
                                  const std::vector<const ggml_tensor *> * slots) {
    if (!probe && cpy == nullptr) {
        return tsr_fail(why, "SSM_CONV: no state CPY in the group (the record would not write the state)");
    }
    if (!tsr_conv_state_in_device(env, p.concat) || tsr_foreign_buffer(env, p.w)) {
        return tsr_fail(why, "SSM_CONV: its state cache or taps are in another backend's memory");
    }
    tsr_rows D;
    uint32_t win = 0, sout = 0, wh = 0;
    if (dst != nullptr) {
        D = *dst;
    } else if (!tsr_out_rows(env, probe, out, "result", &D, why)) {
        return false;
    }
    if (!tsr_addr(env, probe, p.concat, "conv window", &win, why) || !tsr_addr(env, probe, p.w, "taps", &wh, why)) {
        return false;
    }
    if (p.T * p.ns > 1 && D.rows != uint64_t(p.T) * p.ns) {
        return tsr_fail(why, "SSM_CONV: the token rows are not a single run of T·n_seqs rows");
    }
    const uint32_t Lc = p.C / 16u;
    if (p.T * p.ns > 1 && D.stride < Lc) {
        return tsr_fail(why, "SSM_CONV: overlapping result rows");
    }
    if (cpy != nullptr) {
        if (!tsr_conv_state_cpy_ok(cpy, nullptr) || cpy->src[0]->view_src != p.concat ||
            cpy->src[0]->view_offs != (size_t) ((p.concat->ne[0] - (int64_t) p.dc + 1) * 4) ||
            !tsr_addr(env, probe, cpy, "state cache", &sout, why)) {
            return tsr_fail(why, "SSM_CONV: the state CPY is not the CONCAT's last columns into a contiguous run of cache rows");
        }
        if (cpy->view_src != nullptr && (ggml_nelements(cpy) * 4) % TSR_LINE_BYTES != 0) {
            return tsr_fail(why, "SSM_CONV: the state cache run ends inside a line");
        }
    }
    namespace c = opl::sconv;
    r->kind = opl::K_SSM_CONV;
    r->n_args = c::NARGS;
    uint32_t * a = r->args;
    a[c::DST] = D.h; a[c::DST_TOKEN_STRIDE] = p.T * p.ns > 1 ? D.stride : Lc;
    a[c::X] = win + (p.dc - 1u) * p.ns * Lc; a[c::X_TOKEN_STRIDE] = Lc;      // the window: state rows, then token rows
    a[c::STATE_IN] = win; a[c::STATE_OUT] = sout; a[c::W] = wh;
    a[c::N_CH] = p.C; a[c::D_CONV] = p.dc; a[c::N_TOKENS] = p.T; a[c::N_SEQS] = p.ns;
    a[c::FLAGS] = silu ? c::FLAG_SILU : 0u;
    // Rollback snapshots (SW-83): the state after each of the last min(T, K) tokens, slot s being the d_conv - 1 window rows
    // from row T - s. Slot 0 is the record's own STATE_OUT; the others are CPY records from the window into the cache's groups.
    // A slot whose window starts at row 0 (s >= T) is the state before the ubatch: nothing reads it (the GATED_DELTA_NET's
    // slots stop at min(T, K) too), so it is not written.
    if (slots != nullptr && !probe) {
        for (const ggml_tensor * sc : *slots) {
            if (sc == cpy || sc == nullptr) {
                continue;
            }
            const uint32_t s_idx = (uint32_t) (sc->src[0]->view_offs / 4);
            if (s_idx == 0) {
                continue;
            }
            if (s_idx >= p.T) {
                return tsr_fail(why, "SSM_CONV: a state snapshot starts at or past the last window column");
            }
            if (!tsr_conv_state_cpy_ok(sc, nullptr) || sc->src[0]->view_src != p.concat) {
                return tsr_fail(why, "SSM_CONV: a state snapshot CPY is not a window of the CONCAT");
            }
            uint32_t dh = 0;
            if (!tsr_addr(env, probe, sc, "state cache", &dh, why)) {
                return false;
            }
            const uint32_t cell_lines = (p.dc - 1u) * Lc;
            if (sc->view_src == nullptr || (uint64_t) sc->view_src->nb[1] != (uint64_t) cell_lines * TSR_LINE_BYTES) {
                return tsr_fail(why, "SSM_CONV: the state cache rows are not d_conv - 1 rows of C channels");
            }
            const uint32_t srows = (p.dc - 1u) * p.ns;
            for (uint32_t q = 0; q < p.ns; ++q) {
                const uint32_t c1 = s_idx < p.dc - 1u ? p.dc - 1u - s_idx : 0u, c2 = (p.dc - 1u) - c1;
                for (int part = 0; part < 2; ++part) {
                    const uint32_t rows = part == 0 ? c1 : c2;
                    if (rows == 0) {
                        continue;
                    }
                    const uint32_t src = part == 0 ? win + (q * (p.dc - 1u) + s_idx) * Lc
                                                   : win + (srows + q * p.T + (c1 > 0 ? 0u : s_idx - (p.dc - 1u))) * Lc;
                    const uint32_t dst = dh + q * cell_lines + (part == 0 ? 0u : c1 * Lc);
                    tsr_rec cr;
                    cr.kind = opl::K_CPY;
                    cr.n_args = opl::cpy::NARGS;
                    const opl::cpy_args w{ dst, Lc, src, Lc, Lc, rows };
                    opl::put_args(w, cr.args);
                    if (!tsr_plan_ok(env, cr, why)) {
                        return false;
                    }
                    r->more.push_back(cr);
                }
            }
        }
    }
    return true;
}

// The fused record. conv: the SSM_CONV node; silu: the SILU node that follows it (or nullptr); cpy: the state
// CPY node (or nullptr in probe mode, supports_op asks the SSM_CONV alone).
bool tsr_lower_conv_group(const tsr_build_env & env, bool probe, const ggml_tensor * conv, const ggml_tensor * silu,
                          const ggml_tensor * cpy, tsr_rec * r, std::string * why, const std::vector<const ggml_tensor *> * slots) {
    tsr_conv_parts p;
    if (!tsr_conv_parts_of(conv, &p, why)) {
        return false;
    }
    if (p.replay) {
        return tsr_lower_conv_rep(env, probe, p, conv, silu, r, why);
    }
    const ggml_tensor * out = silu != nullptr ? silu : conv;
    if (silu != nullptr && (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
                            !ggml_are_same_shape(silu, conv))) {
        return tsr_fail(why, "SSM_CONV + SILU: not a SILU of the convolution");
    }
    return tsr_conv_group_record(env, probe, p, out, nullptr, silu != nullptr, cpy, r, why, slots);
}

bool tsr_lower_gdn_group(const tsr_build_env & env, const ggml_tensor * node, const ggml_tensor * cpy, bool in_place, tsr_rec * out,
                         std::string * why) {
    *out = tsr_rec();
    if (!tsr_lower_gdn_slots(env, false, node, cpy, in_place, out, why)) {
        return false;
    }
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    if (!tsr_plan_ok(env, *out, why)) {
        return false;
    }
    for (const tsr_rec & m : out->more) {
        if (!tsr_plan_ok(env, m, why)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Qwen4's indexer (SW-124 to SW-126): the stores into the index cache and the pooling of the new pools, the score and the selection of a
// k-pool layer. The matcher (tsr-qsa-match.h) knows the graph of llama.cpp's build_qsa_sel; this is supports_op's side of it and the lowering.
// ---------------------------------------------------------------------------------------------

tsr_qsa_set tsr_qsa_set_of(const tsr_qsa_region & r, bool full) {
    tsr_qsa_set s;
    s.full = full;
    s.pos = r.new_pool_pos;
    s.pool_cells = r.pool_cells;
    s.pool_idxs = r.pool_idxs;
    s.pool_mask = r.pool_mask;
    s.tail_idxs = r.tail_idxs;
    s.new_pool_pos = r.imrope ? r.new_pool_pos : nullptr;
    s.new_pool_idxs = r.new_pool_idxs;
    s.k_idxs = r.k_idxs;
    s.cache = r.cache;
    s.T = r.T;
    s.n_kv = r.n_kv;
    s.n_pool = r.n_pool;
    s.n_new = r.n_new;
    s.K = r.K;
    return s;
}

bool tsr_qsa_full(const tsr_build_env & env, uint32_t T) {
    return T >= 1 && T <= env.cfg.t_max;
}

static tsr_kenv tsr_kenv_of(const tsr_build_env & env) {
    tsr_kenv k;
    k.cfg = env.cfg;
    k.pl = env.pl;
    k.num_ch = env.num_ch;
    k.kinds = env.kinds;
    k.image = env.image;
    return k;
}

// The index cache `cache_idx_k_l<n>` that t is, or is a view of.
static const ggml_tensor * tsr_idx_cache_of(const ggml_tensor * t) {
    for (; t != nullptr; t = t->view_src) {
        if (strncmp(t->name, "cache_idx_k_l", 13) == 0) {
            return t;
        }
    }
    return nullptr;
}

// The index cache the pooling chain at `t` reads: the first sources down to the GET_ROWS of the members (a view of the cache's key half).
static const ggml_tensor * tsr_pool_chain_cache(const ggml_tensor * t) {
    for (int depth = 0; t != nullptr && depth < 24; ++depth) {
        if (t->op == GGML_OP_GET_ROWS) {
            return tsr_idx_cache_of(t->src[0]);
        }
        t = t->src[0];
    }
    return nullptr;
}

// The index cache of the score chain: the pooled keys (the GET_ROWS under the score's second operand).
static const ggml_tensor * tsr_score_cache(const ggml_tensor * li) {
    const ggml_tensor * p = li != nullptr && li->op == GGML_OP_LIGHTNING_INDEXER ? li->src[1] : nullptr;
    while (p != nullptr && (p->op == GGML_OP_RESHAPE || p->op == GGML_OP_VIEW) && p->src[0] != nullptr) {
        p = p->src[0];
    }
    return p != nullptr && p->op == GGML_OP_GET_ROWS ? tsr_idx_cache_of(p->src[0]) : nullptr;
}

// The geometry of the planes of an index cache: RAW (V layout) and MEM (K layout), E = 128 each (AT-23). Probe mode: from the cache's shape.
static bool tsr_qsa_planes(const tsr_build_env & env, bool probe, const ggml_tensor * cache, tsr_k_kv * kv, uint32_t * raw, uint32_t * mem,
                           std::string * why) {
    if (probe) {
        tsr_kv_shape s;
        if (!env.kv_probe || !env.kv_probe(cache, &s) || !s.idx) {
            return tsr_fail(why, "index cache '%s' is not a cache_idx_k_l<n> that a Tesseract KV buffer holds", cache->name);
        }
        if (s.n_stream != 1) {
            return tsr_fail(why, "index cache '%s': %u KV streams (M7: one, SW §8 R10)", cache->name, s.n_stream);
        }
        *raw = *mem = 0;
        return tsr_k_kv_geom(128u, s.kv_size, env.num_ch, kv, why);
    }
    tsr_kv_view v;
    if (!env.kv_view || !env.kv_view(cache, &v) || v.plane == nullptr || v.mem == nullptr) {
        return tsr_fail(why, "index cache '%s' is not a placed index cache of a Tesseract KV buffer", cache->name);
    }
    if (v.t != nullptr && v.t->shape.n_stream != 1) {
        return tsr_fail(why, "index cache '%s': %u KV streams (M7: one, SW §8 R10)", cache->name, v.t->shape.n_stream);
    }
    kv->E = 128u;
    kv->C = env.num_ch;
    kv->LG = v.plane->geom.LG;
    kv->bytes = v.plane->bytes;
    *raw = v.plane->base_beat();
    *mem = v.mem->base_beat();
    return true;
}

// The shapes of the worst graph a context of this cache can build: the probe at T = T_MAX tokens, the reserve at the longest ubatch (the pool-only
// form takes any number of tokens in records of tsr_qsa_pool_chunk() tokens, so one such record is the worst), n_new up to one new pool per four cells, n_kv = the cells of the cache, G up to 8 heads.
// A cache whose worst shape the planners refuse stays on the host (patch 0003), and no later graph is bigger.
static bool tsr_qsa_shapes_ok(const tsr_build_env & env, const tsr_k_kv & kv, uint32_t kv_size, std::string * why) {
    namespace q = tsr::plan::qsa;
    const tsr_kenv ke = tsr_kenv_of(env);
    const uint32_t n_pool_max = (kv_size + 3u) / 4u, n_pool = (n_pool_max + 1u + 63u) / 64u * 64u;
    tsr_kd_qsa_score s{};
    s.kraw = { 0u, 8u };
    s.qidx = { 0u, 8u * 8u };
    s.score = { 0u, q::score_row_lines(kv_size) };
    s.kv = kv;
    s.kidx_src = 0u;
    s.pdesc_src = 0u;
    s.newp = s.newpos = s.knorm_w = 0u;
    s.n_new = n_pool_max;
    s.n_dims = 64u;
    s.n_kv = kv_size;
    s.T = std::max<uint32_t>(1u, env.cfg.t_max);
    s.G = 8u;
    tsr_rec r;
    if (!tsr_k_qsa_score(ke, s, &r, why)) {
        return false;
    }
    s.pool_only = true;
    s.T = tsr_qsa_pool_chunk();           // a longer ubatch is lowered as records of this many tokens (tsr_qsa_lower)
    if (!tsr_k_qsa_score(ke, s, &r, why)) {
        return false;
    }
    tsr_kd_qsa_select e{};
    e.mask = { 0u, q::score_lines(kv_size) };
    e.score = { 0u, q::score_row_lines(kv_size) };
    e.pdesc_src = e.pool_idxs = e.pool_cells = 0u;
    e.k = 1u;
    e.n_kv = kv_size;
    e.T = std::max<uint32_t>(1u, env.cfg.t_max);
    e.n_pool = n_pool;
    return tsr_k_qsa_select(ke, e, &r, why);
}

// supports_op for one cache and its planes: the kinds are in the image, the cache is a placed (or placeable) index cache on the device, and the
// worst shape of a context plans.
static bool tsr_qsa_cache_ok(const tsr_build_env & env, const ggml_tensor * cache, std::string * why) {
    if (!tsr_kind_in_image(env.kinds, opl::K_QSA_SCORE) || !tsr_kind_in_image(env.kinds, opl::K_QSA_SELECT)) {
        return tsr_fail(why, "kind QSA_SCORE or QSA_SELECT is not in the booted image (%s)", env.image.c_str());
    }
    if (cache->ne[1] <= 0 || cache->ne[1] > (int64_t) UINT32_MAX || tsr_foreign_buffer(env, cache)) {
        return tsr_fail(why, "index cache '%s' is not in a Tesseract buffer", cache->name);
    }
    tsr_k_kv kv;
    uint32_t raw = 0, mem = 0;
    return tsr_qsa_planes(env, true, cache, &kv, &raw, &mem, why) && tsr_qsa_shapes_ok(env, kv, (uint32_t) cache->ne[1], why);
}

// supports_op for the nodes of the indexer that no record of their own runs (tsr_qsa_match names them): the stores into the index cache, the
// gathers of its rows, the rotation of the pooled key, and the score, the top-k and the selection. The first three are the same in both forms
// (the pool-only form keeps the pooling on the device); the other three are device nodes only for a ubatch of at most T_MAX tokens, so an
// op of more tokens stays on the CPU. Each is accepted by its producers; the group (tsr_build_fusion) takes them at graph_compute, and one it
// did not take cannot be lowered: the cache's planes were placed on the device because the probe said yes (patch 0003).
static bool tsr_qsa_node_probe(const tsr_build_env & env, const ggml_tensor * node, bool * handled, std::string * why) {
    *handled = false;
    const ggml_tensor * cache = nullptr;
    uint32_t T = 0;
    bool needs_full = false;
    switch (node->op) {
        case GGML_OP_SET_ROWS:
            cache = tsr_idx_cache_of(node->src[2] != nullptr ? node->src[2] : node->view_src);
            break;
        case GGML_OP_GET_ROWS:
            cache = tsr_idx_cache_of(node->src[0]);
            break;
        case GGML_OP_ROPE:
            if (node->src[1] == nullptr || strstr(node->src[1]->name, "new_pool_pos") == nullptr) return false;
            cache = tsr_pool_chain_cache(node->src[0]);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            cache = tsr_score_cache(node);
            T = (uint32_t) node->ne[1];
            needs_full = true;
            break;
        case GGML_OP_TOP_K:
            cache = tsr_score_cache(node->src[0]);
            T = (uint32_t) node->ne[1];
            needs_full = true;
            break;
        case GGML_OP_TOP_K_MASK:
            cache = tsr_score_cache(node->src[2]);
            T = (uint32_t) node->ne[1];
            needs_full = true;
            break;
        default:
            return false;
    }
    if (cache == nullptr) {
        return false;
    }
    *handled = true;
    if (needs_full && !tsr_qsa_full(env, T)) {
        return tsr_fail(why, "%s of %u tokens: the device selects for at most T_MAX = %u tokens, the CPU runs the indexer of a longer ubatch",
                        ggml_op_desc(node), T, env.cfg.t_max);
    }
    if (node->op == GGML_OP_TOP_K_MASK && (node->ne[0] <= 0 || node->ne[0] > (int64_t) tsr::plan::qsa::N_KV_MAX)) {
        return tsr_fail(why, "TOP_K_MASK of %lld cells: QSA_SELECT takes at most %u", (long long) node->ne[0], tsr::plan::qsa::N_KV_MAX);
    }
    return tsr_qsa_cache_ok(env, cache, why);
}

bool tsr_lower_qsa(const tsr_build_env & env, bool probe, const tsr_qsa_group & grp, tsr_rec * score, tsr_rec * sel, std::string * why) {
    const tsr_qsa_region & r = grp.r;
    *score = tsr_rec();
    *sel = tsr_rec();
    tsr_qsa_dev dev;
    tsr_qsa_areas A;
    const uint32_t n_pool = grp.pool_only ? 0u : r.n_pool;
    if (probe) {
        A.pdesc = A.score = A.mask = A.msum = 0u;
        const tsr_qsa_layout L = tsr_qsa_layout_of(r.T, r.n_kv, n_pool, r.n_new, !grp.pool_only);
        A.score_stride = L.score_stride;
        A.mask_stride = L.mask_stride;
    } else if (!env.qsa_area || !env.qsa_area(r.T, r.n_kv, n_pool, r.n_new, !grp.pool_only, &A)) {
        return tsr_fail(why, "no device area for the indexer records (%u tokens, %u cells)", r.T, r.n_kv);
    }
    // The inputs the records read and the raw keys are read from the area: ggml-alloc may give their memory to another tensor once the
    // absorbed nodes that read them have run, and the records run later (the backend copies them before the launch, tsr-qsa.h)
    dev.addr = [&](const ggml_tensor * t, uint32_t * h) {
        if (!probe) {
            const ggml_tensor * mine[] = { r.new_pool_idxs, r.new_pool_pos, r.pool_cells, r.pool_idxs, r.k_raw };
            const uint32_t to[] = { A.newp, A.newpos, A.pcells, A.pidxs, A.kraw };
            for (int i = 0; i < 5; ++i) {
                if (t == mine[i]) {
                    *h = to[i];
                    return true;
                }
            }
        }
        return tsr_addr(env, probe, t, t->name, h, nullptr);
    };
    if (r.k_raw->nb[1] != 4 * 128) {
        return tsr_fail(why, "the raw keys '%s' are not dense rows of 128 values", r.k_raw->name);
    }
    if (!tsr_qsa_planes(env, probe, r.cache, &dev.kv, &dev.raw_plane, &dev.mem_plane, why)) {
        return false;
    }
    if (probe) {
        if (!tsr_index_input(env, true, r.k_idxs, GGML_TYPE_I64, r.T, "cell indices", &dev.kidx_src, why)) {
            return false;
        }
    } else {
        dev.kidx_src = A.kidx;
    }
    // the preload entries of the records alone (as in a list cut just before them): the cell indices and the descriptor
    const uint32_t T_rec = grp.pool_only ? std::min(r.T, tsr_qsa_pool_chunk()) : r.T;       // the pool-only form takes a long ubatch in records of this many tokens
    const uint64_t pre = ((uint64_t) opl::PRE_KVIDX_BYTES * T_rec + opl::PRE_ALIGN - 1) / opl::PRE_ALIGN +
                         ((uint64_t) (grp.pool_only ? 4u * opl::PDESC_HDR_WORDS : opl::pdesc_bytes(r.T)) + opl::PRE_ALIGN - 1) / opl::PRE_ALIGN;
    if (pre > opl::PRE_MAX_LINES) {
        return tsr_fail(why, "the indexer of %u tokens: its cell indices and descriptor need %llu preload lines (at most %u): use a smaller -ub", r.T,
                        (unsigned long long) pre, opl::PRE_MAX_LINES);
    }
    dev.pdesc_src = A.pdesc;
    dev.score = { A.score, A.score_stride };
    dev.mask = { A.mask, A.mask_stride };
    dev.pool_only = grp.pool_only;
    return tsr_qsa_lower(tsr_kenv_of(env), r, dev, score, sel, why);
}

// The CPY record that copies the raw keys into the area, at the first absorbed node that reads them
bool tsr_lower_qsa_kraw(const tsr_build_env & env, bool probe, const tsr_qsa_group & grp, tsr_rec * out, std::string * why) {
    const tsr_qsa_region & r = grp.r;
    *out = tsr_rec();
    tsr_rows S;
    if (!tsr_f32_rows(env, probe, r.k_raw, "raw keys", &S, why)) {
        return false;
    }
    tsr_qsa_areas A;
    if (probe) {
        A.kraw = 0u;
    } else if (!env.qsa_area || !env.qsa_area(r.T, r.n_kv, grp.pool_only ? 0u : r.n_pool, r.n_new, !grp.pool_only, &A)) {
        return tsr_fail(why, "no device area for the indexer records (%u tokens, %u cells)", r.T, r.n_kv);
    }
    out->kind = opl::K_CPY;
    out->n_args = opl::cpy::NARGS;
    const opl::cpy_args w{ A.kraw, tsr::plan::qsa::ROW_LINES, S.h, S.stride, tsr::plan::qsa::ROW_LINES, (uint32_t) S.rows };
    opl::put_args(w, out->args);
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return tsr_plan_ok(env, *out, why);
}

// The groups of a graph. A pooled store that no group takes is refused with the matcher's reason (graph_compute stops there: the cache lives on
// the device, so no other backend can take the store).
static void tsr_qsa_find_groups(const tsr_build_env & env, const ggml_cgraph * cg, tsr_fusion * f) {
    const int n = cg->n_nodes;
    std::vector<char> taken((size_t) n, 0);
    ggml_cgraph * g = const_cast<ggml_cgraph *>(cg);
    const auto free_region = [&](const tsr_qsa_region & r, std::initializer_list<int> heads) {
        for (int k : r.absorbed) {
            if (std::find(heads.begin(), heads.end(), k) != heads.end()) continue;
            if (f->into[k] >= 0 || f->with[k] >= 0 || taken[k]) return false;
        }
        return true;
    };
    if (!tsr_kind_in_image(env.kinds, opl::K_QSA_SCORE)) {
        return;
    }
    // the full form: at the TOP_K_MASK of a ubatch of at most T_MAX tokens
    if (tsr_kind_in_image(env.kinds, opl::K_QSA_SELECT)) {
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * node = cg->nodes[i];
            if (node->op != GGML_OP_TOP_K_MASK || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !tsr_qsa_full(env, (uint32_t) node->ne[1])) {
                continue;
            }
            tsr_qsa_group grp;
            std::string why;
            if (!tsr_qsa_match(g, i, &grp.r, &why)) {
                f->qsa_refused.push_back({ i, why });
                continue;
            }
            int li = -1;
            for (int k : grp.r.absorbed) {
                if (cg->nodes[k]->op == GGML_OP_LIGHTNING_INDEXER) li = k;
            }
            if (li < 0 || !free_region(grp.r, { li, i })) {
                f->qsa_refused.push_back({ i, "a node of the region belongs to another group" });
                continue;
            }
            grp.head_score = li;
            grp.head_sel = i;
            for (int k : grp.r.absorbed) {         // the first absorbed node that reads the raw keys (graph order)
                if (grp.kraw_at < 0 && (cg->nodes[k]->src[0] == grp.r.k_raw || cg->nodes[k]->src[1] == grp.r.k_raw)) grp.kraw_at = k;
            }
            tsr_rec a, b;
            if (grp.kraw_at < 0 || !tsr_lower_qsa(env, true, grp, &a, &b, &why)) {
                if (grp.kraw_at < 0) why = "no node of the region reads the raw keys";
                f->qsa_refused.push_back({ i, why });
                continue;
            }
            const int32_t gi = (int32_t) f->qsas.size();
            f->qsa_score_of[li] = f->qsa_sel_of[i] = gi;
            f->qsa_kraw_of[grp.kraw_at] = gi;
            for (int k : grp.r.absorbed) {
                taken[k] = 1;
                if (k != li && k != i) f->into[k] = i;
            }
            f->qsas.push_back(std::move(grp));
            f->n_pairs++;
        }
    }
    // the pool-only form: at a pooled store no full group took, in a ubatch of more tokens than T_MAX
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * node = cg->nodes[i];
        if (node->op != GGML_OP_SET_ROWS || node->view_src == nullptr || node->view_offs != 136 || taken[i] || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            tsr_idx_cache_of(node->view_src) == nullptr) {
            continue;
        }
        tsr_qsa_group grp;
        std::string why;
        if (!tsr_qsa_match_pool(g, i, &grp.r, &why)) {
            f->qsa_refused.push_back({ i, why });
            continue;
        }
        if (tsr_qsa_full(env, grp.r.T)) {
            f->qsa_refused.push_back({ i, "the layer's TOP_K_MASK did not form a group (when it is in another split of the graph: a node that the device does not run lies between the "
                                  "pooled store and the mask, as the attention rotation's CPU products do: LLAMA_ATTN_ROT_DISABLE=1 turns that rotation off)" });
            continue;
        }
        if (!free_region(grp.r, { i })) {
            f->qsa_refused.push_back({ i, "a node of the region belongs to another group" });
            continue;
        }
        grp.pool_only = true;
        grp.head_score = i;
        for (int k : grp.r.absorbed) {
            if (grp.kraw_at < 0 && (cg->nodes[k]->src[0] == grp.r.k_raw || cg->nodes[k]->src[1] == grp.r.k_raw)) grp.kraw_at = k;
        }
        if (grp.kraw_at < 0) {
            f->qsa_refused.push_back({ i, "no node of the region reads the raw keys" });
            continue;
        }
        tsr_rec a, b;
        if (!tsr_lower_qsa(env, true, grp, &a, &b, &why)) {
            f->qsa_refused.push_back({ i, why });
            continue;
        }
        const int32_t gi = (int32_t) f->qsas.size();
        f->qsa_score_of[i] = gi;
        f->qsa_kraw_of[grp.kraw_at] = gi;
        for (int k : grp.r.absorbed) {
            taken[k] = 1;
            if (k != i) f->into[k] = i;
        }
        f->qsas.push_back(std::move(grp));
        f->n_pairs++;
    }
    // the pooled keys the CPU's indexer reads: the GET_ROWS of the cache's pooled half (byte 136) that no full group absorbed (it may lie in another
    // split than the stores; the stores of an earlier split have run). The host fills its result after the launch.
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * x = cg->nodes[j];
        if (x->op == GGML_OP_GET_ROWS && !taken[j] && (x->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && x->src[0] != nullptr && x->src[0]->view_src != nullptr &&
            x->src[0]->view_offs == 136 && tsr_idx_cache_of(x->src[0]) != nullptr) {
            f->qsa_gathers.push_back(j);
        }
    }
}

bool tsr_lower_m7(const tsr_build_env & env, bool probe, const ggml_tensor * node, const ggml_tensor * fused, tsr_rec * out,
                  std::string * why) {
    *out = tsr_rec();
    bool ok = false;
    if (node->op == GGML_OP_MUL_MAT_ID) {
        if (probe) {
            return tsr_lower_mul_mat_id(env, true, node, nullptr, nullptr, out, why);
        }
    } else {                                      // the MoE chains: probe = supports_op's answer; build: a member the fusion did not take
        bool handled = false;
        std::string ignore;
        const bool r = tsr_moe_probe(env, node, &handled, probe ? why : &ignore);
        if (handled && probe) {
            return r;
        }
        if (handled) {
            return tsr_fail(why, "op %s belongs to a MoE routing or scale chain that did not fuse into one record (the graph differs "
                                 "from llama.cpp's build_moe_ffn: docs/design/06-software-verification.md SW-64)", ggml_op_desc(node));
        }
    }
    {                                             // the members of the PLE gate chain that have no record of their own (SW-123)
        bool handled = false;
        std::string ignore;
        const bool r = tsr_ple_member_probe(env, node, probe, &handled, probe ? why : &ignore);
        if (handled && probe) {
            return r;
        }
        if (handled) {
            return tsr_fail(why, "op %s belongs to a PLE gate chain that did not fuse into one record (the graph differs from llama.cpp's "
                                 "build_ple: docs/design/06-software-verification.md SW-123)", ggml_op_desc(node));
        }
    }
    {                                             // the nodes of the hyper-connection chains at T > 1 that no record of their own runs (SW-127)
        bool handled = false;
        std::string ignore;
        const bool r = tsr_hc_member_probe(env, node, &handled, probe ? why : &ignore);
        if (handled && probe) {
            return r;
        }
        if (handled) {
            return tsr_fail(why, "op %s belongs to a hyper-connection chain at more than one token that did not fuse into one record (the graph "
                                 "differs from llama.cpp's build_hc_mix / build_hc_combine: docs/design/06-software-verification.md SW-127)", ggml_op_desc(node));
        }
    }
    {                                             // the nodes of a k-pool layer's indexer that no record of their own runs (SW-125, SW-126)
        bool handled = false;
        std::string ignore;
        const bool r = tsr_qsa_node_probe(env, node, &handled, probe ? why : &ignore);
        if (handled && probe) {
            return r;
        }
        if (handled) {
            return tsr_fail(why, "op %s ('%s') belongs to the indexer of a k-pool layer that did not form a QSA group (the graph differs from "
                                 "llama.cpp's build_qsa_sel: docs/design/06-software-verification.md SW-125)", ggml_op_desc(node), node->name);
        }
    }
    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:            ok = tsr_lower_ew(env, probe, node, out, why); break;
        case GGML_OP_SCALE:          ok = tsr_lower_scale(env, probe, node, out, why); break;
        case GGML_OP_RMS_NORM:       ok = tsr_lower_rms(env, probe, node, fused, out, why); break;
        case GGML_OP_GLU:            ok = tsr_lower_glu(env, probe, node, out, why); break;
        case GGML_OP_ROPE:           ok = tsr_lower_rope(env, probe, node, out, why); break;
        case GGML_OP_GET_ROWS:       ok = tsr_lower_get_rows(env, probe, node, out, why); break;
        case GGML_OP_SET_ROWS:       ok = tsr_lower_set_rows(env, probe, node, out, why); break;
        case GGML_OP_FLASH_ATTN_EXT: ok = tsr_lower_fa(env, probe, node, out, why); break;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            if (node->op == GGML_OP_CONT && tsr_conv_rep_of_cont(node, nullptr, nullptr)) {   // the window of the replay conv (SW-113)
                ok = tsr_lower_conv_rep_cont(env, probe, node, out, why);
            } else {
                ok = tsr_lower_cpy(env, probe, node, out, why);
            }
            break;
        case GGML_OP_UNARY:          ok = tsr_lower_unary(env, probe, node, out, why); break;
        case GGML_OP_FILL:           ok = tsr_lower_fill(env, probe, node, out, why); break;
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_PRE:    ok = tsr_lower_dsv4_node(env, probe, node, out, why); break;
        case GGML_OP_MUL_MAT_ID:
            return tsr_fail(why, "MUL_MAT_ID is lowered with its weights by the backend (tsr_lower_mul_mat_id)");
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_DIV:
            return tsr_fail(why, "op %s belongs to a MoE routing or scale chain that did not fuse into one record (the graph differs "
                                 "from llama.cpp's build_moe_ffn: docs/design/06-software-verification.md SW-64)", ggml_op_desc(node));
        case GGML_OP_REPEAT:
            if (node->ne[0] == 1) {       // the MoE chain's scale (tsr_moe_probe took the one that fuses)
                return tsr_fail(why, "op REPEAT belongs to a MoE scale chain that did not fuse into one record (the graph differs "
                                     "from llama.cpp's build_moe_ffn: docs/design/06-software-verification.md SW-64)");
            }
            ok = tsr_lower_repeat(env, probe, node, out, why);
            break;
        case GGML_OP_CONCAT:         ok = tsr_lower_concat(env, probe, node, out, why); break;
        case GGML_OP_GATED_DELTA_NET:
            if (tsr_gdn_is_replay(node)) {
                tsr_gdn_replay_recs rr;
                ok = tsr_lower_gdn_replay(env, probe, node, fused, env.gdn_slot, &rr, why);
                if (ok) {
                    std::vector<tsr_rec> all = rr.pre;
                    all.insert(all.end(), rr.a.begin(), rr.a.end());
                    all.push_back(rr.b);
                    *out = all[0];
                    out->more.assign(all.begin() + 1, all.end());
                }
            } else {
                ok = tsr_lower_gdn_slots(env, probe, node, fused, true, out, why);
            }
            break;
        case GGML_OP_SSM_CONV:       ok = tsr_lower_conv_group(env, probe, node, nullptr, nullptr, out, why); break;
        default:
            return tsr_fail(why, "op %s has no device kind", ggml_op_desc(node));
    }
    if (ok && !tsr_kind_in_image(env.kinds, out->kind)) {   // SW §6.9: a kind the booted image lacks
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return ok && tsr_plan_ok(env, *out, why);
}

static bool tsr_ple_conv_parts_of(const ggml_tensor * mm, tsr_conv_parts * p, std::string * why);
static bool tsr_ple_tail_ok(const ggml_tensor * mm, const ggml_tensor * cont, const ggml_tensor * silu, std::string * why);

bool tsr_build_supports(const tsr_build_env & env, const ggml_tensor * op, std::string * why) {
    if (tsr_node_is_noop(op)) {
        return true;
    }
    if (ggml_is_empty(op)) {
        return true;     // an empty node (llama.cpp's recurrent-state copies of zero rows) does nothing; graph_compute skips it
    }
    if (op->op == GGML_OP_DUP) {
        return tsr_fail(why, "DUP stays on the CPU (SW §8 R1)");
    }
    if ((env.pl.caps == 0 && op->op != GGML_OP_MUL_MAT_ID) || env.pl.num_ch == 0) {
        return tsr_fail(why, "the device configuration has no VU / AT parameters");
    }
    // The two nodes of an SSM_CONV group that have no record of their own (the group is the SSM_CONV's):
    // the CONCAT of the conv state with the tokens and the CPY of its last columns into the state cache.
    if (op->op == GGML_OP_CONCAT && tsr_conv_concat_ok(op, nullptr, nullptr) && tsr_conv_state_is_cache(op)) {
        if (tsr_conv_state_is_ple(op) && op->src[0]->ne[0] + 1 != (int64_t) TSR_PLE_DCONV) {
            return tsr_fail(why, "CONCAT of the PLE history: d_conv %lld, the PLE convolution is %u", (long long) op->src[0]->ne[0] + 1,
                            TSR_PLE_DCONV);
        }
        tsr_rec recs[2];
        uint32_t nr = 0;
        return tsr_lower_conv_window(env, true, op, recs, &nr, why);
    }
    // The state CPY of a conv group (SW-120): the device takes it only when its CONCAT is a window the group's records fill (the state
    // is a recurrent cache, d_conv and C in the record's range), so the CPY is never left to run on a window that no record wrote.
    if (op->op == GGML_OP_CPY) {
        const ggml_tensor * c = nullptr;
        if (tsr_conv_state_cpy_ok(op, &c)) {
            if (!tsr_conv_state_is_cache(c) || c->src[0]->ne[0] + 1 > (int64_t) opl::sconv::D_CONV_MAX || (c->ne[1] & 15) != 0 ||
                (tsr_conv_state_is_ple(c) && c->src[0]->ne[0] + 1 != (int64_t) TSR_PLE_DCONV)) {
                return tsr_fail(why, "conv state CPY: its CONCAT is not the window of a conv group the device runs (d_conv %lld, at most %u; "
                                     "C %lld, a multiple of 16)", (long long) c->src[0]->ne[0] + 1, (unsigned) opl::sconv::D_CONV_MAX,
                                (long long) c->ne[1]);
            }
            return (tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) && !tsr_foreign_buffer(env, op)) ||
                   tsr_fail(why, "conv state CPY: SSM_CONV is not in the booted image (%s) or the cache is not in Tesseract memory",
                            env.image.c_str());
        }
    }
    // The PLE convolution (SW-120): its MUL_MAT is the group's anchor, its IM2COL and CONT have no record.
    if (op->op == GGML_OP_MUL_MAT && tsr_is_ple_conv_weight(op->src[0])) {
        const ggml_tensor * x = op->src[1];
        if (x != nullptr && x->op == GGML_OP_NONE && x->buffer == nullptr && (x->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
            // llama.cpp's placement probe of the weight (weight_buft_supported): the MUL_MAT of the weight and an F32 leaf [4, 512, C]
            return (x->type == GGML_TYPE_F32 && x->ne[0] == op->src[0]->ne[0] && x->ne[2] == op->src[0]->ne[2] &&
                    tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) && tsr_kind_in_image(env.kinds, opl::K_CPY)) ||
                   tsr_fail(why, "PLE convolution weight: SSM_CONV or CPY is not in the booted image (%s)", env.image.c_str());
        }
        tsr_rec r, hop;
        bool hopped = false;
        return tsr_lower_ple_conv(env, true, op, nullptr, nullptr, nullptr, &r, &hop, &hopped, why);
    }
    if (op->op == GGML_OP_IM2COL || (op->op == GGML_OP_CONT && op->src[0] != nullptr && op->src[0]->op == GGML_OP_PERMUTE &&
                                      op->src[0]->src[0] != nullptr && tsr_is_ple_conv_weight(op->src[0]->src[0]->src[0]))) {
        // the IM2COL: the one the PLE convolution's MUL_MAT reads, over the window of a recurrent cache; the CONT: the result of that MUL_MAT
        const ggml_tensor * mm = nullptr;
        tsr_conv_parts p;
        if (op->op == GGML_OP_CONT) {
            mm = op->src[0]->src[0];
            tsr_rec r, hop;
            bool hopped = false;
            return tsr_ple_tail_ok(mm, op, nullptr, why) && tsr_lower_ple_conv(env, true, mm, nullptr, nullptr, nullptr, &r, &hop, &hopped, why);
        }
        const ggml_tensor * pad = op->src[1];
        const ggml_tensor * concat = pad != nullptr && pad->op == GGML_OP_RESHAPE ? pad->src[0] : nullptr;
        int32_t ip[7];
        memcpy(ip, op->op_params, sizeof(ip));
        if (concat == nullptr || !tsr_conv_concat_ok(concat, &p, nullptr) || !tsr_conv_state_is_cache(concat) || p.dc != TSR_PLE_DCONV ||
            ip[0] != 1 || ip[1] != 0 || ip[2] != 0 || ip[3] != 0 || ip[4] != TSR_PLE_DIL || ip[5] != 0 || ip[6] != 0 ||
            op->type != GGML_TYPE_F32 || op->src[0] == nullptr || op->src[0]->ne[0] != TSR_PLE_KERN || op->src[0]->ne[1] != 1) {
            return tsr_fail(why, "IM2COL is not the dilated 1-D window of the PLE convolution (%d taps at dilation %d over a recurrent cache)",
                            (int) TSR_PLE_KERN, (int) TSR_PLE_DIL);
        }
        tsr_rec recs[2];
        uint32_t nr = 0;
        return tsr_lower_conv_window(env, true, concat, recs, &nr, why);
    }
    // llama.cpp asks, before it places an SSM_CONV weight, whether the device runs ggml_ssm_conv(conv_x, w) on a
    // plain F32 [d_conv - 1 + 512, C, 3] input (llama-model-loader.cpp weight_buft_supported). A graph's SSM_CONV
    // has the CONCAT and the state copy in front of it (tsr_lower_conv_group); the weight is stored as tap rows.
    if (op->op == GGML_OP_SSM_CONV && op->src[0] != nullptr && op->src[0]->op == GGML_OP_NONE && op->src[0]->data == nullptr &&
        op->src[1] != nullptr && op->src[1]->type == GGML_TYPE_F32 && op->src[1]->ne[0] >= 2 &&
        op->src[1]->ne[0] <= (int64_t) opl::sconv::D_CONV_MAX && op->src[1]->ne[1] % 16 == 0 &&
        op->src[0]->ne[0] == op->src[1]->ne[0] - 1 + 512) {
        return tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) ||
               tsr_fail(why, "kind SSM_CONV is not in the booted image (%s)", env.image.c_str());
    }
    tsr_rec r;
    return tsr_lower_m7(env, true, op, nullptr, &r, why);
}

// ---------------------------------------------------------------------------------------------
// MUL_MAT + ADD (pass 3)
// ---------------------------------------------------------------------------------------------
// The ADD's operand that is not the MUL_MAT's result.
static const ggml_tensor * tsr_add_other(const ggml_tensor * mm, const ggml_tensor * add) {
    return add->src[0] == mm ? add->src[1] : add->src[0];
}

bool tsr_fuse_mm_add(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * add, uint32_t * a,
                     std::string * why) {
    namespace m = opl::mm;
    const ggml_tensor * b = tsr_add_other(mm, add);
    if (b == nullptr || b == mm || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || !ggml_are_same_shape(add, mm) ||
        b->ne[0] != mm->ne[0]) {
        return tsr_fail(why, "MUL_MAT + ADD: not a bias or residual of the MUL_MAT's shape");
    }
    tsr_rows Y, B;
    if (!tsr_out_rows(env, false, add, "ADD result", &Y, why) || !tsr_f32_rows(env, false, b, "addend", &B, why)) {
        return false;
    }
    const uint64_t T = a[m::T];
    if (Y.rows != T || (B.rows != 1 && B.rows != T)) {
        return tsr_fail(why, "MUL_MAT + ADD: the addend has %llu rows, the MUL_MAT %llu tokens", (unsigned long long) B.rows,
                        (unsigned long long) T);
    }
    const uint32_t y_lines = tsr_l16(mm->ne[0]);
    if (T > 1 && Y.stride < y_lines) {
        return tsr_fail(why, "MUL_MAT + ADD: the result's rows overlap");
    }
    a[m::Y] = Y.h;
    a[m::Y_STRIDE] = T > 1 ? Y.stride : y_lines;
    a[m::ADD] = B.h;
    a[m::ADD_STRIDE] = B.rows == 1 ? 0u : B.stride;     // a bias row is repeated for every token
    return true;
}

static bool tsr_mm_epilogue_supported(const tsr_build_env & env, uint32_t kind) {
    const uint32_t cap = kind == opl::K_MUL_MAT_SCALE ? tsr::plan::CAPS_MVM_LOCAL_SCALE :
                                                      tsr::plan::CAPS_MVM_LOCAL_SOFTCAP;
    return env.cfg.num_ch == 4u && (env.cfg.caps & cap) && tsr_kind_in_image(env.kinds, kind);
}

static bool tsr_mm_scale_rec(const tsr_build_env & env, const ggml_tensor * scale, const uint32_t * a, tsr_rec * r) {
    namespace m = opl::mm;
    namespace sc = opl::scl;
    return scale->op == GGML_OP_SCALE && !scale->view_src && tsr_lower_scale(env, false, scale, r, nullptr) &&
           r->args[sc::B] == 0u && r->args[sc::ROWS] == a[m::T] && r->args[sc::N] == a[m::N];
}

static bool tsr_mm_epilogue_dst(const tsr_rec & r, uint32_t * a) {
    namespace m = opl::mm;
    namespace sc = opl::scl;
    const uint32_t y = r.args[sc::DST];
    const auto x_range = tsr_rows_range(tsr_handle_ch(a[m::X]), tsr_handle_byte(a[m::X]), a[m::T],
                                       uint64_t(a[m::K]) * 4u, uint64_t(a[m::X_STRIDE]) * TSR_LINE_BYTES);
    const auto y_range = tsr_rows_range(tsr_handle_ch(y), tsr_handle_byte(y), a[m::T],
                                       uint64_t(tsr_l16(a[m::N])) * TSR_LINE_BYTES,
                                       uint64_t(r.args[sc::DST_STRIDE]) * TSR_LINE_BYTES);
    if (tsr_ranges_overlap(x_range, y_range)) return false;
    a[m::Y] = y;
    a[m::Y_STRIDE] = r.args[sc::DST_STRIDE];
    return true;
}

bool tsr_fuse_mm_scale(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * scale,
                       uint32_t * a) {
    tsr_rec r;
    if (scale->src[0] != mm || !tsr_mm_epilogue_supported(env, opl::K_MUL_MAT_SCALE) ||
        !tsr_mm_scale_rec(env, scale, a, &r) || !tsr_mm_epilogue_dst(r, a))
        return false;
    a[opl::mm_scale::SCALE] = r.args[opl::scl::S];
    return true;
}

static bool tsr_is_tanh(const ggml_tensor * t) {
    return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH;
}

static bool tsr_softcap_weight_work(const tsr_build_env & env, const uint32_t * a) {
    namespace m = opl::mm;
    tsr::plan::mm_tiling tile{};
    if (tsr::plan::mm_plan(env.cfg, a[m::FMT], a[m::N], a[m::K], a[m::T], &tile) != opl::RET_OK) return false;
    // Three stages cost about two ideal issue cycles per owner row and
    // token. Prefer a sufficiently long weight stream to overlap that work.
    // This is an admission heuristic, not a timing estimate.
    return tsr_row_beats(a[m::FMT], a[m::K]) >= 32u * tile.t_tile;
}

bool tsr_fuse_mm_softcap(const tsr_build_env & env, const ggml_tensor * mm, const ggml_tensor * first,
                         const ggml_tensor * last, uint32_t * a) {
    const ggml_tensor * tanh = last->src[0];
    tsr_rec r0, r1;
    if (first->src[0] != mm || !tsr_is_tanh(tanh) || tanh->src[0] != first ||
        !tsr_mm_epilogue_supported(env, opl::K_MUL_MAT_SOFTCAP) || !tsr_softcap_weight_work(env, a) ||
        !tsr_mm_scale_rec(env, first, a, &r0) || !tsr_mm_scale_rec(env, last, a, &r1) ||
        !tsr_mm_epilogue_dst(r1, a))
        return false;
    a[opl::mm_scale::SCALE] = r0.args[opl::scl::S];
    a[opl::mm_scale::POST_SCALE] = r1.args[opl::scl::S];
    return true;
}

// ---------------------------------------------------------------------------------------------
// Fusion pairs (pass 3)
// ---------------------------------------------------------------------------------------------
struct tsr_vrange {
    uint64_t lo, hi;
};
static tsr_vrange tsr_bytes_of(const ggml_tensor * t) {
    const uint64_t lo = (uint64_t) (uintptr_t) t->data;
    return { lo, lo == 0 ? 0 : lo + ggml_nbytes(t) };
}
static bool tsr_vr_overlap(const tsr_vrange & a, const tsr_vrange & b) {
    return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
}

// Can node k's work move to node i's position? (other: k's operand that is not i's result; out: k's
// result.) No node in between writes `other`, or reads or writes `out`.
static bool tsr_can_hoist(const ggml_cgraph * cg, int i, int k, const ggml_tensor * other, const ggml_tensor * out,
                           int skip0 = -1, int skip1 = -1) {
    const tsr_vrange ob = other ? tsr_bytes_of(other) : tsr_vrange{}, rb = tsr_bytes_of(out);
    if ((other && ob.lo == 0) || rb.lo == 0) {
        return false;
    }
    for (int j = i + 1; j < k; ++j) {
        if (j == skip0 || j == skip1) continue;
        const ggml_tensor * n = cg->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(n)) {
            continue;
        }
        const tsr_vrange w = tsr_bytes_of(n);
        if (tsr_vr_overlap(w, ob) || tsr_vr_overlap(w, rb)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] != nullptr && tsr_vr_overlap(tsr_bytes_of(n->src[s]), rb)) {
                return false;
            }
        }
    }
    return true;
}

int tsr_fusion_user(const ggml_cgraph * cg, int i) {
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(cg->nodes[i]);          // the node's own id is i
        for (int32_t k = ix->direct_head[(size_t) v]; k < ix->direct_head[(size_t) v + 1]; ++k) {
            if (ix->direct[(size_t) k].node > i) return ix->direct[(size_t) k].node;
        }
        return -1;
    }
    for (int j = i + 1; j < cg->n_nodes; ++j) {
        for (const ggml_tensor * src : cg->nodes[j]->src)
            if (src == cg->nodes[i]) return j;
    }
    return -1;
}


// The first node after i of op `op` with src[s] == t (a node of the graph), or -1.
static int tsr_find_after(const ggml_cgraph * cg, int i, enum ggml_op op, int s, const ggml_tensor * t) {
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        if (v < 0) return -1;
        for (int32_t k = ix->direct_head[(size_t) v]; k < ix->direct_head[(size_t) v + 1]; ++k) {
            const tsr_graph_index::reader & r = ix->direct[(size_t) k];
            if (r.node > i && r.slot == s && cg->nodes[r.node]->op == op) return r.node;
        }
        return -1;
    }
    for (int j = i + 1; j < cg->n_nodes; ++j) {
        if (cg->nodes[j]->op == op && cg->nodes[j]->src[s] == t) return j;
    }
    return -1;
}
static int tsr_index_of(const ggml_cgraph * cg, const ggml_tensor * t) {
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        return v >= 0 && v < ix->n ? v : -1;
    }
    for (int j = 0; j < cg->n_nodes; ++j) {
        if (cg->nodes[j] == t) return j;
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------
// The Qwen4 groups (SW-122, SW-123; tsr-build.h): the hyper-connection mixer and combine, the per-layer-embedding gate
// ---------------------------------------------------------------------------------------------
// Through RESHAPE and VIEW nodes (no device work) to the tensor they view: for the readers of a tensor, which a view only passes on.
static const ggml_tensor * tsr_strip(const ggml_tensor * t) {
    return tsr_strip_views(t);
}
// Through RESHAPE nodes alone: the same bytes in the same order (a view with an offset or another layout is not the tensor it views).
static const ggml_tensor * tsr_unreshape(const ggml_tensor * t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] != nullptr) {
        t = t->src[0];
    }
    return t;
}
static bool tsr_is_unary(const ggml_tensor * t, enum ggml_unary_op u) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u;
}
// The readers of t (and of its views) that the whole graph has are the ones of this graph: the use counts are the whole graph's (the split's
// graph is a view of it), so a reader in another split or a node that is not in cg shows as a difference. The same rule as ggml_node_has_n_uses.
static bool tsr_uses_local(const ggml_cgraph * cg, const ggml_tensor * t) {
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        if (v < 0) return true;                             // not a node, nobody reads it: nothing on either side
        int64_t whole = ix->view_uses[(size_t) v];
        if (v < ix->n) whole += ggml_node_get_use_count(cg, v);
        return whole == (int64_t) (ix->through_head[(size_t) v + 1] - ix->through_head[(size_t) v]);
    }
    int64_t whole = 0, local = 0;
    for (int j = 0; j < cg->n_nodes; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if (n == t || ((n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) && tsr_strip(n) == t)) {
            whole += ggml_node_get_use_count(cg, j);
        }
        for (const ggml_tensor * s : n->src) {
            if (s != nullptr && s != n && tsr_strip(s) == t) ++local;
        }
    }
    return whole == local;
}
// Every reader of t (through views) is one of `ok` (node indices), in the whole graph, and t is not an output of the graph: a member that
// a record absorbs is never written, so nobody else may read it. A view node itself is not a reader.
static bool tsr_only_users(const ggml_cgraph * cg, const ggml_tensor * t, std::initializer_list<int> ok) {
    if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !tsr_uses_local(cg, t)) {
        return false;
    }
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(t);
        if (v < 0) return true;
        for (int32_t k = ix->through_head[(size_t) v]; k < ix->through_head[(size_t) v + 1]; ++k) {
            const int j = ix->through[(size_t) k].node;
            const ggml_tensor * n = cg->nodes[j];
            if (n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW && std::find(ok.begin(), ok.end(), j) == ok.end()) {
                return false;
            }
        }
        return true;
    }
    for (int j = 0; j < cg->n_nodes; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) {
            continue;
        }
        for (const ggml_tensor * s : n->src) {
            if (s != nullptr && s != n && tsr_strip(s) == t && std::find(ok.begin(), ok.end(), j) == ok.end()) {
                return false;
            }
        }
    }
    return true;
}
static bool tsr_graph_node(const ggml_cgraph * cg, int i, enum ggml_op op, const ggml_tensor ** n) {
    if (i < 0 || i >= cg->n_nodes || cg->nodes[i]->op != op || (cg->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    *n = cg->nodes[i];
    return true;
}
// Nodes strictly between lo and hi that are not members must not write the tensors the record reads (w) nor touch the ones it writes (t).
static bool tsr_group_clear(const ggml_cgraph * cg, int lo, int hi, std::initializer_list<int> members, std::initializer_list<const ggml_tensor *> w,
                            std::initializer_list<const ggml_tensor *> t) {
    for (int j = lo + 1; j < hi; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(n) || std::find(members.begin(), members.end(), j) != members.end()) {
            continue;
        }
        const tsr_vrange o = tsr_bytes_of(n);
        for (const ggml_tensor * x : w) {
            if (tsr_vr_overlap(o, tsr_bytes_of(x))) return false;
        }
        for (const ggml_tensor * x : t) {
            if (tsr_vr_overlap(o, tsr_bytes_of(x))) return false;
            for (const ggml_tensor * s : n->src) {
                if (s != nullptr && tsr_vr_overlap(tsr_bytes_of(s), tsr_bytes_of(x))) return false;
            }
        }
    }
    return true;
}

// One operand of the dot product: build_ple's grouped norm, MUL(RMS_NORM(x [n, hc, T]), weight [n, hc]) with a weight that is a leaf of the model.
// The engram gate of DeepSeek V4 and Hy V4 builds the same chain from the product of two norms and a gate weight: that is not this form, so its
// nodes stay on the CPU.
static bool tsr_ple_norm_operand(const ggml_tensor * o) {
    if (o == nullptr || o->op != GGML_OP_MUL || o->type != GGML_TYPE_F32 || o->src[0] == nullptr || o->src[1] == nullptr) return false;
    const ggml_tensor * r = o->src[0], * w = o->src[1];
    return r->op == GGML_OP_RMS_NORM && r->type == GGML_TYPE_F32 && ggml_are_same_shape(r, o) && w->op == GGML_OP_NONE && w->ne[0] == o->ne[0] &&
           w->ne[1] == o->ne[1] && w->ne[2] == 1 && w->ne[3] == 1;
}
// supports_op for the nodes of the PLE gate chain that no record of their own runs (SUM_ROWS, its SCALE, ABS, SGN, CLAMP, SQRT, the product of
// the sign and the root, the sigmoid, and the MUL of the REPEAT by the gate): each is accepted by its producers up to the MUL of the key and
// the query (the consumers are not known to supports_op). The group (tsr_ple_gate_match) takes them at graph_compute; one that the group did
// not take cannot be lowered. The REPEAT of the value is not a member: the record reads its result.
// The operands of the product must be the grouped norms of build_ple (tsr_ple_norm_operand): the probe sees the producers only, so the form of the
// first node decides for the chain.
static bool tsr_ple_dot(const ggml_tensor * t) {            // SUM_ROWS(MUL(k, q)) of F32 streams [n, hc, T]
    if (t == nullptr || t->op != GGML_OP_SUM_ROWS || t->type != GGML_TYPE_F32 || t->ne[0] != 1 || t->src[0] == nullptr) return false;
    const ggml_tensor * m = t->src[0];
    return m->op == GGML_OP_MUL && m->type == GGML_TYPE_F32 && m->src[0] != nullptr && m->src[1] != nullptr && ggml_are_same_shape(m->src[0], m->src[1]) &&
           m->ne[0] % 16 == 0 && m->ne[1] >= 1 && m->ne[1] <= 16 && m->ne[3] == 1 && tsr_ple_norm_operand(m->src[0]) && tsr_ple_norm_operand(m->src[1]);
}
static bool tsr_ple_scaled(const ggml_tensor * t) {         // SCALE(SUM_ROWS(...)) without a bias
    return t != nullptr && t->op == GGML_OP_SCALE && t->type == GGML_TYPE_F32 && tsr_param_f32(t, 1) == 0.0f && tsr_ple_dot(t->src[0]);
}
static bool tsr_ple_signed_root(const ggml_tensor * m) {    // MUL(SGN(s), SQRT(CLAMP(ABS(s)))) of one scaled dot product s
    if (m == nullptr || m->op != GGML_OP_MUL || m->type != GGML_TYPE_F32 || m->src[0] == nullptr || m->src[1] == nullptr) return false;
    const ggml_tensor * sgn = m->src[0], * sq = m->src[1];
    if (!tsr_is_unary(sgn, GGML_UNARY_OP_SGN) || sq->op != GGML_OP_SQRT || sq->src[0] == nullptr || sq->src[0]->op != GGML_OP_CLAMP) return false;
    const ggml_tensor * ab = sq->src[0]->src[0];
    return tsr_is_unary(ab, GGML_UNARY_OP_ABS) && tsr_ple_scaled(sgn->src[0]) && ab->src[0] == sgn->src[0];
}
static bool tsr_ple_member_probe(const tsr_build_env & env, const ggml_tensor * node, bool probe, bool * handled, std::string * why) {
    GGML_UNUSED(probe);
    *handled = false;
    const ggml_tensor * a = node->src[0];
    bool ours = false;
    switch (node->op) {
        case GGML_OP_MUL:                                   // the signed root, and the gated value (REPEAT of the value times the sigmoid)
            ours = tsr_ple_signed_root(node) ||
                   (node->type == GGML_TYPE_F32 && a != nullptr && a->op == GGML_OP_REPEAT && node->src[1] != nullptr &&
                    tsr_is_unary(node->src[1], GGML_UNARY_OP_SIGMOID) && tsr_ple_signed_root(node->src[1]->src[0]));
            break;
        case GGML_OP_SUM_ROWS:
            ours = tsr_ple_dot(node);
            break;
        case GGML_OP_SCALE:
            ours = tsr_ple_scaled(node);
            break;
        case GGML_OP_UNARY: {
            const enum ggml_unary_op u = ggml_get_unary_op(node);
            ours = ((u == GGML_UNARY_OP_ABS || u == GGML_UNARY_OP_SGN) && node->type == GGML_TYPE_F32 && tsr_ple_scaled(a)) ||
                   (u == GGML_UNARY_OP_SIGMOID && node->type == GGML_TYPE_F32 && tsr_ple_signed_root(a));
            break;
        }
        case GGML_OP_CLAMP:
            ours = node->type == GGML_TYPE_F32 && tsr_is_unary(a, GGML_UNARY_OP_ABS) && tsr_ple_scaled(a->src[0]) && std::isinf(tsr_param_f32(node, 1)) &&
                   tsr_param_f32(node, 1) > 0.0f;
            break;
        case GGML_OP_SQRT:
            ours = node->type == GGML_TYPE_F32 && a != nullptr && a->op == GGML_OP_CLAMP && tsr_is_unary(a->src[0], GGML_UNARY_OP_ABS) &&
                   tsr_ple_scaled(a->src[0]->src[0]);
            break;
        default:
            break;
    }
    if (!ours) {
        return false;
    }
    *handled = true;
    return tsr_kind_in_image(env.kinds, opl::K_PLE_GATE) || tsr_fail(why, "kind PLE_GATE is not in the booted image (%s)", env.image.c_str());
}

// The product of a hyper-connection mixer's first matrix product (qwen4exp build_hc_mix, il >= 0): SCALE 1/hc of MUL_MAT(down_inject [hc n -> n_lo +
// hc], the grouped norm of the streams). *hc is the number of streams (the inject rows after the n_lo rows).
static bool tsr_hc_product(const ggml_tensor * sc, int64_t * hc) {
    if (sc == nullptr || sc->op != GGML_OP_SCALE || sc->type != GGML_TYPE_F32 || tsr_param_f32(sc, 1) != 0.0f || sc->src[0] == nullptr ||
        sc->src[0]->op != GGML_OP_MUL_MAT || sc->src[0]->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * mul = tsr_unreshape(sc->src[0]->src[1]);
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0] == nullptr || mul->src[0]->op != GGML_OP_RMS_NORM || mul->src[1] == nullptr ||
        mul->src[1]->ne[1] < 2 || mul->src[1]->ne[1] > 16 || sc->ne[0] <= mul->src[1]->ne[1] || sc->ne[2] != 1 || sc->ne[3] != 1) {
        return false;
    }
    *hc = mul->src[1]->ne[1];
    return true;
}
// A view of rows [first, first + n) of the product's columns, all its tokens: the lo view (first 0) or the inject view (first n_lo).
static bool tsr_hc_product_view(const ggml_tensor * v, bool inject, const ggml_tensor ** sc) {
    int64_t hc = 0;
    if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src == nullptr || v->type != GGML_TYPE_F32 || !tsr_hc_product(v->view_src, &hc)) {
        return false;
    }
    const ggml_tensor * s = v->view_src;
    const int64_t n = inject ? hc : s->ne[0] - hc;
    if (v->ne[0] != n || v->ne[1] != s->ne[1] || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != 4 || v->nb[1] != s->nb[1] ||
        (int64_t) v->view_offs != (inject ? (s->ne[0] - hc) * 4 : 0)) {
        return false;
    }
    *sc = s;
    return true;
}
// The tensor the combine's SIGMOID reads (SW-127): the inject view of a product of more than one token (form 1), or the rows the crop of the last layer
// picks from it (form 2: GET_ROWS of the view by the output ids). 0 when it is neither, and for one token (its rows are whole lines at T = 1).
// *T is the token count of the product.
static int tsr_hc_inject_source(const ggml_tensor * t, int64_t * T) {
    const ggml_tensor * sc = nullptr;
    int form = 0;
    if (t != nullptr && tsr_hc_product_view(t, true, &sc)) {
        form = 1;
    } else if (t != nullptr && t->op == GGML_OP_GET_ROWS && t->type == GGML_TYPE_F32 && t->src[1] != nullptr && t->src[1]->type == GGML_TYPE_I32 &&
               tsr_hc_product_view(t->src[0], true, &sc) && t->ne[0] == t->src[0]->ne[0] && t->ne[2] == 1 && t->ne[3] == 1) {
        form = 2;
    }
    if (form == 0 || sc->ne[1] < 2 || sc->ne[1] > (int64_t) UINT32_MAX / 2) {
        return 0;
    }
    if (T != nullptr) {
        *T = sc->ne[1];
    }
    return form;
}
// The combine's weights: SCALE 2 of SIGMOID of an inject source (tsr_hc_inject_source).
static bool tsr_hc_post_weights(const ggml_tensor * w, int * form) {
    if (w == nullptr || w->op != GGML_OP_SCALE || tsr_param_f32(w, 0) != 2.0f || tsr_param_f32(w, 1) != 0.0f || !tsr_is_unary(w->src[0], GGML_UNARY_OP_SIGMOID) ||
        w->src[0]->src[0] == nullptr) {
        return false;
    }
    *form = tsr_hc_inject_source(w->src[0]->src[0], nullptr);
    return *form != 0;
}
// supports_op for the nodes of the hyper-connection chains at more than one token that have no record of their own (SW-127): the SILU of the lo
// view, the SIGMOID of the inject source and the DSV4_HC_POST of the weights made from it. Their sources have rows 1,040 bytes apart (the product's
// rows), or hc words apart: the HC_MIX record holds the lo rows in its scratch and writes the inject words as one line per token into the
// hyper-connection area, the HC_POST record reads them there. Each is accepted by its producers when HC_MIX and HC_POST are in the image (the
// group takes them at graph_compute; one that the group did not take cannot be lowered).
static bool tsr_hc_member_probe(const tsr_build_env & env, const ggml_tensor * node, bool * handled, std::string * why) {
    *handled = false;
    const ggml_tensor * a = node->src[0], * sc = nullptr;
    bool ours = false;
    if (node->op == GGML_OP_UNARY && node->type == GGML_TYPE_F32 && a != nullptr) {
        const enum ggml_unary_op u = ggml_get_unary_op(node);
        ours = (u == GGML_UNARY_OP_SILU && tsr_hc_product_view(a, false, &sc) && sc->ne[1] > 1) ||
               (u == GGML_UNARY_OP_SIGMOID && tsr_hc_inject_source(a, nullptr) != 0);
    } else if (node->op == GGML_OP_DSV4_HC_POST && node->src[3] == nullptr) {
        int form = 0;
        ours = tsr_hc_post_weights(node->src[2], &form);
    }
    if (!ours) {
        return false;
    }
    *handled = true;
    return (tsr_kind_in_image(env.kinds, opl::K_HC_MIX) && tsr_kind_in_image(env.kinds, opl::K_HC_POST)) ||
           tsr_fail(why, "kinds HC_MIX and HC_POST are not both in the booted image (%s)", env.image.c_str());
}

bool tsr_hc_mix_match(const ggml_cgraph * cg, int pre, tsr_hc_mix_group * out) {
    const ggml_tensor * P;
    if (!tsr_graph_node(cg, pre, GGML_OP_DSV4_HC_PRE, &P) || tsr_param_i32(P, 1) != 1 || P->src[0] == nullptr || P->src[1] == nullptr) return false;
    const ggml_tensor * up = tsr_unreshape(P->src[1]);
    if (up->op != GGML_OP_MUL_MAT || up->src[1] == nullptr || !tsr_is_unary(up->src[1], GGML_UNARY_OP_SILU)) return false;
    const ggml_tensor * silu = up->src[1];
    const ggml_tensor * lo = silu->src[0];
    if (lo == nullptr || lo->op != GGML_OP_VIEW || lo->view_offs != 0 || lo->view_src == nullptr) return false;
    const ggml_tensor * sc = lo->view_src;
    if (sc->op != GGML_OP_SCALE || tsr_param_f32(sc, 1) != 0.0f || sc->src[0] == nullptr || sc->src[0]->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor * down = sc->src[0];
    const ggml_tensor * mul = tsr_unreshape(down->src[1]);
    if (mul == nullptr || mul->op != GGML_OP_MUL || tsr_unreshape(P->src[0]) != mul || mul->src[0] == nullptr || mul->src[0]->op != GGML_OP_RMS_NORM ||
        mul->src[1] == nullptr) return false;
    const ggml_tensor * rms = mul->src[0];
    const int64_t n = P->ne[0], hc = P->src[0]->ne[1], n_lo = silu->ne[0], T = P->ne[1];
    // shapes: T tokens (one token: the inject words are stored where the SCALE's view reads them; more: as one line per token in the hyper-connection
    // area, SW-127), x [n, hc, T], down [hc n -> n_lo + hc], up [n_lo -> hc n]
    if (T < 1 || T > (int64_t) UINT32_MAX / 2 || P->ne[2] != 1 || P->ne[3] != 1 || hc < 2 || rms->ne[0] != n || rms->ne[1] != hc || rms->ne[2] != T ||
        rms->ne[3] != 1 || mul->ne[0] != n || mul->ne[1] != hc || down->ne[0] != n_lo + hc || down->ne[1] != T || down->ne[2] != 1 || down->ne[3] != 1 ||
        down->src[0]->ne[0] != hc * n || up->ne[0] != hc * n || up->ne[1] != T || up->ne[2] != 1 || up->ne[3] != 1 || up->src[0]->ne[0] != n_lo ||
        sc->ne[0] != n_lo + hc || sc->ne[1] != T || sc->ne[2] != 1 || sc->ne[3] != 1 || mul->src[1]->ne[0] != n || mul->src[1]->ne[1] != hc ||
        silu->ne[1] != T || lo->ne[1] != T || lo->nb[1] != sc->nb[1]) {
        return false;
    }
    tsr_hc_mix_group g;
    g.pre = pre;
    g.rms = tsr_index_of(cg, rms);
    g.mul = tsr_index_of(cg, mul);
    g.mm_down = tsr_index_of(cg, down);
    g.scale = tsr_index_of(cg, sc);
    g.silu = tsr_index_of(cg, silu);
    g.mm_up = tsr_index_of(cg, up);
    const ggml_tensor * tmp;
    if (!tsr_graph_node(cg, g.rms, GGML_OP_RMS_NORM, &tmp) || !tsr_graph_node(cg, g.mul, GGML_OP_MUL, &tmp) ||
        !tsr_graph_node(cg, g.mm_down, GGML_OP_MUL_MAT, &tmp) || !tsr_graph_node(cg, g.scale, GGML_OP_SCALE, &tmp) ||
        !tsr_graph_node(cg, g.silu, GGML_OP_UNARY, &tmp) || !tsr_graph_node(cg, g.mm_up, GGML_OP_MUL_MAT, &tmp)) {
        return false;
    }
    // the members have no other readers; the SCALE's tensor is read through the lo view by the SILU and through the inject view by anyone
    if (!tsr_only_users(cg, rms, { g.mul }) || !tsr_only_users(cg, mul, { g.mm_down, pre }) || !tsr_only_users(cg, down, { g.scale }) ||
        !tsr_only_users(cg, silu, { g.mm_up }) || !tsr_only_users(cg, up, { pre }) || (sc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (T == 1 && !tsr_uses_local(cg, sc))) {
        return false;
    }
    // More than one token: the inject views may be read in another split (the combine of the layer, behind the indexer's island): their readers
    // run on the device through the inject lines, which supports_op guarantees (tsr_hc_member_probe, tsr_lower_get_rows).
    const auto reads_ok = [&](int j, const ggml_tensor * s) {
        const bool lo_read = s->op == GGML_OP_VIEW && s->view_offs == 0;
        const bool inj_read = s->op == GGML_OP_VIEW && (int64_t) s->view_offs == n_lo * 4;
        return lo_read ? j == g.silu : inj_read;
    };
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(sc);
        for (int32_t k = v < 0 ? 0 : ix->through_head[(size_t) v]; v >= 0 && k < ix->through_head[(size_t) v + 1]; ++k) {
            const int j = ix->through[(size_t) k].node;
            if (cg->nodes[j]->op == GGML_OP_VIEW || cg->nodes[j]->op == GGML_OP_RESHAPE) continue;     // a view is not a reader
            if (!reads_ok(j, cg->nodes[j]->src[ix->through[(size_t) k].slot])) return false;
        }
    } else {
        for (int j = 0; j < cg->n_nodes; ++j) {
            if (cg->nodes[j]->op == GGML_OP_VIEW || cg->nodes[j]->op == GGML_OP_RESHAPE) continue;     // a view is not a reader
            for (const ggml_tensor * s : cg->nodes[j]->src) {
                if (s == nullptr || s == cg->nodes[j] || tsr_strip(s) != sc) continue;
                if (!reads_ok(j, s)) return false;
            }
        }
    }
    int first = pre;
    for (int m : { g.rms, g.mul, g.mm_down, g.scale, g.silu, g.mm_up }) first = std::min(first, m);
    if (!tsr_group_clear(cg, first, pre, { g.rms, g.mul, g.mm_down, g.scale, g.silu, g.mm_up }, { rms->src[0], mul->src[1], down->src[0], up->src[0] },
                         { P, sc })) {
        return false;
    }
    *out = g;
    return true;
}

// SW-127: the bytes of the hyper-connection area a graph needs (0: none): two lines per token of its largest mixer or combine of more than one token (the
// inject lines of the product, then the rows the last layer's crop picks).
uint64_t tsr_graph_hc_bytes(const ggml_cgraph * cg) {
    int64_t T = 0;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * n = cg->nodes[i];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op == GGML_OP_DSV4_HC_PRE && n->ne[1] > 1) {
            T = std::max<int64_t>(T, n->ne[1]);
        } else if (n->op == GGML_OP_DSV4_HC_POST && n->ne[2] > 1) {
            T = std::max<int64_t>(T, n->ne[2]);
        }
    }
    return T > 0 && T < (1ll << 24) ? (uint64_t) T * 2u * TSR_LINE_BYTES : 0u;
}

bool tsr_hc_post_match(const ggml_cgraph * cg, int post, tsr_hc_post_group * out) {
    const ggml_tensor * Q;
    if (!tsr_graph_node(cg, post, GGML_OP_DSV4_HC_POST, &Q) || Q->src[3] != nullptr || Q->src[2] == nullptr) return false;
    const ggml_tensor * w = Q->src[2];
    if (w->op != GGML_OP_SCALE || tsr_param_f32(w, 0) != 2.0f || tsr_param_f32(w, 1) != 0.0f || !tsr_is_unary(w->src[0], GGML_UNARY_OP_SIGMOID)) return false;
    tsr_hc_post_group g;
    g.post = post;
    g.scale = tsr_index_of(cg, w);
    g.sigmoid = tsr_index_of(cg, w->src[0]);
    const ggml_tensor * tmp;
    if (!tsr_graph_node(cg, g.scale, GGML_OP_SCALE, &tmp) || !tsr_graph_node(cg, g.sigmoid, GGML_OP_UNARY, &tmp) || !tsr_only_users(cg, w, { post }) ||
        !tsr_only_users(cg, w->src[0], { g.scale })) {
        return false;
    }
    // the crop of the inject rows (GET_ROWS) is read by the SIGMOID alone: its own result is never written (the record picks the rows into the
    // hyper-connection area)
    const ggml_tensor * inj = w->src[0]->src[0];
    if (inj != nullptr && inj->op == GGML_OP_GET_ROWS && tsr_hc_inject_source(inj, nullptr) == 2) {
        for (int j = 0; j < cg->n_nodes; ++j) {
            for (const ggml_tensor * s : cg->nodes[j]->src) {
                if (s == inj && j != g.sigmoid) return false;
            }
        }
    }
    if (!tsr_group_clear(cg, std::min(g.sigmoid, g.scale), post, { g.sigmoid, g.scale }, { Q->src[0], Q->src[1], w->src[0]->src[0] }, { Q })) return false;
    *out = g;
    return true;
}

bool tsr_ple_gate_match(const ggml_cgraph * cg, int gated, tsr_ple_gate_group * out) {
    const ggml_tensor * G;
    if (!tsr_graph_node(cg, gated, GGML_OP_MUL, &G) || G->src[0] == nullptr || G->src[1] == nullptr) return false;
    const ggml_tensor * rep = G->src[0], * sg = G->src[1];
    // the value: the REPEAT of build_ple (of [n, 1, T] along the streams), or its result as the input of a split that the scheduler cut after the REPEAT
    // (the scheduler's copy of the tensor: a leaf of the same shape whose name carries the backend's '#'). The record reads the first stream's row.
    const bool rep_ok = rep->op == GGML_OP_REPEAT ? rep->src[0] != nullptr && rep->src[0]->ne[0] == rep->ne[0] && rep->src[0]->ne[1] == 1 &&
                                                     rep->src[0]->ne[2] == rep->ne[2] && rep->src[0]->ne[3] == 1
                                                  : rep->op == GGML_OP_NONE && rep->view_src == nullptr && strchr(rep->name, '#') != nullptr;
    if (!rep_ok || !ggml_are_same_shape(rep, G) || !tsr_is_unary(sg, GGML_UNARY_OP_SIGMOID)) return false;
    const ggml_tensor * msg = sg->src[0];                         // MUL(sgn, mag)
    if (msg == nullptr || msg->op != GGML_OP_MUL || !tsr_is_unary(msg->src[0], GGML_UNARY_OP_SGN) || msg->src[1] == nullptr ||
        msg->src[1]->op != GGML_OP_SQRT) return false;
    const ggml_tensor * sgn = msg->src[0], * sq = msg->src[1], * cl = sq->src[0];
    if (cl == nullptr || cl->op != GGML_OP_CLAMP || !tsr_is_unary(cl->src[0], GGML_UNARY_OP_ABS) || !std::isinf(tsr_param_f32(cl, 1)) ||
        tsr_param_f32(cl, 1) < 0.0f) return false;
    const ggml_tensor * ab = cl->src[0], * s = ab->src[0];
    if (s == nullptr || s->op != GGML_OP_SCALE || sgn->src[0] != s || tsr_param_f32(s, 1) != 0.0f || s->src[0] == nullptr ||
        s->src[0]->op != GGML_OP_SUM_ROWS) return false;
    const ggml_tensor * sr = s->src[0], * kq = sr->src[0];
    if (kq == nullptr || kq->op != GGML_OP_MUL || kq->src[0] == nullptr || kq->src[1] == nullptr || !ggml_are_same_shape(kq->src[0], kq->src[1])) return false;
    tsr_ple_gate_group g;
    g.gated = gated;
    g.sigmoid = tsr_index_of(cg, sg);
    g.mul_sg = tsr_index_of(cg, msg);
    g.sgn = tsr_index_of(cg, sgn);
    g.sqrt = tsr_index_of(cg, sq);
    g.clamp = tsr_index_of(cg, cl);
    g.abs = tsr_index_of(cg, ab);
    g.scale = tsr_index_of(cg, s);
    g.sum_rows = tsr_index_of(cg, sr);
    g.mul_kq = tsr_index_of(cg, kq);
    const ggml_tensor * tmp;
    if (!tsr_graph_node(cg, g.sigmoid, GGML_OP_UNARY, &tmp) || !tsr_graph_node(cg, g.mul_sg, GGML_OP_MUL, &tmp) ||
        !tsr_graph_node(cg, g.sgn, GGML_OP_UNARY, &tmp) || !tsr_graph_node(cg, g.sqrt, GGML_OP_SQRT, &tmp) || !tsr_graph_node(cg, g.clamp, GGML_OP_CLAMP, &tmp) ||
        !tsr_graph_node(cg, g.abs, GGML_OP_UNARY, &tmp) || !tsr_graph_node(cg, g.scale, GGML_OP_SCALE, &tmp) ||
        !tsr_graph_node(cg, g.sum_rows, GGML_OP_SUM_ROWS, &tmp) || !tsr_graph_node(cg, g.mul_kq, GGML_OP_MUL, &tmp)) {
        return false;
    }
    if (!tsr_only_users(cg, sg, { gated }) || !tsr_only_users(cg, msg, { g.sigmoid }) ||
        !tsr_only_users(cg, sgn, { g.mul_sg }) || !tsr_only_users(cg, sq, { g.mul_sg }) || !tsr_only_users(cg, cl, { g.sqrt }) ||
        !tsr_only_users(cg, ab, { g.clamp }) || !tsr_only_users(cg, s, { g.abs, g.sgn }) || !tsr_only_users(cg, sr, { g.scale }) ||
        !tsr_only_users(cg, kq, { g.sum_rows })) {
        return false;
    }
    int first = gated;
    for (int m : { g.sigmoid, g.mul_sg, g.sgn, g.sqrt, g.clamp, g.abs, g.scale, g.sum_rows, g.mul_kq }) first = std::min(first, m);
    if (!tsr_group_clear(cg, first, gated, { g.sigmoid, g.mul_sg, g.sgn, g.sqrt, g.clamp, g.abs, g.scale, g.sum_rows, g.mul_kq },
                         { kq->src[0], kq->src[1], rep }, { G })) {
        return false;
    }
    *out = g;
    return true;
}

// Streams [n, hc, T] F32: contiguous rows of n (a multiple of 16), the hc rows of a token dense, tokens nb[2] apart (a multiple of 64 bytes, or T = 1).
// *stride: lines between tokens.
static bool tsr_streams(const tsr_build_env & env, bool probe, const ggml_tensor * t, const char * what, uint32_t * h, uint32_t * stride, std::string * why) {
    if (t->type != GGML_TYPE_F32 || t->ne[3] != 1 || t->nb[0] != 4 || t->ne[0] % 16 != 0 || t->ne[1] < 1 || (t->ne[1] > 1 && (uint64_t) t->nb[1] != 4u * (uint64_t) t->ne[0]) ||
        t->ne[2] < 1 || t->ne[2] > UINT32_MAX) {
        return tsr_fail(why, "%s '%s' is not F32 [n (a multiple of 16), hc, T] with dense streams", what, t->name);
    }
    if (t->ne[2] > 1 && (t->nb[2] % TSR_LINE_BYTES != 0 || t->nb[2] / TSR_LINE_BYTES > UINT32_MAX)) {
        return tsr_fail(why, "%s '%s': token stride %llu bytes is not a multiple of 64", what, t->name, (unsigned long long) t->nb[2]);
    }
    *stride = t->ne[2] > 1 ? (uint32_t) (t->nb[2] / TSR_LINE_BYTES) : (uint32_t) (t->ne[1] * t->ne[0] / 16);
    return tsr_addr(env, probe, t, what, h, why);
}
// The kinds store whole lines: a destination view must hold whole lines per row (n is a multiple of 16, so it does).
bool tsr_lower_hc_mix(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_hc_mix_group & g, const tsr_mm_w & wd, const tsr_mm_w & wu,
                      tsr_rec * out, std::string * why) {
    *out = tsr_rec();
    const ggml_tensor * P = cg->nodes[g.pre], * rms = cg->nodes[g.rms], * mul = cg->nodes[g.mul], * sc = cg->nodes[g.scale];
    const ggml_tensor * down = cg->nodes[g.mm_down], * silu = cg->nodes[g.silu];
    const uint32_t n = (uint32_t) P->ne[0], hc = (uint32_t) P->src[0]->ne[1], n_lo = (uint32_t) silu->ne[0];
    if (n % 16 != 0 || n_lo % 16 != 0) {
        return tsr_fail(why, "HC_MIX: n_embd %u and N_LO %u must be multiples of 16", n, n_lo);
    }
    const ggml_tensor * gamma = mul->src[1];
    if (gamma->type != GGML_TYPE_F32 || gamma->nb[0] != 4 || (hc > 1 && (uint64_t) gamma->nb[1] != 4u * n)) {
        return tsr_fail(why, "HC_MIX: the norm weight '%s' is not F32 [n, hc] with dense rows", gamma->name);
    }
    uint32_t hx = 0, xs = 0, hg = 0, hs = 0;
    tsr_rows D;
    const uint32_t T = (uint32_t) P->ne[1];
    // One token: the inject words go where the product tensor's inject view reads them (its line n_lo / 16). More tokens: the product rows are 1,040
    // bytes apart, so no view of them is made of whole lines; the inject words of token t go to line t of the hyper-connection area, where the HC_POST
    // record of the combine (and the crop of the last layer) reads them (SW-127).
    if (T > 1) {
        if (!tsr_kind_in_image(env.kinds, opl::K_HC_POST)) {
            return tsr_fail(why, "HC_MIX of %u tokens: kind HC_POST (the reader of its inject lines) is not in the booted image (%s)", T, env.image.c_str());
        }
        if (!probe && (!env.hc_area || !env.hc_area(2u * T, &hs))) {
            return tsr_fail(why, "HC_MIX of %u tokens: no device area of the hyper-connection lines", T);
        }
    }
    if (!tsr_streams(env, probe, rms->src[0], "x", &hx, &xs, why) || !tsr_addr(env, probe, gamma, "norm weight", &hg, why) ||
        (T == 1 && !tsr_addr(env, probe, sc, "product", &hs, why)) || !tsr_out_rows(env, probe, P, "result", &D, why)) {
        return false;
    }
    if ((cg->nodes[g.pre]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return tsr_fail(why, "HC_MIX: its head is not computed");
    }
    out->kind = opl::K_HC_MIX;
    out->n_args = opl::hcmix::NARGS;
    const uint32_t none = opl::HANDLE_NONE;
    const opl::hc_mix_args w{ D.h, D.stride, hx, xs, hg, tsr_bits(tsr_param_f32(rms, 0)), wd.w_off, wd.fmt, (uint32_t) down->ne[0], wu.w_off, wu.fmt, n_lo,
                              T == 1 ? hs + n_lo / 16u : hs, 1u, tsr_bits(tsr_param_f32(sc, 0)), tsr_bits(tsr_param_f32(P, 0)), n, hc, T, 0u, none, 0u, none,
                              none, tsr_bits(1.0f / (float) n) };
    opl::put_args(w, out->args);
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return tsr_plan_ok(env, *out, why);
}

bool tsr_lower_hc_post(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_hc_post_group & g, tsr_rec * out, std::string * why) {
    *out = tsr_rec();
    const ggml_tensor * Q = cg->nodes[g.post];
    const bool w_given = g.scale < 0;
    const ggml_tensor * inj = w_given ? Q->src[2] : cg->nodes[g.sigmoid]->src[0];
    const ggml_tensor * x = Q->src[0], * res = Q->src[1];
    if (x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || inj->type != GGML_TYPE_F32 || Q->src[3] != nullptr || res->ne[1] < 1 ||
        x->ne[0] != Q->ne[0] || inj->ne[0] != Q->ne[1] || inj->ne[1] != Q->ne[2] || x->ne[1] != Q->ne[2]) {
        return tsr_fail(why, "DSV4_HC_POST '%s': operand shapes", Q->name);
    }
    uint32_t hr = 0, rs = 0, hd = 0, ds = 0;
    tsr_rows X, J;
    // The inject of a product of more than one token (SW-127) is in the lines of the hyper-connection area: one line per token, the view's rows
    // (form 1), or the rows the crop picked into the lines after them (form 2)
    int64_t Tm = 0;
    const int form = w_given ? 0 : tsr_hc_inject_source(inj, &Tm);
    if (form != 0) {
        if (!tsr_kind_in_image(env.kinds, opl::K_HC_MIX)) {
            return tsr_fail(why, "DSV4_HC_POST '%s': kind HC_MIX (the writer of its inject lines) is not in the booted image (%s)", Q->name, env.image.c_str());
        }
        uint32_t ah = 0;
        if (!probe && (!env.hc_area || !env.hc_area((uint32_t) (2 * Tm), &ah))) {
            return tsr_fail(why, "DSV4_HC_POST '%s': no device area of the hyper-connection lines for %lld tokens", Q->name, (long long) Tm);
        }
        J.h = ah + (form == 2 ? (uint32_t) Tm : 0u);
        J.rows = (uint64_t) inj->ne[1];
        J.elems = (uint64_t) inj->ne[0];
        J.stride = 1;
    }
    if (!tsr_streams(env, probe, res, "residual", &hr, &rs, why) || !tsr_streams(env, probe, Q, "result", &hd, &ds, why) ||
        !tsr_f32_rows(env, probe, x, "x", &X, why) || (form == 0 && !tsr_f32_rows(env, probe, inj, w_given ? "w" : "inject", &J, why))) {
        return false;
    }
    if (X.elems % 16 != 0 || (inj->ne[0] > 16)) {
        return tsr_fail(why, "DSV4_HC_POST '%s': n_embd %% 16 != 0 or more than 16 streams", Q->name);
    }
    out->kind = opl::K_HC_POST;
    out->n_args = opl::hcpost::NARGS;
    const opl::hc_post_args w{ hd, ds, hr, rs, X.h, X.stride, J.h, J.stride, (uint32_t) Q->ne[0], (uint32_t) Q->ne[1], (uint32_t) Q->ne[2], tsr_bits(2.0f),
                               w_given ? opl::hcpost::FLAG_POST : 0u };
    opl::put_args(w, out->args);
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return tsr_plan_ok(env, *out, why);
}

bool tsr_lower_ple_gate(const tsr_build_env & env, bool probe, const ggml_cgraph * cg, const tsr_ple_gate_group & g, tsr_rec * out, std::string * why) {
    *out = tsr_rec();
    const ggml_tensor * G = cg->nodes[g.gated], * kq = cg->nodes[g.mul_kq], * s = cg->nodes[g.scale], * cl = cg->nodes[g.clamp];
    const ggml_tensor * value = G->src[0];       // the REPEAT's result [n, hc, T]: the record reads the first stream's row of each token (all hc are equal)
    const ggml_tensor * k = kq->src[0], * q = kq->src[1];
    if (k->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || value->type != GGML_TYPE_F32 || !ggml_are_same_shape(value, G) || G->ne[3] != 1 ||
        k->ne[0] != G->ne[0] || k->ne[1] != G->ne[1] || k->ne[2] != G->ne[2]) {
        return tsr_fail(why, "PLE gate '%s': operand shapes", G->name);
    }
    uint32_t ha = 0, as = 0, hb = 0, bs = 0, hd = 0, ds = 0, hv = 0, vs = 0;
    if (!tsr_streams(env, probe, k, "key", &ha, &as, why) || !tsr_streams(env, probe, q, "query", &hb, &bs, why) ||
        !tsr_streams(env, probe, G, "result", &hd, &ds, why) || !tsr_streams(env, probe, value, "value", &hv, &vs, why)) {
        return false;
    }
    out->kind = opl::K_PLE_GATE;
    out->n_args = opl::plegate::NARGS;
    const opl::ple_gate_args w{ hd, ds, ha, as, hb, bs, hv, vs, (uint32_t) G->ne[0], (uint32_t) G->ne[1], (uint32_t) G->ne[2],
                                tsr_bits(tsr_param_f32(s, 0)), tsr_bits(tsr_param_f32(cl, 0)), 0u };
    opl::put_args(w, out->args);
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return tsr_plan_ok(env, *out, why);
}

// The standalone fused nodes (tsr_lower_m7): DSV4_HC_POST with w given, DSV4_HC_PRE alone (gated).
static bool tsr_lower_dsv4_node(const tsr_build_env & env, bool probe, const ggml_tensor * node, tsr_rec * out, std::string * why) {
    if (node->op == GGML_OP_DSV4_HC_POST) {
        // a one-node graph of the node: the lowering reads only the node's own sources
        ggml_tensor * nn[1] = { const_cast<ggml_tensor *>(node) };
        ggml_cgraph one{};
        one.n_nodes = 1;
        one.nodes = nn;
        tsr_hc_post_group g;
        g.post = 0;
        return tsr_lower_hc_post(env, probe, &one, g, out, why);
    }
    // DSV4_HC_PRE alone: x is xn, the gate is given
    if (node->src[0] == nullptr || node->src[1] == nullptr || tsr_param_i32(node, 1) != 1) {
        return tsr_fail(why, "DSV4_HC_PRE '%s': only the gated form is on the device", node->name);
    }
    const ggml_tensor * x = node->src[0], * gate = node->src[1];
    uint32_t hx = 0, xs = 0, hg = 0, gs = 0;
    tsr_rows D;
    if (!tsr_streams(env, probe, x, "xn", &hx, &xs, why) || !tsr_streams(env, probe, gate, "gate", &hg, &gs, why) ||
        !tsr_out_rows(env, probe, node, "result", &D, why)) {
        return false;
    }
    out->kind = opl::K_HC_MIX;
    out->n_args = opl::hcmix::NARGS;
    const uint32_t none = opl::HANDLE_NONE;
    const opl::hc_mix_args w{ D.h, D.stride, hx, xs, none, 0u, none, 0u, 0u, none, 0u, 0u, none, 0u, 0u, tsr_bits(tsr_param_f32(node, 0)), (uint32_t) node->ne[0],
                              (uint32_t) x->ne[1], (uint32_t) x->ne[2], opl::hcmix::FLAG_PRE_ONLY, hg, gs, none, none, tsr_bits(1.0f / (float) node->ne[0]) };
    opl::put_args(w, out->args);
    if (!tsr_kind_in_image(env.kinds, out->kind)) {
        return tsr_fail(why, "kind %s is not in the booted image (%s)", tsr_kind_name(out->kind), env.image.c_str());
    }
    return tsr_plan_ok(env, *out, why);
}

// The structure of a fusion pair (tsr-build.h): `u`, the first user of `node`, is the SCALE or the ADD (a bias or the residual of
// the MUL_MAT's shape) that a MUL_MAT record absorbs, or the MUL by a weight that an RMS_NORM record absorbs. Shapes only.
bool tsr_fuse_pair_shape(const ggml_tensor * node, const ggml_tensor * u) {
    if (node->op == GGML_OP_MUL_MAT) {
        if (u->op == GGML_OP_SCALE) {
            return u->src[0] == node;
        }
        if (u->op != GGML_OP_ADD || (u->src[0] != node && u->src[1] != node) || u->src[0] == u->src[1]) {
            return false;
        }
        const ggml_tensor * b = tsr_add_other(node, u);
        return b->type == GGML_TYPE_F32 && b->ne[0] == node->ne[0] && ggml_are_same_shape(u, node) &&
               (ggml_nrows(b) == 1 || ggml_are_same_shape(b, node));
    }
    if (node->op != GGML_OP_RMS_NORM || u->op != GGML_OP_MUL || u->src[0] != node || u->src[1] == node || !ggml_are_same_shape(u, node)) {
        return false;
    }
    const ggml_tensor * w = u->src[1];
    uint32_t p = 0;
    return w->type == GGML_TYPE_F32 && w->ne[0] == node->ne[0] && tsr_row_period(node, w, &p) &&
           (p <= 1 || (ggml_is_contiguous(w) && (node->ne[0] * 4) % TSR_LINE_BYTES == 0));
}

// The rest of a softcap chain behind the SCALE k of a MUL_MAT: TANH (its use) and the closing SCALE (the TANH's use), each
// the only user of the one before. *mid, *tail: their indices.
bool tsr_softcap_shape(const ggml_cgraph * cg, int k, int * mid, int * tail) {
    if (!ggml_node_has_n_uses(cg, k, 1)) return false;
    const int m = tsr_fusion_user(cg, k);
    if (m < 0 || !tsr_is_tanh(cg->nodes[m]) || cg->nodes[m]->src[0] != cg->nodes[k] || !(cg->nodes[m]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_node_has_n_uses(cg, m, 1)) {
        return false;
    }
    const int t = tsr_fusion_user(cg, m);
    if (t < 0 || cg->nodes[t]->op != GGML_OP_SCALE || cg->nodes[t]->src[0] != cg->nodes[m] || !(cg->nodes[t]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    *mid = m;
    *tail = t;
    return true;
}

// The routing group of the SOFT_MAX i (tsr-build.h), by the structure of the graph alone: the chain nodes in llama.cpp's order
// with the use counts that make the absorbed nodes unobserved. No device, no addresses, no token count.
bool tsr_moe_route_match(const ggml_cgraph * cg, int i, tsr_moe_route * out) {
    const int n = cg->n_nodes;
    const ggml_tensor * sm = cg->nodes[i];
    if (sm->op != GGML_OP_SOFT_MAX || !ggml_node_has_n_uses(cg, i, 2)) return false;
    tsr_moe_route g;
    g.softmax = i;
    g.argsort = tsr_find_after(cg, i, GGML_OP_ARGSORT, 0, sm);
    const ggml_tensor * as = g.argsort >= 0 ? cg->nodes[g.argsort] : nullptr;
    if (as == nullptr || tsr_param_i32(as, 0) != GGML_SORT_ORDER_DESC || !ggml_node_has_n_uses(cg, g.argsort, 1)) return false;
    // the view of the first k sorted: the top-k ids
    int vi = -1;
    for (int j = g.argsort + 1; j < n && vi < 0; ++j) {
        if (cg->nodes[j]->op == GGML_OP_VIEW && cg->nodes[j]->view_src == as) vi = j;
    }
    if (vi < 0) return false;
    g.topk = cg->nodes[vi];
    // GET_ROWS(RESHAPE(probs), topk)
    int ri = -1;
    for (int j = i + 1; j < n && ri < 0; ++j) {
        if (cg->nodes[j]->op == GGML_OP_RESHAPE && cg->nodes[j]->src[0] == sm) ri = j;
    }
    if (ri < 0) return false;
    g.get_rows = tsr_find_after(cg, ri, GGML_OP_GET_ROWS, 0, cg->nodes[ri]);
    const ggml_tensor * gr = g.get_rows >= 0 ? cg->nodes[g.get_rows] : nullptr;
    if (gr == nullptr || gr->src[1] != g.topk || !ggml_node_has_n_uses(cg, g.get_rows, 1)) return false;
    // RESHAPE(weights) -> SUM_ROWS, DIV
    int wi = -1;
    for (int j = g.get_rows + 1; j < n && wi < 0; ++j) {
        if (cg->nodes[j]->op == GGML_OP_RESHAPE && cg->nodes[j]->src[0] == gr) wi = j;
    }
    if (wi < 0 || ggml_node_get_use_count(cg, wi) != 2) return false;
    g.sum_rows = tsr_find_after(cg, wi, GGML_OP_SUM_ROWS, 0, cg->nodes[wi]);
    if (g.sum_rows < 0 || !ggml_node_has_n_uses(cg, g.sum_rows, 1)) return false;
    g.clamp = tsr_find_after(cg, g.sum_rows, GGML_OP_CLAMP, 0, cg->nodes[g.sum_rows]);
    if (g.clamp < 0 || !ggml_node_has_n_uses(cg, g.clamp, 1) || !tsr_param_inf(cg->nodes[g.clamp], 1)) return false;
    g.div = tsr_find_after(cg, g.clamp, GGML_OP_DIV, 1, cg->nodes[g.clamp]);
    if (g.div < 0 || cg->nodes[g.div]->src[0] != cg->nodes[wi] || !ggml_node_has_n_uses(cg, g.div, 1)) return false;
    *out = g;
    return true;
}

// The scale group of the MUL_MAT_ID i (tsr-build.h), by structure: MUL(mmid, GET_ROWS(REPEAT(RESHAPE(table)), ids)). The pinned
// llama.cpp passes the scale as the operand src[3] and builds no chain; the group is the form of synthetic graphs.
bool tsr_moe_scale_match(const ggml_cgraph * cg, int i, tsr_moe_scale * out) {
    const int n = cg->n_nodes;
    const ggml_tensor * sm = cg->nodes[i];
    if (sm->op != GGML_OP_MUL_MAT_ID || !ggml_node_has_n_uses(cg, i, 1)) return false;
    tsr_moe_scale g;
    g.mmid = i;
    g.mul = -1;
    for (int j = i + 1; j < n && g.mul < 0; ++j) {
        const ggml_tensor * u = cg->nodes[j];
        if (u->op == GGML_OP_MUL && u->src[0] == sm && u->src[1] != nullptr && u->src[1]->op == GGML_OP_GET_ROWS) g.mul = j;
    }
    if (g.mul < 0) return false;
    const ggml_tensor * gr = cg->nodes[g.mul]->src[1];
    g.get_rows = tsr_index_of(cg, gr);
    const ggml_tensor * rp = gr->src[0];
    g.repeat = rp != nullptr && rp->op == GGML_OP_REPEAT ? tsr_index_of(cg, rp) : -1;
    if (g.get_rows < 0 || g.repeat < 0 || gr->src[1] != sm->src[2] || !ggml_node_has_n_uses(cg, g.get_rows, 1) ||
        !ggml_node_has_n_uses(cg, g.repeat, 1)) return false;
    const ggml_tensor * rs = rp->src[0];
    // The table is the RESHAPE of the leaf, or, when the scheduler copied the view's result to this backend (a table in
    // host memory), the copy: a leaf of its own with the same elements.
    if (rs == nullptr) return false;
    if (rs->op == GGML_OP_RESHAPE && rs->src[0] != nullptr && rs->src[0]->op == GGML_OP_NONE) {
        g.table = rs->src[0];
    } else if (rs->op == GGML_OP_NONE && rs->view_src == nullptr) {
        g.table = rs;
    } else {
        return false;
    }
    if (!ggml_are_same_shape(cg->nodes[g.mul], sm)) return false;
    *out = g;
    return true;
}

// The fold group of the MUL_MAT_ID i (tsr-build.h), by structure: mmid -> MUL(mmid, weights [1, k, T]) -> k views of its rows -> the ADD chain
// ((v_0 + v_1) + v_2) ... of llama.cpp's build_moe_ffn. The nodes follow each other in llama.cpp's order, so the search for the views and the
// adds is bounded (the analysis of a graph stays linear in its nodes, PV-21). The MUL and every ADD but the last have no other reader.
bool tsr_moe_fold_match(const ggml_cgraph * cg, int i, tsr_moe_fold * out) {
    static const bool on = [] { const char * e = getenv("TSR_MOE_FOLD"); return e == nullptr || *e != '0'; }();   // read once: the knob that measures the fold (SW-136)
    if (!on) return false;
    const int n = cg->n_nodes;
    const ggml_tensor * mm = cg->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT_ID || mm->type != GGML_TYPE_F32 || mm->ne[3] != 1 || mm->ne[1] < 2 || mm->ne[1] > opl::mmid::MAX_USED ||
        !ggml_node_has_n_uses(cg, i, 1)) {
        return false;
    }
    const int nu = (int) mm->ne[1];
    const int mi = i + 1 < n ? tsr_find_after(cg, i, GGML_OP_MUL, 0, mm) : -1;
    if (mi < 0 || mi > i + 4) return false;
    const ggml_tensor * mul = cg->nodes[mi];
    const ggml_tensor * w = mul->src[1];
    if (w == nullptr || w->type != GGML_TYPE_F32 || w->op == GGML_OP_GET_ROWS || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, mm) ||
        w->ne[0] != 1 || w->ne[1] != nu || w->ne[2] != mm->ne[2] || w->ne[3] != 1 || ggml_node_get_use_count(cg, mi) != nu || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // the weights are computed before the MUL_MAT_ID (the router group comes first in the graph)
    const int wi = tsr_index_of(cg, tsr_strip(w));
    if (wi >= 0 && wi >= i) return false;
    // the views of the rows of the MUL's result and the chain of adds over them
    std::vector<const ggml_tensor *> view((size_t) nu, nullptr);
    int found = 0;
    for (int j = mi + 1; j < n && j <= mi + 3 * nu + 8 && found < nu; ++j) {
        const ggml_tensor * v = cg->nodes[j];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul || v->view_src != mul || mm->nb[1] == 0 || v->view_offs % mm->nb[1] != 0) continue;
        const size_t k = v->view_offs / mm->nb[1];
        if (k >= (size_t) nu || view[k] != nullptr || v->ne[0] != mm->ne[0] || v->ne[1] != mm->ne[2] || v->type != GGML_TYPE_F32 ||
            ggml_node_get_use_count(cg, j) != 1 || (v->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;   // (ggml_node_has_n_uses refuses every view)
        view[k] = v;
        ++found;
    }
    if (found != nu) return false;
    tsr_moe_fold g;
    g.mmid = i;
    g.mul = mi;
    g.weights = w;
    const ggml_tensor * acc = view[0];
    int at = mi;
    for (int k = 1; k < nu; ++k) {
        int a = -1;
        for (int j = at + 1; j < n && j <= at + 2 * nu + 8 && a < 0; ++j) {
            const ggml_tensor * q = cg->nodes[j];
            if (q->op == GGML_OP_ADD && q->src[0] == acc && q->src[1] == view[(size_t) k]) a = j;
        }
        if (a < 0 || cg->nodes[a]->type != GGML_TYPE_F32 || (k + 1 < nu && !ggml_node_has_n_uses(cg, a, 1))) return false;
        g.adds.push_back(a);
        acc = cg->nodes[a];
        at = a;
    }
    // nothing else lies in the span: the record writes the last ADD's tensor where the MUL_MAT_ID is, and ggml-alloc gave that tensor its place
    // at the last ADD, so a node between them could read a tensor that the sum then overwrites (the MUL_MAT_ID, the MUL, the views and the ADDs).
    // A view node of another tensor does no work and reads nothing at run time, so it may lie there: Tesseract Pivot puts the view of the
    // router's weights (the operand of the MUL) in front of the MUL, between the MUL_MAT_ID and the MUL (PV-23)
    {
        std::vector<char> own((size_t) (g.adds.back() - i + 1), 0);
        own[0] = own[(size_t) (g.mul - i)] = 1;
        for (const ggml_tensor * v : view) own[(size_t) (tsr_index_of(cg, v) - i)] = 1;
        for (int a : g.adds) own[(size_t) (a - i)] = 1;
        for (int j = i + 1; j < g.adds.back(); ++j) {
            if (own[(size_t) (j - i)]) continue;
            const ggml_tensor * x = cg->nodes[j];
            if (!tsr_node_is_noop(x) || x->op == GGML_OP_NONE || x->src[0] == mm || x->src[0] == mul) return false;
        }
    }
    *out = g;
    return true;
}

// SW-136: the down MUL_MAT_ID i of one token takes the MUL by the router's weights and the ADD chain over its slots (tsr_moe_fold_match), when
// the image has the kind and every member is a node of this graph that no other group has taken.
static void tsr_moe_fold_take(const tsr_build_env & env, const ggml_cgraph * cg, int i, tsr_fusion * f) {
    const ggml_tensor * sm = cg->nodes[i];
    if (sm->op != GGML_OP_MUL_MAT_ID || (sm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || sm->ne[2] != 1 || sm->src[4] != nullptr || f->into[i] >= 0 ||
        !tsr_kind_in_image(env.kinds, opl::K_MUL_MAT_ID)) {
        return;
    }
    tsr_moe_fold g;
    if (!tsr_moe_fold_match(cg, i, &g) || g.mmid != i) return;
    bool flagged = (cg->nodes[g.mul]->flags & GGML_TENSOR_FLAG_COMPUTE) && f->into[g.mul] < 0;
    for (int a : g.adds) flagged = flagged && (cg->nodes[a]->flags & GGML_TENSOR_FLAG_COMPUTE) && f->into[a] < 0;
    if (!flagged) return;
    f->fold_of[i] = (int32_t) f->folds.size();
    f->folds.push_back(g);
    f->into[g.mul] = i;
    for (int a : g.adds) f->into[a] = i;
    f->n_pairs++;
}

// Pass 3 for the MoE chains (tsr-build.h): the routing group of every SOFT_MAX and the scale group of every MUL_MAT_ID that
// matches llama.cpp's build_moe_ffn node for node (tsr_moe_route_match, tsr_moe_scale_match), when the image has the kinds.
static void tsr_moe_groups(const tsr_build_env & env, const ggml_cgraph * cg, tsr_fusion * f) {
    const int n = cg->n_nodes;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * sm = cg->nodes[i];
        if ((sm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        tsr_moe_fold_take(env, cg, i, f);
        if (sm->op == GGML_OP_SOFT_MAX && tsr_moe_softmax_ok(env, sm, nullptr)) {
            tsr_moe_route g;
            if (!tsr_moe_route_match(cg, i, &g)) continue;
            bool flagged = true;
            for (int m : { g.argsort, g.get_rows, g.sum_rows, g.clamp, g.div }) {
                flagged = flagged && (cg->nodes[m]->flags & GGML_TENSOR_FLAG_COMPUTE) && f->into[m] < 0;
            }
            if (!flagged) continue;
            f->route_of[i] = (int32_t) f->routes.size();
            f->routes.push_back(g);
            for (int m : { g.argsort, g.get_rows, g.sum_rows, g.clamp, g.div }) f->into[m] = i;
            f->n_pairs++;
        } else if (sm->op == GGML_OP_MUL_MAT_ID && tsr_kind_in_image(env.kinds, opl::K_CPY) &&
                   tsr_kind_in_image(env.kinds, opl::K_MUL_MAT_ID)) {
            tsr_moe_scale g;
            if (!tsr_moe_scale_match(cg, i, &g)) continue;
            bool flagged = true;
            for (int m : { g.repeat, g.get_rows, g.mul }) flagged = flagged && (cg->nodes[m]->flags & GGML_TENSOR_FLAG_COMPUTE) && f->into[m] < 0;
            if (!flagged) continue;
            f->scale_of[i] = (int32_t) f->scales.size();
            f->scales.push_back(g);
            for (int m : { g.repeat, g.get_rows, g.mul }) f->into[m] = i;
            f->n_pairs++;
        }
    }
}

// The state cell group of a GATED_DELTA_NET node i (tsr_gdn_cell, SW-82), in the two shapes llama.cpp's build_rs /
// build_recurrent_attn gives the graph (tsr_gdn_state_shape tries the first, then the second; no addresses and no values).
//
// The state read from the cache (tsr_gdn_view_shape; build_rs from_cache, llama.cpp's graph without rollback snapshots): the state
// operand is RESHAPE nodes over a VIEW of the cache cells the sequences own (rs_head ..), the new state is the VIEW of the
// node's result behind the attention rows, and its only reader is one CPY into the same cells. The gather and the move of
// the cells that a new sequence or a rejection needs are separate nodes before the GATED_DELTA_NET (zero rows when every
// sequence keeps its cell). Nothing else reads the cell view or the result's state rows. The record reads the cells and writes the
// new state back into them whatever the graph moved there before it: the group is in place by structure.
//
// The state gathered (tsr_gdn_gather_shape; the rollback snapshots, SW-83): the state operand is RESHAPE / VIEW (offset
// 0) nodes over GET_ROWS(RESHAPE(cache), ids) with one id per sequence (no extra states); the new state is the same VIEW, and its
// only reader is one CPY into rows of the same cache. Nothing else reads the gathered copy or the result's state rows. The
// group is in place when the ids say that every sequence keeps its cell (tsr_gdn_state_group reads them).
//
// In both, no node between the state's first read (the gather, the GATED_DELTA_NET) and the CPY touches the cache rows the CPY
// writes (tsr_gdn_state_group, by address).
// The CPY of the new state of the GATED_DELTA_NET `node` (the node i): after it, with a source that is a view of its result at
// att_bytes. -1 when there is none, -2 when there are two.
static int tsr_gdn_state_cpy(const ggml_cgraph * cg, int i, const ggml_tensor * node, size_t att_bytes) {
    int ik = -1;
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        const int32_t v = ix->find(node);
        for (int32_t k = v < 0 ? 0 : ix->vsrc_head[(size_t) v]; v >= 0 && k < ix->vsrc_head[(size_t) v + 1]; ++k) {
            const int j = ix->vsrc[(size_t) k].node;
            const ggml_tensor * u = cg->nodes[j];
            if (j > i && ix->vsrc[(size_t) k].slot == 0 && u->op == GGML_OP_CPY && u->src[0]->view_offs == att_bytes) {
                if (ik >= 0) return -2;
                ik = j;
            }
        }
        return ik;
    }
    for (int j = i + 1; j < cg->n_nodes; ++j) {
        const ggml_tensor * u = cg->nodes[j];
        if (u->op == GGML_OP_CPY && u->src[0] != nullptr && u->src[0]->view_src == node && u->src[0]->view_offs == att_bytes) {
            if (ik >= 0) return -2;
            ik = j;
        }
    }
    return ik;
}

// Another reader of the state operand's chain (and of the gathered copy, when there is one) or of the result's state rows: a node that is
// not the GATED_DELTA_NET, its CPY, the gather, an empty node or a member of the chain, and that lists a member of the chain or the gather as a
// source, or a view of the result at or after att_bytes.
static bool tsr_gdn_foreign_reader(const ggml_cgraph * cg, const ggml_tensor * node, const ggml_tensor * cpy, const ggml_tensor * gather,
                                   const std::vector<const ggml_tensor *> & chain, size_t att_bytes) {
    const auto in_chain = [&](const ggml_tensor * x) { return std::find(chain.begin(), chain.end(), x) != chain.end(); };
    const auto skipped = [&](const ggml_tensor * u) {
        return u == node || u == cpy || (gather != nullptr && u == gather) || ggml_is_empty(u) || in_chain(u);
    };
    if (const tsr_graph_index * ix = tsr_graph_index_for(cg)) {
        std::vector<std::pair<int, int>> rd;
        std::vector<const ggml_tensor *> guarded(chain);
        if (gather != nullptr) guarded.push_back(gather);
        for (const ggml_tensor * x : guarded) {
            tsr_graph_readers(cg, x, &rd);
            for (const auto & r : rd) {
                if (!skipped(cg->nodes[r.first])) return true;
            }
        }
        const int32_t v = ix->find(node);
        for (int32_t k = v < 0 ? 0 : ix->vsrc_head[(size_t) v]; v >= 0 && k < ix->vsrc_head[(size_t) v + 1]; ++k) {
            const tsr_graph_index::reader & r = ix->vsrc[(size_t) k];
            if (!skipped(cg->nodes[r.node]) && cg->nodes[r.node]->src[r.slot]->view_offs >= att_bytes) return true;
        }
        return false;
    }
    for (int j = 0; j < cg->n_nodes; ++j) {
        const ggml_tensor * u = cg->nodes[j];
        if (skipped(u)) continue;
        for (int q = 0; q < GGML_MAX_SRC; ++q) {
            const ggml_tensor * x = u->src[q];
            if (x == nullptr) continue;
            if ((gather != nullptr && x == gather) || in_chain(x)) return true;
            if (x->view_src == node && x->view_offs >= att_bytes) return true;
        }
    }
    return false;
}

static bool tsr_gdn_gather_shape(const ggml_cgraph * cg, int i, tsr_gdn_shape * sh) {
    const ggml_tensor * node = cg->nodes[i];
    if (node->src[5] == nullptr || node->src[0] == nullptr || node->src[2] == nullptr || tsr_gdn_is_replay(node)) {
        return false;                                             // the replay form keeps no snapshots: tsr_gdn_view_shape
    }
    const int64_t Sv = node->src[2]->ne[0], Hv = node->src[2]->ne[1], T = node->src[2]->ne[2], ns = node->src[2]->ne[3];
    const int64_t nw = std::min<int64_t>(T, tsr_param_i32(node, 0));     // snapshot slots the graph's CPY writes (SW-83)
    if (nw < 1 || (nw > 1 && ns != 1)) {
        return false;
    }
    std::vector<const ggml_tensor *> chain;                     // the RESHAPE / VIEW nodes from the state operand to the gather
    const ggml_tensor * t = node->src[5];
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || (t->op == GGML_OP_VIEW && t->view_offs == 0))) {
        chain.push_back(t);
        t = t->src[0];
    }
    if (t == nullptr || t->op != GGML_OP_GET_ROWS || t->src[0] == nullptr || t->src[1] == nullptr || t->type != GGML_TYPE_F32 ||
        t->ne[0] != Sv * Sv * Hv || t->ne[1] != ns || t->src[1]->type != GGML_TYPE_I32 || t->src[1]->ne[0] != ns ||
        t->src[1]->ne[1] != 1 || t->src[1]->ne[2] != 1 || !ggml_is_contiguous(t->src[1])) {
        return false;
    }
    const ggml_tensor * gather = t;
    for (const ggml_tensor * m : chain) {
        if ((m->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;                                         // someone outside the graph reads the gathered copy
        }
    }
    if ((gather->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * cache = gather->src[0]->view_src != nullptr ? gather->src[0]->view_src : gather->src[0];
    if (cache->type != GGML_TYPE_F32 || cache->ne[0] != Sv * Sv * Hv || (uint64_t) cache->nb[1] != 4ull * (uint64_t) (Sv * Sv * Hv)) {
        return false;
    }
    const int ig = tsr_index_of(cg, gather);
    // the new state's view and its CPY
    const size_t att_bytes = (size_t) (4 * Sv * Hv * T * ns);
    const int ik = tsr_gdn_state_cpy(cg, i, node, att_bytes);
    if (ik == -2) {
        return false;                                             // two copies of the state
    }
    if (ig < 0 || ig >= i || ik < 0 || (gather->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (cg->nodes[ik]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * cpy = cg->nodes[ik];
    const ggml_tensor * ns_view = cpy->src[0];
    if (cpy->type != GGML_TYPE_F32 || cpy->view_src != cache || ggml_nelements(cpy) != Sv * Sv * Hv * ns * nw ||
        ggml_nelements(ns_view) != ggml_nelements(cpy) || cpy->view_offs % cache->nb[1] != 0 || !ggml_is_contiguous(ns_view)) {
        return false;
    }
    if (nw > 1 && (cpy->ne[0] != Sv * Sv * Hv || cpy->ne[1] != 1 || cpy->ne[2] != nw || cpy->ne[3] != 1 ||
                   cpy->nb[2] % cache->nb[1] != 0 || cpy->nb[2] == 0)) {
        return false;                                             // the slots are not nw groups of the cache
    }
    // readers: of the gathered copy (its chain and the node; empty views of zero rows aside), of the new state (the CPY only)
    if (tsr_gdn_foreign_reader(cg, node, cpy, gather, chain, att_bytes)) {
        return false;                                             // another reader of the gathered state or of the result's state rows
    }
    sh->gather = ig;
    sh->cpy = ik;
    sh->slots = (uint32_t) nw;
    sh->n_seq = (uint32_t) ns;
    sh->cell0 = (int32_t) (cpy->view_offs / cache->nb[1]);
    sh->ids = gather->src[1];
    return true;
}

static bool tsr_gdn_view_shape(const ggml_cgraph * cg, int i, tsr_gdn_shape * sh) {
    const ggml_tensor * node = cg->nodes[i];
    if (node->src[5] == nullptr || node->src[0] == nullptr || node->src[2] == nullptr) {
        return false;
    }
    const bool replay = tsr_gdn_is_replay(node);
    if (replay && (node->src[6] == nullptr || node->src[7] == nullptr || node->src[8] == nullptr || node->src[9] == nullptr ||
                   tsr_param_i32(node, 1) < 1)) {
        return false;                                             // half a replay form
    }
    const int64_t Sv = node->src[2]->ne[0], Hv = node->src[2]->ne[1], T = node->src[2]->ne[2], ns = node->src[2]->ne[3];
    if (std::min<int64_t>(T, tsr_param_i32(node, 0)) != 1) {
        return false;                                             // snapshot slots: the gathered form
    }
    const int64_t D = Sv * Sv * Hv;
    std::vector<const ggml_tensor *> chain;                     // the RESHAPE nodes of the state operand and the VIEW of the cells
    const ggml_tensor * t = node->src[5];
    while (t != nullptr && t->op == GGML_OP_RESHAPE) {
        chain.push_back(t);
        t = t->src[0];
    }
    if (t == nullptr || t->op != GGML_OP_VIEW || t->view_src == nullptr) {
        return false;
    }
    chain.push_back(t);
    const ggml_tensor * view = t, * cache = t->view_src;
    if (cache->op != GGML_OP_NONE || cache->type != GGML_TYPE_F32 || cache->ne[0] != D || (uint64_t) cache->nb[1] != 4ull * (uint64_t) D ||
        view->type != GGML_TYPE_F32 || view->ne[0] != D || view->ne[1] != ns || view->ne[2] != 1 || view->ne[3] != 1 ||
        (ns > 1 && (uint64_t) view->nb[1] != 4ull * (uint64_t) D) || view->view_offs % cache->nb[1] != 0) {
        return false;
    }
    for (const ggml_tensor * m : chain) {
        if ((m->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || m->view_src != cache || m->view_offs != view->view_offs) {
            return false;                                         // someone outside the graph reads the cells; not one run of cells
        }
    }
    // the new state's view and its CPY
    const size_t att_bytes = (size_t) (4 * Sv * Hv * T * ns);
    const int ik = tsr_gdn_state_cpy(cg, i, node, att_bytes);
    if (ik == -2) {
        return false;                                             // two copies of the state
    }
    if (ik < 0 || (cg->nodes[ik]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * cpy = cg->nodes[ik];
    const ggml_tensor * ns_view = cpy->src[0];
    if (cpy->type != GGML_TYPE_F32 || cpy->view_src != cache || cpy->view_offs != view->view_offs || cpy->ne[0] != D ||
        cpy->ne[1] != ns || cpy->ne[2] != 1 || cpy->ne[3] != 1 || (ns > 1 && (uint64_t) cpy->nb[1] != 4ull * (uint64_t) D) ||
        ggml_nelements(ns_view) != D * ns || !ggml_is_contiguous(ns_view)) {
        return false;                                             // the CPY does not write the cells the state is read from
    }
    // readers of the cell view (its chain), and of the result's state rows (the CPY only)
    if (tsr_gdn_foreign_reader(cg, node, cpy, nullptr, chain, att_bytes)) {
        return false;                                             // another reader of the state cells' view or of the result's state rows
    }
    sh->gather = -1;
    sh->cpy = ik;
    sh->slots = 1;
    sh->n_seq = (uint32_t) ns;
    sh->cell0 = (int32_t) (view->view_offs / cache->nb[1]);
    sh->ids = nullptr;
    sh->from_cache = true;
    sh->replay = replay;
    for (int q = 0; replay && q < 3; ++q) {                       // the GET_ROWS that gathered the pending rows (earlier nodes)
        const ggml_tensor * g = node->src[6 + q];
        while (g != nullptr && (g->op == GGML_OP_RESHAPE || g->op == GGML_OP_VIEW)) g = g->src[0];
        if (g != nullptr && g->op == GGML_OP_GET_ROWS) {
            const int j = tsr_index_of(cg, g);
            if (j >= 0 && j < i) sh->pend[q] = j;
        }
    }
    return true;
}

bool tsr_gdn_state_shape(const ggml_cgraph * cg, int i, tsr_gdn_shape * sh) {
    *sh = tsr_gdn_shape();
    return tsr_gdn_view_shape(cg, i, sh) || tsr_gdn_gather_shape(cg, i, sh);
}

static bool tsr_gdn_state_group(const tsr_build_env & env, const ggml_cgraph * cg, int i, tsr_gdn_cell * c) {
    tsr_gdn_shape sh;
    if (!env.gdn_cell || !tsr_gdn_state_shape(cg, i, &sh)) {
        return false;
    }
    if (sh.from_cache) {
        // The cells the CPY writes are the cells the record reads: nothing between the node and the CPY may touch them.
        // The ids and the moves of the graph are other nodes, ahead of this one.
        const tsr_vrange rv = tsr_bytes_of(cg->nodes[sh.cpy]);
        if (rv.lo == 0) {
            return false;
        }
        for (int j = i + 1; j < sh.cpy; ++j) {
            const ggml_tensor * u = cg->nodes[j];
            if ((u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(u) || ggml_is_empty(u)) continue;
            bool clash = tsr_vr_overlap(tsr_bytes_of(u), rv);
            for (int q = 0; q < GGML_MAX_SRC && !clash; ++q) {
                clash = u->src[q] != nullptr && tsr_vr_overlap(tsr_bytes_of(u->src[q]), rv);
            }
            if (clash) {
                return false;
            }
        }
        c->gather = -1;
        c->cpy = sh.cpy;
        c->ids = nullptr;
        c->n = sh.n_seq;
        c->cell0 = sh.cell0;
        c->slots = 1;
        c->in_place = true;
        c->absorb_cpy = true;
        if (sh.replay) {
            const ggml_tensor * node = cg->nodes[i];
            c->replay = true;
            c->rep_n = node->src[9];
            c->n_pend = (uint32_t) tsr_param_i32(node, 1);
            c->keep = tsr_param_i32(node, 2) != 0;
            // SW-112: the replay record may run at the last of the gathers of the pending rows (where Tesseract Pivot hoists them,
            // PV-17), when every node of the layer that fills, gathers or moves the cells of the state is before it: it reads the
            // cell and writes it in place, so a node that clears or moves the cell must not come after it. Else at the node.
            int last = -1;
            for (int q = 0; q < 3; ++q) {
                c->pend[q] = sh.pend[q];
                last = sh.pend[q] < 0 || last < -1 ? -2 : std::max(last, sh.pend[q]);
            }
            c->emit_at = i;
            if (last >= 0 && last < i) {
                const ggml_tensor * cache = tsr_base(cg->nodes[sh.cpy]);
                bool ok = true;
                for (int j = 0; j < cg->n_nodes && ok; ++j) {
                    const ggml_tensor * u = cg->nodes[j];
                    if (j == i || j == sh.cpy || j == last || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(u)) continue;
                    bool touches = tsr_base(u) == cache;
                    for (int q = 0; q < GGML_MAX_SRC && !touches; ++q) {
                        touches = u->src[q] != nullptr && tsr_base(u->src[q]) == cache;
                    }
                    ok = !touches || j < last;
                }
                if (ok) {
                    c->emit_at = last;
                }
            }
        }
        return true;
    }
    if (!env.read_i32) {
        return false;
    }
    const int ig = sh.gather, ik = sh.cpy;
    const ggml_tensor * gather = cg->nodes[ig];
    const ggml_tensor * cpy = cg->nodes[ik];
    const ggml_tensor * cache = gather->src[0]->view_src != nullptr ? gather->src[0]->view_src : gather->src[0];
    const int64_t ns = sh.n_seq, nw = sh.slots;

    // nothing between the gather and the CPY (but the group's own nodes) touches the cache rows the CPY writes: the record
    // reads them at the node's position and writes them there
    const tsr_vrange rb = tsr_bytes_of(cpy);
    if (rb.lo == 0) {
        return false;
    }
    for (int j = ig + 1; j < ik; ++j) {
        const ggml_tensor * u = cg->nodes[j];
        if (j == i || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(u) || ggml_is_empty(u)) continue;
        bool clash = tsr_vr_overlap(tsr_bytes_of(u), rb);
        for (int q = 0; q < GGML_MAX_SRC && !clash; ++q) {
            clash = u->src[q] != nullptr && tsr_vr_overlap(tsr_bytes_of(u->src[q]), rb);
        }
        if (clash) {
            return false;
        }
    }
    std::vector<int32_t> ids;
    if (!env.read_i32(gather->src[1], &ids) || ids.size() != (size_t) ns) {
        return false;
    }
    c->gather = ig;
    c->cpy = ik;
    c->ids = gather->src[1];
    c->n = (uint32_t) ns;
    c->cell0 = (int32_t) (cpy->view_offs / cache->nb[1]);
    c->slots = (uint32_t) nw;
    c->in_place = true;
    for (int64_t j = 0; j < ns; ++j) {
        c->in_place = c->in_place && ids[(size_t) j] == c->cell0 + (int32_t) j;
    }
    c->absorb_cpy = c->in_place || nw > 1;   // not in place with one slot: the gather, the record and the CPY (three passes)
    return true;
}


// ---------------------------------------------------------------------------------------------
// The PLE convolution (SW-120, tsr-build.h)
// ---------------------------------------------------------------------------------------------
bool tsr_is_ple_conv_weight(const ggml_tensor * w) {
    return w != nullptr && (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32) && strstr(w->name, "ple_conv1d") != nullptr &&
           w->ne[0] == TSR_PLE_KERN && w->ne[1] == 1 && w->ne[2] > 0 && (w->ne[2] & 15) == 0 && w->ne[3] == 1 && ggml_is_contiguous(w);
}

// The chain of build_ple's convolution, from its MUL_MAT up (shapes: the window [9 + T, C, n_seqs] as [9 + T, 1, C n_seqs], the IM2COL
// [4, T, C n_seqs] as [4, T, C, n_seqs], the product [1, T, C, n_seqs]).
static bool tsr_ple_conv_parts_of(const ggml_tensor * mm, tsr_conv_parts * p, std::string * why) {
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || !tsr_is_ple_conv_weight(mm->src[0]) || mm->type != GGML_TYPE_F32 ||
        mm->src[2] != nullptr || mm->src[3] != nullptr) {
        return tsr_fail(why, "not the MUL_MAT of the PLE convolution");
    }
    const ggml_tensor * w = mm->src[0], * x4 = mm->src[1];
    const ggml_tensor * im = x4 != nullptr && x4->op == GGML_OP_RESHAPE ? x4->src[0] : nullptr;
    if (im == nullptr || im->op != GGML_OP_IM2COL || im->type != GGML_TYPE_F32 || im->src[0] == nullptr || im->src[1] == nullptr) {
        return tsr_fail(why, "PLE convolution: the MUL_MAT does not read a RESHAPE of an IM2COL");
    }
    int32_t ip[7];
    memcpy(ip, im->op_params, sizeof(ip));
    const ggml_tensor * kshape = im->src[0], * pad = im->src[1];
    if (ip[0] != 1 || ip[1] != 0 || ip[2] != 0 || ip[3] != 0 || ip[4] != TSR_PLE_DIL || ip[5] != 0 || ip[6] != 0 ||
        kshape->ne[0] != TSR_PLE_KERN || kshape->ne[1] != 1) {
        return tsr_fail(why, "PLE convolution: the IM2COL is not 1-D, stride 1, no padding, %d taps at dilation %d", (int) TSR_PLE_KERN,
                        (int) TSR_PLE_DIL);
    }
    const ggml_tensor * concat = pad->op == GGML_OP_RESHAPE ? pad->src[0] : nullptr;
    tsr_conv_parts q;
    if (concat == nullptr || !tsr_conv_concat_ok(concat, &q, why)) {
        return tsr_fail(why, "PLE convolution: the IM2COL does not read a RESHAPE of the CONCAT of the history and the tokens");
    }
    const int64_t C = q.C, T = q.T, ns = q.ns;
    if (q.dc != TSR_PLE_DCONV || q.dc > opl::sconv::D_CONV_MAX || (C & 15) != 0 || w->ne[2] != C || pad->ne[0] != concat->ne[0] ||
        pad->ne[1] != 1 || pad->ne[2] != C * ns || pad->ne[3] != 1 || im->ne[0] != TSR_PLE_KERN || im->ne[1] != T || im->ne[2] != C * ns ||
        im->ne[3] != 1 || x4->ne[0] != TSR_PLE_KERN || x4->ne[1] != T || x4->ne[2] != C || x4->ne[3] != ns || mm->ne[0] != 1 ||
        mm->ne[1] != T || mm->ne[2] != C || mm->ne[3] != ns || !ggml_is_contiguous(mm)) {
        return tsr_fail(why, "PLE convolution shape: d_conv %u (%u), C %lld (a multiple of 16), T %lld, n_seqs %lld", q.dc, TSR_PLE_DCONV,
                        (long long) C, (long long) T, (long long) ns);
    }
    *p = q;
    p->w = w;
    p->ple = true;
    p->im2col = im;
    return true;
}

// build_ple's tail after the MUL_MAT: PERMUTE(2, 1, 0, 3), CONT [C, T, 1, n_seqs], then RESHAPE and SILU of the same values.
static bool tsr_ple_tail_ok(const ggml_tensor * mm, const ggml_tensor * cont, const ggml_tensor * silu, std::string * why) {
    if (cont == nullptr || cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || cont->src[0] == nullptr ||
        cont->src[0]->op != GGML_OP_PERMUTE || cont->src[0]->src[0] != mm || cont->view_src != nullptr || !ggml_is_contiguous(cont) ||
        cont->ne[0] != mm->ne[2] || cont->ne[1] != mm->ne[1] || cont->ne[2] != 1 || cont->ne[3] != mm->ne[3]) {
        return tsr_fail(why, "PLE convolution: the MUL_MAT's result is not permuted into a CONT of [C, T, 1, n_seqs]");
    }
    if (silu != nullptr) {
        const ggml_tensor * v = silu->src[0];
        if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->type != GGML_TYPE_F32 || v == nullptr ||
            v->op != GGML_OP_RESHAPE || v->src[0] != cont || ggml_nelements(silu) != ggml_nelements(cont) || silu->view_src != nullptr ||
            !ggml_is_contiguous(silu)) {
            return tsr_fail(why, "PLE convolution: not a SILU of the CONT's values");
        }
    }
    return true;
}

bool tsr_lower_ple_conv(const tsr_build_env & env, bool probe, const ggml_tensor * mm, const ggml_tensor * cont, const ggml_tensor * silu,
                        const ggml_tensor * cpy, tsr_rec * r, tsr_rec * hop, bool * hopped, std::string * why,
                        const std::vector<const ggml_tensor *> * slots) {
    *hopped = false;
    tsr_conv_parts p;
    if (!tsr_ple_conv_parts_of(mm, &p, why)) {
        return false;
    }
    if (!tsr_kind_in_image(env.kinds, opl::K_SSM_CONV) || !tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "PLE convolution: SSM_CONV or CPY is not in the booted image (%s)", env.image.c_str());
    }
    const uint32_t Lc = p.C / 16u;
    const uint64_t rows = (uint64_t) p.T * p.ns;
    tsr_rows Y;                                        // where the result is wanted
    const ggml_tensor * tail = nullptr;
    if (probe) {
        Y.h = 0;
        Y.rows = rows;
        Y.stride = Lc;
        Y.elems = p.C;
    } else {
        if (!tsr_ple_tail_ok(mm, cont, silu, why)) {
            return false;
        }
        tail = silu != nullptr ? silu : cont;
        if (!tsr_out_rows(env, false, tail, "result", &Y, why)) {
            return false;
        }
        if (Y.rows != rows || (rows > 1 && Y.stride < Lc)) {
            return tsr_fail(why, "PLE convolution: the result rows are not a single run of T·n_seqs rows");
        }
    }
    // ggml-alloc frees the window after the IM2COL that reads it, so the result tensor may lie over it: then through the scratch
    tsr_rows D = Y;
    if (!probe && (env.ple_hop || tsr_vr_overlap(tsr_bytes_of(p.concat), tsr_bytes_of(tail)))) {
        const uint64_t bytes = rows * Lc * TSR_LINE_BYTES;
        tsr_tloc sc;
        if (!env.scratch || !env.scratch(bytes, &sc) || sc.off % TSR_BEAT_BYTES != 0 ||
            (sc.off / TSR_BEAT_BYTES) + rows * Lc > 0x0FFFFFFFull) {
            return tsr_fail(why, "PLE convolution: its result overlaps the window, and there is no device scratch of %llu KiB",
                            (unsigned long long) (bytes / 1024));
        }
        D.h = tsr_dram_handle(sc.ch, sc.off);
        D.stride = Lc;
        *hopped = true;
        hop->kind = opl::K_CPY;
        hop->n_args = opl::cpy::NARGS;
        const opl::cpy_args w{ Y.h, Y.stride, D.h, Lc, Lc, (uint32_t) rows };
        opl::put_args(w, hop->args);
        if (!tsr_plan_ok(env, *hop, why)) {
            return false;
        }
    }
    *r = tsr_rec();
    if (!tsr_conv_group_record(env, probe, p, nullptr, &D, silu != nullptr, cpy, r, why, slots)) {
        return false;
    }
    return tsr_plan_ok(env, *r, why);
}

// The SSM_CONV group of node i by the structure of the graph alone (tsr-build.h): its CONCAT (earlier), the state CPYs (one for
// the final state or, with rollback snapshots, one per slot; all before the SSM_CONV, all reading views of the CONCAT, which
// has no other reader) and the SILU that follows it (the SSM_CONV's only user), if there is one.
bool tsr_conv_group_shape(const ggml_cgraph * cg, int i, tsr_conv_shape * out) {
    const int n = cg->n_nodes;
    const ggml_tensor * node = cg->nodes[i];
    const bool ple = node->op == GGML_OP_MUL_MAT && tsr_is_ple_conv_weight(node->src[0]);     // SW-120: the anchor is its MUL_MAT
    if (node->op != GGML_OP_SSM_CONV && !ple) return false;
    tsr_conv_parts p;
    if (!(ple ? tsr_ple_conv_parts_of(node, &p, nullptr) : tsr_conv_parts_of(node, &p, nullptr))) {
        return false;
    }
    if (p.replay) {
        // SW-113: the CONT of the window (earlier, read by this SSM_CONV only) and the SILU that follows
        int icont = -1;
        for (int j = i - 1; j >= 0 && icont < 0; --j) {
            if (cg->nodes[j] == p.cont) icont = j;
        }
        if (icont < 0 || !ggml_node_has_n_uses(cg, icont, 1) || (p.cont->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        out->cont = icont;
        if (ggml_node_has_n_uses(cg, i, 1)) {
            const int k = tsr_fusion_user(cg, i);
            const ggml_tensor * u = k >= 0 ? cg->nodes[k] : nullptr;
            if (u != nullptr && (u->flags & GGML_TENSOR_FLAG_COMPUTE) && u->op == GGML_OP_UNARY &&
                ggml_get_unary_op(u) == GGML_UNARY_OP_SILU && u->src[0] == node) {
                out->silu = k;
            }
        }
        return true;
    }
    int ic = -1, icpy = -1, isilu = -1;
    for (int j = i - 1; j >= 0 && ic < 0; --j) {
        if (cg->nodes[j] == p.concat) ic = j;
    }
    // the state CPYs: one (the final state) or, with rollback snapshots (SW-83), one per slot of the cache's groups. Each
    // reads its own VIEW of the CONCAT (the CONCAT's uses: the SSM_CONV and those views)
    std::vector<int32_t> cpys;
    const int64_t keep = p.dc - 1;
    for (int j = ic + 1; j < n && ic >= 0; ++j) {
        const ggml_tensor * u = cg->nodes[j];
        if (u->op == GGML_OP_CPY && u->src[0] != nullptr && u->src[0]->view_src == p.concat) {
            cpys.push_back(j);
            if (u->src[0]->view_offs == (size_t) ((p.concat->ne[0] - keep) * 4)) {
                if (icpy >= 0) {
                    icpy = -2;             // two copies of the final state: not the group
                    break;
                }
                icpy = j;
            }
        }
    }
    bool cpys_ok = icpy >= 0 && !cpys.empty() && ic >= 0 && ggml_node_has_n_uses(cg, ic, 1 + (int) cpys.size());
    for (size_t q = 0; q < cpys.size() && cpys_ok; ++q) {
        const ggml_tensor * u = cg->nodes[cpys[q]];
        cpys_ok = cpys[q] < i && tsr_conv_state_cpy_ok(u, nullptr) && (u->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                  (cpys.size() == 1 || (u->view_src != nullptr && u->view_src == cg->nodes[icpy]->view_src));
    }
    if (!cpys_ok) {
        return false;
    }
    if (ple) {
        // IM2COL (between the CONCAT and the MUL_MAT), then PERMUTE, CONT, RESHAPE, SILU after the MUL_MAT. The window the record reads
        // is dead for ggml-alloc after the IM2COL: the nodes from there to the last of the group must be the group's own
        int iim = -1, iperm = -1, icont = -1, ires = -1, isilu = -1;
        for (int j = ic + 1; j < i && ic >= 0; ++j) {
            if (cg->nodes[j] == p.im2col) iim = j;
        }
        for (int j = i + 1; j < n; ++j) {
            const ggml_tensor * u = cg->nodes[j];
            if (iperm < 0 && u->op == GGML_OP_PERMUTE && u->src[0] == node) {
                iperm = j;
            } else if (iperm >= 0 && icont < 0 && u->op == GGML_OP_CONT && u->src[0] == cg->nodes[iperm]) {
                icont = j;
                break;
            }
        }
        if (iim < 0 || icont < 0 || ggml_node_get_use_count(cg, i) != 1 || ggml_node_get_use_count(cg, iperm) != 1 ||
            (cg->nodes[icont]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !tsr_ple_tail_ok(node, cg->nodes[icont], nullptr, nullptr)) {
            return false;
        }
        if (ggml_node_get_use_count(cg, icont) == 1) {
            for (int j = icont + 1; j < n && isilu < 0; ++j) {
                const ggml_tensor * u = cg->nodes[j];
                if (ires < 0 && u->op == GGML_OP_RESHAPE && u->src[0] == cg->nodes[icont]) {
                    ires = j;
                } else if (ires >= 0 && u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SILU && u->src[0] == cg->nodes[ires] &&
                           ggml_node_get_use_count(cg, ires) == 1 && (u->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                           tsr_ple_tail_ok(node, cg->nodes[icont], u, nullptr)) {
                    isilu = j;
                }
            }
        }
        const int last = isilu >= 0 ? isilu : icont;
        for (int j = iim + 1; j <= last; ++j) {
            const ggml_tensor * u = cg->nodes[j];
            if (j == i || j == iperm || j == icont || j == ires || j == isilu || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                tsr_node_is_noop(u)) {
                continue;
            }
            return false;
        }
        out->concat = ic;
        out->cpy = icpy;
        out->cpys = cpys;
        out->silu = isilu;
        out->im2col = iim;
        out->ple_cont = icont;
        out->ple = true;
        return true;
    }
    if (ggml_node_has_n_uses(cg, i, 1)) {
        const int k = tsr_fusion_user(cg, i);
        const ggml_tensor * u = k >= 0 ? cg->nodes[k] : nullptr;
        if (u != nullptr && (u->flags & GGML_TENSOR_FLAG_COMPUTE) && u->op == GGML_OP_UNARY &&
            ggml_get_unary_op(u) == GGML_UNARY_OP_SILU && u->src[0] == node) {
            isilu = k;
        }
    }
    out->concat = ic;
    out->cpy = icpy;
    out->cpys = cpys;
    out->silu = isilu;
    return true;
}

tsr_fusion tsr_build_fusion(const tsr_build_env & env, const ggml_cgraph * cg) {
    const tsr_graph_scope scope(cg);
    tsr_fusion f;
    const int n = cg->n_nodes;
    f.with.assign(n, -1);
    f.into.assign(n, -1);
    f.softcap_mid.assign(n, -1);
    f.softcap_tail.assign(n, -1);
    f.cap_first.assign(n, -1);
    f.cap_mid.assign(n, -1);
    f.cap_tail.assign(n, -1);
    f.route_of.assign(n, -1);
    f.scale_of.assign(n, -1);
    f.fold_of.assign(n, -1);
    tsr_moe_groups(env, cg, &f);
    f.conv_concat.assign(n, -1);
    f.conv_cpy.assign(n, -1);
    f.conv_cpys.assign((size_t) n, {});
    f.conv_silu.assign(n, -1);
    f.conv_cont.assign(n, -1);
    f.conv_ple_im2col.assign(n, -1);
    f.conv_ple_cont.assign(n, -1);
    for (int i = 0; i < n; ++i) {            // SSM_CONV groups (tsr_lower_conv_group), the PLE convolution's (tsr_lower_ple_conv)
        const ggml_tensor * node = cg->nodes[i];
        const bool ple_anchor = node->op == GGML_OP_MUL_MAT && tsr_is_ple_conv_weight(node->src[0]);
        if ((node->op != GGML_OP_SSM_CONV && !ple_anchor) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !tsr_kind_in_image(env.kinds, opl::K_SSM_CONV)) {
            continue;
        }
        tsr_conv_shape cs;
        if (!tsr_conv_group_shape(cg, i, &cs)) {
            continue;
        }
        if (cs.cont >= 0) {                  // the replay form (SW-113): the window's CONT is its own record, only the SILU folds in
            int isilu = cs.silu;
            if (isilu >= 0 && !(f.into[isilu] < 0 && tsr_can_hoist(cg, i, isilu, nullptr, cg->nodes[isilu]))) {
                isilu = -1;
            }
            f.conv_cont[i] = cs.cont;
            f.conv_silu[i] = isilu;
            if (isilu >= 0) f.into[isilu] = i;
            f.n_pairs++;
            continue;
        }
        const int ic = cs.concat, icpy = cs.cpy;
        int isilu = cs.silu;
        const std::vector<int32_t> & cpys = cs.cpys;
        // the state CPYs move down to the SSM_CONV: no node in between touches the cache run each writes
        bool clash = false;
        for (size_t c = 0; c < cpys.size() && !clash; ++c) {
            const tsr_vrange rb = tsr_bytes_of(cg->nodes[cpys[c]]);
            clash = rb.lo == 0;
            for (int j = cpys[c] + 1; j < i && !clash; ++j) {
                const ggml_tensor * q = cg->nodes[j];
                if ((q->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || tsr_node_is_noop(q) ||
                    std::find(cpys.begin(), cpys.end(), j) != cpys.end()) continue;
                clash = tsr_vr_overlap(tsr_bytes_of(q), rb);
                for (int s = 0; s < GGML_MAX_SRC && !clash; ++s) {
                    clash = q->src[s] != nullptr && tsr_vr_overlap(tsr_bytes_of(q->src[s]), rb);
                }
            }
        }
        if (clash) continue;
        if (cs.ple) {
            // the SILU stays where it is: the record writes its tensor directly unless it lies over the window (tsr_lower_ple_conv)
            f.conv_ple_im2col[i] = cs.im2col;
            f.conv_ple_cont[i] = cs.ple_cont;
            f.into[cs.im2col] = i;
            f.into[cs.ple_cont] = i;
        } else if (isilu >= 0 && !(f.into[isilu] < 0 && tsr_can_hoist(cg, i, isilu, nullptr, cg->nodes[isilu]))) {
            isilu = -1;
        }
        f.conv_concat[i] = ic;
        f.conv_cpy[i] = icpy;
        f.conv_cpys[(size_t) i] = cpys;
        f.conv_silu[i] = isilu;
        f.into[ic] = i;
        for (int32_t k : cpys) f.into[k] = i;
        if (isilu >= 0) f.into[isilu] = i;
        f.n_pairs++;
    }
    f.gdn_cell.assign(n, tsr_gdn_cell{});
    uint32_t n_replay = 0;
    for (int i = 0; i < n; ++i) {            // GATED_DELTA_NET state cells (tsr_gdn_state_group, SW-82)
        const ggml_tensor * node = cg->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !tsr_kind_in_image(env.kinds, opl::K_GATED_DELTA_NET)) {
            continue;
        }
        if (tsr_gdn_is_replay(node)) {
            f.gdn_cell[i].slot = n_replay++;                 // the layer's sink slot, with or without a group
        }
        tsr_gdn_cell c;
        if (!tsr_gdn_state_group(env, cg, i, &c)) {
            continue;
        }
        c.slot = f.gdn_cell[i].slot;
        f.gdn_cell[i] = c;
        if (c.in_place) {
            if (c.gather >= 0) f.into[c.gather] = i;
            f.into[c.cpy] = i;
            f.n_pairs++;
        } else if (c.absorb_cpy) {
            f.into[c.cpy] = i;
            f.n_pairs++;
        }
    }
    f.hc_mix_of.assign(n, -1);
    f.hc_post_of.assign(n, -1);
    f.ple_of.assign(n, -1);
    f.qsa_score_of.assign(n, -1);
    f.qsa_sel_of.assign(n, -1);
    f.qsa_kraw_of.assign(n, -1);
    for (int i = 0; i < n; ++i) {            // the Qwen4 groups (tsr_hc_mix_match, tsr_hc_post_match, tsr_ple_gate_match): before the pairs, which skip members
        const auto free_of = [&](std::initializer_list<int> m) {
            for (int k : m) {
                if (k < 0 || f.into[k] >= 0 || f.with[k] >= 0) return false;
            }
            return true;
        };
        tsr_hc_mix_group mx;
        tsr_hc_post_group po;
        tsr_ple_gate_group pl;
        // a group is taken only when its record would plan (the weights of the mixer: 2-D, a type the device loads)
        const auto mix_plans = [&](const tsr_hc_mix_group & m) {
            const ggml_tensor * wd = cg->nodes[m.mm_down]->src[0], * wu = cg->nodes[m.mm_up]->src[0];
            tsr_rec r;
            std::string ignore;
            return wd->ne[2] == 1 && wd->ne[3] == 1 && wu->ne[2] == 1 && wu->ne[3] == 1 && tsr_type_loadable(wd->type) && tsr_type_loadable(wu->type) &&
                   tsr_lower_hc_mix(env, true, cg, m, { tsr_dev_fmt_for_type(wd->type), 0u }, { tsr_dev_fmt_for_type(wu->type), 0u }, &r, &ignore);
        };
        const auto post_plans = [&](const tsr_hc_post_group & m) {
            tsr_rec r;
            std::string ignore;
            return tsr_lower_hc_post(env, true, cg, m, &r, &ignore);
        };
        const auto ple_plans = [&](const tsr_ple_gate_group & m) {
            tsr_rec r;
            std::string ignore;
            return tsr_lower_ple_gate(env, true, cg, m, &r, &ignore);
        };
        if (cg->nodes[i]->op == GGML_OP_DSV4_HC_PRE && tsr_kind_in_image(env.kinds, opl::K_HC_MIX) && tsr_hc_mix_match(cg, i, &mx) &&
            free_of({ mx.rms, mx.mul, mx.mm_down, mx.scale, mx.silu, mx.mm_up }) && mix_plans(mx)) {
            f.hc_mix_of[i] = (int32_t) f.hc_mixes.size();
            f.hc_mixes.push_back(mx);
            for (int k : { mx.rms, mx.mul, mx.mm_down, mx.scale, mx.silu, mx.mm_up }) f.into[k] = i;
            f.n_pairs++;
        } else if (cg->nodes[i]->op == GGML_OP_DSV4_HC_POST && tsr_kind_in_image(env.kinds, opl::K_HC_POST) && tsr_hc_post_match(cg, i, &po) &&
                   free_of({ po.sigmoid, po.scale }) && post_plans(po)) {
            f.hc_post_of[i] = (int32_t) f.hc_posts.size();
            f.hc_posts.push_back(po);
            f.into[po.sigmoid] = f.into[po.scale] = i;
            f.n_pairs++;
        } else if (cg->nodes[i]->op == GGML_OP_MUL && tsr_kind_in_image(env.kinds, opl::K_PLE_GATE) && tsr_ple_gate_match(cg, i, &pl) &&
                   free_of({ pl.mul_kq, pl.sum_rows, pl.scale, pl.abs, pl.clamp, pl.sqrt, pl.sgn, pl.mul_sg, pl.sigmoid }) && ple_plans(pl)) {
            f.ple_of[i] = (int32_t) f.ples.size();
            f.ples.push_back(pl);
            for (int k : { pl.mul_kq, pl.sum_rows, pl.scale, pl.abs, pl.clamp, pl.sqrt, pl.sgn, pl.mul_sg, pl.sigmoid }) f.into[k] = i;
            f.n_pairs++;
        }
    }
    tsr_qsa_find_groups(env, cg, &f);         // the indexer of the k-pool layers (SW-125): before the pairs, which skip members
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * node = cg->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || f.into[i] >= 0 || f.conv_concat[i] >= 0 ||
            (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_RMS_NORM) || !ggml_node_has_n_uses(cg, i, 1)) {
            continue;
        }
        const int k = tsr_fusion_user(cg, i);
        if (k < 0) {
            continue;    // its user is in another graph (another split, an observed node's next call)
        }
        const ggml_tensor * u = cg->nodes[k];
        if ((u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || f.into[k] >= 0 || f.with[k] >= 0) {
            continue;
        }
        tsr_tloc l;
        if (!tsr_fuse_pair_shape(node, u)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && u->op == GGML_OP_SCALE) {
            if (!tsr_can_hoist(cg, i, k, nullptr, u)) continue;
            int mid = -1, tail = -1;
            if (ggml_node_has_n_uses(cg, k, 1) && tsr_softcap_shape(cg, k, &mid, &tail) && f.into[mid] < 0 && f.with[mid] < 0 &&
                f.into[tail] < 0 && f.with[tail] < 0 && tsr_can_hoist(cg, i, mid, nullptr, cg->nodes[mid], k) &&
                tsr_can_hoist(cg, i, tail, nullptr, cg->nodes[tail], k, mid)) {
                f.cap_first[i] = k;
                f.cap_mid[i] = mid;
                f.cap_tail[i] = tail;
                if (tsr_mm_epilogue_supported(env, opl::K_MUL_MAT_SOFTCAP)) {
                    f.softcap_mid[i] = mid;
                    f.softcap_tail[i] = tail;
                    f.into[mid] = f.into[tail] = i;
                }
            }
            if (f.softcap_tail[i] < 0 && !tsr_mm_epilogue_supported(env, opl::K_MUL_MAT_SCALE)) continue;
        } else if (node->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * b = tsr_add_other(node, u);
            const ggml_tensor * x = node->src[1];
            // the MUL_MAT must run in place (not staged): x, the ADD result and the addend on the device,
            // and its rows on lines when T > 1 (SW §9.3 step 2)
            if (!env.loc || !env.loc(x, &l) || !env.loc(u, &l) || !env.loc(b, &l) ||
                (ggml_nrows(x) > 1 && (node->ne[0] * 4) % TSR_LINE_BYTES != 0)) {
                continue;
            }
            if (!tsr_can_hoist(cg, i, k, b, u)) {
                continue;
            }
        } else {
            const ggml_tensor * w = u->src[1];
            if (!env.loc || !env.loc(w, &l) || !env.loc(u, &l)) {
                continue;
            }
            if (!tsr_can_hoist(cg, i, k, w, u)) {
                continue;
            }
        }
        f.with[i] = k;
        f.into[k] = i;
        f.n_pairs++;
    }
    return f;
}

// ---------------------------------------------------------------------------------------------
// Encoding (passes 4-6)
// ---------------------------------------------------------------------------------------------
bool tsr_fa_k_plane(const tsr_build_env & env, const ggml_tensor * fa, uint32_t * plane) {
    tsr_kv_view v;
    if (fa == nullptr || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[1] == nullptr || !env.kv_view || !env.kv_view(fa->src[1], &v) ||
        v.plane == nullptr) {
        return false;
    }
    *plane = v.plane->base_beat();
    return true;
}

bool tsr_lower_kidx_snapshot(const tsr_build_env & env, uint32_t src, uint32_t n, uint32_t dst, tsr_rec * out, std::string * why) {
    *out = tsr_rec();
    if (!tsr_kind_in_image(env.kinds, opl::K_CPY)) {
        return tsr_fail(why, "the K-index snapshot needs the CPY kind, which the booted image (%s) lacks", env.image.c_str());
    }
    if (n == 0) {
        return tsr_fail(why, "the K-index snapshot of no indices");
    }
    const uint32_t lines = (uint32_t) (((uint64_t) opl::PRE_KVIDX_BYTES * n + TSR_LINE_BYTES - 1) / TSR_LINE_BYTES);
    out->kind = opl::K_CPY;
    out->n_args = opl::cpy::NARGS;
    const opl::cpy_args a{ dst, lines, src, lines, lines, 1u };
    opl::put_args(a, out->args);
    return tsr_plan_ok(env, *out, why);
}

// ---------------------------------------------------------------------------------------------
// Graph identity (R7)
// ---------------------------------------------------------------------------------------------
static inline void tsr_mix(uint64_t * h, uint64_t v) {
    *h ^= v + 0x9e3779b97f4a7c15ull + (*h << 6) + (*h >> 2);
    *h *= 0x100000001b3ull;
}

static void tsr_mix_tensor(uint64_t * h, const ggml_tensor * t) {
    tsr_mix(h, (uint64_t) (uintptr_t) t);
    tsr_mix(h, (uint64_t) (uintptr_t) t->data);
    tsr_mix(h, (uint64_t) t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        tsr_mix(h, (uint64_t) t->ne[d]);
        tsr_mix(h, (uint64_t) t->nb[d]);
    }
}

uint64_t tsr_graph_key(const ggml_cgraph * cg, uint64_t salt) {
    uint64_t h = 0xcbf29ce484222325ull;
    tsr_mix(&h, salt);
    tsr_mix(&h, (uint64_t) cg->n_nodes);
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * n = cg->nodes[i];
        tsr_mix_tensor(&h, n);
        tsr_mix(&h, (uint64_t) n->op);
        tsr_mix(&h, (uint64_t) n->flags);
        for (size_t w = 0; w < GGML_MAX_OP_PARAMS / sizeof(int32_t); ++w) {
            tsr_mix(&h, (uint64_t) (uint32_t) n->op_params[w]);
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] != nullptr) {
                tsr_mix(&h, (uint64_t) s);
                tsr_mix_tensor(&h, n->src[s]);
            }
        }
    }
    return h;
}
