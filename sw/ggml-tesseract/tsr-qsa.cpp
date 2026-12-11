// tsr-qsa.cpp — see tsr-qsa.h
#include "tsr-qsa.h"

#include <algorithm>
#include <cstdio>

#include "tsr/plan.hpp"
#include "tsr_ref_at.h"

namespace opl = tsr::opl;

namespace {
bool fail(std::string * why, const char * fmt, int a = 0, int b = 0, int c = 0, int d = 0) {
    if (why != nullptr) {
        char buf[256];
        snprintf(buf, sizeof buf, fmt, a, b, c, d);
        *why = buf;
    }
    return false;
}
}  // namespace

bool tsr_qsa_build(const tsr_qsa_inputs & in, uint32_t mask_h, tsr_qsa_desc * out, std::string * why) {
    *out = tsr_qsa_desc();
    if (in.n_tokens == 0 || in.n_pool == 0 || in.n_kv == 0 || in.k == 0 || in.pool_cells == nullptr || in.pool_idxs == nullptr ||
        in.pool_mask == nullptr || in.tail_idxs == nullptr) {
        return fail(why, "QSA inputs: %u tokens, %u pools, K %u", in.n_tokens, in.n_pool, in.k);
    }
    if (in.new_pool_pos != nullptr) {
        for (uint32_t i = 0; i < in.n_new; ++i) {
            const int32_t p0 = in.new_pool_pos[i], p1 = in.new_pool_pos[in.n_new + i], p2 = in.new_pool_pos[2u * in.n_new + i];
            if (p0 != p1 || p0 != p2) {
                return fail(why, "QSA new pool %u has M-RoPE positions that differ between sections (t %d, h %d, w %d)", i, p0, p1, p2);
            }
        }
    }
    out->rows.resize(in.n_tokens);
    out->all_linear = out->all_small = true;
    for (uint32_t t = 0; t < in.n_tokens; ++t) {
        tsr_qsa_row & r = out->rows[t];
        const uint16_t * m = in.pool_mask + (size_t) t * in.n_pool;
        uint32_t p = 0;
        while (p < in.n_pool && m[p] != 0x0000u) {
            if (m[p] != 0xFC00u) return fail(why, "QSA pool mask row %u holds a value that is neither 0 nor -inf (0x%04x)", t, m[p]);
            ++p;
        }
        r.p0 = p;
        while (p < in.n_pool && m[p] == 0x0000u) ++p;
        r.nv = p - r.p0;
        for (; p < in.n_pool; ++p) {
            if (m[p] != 0xFC00u) return fail(why, "QSA pool mask row %u is not one run of visible pools", t);
        }
        if (r.nv == 0) r.p0 = 0;
        // the tail
        r.n_tail = 0;
        for (uint32_t k = 0; k < 3u; ++k) {
            const int32_t c = in.tail_idxs[(size_t) t * 3u + k];
            if (c >= 0 && (uint32_t) c < in.n_kv) {
                if (r.n_tail != k) return fail(why, "QSA tail row %u has a cell after a missing one", t);
                r.tail[r.n_tail++] = (uint32_t) c;
            }
        }
        // linear?
        bool lin = true;
        uint32_t a = 0;
        if (r.nv > 0) {
            if (r.p0 + r.nv > in.n_pool) return fail(why, "QSA pool mask row %u runs past the pools", t);
            const int32_t a0 = in.pool_idxs[(size_t) r.p0 * 4u];
            if (a0 < 0) return fail(why, "QSA pool %u has a negative cell", r.p0);
            a = (uint32_t) a0;
            for (uint32_t j = 0; j < r.nv && lin; ++j) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const int32_t c = in.pool_idxs[(size_t) (r.p0 + j) * 4u + k];
                    if (c < 0 || (uint32_t) c >= in.n_kv) return fail(why, "QSA pool %u has a cell outside the cache", r.p0 + j);
                    lin = lin && (uint32_t) c == a + 4u * j + k;
                }
                lin = lin && in.pool_cells[r.p0 + j] >= 0 && (uint32_t) in.pool_cells[r.p0 + j] == a + 4u * j + 3u;
            }
        } else if (r.n_tail > 0) {
            a = *std::min_element(r.tail, r.tail + r.n_tail);
        }
        if (lin) {                              // the tail cells are a + 4 nv + j, in any order
            std::vector<uint32_t> tl(r.tail, r.tail + r.n_tail);
            std::sort(tl.begin(), tl.end());
            for (uint32_t j = 0; j < r.n_tail; ++j) lin = lin && tl[j] == a + 4u * r.nv + j;
            lin = lin && (uint64_t) a + 4ull * r.nv + r.n_tail <= in.n_kv;
        }
        r.linear = lin;
        r.a = lin ? a : 0u;
        out->all_linear = out->all_linear && lin;
        out->all_small = out->all_small && r.nv <= in.k;
    }
    out->mask = !(out->all_linear && out->all_small);
    // the descriptor image
    std::vector<uint32_t> & w = out->words;
    w.assign(opl::PDESC_HDR_WORDS + (size_t) opl::PDESC_ROW_WORDS * in.n_tokens, 0u);
    w[0] = opl::PDESC_MAGIC;
    w[1] = in.n_tokens;
    w[2] = in.n_kv;
    w[3] = out->mask ? opl::PDESC_MASK : 0u;
    for (uint32_t t = 0; t < in.n_tokens; ++t) {
        const tsr_qsa_row & r = out->rows[t];
        uint32_t * q = &w[opl::PDESC_HDR_WORDS + (size_t) opl::PDESC_ROW_WORDS * t];
        q[0] = r.linear ? opl::PDESC_LINEAR : 0u;
        q[1] = r.p0;
        q[2] = r.nv;
        q[3] = r.a;
        q[4] = r.n_tail;
        for (uint32_t k = 0; k < 3u; ++k) q[5 + k] = k < r.n_tail ? r.tail[k] : 0u;
    }
    // the mask summary: FAST (one run per row) or GENERAL
    std::vector<tsr_msum_row> rows(in.n_tokens);
    for (uint32_t t = 0; t < in.n_tokens; ++t) {
        const tsr_qsa_row & r = out->rows[t];
        rows[t] = tsr_msum_row{ r.a, r.a + 4u * r.nv + r.n_tail, 0u, 0u };
    }
    out->msum.assign(tsr_msum_words(in.n_tokens), 0u);
    out->msum[0] = TSR_MSUM_MAGIC;
    out->msum[1] = in.n_tokens;
    out->msum[2] = in.n_kv;
    out->msum[3] = out->mask ? TSR_MSUM_GENERAL : 0u;
    out->msum[4] = out->mask ? mask_h : opl::HANDLE_NONE;
    for (uint32_t t = 0; t < in.n_tokens; ++t) {
        uint32_t * q = &out->msum[TSR_MSUM_HDR_WORDS + (size_t) TSR_MSUM_ROW_WORDS * t];
        if (out->mask) {                       // informative: the hull of the row (the kernel reads every cell)
            q[0] = 0u;
            q[1] = in.n_kv;
        } else {
            q[0] = rows[t].lo0;
            q[1] = rows[t].hi0;
        }
    }
    return true;
}

tsr_qsa_layout tsr_qsa_layout_of(uint32_t T, uint32_t n_kv, uint32_t n_pool, uint32_t n_new, bool full) {
    namespace q = tsr::plan::qsa;
    const auto pad = [](uint64_t n) { return (n + 63u) & ~uint64_t(63u); };
    tsr_qsa_layout L;
    L.score_stride = q::score_row_lines(n_kv);
    L.mask_stride = q::score_lines(n_kv);
    L.kraw_stride = q::ROW_LINES;
    uint64_t o = 0;
    const auto part = [&](uint64_t * off, uint64_t * bytes, uint64_t n) {
        *off = o;
        *bytes = pad(n);
        o += *bytes;
    };
    if (full) {
        part(&L.score_off, &L.score_bytes, uint64_t(T) * L.score_stride * 64u);
        part(&L.mask_off, &L.mask_bytes, uint64_t(T) * L.mask_stride * 64u);
    }
    part(&L.pdesc_off, &L.pdesc_bytes, full ? tsr::opl::pdesc_bytes(T) : 4u * tsr::opl::PDESC_HDR_WORDS);
    if (full) {
        part(&L.msum_off, &L.msum_bytes, tsr::opl::msum_bytes(T));
    }
    part(&L.kidx_off, &L.kidx_bytes, 8ull * T);
    part(&L.newp_off, &L.newp_bytes, 16ull * n_new);
    part(&L.newpos_off, &L.newpos_bytes, 4ull * n_new);
    if (full) {
        part(&L.pcells_off, &L.pcells_bytes, 4ull * n_pool);
        part(&L.pidxs_off, &L.pidxs_bytes, 16ull * n_pool);
    }
    part(&L.kraw_off, &L.kraw_bytes, uint64_t(T) * q::ROW_LINES * 64u);
    L.total = o;
    return L;
}
