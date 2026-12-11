// qsa_ref.cpp — see qsa_ref.hpp (SW §7.5: the QSA kinds' tile-op sequences as tsr_ref calls).
#include "qsa_ref.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

extern "C" {
#include "tsr_ref.h"
}

#include "rmsnorm_ref.hpp"
#include "tsr/opl.hpp"
#include "tsr/plan_qsa.hpp"
#include "tsr_ref_vu.h"

namespace tsr {
namespace ref {

namespace {

constexpr uint64_t LINE = 64u;
constexpr uint32_t F32_ONE = 0x3F800000u, F32_QUARTER = 0x3E800000u, NEG_INF = 0xFF800000u;
constexpr uint32_t TWO127 = 0x7F000000u;   // 2^127

uint8_t * at(const dram_view & d, uint32_t h, uint64_t lines, uint64_t bytes) {
    const uint32_t ch = h >> 28;
    const uint64_t off = (uint64_t(h & 0x0FFFFFFFu) + lines) * LINE;
    if (ch >= d.num_ch || off + bytes > d.ch_bytes) return nullptr;
    return d.ch[ch] + off;
}
uint32_t rd32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
void wr32(uint8_t * p, uint32_t v) {
    p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
}
float f32_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
bool is_nan(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u; }

}  // namespace

// ---------------------------------------------------------------------------------------------
// QSA_SCORE
// ---------------------------------------------------------------------------------------------
int qsa_score_ref(const dram_view & d, const uint32_t a[25], const uint8_t * pre, size_t pre_bytes,
                  uint8_t * const raw[], uint8_t * const mem[], uint32_t C) {
    namespace qs = opl::qsas;
    const uint32_t fl = a[qs::FLAGS];
    const uint32_t T = a[qs::T_HEADS] & 0xFFFFu, G = a[qs::T_HEADS] >> 16;
    const uint32_t e64 = opl::geom_e64(a[qs::GEOM]), LG = opl::geom_lg(a[qs::GEOM]);
    const uint32_t n_kv = a[qs::N_KV], n_new = a[qs::N_NEW];
    const bool scoring = (fl & (qs::FLAG_POOL_ONLY | qs::FLAG_SKIP_SCORE)) == 0u;
    if ((fl & ~qs::FLAGS_KNOWN) != 0u || T == 0u || G == 0u || G > qs::G_MAX || e64 != 2u || LG == 0u || n_kv == 0u ||
        n_kv > plan::qsa::N_KV_MAX)
        return QSA_BAD_RECORD;
    const tsr_kv_geom g = { 128u, C, LG };
    const uint64_t cells = tsr_kv_plane_cells(&g);
    if (n_kv > cells) return QSA_BAD_RECORD;
    if ((a[qs::KIDX] & 7u) != 0u || uint64_t(a[qs::KIDX]) + 8ull * T > pre_bytes) return QSA_BAD_RECORD;
    if ((a[qs::PDESC] & 63u) != 0u || uint64_t(a[qs::PDESC]) + opl::pdesc_score_bytes(T, fl) > pre_bytes) return QSA_BAD_RECORD;
    // every raw-store index first (the kernel refuses before any push)
    for (uint32_t t = 0; t < T; ++t) {
        const uint8_t * p = pre + a[qs::KIDX] + 8u * t;
        if (rd32(p + 4) != 0u || rd32(p) >= cells) return QSA_BAD_RECORD;
    }

    // 1. the raw store
    std::vector<float> x(128u);
    std::vector<uint8_t> qa(size_t(tsr_qa_lines(TSR_QA_A32, 128u)) * 64u);
    for (uint32_t t = 0; t < T; ++t) {
        const uint8_t * row = at(d, a[qs::KRAW], uint64_t(t) * a[qs::KRAW_STRIDE], 128u * 4u);
        if (row == nullptr) return QSA_RANGE;
        std::memcpy(x.data(), row, 128u * 4u);
        tsr_qact(TSR_QA_A32, x.data(), 128u, qa.data());
        tsr_ref_kvst(TSR_KV_V, &g, raw, rd32(pre + a[qs::KIDX] + 8u * t), 1u, qa.data(), 0u, nullptr);
    }

    // 2. the pooled keys
    const uint8_t * w8 = at(d, a[qs::KNORM_W], 0u, 128u * 4u);
    if (n_new != 0u && w8 == nullptr) return QSA_RANGE;
    std::vector<uint32_t> wn(128u);
    if (w8 != nullptr)
        for (uint32_t j = 0; j < 128u; ++j) wn[j] = rd32(w8 + 4u * j);
    const tsr_att_shape sh1 = { 128u, 128u, 1u, 0u, 1u, 1u };
    const uint32_t zero_mk[16] = {};
    for (uint32_t i = 0; i < n_new; ++i) {
        const uint8_t * ip = at(d, a[qs::NEWP], 0u, 0u);
        const uint8_t * pp = at(d, a[qs::NEWPOS], 0u, 0u);
        if (ip == nullptr || pp == nullptr) return QSA_RANGE;
        // the entry's bytes may start inside a line: byte offsets from the tensor's first byte
        const uint8_t * ids = at(d, a[qs::NEWP], 0u, 16ull * (uint64_t(i) + 1u));
        const uint8_t * posp = at(d, a[qs::NEWPOS], 0u, 4ull * (uint64_t(i) + 1u));
        if (ids == nullptr || posp == nullptr) return QSA_RANGE;
        uint32_t m[4];
        for (uint32_t k = 0; k < 4u; ++k) m[k] = rd32(ids + 16u * i + 4u * k);
        if (m[0] == m[1] && m[1] == m[2] && m[2] == m[3]) continue;   // padding
        const int32_t pos = int32_t(rd32(posp + 4u * i));
        for (uint32_t k = 0; k < 4u; ++k)
            if (m[k] >= cells) return QSA_BAD_RECORD;
        // member rows
        std::vector<uint32_t> r[4];
        for (uint32_t k = 0; k < 4u; ++k) {
            float p[16] = {};
            p[m[k] & 15u] = f32_of(F32_ONE);
            std::vector<float> parts(size_t(16u) * 9u * C, 0.0f), orun(8u * 16u, 0.0f), st(32u, 0.0f);
            tsr_ref_attpv(&sh1, C, LG, raw, m[k] >> 4, 1u, TSR_ATT_LSUM, p, 0u, parts.data(), 0u);
            tsr_ref_amerge(orun.data(), parts.data(), reinterpret_cast<const float *>(zero_mk), st.data(), 1u, 128u,
                           f32_of(F32_ONE), C, 0u, TSR_ATT_INIT);
            r[k].resize(128u);
            std::memcpy(r[k].data(), orun.data(), 128u * 4u);
        }
        std::vector<uint32_t> s(128u), y(128u), yr(128u);
        for (uint32_t j = 0; j < 128u; ++j) {
            uint32_t v = tsr_ref_vop_elem(TSR_VOP_FUNC_ADD, r[0][j], r[1][j], 0u);
            v = tsr_ref_vop_elem(TSR_VOP_FUNC_ADD, v, r[2][j], 0u);
            v = tsr_ref_vop_elem(TSR_VOP_FUNC_ADD, v, r[3][j], 0u);
            s[j] = tsr_ref_vop_elem(TSR_VOP_FUNC_MULC, v, 0u, F32_QUARTER);
        }
        rmsnorm_ref_rows(128u, 1u, s.data(), 128u, y.data(), 128u, a[qs::EPS], a[qs::INV_D], wn.data(), 128u, 1u);
        tsr_ref_rope_cfg rc{};
        rc.mode = TSR_ROPE_MODE_NEOX;
        rc.fs = a[qs::ROPE_FS] != F32_ONE ? 1u : 0u;
        rc.m = a[qs::ROPE_M];
        rc.ts = a[qs::ROPE_TS];
        rc.freq_scale = rc.fs ? a[qs::ROPE_FS] : 0u;
        rc.head_dim = 128u;
        rc.n_dims = a[qs::ROPE_DIMS] & 0xFFFFu;
        rc.n_heads = 1u;
        rc.T = 1u;
        tsr_ref_rope(&rc, yr.data(), 8u, y.data(), 8u, reinterpret_cast<const uint32_t *>(&pos), nullptr);
        std::memcpy(x.data(), yr.data(), 128u * 4u);
        tsr_qact(TSR_QA_A32, x.data(), 128u, qa.data());
        for (uint32_t k = 0; k < 4u; ++k) tsr_ref_kvst(TSR_KV_K, &g, mem, m[k], 1u, qa.data(), 0u, nullptr);
    }

    // 3. the score
    if (!scoring) return QSA_OK;
    const uint32_t Ls = plan::qsa::score_lines(n_kv), ng_all = Ls;
    const uint32_t K = G * 128u;
    std::vector<float> q(K);
    std::vector<uint8_t> qq(size_t(tsr_qa_lines(TSR_QA_A32, K)) * 64u);
    const uint8_t * hdr = pre + a[qs::PDESC];
    if (rd32(hdr) != opl::PDESC_MAGIC || rd32(hdr + 4) != T || rd32(hdr + 8) != n_kv) return QSA_BAD_RECORD;
    for (uint32_t t = 0; t < T; ++t) {
        const uint8_t * row = hdr + 4u * opl::PDESC_HDR_WORDS + 4u * opl::PDESC_ROW_WORDS * t;
        const uint32_t rfl = rd32(row), nv = rd32(row + 8), ar = rd32(row + 12);
        const bool linear = (rfl & opl::PDESC_LINEAR) != 0u;
        uint32_t g0 = 0u, g1 = ng_all;
        if (linear) {
            if (nv == 0u) continue;
            if (uint64_t(ar) + 4ull * nv > n_kv) return QSA_BAD_RECORD;
            g0 = (ar >> 4) & ~15u;
            g1 = (ar + 4u * nv + 15u) >> 4;
        }
        const uint8_t * qrow = at(d, a[qs::QIDX], uint64_t(t) * a[qs::QIDX_STRIDE], uint64_t(K) * 4u);
        if (qrow == nullptr) return QSA_RANGE;
        std::memcpy(q.data(), qrow, size_t(K) * 4u);
        tsr_qact(TSR_QA_A32, q.data(), K, qq.data());
        uint8_t * srow = at(d, a[qs::SCORE], uint64_t(t) * a[qs::SCORE_STRIDE], uint64_t(plan::qsa::score_row_lines(n_kv)) * LINE);
        if (srow == nullptr) return QSA_RANGE;
        const tsr_att_shape shq = { 128u, 128u, G, 0u, G, 1u };
        std::vector<uint32_t> gm(size_t(g1 - g0 + 15u) / 16u * 16u + 16u, 0u);
        for (uint32_t c0 = g0; c0 < g1; c0 += 512u) {
            const uint32_t ng = std::min(512u, g1 - c0);
            std::vector<float> sc(size_t(G) * ng * 16u);
            uint32_t lo = 0u, hi = 16u * ng;
            if (linear) {
                const int64_t l = int64_t(ar) - 16 * int64_t(c0), h = int64_t(ar) + 4 * int64_t(nv) - 16 * int64_t(c0);
                lo = uint32_t(std::min<int64_t>(std::max<int64_t>(l, 0), 16 * ng));
                hi = uint32_t(std::min<int64_t>(std::max<int64_t>(h, lo), 16 * ng));
            }
            tsr_ref_attqk(&shq, C, mem, c0, ng, lo, hi, 0u, qq.data(), sc.data(), 0u, nullptr);
            const uint32_t zero = 0u;
            for (uint32_t j = 0; j < ng * 16u; ++j) {
                uint32_t acc = 0u;
                for (uint32_t h = 0; h < G; ++h) {
                    const uint32_t s = bits_of(sc[size_t(h) * ng * 16u + j]);
                    const uint32_t rh = tsr_ref_vop_elem(TSR_VOP_FUNC_MAX, s, zero, 0u);
                    acc = h == 0u ? tsr_ref_vop_elem(TSR_VOP_FUNC_MULC, rh, 0u, a[qs::W_HEAD])
                                  : tsr_ref_vop_elem(TSR_VOP_FUNC_MULCADD, rh, acc, a[qs::W_HEAD]);
                }
                wr32(srow + 4u * (size_t(c0 - 0u) * 16u + j), acc);
                if ((j & 15u) == 15u) {
                    uint32_t mx = tsr_ref_red_row(TSR_RED_KIND_MAX, TSR_RED_POST_NONE,
                                                  reinterpret_cast<const uint32_t *>(srow + 4u * (size_t(c0) * 16u + j - 15u)), 16u, 0u, 0u);
                    gm[(c0 - g0) + (j >> 4)] = mx;
                }
            }
        }
        // the maxima: words g0 .. g1 - 1 of the lines at Ls, the tail of the last line 0
        const uint32_t gl0 = g0 >> 4, gl1 = (g1 + 15u) >> 4;
        uint8_t * gp = srow + LINE * Ls;
        for (uint32_t l = gl0; l < gl1; ++l)
            for (uint32_t w = 0; w < 16u; ++w) {
                const uint32_t grp = l * 16u + w;
                wr32(gp + LINE * l + 4u * w, grp >= g0 && grp < g1 ? gm[grp - g0] : 0u);
            }
    }
    return QSA_OK;
}

// ---------------------------------------------------------------------------------------------
// QSA_SELECT
// ---------------------------------------------------------------------------------------------
void qsa_select_brute(const uint32_t * score, uint32_t n, uint32_t K, uint8_t * kept, uint32_t * tau, uint32_t * take) {
    std::vector<uint32_t> idx;
    for (uint32_t j = 0; j < n; ++j) {
        kept[j] = 0u;
        if (!is_nan(score[j])) idx.push_back(j);
    }
    if (idx.size() <= K) {
        for (uint32_t j : idx) kept[j] = 1u;
        *tau = 0u;
        *take = 0xFFFFFFFFu;
        return;
    }
    std::sort(idx.begin(), idx.end(), [&](uint32_t x, uint32_t y) {
        return score[x] != score[y] ? score[x] > score[y] : x < y;
    });
    *tau = score[idx[K - 1u]];
    uint32_t t = 0u;
    for (uint32_t i = 0; i < K; ++i) {
        kept[idx[i]] = 1u;
        if (score[idx[i]] == *tau) ++t;
    }
    *take = t;
}

int qsa_select_ref(const dram_view & d, const uint32_t a[12], const uint8_t * pre, size_t pre_bytes) {
    namespace ql = opl::qsel;
    const uint32_t T = a[ql::T], K = a[ql::K], n_kv = a[ql::N_KV], np = a[ql::N_POOL];
    if (a[ql::FLAGS] != 0u || T == 0u || K == 0u || n_kv == 0u || n_kv > plan::qsa::N_KV_MAX || np == 0u)
        return QSA_BAD_RECORD;
    if ((a[ql::PDESC] & 63u) != 0u || uint64_t(a[ql::PDESC]) + opl::pdesc_bytes(T) > pre_bytes) return QSA_BAD_RECORD;
    const uint8_t * hdr = pre + a[ql::PDESC];
    if (rd32(hdr) != opl::PDESC_MAGIC || rd32(hdr + 4) != T || rd32(hdr + 8) != n_kv) return QSA_BAD_RECORD;
    if ((rd32(hdr + 12) & opl::PDESC_MASK) == 0u) return QSA_OK;
    const uint32_t lm = plan::qsa::score_lines(n_kv);
    // every row's data first (the kernel refuses before any push of that row; rows are independent, so the reference
    // checks them in order and stops at the first bad one with the earlier rows written)
    for (uint32_t t = 0; t < T; ++t) {
        const uint8_t * row = hdr + 4u * opl::PDESC_HDR_WORDS + 4u * opl::PDESC_ROW_WORDS * t;
        const uint32_t rfl = rd32(row), p0 = rd32(row + 4), nv = rd32(row + 8), ar = rd32(row + 12), nt = rd32(row + 16);
        const bool linear = (rfl & opl::PDESC_LINEAR) != 0u;
        if (nt > 3u) return QSA_BAD_RECORD;
        std::vector<uint32_t> mask(size_t(lm) * 16u, NEG_INF);
        std::vector<uint32_t> members;               // the member cells of the visible pools, 4 per pool
        std::vector<uint32_t> score_cell(nv);        // the cell the score of pool j is read at
        std::vector<uint32_t> tails;
        if (linear) {
            if (uint64_t(ar) + 4ull * nv + nt > n_kv) return QSA_BAD_RECORD;
            for (uint32_t j = 0; j < nv; ++j) {
                for (uint32_t k = 0; k < 4u; ++k) members.push_back(ar + 4u * j + k);
                score_cell[j] = ar + 4u * j;
            }
            for (uint32_t j = 0; j < nt; ++j) tails.push_back(ar + 4u * nv + j);
        } else {
            if (uint64_t(p0) + nv > np) return QSA_BAD_RECORD;
            const uint8_t * pi = at(d, a[ql::POOL_IDXS], 0u, 16ull * np);
            const uint8_t * pc = at(d, a[ql::POOL_CELLS], 0u, 4ull * np);
            if (pi == nullptr || pc == nullptr) return QSA_RANGE;
            for (uint32_t j = 0; j < nv; ++j) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t c = rd32(pi + 16u * (p0 + j) + 4u * k);
                    if (c >= n_kv) return QSA_BAD_RECORD;
                    members.push_back(c);
                }
                score_cell[j] = rd32(pc + 4u * (p0 + j));
                if (nv > K && score_cell[j] >= n_kv) return QSA_BAD_RECORD;
            }
            for (uint32_t j = 0; j < nt; ++j) {
                const uint32_t c = rd32(row + 20 + 4u * j);
                if (c >= n_kv) return QSA_BAD_RECORD;
                tails.push_back(c);
            }
        }
        if (nv <= K) {
            for (uint32_t c : members) mask[c] = 0u;
        } else {
            const uint8_t * srow = at(d, a[ql::SCORE], uint64_t(t) * a[ql::SCORE_STRIDE], uint64_t(lm) * LINE);
            if (srow == nullptr) return QSA_RANGE;
            std::vector<uint32_t> sc(nv);
            std::vector<uint8_t> kept(nv);
            for (uint32_t j = 0; j < nv; ++j) sc[j] = rd32(srow + 4u * score_cell[j]);
            uint32_t tau, take;
            qsa_select_brute(sc.data(), nv, K, kept.data(), &tau, &take);
            if (linear) {
                // the VU's indicator on the member words: 0 for s >= tau, -inf below (FTZ corner included)
                for (uint32_t j = 0; j < nv; ++j) {
                    uint32_t v = tsr_ref_vop_elem(TSR_VOP_FUNC_SUBC, sc[j], 0u, tau);
                    v = tsr_ref_vop_elem(TSR_VOP_FUNC_MULC, v, 0u, TWO127);
                    v = tsr_ref_vop_elem(TSR_VOP_FUNC_MULC, v, 0u, TWO127);
                    v = tsr_ref_vop_elem(TSR_VOP_FUNC_MIN, v, 0u, 0u);
                    for (uint32_t k = 0; k < 4u; ++k) mask[members[4u * j + k]] = v;
                }
                // the RISC-V's corrections: ties beyond the first `take` in pool order, and NaN scores
                uint32_t taken = 0u;
                for (uint32_t j = 0; j < nv; ++j) {
                    bool drop = is_nan(sc[j]);
                    if (!drop && sc[j] == tau && tau != 0xFFFFFFFFu && take != 0xFFFFFFFFu) {
                        if (taken < take) ++taken;
                        else drop = true;
                    }
                    if (drop)
                        for (uint32_t k = 0; k < 4u; ++k) mask[members[4u * j + k]] = NEG_INF;
                }
            } else {
                for (uint32_t j = 0; j < nv; ++j)
                    if (kept[j])
                        for (uint32_t k = 0; k < 4u; ++k) mask[members[4u * j + k]] = 0u;
            }
        }
        for (uint32_t c : tails) mask[c] = 0u;
        uint8_t * mp = at(d, a[ql::MASK], uint64_t(t) * a[ql::MASK_STRIDE], uint64_t(lm) * LINE);
        if (mp == nullptr) return QSA_RANGE;
        for (size_t i = 0; i < mask.size(); ++i) wr32(mp + 4u * i, mask[i]);
    }
    return QSA_OK;
}

}  // namespace ref
}  // namespace tsr
