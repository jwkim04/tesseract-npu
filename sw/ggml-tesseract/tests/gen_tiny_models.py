#!/usr/bin/env python3
"""Tiny synthetic Qwen2 and Gemma 4 GGUFs for the M7 graph tests (SW-21).

docs/design/06-software-verification.md §10.2 (ggml_tesseract_graph_qwen_tiny / _gemma_tiny), §13
SW-21: the smallest real dense Gemma 4 is 12B, too slow for ctest on the simulator, so the
build generates small models with random weights that keep the structure llama.cpp builds its
graphs from (SW §8 "Ops in the two model families"):

  qwen2-tiny-q8_0.gguf    2 layers; Q/K/V with bias, GQA 4:2, head_dim 64, SWIGLU, separate head
  qwen2-tiny-q4_k.gguf    the same weights, every 2D weight Q4_K (the device's native K-quant;
                          no Q6_K as in a real Q4_K_M: the backend converts Q6_K to Q8_0 at load,
                          so the device would compute with other weights than the CPU, a weight
                          difference that a tiny model's 1-ulp floor cannot absorb, see
                          tiny.cmake)
  gemma4-tiny-q8_0.gguf   4 layers, 3 SWA + 1 full (the 12B's 5:1 pattern with its last layer
                          full); SWA head_dim 64 with GQA 16:8, full head_dim 128 with 16:1 (the
                          12B's G = 2 / 16), no attn_v on the full layer (V = K projection),
                          per-head Q/K norms, rope_freqs on the full layer (25 % rotated, the rest
                          1e30 as in the 12B), layer_output_scale, GEGLU, tied output head,
                          final logit softcap 30, embedding x sqrt(n_embd)
  gemma4-tiny-shared-q8_0.gguf
                          Gemma 4 E4B's KV sharing: 4 layers (SWA, full, SWA, full); the last two have no K / V projections
                          and attend to the K and V planes of layers 0 and 1 (hparams n_layer_kv_from_start 2); the rest as above
  gemma4-tiny-moe-q8_0.gguf
                          Gemma 4 26B-A4B's layer: 4 layers as gemma4-tiny, each with the dense FFN beside 16 experts (4 used: the
                          router chain, one gate-up tensor, a per-expert output scale): the graph Tesseract Pivot reorders
  qwen35-tiny-q8_0.gguf   4 layers, 3 Gated DeltaNet + 1 full attention (Qwen3.5 / 3.8's 3 : 1 pattern):
                          S_v = 32, 4 key heads for 16 value heads (a 4x tiling like the 27B's 16 : 48), conv kernel 4,
                          the full layer with the joint Q|gate projection, per-head Q/K norms and partial
                          IMROPE (32 of 64 dims, sections 8 / 4 / 4 / 0)
  qwen35-tiny-mtp-q8_0.gguf, qwen35-tiny-s128-mtp-q8_0.gguf
                          the two models above with the multi-token prediction block after the layers (llama.cpp's
                          nextn layer: eh_proj, enorm, hnorm, shared_head_norm and a full attention layer with its FFN;
                          the head is the model's own output matrix), as the real Qwen3.8 GGUFs carry it (SW-83)
  qwen3moe-tiny-q8_0.gguf, qwen3moe-tiny-q4_k.gguf
                          2 layers of Qwen3-30B-A3B's kind (llama.cpp "qwen3moe"): head_dim 128 with GQA 16:2 (G = 8) and a
                          Q wider than the hidden size, per-head Q/K norms, NEOX rope, a softmax router over 64 experts
                          (F32 [E, 64]), 8 used with renormalized weights, separate gate / up / down expert tensors
                          (3D, Q8_0 or Q4_K), SWIGLU, no shared expert and no per-expert scale
  dflash2-tiny-q8_0.gguf  the DFlash2 drafter of qwen3moe-tiny (llama.cpp "dflash" with the selector lattice): its hidden size and vocabulary,
                          2 layers, the fusion of the inputs of the target layers 0 and 1, selector rank 32 with top-k 4, convolutions of
                          kernel 2 and group 16, block size 4; no token embedding or output matrix (the draft shares the target's)
  tiny-prompts.txt        prompts in the vocabularies' alphabet (klcheck --prompts)

  qwen4-tiny-q8_0.gguf    Qwen4-35B-A3B's layer (llama.cpp "qwen4exp"): 4 layers, Gated DeltaNet 0-2 and one
                          sparse-attention (QSA) layer 3, four hyper-connection streams of low rank 256 (N = 260 down_inject), a
                          PLE module on layer 1 (kernel 4, n-gram 3, IQ4_NL table), a MoE with 32 experts (8 used) and a shared
                          expert on every layer; the indexer keeps 16 cells (4 pools of 4): the selection runs from 20 tokens on
  qwen4-tiny-wide-q8_0.gguf
                          the same weights with an indexer budget of 256 cells (64 pools): every pool of a short sequence is selected
  qwen4-tiny-2pool-q8_0.gguf
                          8 layers: the first four of the file above, then Gated DeltaNet 4-6 and a second QSA layer 7 (two indexer
                          caches and two k-pool layers in one graph)
  qwen4-tiny-q4km.gguf    the same weights in the types of the ggml-org Q4_K_M file: Q4_K experts, BF16 where that file has BF16,
                          Q8_0 for the rest, F32 for norms, router and convolution taps
  qwen4-tiny-mtp-q8_0.gguf
                          the multi-token prediction sidecar of the real mtp-Qwen4-35B-A3B-Q8_0.gguf: block 4 only (block_count 5),
                          the trunk's token_embd and output, no PLE keys

Every model has a 64-row vocabulary with valid tokenizer metadata: Qwen2 a GPT-2 byte-level BPE
(tokenizer.ggml.model "gpt2", pre "qwen2", ChatML specials; Qwen4: pre "qwen4" and an image token), Gemma 4 the SentencePiece-style BPE
("gemma4": "▁" for spaces, <pad>/<eos>/<bos>/<unk>/<mask>). Characters outside the alphabet are
dropped by llama.cpp's BPE, so any prompt tokenizes.

Weights are drawn from numpy's legacy RandomState (MT19937, frozen by NEP 19, unlike Generator
streams) with a fixed seed per model: the files are identical on every run, host and numpy version.
Scales are chosen so that every sub-layer adds O(1) to the residual and the head's logits spread
over a few units (top-1 well separated from top-2 most of the time).

Q8_0 uses gguf-py's quantizer. gguf-py has no Q4_K quantizer, so the encoder below is written
from the block layout (ggml-common.h) and checked against gguf-py's dequantizer on every run: the
files are valid for any reader whatever the encoder's rounding choices.

Usage: gen_tiny_models.py --out-dir DIR [--seed N] [--only NAME ...] [--check] [--same-as DIR]
       gen_tiny_models.py --selftest-iq4nl LIBGGML_BASE
       (PYTHONPATH must reach third_party/llama.cpp/gguf-py; numpy needed)
       --check reads every file back and writes it a second time to compare the bytes; --same-as DIR compares each
       file with the one of that name in DIR (the build's models: the generator is reproducible).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np

try:
    import gguf
    from gguf import GGMLQuantizationType as QT
    from gguf import GGUFValueType as VT
except ImportError:  # the build passes PYTHONPATH; a manual run may not
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "third_party" / "llama.cpp" / "gguf-py"))
    import gguf
    from gguf import GGMLQuantizationType as QT
    from gguf import GGUFValueType as VT

QK_K = 256

# ---------------------------------------------------------------------------------------------
# Q4_K encoder (block layout of ggml-common.h; validated against gguf.quants.dequantize)


def _f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16)


def quantize_q4_k(x: np.ndarray) -> np.ndarray:
    """f32 rows (ne0 % 256 == 0) -> block_q4_K bytes: d, dmin (f16), scales[12], qs[128].

    Per 32-value sub-block j: x ~ d*sc[j]*q - dmin*m[j], q in [0, 15], sc, m 6-bit."""
    rows, n = x.shape
    nb = rows * n // QK_K
    b = x.reshape(nb, 8, 32).astype(np.float32)
    lo = np.minimum(b.min(axis=2), 0.0)                     # m_j = -lo >= 0
    hi = b.max(axis=2)
    step = (hi - lo) / 15.0                                  # sub-block scale
    mins = -lo
    d = _f16(step.max(axis=1) / 63.0)
    dmin = _f16(mins.max(axis=1) / 63.0)
    d32, dmin32 = d.astype(np.float32), dmin.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = np.where(d32[:, None] > 0, np.rint(step / d32[:, None]), 0).clip(0, 63).astype(np.uint8)
        m = np.where(dmin32[:, None] > 0, np.rint(mins / dmin32[:, None]), 0).clip(0, 63).astype(np.uint8)
        s = d32[:, None] * sc.astype(np.float32)             # effective step per sub-block
        off = dmin32[:, None] * m.astype(np.float32)
        q = np.where(s[:, :, None] > 0, np.rint((b + off[:, :, None]) / s[:, :, None]), 0).clip(0, 15).astype(np.uint8)
    # scales: bytes 0-3 sc[0:4] | (sc[4:8] >> 4) << 6; bytes 4-7 m[0:4] | (m[4:8] >> 4) << 6;
    #         bytes 8-11 (sc[4:8] & 15) | (m[4:8] & 15) << 4   (get_scale_min_k4)
    scales = np.empty((nb, 12), np.uint8)
    scales[:, 0:4] = (sc[:, 0:4] & 63) | ((sc[:, 4:8] >> 4) << 6)
    scales[:, 4:8] = (m[:, 0:4] & 63) | ((m[:, 4:8] >> 4) << 6)
    scales[:, 8:12] = (sc[:, 4:8] & 15) | ((m[:, 4:8] & 15) << 4)
    # qs: 4 chunks of 32 bytes; byte l of chunk c = sub-block 2c value l (low) | 2c+1 value l (high)
    q = q.reshape(nb, 4, 2, 32)
    qs = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).reshape(nb, 128)
    blk = np.concatenate([d.view(np.uint8).reshape(nb, 2), dmin.view(np.uint8).reshape(nb, 2), scales, qs], axis=1)
    return blk.reshape(rows, n // QK_K * 144)


# ---------------------------------------------------------------------------------------------
# IQ4_NL encoder: quantize_row_iq4_nl_ref of ggml-quants.c (quantize_row_iq4_nl_impl with ntry -1 and no weights)

KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
QK4_NL = 32


def _f32_fma(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """c + a * b with one rounding (the product of two f32 is exact in an 80-bit long double)."""
    return (a.astype(np.longdouble) * b.astype(np.longdouble) + c.astype(np.longdouble)).astype(np.float32)


def quantize_iq4_nl_ref(x: np.ndarray, fma: bool = False) -> np.ndarray:
    """f32 rows (ne0 % 32 == 0) -> block_iq4_nl bytes: d (f16), qs[16] (value j low, value j + 16 high).

    The arithmetic of the C function in single precision, in its order: the scale is the least-squares fit of
    the table value picked by max / values[0], with the weights x^2. fma: the multiply-add of the two sums as
    one rounding (what a compiler that contracts it emits); ggml's own build does not.
    A block with |x| < 1e-15 everywhere (zeros, -0.0, 1e-16) gets d = 0 as in the C function. Its nibbles are not defined
    there: the C function does `continue` before it writes its index array L, so they are the previous block's indices of the
    same call (stack garbage for a first block). They are written as zeros here; the values dequantize to zeros either way."""
    rows, n = x.shape
    assert n % QK4_NL == 0
    nb = rows * n // QK4_NL
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, QK4_NL)
    vals = KVALUES_IQ4NL
    mid = (np.float32(0.5) * (vals[:-1] + vals[1:])).astype(np.float32)

    def best_index(v: np.ndarray) -> np.ndarray:             # l = 15; for k < 15: l -= v < mid[k]
        return 15 - (v[..., None] < mid).sum(axis=-1)

    ax = np.abs(b)
    amax = ax.max(axis=1)
    mx = b[np.arange(nb), ax.argmax(axis=1)]                  # the first element of the largest |x| (strict >)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d = (mx / vals[0]).astype(np.float32)
        idt = (np.float32(1) / d).astype(np.float32)
        lidx = best_index((idt[:, None] * b).astype(np.float32))      # nb x 32
        w = (b * b).astype(np.float32)
        q = vals[lidx]
        sqx = np.zeros(nb, np.float32)
        sq2 = np.zeros(nb, np.float32)
        for j in range(QK4_NL):                                # in order j = 0 .. 31
            wq = (w[:, j] * q[:, j]).astype(np.float32)
            if fma:
                sqx = _f32_fma(wq, b[:, j], sqx)
                sq2 = _f32_fma(wq, q[:, j], sq2)
            else:
                sqx = (sqx + (wq * b[:, j]).astype(np.float32)).astype(np.float32)
                sq2 = (sq2 + (wq * q[:, j]).astype(np.float32)).astype(np.float32)
        scale = np.where(sq2 > 0, sqx / sq2, np.float32(0)).astype(np.float32)
    live = amax >= np.float32(1e-15)
    scale = np.where(live, scale, np.float32(0)).astype(np.float32)
    lidx = np.where(live[:, None], lidx, 0).astype(np.uint8)
    qs = (lidx[:, :16] | (lidx[:, 16:] << 4)).astype(np.uint8)
    blk = np.concatenate([scale.astype(np.float16).view(np.uint8).reshape(nb, 2), qs], axis=1)
    return blk.reshape(rows, n // QK4_NL * 18)


def selftest_iq4nl(lib_path: str) -> int:
    """Compare quantize_iq4_nl_ref with the from_float_ref of IQ4_NL in a built libggml-base (ggml_get_type_traits)."""
    import ctypes

    lib = ctypes.CDLL(lib_path)

    class Traits(ctypes.Structure):                           # struct ggml_type_traits (ggml.h)
        _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                    ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                    ("from_float_ref", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64))]

    lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    t = lib.ggml_get_type_traits(int(QT.IQ4_NL)).contents
    assert t.type_name == b"iq4_nl" and t.blck_size == QK4_NL and t.type_size == 18 and t.is_quantized, t.type_name
    g = np.random.RandomState(1234)
    sparse = g.standard_normal((2000, QK4_NL)).astype(np.float32)
    sparse[g.random_sample(sparse.shape) < 0.9] = 0              # many all-zero blocks
    after = np.zeros((7, QK4_NL), np.float32)                      # zero blocks after, before and between nonzero blocks
    after[0] = g.standard_normal(QK4_NL)
    after[3] = g.standard_normal(QK4_NL)
    cases = {
        "normal": g.standard_normal((1 << 18, QK4_NL)).astype(np.float32),
        "scaled": (g.standard_normal((2048, QK4_NL)) * np.float32(1e-3)).astype(np.float32),
        "wide": (g.standard_normal((2048, QK4_NL)) * np.float32(300)).astype(np.float32),
        "uniform": g.uniform(-1, 1, (2048, QK4_NL)).astype(np.float32),
        "ties": np.tile(np.array([1.0, -1.0] * 16, np.float32), (64, 1)),
        "one-hot": np.eye(QK4_NL, dtype=np.float32) * np.float32(0.7),
        "ramp": np.tile(np.linspace(-3, 5, QK4_NL, dtype=np.float32), (64, 1)),
        "zeros": np.zeros((8, QK4_NL), np.float32),
        "zero first": np.concatenate([np.zeros((1, QK4_NL), np.float32), g.standard_normal((3, QK4_NL)).astype(np.float32)]),
        "nonzero then zeros": after,
        "amax 1e-16": np.concatenate([np.full((1, QK4_NL), 1e-16, np.float32), g.standard_normal((1, QK4_NL)).astype(np.float32),
                                      np.full((1, QK4_NL), -1e-16, np.float32)]),
        "-0.0 and 0": np.concatenate([np.full((1, QK4_NL), -0.0, np.float32), g.standard_normal((1, QK4_NL)).astype(np.float32),
                                      np.zeros((1, QK4_NL), np.float32), np.full((1, QK4_NL), -0.0, np.float32)]),
        "sparse": sparse,
    }
    bad = 0
    for name, x in cases.items():
        out = np.zeros((x.shape[0], 18), np.uint8)
        t.from_float_ref(x.ctypes.data, out.ctypes.data, x.size)
        mine = quantize_iq4_nl_ref(x)
        mine_fma = quantize_iq4_nl_ref(x, fma=True)
        dead = np.abs(x).max(axis=1) < np.float32(1e-15)       # blocks of ggml's `continue`: only d and the values are defined
        n_dead = int(dead.sum())
        # a block that is not dead: all 18 bytes; a dead block: d (2 bytes) and the dequantized values (nibbles are stale in ggml)
        live_diff = (mine != out).any(axis=1) & ~dead
        dead_d_diff = (mine[:, :2] != out[:, :2]).any(axis=1) & dead
        vm = gguf.quants.dequantize(mine, QT.IQ4_NL).reshape(x.shape)
        vc = gguf.quants.dequantize(out, QT.IQ4_NL).reshape(x.shape)
        val_diff = (vm != vc).any(axis=1)
        n_diff = int(live_diff.sum() + dead_d_diff.sum() + val_diff.sum())
        n_fma = int(((mine_fma != out).any(axis=1) & ~dead).sum())
        print(f"gen_tiny_models: iq4_nl {name}: {x.shape[0]} blocks ({n_dead} all-zero), {n_diff} differ from ggml "
              f"(bytes, or d and values of an all-zero block; fma contraction: {n_fma})")
        bad += n_diff
    return 1 if bad else 0


def encode(name: str, w: np.ndarray, qtype: QT) -> tuple[np.ndarray, float]:
    """Quantized bytes and the max |dequantized - w| (checked against the type's step)."""
    w2 = w.reshape(-1, w.shape[-1]).astype(np.float32)
    if qtype == QT.F32:
        return w.astype(np.float32), 0.0
    if qtype == QT.Q8_0:
        q = gguf.quants.quantize(w2, QT.Q8_0)
    elif qtype == QT.Q4_K:
        q = quantize_q4_k(w2)
    elif qtype == QT.BF16:
        q = gguf.quants.quantize(w2, QT.BF16)
    elif qtype == QT.IQ4_NL:
        q = quantize_iq4_nl_ref(w2)
    else:
        raise ValueError(f"{name}: no encoder for {qtype.name}")
    back = gguf.quants.dequantize(q, qtype).reshape(w2.shape)
    err = float(np.abs(back - w2).max())
    # bound: Q8_0 half a step (amax/254) at most, Q4_K one step of the widest sub-block
    # (2*amax/15) at most, which covers the half step plus the 6-bit scale and min rounding; BF16 a relative
    # 2^-8; IQ4_NL half the widest gap of its table (24 / 127 of the block maximum) with the fitted scale's slack
    amax = float(np.abs(w2).max())
    bound = {QT.Q8_0: amax / 127.0, QT.Q4_K: 2.0 * amax / 15.0 * 1.05, QT.BF16: amax / 128.0,
             QT.IQ4_NL: 0.25 * amax}[qtype]
    if not np.isfinite(back).all() or err > bound:
        raise RuntimeError(f"{name}: {qtype.name} round trip error {err:.3g} > bound {bound:.3g}")
    return q.reshape(*w.shape[:-1], q.shape[-1]), err


# ---------------------------------------------------------------------------------------------
# vocabularies (64 rows each)

LETTERS = [chr(c) for c in range(ord("a"), ord("z") + 1)]

# merges shared by both vocabularies; "_" stands for the space symbol of each tokenizer
MERGES = [("_", "t"), ("h", "e"), ("_t", "he"), ("i", "n"), ("e", "r"), ("a", "n"), ("o", "n"),
          ("_", "a"), ("r", "e"), ("_", "s"), ("e", "n"), ("a", "t"), ("o", "r"), ("e", "s"),
          ("_", "w"), ("_", "o"), ("i", "t"), ("a", "l"), ("_", "c"), ("i", "s"), ("_", "f"),
          ("a", "r"), ("_", "b"), ("o", "u"), ("_", "m"), ("l", "e"), ("_", "p"), ("in", "g"),
          ("_", "d"), ("_", "l"), ("_", "r")]

# The graph tests use the first four (klcheck --n-prompts 4, -ub 16, 16 decode steps each). The two
# long ones are 251 / 256 (Qwen2 / Gemma 4) and 334 / 343 tokens: the first fills the 256-cell KV
# bucket and crosses it while decoding (a new decode graph and op list for n_kv 512, SW §8 R7), the
# second crosses it in prefill; with Gemma 4's SWA ring of pad(16 + 16, 256) = 256 cells (klcheck's
# default --swa-full off) both wrap the ring, in decode and in prefill (two-run and holed SWA masks).
PROMPTS = [
    "the cat sat on the mat and the dog ran in the park, while the bird sang a little song.",
    "the river starts high in the hills where the snow melts in the spring, and it runs down through the "
    "forest past the old mill and the stone bridge. in the valley the farmers use its water for the fields "
    "of wheat and corn, and the children swim in the deep pools on the long summer days. further down the "
    "river grows wide and slow, and the boats carry wood and grain to the town.",
    "once upon a time there was a small robot who wanted to learn about the stars and the sea.",
    "at the market the bakers sell warm bread and the fishers sell their catch from the morning, while the "
    "musicians play on the steps of the old hall and the people stop to listen. when the sun goes down the "
    "lamps are lit one by one, the shops close their doors, and the families walk home along the river, "
    "talking about the day and the plans they have for the next one, and the long winter to come. later the "
    "stars came out over the hills and the wind turned cold, so they lit the fire and told old stories until "
    "late at night.",
    "water flows down the river to the ocean, where the waves meet the shore at the end of the day.",
    "a farmer planted seeds in the spring, and in the autumn the fields were full of golden wheat.",
    "in the city the trains run all night, and the lights of the towers shine over the quiet streets.",
    "she wrote a letter to her friend about the mountains, the snow and the long walk to the lake.",
    "the old clock in the hall struck nine, and the children ran up the stairs to their rooms.",
    "under the bridge a small boat waited for the tide, its sail folded and its rope tied to a post.",
]


def _expand(sym: str, space: str) -> str:
    return sym.replace("_", space)


def vocab_qwen2() -> dict:
    """GPT-2 byte-level BPE: Ġ = space (0x20), Ċ = newline; ChatML specials at the end."""
    sp, nl = "Ġ", "Ċ"
    base = LETTERS + [sp, ".", ",", nl]
    merges = [(_expand(a, sp), _expand(b, sp)) for a, b in MERGES]
    toks = base + [a + b for a, b in merges]
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    toks += specials
    assert len(toks) == 64 and len(set(toks)) == 64, len(toks)
    types = [1] * (64 - len(specials)) + [3] * len(specials)     # NORMAL, CONTROL
    eot = toks.index("<|endoftext|>")
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokens": toks,
        "types": types,
        "merges": [f"{a} {b}" for a, b in merges],
        "scores": None,
        "ids": {"bos": eot, "eos": toks.index("<|im_end|>"), "padding": eot},
        "add_bos": False,
    }


def vocab_qwen4() -> dict:
    """Qwen4's byte-level BPE (pre "qwen4"): the Qwen2 alphabet with one merge fewer and an <|image_pad|> control token;
    like the real file it names no BOS and pads with <|endoftext|>."""
    sp, nl = "Ġ", "Ċ"
    base = LETTERS + [sp, ".", ",", nl]
    merges = [(_expand(a, sp), _expand(b, sp)) for a, b in MERGES[:-1]]
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>"]
    toks = base + [a + b for a, b in merges] + specials
    assert len(toks) == 64 and len(set(toks)) == 64, len(toks)
    types = [1] * (64 - len(specials)) + [3] * len(specials)     # NORMAL, CONTROL
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokens": toks,
        "types": types,
        "merges": [f"{a} {b}" for a, b in merges],
        "scores": None,
        "ids": {"eos": toks.index("<|im_end|>"), "padding": toks.index("<|endoftext|>")},
        "image": toks.index("<|image_pad|>"),
        "add_bos": False,
    }


def vocab_gemma4() -> dict:
    """Gemma 4's SentencePiece-style BPE (no byte encoding, ▁ = space), its control tokens first."""
    sp = "▁"
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
    base = ["\n", sp] + LETTERS + [".", ","]
    merges = [(_expand(a, sp), _expand(b, sp)) for a, b in MERGES[:29]]
    toks = specials + base + [a + b for a, b in merges]
    assert len(toks) == 64 and len(set(toks)) == 64, len(toks)
    types = [3, 3, 3, 2, 3] + [1] * (64 - len(specials))          # CONTROL, UNKNOWN (as the 12B: unk 2)
    scores = [-1000.0] * len(specials) + [0.0] * (64 - len(specials))
    return {
        "tokenizer.ggml.model": "gemma4",
        "tokenizer.ggml.pre": None,                                 # the loader sets "gemma4"
        "tokens": toks,
        "types": types,
        "merges": [f"{a} {b}" for a, b in merges],
        "scores": scores,
        "ids": {"bos": 2, "eos": 1, "unknown": 3, "padding": 0, "mask": 4},
        "add_bos": True,
    }


# ---------------------------------------------------------------------------------------------
# models


class Rng:
    def __init__(self, seed: int, model: str):
        # one stream per model, independent of the other model and of the output types
        self.g = np.random.RandomState((seed ^ zlib.crc32(model.encode())) & 0xFFFFFFFF)

    def normal(self, shape, std: float, mean: float = 0.0) -> np.ndarray:
        return (mean + std * self.g.standard_normal(shape)).astype(np.float32)


def qwen2_spec(seed: int) -> dict:
    E, H, HKV, D, F, L, V = 256, 4, 2, 64, 768, 2, 64
    r = Rng(seed, "qwen2-tiny")
    t: dict[str, np.ndarray] = {}
    # numpy shape = reversed ggml ne: weight [n_in, n_out] in ggml is (n_out, n_in) here
    t["token_embd.weight"] = r.normal((V, E), 1.0)
    for il in range(L):
        p = f"blk.{il}."
        t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "attn_q.weight"] = r.normal((H * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_k.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_v.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_q.bias"] = r.normal((H * D,), 0.3)
        t[p + "attn_k.bias"] = r.normal((HKV * D,), 0.3)
        t[p + "attn_v.bias"] = r.normal((HKV * D,), 0.3)
        t[p + "attn_output.weight"] = r.normal((E, H * D), 0.7 / math.sqrt(H * D))
        t[p + "ffn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "ffn_gate.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_up.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_down.weight"] = r.normal((E, F), 0.7 / math.sqrt(F))
    t["output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    t["output.weight"] = r.normal((V, E), 4.0 / math.sqrt(E))
    kv = {
        "general.architecture": "qwen2",
        "general.type": "model",
        "general.name": "qwen2-tiny",
        "qwen2.block_count": (VT.UINT32, L),
        "qwen2.context_length": (VT.UINT32, 4096),
        "qwen2.embedding_length": (VT.UINT32, E),
        "qwen2.feed_forward_length": (VT.UINT32, F),
        "qwen2.attention.head_count": (VT.UINT32, H),
        "qwen2.attention.head_count_kv": (VT.UINT32, HKV),
        "qwen2.rope.freq_base": (VT.FLOAT32, 1000000.0),
        "qwen2.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
    }
    return {"arch": "qwen2", "tensors": t, "kv": kv, "vocab": vocab_qwen2()}


def dflash2_spec(seed: int) -> dict:
    """The DFlash2 drafter of the Qwen3 MoE tiny model (llama.cpp "dflash" with the selector: the head of the Muse Glimmer drafter): the
    target's hidden size and vocabulary, two layers, a fully connected fusion of the inputs of the target layers 0 and 1, the selector
    lattice (rank 32, top-k 4) and the convolutions of the layers. No token embedding and no output matrix: the draft shares the target's
    (as the real drafter does). It exists for the layer input device buffer of the DFlash features (ctest ggml_tesseract_dflash_dev)."""
    E, H, HKV, D, F, L, V = 256, 4, 2, 64, 768, 2, 64
    RANK, TOPK, KERNEL, GROUP, BLOCK = 32, 4, 2, 16, 4
    NT = 2                                             # target layers 0 and 1 (the inputs of the tiny target's layers)
    GROUPS = E // GROUP
    r = Rng(seed, "dflash2-tiny")
    t: dict[str, np.ndarray] = {}
    t["selector_hidden.weight"] = r.normal((RANK, E), 1.0 / math.sqrt(E))
    t["selector_predecessor.weight"] = r.normal((V, RANK), 1.0 / math.sqrt(RANK))
    t["selector_successor.weight"] = r.normal((V, RANK), 1.0 / math.sqrt(RANK))
    t["fc.weight"] = r.normal((E, NT * E), 1.0 / math.sqrt(NT * E))
    t["enc.output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    for il in range(L):
        p = f"blk.{il}."
        t[p + "attn_conv_base"] = r.normal((2, KERNEL, E), 0.1)
        t[p + "attn_conv_proj.weight"] = r.normal((2 * KERNEL * GROUPS, E), 0.02)
        t[p + "ffn_conv_base"] = r.normal((2, KERNEL, E), 0.1)
        t[p + "ffn_conv_proj.weight"] = r.normal((2 * KERNEL * GROUPS, E), 0.02)
        t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "attn_q.weight"] = r.normal((H * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_k.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_v.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_q_norm.weight"] = r.normal((D,), 0.1, 1.0)
        t[p + "attn_k_norm.weight"] = r.normal((D,), 0.1, 1.0)
        t[p + "attn_output.weight"] = r.normal((E, H * D), 0.7 / math.sqrt(H * D))
        t[p + "ffn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "ffn_gate.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_up.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_down.weight"] = r.normal((E, F), 0.7 / math.sqrt(F))
    t["output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    voc = vocab_qwen2()
    voc["ids"] = dict(voc["ids"], mask=voc["tokens"].index("<|im_start|>"))
    kv = {
        "general.architecture": "dflash",
        "general.type": "model",
        "general.name": "dflash2-tiny",
        "dflash.block_count": (VT.UINT32, L),
        "dflash.context_length": (VT.UINT32, 4096),
        "dflash.embedding_length": (VT.UINT32, E),
        "dflash.feed_forward_length": (VT.UINT32, F),
        "dflash.attention.head_count": (VT.UINT32, H),
        "dflash.attention.head_count_kv": (VT.UINT32, HKV),
        "dflash.attention.causal": (VT.BOOL, False),
        "dflash.rope.freq_base": (VT.FLOAT32, 1000000.0),
        "dflash.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
        "dflash.attention.key_length": (VT.UINT32, D),
        "dflash.attention.value_length": (VT.UINT32, D),
        "dflash.block_size": (VT.UINT32, BLOCK),
        "dflash.conv_kernel_size": (VT.UINT32, KERNEL),
        "dflash.conv_group_size": (VT.UINT32, GROUP),
        "dflash.selector_rank": (VT.UINT32, RANK),
        "dflash.selector_top_k": (VT.UINT32, TOPK),
        "dflash.target_layers": (VT.INT32, list(range(NT))),
    }
    types = lambda name, arr, variant: (QT.F32 if arr.ndim != 2 or "selector" in name else QT.Q8_0)
    return {"arch": "dflash", "tensors": t, "kv": kv, "vocab": voc, "types": types}


def qwen35_spec(seed: int, big: bool = False, mtp: bool = False) -> dict:
    """Qwen3.5 / 3.8 architecture (llama.cpp "qwen35"): Gated DeltaNet layers and every 4th layer attention.
    big: the shapes of the real models' linear layers (S_v = 128, 16 value heads over 16 key heads).
    mtp: one more block after the layers, the multi-token prediction head (llama.cpp's nextn layer: eh_proj over the
    concatenated token embedding and hidden state, a full attention layer with its FFN, the shared head norm; the output
    head is the model's own), as in the real GGUFs of the family (docs/design/06-software-verification.md SW-83)."""
    E, F, L, V = 256, 512, 4, 64
    S, HK, HV = (128, 16, 16) if big else (32, 4, 16)   # head_k_dim = head_v_dim, key heads, value heads (H_v % 16 = 0: gate rows are lines)
    KEY, VAL = S * HK, S * HV                  # 128, 512
    CONV = 2 * KEY + VAL                       # 768 channels
    H, HKV, D, NROT = (8, 2, 256, 64) if big else (4, 2, 64, 32)   # full attention: heads, KV heads, head_dim, rotated dims
    interval = 4
    r = Rng(seed, ("qwen35-tiny-s128" if big else "qwen35-tiny") + ("-mtp" if mtp else ""))
    t: dict[str, np.ndarray] = {}
    t["token_embd.weight"] = r.normal((V, E), 1.0)
    for il in range(L + (1 if mtp else 0)):
        p = f"blk.{il}."
        if il == L:                            # the MTP block: a full attention layer with the nextn tensors
            t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
            t[p + "post_attention_norm.weight"] = r.normal((E,), 0.1, 1.0)
            t[p + "attn_q.weight"] = r.normal((2 * H * D, E), 1.0 / math.sqrt(E))
            t[p + "attn_k.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
            t[p + "attn_v.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
            wqk = (16.0 / D) ** 0.25
            t[p + "attn_q_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
            t[p + "attn_k_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
            t[p + "attn_output.weight"] = r.normal((E, H * D), 0.7 / math.sqrt(H * D))
            t[p + "ffn_gate.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
            t[p + "ffn_up.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
            t[p + "ffn_down.weight"] = r.normal((E, F), 0.7 / math.sqrt(F))
            t[p + "nextn.eh_proj.weight"] = r.normal((E, 2 * E), 1.0 / math.sqrt(2 * E))
            t[p + "nextn.enorm.weight"] = r.normal((E,), 0.1, 1.0)
            t[p + "nextn.hnorm.weight"] = r.normal((E,), 0.1, 1.0)
            t[p + "nextn.shared_head_norm.weight"] = r.normal((E,), 0.1, 1.0)
            continue
        t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "post_attention_norm.weight"] = r.normal((E,), 0.1, 1.0)
        if (il + 1) % interval != 0:           # Gated DeltaNet layer
            t[p + "attn_qkv.weight"] = r.normal((CONV, E), 1.0 / math.sqrt(E))
            t[p + "attn_gate.weight"] = r.normal((VAL, E), 1.0 / math.sqrt(E))
            t[p + "ssm_conv1d.weight"] = r.normal((CONV, 4), 0.5)          # ggml [4, CONV]: F32
            t[p + "ssm_dt.bias"] = r.normal((HV,), 0.4)
            t[p + "ssm_a"] = -(0.3 + 2.0 * r.g.random_sample((HV,))).astype(np.float32)
            t[p + "ssm_beta.weight"] = r.normal((HV, E), 1.0 / math.sqrt(E))
            t[p + "ssm_alpha.weight"] = r.normal((HV, E), 1.0 / math.sqrt(E))
            t[p + "ssm_norm.weight"] = r.normal((S,), 0.1, 1.0)
            t[p + "ssm_out.weight"] = r.normal((E, VAL), 0.7 / math.sqrt(VAL))
        else:                                  # full attention with the output gate
            t[p + "attn_q.weight"] = r.normal((2 * H * D, E), 1.0 / math.sqrt(E))
            t[p + "attn_k.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
            t[p + "attn_v.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
            wqk = (16.0 / D) ** 0.25
            t[p + "attn_q_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
            t[p + "attn_k_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
            t[p + "attn_output.weight"] = r.normal((E, H * D), 0.7 / math.sqrt(H * D))
        t[p + "ffn_gate.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_up.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_down.weight"] = r.normal((E, F), 0.7 / math.sqrt(F))
    t["output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    t["output.weight"] = r.normal((V, E), 4.0 / math.sqrt(E))
    kv = {
        "general.architecture": "qwen35",
        "general.type": "model",
        "general.name": ("qwen35-tiny-s128" if big else "qwen35-tiny") + ("-mtp" if mtp else ""),
        "qwen35.block_count": (VT.UINT32, L + (1 if mtp else 0)),
        "qwen35.context_length": (VT.UINT32, 4096),
        "qwen35.embedding_length": (VT.UINT32, E),
        "qwen35.feed_forward_length": (VT.UINT32, F),
        "qwen35.attention.head_count": (VT.UINT32, H),
        "qwen35.attention.head_count_kv": (VT.UINT32, HKV),
        "qwen35.attention.key_length": (VT.UINT32, D),
        "qwen35.attention.value_length": (VT.UINT32, D),
        "qwen35.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
        "qwen35.rope.freq_base": (VT.FLOAT32, 1000000.0),
        "qwen35.rope.dimension_count": (VT.UINT32, NROT),
        "qwen35.rope.dimension_sections": (VT.INT32, [11, 11, 10, 0] if big else [8, 4, 4, 0]),
        "qwen35.ssm.conv_kernel": (VT.UINT32, 4),
        "qwen35.ssm.state_size": (VT.UINT32, S),
        "qwen35.ssm.group_count": (VT.UINT32, HK),
        "qwen35.ssm.time_step_rank": (VT.UINT32, HV),
        "qwen35.ssm.inner_size": (VT.UINT32, VAL),
        "qwen35.full_attention_interval": (VT.UINT32, interval),
    }
    if mtp:
        kv["qwen35.nextn_predict_layers"] = (VT.UINT32, 1)
    return {"arch": "qwen35", "tensors": t, "kv": kv, "vocab": vocab_qwen2()}


def qwen3moe_spec(seed: int) -> dict:
    """Qwen3 MoE (llama.cpp "qwen3moe", Qwen3-30B-A3B): attention with per-head Q/K norms and a Q wider than the
    hidden size, every layer a MoE FFN (softmax router, top-k, renormalized weights, separate gate / up / down expert
    tensors, SWIGLU, no shared expert, no per-expert scale). 64 experts, 8 used; the real model has 128 and 8."""
    E, H, HKV, D, L, V = 256, 16, 2, 128, 2, 64        # G = H / HKV = 8 and head_dim 128 as the real model
    X, K, FX = 64, 8, 256                              # experts, used, expert width (Q4_K needs a multiple of 256)
    r = Rng(seed, "qwen3moe-tiny")
    t: dict[str, np.ndarray] = {}
    t["token_embd.weight"] = r.normal((V, E), 1.0)
    for il in range(L):
        p = f"blk.{il}."
        t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "attn_q.weight"] = r.normal((H * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_k.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        t[p + "attn_v.weight"] = r.normal((HKV * D, E), 1.0 / math.sqrt(E))
        wqk = (16.0 / D) ** 0.25                                       # as the Gemma 4 model: q.k of a std of about 2
        t[p + "attn_q_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
        t[p + "attn_k_norm.weight"] = r.normal((D,), 0.05 * wqk, wqk)
        t[p + "attn_output.weight"] = r.normal((E, H * D), 0.7 / math.sqrt(H * D))
        t[p + "ffn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        # ggml [E, X] F32 in the real GGUFs; logits of a std of about 3 over the experts (the normed input has rms 1)
        t[p + "ffn_gate_inp.weight"] = r.normal((X, E), 3.0 / math.sqrt(E))
        t[p + "ffn_gate_exps.weight"] = r.normal((X, FX, E), 1.0 / math.sqrt(E))
        t[p + "ffn_up_exps.weight"] = r.normal((X, FX, E), 1.0 / math.sqrt(E))
        t[p + "ffn_down_exps.weight"] = r.normal((X, E, FX), 0.7 / math.sqrt(FX))
    t["output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    t["output.weight"] = r.normal((V, E), 4.0 / math.sqrt(E))
    kv = {
        "general.architecture": "qwen3moe",
        "general.type": "model",
        "general.name": "qwen3moe-tiny",
        "qwen3moe.block_count": (VT.UINT32, L),
        "qwen3moe.context_length": (VT.UINT32, 4096),
        "qwen3moe.embedding_length": (VT.UINT32, E),
        "qwen3moe.feed_forward_length": (VT.UINT32, 6 * FX),    # unused: the experts' width is given below
        "qwen3moe.attention.head_count": (VT.UINT32, H),
        "qwen3moe.attention.head_count_kv": (VT.UINT32, HKV),
        "qwen3moe.attention.key_length": (VT.UINT32, D),
        "qwen3moe.attention.value_length": (VT.UINT32, D),
        "qwen3moe.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
        "qwen3moe.rope.freq_base": (VT.FLOAT32, 1000000.0),
        "qwen3moe.expert_count": (VT.UINT32, X),
        "qwen3moe.expert_used_count": (VT.UINT32, K),
        "qwen3moe.expert_feed_forward_length": (VT.UINT32, FX),
    }
    return {"arch": "qwen3moe", "tensors": t, "kv": kv, "vocab": vocab_qwen2()}


QWEN4_CHAT_TEMPLATE = ("{%- for message in messages -%}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{%- endfor -%}"
                       "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}")
QWEN4_BF16 = ("hc_ffn_up", "hc_ffn_down_inject", "output_hc_down", "output_hc_up", "indexer.q_proj", "indexer.k_proj",
              "ssm_beta_alpha", "ple_conv1d")                  # the tensors the ggml-org Q4_K_M file keeps in BF16


def qwen4_types(name: str, arr: np.ndarray, variant: str) -> QT:
    """The type of a Qwen4 tensor: the ggml-org files' (Q8_0, Q4_K_M and the MTP sidecar), see qwen4_spec."""
    if name == "per_layer_token_embd.weight":
        return QT.IQ4_NL
    if arr.ndim < 2 or "ssm_conv1d" in name or "ffn_gate_inp" in name:   # norms, biases, the router, the conv taps: F32
        return QT.F32
    if variant == "q4km" and name.endswith("_exps.weight"):
        return QT.Q4_K
    if variant == "q4km" and any(k in name for k in QWEN4_BF16):
        return QT.BF16
    if variant == "mtp" and ("indexer.q_proj" in name or "indexer.k_proj" in name):
        return QT.BF16
    if "ple_conv1d" in name:                                   # taps of 4: no block type fits, F32 as the other conv taps
        return QT.F32
    return QT.Q8_0


def qwen4_spec(seed: int, top_k: int = 16, mtp: bool = False, layers: int = 4, qsa_layers: tuple = ()) -> dict:
    """Qwen4-35B-A3B (llama.cpp "qwen4exp"): hyper-connections, Gated DeltaNet and sparse-attention layers, a PLE module,
    a MoE with a shared expert. Tensor names, ggml shapes and metadata keys are those of the ggml-org GGUFs.

    4 layers: Gated DeltaNet 0-2 and a QSA layer 3 (the real model's 3 : 1 pattern, 40 layers). Kept from the real model
    because they decide a device path: 4 streams of low rank 256 (the merged down_inject is N = 260 rows, the grouped norm
    gammas are [E, 4]), the merged attn_qkv_gate and ssm_beta_alpha, G = 8 with head_dim 256, IMROPE sections 11 / 11 / 10 / 0,
    an indexer of 4 heads of 128 with pools of 4 cells, PLE on layer 1 with kernel 4 and a history of 9, 32 experts (a multiple
    of 16) with 8 used, the shared expert and its 1-D gate. Gated DeltaNet is the Qwen3.5 tiny model's (S 32, 4 key and
    16 value heads). n_embd, head_dim and the low rank are all 256, so the expert width is 512 (the real one) and the shared
    width 384: no MoE tensor is square, and a transposed down projection or a mixed-up width changes a shape (check_qwen4_contract).
    top_k is the indexer's budget in cells: 16 is 4 pools, so the selection runs from 20 tokens on; 256 is
    64 pools, which a sequence of up to 255 tokens never fills.
    mtp: the sidecar of the real mtp-*.gguf: block_count 5 with block 4 alone (a QSA layer with its MoE), the nextn tensors, the
    trunk's token_embd and output, no PLE and no per-layer table.
    layers: 8 gives two QSA layers (3 and 7, each with its own indexer cache, pooled keys and mask) in one graph; the first four
    layers are the 4-layer file's."""
    E, V, L = 256, 64, layers
    qsa_at = set(qsa_layers) if qsa_layers else {il for il in range(L) if il % 4 == 3}
    HC, LR = 4, 256
    HD, NI = HC * E, LR + HC                      # 1024 stream width, 260 rows of down_inject
    S, HK, HV = 32, 4, 16                         # Gated DeltaNet: state size, key heads, value heads
    KEY, VAL = S * HK, S * HV
    CONV = 2 * KEY + VAL                          # 768
    H, HKV, D, NROT = 16, 2, 256, 64
    NIH, ID, KPOOL = 4, 128, 4
    X, K, FX, FS = 32, 8, 512, 384                # expert width as in the real model (Q4_K rows need a multiple of 256); shared width 384
    PLE_LAYER, NGRAM, PER_GRAM, PKERN, PDIM = 1, 3, 4, 4, 32
    PN = (NGRAM - 1) * PER_GRAM                   # 8 heads of 32 = E
    assert PN * PDIM == E
    r = Rng(seed, "qwen4-tiny")                   # every top_k shares the weights
    t: dict[str, np.ndarray] = {}

    def n(shape, std, mean=0.0):
        return r.normal(shape, std, mean)

    def block(il: int, p: str, rr: Rng, qsa: bool, ple: bool) -> None:
        def n(shape, std, mean=0.0):
            return rr.normal(shape, std, mean)
        # the streams' mixers: grouped norm gammas (1 + w of the converter), the down and inject rows, the up rows
        for m in ("attn", "ffn"):
            t[p + f"hc_{m}_norm.weight"] = n((HD,), 0.1, 1.0)
            t[p + f"hc_{m}_down_inject.weight"] = n((NI, HD), 1.0 / math.sqrt(HD))
            t[p + f"hc_{m}_up.weight"] = n((HD, LR), 2.0 / math.sqrt(LR))
        if qsa:
            t[p + "attn_q.weight"] = n((2 * H * D, E), 2.0 / math.sqrt(E))        # q and gate interleaved per head
            t[p + "attn_k.weight"] = n((HKV * D, E), 2.0 / math.sqrt(E))
            t[p + "attn_v.weight"] = n((HKV * D, E), 2.0 / math.sqrt(E))
            t[p + "attn_q_norm.weight"] = n((D,), 0.07, 1.4)                      # q.k of a std of about 2
            t[p + "attn_k_norm.weight"] = n((D,), 0.07, 1.4)
            t[p + "attn_output.weight"] = n((E, H * D), 1.4 / math.sqrt(H * D))
            t[p + "indexer.q_proj.weight"] = n((NIH * ID, E), 2.0 / math.sqrt(E))
            t[p + "indexer.k_proj.weight"] = n((ID, E), 2.0 / math.sqrt(E))
            t[p + "indexer.q_norm.weight"] = n((ID,), 0.1, 1.0)
            t[p + "indexer.k_norm.weight"] = n((ID,), 0.1, 1.0)
        else:
            t[p + "attn_qkv_gate.weight"] = n((CONV + VAL, E), 2.0 / math.sqrt(E))   # [q k v | z]
            t[p + "ssm_conv1d.weight"] = n((CONV, 4), 0.5)
            t[p + "ssm_dt.bias"] = n((HV,), 0.4)
            t[p + "ssm_a"] = -(0.3 + 2.0 * rr.g.random_sample((HV,))).astype(np.float32)
            t[p + "ssm_beta_alpha.weight"] = n((2 * HV, E), 2.0 / math.sqrt(E))      # [beta | alpha]
            t[p + "ssm_norm.weight"] = n((S,), 0.1, 1.0)
            t[p + "ssm_out.weight"] = n((E, VAL), 1.4 / math.sqrt(VAL))
        if ple:
            t[p + "ple_key.weight"] = n((HD, E), 1.0 / math.sqrt(E))
            t[p + "ple_value.weight"] = n((E, E), 1.0 / math.sqrt(E))
            t[p + "ple_norm_key.weight"] = n((HD,), 0.1, 1.0)
            t[p + "ple_norm_query.weight"] = n((HD,), 0.1, 1.0)
            t[p + "ple_norm_conv.weight"] = n((HD,), 0.1, 1.0)
            t[p + "ple_conv1d.weight"] = n((HD, PKERN), 0.5)
        t[p + "ffn_gate_inp.weight"] = n((X, E), 6.0 / math.sqrt(E))               # logits of a std of about 3 over the experts
        t[p + "ffn_gate_exps.weight"] = n((X, FX, E), 2.0 / math.sqrt(E))
        t[p + "ffn_up_exps.weight"] = n((X, FX, E), 2.0 / math.sqrt(E))
        t[p + "ffn_down_exps.weight"] = n((X, E, FX), 1.4 / math.sqrt(FX))
        t[p + "ffn_gate_inp_shexp.weight"] = n((E,), 2.0 / math.sqrt(E))
        t[p + "ffn_gate_shexp.weight"] = n((FS, E), 2.0 / math.sqrt(E))
        t[p + "ffn_up_shexp.weight"] = n((FS, E), 2.0 / math.sqrt(E))
        t[p + "ffn_down_shexp.weight"] = n((E, FS), 1.4 / math.sqrt(FS))

    # the PLE hash: n-gram multipliers of the real file; per head a prime vocabulary of 61 .. 97 rows, offsets
    # cumulative, the table padded to a multiple of 512 rows as the real one is
    primes = [61, 67, 71, 73, 79, 83, 89, 97]
    offsets = [int(sum(primes[:i])) for i in range(PN)]
    ple_rows = (sum(primes) + 511) // 512 * 512
    voc = vocab_qwen4()
    n_layer_all = L + (1 if mtp else 0)
    ratios = [KPOOL if il in qsa_at else 0 for il in range(L)] + ([KPOOL] if mtp else [])
    recurrent = [il not in qsa_at for il in range(L)] + ([False] if mtp else [])

    t["token_embd.weight"] = n((V, E), 1.0)
    t["output_hc_norm.weight"] = n((HD,), 0.1, 1.0)
    t["output_hc_down.weight"] = n((LR, HD), 1.0 / math.sqrt(HD))
    t["output_hc_up.weight"] = n((HD, LR), 2.0 / math.sqrt(LR))
    t["output.weight"] = n((V, E), 8.0 / math.sqrt(E))
    t["per_layer_token_embd.weight"] = np.concatenate(
        [n((sum(primes), PDIM), 1.0), np.zeros((ple_rows - sum(primes), PDIM), np.float32)])
    for il in range(L):
        block(il, f"blk.{il}.", r, il in qsa_at, il == PLE_LAYER)
    if mtp:
        trunk = {k: v for k, v in t.items() if k in ("token_embd.weight", "output.weight")}
        t.clear()
        t.update(trunk)
        rm = Rng(seed, "qwen4-tiny-mtp")
        block(L, f"blk.{L}.", rm, True, False)
        p = f"blk.{L}.nextn."
        t[p + "eh_proj.weight"] = rm.normal((E, 2 * E), 1.0 / math.sqrt(2 * E))
        t[p + "enorm.weight"] = rm.normal((E,), 0.1, 1.0)
        t[p + "hnorm.weight"] = rm.normal((HD,), 0.1, 1.0)
        t[p + "hc_head_norm.weight"] = rm.normal((HD,), 0.1, 1.0)
        t[p + "hc_head_down.weight"] = rm.normal((LR, HD), 1.0 / math.sqrt(HD))
        t[p + "hc_head_up.weight"] = rm.normal((HD, LR), 2.0 / math.sqrt(LR))

    name = "qwen4-tiny" + ("-mtp" if mtp else "-wide" if top_k > 16 else "-2pool" if layers == 8 else "")
    kv = {
        "general.architecture": "qwen4exp",
        "general.type": "model",
        "general.sampling.top_k": (VT.INT32, 20),
        "general.sampling.top_p": (VT.FLOAT32, 0.95),
        "general.sampling.temp": (VT.FLOAT32, 1.0),
        "general.name": name,
        "general.size_label": f"{X}xtiny",
        "general.license": "apache-2.0",
        "general.tags": (VT.STRING, ["image-text-to-text"]),
        "qwen4exp.block_count": (VT.UINT32, n_layer_all),
        "qwen4exp.context_length": (VT.UINT32, 4096),
        "qwen4exp.embedding_length": (VT.UINT32, E),
        "qwen4exp.attention.head_count": (VT.UINT32, H),
        "qwen4exp.attention.head_count_kv": (VT.UINT32, HKV),
        "qwen4exp.rope.dimension_sections": (VT.INT32, [11, 11, 10, 0]),
        "qwen4exp.rope.freq_base": (VT.FLOAT32, 10000000.0),
        "qwen4exp.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
        "qwen4exp.expert_count": (VT.UINT32, X),
        "qwen4exp.expert_used_count": (VT.UINT32, K),
        "qwen4exp.attention.key_length": (VT.UINT32, D),
        "qwen4exp.attention.value_length": (VT.UINT32, D),
        "qwen4exp.expert_feed_forward_length": (VT.UINT32, FX),
        "qwen4exp.expert_shared_feed_forward_length": (VT.UINT32, FS),
        "qwen4exp.ssm.conv_kernel": (VT.UINT32, 4),
        "qwen4exp.ssm.state_size": (VT.UINT32, S),
        "qwen4exp.ssm.group_count": (VT.UINT32, HK),
        "qwen4exp.ssm.time_step_rank": (VT.UINT32, HV),
        "qwen4exp.ssm.inner_size": (VT.UINT32, VAL),
        "qwen4exp.attention.recurrent_layers": (VT.BOOL, recurrent),
        "qwen4exp.full_attention_interval": (VT.UINT32, 4),
        "qwen4exp.rope.dimension_count": (VT.UINT32, NROT),
        "qwen4exp.hyper_connection.count": (VT.UINT32, HC),
        "qwen4exp.hyper_connection.low_rank": (VT.UINT32, LR),
        "qwen4exp.attention.indexer.head_count": (VT.UINT32, NIH),
        "qwen4exp.attention.indexer.key_length": (VT.UINT32, ID),
        "qwen4exp.attention.indexer.top_k": (VT.UINT32, top_k),
        "qwen4exp.attention.compress_ratios": (VT.INT32, ratios),
        "tokenizer.ggml.add_eos_token": (VT.BOOL, False),
        "tokenizer.chat_template": QWEN4_CHAT_TEMPLATE,
        "tokenizer.ggml.clean_spaces": (VT.BOOL, False),
    }
    for k in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
        kv[k] = (kv[k][0], list(kv[k][1]))
    if mtp:
        kv["qwen4exp.nextn_predict_layers"] = (VT.UINT32, 1)
    else:
        kv.update({
            "qwen4exp.ple.layers": (VT.INT32, [PLE_LAYER]),
            "qwen4exp.ple.ngram_size": (VT.UINT32, NGRAM),
            "qwen4exp.ple.heads_per_ngram": (VT.UINT32, PER_GRAM),
            "qwen4exp.ple.conv_kernel": (VT.UINT32, PKERN),
            "qwen4exp.ple.eos_token_id": (VT.UINT32, voc["ids"]["padding"]),
            "qwen4exp.ple.image_token_id": (VT.UINT32, voc["image"]),
            "qwen4exp.embedding_length_per_layer_input": (VT.UINT32, PDIM),
            "qwen4exp.ple.layer_multipliers": (VT.UINT64, [23703573157769, 20109073645365, 8052911324071]),
            "qwen4exp.ple.head_offsets": (VT.UINT64, offsets),
            "qwen4exp.ple.head_vocab_sizes": (VT.UINT64, primes),
        })
    return {"arch": "qwen4exp", "tensors": t, "kv": kv, "vocab": voc, "types": qwen4_types}


def gemma4_spec(seed: int, shared: bool = False, moe: bool = False) -> dict:
    """moe: Gemma 4 26B-A4B's layer: every layer has a dense FFN (the "shared expert", with its own norms) beside 16 experts of which
    4 are used (a softmax router behind RMS_NORM / scale / MUL, one gate-up tensor, a per-expert output scale, the expert and the
    dense outputs combined), so the graph has the dense products that Tesseract Pivot moves around the router and the experts.
    shared: Gemma 4 E2B / E4B's KV sharing: layers 0 and 1 (SWA, full) own their KV cache and layers 2 and 3 (SWA, full)
    attend to those two layers' K and V (llama.cpp's n_layer_kv_from_start = 2), so a FLASH_ATTN reads a plane that an
    earlier layer's SET_ROWS wrote, with the rest of the layer's nodes between them."""
    E, H, F, L, V = 256, 16, 512, 4, 64
    D_SWA, HKV_SWA, D_FULL, HKV_FULL = 64, 8, 128, 1
    is_swa = [True, False, True, False] if shared else [True, True, True, False]
    n_shared = 2 if shared else 0
    n_swa = 16
    X, K, FX = 16, 4, 128                                               # experts, used, expert width (moe)
    r = Rng(seed, "gemma4-tiny-shared" if shared else "gemma4-tiny-moe" if moe else "gemma4-tiny")
    t: dict[str, np.ndarray] = {}
    t["token_embd.weight"] = r.normal((V, E), 1.0 / math.sqrt(E))   # x sqrt(E) in the graph -> O(1)
    # rope_freqs: shared by the full layers ([D_FULL / 2]); the 12B rotates the first 25 % of the
    # pairs and gives the rest 1e30 (angle 0)
    rf = np.full((D_FULL // 2,), 1e30, np.float32)
    rf[: D_FULL // 8] = 1.0
    t["rope_freqs.weight"] = rf
    for il in range(L):
        p = f"blk.{il}."
        d, hkv = (D_SWA, HKV_SWA) if is_swa[il] else (D_FULL, HKV_FULL)
        t[p + "attn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "attn_q.weight"] = r.normal((H * d, E), 1.0 / math.sqrt(E))
        has_kv = il < L - n_shared                                      # a layer that shares KV has no K / V projections
        if has_kv:
            t[p + "attn_k.weight"] = r.normal((hkv * d, E), 1.0 / math.sqrt(E))
        if has_kv and is_swa[il]:                                       # full layers: V = K projection
            t[p + "attn_v.weight"] = r.normal((hkv * d, E), 1.0 / math.sqrt(E))
        # attention scale 1.0 on RMS-normed q and k: with norm weights w, q.k has a std of
        # sqrt(d)*w^2; w = (16/d)^(1/4) gives 2 (the 12B's learned weights shape this, random ones
        # with w = 1 would make every softmax one-hot and the model chaotic)
        wqk = (16.0 / d) ** 0.25
        t[p + "attn_q_norm.weight"] = r.normal((d,), 0.05 * wqk, wqk)
        if has_kv:
            t[p + "attn_k_norm.weight"] = r.normal((d,), 0.05 * wqk, wqk)
        t[p + "attn_output.weight"] = r.normal((E, H * d), 1.0 / math.sqrt(H * d))
        t[p + "post_attention_norm.weight"] = r.normal((E,), 0.1, 0.7)
        t[p + "ffn_norm.weight"] = r.normal((E,), 0.1, 1.0)
        t[p + "ffn_gate.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_up.weight"] = r.normal((F, E), 1.0 / math.sqrt(E))
        t[p + "ffn_down.weight"] = r.normal((E, F), 1.0 / math.sqrt(F))
        t[p + "post_ffw_norm.weight"] = r.normal((E,), 0.1, 0.7)
        if moe:
            t[p + "ffn_gate_inp.weight"] = r.normal((X, E), 3.0 / math.sqrt(E))      # the router: F32 [E, X], logits of a std of about 3
            t[p + "ffn_gate_inp.scale"] = r.normal((E,), 0.1, 1.0)
            t[p + "pre_ffw_norm_2.weight"] = r.normal((E,), 0.1, 1.0)
            t[p + "post_ffw_norm_1.weight"] = r.normal((E,), 0.1, 0.7)
            t[p + "post_ffw_norm_2.weight"] = r.normal((E,), 0.1, 0.7)
            t[p + "ffn_gate_up_exps.weight"] = r.normal((X, 2 * FX, E), 1.0 / math.sqrt(E))
            t[p + "ffn_down_exps.weight"] = r.normal((X, E, FX), 0.7 / math.sqrt(FX))
            t[p + "ffn_down_exps.scale"] = r.normal((X,), 0.1, 1.0)
        t[p + "layer_output_scale.weight"] = np.array([0.6 + 0.1 * il], np.float32)
    t["output_norm.weight"] = r.normal((E,), 0.1, 1.0)
    # tied head (no output.weight): logits = token_embd . h; token_embd rows have norm ~1 and h
    # (after output_norm) ~ sqrt(E), so the logits have a std of ~1: scale the norm instead
    t["output_norm.weight"] *= 4.0
    kv = {
        "general.architecture": "gemma4",
        "general.type": "model",
        "general.name": "gemma4-tiny-shared" if shared else "gemma4-tiny-moe" if moe else "gemma4-tiny",
        "gemma4.block_count": (VT.UINT32, L),
        "gemma4.context_length": (VT.UINT32, 4096),
        "gemma4.embedding_length": (VT.UINT32, E),
        "gemma4.feed_forward_length": (VT.UINT32, F),
        "gemma4.attention.head_count": (VT.UINT32, H),
        "gemma4.attention.head_count_kv": (VT.INT32, [HKV_SWA if s else HKV_FULL for s in is_swa]),
        "gemma4.rope.freq_base": (VT.FLOAT32, 1000000.0),
        "gemma4.rope.freq_base_swa": (VT.FLOAT32, 10000.0),
        "gemma4.attention.layer_norm_rms_epsilon": (VT.FLOAT32, 1e-6),
        "gemma4.attention.key_length": (VT.UINT32, D_FULL),
        "gemma4.attention.value_length": (VT.UINT32, D_FULL),
        "gemma4.final_logit_softcapping": (VT.FLOAT32, 30.0),
        "gemma4.attention.sliding_window": (VT.UINT32, n_swa),
        "gemma4.attention.shared_kv_layers": (VT.UINT32, n_shared),
        "gemma4.embedding_length_per_layer_input": (VT.UINT32, 0),
        "gemma4.attention.sliding_window_pattern": (VT.BOOL, is_swa),
        "gemma4.attention.key_length_swa": (VT.UINT32, D_SWA),
        "gemma4.attention.value_length_swa": (VT.UINT32, D_SWA),
        "gemma4.rope.dimension_count": (VT.UINT32, D_FULL),
        "gemma4.rope.dimension_count_swa": (VT.UINT32, D_SWA),
    }
    if moe:
        kv["gemma4.expert_count"] = (VT.UINT32, X)
        kv["gemma4.expert_used_count"] = (VT.UINT32, K)
        kv["gemma4.expert_feed_forward_length"] = (VT.UINT32, FX)
    return {"arch": "gemma4", "tensors": t, "kv": kv, "vocab": vocab_gemma4()}


def tensor_type(name: str, arr: np.ndarray, variant: str, spec: dict | None = None) -> QT:
    """Every 2D weight in the variant's type (as the real Q8_0 GGUFs), 1D tensors F32; a model with its own rule (spec["types"]) decides."""
    if spec is not None and "types" in spec:
        return spec["types"](name, arr, variant)
    if arr.ndim < 2 or "ssm_conv1d" in name or "ffn_gate_inp" in name:   # the convolution kernel and the router are F32 matrices in the real GGUFs too
        return QT.F32
    return {"q8_0": QT.Q8_0, "q4_k": QT.Q4_K}[variant]


FILE_TYPE = {"q8_0": 7, "q4_k": 14, "q4km": 15, "mtp": 7}   # llama_ftype: MOSTLY_Q8_0, MOSTLY_Q4_K_S (Q4_K everywhere), MOSTLY_Q4_K_M


def write_model(spec: dict, variant: str, path: Path) -> dict:
    arch = spec["arch"]
    tmp = path.with_suffix(path.suffix + ".tmp")
    w = gguf.GGUFWriter(str(tmp), arch)                 # adds general.architecture
    for k, v in spec["kv"].items():
        if k == "general.architecture":
            continue
        if isinstance(v, str):
            w.add_string(k, v)
        else:
            vt, val = v
            if isinstance(val, list):
                w.add_key_value(k, val, VT.ARRAY, sub_type=vt)
            else:
                w.add_key_value(k, val, vt)
    w.add_uint32("general.file_type", FILE_TYPE[variant])
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    voc = spec["vocab"]
    w.add_string("tokenizer.ggml.model", voc["tokenizer.ggml.model"])
    if voc["tokenizer.ggml.pre"]:
        w.add_string("tokenizer.ggml.pre", voc["tokenizer.ggml.pre"])
    w.add_token_list(voc["tokens"])
    w.add_token_types(voc["types"])
    if voc["scores"] is not None:
        w.add_token_scores(voc["scores"])
    w.add_token_merges(voc["merges"])
    for key, tid in voc["ids"].items():
        w.add_uint32(f"tokenizer.ggml.{key}_token_id", tid)
    w.add_bool("tokenizer.ggml.add_bos_token", voc["add_bos"])
    if arch == "gemma4":
        w.add_bool("tokenizer.ggml.add_space_prefix", False)

    info = {"tensors": 0, "max_err": {}}
    for name, arr in spec["tensors"].items():
        qt = tensor_type(name, arr, variant, spec)
        data, err = encode(name, arr, qt)
        if qt == QT.F32:
            w.add_tensor(name, data)
        else:
            w.add_tensor(name, data, raw_dtype=qt)
        info["tensors"] += 1
        info["max_err"][qt.name] = max(info["max_err"].get(qt.name, 0.0), err)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, path)
    return info


QWEN4_ROPE_SECTIONS = [11, 11, 10, 0]


def check_qwen4_contract(r: "gguf.GGUFReader", variant: str) -> None:
    """The properties of a tiny Qwen4 file that decide a device path, read from the file itself (not from the spec).

    A change of the generator that breaks one fails --check, and with it the ctest that regenerates the files. The values:
    4 streams of low rank 256 (down_inject of 260 rows), a PLE history of (kernel - 1) * n-gram = 9 > the 8 of a conv state,
    a multiple of 16 experts with 8 used, an indexer of 4 heads of 128, G = 8, the IMROPE sections, pools of 4 cells with a budget
    of 16 (256 for the wide file) cells, the 3 : 1 layer pattern. The dimensions n_embd, expert width and shared width differ
    from each other, so that a square tensor cannot hide a transposed or mixed-up dimension."""
    def kv(key):
        c = r.fields["qwen4exp." + key].contents()
        return [int(x) for x in c] if isinstance(c, (list, np.ndarray)) else int(c) if isinstance(c, (int, np.integer, bool, np.bool_)) else c

    shapes = {t.name: [int(x) for x in t.shape] for t in r.tensors}
    name = bytes(r.fields["general.name"].parts[-1]).decode()
    mtp, wide = variant == "mtp", name.endswith("-wide")
    E, HC, LR = kv("embedding_length"), kv("hyper_connection.count"), kv("hyper_connection.low_rank")
    X, K, FX, FS = kv("expert_count"), kv("expert_used_count"), kv("expert_feed_forward_length"), kv("expert_shared_feed_forward_length")
    H, HKV, D = kv("attention.head_count"), kv("attention.head_count_kv"), kv("attention.key_length")
    top_k, kpool = kv("attention.indexer.top_k"), kv("attention.compress_ratios")
    L_all, n_nextn = kv("block_count"), (kv("nextn_predict_layers") if mtp else 0)
    L = L_all - n_nextn

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise AssertionError(f"qwen4 contract ({name}): {what}")

    need((E, HC, LR) == (256, 4, 256), f"n_embd {E}, hyper-connections {HC}, low rank {LR} (want 256, 4, 256)")
    need(kv("attention.indexer.head_count") == 4 and kv("attention.indexer.key_length") == 128, "the indexer is 4 heads of 128")
    need(H // HKV == 8 and H % HKV == 0 and (H, HKV, D) == (16, 2, 256), f"heads {H}, kv heads {HKV}, head_dim {D}: G = H / HKV must be 8")
    need(kv("rope.dimension_sections") == QWEN4_ROPE_SECTIONS, f"rope sections {kv('rope.dimension_sections')}")
    need(X % 16 == 0 and X == 32 and K == 8, f"{X} experts, {K} used (a multiple of 16 and 8)")
    need(len({E, FX, FS}) == 3, f"n_embd {E}, expert width {FX} and shared width {FS} must differ")
    need(FX % 256 == 0, f"expert width {FX} is not a multiple of 256 (Q4_K rows)")
    need(top_k == (256 if wide else 16), f"indexer budget {top_k}")
    ratios = [int(x) for x in kv("attention.compress_ratios")]
    need(ratios == [4 if il % 4 == 3 else 0 for il in range(L)] + [4] * (L_all - L) and len(ratios) == L_all,
         f"compress ratios {ratios}: pools of 4 cells on the QSA layers")
    rec = [bool(x) for x in kv("attention.recurrent_layers")]
    need(rec == [il % 4 != 3 for il in range(L)] + [False] * (L_all - L), f"recurrent layers {rec}: 3 Gated DeltaNet to 1 QSA")
    if not mtp:
        need(L == (8 if name.endswith("-2pool") else 4), f"{L} layers")
        need((kv("ssm.state_size"), kv("ssm.group_count"), kv("ssm.time_step_rank"), kv("ssm.conv_kernel")) == (32, 4, 16, 4),
             "Gated DeltaNet of S 32, 4 key heads, 16 value heads, kernel 4")
        pk, ng, per = kv("ple.conv_kernel"), kv("ple.ngram_size"), kv("ple.heads_per_ngram")
        need(pk == 4 and ng == 3 and per == 4, f"PLE kernel {pk}, n-gram {ng}, {per} heads per n-gram")
        need((pk - 1) * ng == 9 and (pk - 1) * ng > 8, f"PLE history {(pk - 1) * ng} (must be 9, more than a conv state of 8)")
        need((ng - 1) * per * kv("embedding_length_per_layer_input") == E, "PLE heads x dimension is n_embd")
        need(kv("ple.layers") == [1], f"PLE layers {kv('ple.layers')}")
        need(shapes["blk.1.ple_conv1d.weight"] == [pk, HC * E], f"ple_conv1d {shapes['blk.1.ple_conv1d.weight']}")
    HD = HC * E
    for il in range(L_all):
        p = f"blk.{il}."
        if p + "hc_attn_down_inject.weight" not in shapes:
            continue
        for m in ("attn", "ffn"):
            need(shapes[p + f"hc_{m}_down_inject.weight"] == [HD, LR + HC] and LR + HC == 260, f"{p}hc_{m}_down_inject {shapes[p + f'hc_{m}_down_inject.weight']}")
            need(shapes[p + f"hc_{m}_up.weight"] == [LR, HD], f"{p}hc_{m}_up {shapes[p + f'hc_{m}_up.weight']}")
            need(shapes[p + f"hc_{m}_norm.weight"] == [HD], f"{p}hc_{m}_norm {shapes[p + f'hc_{m}_norm.weight']}")
        need(shapes[p + "ffn_gate_exps.weight"] == [E, FX, X] and shapes[p + "ffn_up_exps.weight"] == [E, FX, X],
             f"{p}ffn_gate_exps / ffn_up_exps {shapes[p + 'ffn_gate_exps.weight']} (want [n_embd, expert width, experts])")
        need(shapes[p + "ffn_down_exps.weight"] == [FX, E, X], f"{p}ffn_down_exps {shapes[p + 'ffn_down_exps.weight']} (want [expert width, n_embd, experts])")
        need(shapes[p + "ffn_gate_inp.weight"] == [E, X], f"{p}ffn_gate_inp {shapes[p + 'ffn_gate_inp.weight']}")
        need(shapes[p + "ffn_gate_inp_shexp.weight"] == [E], f"{p}ffn_gate_inp_shexp {shapes[p + 'ffn_gate_inp_shexp.weight']} (1-D)")
        need(shapes[p + "ffn_gate_shexp.weight"] == [E, FS] and shapes[p + "ffn_up_shexp.weight"] == [E, FS], f"{p}ffn_gate_shexp / ffn_up_shexp")
        need(shapes[p + "ffn_down_shexp.weight"] == [FS, E], f"{p}ffn_down_shexp {shapes[p + 'ffn_down_shexp.weight']}")
    if not mtp:
        need(shapes["output_hc_down.weight"] == [HD, LR] and shapes["output_hc_up.weight"] == [LR, HD], "output_hc_down / output_hc_up")


def check_model(spec: dict, variant: str, path: Path) -> None:
    """Read the file back with gguf-py: metadata, shapes (ggml order) and dequantized values."""
    r = gguf.GGUFReader(str(path))
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    assert arch == spec["arch"], arch
    toks = r.fields["tokenizer.ggml.tokens"]
    assert len(toks.data) == 64, len(toks.data)
    seen = {}
    for t in r.tensors:
        src = spec["tensors"][t.name]
        assert list(t.shape) == list(reversed(src.shape)), (t.name, list(t.shape), src.shape)
        qt = tensor_type(t.name, src, variant, spec)
        assert t.tensor_type == qt, (t.name, t.tensor_type, qt)
        back = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).reshape(src.shape)
        if qt == QT.F32:
            assert np.array_equal(back, src), t.name
        seen[t.name] = True
    missing = set(spec["tensors"]) - set(seen)
    assert not missing, missing
    if arch == "qwen4exp":
        check_qwen4_contract(r, variant)
    if "types" in spec:                      # a model that mirrors a real GGUF: every key it declares is in the file with its value
        for k, v in spec["kv"].items():
            f = r.fields[k]
            want = v if isinstance(v, str) else v[1]
            got = f.contents()
            if isinstance(want, float):
                assert abs(got - want) <= 1e-6 * max(1.0, abs(want)), (k, got, want)
            else:
                assert (list(got) if isinstance(want, list) else got) == want, (k, got, want)


SPECS = {"qwen2": qwen2_spec, "qwen35": qwen35_spec, "qwen35big": lambda seed: qwen35_spec(seed, True), "gemma4": gemma4_spec,
         "qwen4": qwen4_spec, "qwen4wide": lambda seed: qwen4_spec(seed, 256), "qwen4two": lambda seed: qwen4_spec(seed, 16, False, 8), "qwen4mtp": lambda seed: qwen4_spec(seed, 16, True),
         "gemma4shared": lambda seed: gemma4_spec(seed, True), "gemma4moe": lambda seed: gemma4_spec(seed, False, True), "qwen3moe": qwen3moe_spec, "qwen35mtp": lambda seed: qwen35_spec(seed, False, True),
         "qwen35bigmtp": lambda seed: qwen35_spec(seed, True, True), "dflash2": dflash2_spec}
OUTPUTS = [("qwen2-tiny-q8_0.gguf", "qwen2", "q8_0"),
           ("qwen2-tiny-q4_k.gguf", "qwen2", "q4_k"),
           ("gemma4-tiny-q8_0.gguf", "gemma4", "q8_0"),
           ("gemma4-tiny-shared-q8_0.gguf", "gemma4shared", "q8_0"),
           ("gemma4-tiny-moe-q8_0.gguf", "gemma4moe", "q8_0"),
           ("qwen35-tiny-q8_0.gguf", "qwen35", "q8_0"),
           ("qwen35-tiny-s128-q8_0.gguf", "qwen35big", "q8_0"),
           ("qwen35-tiny-mtp-q8_0.gguf", "qwen35mtp", "q8_0"),
           ("qwen35-tiny-s128-mtp-q8_0.gguf", "qwen35bigmtp", "q8_0"),
           ("qwen3moe-tiny-q8_0.gguf", "qwen3moe", "q8_0"),
           ("qwen3moe-tiny-q4_k.gguf", "qwen3moe", "q4_k"),
           ("qwen4-tiny-q8_0.gguf", "qwen4", "q8_0"),
           ("qwen4-tiny-wide-q8_0.gguf", "qwen4wide", "q8_0"),
           ("qwen4-tiny-q4km.gguf", "qwen4", "q4km"),
           ("qwen4-tiny-2pool-q8_0.gguf", "qwen4two", "q8_0"),
           ("qwen4-tiny-mtp-q8_0.gguf", "qwen4mtp", "mtp"),
           ("dflash2-tiny-q8_0.gguf", "dflash2", "q8_0")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--seed", type=int, default=20261031)
    ap.add_argument("--only", nargs="*", help="file names to write (default: all)")
    ap.add_argument("--check", action="store_true", help="read every file back, write it a second time and compare the bytes")
    ap.add_argument("--same-as", type=Path, metavar="DIR", help="every file written must equal the file of that name in DIR")
    ap.add_argument("--selftest-iq4nl", metavar="LIBGGML_BASE", help="compare the IQ4_NL encoder with ggml's and exit")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    if a.selftest_iq4nl:
        return selftest_iq4nl(a.selftest_iq4nl)
    if a.out_dir is None:
        ap.error("--out-dir is required")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict] = {}
    for fname, model, variant in OUTPUTS:
        if a.only and fname not in a.only:
            continue
        spec = specs.setdefault(model, SPECS[model](a.seed))
        path = a.out_dir / fname
        info = write_model(spec, variant, path)
        if a.check:
            check_model(spec, variant, path)
            again = path.with_suffix(path.suffix + ".again")
            write_model(spec, variant, again)
            same = again.read_bytes() == path.read_bytes()
            again.unlink()
            if not same:
                print(f"gen_tiny_models: {path}: a second run wrote other bytes", file=sys.stderr)
                return 1
        if a.same_as is not None and (a.same_as / fname).read_bytes() != path.read_bytes():
            print(f"gen_tiny_models: {path} differs from {a.same_as / fname}", file=sys.stderr)
            return 1
        if not a.quiet:
            errs = ", ".join(f"{k} {v:.3g}" for k, v in sorted(info["max_err"].items()) if k != "F32")
            print(f"gen_tiny_models: {path} ({info['tensors']} tensors, {path.stat().st_size} B; "
                  f"max |dequant - f32|: {errs}){' checked' if a.check else ''}")
    prompts = a.out_dir / "tiny-prompts.txt"
    tmp = prompts.with_suffix(".tmp")
    tmp.write_text("# klcheck --prompts for the tiny models (gen_tiny_models.py): the vocabularies' alphabet\n"
                   + "".join(p + "\n" for p in PROMPTS))
    os.replace(tmp, prompts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
