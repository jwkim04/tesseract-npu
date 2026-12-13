#!/usr/bin/env bash
# test_moe_fold.sh KLCHECK TINYDIR OUT — ctest ggml_tesseract_moe_fold (docs/design/06-software-verification.md SW-136): the tiny MoE
# models on the simulator in full mode (M7 settings), generated with the MUL_MAT_ID fold off (TSR_MOE_FOLD=0, the records of the
# unfused chain) and on; every logits row must be bit-identical, and the fold's debug lines must show that the group was taken on every MoE layer of a decode launch.
set -eu
KL=$1
D=$2
OUT=$3
rm -rf "$OUT"
mkdir -p "$OUT"
export TSR_DEVICE=sim TSR_SIM_RACE=fatal TSR_SIM_TMAX=4 TSR_SIM_THREADS=4 LLAMA_ATTN_ROT_DISABLE=1
for m in gemma4-tiny-moe-q8_0 qwen3moe-tiny-q8_0 qwen3moe-tiny-q4_k qwen4-tiny-q8_0 qwen4-tiny-2pool-q8_0; do
    TSR_MOE_FOLD=0 "$KL" run -m "$D/$m.gguf" --device sim --phase m7 --n-prompts 3 -n 12 --out "$OUT/$m.off.klc"
    TSR_MOE_FOLD=1 TSR_DEBUG=1 "$KL" run -m "$D/$m.gguf" --device sim --phase m7 --n-prompts 3 -n 12 --out "$OUT/$m.on.klc" \
        > "$OUT/$m.on.log" 2>&1
    # every MoE layer's down MUL_MAT_ID takes the fold in the decode launch (T=1): the layers that the log names (ffn_moe_down-N, any batch)
    # and the layers with a "+ fold" record at T=1 must be the same set, and not empty
    layers=$(sed -n 's/^\[tesseract\] MUL_MAT_ID  ffn_moe_down-\([0-9]*\) .*/\1/p' "$OUT/$m.on.log" | sort -u | wc -l)
    folded=$(sed -n 's/^\[tesseract\] MUL_MAT_ID  ffn_moe_down-\([0-9]*\) .* T=1 .* + fold$/\1/p' "$OUT/$m.on.log" | sort -u | wc -l)
    echo "$m: $folded of $layers MoE layers took the fold in a decode launch"
    [ "$layers" -gt 0 ] && [ "$folded" -eq "$layers" ] || { echo "$m: the fold is lost on a MoE layer"; exit 1; }
    "$KL" compare --ref "$OUT/$m.off.klc" --dev "$OUT/$m.on.klc" --expect-identical
    # the recorded tokens decoded in verification windows of up to 4 tokens (the batches of speculative decoding): the fold is for one
    # token, so these records are the unfused ones, and the order is the same Pivot order
    TSR_MOE_FOLD=0 "$KL" run -m "$D/$m.gguf" --device sim --phase m7 --tokens "$OUT/$m.off.klc" --verify-k 3 --out "$OUT/$m.voff.klc"
    TSR_MOE_FOLD=1 "$KL" run -m "$D/$m.gguf" --device sim --phase m7 --tokens "$OUT/$m.off.klc" --verify-k 3 --out "$OUT/$m.von.klc"
    "$KL" compare --ref "$OUT/$m.voff.klc" --dev "$OUT/$m.von.klc" --expect-identical
done
