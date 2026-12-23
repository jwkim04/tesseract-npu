# Changelog

Changes to Tesseract Basis, the firmware SDK in `sw/ctrl` and the host side that loads and drives it.
The format follows [Keep a Changelog](https://keepachangelog.com/). Versioning is described in
[docs/versioning.md](docs/versioning.md).

## [Unreleased]

## [1.10.2] - 2026-12-23

Basis ABI 1. Targets Tesseract Core capability 1.0. The PyTorch backend builds and runs with PyTorch 2.16, and
Muse Glimmer 1.5 30B is measured and documented. No device or host function changed: every result is bit-identical to
1.10.1. The op list keeps its 29 kinds and every kind revision (kind table signature 0xd508). A 1.10.2 host refuses an
image of 1.9.x or older when the device opens, as 1.10.0 did. It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0
([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- Documentation of Muse Glimmer 1.5 30B (llama.cpp `muse-glimmer`, Q4_K, text only) on the card: rates, accuracy and
  speculative decoding with its DFlash-2 drafter ([docs/performance.md](docs/performance.md)), and how to run a DFlash-2
  drafter ([docs/getting-started.md](docs/getting-started.md)).

### Fixed

- The PyTorch extension did not build against PyTorch 2.16, whose headers require C++20. It is now compiled as C++20.
  The compiler requirement is C++20.
- PyTorch backend with PyTorch 2.16: `torch.compile` failed to import the full mode (`hint_int` is gone), and a
  registered buffer was not recognized as a weight, so RoPE and the cached attention over it were not lowered.

## [1.10.1] - 2026-12-22

Basis ABI 1. Targets Tesseract Core capability 1.0. Fixes for a long process, for the dispatch history at open and
for DFlash: every result is bit-identical to 1.10.0. The op list keeps its 29 kinds and every kind revision (kind
table signature 0xd508). A 1.10.1 host refuses an image of 1.9.x or older when the device opens, as 1.10.0 did. It
runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Fixed

- A long process that never had a device error stopped with `BAD_DEP` (ERR_INFO 0) on the first op with a fresh dependency
  once a unit had taken more than 2^27 pushes since the runtime's last QCLEAR. The dispatcher judges a ticket more than 2^27
  pushes past its unit's clear point as stale, and only a QCLEAR moves the clear point; the runtime QCLEARed only at boot
  and after an error. R9 now also QCLEARs when `ISSUE_PIDX` is 2^24 or more past its value before the last QCLEAR (one SYNC
  push and a join every 2^24 pushes, with the queues idle), and the runtime logs a launch that pushes 2^27 - 2^24 entries or
  more. No output changes. One launch must push fewer than 2^27 - 2^24 entries
  (`docs/design/01-execution-model.md` §4.7, SW-144). Tests: `sim_queue` `test_clear_point_aging`, `sim_aging_slow` (slow),
  `fw_kernels_moe_rv_aging`.
- The transport writes `DBG_CTRL.HIST_CLEAR` at every normal open, so each process re-arms the dispatch history freeze and
  its first error is kept in the ring. An open that finds the ring frozen by an earlier process says so before it clears
  it. A `TSR_ATTACH` open writes nothing (`docs/design/05-debug.md` §5.6). Test: `transport_protocol`
  `test_hist_clear_at_open`.
- `llama-server` with a DFlash drafter on the device (`--model-draft dflash-*.gguf --spec-type draft-dflash2 -ngld 99`)
  stopped on its first request in the default configuration: the target graph writes the layer inputs that the drafter
  reads into a buffer on the target's device with `SET_ROWS`, and the device runs a `SET_ROWS` only into a KV cache, so the
  scheduler aborted on the pre-allocated destination. Patch `third_party/patches/0005-dflash-layer-input-buffer.patch` makes
  llama.cpp check, when it allocates that buffer, that a backend of the target context can write it, and take host copies of
  the features when none can (what `LLAMA_DFLASH_DEV=0` does). The CPU backend keeps the buffer. Drafts and generated
  tokens are those of `LLAMA_DFLASH_DEV=0`. SW-145. Test: `test-tsr-dflash` (ctest `ggml_tesseract_dflash_dev_sim`,
  `ggml_tesseract_dflash_dev_cpu`) on `dflash2-tiny-q8_0.gguf`, a tiny DFlash2 drafter for `qwen3moe-tiny-q8_0.gguf`: no
  abort, the mode the backend allows, the drafts and tokens of `LLAMA_DFLASH_DEV=0`.

## [1.10.0] - 2026-12-13

Basis ABI 1. Targets Tesseract Core capability 1.0. Faster decode of Qwen4 35B-A3B and of the MoE models, from the
host and the firmware alone: every result is bit-identical to 1.9.0. The op list keeps its 29 kinds and every kind
revision (kind table signature 0xd508); MUL_MAT_ID takes the FLAGS bit FOLD. A 1.10.0 host refuses an image of
1.9.x or older when the device opens. It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0
([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- MUL_MAT_ID FLAGS bit 0 (FOLD): for one token the down projection also multiplies the slots by the router's weights and adds them in
  slot order, as `build_moe_ffn`'s `ffn_moe_weighted` MUL, views and ADD chain do, with the same operations: the results are
  bit-identical. The builder takes the group by structure and replaces those records; `TSR_MOE_FOLD=0` turns it off. SW-136.

### Changed

- The merged qkvz weight of a Gated DeltaNet layer (Qwen4) is stored in two blocks, the qkv rows and the z rows, each over
  all four channels, and its `MUL_MAT` is two deferred records, so the z product streams under the convolution and the
  recurrence. `TSR_QKVZ_SPLIT=0` keeps the weight whole, `2` lowers the z block as a plain product, and a z block below
  `TSR_QKVZ_SPLIT_MIN_KIB` (1,024 KiB) is not split. SW-130.
- Tesseract Pivot moves the gate chain of a Gated DeltaNet layer with a merged beta / alpha product (Qwen4: the add, the
  softplus and the multiplication that make g, the sigmoid of beta, and the product) in front of the convolution, under
  the qkvz product, and no longer lets a view node tie that product to the convolution. Layers with a product each (Qwen3.5,
  Qwen3.8) keep their order. `TSR_PIVOT_GATE=0` turns it off. PV-22, PV-23.
- SSM_CONV loads each tap with its state row and starts its ops after their own loads, in tiles of 384 lines or more. SW-131.
- A launch reads the expert numbers of a layer once for its single-token MUL_MAT_ID records (the up and down projections reuse the
  gate-up's), and the down projection's scale table and router weights are joined after its first MVMs are queued. SW-137.
- MOE_ROUTE's selection rejects most words by one compare of the raw bits against the k-th key. The selected experts and their
  order are unchanged. SW-135.
- QSA_SELECT of a LINEAR row of 512 pools or more finds the K-th value from a sample and a band: a sample of the scores at a
  fractional stride, the sample's keys at three standard deviations from the expected rank as the band's bounds, one counting
  pass that keeps the band's keys in DTCM, and a selection of the K-th largest of the band. When the counts show that the band
  does not hold the K-th value, when it does not fit in its 1,024-word buffer or when the work passes a budget, the radix
  select runs as before. The result is the same for every row (the K-th value, the ties taken, the NaN scores). The record no
  longer reads the group maxima of QSA_SCORE and the group bound of the radix is gone. The kind revision does not change.
  SW-140.
- HC_MIX waits for the load of `x` alone before the RMS sums and for the load of the norm weight only at the first multiply, so
  the first reduction runs while the weight loads. The results do not change. SW-142.
- Tesseract Pivot hoists the selection of a sparse-attention layer under the streams of its projections: the score of the
  indexer leads the projections wq, wk and wv in the MVM queue, and the selection, which needs none of their data, runs while
  they stream. The views through which the attention reads q, k and v move to the attention first, so that the mask's FILL does not
  depend on the query. `TSR_PIVOT_LEAD=0` keeps llama.cpp's order of the indexer. The order of the records changes, the results do
  not. PV-25.
- `TSR_SIM_CARD=k4dual` and `k4qpipe` bound the memory rate of the simulator's MVM model to 1.4 weight beats per cycle and
  channel, what the card delivers, unless `TSR_SIM_MEM_RATE` is set. Only the cycle counts change. SW-141.
- The profile report accepts launches that are outside a dumped plan (plan 0: the staged chunks of a prefill). SW-143.

## [1.9.0] - 2026-12-12

Basis ABI 1. Targets Tesseract Core capability 1.0. Qwen4 35B-A3B (llama.cpp `qwen4exp`) runs on the device in full
mode, one launch per decode token. The op list has 29 kinds (kind table signature 0xd508), five more than in 1.8.0;
every other kind revision is unchanged. It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0
([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- The op list kinds HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27), each at kind revision 1, for the hyper-connection
  mixer, the hyper-connection combine and the per-layer-embedding gate of Qwen4 (llama.cpp `qwen4exp`). Each replaces a
  chain of 8 to 13 records. HC_MIX has the FULL form (one token: the grouped norm, the two weight products, the SiLU, the
  sigmoid gate and the sum over the streams, with the inject words written for the combine), the HEAD form (the final
  mixer) and the PRE_ONLY form (the `DSV4_HC_PRE` node alone). HC_POST adds the block output to every stream, scaled by
  2 sigmoid(inject), or by given weights. PLE_GATE turns the stream dot product into a gate by a signed square root and a
  sigmoid and multiplies the value by it. They use existing tile ops only. `tsr_k_hc_mix`, `tsr_k_hc_post` and
  `tsr_k_ple_gate` in `tsr-kinds` encode them without ggml; the planners are in `tsr/plan_hc.hpp` and the references
  in `sw/ctrl/ref/hc_ref.cpp`. SW §7.2, §7.5, §7.12, SW-122 and SW-123.
- The op list kinds QSA_SCORE (0x25) and QSA_SELECT (0x26), at kind revision 1, for the sparse-attention layers of Qwen4.
  A layer keeps its index cache `cache_idx_k_l<n>` (E = 256: the raw key | the pooled key) as two device planes of
  E = 128: RAW (V layout) and MEM (K layout, with the pooled key at all four member cells of its pool). QSA_SCORE stores
  the raw keys of the new tokens, pools the new blocks of four cells (the mean of the four dequantized raw keys, RMS norm,
  NEOX rotation, quantization), stores the pooled key at the four member cells, and scores each query row against MEM
  (the sum over the heads of max(q.k, 0) times the head weight, with the maximum of every 16-cell group). QSA_SELECT keeps
  every visible pool when there are at most K of them and else the K best by score, ties to the smaller pool, and writes
  the f32 mask FLASH_ATTN reads (+0 at the kept pools and the tail cells, -inf elsewhere). A NaN score is never kept. A
  row of pools that are consecutive cells (a single sequence) takes a linear path; any other layout takes the pool lists.
  The two kinds have planners (`plan_qsa.hpp`), references (`qsa_ref.cpp`, also in `opl_exec`), encoders (`tsr_k_qsa_score`,
  `tsr_k_qsa_select`), hazard ranges, and a descriptor producer for the host (`tsr_qsa_build`: the pool descriptor and the
  FLASH_ATTN mask summary from llama.cpp's pool inputs). The index cache converts per half in `tsr-kvbuf` (the raw half is
  byte-identical to the CPU's, the pooled half is not at the non-representative cells of a pool, AT-23). With
  `FLAG_POOL_ONLY` or `FLAG_SKIP_SCORE` QSA_SCORE does not read its descriptor and the preload entry is the header. SW §7.2, §7.5,
  SW-124 to SW-126. The profile report, the trace tool and the version check know the two kinds.
- The ggml backend runs Qwen4's three chains as one record each: the mixer at the `DSV4_HC_PRE` node, the combine at the
  `DSV4_HC_POST` node, and the gate chain at its last MUL, at any token count. `DSV4_HC_PRE` alone is a PRE_ONLY record, and
  `DSV4_HC_POST` with given weights a POST record. The nodes of the gate chain that no record of their own runs (SUM_ROWS, ABS, SGN,
  CLAMP, SQRT and the rest) are accepted by their producers, only when the product is that of the two grouped norms of `build_ple`, and
  run only as part of the group. For more than one token (a prefill ubatch, the verification of a draft, several sequences) the product
  rows of the mixer are not whole lines apart, so the mixer writes the inject words as one line per token into a device area of the
  backend's, the combine reads them there, and the crop of the last layer is a `GET_ROWS` record that picks its rows from the lines. The
  SILU of the lo view, the SIGMOID of the inject source and the `DSV4_HC_POST` of their weights are accepted by their producers when
  HC_MIX and HC_POST are both in the image. The logits of a Qwen4 prefill ubatch, of a verification and of several sequences move
  from those of the earlier lowering (the combine's two roundings of HC_POST, the device's SILU and SIGMOID, as at decode): on the tiny
  models 10 to 30 of 75 rows of three of the four, a mean KL against the CPU that is no larger; the models of the README do not move. SW-127.
- `SCALE` and `UNARY` take rows of joined leading dimensions: the `[1, H_v, T]` beta view of a Gated DeltaNet layer's merged beta and alpha
  product and its `[d, H_v, T]` z view of the merged projection run on the device at more than one token (they ran on the CPU, one split each).
  A prefill ubatch of the tiny Qwen4 models is one Tesseract split and one more for each sparse-attention layer whose indexer the CPU runs
  (it was 25 splits and 28 launches for a ubatch of 16 tokens). `m7_tests.py graph --max-prefill-splits` checks it. SW-127.
- The ggml backend runs the indexer of a sparse-attention layer on the device (SW §7.13). A ubatch of at most T_MAX tokens is two
  records: QSA_SCORE at the `LIGHTNING_INDEXER` node, QSA_SELECT at the `TOP_K_MASK` node, and the `FLASH_ATTN` of the layer reads
  the mask summary of the layer's descriptor. A longer ubatch is QSA_SCORE records for the stores and the pooling (the stores in records of at most 2,000
  tokens, the pooling in the last), and the CPU runs the score and the selection on pooled keys that the host gathers from the cache after the
  launch. The backend makes the descriptor and
  the mask summary of each ubatch from llama.cpp's inputs before the launch, into one device area that the layers share (with copies of the
  inputs the records read and of the raw keys, whose memory ggml-alloc may reuse before the records run), and stops with
  the cause when it cannot take a ubatch. With `TSR_KINDS=all,-QSA_SCORE` the cache stays in host memory and the CPU runs the indexer.
  A Qwen4 decode token is one launch on the tiny models (it was 7 with the indexer and the PLE gate on the CPU). SW-124 to SW-126.
- Patch `third_party/patches/0004-qwen4-kpool-input-names.patch` names the inputs of the k-pool indexer. The backend finds the
  positions of the pooled key's rotation by the name. No value that llama.cpp computes changes. SW-126.
- Patch `third_party/patches/0003-qwen4-host-indexer.patch`. The indexer cache of a k-pool model stays in host memory unless
  the layer's device can scatter the pooled keys into the second half of a cache row (the backend says yes when QSA_SCORE and
  QSA_SELECT are enabled and the worst shapes of the context plan), and llama.cpp keeps the fused top-k mask on the CPU when
  the device has no kernel for it, so a context of more sequences than T_MAX keeps its fused flag. The cache also stays in host memory while
  llama.cpp's attention rotation is on (the default with a quantized cache): its Hadamard products run on the CPU, between the pooled store and
  the top-k mask in graph order, so no backend can take the indexer as one group. `LLAMA_ATTN_ROT_DISABLE=1` turns the rotation off. SW-121.
- The backend lowers `REPEAT` of `[n, 1, T]` to `[n, hc, T]` (n a multiple of 16, hc from 2 to 16) as hc `CPY` records,
  one per stream. The hyper-connection layers of Qwen4 use it for the combine of the residual streams and for the
  first residual. The `REPEAT` of a per-expert scale in a MoE layer is the other shape and is unchanged. SW-118.
- The backend lowers `FLASH_ATTN_EXT` with `n_kv_max` set, which it ignores (the hint bounds the finite entries of a
  mask row, and the record attends over the whole mask), and accepts a mask that is a `RESHAPE` of an F16 tensor
  (Qwen4's sparse attention). The scheduler gives the device a copy of the view, which carries its name, so the mask
  summary is made as for any other mask. SW-119 and AT-24.
- The PLE convolution of Qwen4 (4 taps at a dilation of 3 over a history of 9 columns: `CONCAT`, `IM2COL`, `MUL_MAT`
  with `ple_conv1d` of `[4, 1, C]`, `PERMUTE`, `CONT`, `SILU` and the store of the history) runs as one `SSM_CONV` record
  of d_conv 10 whose taps are the weight's at columns 0, 3, 6 and 9 and zero elsewhere. The weight (F32 or BF16) is
  stored as the kernel's tap rows and read back as it was written. When the result's tensor lies over the window that
  the record reads, which ggml-alloc has already freed, the record writes into the device scratch and a `CPY` moves
  the rows. `TSR_PLE_CONV_HOP=1` takes that form always. SW-120.
- The tiny Qwen4 models run on the simulator in full mode (ctests `ggml_tesseract_graph_qwen4_tiny`, `_wide` and
  `_q4km`, and `_2pool`, eight layers with two k-pool layers in one graph): a decode token is one launch. Tesseract Pivot costs the score of
  the indexer as an attention unit and its selection as a BLOCK unit (PV-19). The projections of the layer come in front of the indexer in
  llama.cpp's graph and stay there, so no matrix product streams under the selection (PV-20).

### Changed

- A float weight of two dimensions with fewer than 16 rows stays raw in device memory instead of becoming a Q8_0
  matrix. The grouped-norm gammas of Qwen4 (`[n_embd, 4]`) are such weights: the `MUL` by them runs on the device and
  reads them as written. No weight of the other supported models has this shape. SW-117.
- The `SSM_CONV` record takes d_conv up to 10 (it was 8), and the planner bounds the token count by the record's own
  d_conv. The taps detection, the loader's probe, the conv window and the replay window accept d_conv 9 and 10 too. The
  state `CPY` of a conv group is accepted only when its `CONCAT` is the window of a group the device runs (a recurrent
  cache, d_conv and C in range) and not before. SW-120.
- `FILL` also takes an F16 tensor of zeros (the keep value of the top-k mask), as words of zeros.
- The firmware image has five more kinds. The logits of the other tiny models are bit-identical, and their simulated cycle counts move by
  -0.09 % to +0.01 % (the image's code and tables, not the records).
- A decode graph whose build converted a weight lazily (a 1-D float weight read as a matrix of one row, the shared-expert gate of
  Qwen4) is kept in the plan cache and runs again from it while the conversion is current and its source buffer is unwritten. It was
  rebuilt for every launch. A conversion whose source is in a compute buffer (a tensor that a list of the graph may produce) still is. The plan cache hook `ggml_backend_tesseract_plan_counters` reports hits, builds and builds not kept.
  SW-128.
- The matchers of the fusion pass and of the indexer region answer their queries about the graph from one index while a
  `tsr_graph_scope` lives, not by scanning the graph for every match; the results are the same. Tesseract Pivot's analysis of a
  graph that gets a remembered order builds only what the check needs, and its key, analysis and validator use flat tables, so
  that the time of such a graph is linear in its nodes. SW-129, PV-21.

### Known limits

- Qwen4: a ubatch that the descriptor cannot express (a row of the pool mask that is not one run, a
  tail cell after a missing one, an image position in an IMROPE model) stops the backend; run with `TSR_KINDS=all,-QSA_SCORE` then. The score and the selection of a ubatch of more than T_MAX tokens run on the CPU.
- Qwen4 35B-A3B in Q8_0 needs more device memory than a card of 32 GiB; see the simulator check in
  docs/performance.md. Multi-token prediction of Qwen4 is not checked.

## [1.8.0] - 2026-12-11

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 24 kinds (kind table signature 0xb995), one more
than in 1.7.0; every other kind revision is unchanged. It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0
([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- The op list kind FILL (0x22), at kind revision 1. It stores one f32 word (raw bits: no rounding, no NaN
  canonicalization) into every element of `rows` rows of `n` values and reads nothing, so a cell that holds NaN or
  garbage ends as the value. The kind has no fast path: one `SOP.MOVI`, one `VOP.SETC` over a block of the scratch ring
  and one store per tile. Its words are `dst`, `dst stride`, `n`, `rows` and `value`. `tsr_k_fill` in `tsr-kinds`
  encodes it without ggml, and `opl_exec` and `elem_ref` have its reference. SW §7.2, §7.5 and SW-109.
- The ggml backend runs `GGML_OP_FILL` of a contiguous F32 tensor in a Tesseract buffer (a one-cell view of a
  recurrent-state cache, or a tensor of its own) as FILL records. llama.cpp clears the state cell of a new sequence of a
  Gated DeltaNet model with it. A destination that is F16, or a view that does not start and end on a 64-byte line, is
  refused. A tensor of its own then runs on the CPU. A view of a cache in a Tesseract buffer cannot move, so the
  llama.cpp scheduler stops with an error; the recurrent caches of the supported models are F32 with whole-line cells,
  so this does not happen with them.
- The ggml backend lowers the per-expert scale of a `MUL_MAT_ID`, which llama.cpp passes as the operand src[3]
  (`ggml_mul_mat_id_ext`; Gemma 4 26B-A4B `ffn_down_exps.scale`), into the SCALE word of the existing record. Only an
  F32 vector of `n_expert` is lowered. The scale chain of the earlier llama.cpp (`REPEAT`, `GET_ROWS`, `MUL`) is
  still matched for synthetic graphs. SW-110.
- Patch `third_party/patches/0002-gemma4-prune-inputs.patch`. The pruned rows of Gemma 4 E2B and E4B reach the device
  as named masks and a graph input for the pruned positions, so a decode token is one launch again. No value that
  llama.cpp computes changes. SW-111.
- Multi-token prediction on the hybrid models with llama.cpp's replay rollback (`rs_replay`: Qwen3.5 and Qwen3.8).
  The `GATED_DELTA_NET` node with the pending tokens of a cell as operands is two records of the existing kind, one
  over the pending tokens and one over the new tokens. The plan depends on the number of pending tokens, so the plan
  cache holds one plan per value. The replay conv window runs as `GET_ROWS`, `CPY` and `SSM_CONV` records, with the
  `CONT` of the window as a `CPY`. A `CONCAT` along dim 1 of one slice is two `CPY` records. A `CPY` of views with
  dense rows (the pending rows of a layer, a conv window of several sequences) lowers when the earlier rules refuse
  it. The result bits equal plain decoding on the same device. SW-112 to SW-114.
- Snapshot slots of the replay. A layer on its cell with `keep` runs its new tokens as records of one token, each
  writing its state into an area of the backend, and the next step takes the state after the pending tokens from
  there instead of replaying them. The backend decides before each launch whether the slots are valid, and the
  decision is part of the plan key. The result bits are the same as without the slots. `TSR_GDN_SNAP=0` turns the
  slots off. When the device has no room for the area (or a larger window would be no larger than the one in use), the
  backend turns the slots off for the device, prints one warning that names the size and runs the replay without
  them. The area must fit in one window of at most 512 MiB: Qwen3.8 27B with its MTP head runs without slots from a
  draft length of 3 on (4 pending tokens of 144 MiB each). SW-115.
- `TSR_STATS` prints the replay records that ran, the tokens they replayed and the layer steps that took a slot.
  New tests: `test-tsr-fill-cell`, `ggml_tesseract_gdn_replay_cpu` (the CPU meaning of the replay node),
  `ggml_tesseract_moe_scale_placement`, `ggml_tesseract_server_tiny_kvu`, the suites `gdn_replay*` of
  `test_fw_gdn_rv`, and unit tests of every refusal below. `test-tsr-mtp` adds a state reload, a new sequence on a
  used cell, two sequences, a sequence copy and a joint ubatch of two sequences.

### Changed

- The ITCM budget of the production firmware image is 120 KiB instead of 96 KiB (SW-116, amends SW-75). `tsr-elf`
  takes it as its default; the ITCM is 128 KiB.
- llama.cpp moves from b11810 to b13085 (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`, ggml 1.2.0). Patch 0001 is
  rebased, and the backend sets the members that ggml appended to the buffer interface and the device caps.
  `docs/llama-pin.md` lists the facts of the new pin.
- The backend refuses the operand forms of b13085 that its records do not carry, so those nodes run on the CPU:
  `MUL_MAT` with a scale operand or a Hadamard hint, `MUL_MAT` and `MUL_MAT_ID` with a src1 precision above Q8,
  `MUL_MAT_ID` with a scale for x or a weight scale that is not an F32 vector of `n_expert`, `FLASH_ATTN_EXT` with
  K/V rows or a bias, and the weight types that need a scale (NVFP4, F8_E4M3). With a unified KV cache llama.cpp
  probes the K/V rows form, finds it unsupported and attends with a dense mask.
- A `GATED_DELTA_NET` sits on its cache cell with the graph of b13085, which reads the state from a view of the cells.
  The matcher of the gathered state stays for the deprecated `ggml_gated_delta_net(…, K)` and synthetic graphs.
  SW-82.
- Tesseract Pivot hoists a BLOCK unit marked `movable` for itself. The adapter marks the gathers of the pending rows of
  a replay layer, so the replay can run while a matrix product streams, and costs that unit by the form the device
  takes in the steady state. A FILL of a view of a cache counts as state plumbing, as the in-place SCALE did. The memo
  key includes the snapshot slots. PV-17 and PV-18.
- `tsr-mtp` runs K = 1 unless `--mtp-k-list` or `--spec-draft-n-max` (or `LLAMA_ARG_SPEC_DRAFT_N_MAX`) gives another
  length (llama.cpp's own default is 3), and prints the K it runs.
- The build turns off the download of llama.cpp's prebuilt web UI at configure time (`LLAMA_USE_PREBUILT_UI`).

### Known limits

- A `MUL_MAT_ID` with an id of -1 in `ids` (the form of llama.cpp's `moe_cache`) is not lowered. A `MUL_MAT_ID` whose x
  lives in host memory (a very large token count, the test case of 65536 tokens) is not staged and aborts in
  `graph_compute`. The ctest `ggml_tesseract_backend_ops_mul_mat_id` leaves these cases out.
- The replay conv window of Qwen4 runs on the CPU, and no Qwen4 model is checked.
- A ubatch of two sequences with pending tokens runs the conv window, the `SSM_CONV` and the recurrence on the CPU.
  ggml-cpu sums the taps of the `SSM_CONV` with fused multiply-adds, so a conv output can differ from the device's in
  its last bit, and the rows of that ubatch are checked against plain decoding by cosine, not bit for bit.

## [1.7.0] - 2026-11-25

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 23 kinds (kind table signature 0x249c).
It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)). The changes are in
the PyTorch backend (`sw/torch`) and its runtime (`sw/rt`). The firmware, the kinds, the ggml backend, the transport
and the simulator are those of Basis 1.6.0 apart from the version number, so on the llama.cpp path no result bit and
no cycle count changes.

### Added

- Cached attention in full mode of the PyTorch backend. With a Hugging Face static KV cache
  (`model.forward = tt.compile(model.forward)`, `model.generate(..., cache_implementation="static")`) the attention
  of a generation step runs on the device over K and V rows that the device keeps in q8_0 KV planes across calls. For a
  Qwen2.5 decoder the prefill is one region call, and every decode step is one region call and one launch. The host
  cache tensors stay the complete float32 cache, the device holds a shadow of them, and every call that the device does
  not take runs on the CPU and is exact. The option `kv_cache` (`tt.compile(..., kv_cache=False)`,
  `TSR_TORCH_KV_CACHE=0|1`, default on) switches it off. A cached step gives the bits of the stateless run of the whole
  sequence. `docs/torch-backend.md` §1, §3.5 and §3.10.
- KV objects and KV slots in `tsr_rt` and the extension: `kv_create`, `kv_free`, `kv_info_of`, `kv_store` and `kv_read`;
  `graph_desc::kv_slots`, the `kv` field of an `attn` op, `cols` of a mask value, and `graph_state` (the KV handles and
  `pos0`) for `graph_run` and `graph_run_ref`. A graph whose attention ops all have a slot runs a prefill of more than
  680 rows in chunks, and `graph_info` of such a graph answers with the plan the first chunk starts with. The counters
  `kv_creates`, `kv_stores` and `kv_store_rows`. In Python: `Device.kv_create`, `kv_free`, `kv_info`, `kv_store`,
  `kv_read`, `graph_run(h, inputs, kv=None, pos0=0)` and `graph_run_ref(...)`.
- The counters `h2d_writes` and `d2h_reads` of `tsr_rt` (host to device and device to host transfers: calls of the
  transport with a size above 0), `rt_h2d_writes` and `rt_d2h_reads` in `tt.counters()`.
- `tt.kv_caches()` lists the device shadows of KV caches and the pool of free planes. The package counters `kv_caches`,
  `kv_pool_hits`, `kv_resync_rows` and `kv_region_calls`.
- `sw/torch/tools/hf_check.py --generate` checks `generate` with a static cache: the region and launch counts, the
  reference executor with the cache checks of `TSR_TORCH_VERIFY`, a second generation, the logits against the stateless
  forward and against eager float32.
- `sw/torch/examples/hf_generate.py` generates text with a static cache through a compiled forward and times it. It
  prints the time to the first new token, the decode rate and the counters of every generation (region calls, launches,
  calls that fell back to the CPU, transfers, device cycles). `--kv-cache off` runs the same generation without cached
  attention, and `--eager` runs it in eager PyTorch on the host CPU. The opt-in `test_hf.py` runs the example.

### Changed

- A graph run moves its data in fewer transfers. The inputs are written in address order and writes whose byte ranges
  touch go out as one transfer; out values whose byte ranges touch are read in one transfer. A graph with KV slots
  places its out values as one block, unless that plan does not fit the IO region, so a decode step with cached
  attention reads its results in one transfer. The results are the same bits. The plan of a graph with KV slots uses
  more of the IO region and can have more JOIN records. `docs/torch-backend.md` §3.3.
- A region call of the PyTorch backend decides the cache hit of a weight or constant itself, without a call of the
  cache per entry. The rules of `docs/torch-backend.md` §3.6 and the counter `cache_hits` are the same.
- Full mode lowers a `slice` with step 1 that keeps the shape as an identity, so the head of a one-row forward with
  `logits_to_keep=1` joins the last region: fewer launches, the same bits.

## [1.6.0] - 2026-11-18

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 23 kinds (kind table signature 0x249c).
It runs on Tesseract Core 1.2.1, 1.2.0, 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)). The firmware, the
kinds and the host libraries are those of Basis 1.5.0 apart from the version number, so no result bit and no cycle
count changes.

### Added

- `quickstart.sh` builds the stack, runs `tsr-selftest --device sim`, downloads Qwen2.5 0.5B Instruct Q8_0, runs it on
  the simulator and writes the profile report of one decode token. `./quickstart.sh chat` ends in a chat on the simulator.
- `sw/tools/prof/prof_report.py report --sim DIR --out OUT` reports a run of the simulator alone. `--card` is no longer
  required. The page, the Perfetto file and `summary.json` say "Simulator", have no card comparison and no host-time
  utilization factors (H, E, U). A run with `--card` gives the same output as before.

## [1.5.0] - 2026-11-17

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 23 kinds (kind table signature 0x249c).
It runs on Tesseract Core 1.2.0, 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- The simulator models `CAPS` bit 17 `QACT_PIPE` (QACT computes the A32 block scales in a pipeline, `docs/rtl-core.md`
  §8.1): an A32 op of T tokens of b = K / 32 blocks takes `T * (2 * b + 2 * ceil(b / 16)) + 53` cycles instead of
  `16 * T * b + 44`. A256 does not depend on the bit. The bit is not in `tsr_sim_caps_implemented()`, so a configuration that
  takes every implemented capability keeps the divider timing. Results do not change.
- `TSR_SIM_QACT_PIPE=0|1` sets or clears `CAPS` bit 17 of the `sim` transport, after `TSR_SIM_CARD`. `TSR_SIM_CARD=k4qpipe` is
  `k4dual` with the bit: with `TSR_SIM_GDN=1` it is the configuration of the image `tsr_u200_k4`. `k4full` and `k4dual` do
  not set it, and `TSR_SIM_VU=0` keeps it as it keeps bit 16.
- `tsr_versions_str` prints `QACT_PIPE` among the `CAPS` names (`Tesseract Core 1.0 (VU ATT GDN MVM_DUAL QACT_PIPE)` for
  the image of `tsr_u200_k4`), and so do `tsr-selftest` and the llama.cpp device list.
- Tesseract Pivot reads `CAPS` bit 17 into `tsr_pivot_dev.qact_pipe`. With it the QACT cost of a Q8_0 weight MUL_MAT is
  `2 * (K / 32) + 2 * ceil(K / 512) + 53`, without it `16 * (K / 32) + 44`; Q4_K is `17 * (K / 256) + 72` either way. The
  device is part of the key of the memo, so a device with another QACT model does not share an order.
- Tests: the cycle model with and without the bit (`sim_mvm`), the cost table and the `CAPS` mapping of Pivot, the `CAPS`
  names and the `TSR_SIM_CARD` and `TSR_SIM_QACT_PIPE` settings in `tsr-selftest` with `TSR_SIM_VU=0`, and trace replay of
  traces captured with and without the bit.

### Changed

- Matching a launch trace to a device ignores `CAPS` bit 17 as it ignores bit 16, since both change timing only
  (`tsr-trace-replay --device`, `tsr-selftest --traces`).
- `sw/tools/prof/capture_sim.sh` runs the simulator as the image of `tsr_u200_k4` by default: `TSR_SIM_CARD=k4qpipe`
  (was `k4dual`). `sw/tools/prof/make_report.sh` warns when the card run and the simulator run differ in `CAPS` bit 16 or 17.
  The text of `sw/tools/trw_vs_sim.py` names `k4qpipe`.

## [1.4.0] - 2026-11-14

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 23 kinds (kind table signature 0x249c).
It runs on Tesseract Core 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- Full mode of the PyTorch backend (`sw/torch`). The aten graph that AOTAutograd gives the backend is partitioned into regions of ops that lower to op list kinds that exist: weight matmuls with a bias or a folded residual add (MUL_MAT), the RMSNorm chain, also Gemma's `1 + w` (RMS_NORM), `silu(g) * u` and the tanh `gelu(g) * u` (GLU), `silu`, tanh GELU, `sigmoid`, `tanh` and `exp` (UNARY), `add` and `mul` of two values or of a value and a one-row parameter, scalar multiply, divide, add and subtract (SCALE), the Hugging Face `rotate_half` RoPE with its cos and sin chain traced to `inv_freq` and the positions (ROPE), and scaled dot-product attention with grouped KV heads, causal or with a mask (SET_ROWS_KV and FLASH_ATTN). A region has at least two lowered ops, holds float32 values only and is convex. It runs as one op list, one launch (several lists when it has more than 4096 records), its intermediate values stay in device memory, and only its inputs and outputs cross to the host. The stateless forward of a Hugging Face Qwen2.5 decoder is one region and one launch. A region is polymorphic in the row count T: its op list is planned per T and cached (16 plans per graph). Its values cross as 2D float32 `[T, n]` rows, and the aten view, reshape and transpose nodes around it stay in the graph. Norm weights, biases and the RoPE `inv_freq` table are uploaded once (`ConstCache`); weights go through the weight cache, and a weight or constant changed in place is uploaded again and the device graph made again. What no pattern covers stays on the CPU and ends the region there: the embedding lookup, integer mask and position arithmetic, the cos and sin tables, LayerNorm, erf GELU, softmax, attention with batch above 1 or a head dimension outside {64, 128, 256, 512}, a mask that is not `[T, T]`, and what the per-op probe of the device refuses. `TSR_TORCH_VERIFY=1` compares every region output with the reference executor bit for bit, `TSR_TORCH_DEBUG=1` prints the regions, the CPU nodes beside them with the reason and the records of the first plan, `tt.regions()` lists the regions, and the counters `regions`, `region_calls`, `region_tokens`, `region_cpu_fallback_calls`, `consts_uploaded`, `const_reuploads`, `verified_regions`, `cached_consts` and the `rt_graph*` ones count them. A call that does not fit the device (T above `kv_size` or above 680 with an attention op, the IO region or a heap full, a mask value that is not 0, -inf or at most -1e9) and a program the device refuses at `graph_create` run the region's saved aten subgraph on the CPU, with one `RuntimeWarning` per region; every other error is raised. A float32 additive mask with a value at most -1e9 is turned into -inf; a row whose keys are all masked by finite values at most -1e9, and a mask with another non-zero value, run the region on the CPU with the warning. A program that the device refuses at `graph_create` runs the region's saved subgraph on the CPU for that key (one warning, `region_cpu_fallback_calls`, no second ask). A scalar or constant seen through a narrowing cast is not lowered. A region output has the strides of eager's node, a value and its views can leave a region together, outputs that share storage in eager share it after the rewrite, a graph can hold two or more regions, and a region call runs before any in-place update of the values it reads. A grouped KV expansion that is also returned or read by a CPU op keeps the attention in the region. The planner fails with "value N is read after its slot was released" when a value is released before its last reader. Inside a region the norms, activations, RoPE and attention have the device's numerics (device attention is the q8_0 path), so a region is not bit-identical to eager PyTorch: its oracle is the reference executor, and against eager the outputs are compared statistically. `hf_check.py --full-mode` checks a Hugging Face forward (one region, one launch, the reference executor, the KL against eager float32 and against eager with q8_0 attention). Not built: a device-resident KV cache with one launch per decode token, Tesseract Pivot for regions, the embedding as GET_ROWS, MoE layers, Gated DeltaNet and SSM_CONV, batch above 1 through attention. The tests are `test_lower.py` (no device) and `test_graph.py` and the full-mode case of `test_hf.py`. No firmware, RTL or simulator change (SW §13: SW-98 to SW-101).
- The option `attention` of the PyTorch backend: `options={"attention": "device" | "cpu"}`, `tt.compile(model, attention=...)` and the environment default `TSR_TORCH_ATTENTION`. The default `"device"` is the q8_0 attention of the llama.cpp path (Q, K and V quantized as q8_0), which adds to the difference from eager float32 that the Q8_0 weights make; models with large attention scores are the most sensitive. With `"cpu"` full mode does not lower `scaled_dot_product_attention`: it runs in float32 on the CPU and a region ends at each attention, so a model has several regions and launches. An unknown value of the option is a `ValueError`. The variable is read in full mode only: there an unknown value is a `ValueError`, and matmul mode ignores it. `tt.ATTENTIONS` and `tt.resolve_attention` are exported.
- `hf_check.py --full-mode` takes `--attention device|cpu`, `--save-logits FILE.npy` and `--expect FILE.npy` (full-mode logits bit-identical to a saved run, to compare the simulator with the card). It reports KL(eager f32 || device), KL(eager with q8_0 attention || device) and KL(eager f32 || eager with q8_0 attention), each with mean, median, max and top-1. With `--attention cpu` the checks "one region" and "one launch" become "every region ran on the device".
- `sw/torch/tools/fuzz_full.py` and `fuzz_gen.py`, a differential fuzzer of full mode against eager and matmul mode (`--gen random|elem`, `--replay SEED`), with the judge classes `nmse`, `crash_full`, `shape_dtype`, `outputs`, `nonfinite`, `lost_full_mode`, `sharing`, `strides`, `value` and `harness`, an unstable class per output (one ulp on the finite inputs moves that eager output, or its finite pattern; its values are not judged) and `eager_error`. Outputs of low energy pass on absolute error when eager float32 is no more accurate than that, against an eager float64 run; the summary line counts the cases with an unstable output and with an output judged by absolute error only. The generator also draws padding masks with a fully masked row, a grouped KV expansion that is also returned or read by a CPU op, a buffer or input changed in place and returned, and a contiguous head-major copy that is returned. The tests `test_fuzz.py` and the new cases of `test_graph.py` run it on fixed seeds; `test_encoders_agree` (`ggml_tesseract_units`) compares the argument words of the ggml lowerers with those of the `tsr-kinds` encoders for ADD, MUL, SCALE, RMS_NORM, GLU, UNARY, ROPE (recurrence form), CPY, SET_ROWS_KV and FLASH_ATTN.
- The graph API of `tsr_rt` (`tsr::rt::device`, `sw/rt`, bound in the extension as `_tesseract_rt.Device`): `const_upload` and `const_free` (float32 rows in the AUX region), `graph_unsupported`, `graph_create`, `graph_free`, `graph_shape_of`, `graph_run`, `graph_run_ref` and `graph_info`. A graph is a straight-line program of `mul_mat`, `add`, `mul`, `scale`, `rms_norm`, `glu`, `unary`, `rope`, `attn` and `cpy` over float32 `[T, n]` values. The planner places the values in the IO region by liveness, the constants in AUX and the K and V planes of each attention op (zero-filled at `graph_create`) at the top of the WEIGHT heap, encodes the records with `tsr-kinds` into the ggml backend's `tsr_opl_builder` (hazards, JOINs, deferred `MUL_MAT_BEGIN` and `MUL_MAT_END`), and cuts a list at 4096 records. A T above `kv_size` or above 680 with an attention op, an IO region that is too small and a mask value other than 0 and -inf throw an error whose text contains "does not fit". The runtime counters are `graphs`, `graph_runs`, `graph_launches`, `graph_records`, `graph_plan_hits`, `graph_plan_misses` and `consts`. The ctests `rt_graph_sim`, `rt_graph_sim_tmax4`, `rt_graph_sim_tmax8` and `rt_graph_mock` (`test-tsr-rt-graph`) run `graph_run` against `graph_run_ref`, the per-kind references called with hand-written argument words and `linear_ref`, bit for bit (SW §9.4).
- The reference executor `tsr_opl_ref` (`sw/ctrl/ref/opl_ref.{hpp,cpp}`, a static library): it runs an op list blob on a host DRAM image, copies the preload entries first and then runs every record in order through the per-kind reference that the firmware tests compare against (`mulmat_ref`, `elem_ref`, `rmsnorm_ref`, `rope_ref`, `set_rows_kv_ref`, `flash_attn_ref`), and refuses a kind without a reference. It uses no simulator and no firmware. `graph_run_ref` uses it (SW-99).
- `sw/ggml-tesseract/tsr-kinds.{h,cpp}` and `tsr-rec.{h,cpp}`, in `tsr_lower` and without ggml. `tsr-rec` holds the record type and `tsr_encode` (preload entries, DRAM ranges, dependencies and JOINs), moved out of `tsr-build`. `tsr-kinds` has one encoder per kind (MUL_MAT, ADD, MUL, SCALE, RMS_NORM, GLU, UNARY, ROPE, SET_ROWS_KV, FLASH_ATTN, CPY) over handles, row counts and strides; it writes the argument words of the ggml backend's lowerers, validates the record with the firmware's checks and refuses a kind that the image lacks, with the reason. The ggml backend's behaviour does not change. The ctests `ggml_tesseract_kinds`, `_tmax4` and `_tmax8` (`test-tsr-kinds`) build lists with the encoders and compare them with the host executor and the per-kind references bit for bit (SW-102).

### Changed

- The default mode of the PyTorch backend is full mode, and `tt.compile(model, mode=)` names the backend's mode: `"full"` or `"matmul"`. `torch.compile(model, backend="tesseract", options={"mode": ..., "kv_size": ...})` and `TSR_TORCH_MODE` take the same names; an explicit `mode` wins over the variable, and an unknown mode is a `ValueError`. `mode="matmul"` gives the earlier behaviour, where only the weight matmuls run on the device, each as its own launch, bit for bit. In full mode a bias is the addend of the MUL_MAT record (matmul mode adds it on the CPU), a division by a scalar is a multiplication by `f32(1 / s)`, and the outputs of a model are not bit-identical to eager PyTorch (see Added). The test suites that check matmul mode and `examples/hf_compare.py` ask for it (`tests/conftest.py`, `mode="matmul"`). `kv_size` (default 4096) is the cells of the KV planes of each attention op in a region.
- The logit soft cap behind an output head stored in row blocks (Gemma: `SCALE`, `UNARY` tanh, `SCALE` over the logits of every token row) is lowered per block. The blocks are deferred (`MUL_MAT_BEGIN` and `MUL_MAT_END`, at most two BEGINs of the head open) and the cap of block p is three records (`SCALE`, `UNARY`, `SCALE`) over the slice of block p, placed after the END of block p, so that it runs on the DMA and VU units under the MVM of block p + 1 and only the cap of the last block runs with the MVM idle. The list is `MUL_MAT_BEGIN` 0, `MUL_MAT_BEGIN` 1, `MUL_MAT_END` 0, cap 0, `MUL_MAT_BEGIN` 2, ..., `MUL_MAT_END` P - 1, cap P - 1. It applies when the three chain nodes are free to move to the head, the builder may defer, one block is one T-tile of the firmware's plan, the chain lowers as three records without preload entries and no chain node shares bytes with the head's x; otherwise the head is P plain `MUL_MAT` records followed by the whole-row cap, as before. The fusion pass records the chain (`tsr_fusion::cap_first`, `cap_mid`, `cap_tail`) whether or not the image has the fused kind. The device output of a graph is the same, and there is no new kind and no firmware change. `TSR_MM_DEFER=0` and `TSR_HEAD_SPLIT=0` give the earlier lists. `TSR_DUMP_RE` dumps the head after its group has run, so with the chain in place on the head's result the head's dump holds the capped values. The test knob `TSR_TEST_CAP_FAULT` (1: slices one line off, 2: slices 16 elements short) is the negative control. The ctests `ggml_tesseract_headcap` (the logits byte for byte between the default lowering, `TSR_MM_DEFER=0`, `TSR_HEAD_SPLIT=0` and cut lists; the record order and the slice arguments), `ggml_tesseract_headcap_fault1`, `_fault2` and the cases of `ggml_tesseract_units` check it (SW §7.11).

### Fixed

- `hf_check.py`, `hf_compare.py` and `fuzz_full.py` load the extension from `TSR_TORCH_EXT_DIR` when it is set. They put `build/torch/python` first on `sys.path`, so with a simulator build in `build/torch` they did not use a card build and failed with "the xrt transport is not built in".

## [1.3.0] - 2026-11-13

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 23 kinds (kind table signature 0x249c).
It runs on Tesseract Core 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- The op list kinds MUL_MAT_BEGIN (0x20) and MUL_MAT_END (0x21), at kind revision 1. A MUL_MAT of one T-tile can be two records: BEGIN pushes the LD of x, the LD of the addend or old y, QACT and MVM and keeps its ring block, END pushes the ST of the y rows and releases the block, so the records between them run under the MVM. A BEGIN followed at once by its END pushes exactly the ops of a MUL_MAT record, and the kind revision and the pushes of MUL_MAT do not change. The executor keeps a table of the open BEGIN records of a launch (eight entries, 0.8 KiB of DTCM) and closes them by rules: an END closes its BEGIN, a ninth BEGIN closes the oldest, a refused ring allocation closes them all, and the end of the list closes the rest, so every list is legal. The op list has 23 kinds (kind table signature 0x249c).
- The ggml backend lowers a plain MUL_MAT of one T-tile (a fused bias or residual ADD included) as MUL_MAT_BEGIN and MUL_MAT_END when the booted image has both kinds and the next record leaves the result alone. The builder keeps the MUL_MAT pending until the next record is added, adds the END before the first record that reads or writes the result, before every cut of the list and at the end of the graph, and keeps at most eight BEGINs open. `tsr_opl_builder::add` takes an explicit predecessor, and `kind_ranges` knows the two kinds. The device output of a graph is the same. `TSR_MM_DEFER=0` lowers every MUL_MAT as one record. The `TSR_DEBUG` launch line ends with the MUL_MAT_BEGIN and MUL_MAT_END counts and `TSR_STATS` counts the two kinds per kind; the profile dump gives the BEGIN the reads, the weight bytes and the ideal MVM cycles of its MUL_MAT and the END its write bytes (SW §9.3).
- The profile dump (`TSR_DUMP_PLAN`) records the weight streams that the ideal MVM cycles are counted on. `meta.json` has `mvm_dual`, 1 when MVMs of T ≤ T_MAX / 2 ran on two weight streams. Each MVM record of a plan file has `mvm_passes`, the ideal cycles of its MVMs as pairs of a count and the cycles of one MVM. `summary.json` has `mvm_dual` and `t_max`, and the Summary tab of the profile report has the row "MVM ideal streams". A dump without these fields is read as one stream.
- Tesseract Pivot, the graph scheduler (`docs/design/07-graph-scheduler.md`, area PV): the ggml backend implements `graph_optimize`, which puts the nodes of a split in a better order before ggml-alloc runs. Independent matrix products move to where the MVM unit is idle (under the MoE router, the Gated DeltaNet recurrence, the glue between the Q, K and V products) and become MUL_MAT_BEGIN / MUL_MAT_END pairs with other records between them. The core (`sw/ggml-tesseract/tsr-pivot.{h,cpp}`, in `tsr_lower`, no ggml) takes units with predecessors, runs a coarse model of the control core, the glue pipeline, the QACT unit and the MVM unit (`tsr_pivot_eval`) and a deterministic search that hoists a unit with its ancestors to an earlier position (a window of 64 units, at most 8 units a move, a threshold of 256 cycles, candidates scored on the span and 32 units after it and the best one confirmed on the whole graph, passes until none moves). The adapter (`tsr-pivot-graph.{h,cpp}`) builds the units from the nodes, keeps together every group that the builder fuses or lowers without a hazard check (the builder and the adapter share the structural conditions: `tsr_fuse_pair_shape`, `tsr_moe_route_match`, `tsr_moe_scale_match`, `tsr_conv_group_shape`, `tsr_gdn_state_shape` in `tsr-build.h`), keeps the order of the nodes that reach one written buffer (the KV cache planes, the recurrent state caches, in-place ops), takes its costs from the shapes of the graph and the device and never from the number of tokens, so that every ubatch size gets the same permutation as the reserve graph (ggml-alloc replays the reserve graph's allocation by node index). The backend also remembers the node order of the first graph of each structure (a structure key over the ops, the links, the use counts and the weight shapes, kept per backend instance) and gives it to every later graph of that structure after a check; a graph that does not accept it stops the backend with a message that names `TSR_PIVOT=0`. The adapter checks the new order node by node: a permutation, producers first, the order constraints, the fused groups contiguous. A new order that fails is not used. A split whose first node is a MUL_MAT_ID keeps it first, because llama.cpp's expert-copy callback reads the first node of a split. `TSR_PIVOT=0` turns the pass off, and it does nothing when the image lacks MUL_MAT_BEGIN or MUL_MAT_END or `TSR_MM_DEFER` is 0. `TSR_DEBUG` logs the moves, the modeled cycles, the structure key and whether an order came from the memo. The outputs of a graph do not change. The ctests `ggml_tesseract_pivot` (the core), `ggml_tesseract_pivot_graph` (the adapter on Gemma 4 and Qwen3.8 layers) and `ggml_tesseract_pivot_*` (the tiny models with and without the pass, bit-identical for the prompt, decode and verification windows, and the records of the decode launch) check it. `gen_tiny_models.py` writes `gemma4-tiny-moe-q8_0.gguf`, the Gemma 4 layer with a dense FFN beside 16 experts.

### Changed

- A MUL_MAT_ID record of a batch (T > 1: a prompt, a verification batch of speculative decoding) reads each expert once per tile of the (token, slot) pairs that use it, up to T_MAX rows per tile, and not once per pair. The pairs are grouped while the ids are read, and a decode token (T = 1) is unchanged. The outputs do not change, and the kind revision of MUL_MAT_ID stays 1. The profile dump marks such a record `grouped`: its ideal MVM cycles and weight bytes are the lower bound of the grouping, and it has no `mvm_passes`.
- A GATED_DELTA_NET record on the fused path (a device with the GDN op, S_v of 64 or more) runs a token block pipeline: the operands of a group of heads load together once per (sequence, token), a head is two `SOP.LDS` and one GDN op, and the units pace the loop and not the control core. A decode token has one group of all the heads; a batch (T > 1) runs the tokens of a group of heads one after the other with the state tiles of the group resident in the SPM, so the operands of a token load once per group and not once per head. The planner's plan for such a record depends on the device's `CAPS` (bit 8) and its ring block is larger. The outputs do not change, and the kind revision of GATED_DELTA_NET stays 2.
- `sw/tools/prof/capture_sim.sh` runs the simulator as the release image by default: `TSR_SIM_CARD=k4dual` (was `k4full`, one weight stream) and `TSR_SIM_GDN=1` (the fused GDN op, which a card configuration left off). The cycles of a capture differ from those of one made with the old default: MVMs of T ≤ T_MAX / 2 take fewer, and a Gated DeltaNet model runs the op stream of the card. `SIM_CARD=` (empty) still gives the plain simulator, and `TSR_SIM_GDN=0` the composed GDN path.

### Fixed

- `tsr-top` shows the generation rate of a speculative decoding run. The publisher counted a verification batch of K + 1 tokens as prompt tokens, and the passes of the draft context in either count, so `TOK/S` showed `pp n` and no decode rate. `tok_decode` now counts the tokens the main context generates (per verification batch one token plus the drafts the previous batch accepted, from the `inp_pos` and `out_ids` inputs of the pass), `tok_prefill` its prompt tokens, and a pass of the draft context (less than 0.9 of the largest weight volume of a pass) counts in `passes` only. Plain single-sequence decoding counts as before; a decode batch of several sequences counts one token per row, and the drafts accepted by the last verification batch of a generation are not counted. The ctest `tools_top_spec` checks it.
- The profile report (`sw/tools/prof`, `TSR_DUMP_PLAN`) compares an MVM with the ideal of the weight streams it ran on. It counted one weight beat per cycle and cluster, so a decode profile of a core with the dual weight stream (`CAPS` bit 16) showed an MVM efficiency above 100 % and a negative fill term F. `sw/ggml-tesseract/tsr-prof.cpp` takes two streams for an MVM of T ≤ T_MAX / 2 when `CAPS` bit 16 is set and `TSR_MVM_DUAL` is not 0, and one stream otherwise. The report takes the bytes of an op from the weight bytes of its record, and the stream rate ceiling (E at clock) from the weight bytes over the ideal cycles. The ideal is the limit of the streams, not of the memory. On a card with two streams the DDR gives less than the streams ask for, so an MVM stays below 100 % efficiency, F holds the time the DDR cannot follow, and E is above 100 % (`docs/prof-dbg.md` §3 and §3.1). The ctest `tools_prof_report_*` check the ideal against the simulated run time of every MVM op, with the dual weight stream on and off.

## [1.2.0] - 2026-11-12

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 21 kinds (kind table signature 0x2381).
It runs on Tesseract Core 1.1.0 and 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)). Core 1.1.0 needs this release or a later one.

### Added

- `TSR_MVM_DUAL` (default 1) controls the dual weight stream of a core with `CAPS` bit 16 `MVM_DUAL`, the feature of Tesseract Core 1.1.0. `TSR_MVM_DUAL=0` turns it off: the xrt transport writes `ADAPTER_CTRL` bit 1 `DUAL_DIS` at bind (`sw/transport/tsr_kdev.cpp`), and the `sim` transport runs its cycle model with one stream. Output bits do not change, only timing.
- The xrt transport accepts the kernel arguments `chb<c>` (offset 0x100 + 8c), the read-only port of the second weight stream of channel c. It checks that a kernel has one for every channel or none, and that each uses the memory bank of `ch<c>` (`chb_by_slot` in `sw/transport/tsr_transport_xrt.cpp`). A Basis before 1.2.0 refuses a kernel that has them.
- The simulator models `CAPS` bit 16: with the run-time enable on, a weight MVM with T ≤ T_MAX / 2 reads two weight streams per channel (`docs/rtl-mvm.md` §15.7). `TSR_SIM_CARD=k4dual` is the card image (`k4full`) with the feature, `TSR_SIM_MVM_DUAL` sets (1) or clears (0) the bit, and `TSR_SIM_MEM_RATE` bounds the memory rate in weight beats per cycle and channel. The `sim` transport has the bit only with `TSR_SIM_CARD=k4dual` or `TSR_SIM_MVM_DUAL=1`, and `TSR_SIM_VU=0` keeps it. Results do not change.
- `tsr_versions_str` prints `MVM_DUAL` among the `CAPS` names (`Tesseract Core 1.0 (VU ATT GDN MVM_DUAL)` for the release image), and so do `tsr-selftest` and the llama.cpp device list. The generated headers have `CAPS_MVM_DUAL` and `ADAPTER_CTRL_DUAL_DIS` (`sw/ctrl/include/tsr/mmio.hpp`).
- `tsr_bw --cu NAME[,NAME]` drives one named compute unit of a bandwidth image that has several (`hw/u200/bw/bw2x200.cfg`), or two at once. Two units read the same banks at the same time, in read mode only, and the tool reports per bank the read rate of each unit and their sum (`sw/tools/tsr_bw.cpp`).
- `tsr-top` shows the `MEM BW` meter, the read rate of all DDR channels as a share of what the DRAM gives, and a second line in the time series box for the device memory in use. The three meters share one row from 96 columns and take two rows on a narrower terminal.

### Changed

- `tsr-top` takes the stream limit of its DDR panel and of `--json` (`rates.ddr.stream_limit_gbs`, `pct_stream`) as two beats of 64 B per core cycle and channel on a core with `CAPS` bit 16, the dual weight stream. The new key `rates.ddr.streams` gives the number of weight streams of a cluster. Counted with one beat, the read rate of such a core came out above 100 % of the limit.
- Matching a launch trace to a device ignores `CAPS.MVM_DUAL`, since the bit changes timing only: traces made on a core without the bit replay on a core with it and the reverse (`tsr-trace-replay --device`, `tsr-selftest --traces`).
- The profile report page (`sw/tools/prof`) is a profiler window: toolbar, launch tree, timeline with a row per unit, and a bottom pane with Summary, Records, Graph and Details tabs. `capture_card.sh` defaults to `build/u200/k4/tsr_u200_k4.xclbin`, the image that `hw/u200/build_xclbin.sh k4` writes, and no longer replays the first-ATTPV trace unless `WARM=1`.

### Fixed

- `tsr-mtp` runs targets without recurrent layers (Gemma 4): it asks for rollback snapshots only when the target is recurrent or hybrid.
- `tsr_mon_read` tries for 200 ms and gives the CPU away while the writer stays stopped inside an update. It made 100,000 tries without a pause and returned -3 when none found the page consistent. The ctest `transport_mon`, whose writer never pauses, failed now and then for that reason. The test now counts a give-up (-3) apart from a torn page and ends on a number of consistent reads.
- The capacity probe of the xrt transport and the capacity check of `tsr-selftest` no longer fail on a block that cannot be read. The shell's DDR4 controllers use ECC, and a block that was not written since the xclbin was loaded can hold no valid ECC word: its read fails until it is written. The probe read both blocks of a pair before it wrote them, so the open stopped with `capacity probe ... cannot read the buffer`, and the failed read moved the transport to `staged` DMA. The new `kdev::mem_try_read` reads bytes that may never have been written. A block it cannot read is taken as never written: the test writes it, it holds zeros afterward, and one line on stderr names it. The DMA mode stays as it was.
- The ctest `tools_top_identity` reads PERF after every launch (`TSR_MON_PERF_MS=0`). With the default interval of 100 ms it failed on a quiet host: the run of the tiny model ended before the first read after the attach was due, and the record it left held no PERF counts.

## [1.1.0] - 2026-11-10

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 21 kinds (kind table signature 0x2381).
It runs on Tesseract Core 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- Transport hooks for a channel buffer that is larger than the memory behind it: `kdev::buf_bytes` and `kdev::detect_capacity`. Their defaults keep `ch_bytes`, so the simulated kinds do not change. The xrt kind measures the capacity at open (`detect_ch_capacity`). `tsr_mon_cap_read` and `tsr_mon_cap_write` record it per card in `tsr-cap-<bdf>`, so an attach open and `tsr-top` use what an owner open measured.
- `tsr-selftest` checks the channel capacity: distinct patterns at 0 and at P for every power of two P below the buffer, and the transport's channel size must equal the capacity found. Its memory checks wrote and read back at the same address and could not see a wrap.

### Changed

- The nominal core clock of the transport and the tools is 200 MHz, the core clock of the release image, instead of 276.3 MHz. The simulated kinds count device time at it, so a timeout of the same length covers 28 percent fewer core cycles. On xrt the PERF summary takes the clock that the driver reports in sysfs (`kdev::core_clock_hz`), and the clock fitted from `DBG_MTIME` once the session is long enough. `tsr_perf_summary.core_hz_fitted` says which one it is: 0 nominal, 1 fitted, 2 platform (`TSR_CORE_HZ_*`). `tsr-selftest` reports the PONG DURATION at that clock. `tsr-top`, `tsr-prof` and the profile report fall back to 200 MHz where no card clock is known. Results do not change.
- `tsr-top` shows the device memory in use against the card's DDR as the MEMORY meter. The DDR bar in the header and the bandwidth meter and series are gone.

### Fixed

- The xrt transport measures the capacity of each channel at open. The U200 card holds 8 GiB per channel, but the shell's memory topology says 16 GB per bank, so addresses above 8 GiB wrapped and a model of more than about 8 GiB per channel overwrote its own weights. The heap, the KV placement, the range checks and the monitor record now use the measured size, `TSR_XRT_CH_GIB` above it is refused, and a model that does not fit stops with `WEIGHT heap full`. `TSR_ATTACH` writes nothing and takes the capacity that an owner open recorded in `tsr-cap-<bdf>`. `tsr-top` shows 32 GiB for the card also when no process owns it.
- Models that share KV between layers (Gemma 4 E4B) no longer abort in prefill at a large ubatch: the backend copies the K indices that ggml-alloc overwrites before a sharing layer's FLASH_ATTN (SW-89).

## [1.0.0] - 2026-11-10

Basis ABI 1. Targets Tesseract Core capability 1.0. The op list has 21 kinds (kind table signature 0x2381).
It runs on Tesseract Core 1.0.0 ([rtl/CHANGELOG.md](rtl/CHANGELOG.md)).

### Added

- MoE kinds MOE_ROUTE (0x1E) and MUL_MAT_ID (0x1F) at numerics revision 1. MOE_ROUTE takes the softmax of the router logits, selects the k largest (ties to the smaller index, NaN first) and renormalizes their weights. MUL_MAT_ID runs a MUL_MAT per (token, slot) against the expert named by an id in DRAM, with an optional per-expert output scale.
- Gated DeltaNet kinds SOFTPLUS (0x2D), SSM_CONV (0x2E) and GATED_DELTA_NET (0x2F), composed from existing VU operations and the DMA. UNARY accepts func 5, SIGMOID, at revision 1.
- GATED_DELTA_NET revision 2 (SW-78): with `CAPS` bit 8 and S_v of 64 or more, each head and token runs the VU's fused GDN op. Other devices and shapes keep revision 1's bits.
- Optional kinds MUL_MAT_SCALE and MUL_MAT_SOFTCAP at revision 1, and capability-gated FAST attention score and probability slots. MUL_MAT, FLASH_ATTN and Basis ABI 1 keep their contracts.
- ggml-tesseract lowers the MoE graphs of Gemma 4 26B-A4B and Qwen3-30B-A3B (SW-77) and the Gated DeltaNet layers of Qwen3.5 and Qwen3.8, with the recurrent-state caches as device windows.
- GATED_DELTA_NET reads and writes its state on the cache cell when every sequence keeps its cell (SW-82). `TSR_GDN_CELL=0` turns it off.
- Multi-token prediction with rollback snapshots (SW-83, SW-85): a context with `n_rs_seq` = K lowers to chains of K = 1 records and CPY records of window rows. The pinned llama.cpp drafter runs unchanged (SW-86).
- Weight matrices that do not fit one planner tile (the output head) are stored in 2, 4 or 8 row blocks with one MUL_MAT record per block (SW-88). `TSR_HEAD_SPLIT=0` keeps them whole.
- The PyTorch backend runs on the Basis firmware: `tesseract_torch.QuantLinear` and the op `tesseract::linear_blocks` take ggml Q8_0 and Q4_K blocks without conversion (SW-81).
- Tools: `tsr-mtp`, `tsr-top` (live monitor, SW-87), the profile report (`TSR_DUMP_PLAN`, `sw/tools/prof/prof_report.py`, SW-84), `sw/tools/trw_vs_sim.py`, `klcheck --verify-k`. The backend hook `ggml_backend_tesseract_counters`.
- Variables: `TSR_SIM_VU=0` (a core without VU and attention, `CAPS` 0), `TSR_SIM_GDN`, `TSR_SIM_CARD` and `TSR_SIM_VU_TIMING` for the `sim` transport; `TSR_DUMP_RE`, `TSR_DUMP_DIR`, `TSR_OPL_PROF`, `TSR_OPL_KINDS` and `TSR_MON`. `TSR_STATS` prints the units' busy cycles.

### Changed

- The ITCM budget of the firmware image is 96 KiB instead of 80 KiB (SW-75, amends SW-38).
- The simulator's cycle models follow the RTL (SW-80): VU lanes and latencies, QACT, stores and MVM fill. Results do not change, only cycle counts.
- `TSR_SIM_LOG` takes a `w,` prefix (the words of every push). `trw dump` of `tsr-dbg` reads a ring that an earlier process wrote.

### Fixed

- A MOE_ROUTE of more than 64 tokens (several tiles) runs on the device (SW-76). Gemma 4 26B-A4B and Qwen3-30B-A3B prefill at the default `-ub 512`.
- klcheck writes the four M-RoPE position streams in its embedding path, so its embd and floor runs equal the token path.

## [0.1.0] - 2026-10-31

Basis ABI 1. Targets Tesseract Core capability 1.0.

### Added

- The firmware runtime, the `graph` executor, the `selftest` and `replay` kernels, and the C++20 kernel headers in `sw/ctrl/include/tsr`.
- Op list format 1 with 14 kinds at numerics revision 1: NOP, JOIN, MUL_MAT, ADD, MUL, SCALE, RMS_NORM, GLU, ROPE, GET_ROWS, SET_ROWS_KV, FLASH_ATTN, CPY, UNARY.
- Versions: the Core capability in the `VERSION` register, the Basis version and the ABI in `sw/ctrl/include/tsr/version.h`, a numerics revision per kind in `opl::kind_rev`. An image carries them in `.note.tsr` and `.tsr_kinds`, and the runtime reports them in HELLO.
- The test `fw_kind_revs` and `sw/ctrl/tests/kind_revs.txt`, which fail when a kind's output bits change without a revision bump.
- Transport checks of the capability, control core, ABI, Basis version and kind table at open, image open, boot and HELLO (`tsr_versions`, `tsr_basis_version`, `tsr_image_versions`, `tsr_transport_versions`, `tsr_versions_str`).
- ggml-tesseract refuses an image with an older Basis version than its own, sends only the kinds the booted image has, and names the capability and the Basis version in the device description.
- Tools: `tsr-selftest --version`, `tsr-elf --version` and `tsr-elf kinds`. klcheck and numcheck record the versions of a device run.

[Unreleased]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.10.2...HEAD
[1.10.2]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.10.1...basis-v1.10.2
[1.10.1]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.10.0...basis-v1.10.1
[1.10.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.9.0...basis-v1.10.0
[1.9.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.8.0...basis-v1.9.0
[1.8.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.7.0...basis-v1.8.0
[1.7.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.6.0...basis-v1.7.0
[1.6.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.5.0...basis-v1.6.0
[1.5.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.4.0...basis-v1.5.0
[1.4.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.3.0...basis-v1.4.0
[1.3.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.2.0...basis-v1.3.0
[1.2.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.1.0...basis-v1.2.0
[1.1.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v1.0.0...basis-v1.1.0
[1.0.0]: https://github.com/jwkim04/tesseract-npu/compare/basis-v0.1.0...basis-v1.0.0
[0.1.0]: https://github.com/jwkim04/tesseract-npu/releases/tag/basis-v0.1.0
