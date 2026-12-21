# llama.cpp pin and verified backend API

Tesseract uses only the pinned llama.cpp commit. This file records the pin, the patch policy and the facts of
llama.cpp that the backend (`sw/ggml-tesseract`, whose README is its developer reference) depends on, with file
and line references into `third_party/llama.cpp` at the pin with our patches applied. The references stay valid as
long as the pin and the patches do. See also [AT](design/03-attention-kv.md) §2 (what llama.cpp hands the device) and
[SW](design/06-software-verification.md) §8 (one launch per token) and §9.3 (the backend).

## Pin

| | |
| --- | --- |
| Repository | https://github.com/ggml-org/llama.cpp (submodule `third_party/llama.cpp`) |
| Commit | `aa16847d7c49c1094d076dc8e1cdd2413b485a98` |
| Tag | `b13085` (`git describe --tags`) |
| ggml version | 1.2.0 (`ggml/CMakeLists.txt`) |
| `GGML_BACKEND_API_VERSION` | 3 (`ggml/src/ggml-backend-impl.h:11`) |

## Patches

Our changes to llama.cpp live in `third_party/patches/`, one numbered file per change. Nothing under
`third_party/` is edited by hand. `third_party/apply-patches.sh` applies the patches in name order and is
idempotent (`--status` reports `applied` or not, `--reverse` un-applies them). With the patches applied `git
status` shows the submodule as modified. A new llama.cpp change is a new numbered patch file. The script's header
says how to regenerate a patch after editing the submodule.

`0001-ggml-tesseract.patch` touches three files and adds two:

- `ggml/CMakeLists.txt`: `option(GGML_TESSERACT)` and `include/ggml-tesseract.h` in `GGML_PUBLIC_HEADERS`.
- `ggml/src/CMakeLists.txt`: `ggml_add_backend(Tesseract)`, which maps to `GGML_TESSERACT`, the directory
  `ggml-tesseract` and the define `GGML_USE_TESSERACT` (:428-439).
- `ggml/src/ggml-backend-reg.cpp`: registration under `#ifdef GGML_USE_TESSERACT`, plus
  `ggml_backend_load_best("tesseract")` for `GGML_BACKEND_DL` builds.
- New `ggml/include/ggml-tesseract.h`, the public header.
- New `ggml/src/ggml-tesseract/CMakeLists.txt`, a forwarding stub. It requires `TESSERACT_ROOT` and the targets
  `tsr_ref` and `tsr_transport`, includes `${TESSERACT_ROOT}/sw/ggml-tesseract/sources.cmake` (the source list)
  and builds the library with `ggml_add_backend_library`. `sources.cmake` links `tsr_lower` with a deferred
  `target_link_libraries`, so the patch does not change when the backend's file list does.

`0002-gemma4-prune-inputs.patch` touches `src/models/gemma4.cpp`. Gemma 4 E2B and E4B share the KV of their last
layers. At the first shared layer `llama_model_gemma4::graph` keeps only the rows that are outputs
(`prune_shared`). Upstream leaves the pruned attention masks unnamed and computes the pruned positions with a
GET_ROWS of `inp_pos`. The backend summarizes a mask by its name (`*kq_mask*`) and reads ROPE positions only from a
graph input, so without the patch it refuses FLASH_ATTN_EXT and ROPE on the shared layers, and a decode token takes
several launches. The patch names the pruned masks `attn_inp_kq_mask_pruned` and `attn_inp_kq_mask_swa_pruned`, and
makes the pruned positions an I32 graph input named `inp_pos_pruned`. `llm_graph_input_gemma4_prune::set_input`
writes it from `ubatch->pos` at the rows it keeps. It also names the input of the output rows `inp_out_ids_pruned`,
so that the token counts see one entry per output row. The values, the order of the rows and the CPU results are the
same as without the patch. The name `inp_pos_pruned` is not the position input that the token counter reads
(`inp_pos` followed by nothing or `#0`), so the pass counting does not change. Gemma 4 rotates with NEOX, so the
IMROPE position check does not apply. [SW](design/06-software-verification.md) SW-111 gives the decision.

`0003-qwen4-host-indexer.patch` touches `src/llama-memory-hybrid-idx.cpp` and `src/llama-context.cpp`. The indexer cache of a
k-pool model (Qwen4's sparse attention) is a `llama_kv_cache` of its own, `cache_idx_k_l<N>` with rows of the raw key and the
pooled key. Its graph writes the pooled key into the second half of a row with a `SET_ROWS` into a view. A cache that llama.cpp
puts in a device buffer is pre-allocated, so a node that writes it and that no backend takes stops the scheduler. The patch builds
that `SET_ROWS` for each indexer layer in a buffer of no bytes of the layer's device type and asks the device
(`ggml_backend_dev_supports_op`, as `weight_buft_supported` does for a weight). The cache goes to the device if every layer's
device says yes, else to host memory, and the CPU runs the indexer. The second hunk is in `llama_context::resolve_fused_ops`. The
fused top-k mask node is one node on the CPU, where the unfused chain is about 22 nodes that the scheduler would scatter over both
devices, so a fused top-k mask on the CPU device is not a mismatch with the layer's device. The backend says yes to the probe
when QSA_SCORE and QSA_SELECT are in the image and enabled (`TSR_KINDS`) and the worst shapes of the context plan, and then runs the indexer
as records. The patch also keeps the cache in host memory while llama.cpp's attention rotation is on (the default with a quantized cache;
`LLAMA_ATTN_ROT_DISABLE=1` turns it off): the Hadamard products of the rotation run on the CPU and lie, in graph order, between the pooled
store and the top-k mask, so the indexer's nodes would fall into two splits of the scheduler and no backend could take them as one group. [SW](design/06-software-verification.md) SW-121 gives the decision.

`0004-qwen4-kpool-input-names.patch` touches `src/models/qwen4exp.cpp`. `build_inp_kpool` creates the inputs of the k-pool indexer
(`pool_cells`, `pool_idxs`, `pool_mask`, `tail_idxs`, `new_pool_idxs`, `new_pool_rep` and `new_pool_pos`) without names. The patch names them
`kpool_<input>`. The backend recognizes the positions of the pooled key's rotation by the name `kpool_new_pool_pos` (a scheduler's copy of the
input carries it after `#`). No value that llama.cpp computes changes. [SW](design/06-software-verification.md) SW-126 gives the decision.

`0005-dflash-layer-input-buffer.patch` touches `src/llama-context.h` and `src/llama-context.cpp`. A DFlash drafter reads the inputs of
chosen layers of the target. With the device path of `llama_set_embeddings_layer_inp_dev` (the default of `draft-dflash` and
`draft-dflash2`; `LLAMA_DFLASH_DEV=0` turns it off) the target context allocates a buffer on the output layer's device, and the target's graph
writes the rows into it with `SET_ROWS` (`build_layer_inp_dev`). A buffer that llama.cpp allocates is pre-allocated, so a `SET_ROWS` that no
backend takes stops the scheduler, and the device takes a `SET_ROWS` only into a KV cache. The patch builds that `SET_ROWS` in a scratch
context after the allocation (`layer_inp_dev_writable`) and asks the backends of the context what the scheduler would ask: that a backend supports the
buffer type and the op. When none does, the context frees the buffer and logs it, `llama_supports_embd_row` says no, and the drafter takes
host copies. The CPU backend keeps the device path. [SW](design/06-software-verification.md) SW-145 gives the decision.

As a CMake subproject llama.cpp defaults `LLAMA_BUILD_COMMON`, `_TESTS`, `_TOOLS` and `_SERVER` to OFF
(`CMakeLists.txt:129-135`). The Tesseract top-level CMakeLists turns them on. `llama-cli` links the server
implementation (`llama-server-impl`), and `llama-completion` is the plain CLI.

## Recurrent memory with replay

With `n_rs_seq > 0` (multi-token prediction or speculative decoding) llama.cpp keeps one committed state per sequence
and the inputs of the last short ubatch, and replays the pending tokens before the next ubatch. `llama_context` sets
`cparams.rs_replay` for the delta-net architectures Qwen3.5, Qwen3.8, Qwen4 and Clover MoE (`clover_moe`) and for the
KDA models (`src/llama-context.cpp:194-199`). The other architectures of `llm_arch_supports_rs_rollback`
(`src/llama-arch.cpp`) keep `n_rs_seq` state snapshots instead. The backend depends on these facts.

- `n_pend = n_rs_seq + 1`. `keep` is `2 <= T <= n_pend` (`rs_replay_keep` in `src/models/delta-net-base.cpp`, the same
  rule as `find_slot` in `src/llama-memory-recurrent.cpp`). `find_slot` sets the number `r` of pending tokens to replay
  (`rs_rep`) from the count of the sequence and then counts the tokens of the ubatch as pending (:727-729); `seq_rm` of
  `k` tokens lowers the count by `k` (:251).
- The caches of a cell: `cache_r_l` is channel-first, `[C, d_conv - 1 + n_pend]` per cell
  (columns `0 … d_conv + n_pend - 2`), `cache_s_l` one state per cell, `cache_spk_l` the keys of the pending tokens
  (`S_k · H_k · n_pend` values), `cache_spv_l` the values (`S_v · H_v · n_pend`) and `cache_spgb_l` the gates and then
  the betas (`g0 · H_v · 2 · n_pend`). Qwen4 adds `cache_ple_r_l`, the history of its n-gram conv in the same form. All are
  created in the buffer of the layer's device (`src/llama-memory-recurrent.cpp:107-148`).
- The graph inputs: `rs_rep_n` (I32 `[n_seqs]`, the count `r`) and `rs_rep_cols` (I32 `[n_conv, n_seqs]`,
  `cols[s][c] = r + c`) (`src/llama-graph.cpp`, `build_rs_inp_impl`). `n_conv` is the widest window of the model. For
  Qwen3.5 and Qwen3.8 the window ids of the conv are `rs_rep_cols` itself; Qwen4's two convs have windows of different
  width, and the narrower one gets a view.
- `build_conv_state_replay` and `build_recurrent_attn_replay` (`src/models/delta-net-base.cpp`) build the nodes in
  this order: the conv `build_rs`, the window `GET_ROWS`, the `CONCAT` along dim 1, the commit `CPY`; the state
  `build_rs`; the three gathers of the pending rows (`build_rs` with `gathered`: a `FILL`, `GET_ROWS` of all
  `rs_s_copy` and a `CPY` of the extra states); `TRANSPOSE`, `CONT`, `SSM_CONV`, `SILU` and the q and k norms, which
  enter the graph only with the node that reads them; `ggml_gated_delta_net_ext`; the state `CPY`; the four stores of
  `k`, `v`, the gates and the betas. `ggml_gated_delta_net_ext` is the node with op params `K = 1`, `n_pend` and `keep`
  and sources 6 to 9 (the gathered rows and `rs_rep_n`). The CPU kernel (`ggml-cpu/ops.cpp`) replays the `r` pending
  tokens oldest first with the per-token step and no output row, writes the state after the replay if `keep`, runs the
  new tokens, and writes the final state if not `keep`; the scale is `1 / sqrtf(S_v)`.
  [SW](design/06-software-verification.md) §7.11 (SW-112 to SW-115) says how the backend lowers them.
- The draft context of speculative decoding is made with `n_rs_seq = 0` (`common/speculative.cpp:3255`), and a recurrent
  memory with no recurrent layer clears it (`src/llama-memory-recurrent.cpp:158-164`). Gemma 4 has no recurrent layer
  and rolls back by KV removal.

## Operand forms that the backend refuses

llama.cpp b13085 builds nodes with operands and hints that the records do not carry. `supports_op` refuses them, so the
node runs on the CPU. A node that writes a view of a cache in a Tesseract buffer cannot move, and the scheduler stops
with a message that names the cause. Unit tests cover each refusal
([SW](design/06-software-verification.md) §9.3).

- `MUL_MAT` with a scale operand: `ggml_mul_mat_ext` takes a scale for src0 (src[2]) and one for src1 (src[3]), which
  `build_lora_mm` fills from `get_weight_scale` and `get_input_scale`. A record would drop them.
- `MUL_MAT` marked `GGML_HINT_SRC0_IS_HADAMARD`: the KV rotation and the input transform of a Hadamard-folded weight
  (`build_hadamard_input`).
- `MUL_MAT` and `MUL_MAT_ID` with a src1 precision above Q8 (`ggml_prec_set_src`, set by the precision policy of
  `llama_prec_policy` for some architectures and GGUF files). The device quantizes src1 to 8 bits.
- `MUL_MAT_ID` with a scale for x (src[4]), and with a weight scale (src[3]) that is not an F32 vector of `n_expert`
  (SW-110).
- `FLASH_ATTN_EXT` with the cells of the K/V rows (src[5]) or a bias (src[6], src[7]). The record reads the cells
  `0 … n_kv - 1` and no bias.
- Weight types that need a scale (`ggml_needs_scale`: NVFP4 and F8_E4M3). A load cannot supply the scale, so the weight
  stays on the CPU.
- `GATED_DELTA_NET` in the replay form, outside the scope of SW-112 (more than one sequence in the ubatch, a vector
  gate, `H_v` not a multiple of 16, `S_k` other than `S_v`, more than 16 pending tokens, caches in another backend's
  memory).

## Device type

llama.cpp collects offload targets in `src/llama.cpp:186-284`: GPU devices go to the `gpus` list (devices with the
same non-NULL `device_id` count once), IGPU devices to `igpus`, and CPU and ACCEL are skipped. Tesseract registers
`GGML_BACKEND_DEVICE_TYPE_GPU` (`ggml-backend.h:139-150`), so `-ngl` offloads layers to it, with `device_id` NULL. The
backend implements every required entry of the backend, device and buffer interfaces (`ggml/src/ggml-backend-impl.h`).
Every optional async, event, 2d, batched (`_n`) and plan entry is NULL, and the device caps
(`ggml-backend.h:153-166`) are `{async,
host_buffer, buffer_from_host_ptr, events, mmap_support, fast_async_host_input} = {false, false, false, false, true,
false}`. New buffers start with usage ANY (`ggml/src/ggml-backend.cpp:247`).

## How llama.cpp places weights

- Layer to device. `make_gpu_buft_list` (`src/llama-model.cpp:1419`) gives the device buffer type followed by the
  CPU list as fallback. `get_layer_buft_list` (:1949-1961) uses `i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`,
  so the device layers are the last `n_gpu_layers` of `0..n_layer_all`, where `il = n_layer_all` is the output layer
  (:1974). The output layer is therefore offloaded first, for any `n_gpu_layers >= 1`. The input layer
  (token_embd) is always on the CPU (:1965). A model with tied embeddings gets a `TENSOR_DUPLICATED` copy of
  `token_embd.weight` as its output weight, and the head runs only on the rows that are output.
- The probe. `create_tensor` takes the op that consumes the weight (MUL_MAT for projections, MUL for norms,
  GET_ROWS for token_embd) and calls `weight_buft_supported` (`src/llama-model-loader.cpp:1014-1161`), which builds
  the op with dummy tensors and asks `ggml_backend_dev_supports_op`. For MUL_MAT, `src1 = F32 [ne0, 512, ne2,
  ne3]`, unallocated (:1050-1052; a weight with a scale tensor passes an unallocated scale operand of the file's shape,
  `ggml_mul_mat_ext`). The weight `w` is the GGUF meta tensor with `w->buffer =
  ggml_backend_buft_alloc_buffer(buft, 0)` (:1155), the size-0 dummy buffer: our buft, usage ANY, context NULL,
  empty iface, data NULL (`ggml/src/ggml-backend.cpp:40-47`). `supports_op` must therefore not touch the buffer
  context and must accept usage ANY.
- The probe's 512 tokens are not the run's token count (it ignores `-ub`). A `supports_op` condition on the size
  of src1 or dst would decide placement for a fixed T = 512 and keep every large-vocabulary output head on the
  CPU, while llama.cpp still printed "offloading output layer to GPU". The backend's `supports_op` therefore has
  no token-count condition, and activations that do not fit the IO region are staged.
- Weight buffers. `ggml_backend_alloc_ctx_tensors_from_buft` (`src/llama-model.cpp:2096`) allocates, calling
  `init_tensor` for every tensor while usage is still ANY, then `ggml_backend_buffer_set_usage(buf, WEIGHTS)`
  (:2125) before any data is loaded. The backend decides each buffer's storage at its first data access.
  `mmap_support = false` would force `--load-mode none` for all devices (:1872-1881). Tesseract reports `true`,
  so tensors are read from the mmap'd GGUF.

## MoE (MUL_MAT_ID)

Design and decisions: SW §7.9. The probe: for `GGML_OP_MUL_MAT_ID`, `weight_buft_supported` builds `w`, `b = F32
[w->ne[0], n_ids_used, 512]` and `ids = I32 [n_ids_used, 512]` (`src/llama-model-loader.cpp:1054-1063`). A weight that
has a scale tensor in the file (`ffn_down_exps.scale` of Gemma 4 26B-A4B) is probed with an unallocated F32 scale of
the file's shape as src[3] (`ggml_mul_mat_id_ext`). `w` is the real 3D expert tensor with the size-0 dummy buffer, and
`b`, `ids` and the scale are unallocated leaves, so `supports_op` must accept an unallocated src1, src2 and src3 and
look only at shapes and types.

The graph (`build_moe_ffn`, `src/llama-graph.cpp`) is: router logits (MUL_MAT), SOFT_MAX, ARGSORT descending with a
view of the first k numbers (`ggml_argsort_top_k`), GET_ROWS of the probabilities, SUM_ROWS, CLAMP at 6.1035e-5, DIV;
MUL_MAT_ID for the gate-up (src1 `[n_embd, 1, n_tokens]`, broadcast over the used slots), GLU, MUL_MAT_ID for the down
(`build_lora_mm_id`: the per-expert scale is the node's operand src[3], and the node has no GET_ROWS and MUL after
it), the MUL by the weights, then k views and k - 1 ADDs. The ids are the strided ARGSORT view. Gemma 4 26B-A4B
(`src/models/gemma4.cpp:117-139`) has `ffn_gate_inp` (the router, whose presence marks a MoE layer),
`ffn_gate_inp.scale`, `ffn_gate_up_exps` (gate and up in one Q4_K tensor; the loader also accepts separate
`ffn_gate_exps` and `ffn_up_exps`), `ffn_down_exps` (Q5_0 is converted to Q8_0 at load) and `ffn_down_exps.scale`, a
per-expert factor of the down projection (SW-110).

- Sorting is `std::sort` with `>` (`ggml/src/ggml-cpu/ops.cpp`, `ggml_compute_forward_argsort`). Equal values leave
  in an unspecified order and NaN violates the strict weak ordering. The device's rule is SW-63.
- `ggml_node_has_n_uses` is false for view nodes and for nodes with the OUTPUT flag, so a fusion pass counts uses
  with `ggml_node_get_use_count`.
- The allocator may put a MUL's result over one of the MUL_MAT_ID's inputs (in-place reuse), so a record that writes
  the MUL's tensor directly from the MUL_MAT_ID's loads can overwrite what it still reads. SW-64 has the device write
  the MUL_MAT_ID's own tensor and copy.
- `test-backend-ops test -o MUL_MAT_ID -b Tesseract0` (ctest `ggml_tesseract_backend_ops_mul_mat_id`) runs the
  supported cases. Cases with m not a multiple of 16, k not a multiple of the block, or iq2_xxs are refused.
  The ctest leaves out two groups of cases, which are open limits of the lowering: the Q8_0 case with n=65536
  tokens, and the cases with `skip=1` or more.
- Open limits. An id of -1 in `ids` (a slot the router skipped, the form of llama.cpp's `moe_cache`: a skipped or
  zero row of the result) is not lowered, `tsr_lower_mul_mat_id` reads every slot. An x in host memory is not staged
  for a MUL_MAT_ID as it is for a MUL_MAT, so a MUL_MAT_ID with a very large token count aborts in `graph_compute`.
  `supports_op` cannot refuse it: it does not know the token count, and the weight probe uses 512 tokens, so a
  refusal at run time would make the CPU read the experts back from the device.

## Do `set_tensor` uploads arrive split?

`llama_model_loader::load_all_data` (`src/llama-model-loader.cpp:1733-2063`) gives non-host tensors one
`ggml_backend_tensor_set(cur, data, 0, n_size)`, straight from the mapping with mmap (:1918) and from a read buffer
without it (:2008). Only a no-mmap load with async uploads sends chunks, and only if the device reports `caps.async &&
caps.host_buffer && caps.events` (:1793). Tesseract reports all three false, so llama.cpp never splits weight uploads
at this pin. The backend nevertheless handles arbitrary `(offset, size)` pieces (staging until every byte has
arrived, then convert and repack). Only `test-ggml-tesseract` exercises it ("ANY split upload", "WEIGHTS split
upload", "q6_K WEIGHTS converted, split"), because test-backend-ops sets every input with one whole-tensor
`ggml_backend_tensor_set` into an ANY buffer.

## Scheduler: splits, split inputs, debugging

`ggml/src/ggml-backend.cpp`: there is no hard limit on the number of splits (`splits` starts with capacity 16 and
doubles on demand, :2439 and :1796-1803). Each split costs one `graph_compute` call plus the input copies, and a
copied input is copied once per backend and reused by later splits (:1815-1845). A node whose pre-allocated buffer
cannot run the op aborts ("pre-allocated tensor ... cannot run the operation", :1376-1378), which is why Tesseract
reports the no-op ops (NONE, VIEW, RESHAPE, PERMUTE, TRANSPOSE) as supported, like every GPU backend. Ops with a
WEIGHTS-usage source run on the backend that holds the weight (:1397-1417), and `offload_op` (false for Tesseract) is
only consulted for weights in host buffers (:1405-1413). Inputs from other backends are copied with
`ggml_backend_tensor_copy` (`set_tensor` and `get_tensor`, :848-868), because Tesseract has no async or cpy entries.
`GGML_SCHED_DEBUG=1` prints every split and its inputs, `=2` also every node with its backend and cause (output
through `GGML_LOG_DEBUG`, so llama.cpp tools need `-v`).

With only the matrix products on the device (matmul mode), q, k, v and o are each followed by a CPU op (bias ADD, RoPE
or attention, residual), but `ffn_gate` and `ffn_up` read the same input and share one split. A dense layer is 6
Tesseract splits plus one for the output head, each split one launch. In full mode the whole decode graph is one
Tesseract split.

## KV cache placement

`llama_kv_cache` puts layer `il`'s K and V in `ggml_backend_dev_buffer_type(model.dev_layer(il))` whenever
`offload` is set (`src/llama-kv-cache.cpp:215-221`), without asking `supports_op`, and clears the buffer right
away (`llama_memory_bufs::emplace`, `src/llama-memory.cpp:93`).

Matmul mode runs no attention ops on the device, so llama.cpp runs with `--no-kv-offload` (`-nkvo`,
`common/arg.cpp:2410-2417`, `offload_kqv = false`): attention, with the KV cache and its updates, stays on the CPU.
Without it the KV buffer (an ANY buffer of leaf tensors) is kept in host memory, and the scheduler aborts as soon
as it splits a graph that writes the cache, already at the context's graph reservation: `pre-allocated tensor
(cache_k_l0 (view)) in a buffer (Tesseract0) that cannot run the operation (SET_ROWS)`.

Full mode moves the KV cache to the device: no `-nkvo` (`offload_kqv = true`), with `-ctk q8_0 -ctv q8_0 -fa on`,
because the pinned llama.cpp refuses a quantized V cache without flash attention (`src/llama-context.cpp:602-606`;
with `-fa` left at auto, :4586-4590 turns it on). The backend then supports SET_ROWS into KV tensors (and only those)
and `FLASH_ATTN_EXT`, the device KV planes hold exactly llama.cpp's q8_0 values ([AT](design/03-attention-kv.md) §2,
§4), and the scheduler does not abort, because the cache is a Tesseract buffer that can run its ops (SW §8 R1, R3).
The settings `klcheck` and `numcheck` use are `-ngl 99 -fa on -ctk q8_0 -ctv q8_0` with `LLAMA_ATTN_ROT_DISABLE=1` (SW
§10.4, SW-22), and `-nkvo` in matmul mode.

With a quantized KV cache llama.cpp rotates Q and K/V with a Hadamard matrix (`src/llama-kv-cache.cpp:311-344`)
unless `LLAMA_ATTN_ROT_DISABLE` is set to a nonzero value or `llama_model_set_attn_rot(model, false)` was called
(:301-309). The matrices are F32 `[n_rot, n_rot]` tensors named `cache_k_rot_l<N>` and `cache_v_rot_l<N>`, created in a
buffer of the cache's buffer type with usage WEIGHTS and filled with `ggml_backend_tensor_set` (`init_rotation`, :376-422).
`llama_mul_mat_hadamard` (`src/llama-impl.h:57`) emits `ggml_mul_mat(rot, x)` and marks it with the hint
`GGML_HINT_SRC0_IS_HADAMARD`. The matrix is not a weight that the loader placed, so Tesseract's `supports_op` refuses
the node on the hint and the rotation stays on the CPU with the rest of attention. The rotation would split attention
into CPU islands, so device runs and all checks set `LLAMA_ATTN_ROT_DISABLE=1` (SW §8 R4, SW-16). The backend warns
once if it sees the hint.

With a unified KV cache (`-kvu`; llama-server turns it on with its automatic slot count,
`tools/server/server.cpp:142-145`) llama.cpp builds `FLASH_ATTN_EXT` with the cells of each sequence as src[5]
(`ggml_flash_attn_ext_rows`, `fused_kv_rows`). `resolve_fused_ops` probes the backend with that form
(`src/llama-context.cpp:699-704`). The backend refuses a `FLASH_ATTN_EXT` with src[5], src[6] or src[7], so the probe
fails, llama.cpp logs "Flash Attention over K/V rows not supported, set to disabled" and attends to the whole cache
with a dense mask, the form the backend lowers. `LLAMA_KV_ROWS_DISABLE` (set to any value) turns the probe off.

## test-backend-ops

`-b <name>` compares against `ggml_backend_dev_name(dev)`, so the selector is the device name: `test-backend-ops test
-o MUL_MAT -b Tesseract0` (`TSR_DEVICE=sim` is the default transport). The comparison backend is the CPU backend with
its reference implementation enabled (`set_use_ref`). `test_mul_mat` has NMSE tolerance `max_nmse_err() = 5e-4`
(`tests/test-backend-ops.cpp:6522-6524`; the default for other ops is `1e-7`, :1250). Support is checked for every
tensor of the test context, including leaves and views, before allocation (src buffers are NULL). All tensors of a
case, with the sentinel tensors that catch out-of-bounds writes, live in one buffer of usage ANY (:1505). Only cases
with `use_weight_context()` get a separate WEIGHTS buffer for src0; the MUL_MAT cases that set it (`weights=1`) go
through the same conversion as a weight the loader placed. The CPU side gets its inputs by reading the backend's
tensors back (`ggml_backend_compare_graph_backend`), so `get_tensor` of src0 must return the exact bytes. Tesseract
keeps ANY-buffer tensors raw in IO and converts MUL_MAT src0 lazily. `-j N` runs workers with one backend each on the
same device, serialized by a device mutex. The "very large N" case (`F16 x F32, m=16, n=2105344, k=32`) has a 257 MiB
src1. It gets its own buffer, which is kept in host memory, so the MUL_MAT is staged through the IO stage in tiles of
131072 tokens. It runs in its own ctest, `ggml_tesseract_backend_ops_bigt` (label `slow`).

The supported set covers 28 src0 types (F32, F16, BF16, Q8_0 and Q4_K native, every other quantized type converted
to Q8_0 at load), K from 32 to 8192, N from 1 to 17408 and up to 4096 tokens. Batched 3D and 4D src0, F16 and BF16
src1, strided views, non-contiguous permutations and K % 32 != 0 are not supported. The supported cases also pass
with `TSR_FORCE_HOST=1 TSR_STAGE_KIB=256`, with `TSR_SIM_TMAX` 1 and 8, and with `-j 4`.

One case does not pass reliably. `MUL_MAT(type_a=f32,type_b=f32,m=1,n=1,k=2048)` has a single output element, so its
NMSE is the squared relative error of one dot product, and test-backend-ops draws fresh random data every run. With
the spec's 8-bit weights (F32 to Q8_0 at load) and 8-bit activations (QACT A32) the absolute error of the dot product
is about 0.08 while its value is about N(0, 15^2), so the 5e-4 limit is exceeded whenever |y| is small. That happens
in about 15 % of random draws (`test-tsr-scalar-nmse`). The exact (double) dot product of the same 8-bit operands
fails on the same draws, so accumulation order contributes nothing, and the device output is bit-exact with the
`tsr_ref` spec model on every draw. The ctest `ggml_tesseract_backend_ops` runs the full MUL_MAT suite with
tolerances untouched but leaves out that shape and the very-large-N case. `ggml_tesseract_scalar_nmse` covers the
first with a stricter oracle (bit-exact against the spec model on seeded trials, failures identical to the exact
8-bit dot product) and `_bigt` runs the second.

The other cases keep a wide margin. Native Q4_K differs from the CPU in accumulation order only (the x86 CPU
backend's `quantize_row_q8_K` calls `quantize_row_q8_K_ref`, so its activations equal QACT A256). Native Q8_0
differs for another reason: the x86 CPU backend quantizes Q8_0 activations with the AVX `quantize_row_q8_0`
(`ggml-cpu/arch/x86/quants.c:302-346`: `id = 127.f/maxScalar` in one rounding, half-even), while QACT A32 is
`quantize_row_q8_0_ref` (`d = amax/127`, `id = 1/d`, `roundf`, half away). They differ in about 1 of 3e5 activation
values on random data (for `x = {127, 2.5, -0.5, 0, ...}` the CPU gives `q = {127, 2, 0}` and QACT `{127, 3, -1}`).
CPU-backend Q8_0 activations and outputs are therefore not a bit-exact oracle for QACT A32 (`docs/spec.md` §6).

`TSR_TRACE=<dir>` dumps one trace per launch (SW §5.5, §9.2, [`traces/README.md`](../traces/README.md)). llama.cpp's
own model tests (`test-llama-context`, `test-llama-context-model`, `test-thread-safety`) load models with default
offload and an f16 KV cache, which can land the cache in a Tesseract buffer and abort in the scheduler (SET_ROWS on
`cache_k`). They run with `TSR_DEVICE=none` (`sw/ggml-tesseract/CMakeLists.txt`).

## KV padding and graph reuse

`n_kv` of a ubatch is padded to a bucket of 256 cells (`n_kv = min(kv_size, max(256, GGML_PAD(used_max_p1, 256)))`,
`src/llama-kv-cache.cpp:1317-1330`), "so that the graph remains constant across batches and can be reused".
`llama_context::process_ubatch` reuses the previous graph if `res->can_reuse(gparams)`
(`src/llama-context.cpp:1836`). On reuse there is no `ggml_backend_sched_reset` or `alloc_graph`: the same split
graphs with the same tensor addresses are computed again and only the inputs are re-set. The backend's op-list cache
keys on this (SW §8 R7): per token the host writes the graph inputs (`inp_pos`, `kq_mask`, `k_idxs`, `v_idxs`,
`inp_out_ids`), launches once and reads the logits, and a new KV bucket builds one new op list.
`LLAMA_GRAPH_REUSE_DISABLE=1` turns reuse off.

## Backend sampling

The pin has an experimental backend-sampling API: samplers can append ggml ops to the decode graph
(`llama_sampler_i::backend_init`, `backend_apply`; `include/llama.h:1422-1463`; `-bs/--backend-sampling`). Sampling on
the device inside `llama_decode` would need the backend to support `ARGMAX` (TOPK with k = 1) and `TOP_K` (the vector
unit's TOPK). The backend does not use backend sampling (`-bs` off, SW §8 R9): sampling stays on the host.

## Other notes for running llama.cpp on Tesseract

- `n_gpu_layers` defaults to -1 (auto, fit; `common/common.h:502`). Pass `-ngl 99` explicitly: any value above
  `n_layer` puts every layer on the device, and the output layer is on it for any value of 1 or more.
- `get_memory` reports the WEIGHT heap of all channels.
- Compute buffers (src1 copies and MUL_MAT outputs). `get_max_size` is 512 MiB, so ggml-alloc cuts the Tesseract
  compute buffer into chunks of at most that size, and a single larger tensor gets a chunk of its own
  (`ggml/src/ggml-alloc.c:158-176`). A chunk that gets a window in device memory is addressed in place. A chunk
  that gets none is kept in host memory, and the MUL_MATs that use it are staged through the IO stage in T tiles
  (`docs/spec.md` §12). There is no `-ub` limit from IO. llama.cpp reserves the compute buffer for the worst case,
  `n_outputs = min(n_ubatch, n_outputs_max)` logits (`src/llama-context.cpp:831-840`), although decode and
  prefill only compute the output rows, so a large-vocabulary model reserves a large logits chunk (Qwen 152,064 x
  512 x 4 B, Gemma 4 262,144 x 512 x 4 B). The backend places it in a per-channel compute heap between the top of
  the weights and the bottom of the KV planes ([EX](design/01-execution-model.md) §11, SW §8 R6, SW-26), so no
  launch is staged in decode. A chunk that still does not fit is staged and costs one extra launch per token,
  reported by `TSR_STATS` as "staged chunks". `klcheck` sets `n_outputs_max` to the rows it needs.
- LoRA adapters (`--lora`). `llama_adapter_lora_init` allocates the adapter tensors on the buffer type of the
  weight they modify (`src/llama-adapter.cpp:343`), that is on Tesseract for offloaded layers, as ANY buffers,
  before the context exists. A buffer of leaf tensors only is kept in host memory (it takes no IO), and each
  `lora_a` and `lora_b` is converted to Q8_0 into the WEIGHT heap the first time a MUL_MAT uses it
  (`build_lora_mm`, `src/llama-graph.cpp:1908-1940`).
