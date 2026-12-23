# Performance

This page says how to measure Tesseract and what to report with a result. The last section holds
the results of the current release.

## What is measured

- Decode rate: tokens per second of the generation phase. `llama-bench` reports it as `tg` and
  llama.cpp prints it on the `eval time` line. Batch 1.
- Prefill rate: tokens per second of prompt processing (`pp` of `llama-bench`, `prompt eval time`
  of llama.cpp) at a stated ubatch size (`-ub`).
- Decode power: the board power of the card while it decodes, and the decode rate per watt.
- Device cycles per token: the change of the `PERF_CYCLES` counter over the launch of one decode token.
- Device memory: the DRAM in use on the card.
- Unit busy cycles per token: `MVM_CYCLES`, `VU_CYCLES`, `DMA_CYCLES` and `QACT_CYCLES`, and the
  stall counters `MVM_WAIT` (idle while the queue holds an entry that cannot start) and `MVM_EMPTY`
  (idle with an empty queue, which means issue bound).
- DDR traffic: `CH_RD_BEATS` per channel (64 B per beat) and `CH_WAIT`.

Accuracy is a separate question. Check a configuration with [klcheck](klcheck.md) and
[numcheck](numcheck.md) before quoting its speed.

## Tools

| Tool | Use |
| --- | --- |
| `llama-bench` | prefill and decode rates, with the mean and the standard deviation of the repetitions |
| `llama-cli` | one chat turn with the model's template; with `TSR_STATS=1` it also prints the backend report and the PERF totals at exit |
| `llama-completion` | decode and prefill rates of a raw prompt; with `TSR_STATS=1` it also prints the backend report and the PERF counter deltas |
| `tsr-mtp` | speculative decoding with a model's MTP head; device cycles per phase for a list of draft lengths |
| `sw/torch/tools/hf_check.py` | one forward of a Hugging Face model through the PyTorch backend: regions, launches, device cycles, host traffic and KL against eager PyTorch |
| `sw/torch/examples/hf_generate.py` | generation through the PyTorch backend with a static KV cache: the time to the first token, the decode rate and the counters of each generation |
| `klcheck`, `tsr-numcheck` | accuracy against the CPU and bit identity against the simulator |
| `tsr-selftest` | identity of the device: `CAPS`, `T_MAX`, `NUM_CH`, kind table, firmware image id |
| `tsr-top` | live utilization of the card during a run, with the execution mode of each process |
| `tsr-prof`, `sw/tools/prof/prof_report.py` | trace-writer timeline and the profile report of one decode token ([prof-dbg.md](prof-dbg.md) §3.1) |
| `tsr_bw` | DDR4 read and write bandwidth of the card ([bandwidth-kernel.md](bandwidth-kernel.md)) |
| `ctest -R _perf` | RISC-V cycles per record and per layer, from the simulator's cycle model |

## Environment

Complete lists are in [getting-started.md](getting-started.md) and [prof-dbg.md](prof-dbg.md) §1.

| Variable | Effect on a measurement |
| --- | --- |
| `TSR_DEVICE` | `sim`, `mock` or `xrt` |
| `TSR_XCLBIN` | the image the `xrt` transport loads |
| `TSR_IMAGE` | the firmware ELF to boot (default: the build's `tsr-fw.elf`) |
| `TSR_KINDS` | the op kinds the device takes. Unset runs every supported kind on the device (full mode). `m6` with `-nkvo` runs only the matrix products on the device (matmul mode). |
| `TSR_STATS=1` | at exit: transport statistics, the backend report (launches, op records per launch, plan cache, time in launches) and the PERF counter deltas |
| `LLAMA_ATTN_ROT_DISABLE=1` | required with the device: the attention rotation is not supported |
| `TSR_SIM_TMAX` | `T_MAX` of the simulated device, 1 to 8 (default 1) |
| `TSR_SIM_CARD`, `TSR_SIM_RV_RATIO`, `TSR_SIM_VU_TIMING`, `TSR_SIM_GDN` | give the simulator's cycle model the configuration of a card image: VU lanes, the RISC-V to core clock ratio, `CAPS` bit 8 |
| `TSR_SIM_DRAM_DIR` | back the simulated DRAM with files, for models that do not fit in host RAM |
| `TSR_DUMP_PLAN=<dir>` | write the plan, the launches with their PERF deltas and the trace records that `prof_report.py` reads |
| `TSR_MON=0` | turn off the record that `tsr-top` reads (on by default) |
| `TSR_MON_PERF_MS=0` | read the PERF counters after every launch instead of every 100 ms, so the record holds the cycles of each launch ([prof-dbg.md](prof-dbg.md) §7.2) |
| `TSR_GDN_CELL=0`, `TSR_HEAD_SPLIT=0`, `TSR_GDN_SNAP=0`, `TSR_MOE_FOLD=0` | switch off a host lowering choice, for an A/B comparison (`TSR_MOE_FOLD=0`: the down projection of a MoE layer does not fold in the router's weights and the sum of the experts, SW-136; it also turns off the Pivot unit of the fold group (PV-24), so the run differs from the fold run in the node order as well) |
| `TSR_MVM_DUAL=0` | one weight stream per cluster on a core with the dual weight stream, for an A/B comparison ([rtl-mvm.md](rtl-mvm.md) §15) |
| `TSR_PIVOT=0` | Tesseract Pivot off, the nodes keep llama.cpp's order, for an A/B comparison ([design/07-graph-scheduler.md](design/07-graph-scheduler.md)) |
| `TSR_PIVOT_GATE=0` | Pivot leaves the gate chain of a Gated DeltaNet layer where llama.cpp puts it, for an A/B comparison ([design/07-graph-scheduler.md](design/07-graph-scheduler.md) PV-22) |
| `TSR_QKVZ_SPLIT=0`, `TSR_QKVZ_SPLIT=2` | the merged qkvz weight of a Gated DeltaNet layer whole, or in two blocks with the z product not deferred, for an A/B comparison of its layout (SW-130) |
| `TSR_QKVZ_SPLIT_MIN_KIB=<n>` | the smallest z block, in KiB (1,024 by default), that a merged qkvz weight splits off; a smaller one keeps the weight whole (SW-130) |
| `TSR_PIVOT_LEAD=0` | the indexer of a sparse-attention layer keeps llama.cpp's order, Tesseract Pivot otherwise on, for an A/B comparison (PV-25) |

Full mode and matmul mode are defined in [design/README.md](design/README.md).

## Procedure

Rates. Run `llama-bench -m MODEL -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -p 512 -n 64 -r 3 -t 8
-o jsonl` with `LLAMA_ATTN_ROT_DISABLE=1`. It loads the model once, runs a warmup, then times three
repetitions of a 512-token prompt (`pp512`) and three of 64 generated tokens (`tg64`). Each result
line gives the mean and the standard deviation of the three rates. The default `-ub` is 512.
Attention for a ubatch of more than 680 tokens runs on the CPU.

Power. While `llama-bench` runs, read the board power of the card every 0.2 s, with a timestamp. The
reading is `power1_input` (microwatts) of the hwmon node of the card's user function, which is the
XRT shell's board sensor and not the host's power. Take the idle power as the mean of ten readings
before the run, with no process on the card. The sensor updates about once a second, so leave out the
first readings while they still show the run before. Take the decode power as the mean of the readings inside
the `tg64` repetitions. A result line is timestamped when `llama-bench` prints it, and its
`samples_ns` give the length of the timed repetitions. The decode rate per watt is the `tg64` mean
over the decode power.

Cycles, memory and a text check. Run one chat turn with the model's template, so that the model
sees the prompt it was trained on: `llama-cli -m MODEL -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096
--temp 0 -n 65 -t 8 -sys "You are a helpful assistant." -p "PROMPT" -st -rea off --simple-io`, with
`TSR_STATS=1` and `TSR_MON_PERF_MS=0`, under `script -qec` so that it has a terminal. It is a single
turn with greedy sampling and thinking off. Read the text and check that it is coherent. Do not judge
a model from a raw prompt without its template: an instruct model can degenerate on one, even on the
CPU. During the run, poll the monitor record of the process (`/dev/shm/tsr-mon-<pid>`,
[prof-dbg.md](prof-dbg.md) §7.2). It holds the PERF totals after every launch and `mem_used`. The 64
launches after the prompt each decode one token. The cycles per token are the mean `PERF_CYCLES`
change of those launches. The device memory is the largest `mem_used` of the run.

Speculative decoding. Run `tsr-mtp` with `--mtp-mode all` and a `--mtp-k-list`, and compare the
cycles per token with plain decoding of the same prompts. For a DFlash-2 drafter, run `llama-server` with and
without the drafter on the same prompts, and compare the rates of its `timings` and the generated tokens.

Host. Wall time depends on host load and the device counters do not. Measure on a quiet host, set
`-t` to the free physical cores, and note the load average at the start of each run. On the card
the PERF counters stay readable after the process exits, until the next open: `tsr-dbg --attach
-ex perf`.

Simulator. Cycle counts of the simulator are the output of a model. With the card configuration
set (`TSR_SIM_CARD` and the variables above) the model follows the RTL and the card. Say which
configuration a figure comes from.

## Device cycles and wall time

`PERF_CYCLES` counts core clock cycles while a launch is active. The device time of a token is
`PERF_CYCLES / f_core`. The core clock is that of the loaded image, which `tsr-top` and the
`clock_freqs` file in sysfs show. The RISC-V runs on its own clock, and the `RV_FREQ` register
reads the ratio to the core clock.

The wall time of a token adds three terms to the device time:

- t_launch: the launch round trip, which is the start and the completion wait over PCIe, once per
  launch;
- the backend's host work: lowering and IO;
- the work outside the backend: scheduling, sampling and any op that runs on the CPU.

The last two make t_host.

```
tokens per second = 1 / (cycles per token / f_core + t_launch * launches per token + t_host)
```

In full mode a decode token is one launch, so the device share of the wall time is the figure to check.
In matmul mode a token has one launch per graph split, and the CPU ops add to `t_host`.

The weight traffic sets a floor. A decode token reads every weight once. With the dual weight
stream (`CAPS` bit 16, [rtl-mvm.md](rtl-mvm.md) §15) a cluster can take two 64-byte beats per core
clock for an MVM with T ≤ T_MAX / 2, which covers every weight MVM of a one-token decode launch. At
200 MHz that requests 25.6 GB/s per channel, more than a DDR4-2400 channel gives (19.2 GB/s peak,
[spec](spec.md) §1, Design principles). So the memory channel, not the core clock, sets the floor:
the cycles per token cannot fall below the largest per-channel weight volume divided by the bytes
per core clock that the channel delivers. The DDR utilization U, which is the bytes read per token
times tokens per second over the measured bandwidth of the channels, compares a run with that floor
([spec](spec.md) §14, [prof-dbg.md](prof-dbg.md) §3).

Cycle counts are the portable figure. They do not depend on host load, and they carry to another
core clock as long as the DDR channels keep up. Two things move them with the clocks. The gaps where
the MVM waits for the RISC-V to issue (`MVM_EMPTY`) depend on the RISC-V to core clock ratio, and the
DDR latency in core cycles depends on the core clock. Compare cycles per token between images only
at the same ratio.

## What to report

- Host: CPU, RAM, kernel, XRT version, card and shell.
- Image: the sha256 and UUID of the xclbin, the core and RISC-V clocks, and the identity line of
  `tsr-selftest` (`CAPS`, `T_MAX`, `NUM_CH`, kind table, firmware image id).
- Software: the commit of this repository, the build type and the pinned llama.cpp commit.
- Model: file name, source, weight type and sha256.
- Run: the command line with every `TSR_*` variable, the mode (full mode or matmul mode), `-t`, `-c`, `-ub`, the KV
  types, and the prompt and generated token counts.
- Numbers: the number of runs, the mean and the standard deviation (or the median and the range),
  the idle and the decode power, the device cycles per token, the unit busy cycles, the device share
  of the wall time and the load average at the start.
- Accuracy: the klcheck ratio and top-1 for the same configuration, and the bit identity against the
  simulator where it was checked.
- For a simulator figure: the cycle model configuration.

## Results

Nine models on one Alveo U200 card with the Tesseract Core 1.2.1 image, in full mode, measured as described
under Procedure. Prefill and decode rates are the mean ± the standard deviation of three repetitions.

The first eight rows are the measurement of Tesseract Basis 1.10.0. The row of Muse Glimmer 1.5 30B was measured
with Basis 1.10.1. Basis 1.10.1 and 1.10.2 give the same outputs bit for bit as 1.10.0 on the card; the rates of the first
eight rows were not re-measured.

| Model | Quantization | File size | Device memory | Prefill tok/s (pp512, -ub 512) | Decode tok/s (tg64) | Decode power (W) | tok/s/W | Device cycles per token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B | Q4_K_M | 30.6 GiB | 20.1 GiB | 21.641 ± 0.003 | 13.011 ± 0.035 | 53.4 | 0.244 | 14.92 M |
| Qwen3.8 27B | Q8_0 | 26.6 GiB | 25.8 GiB | 5.622 ± 0.000 | 2.332 ± 0.001 | 61.3 | 0.038 | 84.83 M |
| Qwen3.5 9B | Q8_0 | 8.9 GiB | 8.1 GiB | 18.653 ± 0.001 | 7.282 ± 0.003 | 59.6 | 0.122 | 27.12 M |
| Gemma 4 31B | Q4_K_M | 17.1 GiB | 19.1 GiB | 9.497 ± 0.003 | 3.437 ± 0.001 | 61.6 | 0.056 | 57.83 M |
| Gemma 4 26B-A4B | Q8_0 | 25.0 GiB | 25.6 GiB | 41.306 ± 0.032 | 15.467 ± 0.030 | 59.3 | 0.261 | 12.75 M |
| Gemma 4 12B | Q8_0 | 11.8 GiB | 12.2 GiB | 15.749 ± 0.004 | 5.324 ± 0.003 | 62.0 | 0.086 | 37.36 M |
| Gemma 4 E4B | Q8_0 | 7.6 GiB | 4.9 GiB | 66.629 ± 0.029 | 12.843 ± 0.010 | 60.0 | 0.214 | 15.37 M |
| Gemma 4 E2B | Q8_0 | 4.7 GiB | 2.4 GiB | 219.299 ± 0.400 | 24.389 ± 0.043 | 59.5 | 0.410 | 8.05 M |
| Muse Glimmer 1.5 30B | Q4_K | 14.6 GiB | 14.2 GiB | 12.708 ± 0.007 | 4.429 ± 0.001 | 61.4 | 0.072 | 44.95 M |

- Device memory is the largest `mem_used` of the chat run at `-c 4096`. It holds the weights, the KV cache
  and the work buffers. A weight type other than Q8_0 and Q4_K is converted to Q8_0 when the model
  loads. The per-layer embedding tables of Gemma 4 E4B, Gemma 4 E2B and Qwen4 35B-A3B stay in host
  memory.
- Decode power is the mean card board power over the timed `tg64` repetitions. The tok/s/W column is
  the decode rate over it.
- Device cycles per token are the mean over the 64 decode launches of the chat run, in millions of
  core cycles. At the 200 MHz core clock the device time of a token is 97.0 percent of the time per token
  of `tg64` for Qwen4 35B-A3B, 99.5 percent for Muse Glimmer 1.5 and 98.2 to 99.4 percent for the other models.
- Each chat run was repeated with `TSR_PIVOT=0`, Tesseract Pivot off. The text was identical in every row, the
  bytes read per token were the same to within 0.002 percent for the first eight models and 0.003 percent for
  Muse Glimmer 1.5, and the device cycles per token were 1.002 to 1.070 times as many: Gemma 4 26B-A4B 1.070,
  Qwen4 35B-A3B 1.055, Qwen3.8 27B 1.036, Qwen3.5 9B 1.031, Gemma 4 31B 1.011, Gemma 4 12B 1.008, Gemma 4 E4B
  1.007, Gemma 4 E2B 1.002 and Muse Glimmer 1.5 1.002. Gemma 4 26B-A4B, Qwen4 35B-A3B, Qwen3.8 27B and Qwen3.5
  9B gain most, because their layers have matrix products that depend on nothing nearby (the dense FFN beside
  the router, the products beside the Gated DeltaNet recurrence, the projections beside the indexer of a
  sparse-attention layer). In Qwen4 35B-A3B Pivot also moves the gate chain of a Gated DeltaNet layer under
  the qkvz product. The dense Gemma 4 models gain 1.1 percent or less.
- A third chat run of the five Gemma 4 models set `TSR_HEAD_SPLIT=0`, which lowers the logit soft cap of
  the output head over whole rows and not per row block. The text was identical in every row, and the
  device cycles per token were 1.002 to 1.015 times as many: Gemma 4 E2B 1.015, Gemma 4 26B-A4B 1.010,
  Gemma 4 E4B 1.008, Gemma 4 12B 1.003 and Gemma 4 31B 1.002. The output head is a larger share of a
  token in the models with fewer device cycles per token. The Qwen models have no soft cap. Muse Glimmer 1.5 had no
  such run.
- In Gemma 4 E4B and E2B the last layers share the KV cache of earlier layers and write none.
  llama.cpp computes those layers only for the output rows of a prompt (`prune_shared` in its
  `gemma4.cpp`), so a prefill skips their work for the other rows.
- In the decode launches of the chat runs of the eight models other than Qwen4 35B-A3B with Tesseract
  Pivot on, a channel read 17.4 to 18.2 GB/s while the MVM unit was busy, and the four channels
  together 61.5 to 68.2 GB/s over the whole token. The dual weight stream is on in every run. The rest
  of the token is time in which the MVM unit reads no weights: vector unit work, waits on results and
  an empty queue. The figures come from `PERF_CH_RD_BEATS`, which counts reads of every kind. Muse
  Glimmer 1.5 reads 15.08 GB per token, 67.1 GB/s over the token and 17.9 to 18.1 GB/s per channel while
  the MVM unit is busy, and its MVM unit was busy 93.5 percent of the token. Qwen4
  35B-A3B reads 3.18 GB per token, and its four channels together read 42.7 GB/s over the whole
  token: its MVM unit was busy 63 percent of the token, against 87 to 95 percent for the other models.
  The rest is vector unit work (the Gated DeltaNet recurrence, the mixers of the residual streams and
  the indexer), waits on results and an empty queue: the vector unit was busy 30 percent and the queue
  was empty 30 percent of the token.
- Each chat run produced 65 tokens of coherent text. Muse Glimmer 1.5 writes its reasoning first also with
  `-rea off`, so its 65 tokens are reasoning text. The runs do not measure accuracy; see [klcheck](klcheck.md) and
  [numcheck](numcheck.md).

### Qwen4 35B-A3B: longer context and accuracy

Decode of Qwen4 35B-A3B after a context of 4,096 and 16,384 tokens, with `llama-bench -d` (`-d 4096 -r 2`
and `-d 16384 -r 1`), on the same image and with the same settings as the table above:

| Context | Decode tok/s | Repetitions |
| ---: | ---: | ---: |
| 0 (`tg64`) | 13.01 ± 0.04 | 3 |
| 4,096 | 11.52 ± 1.17 | 2 |
| 16,384 | 10.76 | 1 |

- Above 2,051 tokens of context each of the ten sparse-attention layers keeps 512 pools of four cells. The
  indexer scores every pooled key and ranks the pools, and the flash attention of the layer runs over the
  whole KV cache with the mask of the selection. All three grow with the context.
- Accuracy against the CPU, with `klcheck` (the device run takes the embedding rows as input, as for every
  model with per-layer embeddings, and three perturbed CPU runs give the floor): on four short prompts the
  mean KL was 1.21 times the floor and the top-1 agreement 95.8 percent; on two prompts of 5,758 and 12,156
  tokens 1.50 times the floor and 91.9 percent. The criterion is at most 3 times the floor.
  These runs used Basis 1.9.0. Basis 1.10.0 gives the same logits on the card bit for bit: 95 of 95 rows of the
  short prompts and 62 of 62 rows of the long ones.
- The simulator in the card's configuration (`TSR_SIM_CARD=k4qpipe`, `TSR_SIM_TMAX=4`, `TSR_SIM_GDN=1`) gave
  the card's logits bit for bit on the four short prompts (95 of 95 rows). The Q8_0 files do not fit the
  card's 32 GiB. With 16 GiB channels (`TSR_SIM_CH_GIB=16`, 64 GiB) the simulator ran it against the CPU's
  Q8_0 run on the four short prompts: the mean KL was 1.06 times the floor and the top-1 agreement 95.8
  percent.

```
build/xrt/bin/llama-bench -m MODEL -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -p 0 -n 32 -d 4096 -r 2 -t 8 -o jsonl
```

### Muse Glimmer 1.5 30B: longer context and accuracy

Muse Glimmer 1.5 30B has 52 dense layers. In each block of four, three layers attend to a window of 2,048 tokens
and one layer to the whole context. It runs text only here: image and video input are not supported. Decode after a
context of 4,096 and 16,384 tokens, with `llama-bench -d`, on the same image:

| Context | Decode tok/s | Repetitions |
| ---: | ---: | ---: |
| 0 (`tg64`) | 4.429 ± 0.001 | 3 |
| 4,096 | 4.275 ± 0.003 | 2 |
| 16,384 | 4.154 | 1 |

Accuracy against the CPU, with `klcheck`: on four short prompts (284 rows) the mean KL was 1.03 times the floor and
the top-1 agreement 99.65 percent; on two long prompts of 5,275 and 11,089 tokens (62 rows) 1.16 times the floor and
98.39 percent. The criterion is at most 3 times the floor. The short prompts ran with Basis 1.10.0 and the long ones
with Basis 1.10.1.

### MTP

Multi-token prediction on the same card and image, in full mode. The target decodes a window of the
draft head's tokens in one launch and rolls back on a rejection: the Qwen models replay the pending
tokens of their recurrent state or take the state after them from snapshot slots, and Gemma 4, which
has no recurrent layers, removes KV rows ([software verification](design/06-software-verification.md)
§7.11). The numbers were measured with Basis 1.10.0.

| Model | Quantization (target / MTP) | Best K | Plain tok/s | MTP tok/s | Speedup | Accepted per step | tok/s/W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B | Q4_K_M / Q8_0 (separate file) | 1 | 3.25 | 4.45 | 1.37x | 0.87 | 0.079 |
| Qwen3.8 2B | Q4_K_M / Q4_K_M (in the file) | 1 | 32.27 | 33.66 | 1.04x | 0.81 | 0.63 |
| Gemma 4 26B-A4B | Q8_0 / Q8_0 (separate file) | 1 | 15.38 | 18.39 | 1.20x | 0.81 | 0.325 |

Device cycles per generated token, in millions, and the tok/s of each K:

| Model | Plain | K = 1 | K = 2 | K = 3 | K = 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B, without snapshot slots | 61.15 (3.25) | 46.92 (4.20) | 52.07 (3.78) | 50.15 (3.92) | 67.53 (2.92) |
| Qwen3.8 2B | 6.05 (32.27) | 5.65 (33.66) | 6.46 (29.55) | 6.90 (27.58) | 9.06 (21.12) |
| Gemma 4 26B-A4B | 12.76 (15.38) | 10.61 (18.39) | 11.45 (17.04) | 11.28 (17.27) | 14.18 (13.81) |

Command line, with `TSR_DEVICE=xrt`, the release image, `LLAMA_ATTN_ROT_DISABLE=1` and the default
`tsr-mtp` settings (flash attention, q8_0 KV for target and draft, every layer on the device):

```
tsr-mtp -m TARGET.gguf [-md MTP.gguf] --spec-type draft-mtp --mtp-mode all --mtp-k-list 1,2,3,4 \
  --mtp-device xrt --mtp-prompts PROMPTS.txt -n 128 -c 2048 -t 8
```

- The prompts are three single-turn chat prompts (a hash table, a palindrome function, documentation
  tips) in the model's template with thinking off, 22 to 30 tokens each. Decoding is greedy and every
  run generates 128 tokens per prompt, 384 in all. The Gemma 4 prompts use its template (thinking off).
- The tok/s are wall rates of the decode loop (draft, verify and catch-up) on this host, from one run of
  each K. The plain rate is the same loop with one token per decode, in the same process. The cycles
  are the device counters of the same phases. The accepted figure is drafts accepted per step at the
  best K, so a step yields that plus one tokens. For the 27B, the MTP tok/s of the first table and its
  speedup use the second run at K = 1 (below) and the plain rate of the per-K run.
- Power is the mean card board power (`power1_input`, every 0.2 s) of a second run at the best K, over
  the samples in which the card works: those above the midpoint between the idle power and the run's
  95th percentile. The short prefills between the decode loops are in it. The idle power was 36.8 to
  37.1 W, without the first readings that still show the run before. The tok/s/W column is the rate of
  that second run over its power: 4.45 tok/s over 56.5 W for
  the 27B, 33.83 tok/s over 53.8 W for the 2B and 18.35 tok/s over 56.6 W for Gemma 4.
- The MTP token stream equals plain greedy decoding in every run: 3 of 3 prompts identical for each K
  of the three models.
- The best K is 1 for all three models. A verify launch of K = 1 has two tokens, so its MVMs read two
  weight streams (T ≤ T_MAX / 2, [rtl-mvm.md](rtl-mvm.md) §15); from K = 2 on they read one. Past the
  best K the verify launch gets longer than the drafts repay: K = 2 to 4 are slower than plain decoding
  on the 2B, and K = 4 on Gemma 4 and on the 27B.
- The per-K run of the 27B runs every K in one process, so the target keeps 5 pending tokens, those of
  K = 4. Their snapshot slots (720 MiB) are larger than any window the backend can place them in (at
  most 512 MiB), so that process prints the warning of the fallback and replays the pending tokens at
  every K without slots. The second run, K = 1 alone (2 pending tokens), takes the slots: 44.20 M
  cycles and 4.45 tok/s, the figure of the first table. `tsr-mtp` runs K = 1 by default; `llama-cli`
  and `llama-server` need `--spec-draft-n-max 1`, because llama.cpp drafts 3 tokens by default.
- Gemma 4 has no recurrent layers, so its target keeps no pending tokens to replay and the process phase
  costs no launches. The draft head shares the target's KV cache. The target is about 25.6 GiB on the
  card.

### DFlash-2

Speculative decoding of Muse Glimmer 1.5 30B with its DFlash-2 drafter on the same card and image, in full mode, with
Tesseract Basis 1.10.1. The drafter is a separate model on the device. It reads the inputs of chosen layers of the
target, which go through host copies. `llama-server`, greedy decoding, 256 generated tokens per prompt, tok/s without
the drafter and with `--spec-draft-n-max` 1 to 4:

| Prompt | Without | n-max 1 | n-max 2 | n-max 3 | n-max 4 | Accepted / drafted at n-max 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code completion 1 | 4.42 | 6.40 | 6.76 | 8.27 | 6.13 | 184 / 210 |
| Code completion 2 | 4.42 | 6.42 | 6.82 | 8.62 | 6.60 | 187 / 202 |
| Prose 1 | 4.42 | 5.35 | 4.89 | 5.13 | 3.28 | 141 / 342 |
| Prose 2 | 4.42 | 5.68 | 5.19 | 5.68 | 4.04 | 152 / 309 |
| Chat, code question | 4.40 | 6.01 | 6.04 | 7.01 | 5.20 | 172 / 247 |
| Chat, general question | 4.40 | 5.57 | 5.22 | 5.78 | 3.79 | 154 / 298 |

- The drafter flags are `-md DRAFT.gguf --spec-type draft-dflash2 --spec-draft-n-max N -ngld 99 -ctkd q8_0
  -ctvd q8_0 -fit off` ([getting-started.md](getting-started.md#dflash-2-drafter)).
- There is one run per prompt and setting.
- The server ran with `-c 8192 -np 1 --jinja -t 8`, one request at a time. The chat prompts use the model's template
  with low reasoning effort, so their tokens include reasoning. The template writes the current date into the prompt,
  so the chat tokens can differ from one day to another.
- The prompts ask for: a function that merges intervals and an LRU cache class (code completion), the history of the
  printing press and a story about a robot (prose), a parser for ISO 8601 dates (code question), and why the sky is
  blue (general question).
- n-max 3 is the fastest setting for the code and chat prompts. On the prose prompts n-max 1 is as fast or faster.
  A window of four tokens, which is n-max 3, is one pass over the weights (`T_MAX` = 4).
- In a second pair of runs, all 256 tokens of all six prompts at n-max 3 equal those without the drafter.
- The mean card power over the six prompts was 61.6 W without the drafter and 58.2, 56.1, 55.9 and 57.6 W at
  n-max 1 to 4.
- The rate with the drafter depends on the host CPU. With the host busy (load about 18) n-max 3 gave 2.88 to
  5.30 tok/s, against 4.08 to 4.19 tok/s without the drafter. The table is from a quiet host.

### PyTorch backend

Qwen2.5-0.5B-Instruct through `torch.compile(model, backend="tesseract")`, measured with Tesseract
Basis 1.7.0 on the same card with the Tesseract Core 1.2.1 image ([torch-backend.md](torch-backend.md)
§6). The model is the Hugging Face checkpoint (bfloat16, 494 M parameters) run in float32, and its
weights are uploaded as Q8_0.

One forward over 32 prompt tokens, measured with `sw/torch/tools/hf_check.py`:

| Mode | Device work of a forward | Launches | Host to device | Device to host | Device cycles | Forward time | KL against eager float32 | Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matmul mode | 169 matrix products | 169 | 31.6 MB | 58.4 MB | 20.47 M | 0.134 s | 3.6e-3 | 30 of 32 |
| Full mode, `attention="cpu"` | 25 regions and 23 matrix products | 48 | 5.6 MB | 28.3 MB | 22.84 M | 0.145 s | 3.8e-3 | 31 of 32 |
| Full mode | 1 region of 314 ops | 1 | 0.1 MB | 19.4 MB | 25.81 M | 0.145 s | 4.4e-2 | 28 of 32 |

- The launches count every launch of a forward (the counter `rt_execs`): with `attention="cpu"` these
  are the 25 region launches that `hf_check.py` reports and the 23 matrix products between the
  regions. The launches, the host traffic and the forward time are those of the second forward of a
  process, which compiles nothing and uploads no weights or constants. Each mode ran in a second process
  as well, with forward times of 0.133 s, 0.143 s and 0.146 s. The device cycles are the `PERF_CYCLES`
  of one forward.
- In full mode with device attention the activations stay on the device: the host sends the embedded
  rows and reads the logits. The forward is not faster at this size. The norms, the activations, RoPE
  and attention add device cycles, and that is more than the host round trips of matmul mode cost here.
- KL is the mean over the 32 positions of KL(eager float32 || device), and top-1 counts the positions
  whose most likely token is the same. The larger KL of full mode comes from the q8_0 attention. It
  quantizes Q, K and V as q8_0, as the llama.cpp path does with `-ctk q8_0 -ctv q8_0`. Eager PyTorch
  with q8_0 Q, K and V is 4.1e-2 from eager float32 (28 of 32), and full mode is 5.8e-3 from that run
  (30 of 32). With `attention="cpu"` attention stays in float32 on the CPU.
- The logits of the card equal the simulator's bit for bit in all three modes (32 of 32 rows): each
  command ran on the simulator with `--save-logits FILE.npy` and on the card with `--expect FILE.npy`
  ([torch-backend.md](torch-backend.md) §2.3). In full mode every region output of the first forward
  equals the reference executor's bit for bit (`TSR_TORCH_VERIFY`).

```
hf_check.py MODEL_DIR --forward-only --tokens 32                 # matmul mode
hf_check.py MODEL_DIR --full-mode --attention cpu --tokens 32
hf_check.py MODEL_DIR --full-mode --tokens 32
```

Generation of 64 new tokens after a prompt of 38 tokens, greedy, with a Hugging Face static KV cache of
256 cells (`model.forward = tt.compile(model.forward)`, then
`model.generate(..., cache_implementation="static")`), measured with `sw/torch/examples/hf_generate.py`:

| Generation | Decode tok/s | Time per decode step | Launches per decode step | Device cycles per decode step | Time to the first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cached attention (the default) | 87.11 | 11.48 ms | 1 | 1.88 M | 124.6 ms |
| `kv_cache=False` | 57.63 | 17.35 ms | 48 | 1.91 M | 116.3 ms |
| Eager PyTorch on the host CPU | 14.35 | 69.70 ms | | | 106.4 ms |

- The decode rate is the inverse of the mean time between two new tokens after the first, over the 63
  decode steps of a generation. The time to the first token runs from the call of `generate` to the
  first new token. The time of a token is the time at which `generate` hands it to its streamer. The
  first generation of a process compiles and uploads the weights and is not timed. Each rate and time
  is the median of the timed generations: nine in three processes for cached attention (84.53 to 87.49
  tok/s), and six in two processes for each of the other rows (57.40 to 57.90 tok/s and 13.85 to 14.47
  tok/s).
- The launches and the device cycles of a decode step are the difference of the counters `rt_execs` and
  `rt_perf_cycles` between a generation of 64 and one of 2 new tokens, over the 62 steps between them.
- With cached attention a decode step is one region call and one launch, with two transfers to the
  device and one from it. Its 1.88 M device cycles are 9.4 ms at the core clock of 200 MHz. The other
  2.1 ms of a step are outside the launch: the host side (the generation loop of transformers, the
  compiled graph and the backend) and the transfers, which were not timed apart.
- With `kv_cache=False` the cache update and the attention over the cache run in float32 on the CPU and
  end the regions, so a decode step is 25 region calls and 23 matrix products.
- Eager PyTorch runs the same prompt, token counts and static cache without the backend, in float32
  with 8 threads on the host of Conditions. Its first token comes sooner than the device's for this
  prompt of 38 tokens. The gain of the device is in the decode steps.
- The llama.cpp path runs the GGUF Q8_0 file of the model (`qwen2.5-0.5b-instruct-q8_0.gguf` of
  Qwen/Qwen2.5-0.5B-Instruct-GGUF, sha256
  `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`) at 103.08 tok/s decode and 324.07
  tok/s prefill in the same session: `tg64`, which decodes 64 tokens from an empty context, and `pp38`
  of `llama-bench`.
- `hf_check.py --generate` passes on the card. Teacher forced with the 24 prompt tokens and the 8
  tokens that eager float32 generated, the logits of the 31 positions equal the simulator's bit for bit
  and equal the stateless full-mode forward of the sequence bit for bit, and every region output equals
  the reference executor's. KL(eager float32 || device) is 3.8e-2 in the mean with the same top token
  at 28 of 31 positions, and 5.6e-3 (29 of 31) against eager PyTorch with q8_0 Q, K and V.
- Conditions: torch 2.9.1+cu130, transformers 5.20.2, 8 threads, the model at revision
  `7ae557604adf67be50417f59c2c2f167def9a775` of Qwen/Qwen2.5-0.5B-Instruct, the extension of a build
  with `TSR_WITH_XRT=ON` named by `TSR_TORCH_EXT_DIR`, `TSR_DEVICE=xrt`, the Tesseract Core 1.2.1 image
  of Conditions below, and the firmware file of that build, Tesseract Basis 1.7.0 with the image id
  `6584228aef0efb00`. The forward and the generation ran in one session, one process after the other.
  The 1-minute load average at the start of a generation process was 0.49 to 1.36 for cached attention,
  2.88 and 2.91 for `kv_cache=False`, and 0.85 and 2.44 for eager PyTorch.

```
hf_generate.py MODEL_DIR --new 64 --reps 3                     # cached attention
hf_generate.py MODEL_DIR --new 64 --reps 3 --kv-cache off
hf_generate.py MODEL_DIR --new 64 --reps 3 --eager
hf_generate.py MODEL_DIR --new 2 --reps 3                      # also with --kv-cache off: the counters of a decode step
hf_check.py MODEL_DIR --generate --tokens 24 --gen 8
LLAMA_ATTN_ROT_DISABLE=1 llama-bench -m qwen2.5-0.5b-instruct-q8_0.gguf -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 38 -n 64 -r 3 -t 8
```

### Conditions

- Host: AMD Ryzen 7 9700X (8 cores, 16 threads), 14.7 GiB RAM, Linux 7.0.0-38-generic (Ubuntu 24.04),
  XRT 2.18.179 (2024.2). `-t 8`. The 1-minute load average at the start of the `llama-bench` runs of
  the first eight models was 1.0 to 3.8, and 0.6 for Muse Glimmer 1.5.
- Card: Alveo U200 with the shell `xilinx_u200_gen3x16_xdma_base_2` (platform 202110.1), PCIe Gen3 x16,
  32 GiB of DDR4 in four channels of 8 GiB (measured at open).
- Image: `tsr_u200_k4.xclbin`, sha256
  `7f1223a6dd51b3c3adebb187cf85c7b5f22b05afef521f7d34fa067956b1a2d4`, UUID
  `b35a35ad-1a16-d76e-ac75-d7ad01ea158f`. Core clock 200 MHz and RISC-V clock 100 MHz (the monitor's
  fit of the core clock against host time: 199.994 to 199.995 MHz). Tesseract Core 1.2.1 (capability
  1.0), `CAPS` 0x30121 (VU, ATT, GDN, MVM_DUAL, QACT_PIPE), `NUM_CH` 4, `T_MAX` 4, 128 lanes, `K_MAX` 32768.
- Firmware: `tsr-fw.elf`, sha256 `1ad40c7576684e81bf95e9002d92e2023229c9588c0c700b69eea1603e69d536`,
  Tesseract Basis 1.10.0 (ABI 1), image id `782c234898481650`, 29 kinds, kind table signature 0xd508.
  The measurements of Muse Glimmer 1.5 used the Basis 1.10.1 image, id `a3c64947719e2443`, except the klcheck
  run of the short prompts, which used 1.10.0.
- Software: this repository at commit 4e9194c for the first eight models, the depth runs of Qwen4 35B-A3B and the MTP section, Release
  build with `TSR_WITH_XRT=ON`, llama.cpp pinned at aa16847d7 (b13085) with
  `third_party/patches/0001-ggml-tesseract.patch`, `0002-gemma4-prune-inputs.patch`,
  `0003-qwen4-host-indexer.patch` and `0004-qwen4-kpool-input-names.patch`. The klcheck runs of Qwen4
  35B-A3B used the Basis 1.9.0 code (commit b14b2fc); commit 4e9194c gives the same logits on the card. The
  rates, the depth runs, the DFlash-2 section and the long klcheck run of Muse Glimmer 1.5 used a Basis 1.10.1
  build (commit 9d63a16), which also has `0005-dflash-layer-input-buffer.patch`.
- The numbers of the section PyTorch backend were measured with Tesseract Basis 1.7.0 on the Core 1.2.1
  image. Basis 1.8.0, 1.9.0 and 1.10.0 leave the code of the PyTorch backend and its runtime as it is. In one
  card session a generation of Qwen2.5-0.5B-Instruct (64 new tokens, cached attention) took 142.30 M device
  cycles with a build of the Basis 1.8.0 code and 142.34 M with Basis 1.7.0 (the median of three generations
  each), with the same text. With Basis 1.10.0 the same generation took 142.34 M cycles, as with Basis 1.9.0
  in the same session, with the same text.
  Basis 1.10.2 changes the PyTorch backend for PyTorch 2.16. These numbers were not measured again and keep their
  conditions (torch 2.9.1).
- Mode: full mode (`TSR_KINDS` unset), the dual weight stream on (`TSR_MVM_DUAL` unset), Tesseract Pivot on
  (`TSR_PIVOT` unset), Q8_0 KV cache, flash attention on. The chat run uses greedy sampling.
- Power: the card board power from the U200 sensors (`power1_input` of the hwmon node of the card's
  user function, 0.2 s interval), not the host's power. Idle power with no process on the card,
  as the mean of ten readings before each run, without the first readings that still show the run
  before: 37.0 W (36.6 to 37.2 W over the first eight runs), and 36.1 W for Muse Glimmer 1.5.

Environment of the runs: `TSR_DEVICE=xrt`, `TSR_XCLBIN=<tsr_u200_k4.xclbin>`,
`TSR_IMAGE=build/xrt/fw/tsr-fw.elf`, `LLAMA_ATTN_ROT_DISABLE=1`. The chat run adds `TSR_STATS=1` and
`TSR_MON_PERF_MS=0`. The second chat run of each model adds `TSR_PIVOT=0`, and the third chat run of
the Gemma 4 models adds `TSR_HEAD_SPLIT=0`.

```
build/xrt/bin/llama-bench -m MODEL -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -p 512 -n 64 -r 3 -t 8 -o jsonl

build/xrt/bin/llama-cli -m MODEL -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 --temp 0 -n 65 -t 8 \
    -sys "You are a helpful assistant." -p "Write a short story about a robot who learns to paint a sunset." \
    -st -rea off --simple-io --no-display-prompt
```

### Model files

The files are GGUF files as published. The sha256 sums are those of the files that were run.

- Qwen4 35B-A3B: `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` with its two other files,
  ggml-org/Qwen4-35B-A3B-GGUF, sha256 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`,
  `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` and
  `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7`. llama.cpp is given the first file.
- Qwen3.8 27B: `Qwen3.8-27B-Q8_0.gguf`, ggml-org/Qwen3.8-27B-GGUF, sha256
  `6bc9e7220d8400574fd62df25f04a961cb5cbb0d766cf0118c21c36c0059c35a`.
- Qwen3.5 9B: `Qwen3.5-9B-Q8_0.gguf`, unsloth/Qwen3.5-9B-GGUF, sha256
  `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`.
- Gemma 4 31B: `gemma-4-31B-it-Q4_K_M.gguf`, unsloth/gemma-4-31B-it-GGUF, sha256
  `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84`.
- Gemma 4 26B-A4B: `google_gemma-4-26B-A4B-it-Q8_0.gguf`, bartowski/google_gemma-4-26B-A4B-it-GGUF, sha256
  `1bb7fdb37fbd542ba972b3eb83ae87752bb9063aff560402e0e2f64235c85226`.
- Gemma 4 12B: `gemma-4-12b-it-Q8_0.gguf`, quantized by Unsloth (GGUF metadata), sha256
  `f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72`.
- Gemma 4 E4B: `gemma-4-E4B-it-Q8_0.gguf`, quantized by Unsloth (GGUF metadata), sha256
  `f8854aa4480df62585a279e7ca0a881554fc18a41c59c4f62642d16a2ae47012`.
- Gemma 4 E2B: `gemma-4-E2B-it-Q8_0.gguf`, unsloth/gemma-4-E2B-it-GGUF, sha256
  `605d3c2647d7c58c1e4b5375ccb5702acf94c2611b4c8d4877812f8fdd32d053`.
- Muse Glimmer 1.5 30B (Meta, Apache 2.0): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
  meta-models/Muse-Glimmer-1.5-30B-GGUF at revision `916bf4e6737f6e99751310a7d4c569f21da516aa`, sha256
  `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. All its matrices are Q4_K.
- Its DFlash-2 drafter: `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` of the same repository, sha256
  `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`.
