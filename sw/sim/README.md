# Simulator and references (`sw/sim`)

`sw/sim` is the oracle of the project. It holds two C11 libraries: `tsr_ref`, the numerics and layouts of the device
bit for bit, and `tsr_sim`, a model of the NPU core and of the control core that runs real firmware images. The ggml
backend, the transport, the tools, the RTL testbenches (through `ctypes`) and the firmware tests all call this code.
The numerics exist nowhere else. Where this directory and `docs/spec.md` disagree, the specification wins and the
simulator is fixed. Device cycles come from an informational cycle model, and nothing in the bit-exact contract depends
on them. Normative: [SW](../../docs/design/06-software-verification.md) §4 (simulator), §5 (trace format) and §10
(verification), [EX](../../docs/design/01-execution-model.md) §5 to §8, [VU](../../docs/design/02-vector-unit.md) §4 to
§6 and [AT](../../docs/design/03-attention-kv.md) §4 to §6.

`tsr_ref` (static, and `libtsr_ref.so` as `tsr_ref_shared`) is plain C11 compiled with `-ffp-contract=off
-fno-fast-math`: every f32 operation is a separately rounded IEEE binary32 operation, and it never touches MXCSR. It
does not depend on ggml. `tsr_ref.c` has the f32 operations with DAZ, FTZ and canonical NaN, the device weight layout
and repack, QA quantization (`tsr_qact`), the dot products and the fixed accumulation tree (`tsr_dot_row`).
`tsr_ref_math.c` has the vector unit's math (`EXPK`, reciprocal, `SIN`, `COS`, `GELU16`), exhaustive over all 2^32
inputs where the input space allows. `tsr_ref_vu.c` has `VOP`, `RED`, `ROPE`, `TOPK`, `SOP` and `DQROW`,
`tsr_ref_at.c` the KV plane layout, `KVST`, `ATTQK`, `ATTPV`, `ASMAX`, `AMASK`, `AMERGE`, `ANORM` and the composite
flash attention `tsr_ref_fa`, and `tsr_ref_gdn.c` the fused Gated DeltaNet op.

`tsr_sim` (static, and `libtsr_sim.so` as `tsr_sim_shared`) models the device: the core (`tsr_sim.c`: SPM, per-channel
DRAM, lazily mapped or file-backed with `TSR_SIM_DRAM_DIR`, the host CSR port with the firmware loader, launch queue,
completion ring and log ring, the units `LD`, `ST`, `QACT`, `MVM`, `FENCE` and the PERF counters), the queue model
(`tsr_q.c`: the issue port and FIFO, the dispatcher and checker with the error order of EX §8.1, one in-order queue
per unit with tickets and dependencies), the vector and attention units (`tsr_vu.c`, `tsr_at.c`: decode, dispatch
checks and a cycle model, with every numeric result a call into the reference files), the control core (`tsr_rv.c`
and `tsr_bus.c`: an RV32IMC + Zicsr + Zifencei interpreter of Ibex with the firmware bus profile, a test profile
for riscv-tests, and the ELF loader), the race detector (`tsr_race.c`: vector clocks over the units, the RISC-V and
the host, reporting races on SPM bytes, DRAM beats and `s` registers and `SPM_STALE`, a launch that reads SPM it did
not write), traces (`tsr_trace.c`: reading, writing, validation, capture and replay with the comparisons of SW §5.4),
and the debug models (`tsr_dm.c`, `tsr_dbg.c`: a behavioral riscv-dbg module and the tile-level debug blocks of DB).
The optional parts are CMake snippets (`units`, `rv`, `race`, `trace`, `dm`, `dbg`, and `ref_math`, `refvu`, `refat`,
`refgdn`), `-DTSR_SIM_SKIP_SNIPPETS="race;dbg"` leaves some out, and every subset builds. `include/tsr_sim.h` is the C
API (`tsr_sim_create_opts`, `tsr_sim_csr_read` and `_write`, `tsr_sim_advance`, `_now`, `_run_until_idle`, DRAM access
and test hooks that push tile ops as the control core would), and `tsr_tables.h` is generated from
`sw/tables/tsr_tables.py` (checked by the ctest `tables_check`).

## Time, schedules and determinism

Time is one clock in core cycles (`MTIME`). Nothing moves unless the caller advances time: `tsr_sim_advance(sim,
max_cycles)` runs the model until a host-visible event (a completion record, log words, the RISC-V halted or
trapped, a reset finished, the queues idle) or the budget ends. Ties are broken by (time, event kind, unit,
sequence), so a run is reproducible. A wait loop of the firmware is fast-forwarded to the next event and `WFI` jumps to
the next interrupt, so poll counts are not architectural. `TSR_SIM_SCHED` picks the schedule: `fixed` (default; op
durations from the cycle model, a 2-cycle issue crossing, no lag on the RISC-V-side copies of `DONE_SEQ`, credits,
`QSTATUS` and error records) or `random:<seed>[,<min>,<max>]` (every op duration is multiplied by a factor drawn from
`[min, max]`, default 0.25 to 4, crossings take 2 to 8 cycles, the RISC-V cost of each instruction varies by one cycle
and its copies lag the core).

A program is valid when it is race-free and, under every schedule, the per-unit op streams (words, flags, dependencies
as relative tickets), the completion records r0 to r6, the RISC-V's SPM stores and the final written DRAM and SPM
lines are the same (SW §4.7). The tests run the fixed schedule and seven random ones with the race detector fatal.
Poll counts, `MTIME`, `PERF`, record word r7 (duration), completion records (REC) and the log are never compared.

## MVM cycle model and the dual weight stream

An MVM takes `64 + T * QA_LINES` cycles plus the weight phase, the largest number of weight beats of any channel (one
beat per cycle and channel). With `CAPS.MVM_DUAL` (bit 16: the core has two weight streams per channel,
[`docs/rtl-mvm.md`](../../docs/rtl-mvm.md) §15) and the run-time enable on (`TSR_MVM_DUAL`, default on), a weight MVM with
`T <= T_MAX / 2` reads each channel as two streams: the channel's `rows_c` rows split into `ceil(rows_c / 2)` rows and
the rest, and the weight phase is `max_c ceil(rows_c / 2) * ROW_BEATS`. `TSR_SIM_MEM_RATE=<r>` bounds the memory: a
channel delivers at most `r` weight beats per cycle, so its weight phase is at least `beats_c / r` (unset: unbounded,
which is the ideal memory of the first formula). Attention ops and `T > T_MAX / 2` keep one stream. Results never depend
on any of it. `TSR_SIM_CARD=k4dual` (`sw/transport`) is the card configuration with the dual weight stream, and with the memory rate 1.4 unless `TSR_SIM_MEM_RATE` is set.

## QACT cycle model and the scale pipeline

A QACT op of T tokens of K elements takes `17 * T * (K / 256) + 72` cycles for A256 and `16 * T * (K / 32) + 44` for A32: the
A32 block scales come from two serial dividers, 16 cycles a block. With `CAPS.QACT_PIPE` (bit 17: the core computes the A32 block
scales in a pipeline, `docs/rtl-core.md` §8.1) an A32 op takes `T * (2 * b + 2 * ceil(b / 16)) + 53` cycles for `b = K / 32`
blocks per token: 2 cycles a block, 2 more for every D line (16 blocks, and the end of a token) and the fill. The formula is the
unit's run time on the RTL for K from 32 to 32768 and T up to 8 (`tb/qact`). A256 does not depend on the bit.
Results never depend on it. `tsr_sim_caps_implemented()` does not include the bit, so a simulator that takes every implemented
capability keeps the divider timing. `TSR_SIM_CARD=k4qpipe` (`sw/transport`) is `k4dual` with the bit, and with
`TSR_SIM_GDN=1` the card image.

## Environment

`TSR_SIM_SCHED` as above. `TSR_SIM_RACE=off|report|fatal` is the race detector (`off` by default for model runs, and
the ctests that run firmware or queue programs set `fatal`). `TSR_SIM_RV_CORE=maxperf|small` is the Ibex cycle table
(timing only, CC-34) and `TSR_SIM_RV_RATIO` the ratio of the control-core clock to the core clock, 0.05 to 4 (default
166.7 / 276.3). `TSR_SIM_LOG=stderr|<file>` logs queue events and one line per `tsr_sim_op`, and with the prefix `rv,`
one line per retired RISC-V instruction and with `w,` the eight words of every push (`TSR_SIM_LOG=rv,stderr` is the
quickest way to see what the firmware does). `TSR_SIM_VU_TIMING=u200|k4|F,E,B,P` sets the VU lanes of the cycle model
(16 / 16 / 8 and no lane pipe by default, `k4` is the release image's 8 / 8 / 4 behind two lane-pipe stages; timing
only, SW-80). `TSR_MVM_DUAL=0|1` and `TSR_SIM_MEM_RATE=<beats>` are the dual weight stream of the cycle model (below), and the
`CAPS` bit `QACT_PIPE` selects the A32 model of QACT.
`TSR_TRACE=<dir>` dumps one trace per launch. `TSR_SIM_THREADS` (1 to 64) sets the MVM worker threads:
the library default is 1, the `sim` and `mock` transport kinds default to `min(online CPUs, 8)`, `tsr-numcheck` to 4,
and results do not depend on it. `TSR_REF_MATH_FULL=1` enables the exhaustive `ref_math_*_full` tests. The variables
that configure the simulated core behind the `sim` transport (`TSR_SIM_TMAX`, `_CH_GIB`, `_DRAM_DIR`, `_VU`, `_GDN`,
`_CARD`, `_ATT_LOCAL`, `_MVM_LOCAL_*`) are in [`sw/transport/README.md`](../transport/README.md). A value that does not
parse makes `tsr_sim_create_opts` fail with a message, and a field of `tsr_sim_opts` that is set wins over the
variable.

The counter-ageing hooks are for tests and are internal: `tsr_sim_int.h` ("Counter ageing"), no public header and no environment
variable. The dispatcher judges a ticket more than 2^27 pushes past its unit's clear point as stale (CC §8.3), and a test cannot push
that many entries. `tsr_q_test_config` starts the counters of unit `u` (and its clear point) at `v` and the push index at `p`, adds `n_u`
pushes to every present unit `u` (units 0 to 5 in order, no QCLEAR, no error) at the first launch push from the `L`-th on that finds the
units idle and the control core waiting, or before every launch. `tsr_q_test_unapplied` counts the skips that were never applied. The
debug model follows the push index (its history of the skipped pushes stays empty). A value that does not parse, or a count for an absent unit, is refused.

## Use and test

`TSR_DEVICE=sim` (the default) opens the simulator in-process behind the core CSR port, and `TSR_DEVICE=mock` puts it
inside a model of the `ap_ctrl_none` platform adapter with fault injection, so the host stack, the backend and the
tools see the same register protocol as on a card. `libtsr_ref.so` and `libtsr_sim.so` serve Python through `ctypes`
(`ref_math_np`, `ref_vu_np`, `sw/tools/numcheck.py`). `tsr-trace-replay`, `tsr-trace-gen` and `tsr-trace-conv` replay,
write and convert trace directories ([`traces/README.md`](../../traces/README.md)).

`ctest --test-dir build/dev -N` lists the tests. By prefix: `tables_*` (generated headers equal their source),
`ref_math_*` (the VU's math against double libm and an independent numpy model, bit for bit; `*_full`, label `slow`,
covers all 2^32 inputs), `ref_*` (layouts, f32 primitives, QA quantization against ggml, dot products, the VU, AT, GDN
and MoE-router references against numpy models and ggml-cpu), `sim_*` (CSR port, loader, rings, checker order,
dependencies, errors, every VU and AT op, schedules, the race detector, the debug models, trace capture and replay;
several with UBSan variants), `trace_v2_roundtrip`, and `rv_*` (label `rv`: the interpreter against hand-encoded
sequences, the GNU assembler, riscv-tests, riscv-arch-test and random programs, in lockstep against Spike). The
Spike-based tests need the pinned tools of `sw/ctrl/tools/install-toolchain.sh` and report "Skipped" without them,
`-DTSR_SPIKE=<path>` and `-DTSR_RISCV_TOOLS=<prefix>` point the harness (`sw/sim/tests/rvtests/`) at another
install, and `rv_random_long` needs `TSR_RV_RANDOM_LONG=1`.

Limits. Unit busy times follow simple formulas in `tsr_sim.c`, `tsr_vu.c` and `tsr_at.c`, and the RISC-V cost follows
a fixed table. Effects of an op are applied atomically at its modeled completion time, which is invisible for
race-free programs, and the race detector rejects the others. The debug-module model does not model the debug ROM
(DB-18). `VMASK` has no handler and completes `ILLEGAL_OP`. Ibex facts that are not checked against the vendored RTL
are marked *confirm* in `tsr_rv.c`.
