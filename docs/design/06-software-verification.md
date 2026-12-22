# SW: software stack, firmware SDK, simulator and verification

Area SW owns everything that is not RTL: the ISA simulator (the bit-exact oracle), the C references, the
firmware SDK and runtime that run on the RISC-V control core, the firmware kernels and the graph executor, the
host stack (transport, ggml backend, `tsr_rt`, PyTorch, tools), the trace format, the version scheme and the
verification method. The decisions D1–D6, D12 and D14–D18 ([spec](../spec.md) §16) are fixed. Decisions SW-1 to
SW-102 are in §13. Numbers marked estimate are design figures.

---

## 1. Scope and summary

- Simulator. `sw/sim` holds an in-house RV32IMC + Zicsr interpreter (`tsr_rv`, with Spike as its oracle in
  tests only), an event-driven model of the issue queues on the core-cycle time base (fixed or random
  schedules), a vector-clock race detector, the VU and AT op semantics, and `tsr_ref_math.c`. The host starts
  work only through the launch queue and completion ring (D14).
- Trace format. One directory per launch: the firmware image (by id), the launch descriptor, DRAM init and
  expect regions, the DONE record, per-unit ticket records, and the pushed op stream in push order
  (`ops/push.bin`) with relative tickets. Tile-only traces replay through the standard `replay` kernel, so
  they also run on the card without host access to the issue port (D15).
- Firmware. `sw/ctrl` is a freestanding C++20 SDK: crt0, linker script, a runtime that implements EX's launch
  contract R1–R10 (EX §4), traps and panic per DB §6.3, binary logging per DB §6.1, a kernel table and the
  tile and VU header library. The base kernels are `graph` (the op-list executor), `selftest` and `replay`.
- Graph execution. The ggml backend turns each split into a pre-resolved op list in DRAM (§7.2) and launches
  `graph` once; what the list holds depends on the execution mode ([design/README.md](README.md) §2), and in full mode
  mode one decode token is one launch (§8). The host computes the dependencies between ops; the firmware maps them to tickets and
  issues ahead, so units overlap (D3).
- Host. EX's transport API (EX §10) with one protocol layer over every kdev: `sim` (in process), `mock`,
  `vkernel` and `xrt` (`ap_ctrl_none` with polling).
- Versions. Four numbers (capability, Basis version, Basis ABI, kind numerics revision) identify what runs
  (§6.9).
- Toolchain. The RISC-V compiler is the xPack `riscv-none-elf-gcc`; Spike and dtc are built from source; all in
  user space (§9.6).
- Pass criteria. The criteria of each execution mode ([design/README.md](README.md) §2) are in §10.4.

---

## 2. Host interface (D14, D16)

The host starts work only through EX's launch queue and completion ring (§6.4); the transport API is load,
launch and wait (§9.1). Tile ops are issued by firmware: their address fields are immediates and ra, rb, rc and
rd must be 0 ([spec](../spec.md) §11), tiling is in `plan.hpp` (shared by host and firmware), and op lists live
in the OPL region (§7.2).

---

## 3. Repository layout (software)

```
sw/
├── tables/                  # tsr_tables.py: the single table source (EX-30); gen_tables.py: the generator
├── sim/                     # libtsr_sim, libtsr_ref (C, host only)
│   ├── include/             # tsr_isa.h (+ generated tsr_tables.h), tsr_ref*.h, tsr_sim.h, tsr_rv.h, tsr_bus.h,
│   │                        # tsr_dm.h, tsr_dbg.h, tsr_race.h, tsr_trace.h
│   ├── tsr_ref.c            # references: fp helpers, layouts, QACT, dot products, dequant
│   ├── tsr_ref_vu.c, tsr_ref_at.c, tsr_ref_math.c, tsr_ref_gdn.c   # VU, AT, approximate-math, GDN references
│   ├── tsr_sim.c, tsr_q.c   # core state and host CSR port, loader, rings, tile units; issue port, dispatcher,
│   │                        # checker, queues, tickets, SYNC, errors, time base
│   ├── tsr_vu.c, tsr_at.c   # VU and AT unit semantics: checks, extents, execution, cycle models
│   ├── tsr_rv.c, tsr_bus.c  # RV32IMC+Zicsr interpreter; RISC-V address map and MMIO
│   ├── tsr_dm.c, tsr_dbg.c  # debug module model (DB §9.1's DMI profile); DB simulator models
│   ├── tsr_sched.c, tsr_race.c, tsr_trace.c   # schedules; race detector and SPM_STALE; trace read, write, replay
│   └── tests/
├── ctrl/                    # firmware SDK (RISC-V), separate CMake project (ExternalProject)
│   ├── cmake/, include/tsr/ # toolchain file, .note.tsr; kernel, mmio, vu, at, plan, opl, log, rt, exec headers
│   ├── rt/                  # crt0.S, link.ld, runtime.cpp, trap.cpp, log.cpp, libc.cpp
│   ├── kernels/             # graph.cpp (executor), k_*.cpp (kinds), selftest.cpp, replay.cpp
│   ├── host/, ref/, tests/  # tsr-elf and the host build of the kernels (§6.8); C++ references and opl_ref (the op-list
│   │                        # executor on the host, §9.4); fw_* ctests
│   └── tools/               # tsr-elf/, install-toolchain.sh (§9.6)
├── transport/               # tsr_transport (C API), protocol layer, kdevs: sim, mock, vkernel, xrt
├── ggml-tesseract/          # backend: weights, tsr-opl.* (op-list builder), tsr-build.* (lowering), tsr-rec.*, tsr-kinds.* (record
│                            # and per-kind encoders, no ggml), tsr-kvbuf.*, tsr-msum.*, tsr-pivot*.* (graph scheduler, PV)
├── rt/, torch/              # tsr_rt on op lists (linear and graph API); PyTorch above tsr_rt
└── tools/                   # tsr-selftest, tsr-trace-*, tsr-log, klcheck, numcheck, tsr_bw, tsr-dbg, tsr-prof, tsr-top, tsr-mtp
```

`third_party/` holds no RISC-V tool sources. The toolchains live outside the repository (§9.6), and their
versions are recorded in `docs/design/toolchain.lock`.

---

## 4. Simulator

### 4.1 Model overview

The simulator is one C library, linked into the backend, the tools and the tests. It models the core (core
clock domain: SPM, per-channel DRAM, the host CSR port of EX §5 with the LQ, LCQ and log rings, `Q_*`, PERF and
DMI, the dispatcher, the checker, the unit queues, and the units DMA, QACT, MVM and VU with AT's ops on them,
plus SYNC) and the control core (RISC-V clock domain: `tsr_rv`, ITCM and DTCM, the control window, the core
window, the SPM window and the debug module).

Functional results come only from the C references (`tsr_ref*.c`; [spec](../spec.md) §22, rule 3). An op's
effects (SPM and DRAM writes, scalar-register writes) are applied atomically at its modeled completion time.
For race-free programs this choice is invisible.

### 4.2 RISC-V model `tsr_rv` (SW-1)

- ISA: RV32IMC + Zicsr + Zifencei, M-mode only (CC's configuration). An unimplemented encoding or CSR raises an
  illegal-instruction trap (`mcause` 2, `mtval` = the instruction bits). `fence.i` flushes nothing (there is no
  cache); it costs what a jump costs. A misaligned load or store is split into two aligned accesses in address
  order, like Ibex, and is not atomic; if the second half faults, the trap reports the original address.
- CSRs: exactly CC's list for the pinned Ibex configuration: `mstatus`, `misa` (read only), `mie`, `mip`,
  `mtvec` (vectored only: MODE reads 1, base 256-byte aligned), `mscratch`, `mepc`, `mcause`, `mtval`,
  `mcycle[h]`, `minstret[h]`, `mcountinhibit`, `mhpmcounter3-31[h]` and `mhpmevent3-31` (read 0), `mvendorid`,
  `marchid`, `mimpid`, `mhartid`, `tselect`, `tdata1-3` (2 execute triggers), `dcsr`, `dpc`, `dscratch0-1`
  (debug mode only).
- Interrupts: `irq_fast[0..5]` and `irq_timer`, vectored at `mtvec` + 4 × cause. WFI wakes on
  (mip & mie) not 0 whatever `mstatus.MIE` is.
- Bus: the CC address map (CC §4.1). An unmapped access raises an access fault (instruction 1, load 5, store
  7). The register semantics are CC's and EX's (issue port, credits, `ISSUE_PIDX`, `DONE_SEQ`, error records,
  `QCTRL`, `QSTATUS`, `WAIT_*`, the LQ, LCQ and log registers of EX §4.5, `MTIME`), including the core-window
  rules (CC §5.3) and the SBA refusals (CC §4.3).
- Test bus profile (used only by `rv_isa`, `rv_arch`, `rv_random` and riscv-arch-test, never by firmware): RAM
  at 0x8000_0000 (size from the ELF), HTIF `tohost` and `fromhost`, signature dump. riscv-tests `-p` and
  riscv-arch-test link at 0x8000_0000 and end through HTIF, and Spike puts its debug module at 0x0 and its boot
  ROM at 0x1000, which overlaps CC's ITCM; the firmware profile is CC §4.1. Random lockstep programs are placed
  at 0x8000_0000 in both Spike and `tsr_rv`.
- Timing (schedule only, never architectural): two cycle tables, one per Ibex configuration of CC §3.2
  (`tsr_rv.h`: `TSR_RV_CPI_MAXPERF`, `TSR_RV_CPI_SMALL`), selected by `TSR_SIM_RV_CORE` = `maxperf` (default,
  CC-34) or `small`. Bus latencies are in `tsr_bus.h`: the control window 3 RV cycles; the core window and the
  SPM bridge cross into the core domain; a line-buffer hit 1. `tsr_sched.c` varies the CPI and the handshake
  crossings under random schedules. The RV-to-core clock ratio comes from `TSR_SIM_RV_RATIO`.
  `tsr_rv_get_stats` counts instructions and cycles per class for the perf harnesses.
- Debug hooks: halt, resume, step, abstract register access, program buffer and triggers come from `tsr_dm.c`,
  which implements area DB's module contract, so GDB over the DMI window works against `TSR_DEVICE=sim`.

### 4.3 Core model

`tsr_q.c` implements the issue rules of EX §7–§8 and CC §7–§9 exactly: credits, tickets {unit, seq 28 b},
`ISSUE_PIDX`, up to 2 deps, SYNC NOP, FENCE and QCLEAR, QABORT, hold sources (with DB's hard hold, CC §9.2),
checks at dispatch in EX's order (ILLEGAL_OP → BAD_DEP → BAD_FMT → K_RANGE → T_RANGE → OPERAND → SPM_RANGE →
DRAM_RANGE), poisoned entries, error state at the head, invariants I1–I3, and per-unit error records with push
indices. Queue depths, unit ids and the opcode to unit map come from the generated table and the config.

The unit code paths in `tsr_sim.c` (LD, ST, QACT, MVM and their checks) start when the queue head starts entry
e. VU and AT ops are in §4.5. The host CSR port serves EX's map (EX §5): `CTRL` and `STATUS`, the loader with
receive CRC and VERIFY, `RV_BOOT`, the LQ, LCQ and log rings and watermarks, `SOFT_RESET` (EX §8.5, CC §12.2),
PERF, `Q_*`, `SREG`, the DBG block (`tsr_dbg.c`) and DMI (`tsr_dm.c`). Reads have no side effects except EX's
PERF LO snapshot ([spec](../spec.md) §21, CSR reads while running).

### 4.4 Scheduler and time base (SW-2)

- Time is in core cycles (u64). The event kinds are unit-op completion, dispatcher crossing, RISC-V progress
  (RV cycles × ratio), the LQ, LCQ and log crossings, and the `MTIMECMP` timer. Ties are broken
  deterministically by (time, event-kind priority, unit id, sequence).
- `TSR_SIM_SCHED`: `fixed` (default): op durations come from the cycle model, the issue-FIFO crossing takes 2
  cycles, and the RISC-V-side synchronized copies (`DONE_SEQ`, credits, `QSTATUS`, error records, interrupt
  levels) show the core state without lag. `random:<seed>[,<min>,<max>]`: every op duration is multiplied by a
  factor drawn uniformly from [min, max] (default 0.25–4); crossings take 2–8 cycles; the RV CPI of each
  instruction varies by ±1 cycle. The generator is `xoshiro128**`, seeded from `<seed>`.
- Fast-forward. WFI jumps to the next event that sets a pending, enabled interrupt. A spin also jumps: the same
  timing-dependent register (`DONE_SEQ[u]`, `ISSUE_CREDIT`, `QSTATUS`, `LQ_AVAIL`, `LCQ_FREE`, `LOG_FREE`) read
  4 times in a row with an unchanged value and no store, push or other MMIO access in between. The hart then
  jumps to the next event that changes any of these registers. Poll counts are therefore not architectural,
  which the determinism rules already require (§4.7).
- Host interaction: `tsr_sim_advance()` runs until a host-visible event (an `LCQ_WR` change, log words, RV
  halted or trapped, `RV_RESET_DONE`, `SR_BUSY` falling, a `QIDLE` change) or until a cycle budget runs out.

### 4.5 Device op semantics and references

| Ops | Semantics source | Reference code | Simulator |
|---|---|---|---|
| LD, ST, QACT, MVM, NOP, FENCE | [spec](../spec.md) §11 and §21 | `tsr_ref.c` | register fields must be 0; END, LI, ADDI, CALL and opcodes 0x04–0x09 are ILLEGAL_OP |
| VOP (including GELU-tanh, GELU16, GEGLU16, TANH), RED (segmented, post RCP and RMS), ROPE (angle recurrence), TOPK, SOP, DQROW, GDN | VU §5–§6 and §7.12 (base: spec §9 and §11) | `tsr_ref_vu.c` (ops), `tsr_ref_math.c` (approximations), `tsr_ref_gdn.c` | `tsr_vu.c`. TOPK and DQROW exist in the simulator only; VMASK is not implemented |
| KVST, ATTQK, ATTPV, ASMAX, AMASK, AMERGE, ANORM | AT §5–§6 (vector ops executed by the VU, VU §5.11) | `tsr_ref_at.c` (AT §13.1) | `tsr_at.c` |
| QCLEAR, QABORT, hold control entries | area EX | `tsr_q.c` | `tsr_q.c` |

Cycle models (SW-80). The durations of the ops are estimates, not part of the bit-exact contract, but the RTL
benches time them and the card's trace writer reports them (DB §8.3), so the models follow what they show.
`tsr_vu.c` and `tsr_at.c` take the VU's lanes from `tsr_sim_opts.vu_timing` (`TSR_SIM_VU_TIMING`: `u200`, the
default, 16 / 16 / 8 lanes and no lane pipe; `k4`, the release image's 8 / 8 / 4 lanes behind two lane-pipe
stages; or `F,E,B,P`) and charge the cycles of an op that waits for the one before it as the RTL unit takes
them (VU §7.9, §7.13). QACT takes 16 cycles per 32-block of an A32 vector and 17 per 256-block of an A256 one,
plus 44 and 72. With `CAPS` bit 17 (`QACT_PIPE`, the A32 block scales from a pipeline instead of the dividers) an A32 op of
T tokens of b = K / 32 blocks takes `T * (2 * b + 2 * ceil(b / 16)) + 53` cycles: 2 per block, 2 more for every D line (16
blocks and the end of a token), and the fill. The formula is the unit's run time on the RTL for K from 32 to 32768 and T up
to 8 (`tb/qact`); A256 does not depend on the bit. A store takes its lines plus 110 cycles (54 up to 8 lines) and an MVM starts 144 cycles before
its first weight beat counts. `TSR_SIM_CARD=k4full` sets the card configuration: `T_MAX` 4, no local-intermediate
and no GDN `CAPS` bits (`TSR_SIM_GDN=1` adds the GDN op of the release image), VU `k4`, `clk_rv` at half the core
clock. `TSR_SIM_CARD=k4dual` is the same with `CAPS` bit 16, the dual weight stream ([rtl-mvm.md](../rtl-mvm.md) §15).
`TSR_SIM_CARD=k4qpipe` is `k4dual` with `CAPS` bit 17: with `TSR_SIM_GDN=1`, the image of `tsr_u200_k4`. `k4dual` and `k4qpipe` bound the memory rate
of the MVM model to 1.4 weight beats per cycle and channel, what the card delivers (SW-141; `TSR_SIM_MEM_RATE` overrides it). The unit tests
`sim_vu` and `sim_at` hold numbers the RTL unit produces at both lane configurations; `tb/vu/test_vu_timing.py`
times op shapes on the RTL unit and compares them with the model (opt-in), and `sw/tools/trw_vs_sim.py`
compares a card run with a simulator run op by op ([prof-dbg.md](../prof-dbg.md)). The model charges every op
as if it waited for the one before; the RTL overlaps independent ops (VU §7.8), so a stream of small
independent ops is overcharged.

`tsr_ref_math.c`. Area VU fixes each algorithm: range reduction, polynomial or table, the coefficients as f32
bit patterns, and the evaluation order. SW implements the file under these rules:

1. Every f32 operation is a call to `tsr_fadd`, `tsr_fsub`, `tsr_fmul` or `tsr_fdiv` (DAZ, FTZ, canonical NaN,
   [spec](../spec.md) §21, FTZ decision point). Everything else is integer bit manipulation. No libm, no
   `float` operators, built with `-ffp-contract=off`.
2. The API takes and returns `float` and is pure:

   ```c
   float tsr_m_expk(float v, unsigned kappa);   // EXPK(v, κ), VU §6.3 (κ = P1, N1, N2, NG)
   float tsr_m_exp(float x);                    // EXPK(x, P1)
   float tsr_m_sigmoid(float x);                // RC(FA(1, EXPK(x, N1)))
   float tsr_m_silu(float x);                   // FM(x, RC(FA(1, EXPK(x, N1)))), VU §6.5
   float tsr_m_gelu_tanh(float x);              // VU §6.5
   float tsr_m_gelu16(float x);                 // ggml-CPU-compatible fp16 form, VU §6.5
   float tsr_m_tanh(float x);
   void  tsr_m_sincos(float t, float *s, float *c);  float tsr_m_sin(float t);  float tsr_m_cos(float t);
   ```

   The names are VU's (VU §6.1). There is no RECIP_APPROX: every reciprocal is `tsr_frecip`.
3. The same file compiles for RV32 (soft-float libgcc is never needed, because the `tsr_f*` helpers are what
   get called) and for Python ctypes (cocotb).
4. Each function's verification is in §10.1 (SW-23).

### 4.6 Race detector and the launch-stateless rule (SW-3, SW-4)

- Happens-before: vector clocks over the agents {each unit, the RISC-V, the host}. The edges are queue order,
  dependencies, RISC-V program order, a RISC-V push after a completed store, the RISC-V observing a completion
  (a `DONE_SEQ` read, the WAIT interrupt), FENCE and QCLEAR, and the launch protocol (EX §2.3): a host DRAM
  write completed before `LQ_PUSH` of launch s happens before every op of s (H1); every op of s happens before
  the host's read of s's answer record and everything the host does after it (H2).
- Access sets per op come from its operands (VU and AT ops from their documents). RISC-V SPM accesses are
  tracked per byte. Issue-bank scalar registers are tracked as 16 locations.
- Launch-stateless rule (SW-4): a launch's observable results depend only on (image, descriptor args, DRAM
  contents). The detector reports `SPM_STALE` when an op or the RISC-V reads an SPM line that nothing wrote
  since the runtime popped the descriptor. Dependence on DTCM state left by an earlier launch has no mechanical
  check; it is caught by the trace round trip (§10.1): every captured launch trace is replayed on a freshly
  booted simulator and must match.
- `TSR_SIM_RACE=off|report|fatal`. ctest uses `fatal`. Model runs default to `off` (the detector costs a
  factor of 2–3).

### 4.7 Determinism (what is bit-exact)

A program (image + descriptor args + DRAM inputs) is valid if it is race-free and the following are the same
under every schedule: the per-unit op streams (words, push flags, deps as relative tickets); the LCQ records
(r0–r6; r7 DURATION is timing); the RISC-V's SPM store stream; the final written DRAM and written SPM lines.
The check runs at least 8 schedules (`fixed` + 7 random seeds) and compares all four. RTL and the card
reproduce the expect DRAM regions, the DONE record (r0–r6), the per-unit completion counts and the per-unit
error records. Never compared: poll counts, `MTIME`, `PERF_*`, record word r7, completion records (REC) and
log content.

Firmware rule (SW-30): no value read from a timing-dependent register (`DONE_SEQ`, credits, `QSTATUS`,
`MTIME`, `LQ_AVAIL`, `LCQ_FREE`, `LOG_FREE`) may influence pushed words, deps, SPM stores or records. Such
values may only end a wait loop. `ISSUE_PIDX` and `ISSUED_SEQ` are not timing-dependent (only the RISC-V's own
pushes move them). The error records (`ERR_CODE`, `ERR_SEQ`, `ERR_INFO`, `ERR_W0`, `ERR_PIDX`) are exact for
every entry covered by a done ticket (CC I2), so after a join they may decide RET and records
(`tsr::first_error`, `error`, `err_units`, the runtime's R7); `QSTATUS`'s error bits are a separately
synchronized level that I2 does not order with `DONE_SEQ`, so they may only end waits or make the
STOP_ON_ERROR decision (§7.3). One credit value is exact: under QHOLD, after `Q_DEPTH[u]` pushes to a unit
whose queue was empty when the hold took effect, none of which can complete without running, credit(u) is 0
(CC §7.3); `selftest` id 10 relies on it. This holds by construction for every kernel in §7.

At the llama.cpp level, the same image and the same inputs give bit-identical logits on `sim`, `mock`,
`vkernel` and `xrt`.

### 4.8 C API and the register table

The register and encoding table `sw/tables/tsr_tables.py` (plain Python data, no dependencies) is the single
source (EX-30). One generator (`sw/tables/gen_tables.py`) produces from it the RTL package
(`rtl/core/tsr_tables_pkg.sv`), the C header (`sw/sim/include/tsr_tables.h`, included by `tsr_isa.h`), the
firmware headers (`sw/ctrl/include/tsr/{mmio,vu,at}.hpp`) and the Python module for cocotb
(`tb/common/tables.py`), with `--check` in lint. EX, CC, DB, VU and AT own the table rows; SW owns the
generator.

The simulator API is `sw/sim/include/tsr_sim.h`: `tsr_sim_create(cfg, opts)` with `tsr_sim_opts` (`dram_dir`,
`threads`, `sched`, `rv_ratio`, `race`, `log`), `tsr_sim_csr_read` and `_write` (the EX §5 map: CSRs, rings,
`Q_*`, DBG, DMI), `tsr_sim_advance(max_cycles)` returning the host-visible event bits (`TSR_SIM_EV_LCQ`, `_LOG`,
`_HALT`, `_RESET`, `_QIDLE`, `_BUDGET`), `tsr_sim_dram`, `tsr_sim_spm`, `tsr_sim_now`, launch capture
(`tsr_sim_capture_launch`, `_take`), race reports, and the RISC-V debug view. The test hooks `tsr_sim_push`
(an `ISSUE_PUSH` returning the ticket), `tsr_sim_qctrl` and `tsr_sim_run_until_idle` are never reachable through
`tsr_transport` (D15, SW-19), and neither are the counter-ageing hooks of SW-144 (`tsr_q_test_*` in `tsr_sim_int.h`; no
environment variable reaches them). `tsr_config` includes `itcm_bytes`, `dtcm_bytes`, `ctl_id` and the queue depths.

### 4.9 Environment (simulator and `sim` transport)

| Variable | Values | Default |
|---|---|---|
| `TSR_SIM_SCHED` | `fixed`, `random:<seed>[,<min>,<max>]` | `fixed` |
| `TSR_SIM_RV_RATIO` | F_RV / F_CORE, 0.05–4 | 0.5 |
| `TSR_SIM_RV_CORE` | `maxperf`, `small`: the Ibex cycle table (§4.2, CC §3.2; timing only) | `maxperf` |
| `TSR_SIM_VU_TIMING` | the VU's lanes in the cycle model: `u200` (16 / 16 / 8, no lane pipe), `k4` (8 / 8 / 4, two lane-pipe stages) or `F,E,B,P` (§4.5, SW-80; timing only; CFG3 reports the EXP and back lanes) | `u200` |
| `TSR_SIM_CARD` | `k4full`: the card configuration in one variable: `T_MAX` 4, none of the local-intermediate and GDN `CAPS` bits, `TSR_SIM_VU_TIMING=k4`, `TSR_SIM_RV_RATIO` 0.5; `k4dual`: the same with `CAPS` bit 16, the dual weight stream; `k4qpipe`: `k4dual` with `CAPS` bit 17, the pipelined A32 scales of QACT (with `TSR_SIM_GDN=1` the image of `tsr_u200_k4`); `k4dual` and `k4qpipe` also set `TSR_SIM_MEM_RATE` 1.4 (SW-141); the single variables still override (`sim` transport) | off |
| `TSR_SIM_QACT_PIPE` | 1 sets `CAPS` bit 17 (QACT computes the A32 block scales in a pipeline), 0 clears it; read after `TSR_SIM_CARD`; timing only (§4.5, SW-80) | the preset's, else the simulator's `CAPS` (clear) |
| `TSR_SIM_GDN` | 1: the image has the fused GDN op (`CAPS` bit 8, the release image); 0: the composed GATED_DELTA_NET path | the simulator's `CAPS` |
| `TSR_SIM_RACE` | `off`, `report`, `fatal` | `off` (ctest: `fatal`) |
| `TSR_SIM_LOG` | `stderr` or a file, optional prefixes `rv,` (RV retire lines) and `w,` (the eight words of every push): push, start and done events | off |
| `TSR_SIM_THREADS`, `TSR_SIM_DRAM_DIR`, `TSR_SIM_TMAX`, `TSR_SIM_CH_GIB` | MVM worker threads, file-backed DRAM, `T_MAX`, channel size | |
| `TSR_TRACE` | directory: one trace per launch (`<dir>/<seq 6 digits>/`) | off |

---

## 5. Trace format (SW-5)

### 5.1 Directory

```
<trace>/meta.json
<trace>/ops/push.bin                 # pushed entries in push order (5.2)
<trace>/init/ch<c>_<off>.bin         # DRAM before the launch
<trace>/expect/ch<c>_<off>.bin       # DRAM written by the launch
<trace>/expect/tickets.bin           # per-unit counts and error records (5.3)
<set>/images/<image id hex>.elf      # firmware images, shared by every trace of a set
```

`meta.json` (format version 2):

```json
{ "format": "tesseract-trace", "version": 2,
  "kind": "launch",                         // "launch": image + descriptor; "ops": tile-only push stream
  "config": { "num_ch":4, "beat_bits":512, "lanes":128, "t_max":8, "k_max":32768,
              "spm_bytes":4194304, "vl":16, "nsreg":16, "rd_outstanding":16,
              "ch_bytes":17179869184, "addr_beat_w":28, "caps":N, "ctl_id":N, "cfg3":N,
              "itcm_bytes":131072, "dtcm_bytes":65536,
              "q_depth":[8,4,4,16,0,4] },                              // units 0-5; unit 4 absent
  "image":  { "id":"<16 hex>", "file":"../images/<id>.elf" },          // kind launch; 64-bit id, EX §3.2
  "launch": { "kernel":"graph", "index":0, "prof":0,
              "args":[a0,a1,a2,a3,a4,a5,a6] },                         // kind launch; EX §4.3
  "ops":    { "file":"ops/push.bin", "count":N, "load":{"ch":0,"offset":B} },  // "load": where a
            // replayer places push.bin for the replay kernel (kind ops); chosen outside every region
  "done":   { "status":0, "ret":0, "err_code":0, "err_ticket_rel":4026531840,
              "err_pidx_rel":0, "err_info":0, "err_w0":0 },          // DONE record r0-r6, EX §4.4
  "init":   [ {"ch":0,"offset":0,"size":160,"file":"init/ch0_0000000000.bin"} ],
  "expect": [ ... ],
  "sched":  "fixed", "rv_ratio":0.603,
  "perf":   { "core_cycles":N, "rv_instret":N, "unit_busy":[..], "ch_rd_beats":[..] } }
```

`perf` is informational ([spec](../spec.md) §21, Performance counters).

### 5.2 `ops/push.bin`

The file is an array of 48-byte little-endian records, one per entry the RISC-V sent through the issue FIFO, in
push order:

```c
typedef struct tsr_trace_push {   // 48 bytes
    uint32_t w[8];     // kind 0: instruction words as pushed (masked words are 0)
                       // kind 1: w[0] = QCTRL value; kind 2: w[0] = TRACE_MARK value
    uint32_t dep[2];   // relative tickets {unit[31:28], rel_seq[27:0]}; unit 15 = none
    uint32_t push;     // the ISSUE_PUSH value (word mask [15:8], REC bit0); 0 for kinds 1, 2
    uint32_t kind;     // 0 op, 1 queue control (QCTRL), 2 trace mark
} tsr_trace_push;
```

`rel_seq` = (seq − base_u) mod 2^28. `base_u` is `ISSUED_SEQ[u]` at kernel entry (EX §4.7 R5; kind `launch`) or
when the replay kernel started (kind `ops`). The per-unit op stream compared by the determinism check (§4.7)
is the projection of `push.bin` onto one unit. A QCLEAR's ticket counts on the SYNC unit.

### 5.3 `expect/tickets.bin`

```c
struct { uint32_t n_units, reserved[3]; }                    // header, 16 bytes
struct tsr_trace_unit {                                      // n_units x 32 bytes
    uint32_t count;          // entries of this unit completed during the launch
    uint32_t err_code;       // 0 = no error record
    uint32_t err_rel_seq;    // ERR_SEQ - base_u
    uint32_t err_info, err_w0;
    uint32_t err_rel_pidx;   // ERR_PIDX - ISSUE_PIDX at kernel entry (EX §4.7 R5)
    uint32_t reserved[2];
};
```

### 5.4 Replay rules

- DRAM outside the init regions is zero ([spec](../spec.md) §21, Trace replay rules). The replayer loads the init
  regions.
- Kind `launch`: boot the image (HELLO), push the recorded descriptor, wait for its DONE record.
- Kind `ops`: write `push.bin` at `ops.load` and launch the standard `replay` kernel (§7.7) with (handle, count,
  flags 0; flags SERIAL for the converted model traces), plus BUF with a chunk buffer outside every SPM operand
  of the trace's ops. On the simulator this is `tsr_trace2_replay_opts.replay_image`;
  `tsr_trace2_replay_sim`'s default is the tile-only route through the issue port.
- Compared, everywhere: the DONE fields; every expect region, bit-exactly; the set of written DRAM beats, which
  must equal the union of the expect regions; the set of read DRAM, which must lie inside the init regions or
  have been written earlier in the launch; the per-unit completion counts (host `Q_DONE[u]` deltas, EX §5.4);
  the error records (on the card, the DONE record plus `Q_ERR_*`).
- Also compared where the push stream is observable (sim always; Verilator through an issue-FIFO monitor): the
  per-unit projections of `push.bin`.
- RTL tile-only replay: a Verilator bench pushes `push.bin` straight into the issue FIFO with no RISC-V (CC
  §15.3). It separates core concurrency bugs from RISC-V integration bugs.

### 5.5 Capture

`TSR_TRACE=<dir>` dumps one `launch` trace per launch (descriptor to answer record). The capture follows these
rules:

- init = DRAM read before it was written, copied at first read;
- expect = DRAM written, taken at the answer record;
- the image is written once per id into `<dir>/images/`;
- the launch's own LAUNCH_BEGIN and LAUNCH_END markers (DB §8.4: [27:16] its kernel index, [15:0] its SEQ) are
  stored with the SEQ field 0, launch-relative like the tickets. A launch captured at SEQ s therefore replays
  on a freshly booted simulator, where it runs as SEQ 0 (§10.1); every other marker value is stored as pushed.

`tsr-trace-gen` writes `ops` traces directly (random tile programs with dependencies, concurrency and error
injection). It runs each on the simulator to fill `done`, `expect` and `tickets`.

### 5.6 Trace sets (SW-6)

| Set | Content |
|---|---|
| `traces/m2` | `ops` traces from `tsr-trace-gen` (`regen.sh`, fixed seeds and configurations) with absolute immediate addresses; endings include ILLEGAL_OP, BAD_DEP, DEP_FAILED chains, ABORTED after an error state and QABORT and QCLEAR |
| `traces/gen` | the generator's LD, QACT, MVM, ST programs |
| `traces/m3` | MVM boundary cases and the MVM error kinds |
| `traces/vu`, `traces/at` | generator `--ops vu` and `--ops at` |
| `traces/ctrl` | concurrency, credits, errors, holds |
| `traces/model-v1conv` | recorded model traces (`traces/model`, on disk, not in git) converted with `tsr-trace-conv`. Each instruction becomes a push that depends on the previous push (a serial chain, replayed with the `replay` flag SERIAL), and init and expect are kept. This checks the units' results against the recorded ones |
| `traces/model-launch` | model launches captured with `TSR_TRACE`: one launch per split in matmul mode, one per token in full mode |

`tsr-trace-conv` converts only traces without register-relative operands; the m2, gen and m3 sets are
generated, not converted.

The generated sets are not in git: each `regen.sh` reproduces its set byte-identically from fixed seeds, and
`traces/MANIFEST.sha256` holds a digest per set.

Every generated trace obeys the launch-stateless rule (§4.6, SW-4) as one launch: each SPM line in the read
extent of an op that runs (its checker extents, so a strided operand includes its gap lines) is written by an
earlier op of the same trace. `tsr-trace-gen` checks this in its verification. Each `regen.sh` (its whole set)
and `tools_trace_gen_replay` (its small per-mode sets, plus a `--mutant-stale` trace that both checks must
flag) also replay through the `replay` kernel (§7.7) under the fixed and two random schedules with
`TSR_SIM_RACE=fatal`, where any other read is an `SPM_STALE` abort.

---

## 6. Firmware SDK (`sw/ctrl`)

### 6.1 Toolchain and build

- Compiler: the supported compiler is the pinned xPack `riscv-none-elf-gcc` (§9.6), chosen by
  `TSR_RISCV_PREFIX`. Other bare-metal GCCs work only because the SDK includes nothing from libstdc++: only
  `<stdint.h>`, `<stddef.h>`, `<stdarg.h>` and the SDK's own `tsr/traits.hpp`, with `libgcc` from the rv32im /
  ilp32 multilib. Clang 16 or newer (`--target=riscv32-unknown-elf`) is an optional second build.
- Flags: `-march=rv32imc_zicsr_zifencei -mabi=ilp32 -Os -ffreestanding -fno-exceptions -fno-rtti
  -fno-threadsafe-statics -fno-use-cxa-atexit -ffp-contract=off -nostdlib -nostartfiles -g -std=c++20`, then
  `libgcc.a` only (integer helpers).
- Hot path (SW-34): `kernels/graph.cpp` and every `kernels/k_*.cpp` (the executor and the kind
  implementations, which run once per op record) are compiled with `-O2` after those flags
  (`TSR_FW_HOT_FLAGS` and `TSR_FW_HOT_GLOBS` in `sw/ctrl/CMakeLists.txt`, recorded as `firmware.cxxflags_hot` in
  `docs/design/toolchain.lock`); the runtime, `selftest`, `replay` and libc stay `-Os`. At `-Os` GCC divides by
  a constant with `divu` (38 cycles) where `-O2` multiplies.
- libgcc comes from `-print-libgcc-file-name` for the same `-march`, falling back to the `rv32im_zicsr/ilp32`
  multilib; code without C instructions runs on an RV32IMC core.
- Firmware float: none (SW-8). Every f32 constant (eps, 1/n, scales, the RoPE `theta_scale` and freq-factor
  tables) is computed by the host and passed as bits. If firmware ever needs spec fp math, it calls the
  `tsr_ref` helpers.
- CMake: the firmware is its own CMake project (`ExternalProject_Add(tsr_fw …)`), because one CMake project
  cannot have two C++ compilers. It produces `tsr-fw.elf` (with DWARF) and `tsr-fw.map`. Its path is compiled
  into the host libraries as the default image (`TSR_IMAGE` overrides, EX §10.2). The RISC-V toolchain is a
  required dependency of the build; configure fails with the install hint of §9.6.

### 6.2 Image format

EX §3.1–§3.2 are normative. Linker script memory map (CC §4.1): ITCM at 0x0000_0000, DTCM at 0x0010_0000,
sizes `ITCM_BYTES` and `DTCM_BYTES` from `RV_CFG` (U200: 128 KiB and 64 KiB).

| Section | Region | Loaded | Content |
|---|---|---|---|
| `.vectors` | ITCM 0x0 (`RV_BOOT` = 0) | yes | 32 vector slots × 4 B (`j` to handlers), reset entry at +0x80 |
| `.text` | ITCM | yes | code |
| `.tsr_kernels` | DTCM | yes | kernel table (below), sorted by index |
| `.tsr_kinds` | DTCM | yes | kind table (below, §6.9): the op list kinds the image provides with their numerics revisions |
| `.rodata`, `.data` | DTCM | yes | loaded directly by the host; crt0 copies nothing |
| `.tsr_id` | DTCM | yes | 8-byte image id (EX §3.2) |
| `.tsr_dbg` | DTCM | yes | DB's debugger flags (DB §6.3) |
| `.tsr_crash` | DTCM | no (zeroed by crt0) | DB's crash record (DB §6.3) |
| `.bss`, `.stack` | DTCM | no | zeroed by crt0; stack 8 KiB at the top of DTCM; 512 B trap stack |
| `.tsr_logfmt` | VMA 0xF000_0000 | no (non-allocated `INFO` section with contents, not in a `PT_LOAD`; GNU ld's `NOLOAD` would drop the strings) | log format strings (§6.6) |
| `.note.tsr` | | no | ELF note "TSR", type 1 (below) |

Kernel table entry (36 bytes; `static_assert`ed in `tsr/rt.hpp`):

```c
struct tsr_kernel_desc {
    uint32_t name_hash;    // FNV-1a 32 of name (tools only)
    uint32_t entry;        // int32_t (*)(const tsr_args *)
    uint8_t  nargs;        // 0..7 (descriptor ARG0..ARG6)
    uint8_t  flags;        // bit0 ARGBLK: ARG0 is a DRAM handle of an argument block (≤ 1 KiB)
    uint16_t argblk_lines; // lines loaded into the SPM argument range when ARGBLK (1..16)
    char     name[24];     // NUL-padded
};
```

`.note.tsr` descriptor (32 bytes, eight words; §6.9):

| Word | Field | Value |
|---|---|---|
| 0 | `sdk_abi` | the Basis ABI, `TSR_SDK_ABI` of `tsr/version.h` |
| 1 | `cap_min` | the Tesseract Core capability the image needs, `VERSION[15:0]` encoding (0x0100 = 1.0) |
| 2, 3 | `itcm_min`, `dtcm_min` | bytes (`link.ld` fills them at link time; the host compares them with `RV_CFG` KiB × 1024) |
| 4 | `caps_req` | `CAPS` bits the image needs |
| 5 | `n_kernels` | entries of `.tsr_kernels` |
| 6 | `basis_version` | the Tesseract Basis version, major << 16 \| minor << 8 \| patch (0x0001_0a02 = 1.10.2); 0 = built before versioning (refused) |
| 7 | reserved | 0 |

Words 0, 1 and 6 come from the link's `--defsym` (`sw/ctrl/cmake/tsr_version.cmake`: `tsr/version.h` and
`VERSION_VALUE`). Kind table entry (4 bytes; `tsr/rt.hpp`, `TSR_KIND(NAME)` beside each kind's handler):
`{u8 kind, u8 rev = opl::kind_rev(kind), u16 0}`, unique kinds in any order; a kind declared twice in one image
is a link error.

Kernel order: the table is sorted by (rank, name), rank 0 `graph`, 1 `selftest`, 2 `replay` (EX §4.6's base
kernels at indices 0–2), 5 for every other kernel; `TSR_KERNEL` places each entry in section
`.tsr_kernels.<rank>.<name>` and `link.ld` sorts by name. Tools look kernels up by name.

Image id (SW-9, EX §3.2). `tsr-elf` computes it after linking: SHA-256 over every `PT_LOAD` segment in
ascending physical address, each as (u32 paddr LE, u32 padded filesz LE, padded bytes), with the 8 bytes of
`.tsr_id` taken as zero; the id is the first 8 digest bytes read as a little-endian `uint64`. `tsr-elf` writes
it into `.tsr_id`. The runtime echoes it in HELLO (r2 = bits [31:0], r3 = bits [63:32]). The host recomputes it
from the ELF and compares, so a HELLO with the right id proves that this exact image was loaded and booted; the
load CRC and VERIFY (EX §3.3) prove the transfer.

### 6.3 crt0 and the runtime (EX §4.7, normative)

crt0, at `RV_BOOT` + 0x80:

1. Set `sp`, `gp`, `mscratch` (trap stack) and `mtvec` (vectored, base 0), zero `.bss`, run `init_array`.
2. Initialize `__tsr_dbg` and `__tsr_crash` (DB §6.3), `RT_STATE` := BOOT.

The runtime then follows EX §4.7, with R4's validation before R3's coverage check: a descriptor that is both
invalid and covered by a watermark answers BAD_DESC, by EX §4.4's precedence (BAD_DESC above ABORTED):

- R1 Boot. Push `qclear()` and join it; `RT_STATE` := IDLE; post HELLO as an event (r2 and r3 = image id, r4 =
  [15:0] Basis ABI | [31:16] kind table signature, r5 = kernel count, r6 = Tesseract Basis version, r7 = boot
  core cycles; §6.9). Descriptors pushed before HELLO stay queued.
- R2 Take. WFI on `irq_fast[2]` (`LQ_AVAIL` ≠ 0 ∧ ¬ACTIVE); copy `LQ_HEAD_W0`–`7` and `LQ_HEAD_SEQ` into DTCM;
  write `LQ_POP`.
- R3 Canceled or stopped before start. Covered by `LQ_CANCEL` or `LQ_STOP` (EX §4.9): answer DONE / ABORTED
  without running.
- R4 Validate. Unknown TYPE, reserved bits set, KERNEL beyond the table, or a bad argument-block handle →
  DONE / BAD_DESC (args beyond the kernel's `nargs` are ignored). PING → PONG.
- R5 Run. `RT_STATE` := KERNEL | index; PROF → `REC_CFG.ALL` and NODE markers; stage the argument block (LD
  into the top 16 SPM lines, one join); `launch_pidx` = `ISSUE_PIDX`, `base_u` = `ISSUED_SEQ[u]`; DB's launch
  hook `tsr_rt_launch_hook(kernel, seq, args)` (DB §3.8; a0 = kernel index, a1 = SEQ, a2 = the `tsr_args`
  pointer at `__tsr_launch_halt`); TRACE_MARK LAUNCH_BEGIN; call the kernel; TRACE_MARK LAUNCH_END (DB §8.4).
- R6 Join. `join_all()`.
- R7 Result. First error = smallest `ERR_PIDX` over the units in error state; PLAT_ERR from `LQ_FLAGS`; status by
  EX §4.4's precedence. RET is the kernel's int32 return value.
- R8 Answer. WFI on `irq_fast[3]` while `LCQ_FREE` = 0; post DONE with ANSWER = 1.
- R9 Clear. If any unit is in error state, or `ISSUE_PIDX` is 2^24 or more past its value before the runtime's last
  `qclear()`, push `qclear()` and join it (EX §4.7 R9, SW-144). A launch that pushes 2^27 - 2^24 entries or more is logged.
- R10. `RT_STATE` := IDLE; continue at R2. Debug builds assert `QSTATUS.QIDLE` here.

There is no mailbox, no STOP or BYE and no LOGCTL message: a soft stop is EX's `LQ_STOP` watermark (kernels
poll `tsr::stop_requested()`), and the log level is `LOG_CFG.LEVEL`. A trapped runtime parks (§6.6); the host
recovers with `tsr_transport_soft_reset` and a warm restart (EX §3.5).

### 6.4 Launch descriptors and answer records (EX §4.3–§4.4)

EX §4.3 (8-word descriptor: TYPE, PROF, KERNEL, ARG0–ARG6) and EX §4.4 (8-word records: DONE 0x01, PONG 0x02,
HELLO 0x80, TRAP 0x81, kernel events 0xC0–0xFF; launch STATUS 0–7 with precedence) are the only formats. SW
defines only the meaning of RET per kernel. For the base kernels:

| Kernel result | DONE STATUS (EX §4.4) | RET (r2) |
|---|---|---|
| success | 0 OK | 0 |
| a tile op failed | 1 TILE_ERR (r3–r6: ticket, `ERR_INFO`, `ERR_W0`, `ERR_PIDX` of the first error) | `graph`: index of the failing op record + 1 (1 … 4096); `replay`: relative push index of the first error + 1 |
| the kernel rejected its input (bad op list, scratch overflow, CRC) | 3 KERNEL_ERR | negative: `graph` returns 0x8000_0001 … 0x8000_0007 (§7.3) |
| canceled or stopped | 5 ABORTED, 7 STOPPED | kernel-defined |

`tsr::panic` and traps produce a TRAP record (type 0x81, STATUS 4), never a DONE (§6.6).

### 6.5 Kernel ABI

```cpp
struct tsr_args {
    uint32_t a[7];                 // descriptor ARG0..ARG6 (EX §4.3)
    const volatile uint8_t * blk;  // SPM-window pointer to the argument block, or nullptr
    uint32_t seq;                  // launch sequence number (LQ_HEAD_SEQ)
    uint32_t flags;                // bit0 PROF
};
#define TSR_KERNEL(name, nargs, flags, blk_lines) \
    extern "C" int32_t name(const tsr_args * args); /* + table entry in .tsr_kernels */
```

- Arguments are 32-bit integers, SPM line numbers or DRAM handles ({ch[31:28], beat[27:0]}).
- A kernel returns RET ≥ 0 for success (0 normally) or a negative code (KERNEL_ERR), and it must leave every op
  it pushed joinable (the runtime joins all, R6).
- Kernels never pop, never post answers, may post events (types 0xC0–0xFF), and never issue from interrupt
  handlers (`issue()` is not reentrant).
- Long kernels poll `tsr::stop_requested()` at safe points (EX §4.9).
- Kernels obey the launch-stateless rule (§4.6) and the timing rule (§4.7).

### 6.6 Traps, panic and logging (SW-11)

- Traps and panic: DB §6.3 is normative. The handler switches to the trap stack; with a debugger attached
  (`__tsr_dbg.attached`) it restores the registers and stops at `__tsr_trap_halt`; otherwise it fills
  `__tsr_crash`, logs a TRAP record (LEVEL FATAL, SOURCE 2), posts EX's TRAP record (type 0x81, ANSWER = 1 if
  ACTIVE: `mcause`, `mepc`, `mtval`, `RT_STATE`, `RT_INFO`, MTIME) and parks in a WFI loop with `RT_STATE` =
  TRAPPED. `ebreak` outside debug mode is a trap like any other.
- `tsr::panic(code, a0, a1, a2)`: enters the trap handler with `mcause` = 24 (custom) and `mtval` = code, after
  logging its arguments at level FATAL. It is used for violated internal invariants (for example a
  ring-allocator corruption), never for data errors, which return codes. GDB shows it as SIGABRT (DB §4.7).
- Logging: binary records through EX's log ring (EX §4.10), with DB's header (DB §6.1, the only definition). A
  FMT record carries the address of its format string in `.tsr_logfmt`, then the arguments.
  - `TSR_LOG(level, "fmt", args...)` stores the literal in `.tsr_logfmt` (not loaded, so it costs no TCM and
    does not enter the image id) and emits the record.
  - Supported conversions: `%d %u %x %08x %f` (argument = f32 bits), `%t` (ticket), 64-bit integers as two
    words, and `%s` for strings in loaded sections (the host reads them from the ELF).
  - Before writing, the runtime reads `LOG_FREE`. If the whole record does not fit, it drops the record and
    counts it in DTCM; the next record that fits is preceded by an EVENT record "dropped n". With
    `LOG_CFG.BLOCK` it waits instead. The ring therefore never holds partial records.
  - Interrupt handlers do not log. Compile-time level filter: `TSR_LOG_MAX_LEVEL` (default 3 INFO in release,
    4 DEBUG in debug builds). Runtime filter: `LOG_CFG.LEVEL` (the host sets it from `TSR_LOG_LEVEL`, 0–5).
  - The host decodes with `tsr-log` or the transport (`TSR_LOG=stderr|<file>`).

### 6.7 Tile and VU header library (`tsr/kernel.hpp` and friends)

`tsr/kernel.hpp` (namespace `tsr`) provides the types `spm`, `dram`, `handle`, `wref`, `qa`, `op`, `ticket` and
`deps` with `after()`; `issue(op, deps, flags)` (credit spin, then push; single hart, not reentrant); `done`,
`join`, `join_irq`, `join2` (a SYNC NOP over two tickets) and `join_all` (FENCE + join); `error(ticket)`,
`first_error()` and `qclear()`; `pidx_now()` (CC's `ISSUE_PIDX`: the next push index, exact);
`stop_requested()` (EX §4.9); `spm_ptr<T>(spm, byte_off)`; one constexpr builder per opcode and sub-function
(LD, ST, QACT, MVM, NOP, FENCE; the VU and AT builders are generated from `sw/tables/tsr_tables.py` into
`vu.hpp` and `at.hpp`, so their encodings track VU and AT); `group` (the latest ticket per unit, folded to at
most two deps or a `join2` chain); `spm_ring` (`init(first_line, lines)`; `alloc(lines, parity, &must_wait)`
returns a contiguous block that never wraps plus the deps that must precede any write to it, namely the
releases of older overlapping blocks folded to at most two, with older ones joined in software,
deterministically by count and never by `done()`; `release(block, after)`); and `TSR_LOG(level, fmt, ...)` and
`[[noreturn]] panic(code, a0, a1, a2)` (a trap with `mcause` 24; DB §6.1, §6.3).

`plan.hpp` is freestanding C++ (no STL, no heap). The host backend compiles it too (SW-20). It holds the
MUL_MAT tiling (`tsr_mm_plan_tiling` and `tsr_mm_lines_per_token`), the T-tile choice for an SPM budget,
`QA_LINES`, `ROW_BEATS`, and the per-kind scratch requirements of §7.5. The host therefore rejects in
`supports_op` exactly what the firmware cannot plan.

### 6.8 Host build of the kernels (SW-25)

The kernel sources also compile for the host against `backend_host.hpp`: `issue()` calls `tsr_sim_push`,
`done()` and `join()` advance the simulator, and `spm_ptr` maps to `tsr_sim_spm`. The host build runs the same
kernels in milliseconds under ASan and UBSan. It is a convenience. The reference is the RV binary on `tsr_rv`,
and ctest runs both builds (§10.2).

### 6.9 Versions (SW-54, normative)

Four public numbers: the Tesseract Core capability (hardware contract), the Tesseract Basis version (the
firmware SDK and the host side), the Basis ABI and each kind's numerics revision. [versioning.md](../versioning.md)
describes them for users.

| Number | Value | Source | Carried in |
|---|---|---|---|
| Tesseract Core capability MAJOR.MINOR | 1.0 | `sw/tables/tsr_tables.py` `ISA_MAJOR` / `ISA_MINOR` | `VERSION` (EX §7.5), `.note.tsr` `cap_min` (the image's need) |
| Tesseract Basis MAJOR.MINOR.PATCH (SemVer) | 1.10.2 | `sw/ctrl/include/tsr/version.h` | `.note.tsr` word 6 and HELLO r6, both from the link's `__tsr_basis_version` (major << 16 \| minor << 8 \| patch); `tsr_fw_image(... BASIS_VERSION <code>)` links a test image as another version |
| Basis ABI | 1 | `version.h` `TSR_SDK_ABI` (the only source) | `.note.tsr` word 0, HELLO r4[15:0] |
| Kind revision (u8, 0 = absent) | 1 for every kind of §7.2 except GATED_DELTA_NET, which is at 2 (§7.10, SW-78) | `tsr/opl.hpp` `kind_rev` | `.tsr_kinds`; HELLO r4[31:16] = the kind table signature |

- Capability. Bumped by the hardware owner (EX §7.5): major for an incompatible hardware-contract change (any
  tile op's result bits included), minor for an addition present in every configuration of that minor; an
  optional feature is a `CAPS` bit.
- Basis version. MAJOR.MINOR.PATCH, bumped at release with `CHANGELOG.md` and an annotated tag
  `basis-vX.Y.Z`. Major: a large change, an ABI break or a break of a host interface. Minor: a small addition
  or change of functions: new kinds, kernels, kind variants, ops, flags, host API or tools, a planner accepting
  more shapes, any kind revision bump. Patch: a small fix that leaves the inputs and outputs of every function
  unchanged: every output bit of every kind, every interface and every planner's acceptance.
- Basis ABI. Covers `tsr_args`, `TSR_KERNEL` and the kernel table entry, the `.note.tsr` layout and the
  `.tsr_kinds` entry, the launch protocol as the runtime implements it (descriptor, record and HELLO layouts,
  R1–R10), the op list format (header, record layout, every kind's argument words and their meaning, removing a
  kind) and a planner accepting less (SW-20). Bumped by the breaking change itself.
- Kind revision. Bumped in the change that can alter any output bit of the kind for the same record words,
  input bytes and configuration (`CFG0`–`CFG3`, `CAPS`) on the same capability; not for push order, scheduling
  or scratch use, nor for accepting new inputs (a Basis minor). A new kind starts at 1; revisions never
  decrease and are never reused. Procedure: change `opl::kind_rev`, run
  `test_fw_kind_revs tsr-fw.elf sw/ctrl/tests/kind_revs.txt --update`, add a line to the CHANGELOG. The
  `fw_kind_revs` test compares each kind's outputs on a fixed corpus with the recorded digest at that
  revision, so (capability, configuration, kind, revision) identifies a result. The corpus takes the decode
  fast entries that production decode runs (a retire hook counts the entries into the image's general-path
  and fast-path functions, and each launch states which it must take), so a numerics change confined to a fast
  entry changes a digest too. `--update` applies the table's rules first: it refuses a digest that moved at an
  unchanged revision, a bump without a change and a lowered revision, so it records only what a revision bump
  announced.
- Kind table. `TSR_KIND(NAME)` beside each handler (NOP and JOIN in `graph.cpp`) emits `{kind, rev, 0}` into
  `.tsr_kinds`; the signature is FNV-1a 32 over the 64 revision bytes (0 for an absent kind), folded to 16 bits
  (`opl::kinds_sig`). The runtime computes it at R1; the host computes it from the ELF.

Who refuses what:

| Check | Where | Rule |
|---|---|---|
| device identity | `tsr_transport_open`, reads only, in this order | `ADAPTER_VERSION` major 1 and `NUM_CH` (kinds with an adapter); `ID` = "TSR1"; `VERSION` major = 1 (any minor); `CTL_ID` ≠ 0 right after it |
| image | `tsr_image_open` | `.note.tsr` present; `sdk_abi` = `TSR_SDK_ABI`; `basis_version` ≠ 0; `.tsr_kinds` well formed |
| device vs image | `tsr_transport_boot`, before any load | same capability major, device minor ≥ `cap_min`'s; `CAPS` ⊇ `caps_req`; TCM sizes; the ABI |
| HELLO | every cold and warm boot | image id; r4[15:0] = the note's ABI; r4[31:16] = the signature of `.tsr_kinds`; r5 kernel count; r6 = the note's Basis version; no other record first |
| backend vs image | ggml-tesseract and `sw/rt` at open | the image's Basis (major, minor) ≥ the backend's (patch ignored; a newer image is fine). Not a transport rule, so captured traces of older images stay replayable |
| launch | supports_op; the builder | only kinds the booted image declares; the executor still answers BAD_RECORD for a kind it lacks and BAD_VERSION for an op list format it does not know |

Internal identifiers, never shown as product versions: `CTL_ID[7:0]` = 1 (control-core revision; 0 = no control
core), `ADAPTER_VERSION` major 1, `DBG_ID[7:0]` = 1 (DB §10.1), the kind table signature, the image id.
File-format versions: OPL header 1, trace meta 2, `.klc` 2, numcheck meta 2, DBG_INFO 1, CRASH 1, MSUM 1.
Display (`tsr_versions_str`): "Tesseract Core 1.0 (VU ATT GDN MVM_DUAL QACT_PIPE), Tesseract Basis 1.10.2 (ABI 1, N kinds)".

---

## 7. Kernels and the graph executor

### 7.1 Kernel set

| Kernel | Args | Purpose |
|---|---|---|
| `graph` | a0 OPL handle, a1 OPL bytes, a2 flags (bit0 VERIFY_CRC) | the op-list executor (§7.3) |
| `selftest` | a0 test id, a1 data handle, a2 data area lines, a3 seed, a4 flags (parameters in line 0 of the data area; layouts in `sw/ctrl/ref/selftest_abi.hpp`) | card and sim self-test programs (§7.6) |
| `replay` | a0 `push.bin` handle, a1 count, a2 flags (bit0 SERIAL: every op record depends on the previous op record instead of its recorded deps; bit1 BUF: a3 and a4 valid), a3 SPM line of the chunk buffers, a4 records per chunk (a multiple of 4, at most 1,364) | tile-only trace replay, SPM dumps (§7.7) |

These are EX's base kernels (EX §4.6). PING is part of the runtime (descriptor TYPE 0x02), not a kernel. MOE_ROUTE
and MUL_MAT_ID are op list kinds of `graph` (§7.9), not kernels.

### 7.2 Op list format (OPL, SW-12)

An op list is one 64-byte-aligned little-endian blob in device DRAM, normally in the OPL region (ch0, 0–64 MiB,
§9.3).

Header (64 bytes):

| Off | Field | Meaning |
|---|---|---|
| 0 | `magic` u32 | 0x4C50_4F54 ("TOPL") |
| 4 | `version` u16, `hdr_bytes` u16 | 1, 64 |
| 8 | `n_ops` u32 | number of op records, 1–4096 (SW-29) |
| 12 | `n_slots` u32 | 64-byte slots in the op area |
| 16 | `ops_off` u32 | byte offset of the op area (64) |
| 20 | `flags` u32 | bit0 REC (completion records on every push), bit1 MARK (TRACE_MARK with the op index before each op; pushed before the executor reads the op's record, so a record it then rejects has its marker too, §7.3), bit2 SERIAL (join after every op: debugging), bit3 STOP_ON_ERROR (stop pushing once an error is seen; the backend always sets it) |
| 24 | `n_pre` u32 | entries in the preload table |
| 28 | `pre_off` u32 | byte offset of the preload table |
| 32 | `pre_lines` u32 | SPM lines of the preload area |
| 36 | `graph_id` u32 | host hash, logged by the executor |
| 40 | `total_bytes` u32 | blob size |
| 44 | `crc32` u32 | CRC-32/ISO-HDLC of bytes [64, total_bytes), checked when the launch flag VERIFY_CRC is set |
| 48–63 | reserved | 0 |

Preload entry (16 bytes; SW-15): `src` (DRAM handle), `bytes`, `pre_byte` (byte offset inside the preload area,
64-aligned, assigned by the host), reserved (0). Preload entries carry the small graph inputs that firmware reads
with the RISC-V (KV write indices, GET_ROWS ids, each KQ mask's mask summary MSUM, AT §7.3) and the positions that
ROPE reads. They are loaded once at launch start with a single join, so no kernel joins on an input load inside the
op stream.

Op record: one or more 64-byte slots.

```
word0: [7:0] kind, [11:8] n_slots - 1, [15:12] 0, [23:16] kind flags, [31:24] n_args
word1: [15:0] dep0, [31:16] dep1      (op indices < own index; 0xFFFF = none)
word2..: args[n_args]                  (n_args <= 16 * n_slots - 2)
```

- An op with more than two predecessors is preceded by `JOIN` records, which the builder emits.
- All DRAM addresses are handles of 64-byte-aligned beats. Row strides are in lines.
- All f32 parameters are bit patterns computed by the host (§6.1).

Kinds and argument words. Matmul mode uses 0x01 and 0x10 (and 0x1F with MUL_MAT_ID); full mode uses every kind. The
FILL (0x22) takes the lowest free number after MUL_MAT_END, then HC_MIX (0x23), HC_POST (0x24), QSA_SCORE (0x25), QSA_SELECT (0x26) and PLE_GATE (0x27). Gated DeltaNet kinds (0x2D to 0x2F) are numbered from the top of the free range downward. Rev is the kind's
numerics revision (`opl::kind_rev`, §6.9). Shapes are flattened to rows: `rows` =
ne1·ne2·ne3, and every row of a tensor starts on a line (ensured by `supports_op`).

| Kind | Name | Rev | Args (word index: meaning) | ggml source |
|---|---|---|---|---|
| 0x00 | NOP | 1 | none (no tile ops; its ticket is "none") | placeholder |
| 0x01 | JOIN | 1 | none (SYNC NOP over dep0, dep1) | builder |
| 0x10 | MUL_MAT | 1 | 0 x, 1 x stride, 2 y, 3 y stride, 4 W_OFF (beats), 5 fmt (0 Q8_0, 1 Q4_K), 6 N, 7 K, 8 T, 9 addend handle (0xFFFF_FFFF none), 10 addend stride (0 = row 0 broadcast to every token), 11 flags (bit0 ACC_DST: y += W·x) | MUL_MAT; fused MUL_MAT+ADD(bias or residual) |
| 0x11 | ADD | 1 | 0 dst, 1 dst stride, 2 a, 3 a stride, 4 b, 5 b stride, 6 n (ne0), 7 rows, 8 b row period (b row = r mod p, p ≥ 1), 9 flags (bit0 b is one f32 scalar) | ADD |
| 0x12 | MUL | 1 | as ADD | MUL (norm weights, Gemma `out_scale`) |
| 0x13 | SCALE | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 n, 5 rows, 6 s (f32), 7 b (f32) | SCALE (`x·s`, then `+b` if b ≠ 0) |
| 0x14 | RMS_NORM | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 n, 5 rows, 6 eps (f32), 7 inv_n = `tsr_fdiv(1, n)` (f32), 8 weight handle (0xFFFF_FFFF none), 9 weight row period | RMS_NORM, fused RMS_NORM+MUL(weight) |
| 0x15 | GLU | 1 | 0 dst, 1 dst stride, 2 gate, 3 gate stride, 4 up, 5 up stride, 6 n, 7 rows, 8 variant (0 SWIGLU, 1 GEGLU16: ggml-CPU-compatible fp16 GELU, VU §6.5; 2 GEGLU: exact tanh form, for PyTorch) | GLU split form |
| 0x16 | ROPE | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 pos preload byte offset (I32 per token), 5 table handle (AUX f32 × n_dims/2: the freq-factor table, or the A table with mode bit1; 0xFFFF_FFFF none), 6 TS = `powf(freq_base, -2.0f/n_dims)` bits (host libm, as ggml-cpu), 7 M = attn_factor (f32), 8 freq_scale (f32; 1.0 = none), 9 head_dim, 10 n_dims, 11 n_heads, 12 n_tokens, 13 mode (bit0 NEOX; bit1 ATAB: YaRN form with a host-folded A table, VU §6.7) | ROPE: the angle recurrence of ggml-cpu (VU §6.7), bit-identical angles for ext_factor = 0 |
| 0x17 | GET_ROWS | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 ids preload byte offset (I32), 5 n_ids, 6 row lines | GET_ROWS on f32 activations (`inp_out_ids`) |
| 0x18 | SET_ROWS_KV | 1 | 0 cache base handle, 1 cache row stride (AT units), 2 src, 3 src stride, 4 idx preload byte offset (I64; the host checks idx < 2^31), 5 n_rows, 6 row elements, 7 which (0 K, 1 V), 8 plane base, 9 E/64 \| LG << 16, 10 plane kind, 11 stream (AT §12) | SET_ROWS into a KV buffer: QACT A32 + KVST per run of consecutive cells (AT §5.1) |
| 0x19 | FLASH_ATTN | 1 | 0 dst, 1 dst token stride, 2 q, 3 q head stride, 4 q token stride, 5 K cache base, 6 V cache base, 7 n_kv, 8 head_dim, 9 n_head, 10 n_head_kv, 11 n_tokens, 12 MSUM preload byte offset, 13 f32-mask handle (with a mask: always the copy for this record's scale, written only when needed, because the cached list outlives per-token mask changes and a rule-3 GENERAL tile reads it also when the MSUM is not GENERAL; 0xFFFF_FFFF only without a mask; SW-48), 14 scale (f32), 15 softcap (must be 0), 16 K plane base, 17 V plane base, 18 E/64 \| LG << 16, 19 D, 20 G, 21 flags (AT §12; two slots) | FLASH_ATTN_EXT with K/V in KV buffers; the device never reads the F16 mask |
| 0x1A | CPY | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 row lines, 5 rows | CPY/CONT f32 → f32 with contiguous rows |
| 0x1B | UNARY | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 n, 5 rows, 6 func (0 TANH, 1 GELU16 (llama.cpp GELU), 2 SILU, 3 EXP, 4 GELU exact tanh form, 5 SIGMOID) | UNARY ops the VU has |
| 0x1C | MUL_MAT_SCALE | 1 | MUL_MAT words 0–11, requiring no addend, addend stride 0 and flags 0; word 12 FP32 scale | single-consumer MUL_MAT → SCALE |
| 0x1D | MUL_MAT_SOFTCAP | 1 | same restricted MUL_MAT words 0–11; words 12/13 exact FP32 pre/post scales | MUL_MAT → SCALE → TANH → SCALE |
| 0x1E | MOE_ROUTE | 1 | 0 logits, 1 logits stride (lines), 2 ids (first line of each row of the ARGSORT tensor), 3 ids stride (lines), 4 weights (packed f32, k per token), 5 n_expert (≤ 512), 6 n_used k (≤ 16), 7 T, 8 flags (0) | SOFT_MAX, ARGSORT + VIEW, GET_ROWS, SUM_ROWS, CLAMP, DIV of `build_moe_ffn` (§7.9, SW-61) |
| 0x1F | MUL_MAT_ID | 1 | 0 dst, 1 dst stride, 2 x, 3 x slot stride (0: one x row per token), 4 x token stride, 5 ids, 6 ids stride (bytes), 7 W_OFF of expert 0 (beats), 8 EXP_STRIDE (beats per channel), 9 fmt, 10 N, 11 K, 12 T, 13 n_used, 14 n_expert, 15 scale table handle (0xFFFF_FFFF none), 16 flags (0) | MUL_MAT_ID; with the per-expert scale table of the node's operand src[3] (§7.9, SW-62, SW-110) |
| 0x20 | MUL_MAT_BEGIN | 1 | words 0–11 as MUL_MAT, with the same checks, and T no larger than the T-tile of `mm_plan` (one tile; else BAD_RECORD). It pushes LD x, the LD of the addend or old y, QACT and MVM, keeps its ring block held and returns the ticket of its last LD. Its ST is its MUL_MAT_END's (§7.4) | MUL_MAT; the builder emits it with its END |
| 0x21 | MUL_MAT_END | 1 | 0 BEGIN: the op index of a MUL_MAT_BEGIN record of this list. It pushes the ST of that record's y rows with a dependency on its MVM, releases the block and returns the ST | the ST of a MUL_MAT_BEGIN |
| 0x22 | FILL | 1 | 0 dst, 1 dst stride, 2 n, 3 rows, 4 value (f32 bits) | FILL (`ggml_fill`, `ggml_fill_inplace`): the clearing of a recurrent-state cell (§7.5, SW-109) |
| 0x23 | HC_MIX | 1 | 0 dst, 1 dst stride, 2 x, 3 x stride, 4 W_NORM, 5 eps, 6 W_DOWN (beats), 7 fmt down, 8 N_DOWN, 9 W_UP (beats), 10 fmt up, 11 N_LO, 12 inject, 13 inject stride, 14 S_DOWN, 15 S_PRE, 16 n_embd, 17 hc, 18 T, 19 flags (bit0 HEAD, bit1 PRE_ONLY), 20 gate, 21 gate stride, 22 and 23 reserved (none), 24 1/n_embd (f32) | DSV4_HC_PRE with its mixer chain, the final mixer, and DSV4_HC_PRE alone (§7.12, SW-122) |
| 0x24 | HC_POST | 1 | 0 dst, 1 dst stride, 2 res, 3 res stride, 4 x, 5 x stride, 6 inject, 7 inject stride, 8 n_embd, 9 hc, 10 T, 11 S_POST (2.0), 12 flags (bit0 POST) | DSV4_HC_POST with the sigmoid and the SCALE of its weights; with POST the node alone (§7.12, SW-122) |
| 0x25 | QSA_SCORE | 1 | 0 SCORE, 1 SCORE stride, 2 KRAW, 3 KRAW stride, 4 QIDX, 5 QIDX stride, 6 RAW plane, 7 MEM plane, 8 GEOM (E/64 = 2 \| LG << 16), 9 KIDX (preload byte: T I64 cells), 10 NEWP, 11 NEWPOS, 12 N_NEW, 13 KNORM_W, 14 EPS, 15 INV_D, 16 ROPE_TS, 17 ROPE_M, 18 ROPE_FS, 19 ROPE_DIMS (n_dims \| head_dim << 16), 20 W_HEAD, 21 PDESC (preload byte), 22 N_KV, 23 T_HEADS (T \| G << 16), 24 flags (bit0 POOL_ONLY, bit1 SKIP_SCORE) (two slots) | the indexer of a Qwen4 sparse-attention layer: the raw store, the pooled keys, the scores (§7.5, SW-125) |
| 0x26 | QSA_SELECT | 1 | 0 MASK, 1 MASK stride, 2 SCORE, 3 SCORE stride, 4 PDESC (preload byte), 5 K, 6 N_KV, 7 T, 8 POOL_IDXS, 9 POOL_CELLS, 10 N_POOL, 11 flags (0) | the best pools of each row and the f32 mask of FLASH_ATTN (§7.5, SW-126) |
| 0x27 | PLE_GATE | 1 | 0 dst, 1 dst stride, 2 a (key), 3 a stride, 4 b (query), 5 b stride, 6 value, 7 value stride, 8 n, 9 hc, 10 T, 11 scale (f32), 12 clamp floor (f32), 13 flags (bit0 GATE_ONLY) | the gate chain of the per-layer embedding of Qwen4 (§7.12, SW-123) |
| 0x28–0x2C | free (MOE_ROUTE and MUL_MAT_ID take 0x1E and 0x1F, the lowest free numbers, MUL_MAT_BEGIN, MUL_MAT_END and FILL the three after them, then the Qwen4 kinds (HC_MIX, HC_POST, the two QSA kinds and PLE_GATE); the Gated DeltaNet kinds take 0x2D–0x2F, numbered downward from the top of the free range) | none | | |
| 0x2D | SOFTPLUS | 1 | 0 dst, 1 dst stride, 2 src, 3 src stride, 4 n, 5 rows | UNARY SOFTPLUS (§7.10, SW-69) |
| 0x2E | SSM_CONV | 1 | 0 dst, 1 dst token stride, 2 x (token rows), 3 x token stride, 4 state in, 5 state out, 6 taps (d_conv rows of C), 7 C, 8 d_conv, 9 T, 10 n_seqs, 11 flags (bit0 SILU) | SSM_CONV with its CONCAT window, state CPY and SILU (§7.10, SW-68, SW-71) |
| 0x2F | GATED_DELTA_NET | 2 | 0 dst, 1 state out, 2 state in, 3 q, 4 q head stride, 5 q token stride, 6 k, 7 k head stride, 8 k token stride, 9 v, 10 v head stride, 11 v token stride, 12 g, 13 g token stride, 14 beta, 15 beta token stride, 16 S_v, 17 H_k, 18 H_v, 19 T, 20 n_seqs, 21 scale (f32) | GATED_DELTA_NET, scalar gate; K > 1 state snapshots are a chain of these records (§7.10, §7.11, SW-67, SW-83) |
| 0x30–0x3F | test kinds | none | | |

MUL_MAT_SCALE and MUL_MAT_SOFTCAP need the booted image's kind entry and `CAPS.MVM_LOCAL_SCALE` (bit 13) or
`CAPS.MVM_LOCAL_SOFTCAP` (bit 14). Firmware refuses an unsupported explicit record before it issues tiles, and
does not roll back earlier records. They keep MUL_MAT's DDR handles, full-N weight layout, strides and
dependencies, and publish no intermediate tensor. Without the capability the builder emits the separate sequence
before launch. The ggml builder fuses only addressable FP32 sole-consumer chains whose intermediates are not
observed, views or graph outputs, and whose memory accesses do not conflict. SCALE's additive constant must be
positive-zero bits, and SOFTCAP keeps both exact graph coefficients (the host never recomputes a reciprocal). The
release image has neither capability bit, so these kinds do not run on it.

Argument rules (`tsr/opl.hpp`). The words of each kind are a struct in word order (`opl::ew_args` for ADD and
MUL, `scale_args`, `rms_norm_args`, `glu_args`, `rope_args`, `get_rows_args`, `set_rows_kv_args`,
`flash_attn_args`, `cpy_args`, `unary_args`, `fill_args`, `hc_mix_args`, `hc_post_args`, `ple_gate_args`; indices in the namespaces
`opl::ew`, `scl`, `rms`, `glu`, `rope`, `getrows`, `setrows`, `fa`, `cpy`, `unary`, `fill`, `hcmix`, `hcpost`, `plegate`), written by `writer::add_<kind>` and read by `record::args_as`. These
structural rules hold on every device and are checked by `opl::check_args` (the host reader) and by the kinds
(BAD_RECORD):

- ADD and MUL: flags bit0 (b is one f32 scalar) only; the b row period is at least 1 in every record (1 with a
  scalar b). RMS_NORM: a weight's row period is at least 1; without a weight the word is ignored.
- GLU variant at most 2, UNARY func at most 5, ROPE mode bits 0–1 only, SET_ROWS_KV which at most 1;
  FLASH_ATTN's softcap word is 0 (the bits: -0.0 is refused too).
- Every preload reference lies inside the list's preload area (`pre_lines` lines): ROPE 4·n_tokens bytes at a
  line-aligned offset (the VU reads the positions as an SPM operand), GET_ROWS 4·n_ids at a multiple of 4,
  SET_ROWS_KV 8·n_rows at a multiple of 8, FLASH_ATTN the MSUM image of n_tokens rows (32 + 16·n_tokens bytes) at
  a line-aligned offset. The writer's entries (`pre_positions`, `pre_ids`, `pre_kv_idx`, `pre_msum`) are
  64-aligned, so every alignment holds for a reference to an entry's start.

Word semantics the kernels fix (the backend's contract). Where the table leaves a choice:

- Every full-mode kind has kind flags (word0 [23:16]) 0. Empty ops (n, rows, n_ids or n_tokens 0) are BAD_RECORD, except
  SET_ROWS_KV with n_rows 0, which pushes nothing (ticket none).
- ADD and MUL with FLAG_B_SCALAR: b is an f32 vector of per-row scalars and row r uses word r mod p (p = b row
  period): p = 1 one scalar for every row, p at least rows one scalar per row (Gemma's `inp_scale_rows` [1, T]:
  the c-vector form of VU §5.2), 1 < p < rows period blocks. The b stride word is unused with the flag. Without
  the flag a b stride of 0 broadcasts b row 0.
- SCALE: y = FA(FM(x, s), b): VOP.MULC by s12 = s, then VOP.ADDC by s13 = b only when b's bits are not 0 (-0.0
  adds), the bits VOP.MULCADD would give with a b row of copies of b.
- RMS_NORM: the weight rows are dense, L(n) = ceil(n/16) lines apart (no stride word).
- FILL: every word [0, n) of every dst row is the value word, as it is (`VOP.SETC` reads the s register that `SOP.MOVI`
  set: no rounding, no NaN canonicalization, no read of the old content), and the words [n, 16 L(n)) of each row are 0.
  The planner is UNARY's (rows of n up to 1,048,560, dst rows that do not overlap, a row that fits the ring budget:
  else SCRATCH).
- HC_MIX, HC_POST, PLE_GATE (§7.12): n_embd is a multiple of 16, so a stream row is whole lines (L = n_embd / 16) and the hc stream rows of
  a token are hc L dense lines; strides are lines between tokens. HC_MIX FULL: the grouped norm of `x` (W_NORM: hc rows of L lines, the RMS
  factor of each stream row), the product of `W_DOWN` (N_DOWN = N_LO + hc rows, K = hc n_embd) scaled by S_DOWN, the hc inject words (the
  words from N_LO on) stored as one line at `inject` (the words after them 0), SiLU on the first N_LO words, the product of `W_UP` (hc n_embd
  rows, K = N_LO), p = xn sigmoid(g) per stream, and the mixed row = S_PRE (((+0 + p_0) + p_1) + ...), the order of ggml-cpu's `hc_pre`.
  HEAD (the final mixer: N_DOWN = N_LO, no inject, the sum ((p_0 + p_1) + p_2) + ...), and PRE_ONLY (`x` is xn and `gate` the gate
  tensor, no weights: the DSV4_HC_PRE node alone) are the other two forms. The two words after FMT are reserved and none. HC_POST: dst =
  res + x w per stream, w = 2 sigmoid(inject word) (with POST the inject words are w), the rounding of a VU MULCADD. PLE_GATE: s = scale
  Σ a b per stream row, gate = sigmoid(sgn(s) sqrt(max(|s|, clamp))), dst = value gate per stream; with GATE_ONLY value is none and dst
  holds the hc gates in one line per token. The planners (`tsr/plan_hc.hpp`) are shared by the firmware and `supports_op`.
- QSA_SCORE and QSA_SELECT (SW-124 to SW-126). The index cache of a layer is two planes of E = 128: RAW (the V layout: the raw
  key of every token, quantized as q8_0) and MEM (the K layout: the pooled key at all four member cells of its pool). The
  descriptor PDESC is a preload entry (64-byte aligned): a header of 8 words {'QSDC', n_rows, n_kv, flags (bit0: the mask is
  asked for), 4 x 0} and, per token row, 8 words {flags (bit0 LINEAR), p0, nv, a, n_tail, tail0, tail1, tail2}. A LINEAR row has the
  visible pools p0 .. p0 + nv - 1 with the member cells a + 4 (p - p0) + k and the tail cells a + 4 nv + j; any other row reads
  POOL_IDXS (I32 [4, N_POOL]) and POOL_CELLS (I32 [N_POOL]), device tensors, and the tail words.
  With FLAG_POOL_ONLY or FLAG_SKIP_SCORE QSA_SCORE does not read the descriptor, and its preload entry is the header (`opl::pdesc_score_bytes`).
  QSA_SCORE: (1) the raw store: QACT A32 of the KRAW rows and KVST (V plane) at the preload cells, runs of consecutive cells. (2)
  Pooling: the entries of NEWP (I32 [4, N_NEW]) whose four cells are not all equal (equal cells are padding: skipped); per real
  pool and member k one ATTPV (G = 1, one group, LSUM, weight 1.0 at the cell) and one AMERGE INIT give the dequantized raw key;
  the four are added in order and scaled by 1/4 (the CPU's order), RMS-normalized (RED.SUMSQ post RMS, VOP.MULCB with KNORM_W),
  rotated (ROPE NEOX, position NEWPOS[i], stream 0), QACT A32, and stored with KVST (K plane) at the four member cells. (3) The
  score of each row (T <= T_MAX; not with POOL_ONLY or SKIP_SCORE): QACT A32 of the QIDX row, ATTQK over MEM (E = D = 128, G heads,
  one query token; a LINEAR row only over the groups from floor16(a/16) to ceil((a + 4 nv)/16), with the cell bounds [a, a + 4 nv)),
  then on the VU MAX with 0, MULC by W_HEAD, MULCADD over the heads in order, RED MAX per line. The SCORE row is the scores
  (L(n_kv) lines) then the group maxima (L(L(n_kv)) lines, group g at word g). Chunks of up to 512 groups, two score buffers.
  QSA_SELECT: nv <= K: every visible pool is kept. Else the candidates are the pools whose score is not NaN (the scores of
  QSA_SCORE are >= +0); the K largest are kept, at the K-th value ties go to the smaller pool, and with at most K candidates every
  candidate is kept; a NaN score is never kept. The mask row is +0.0 at the kept pools' cells and the tail cells and exactly -inf
  elsewhere, the padding words of the last line too. The RISC-V selects the K-th value of a LINEAR row of 512 pools or more by a sample and
  a band (SW-140) and of any other row, or when the band does not hold the value, with a four-pass radix over the f32 bits (256 buckets,
  u32 counts, a 1 KiB stack array). A row that is not LINEAR is checked before anything is selected: every member cell of every visible pool, the
  score cell of each pool when there are more than K, and the tail cells must lie in the cache (RET_BAD_RECORD). The VU builds the mask of a LINEAR row (SUBC tau, MULC 2^127 twice, MIN with
  0, then the RISC-V sets the edge words, the tail cells, the surplus ties and the NaN pools); the mask of any other row is set
  by RISC-V stores. One corner: a LINEAR score below tau by less than 2^-126 flushes to a tie and is kept (the reference has it).
  Nothing is written when the descriptor's MASK flag is clear (every row LINEAR with nv <= K: FLASH_ATTN reads its MSUM).
- ROPE: dst and src strides are lines between tokens; a token's heads are contiguous (H = n_heads · head_dim/16
  lines; ggml's [head_dim, n_head, T] views, also a fused-qkv view whose token stride is the qkv row); n_dims is at
  most head_dim (the unrotated tail is copied); mode bit1 (ATAB) needs a table (else BAD_RECORD) and makes the TS
  and freq_scale words unused; a table without ATAB is the freq-factor table (ROPE FF); freq_scale 1.0 sets no FS
  (FM(1.0, phi) = phi for every VU angle).
- GET_ROWS: an id that is negative or puts the row beyond 2^32 beats gets the LD beat 0xFFFF_FFFF, so the op fails
  with DRAM_RANGE (TILE_ERR on the op, never a panic); an id beyond its channel fails the same way at the DMA
  unit. The ids must lie inside the list's preload area (else BAD_RECORD).
- SET_ROWS_KV: word 10 (plane kind) is the KV format and must be 0 (q8_0); words 0, 1 and 11 (cache handle, row
  stride, stream) are informational and the plane base (word 8) is authoritative; row elements E are at most
  K_MAX; every index must have hi word 0 and a cell below 16·C·LG, else BAD_RECORD before any push. A cell
  written twice keeps the later row (DMA queue order).
- FLASH_ATTN: q head stride = D/16 (heads contiguous per token); dst token stride at least n_head·D/16 when T > 1;
  n_kv at most 2^20; E/64 in 1–511 (the 9-bit field); head_dim, n_head and n_head_kv agree with D, G and E; a
  GENERAL tile needs word 13 (the f32 mask copy) also when the MSUM is not GENERAL (AT §7.3); the flags word (word
  21): bit0 FA_NEW, bits [7:1] 0, bits [15:8] the preload line of the I64 new-cell indices, bits [31:16] their
  count (0 without FA_NEW). The backend points it at the layer's SET_ROWS_KV index entry (AT §6.6 rule 7, §12).

Shapes and device limits are the kinds' planners' (`tsr/plan.hpp`, section `M7 planning`: `tsr::plan_<kind>`, shared by
the firmware and the backend's supports_op, SW-20). `plan::dev_cfg` carries C (CFG0 NUM_CH), PCAP (CFG3), VL and
CAPS besides the MUL_MAT fields. A value of 0 means unknown, and a kind that needs it plans nothing (BAD_RECORD),
so a host that fills only the MUL_MAT fields keeps rejecting the other kinds.

### 7.3 Executor (`graph` kernel)

SPM layout (U200 defaults; L = `SPM_BYTES`/64 = 65,536 lines):

| Lines | Use |
|---|---|
| [L-16, L) | runtime argument range |
| [L-16-4096, L-16) | OPL area (256 KiB); a larger op list streams in two 128 KiB halves |
| below it, `pre_lines` (header, at most 256) | preload area |
| [0, rest) | scratch ring (`spm_ring`), about 3.7 MiB |

DTCM tables: `ticket[4096]` (the op's done ticket) and `pidx[4096]` (the op's first push index), 32 KiB in
total. The ticket table has one sentinel word in front (`TICKET_NONE`: a dep is looked up as entry dep + 1
with 0xFFFF wrapping to 0). The scratch ring's record table holds 128 blocks (2 KiB). The table of open
MUL_MAT_BEGIN records (below) takes 0.8 KiB.

Algorithm:

1. LD the header and the op list (or the first half) into the OPL area and join it; LD the preload entries
   and join once more, so a list with preload entries costs two joins at launch start and none inside the op
   stream. Validate magic, version, `n_ops` at most 4096 and (if VERIFY_CRC) the CRC. A failure returns
   0x8000_000x (below).
2. For op i = 0 … n_ops-1:
   1. The op's control-window accesses first, because each one invalidates the SPM line buffer (CC §10.5):
      with MARK, `TRACE_MARK` NODE_BEGIN | i; `pidx[i]` = `pidx_now()` (`ISSUE_PIDX`: exact and
      timing-independent); `RT_INFO` = i. Then read the record through the line-buffered SPM alias, in place
      (records are not copied, except one whose lines wrap the streamed OPL area). Check it (BAD_RECORD,
      BAD_DEP). A streamed list pushes the next chunk's LD when the next record starts in a new chunk (before
      this record's pushes) and reads `pidx[i]` again.
   2. `d` = after(ticket[dep0], ticket[dep1]).
   3. Call the kind handler with (args, d, ring). `args` points at the record's argument words in place, and a
      handler reads the words it needs before its first push (a push invalidates the line buffer). It
      allocates scratch (its writes also wait for the ring's release deps), pushes its tile ops, and returns
      one ticket T_i whose completion implies every tile op of op i is done (I1, CC §7). A MUL_MAT record
      first goes to the decode fast path, a short full-mode record to its kind's fast entry (both below).
   4. `ticket[i]` = T_i. The handler releases its scratch blocks with `after` = T_i. A MUL_MAT_BEGIN keeps its
      block until its END (below).
   5. Every 16 ops, and before every software join, read `QSTATUS` error bits. If an error is seen and
      STOP_ON_ERROR is set, stop pushing. This decision is timing-dependent but changes only which later ops
      are skipped; the result is an error either way.
3. Close the BEGIN records that are still open (below), then run `join_all()`.
4. Read `first_error()`. If it is nonzero, find the op i whose `pidx[i]` <= `ERR_PIDX` < `pidx[i+1]` and return
   i + 1. Otherwise return 0.

Executor return codes:

| Code | Meaning |
|---|---|
| 0 | success (DONE STATUS OK) |
| 1 … 4096 | the failing op is index ret-1 (DONE STATUS TILE_ERR, set by the runtime's R7 from the first error) |
| 0x8000_0001 | BAD_MAGIC |
| 0x8000_0002 | BAD_VERSION |
| 0x8000_0003 | TOO_MANY_OPS |
| 0x8000_0004 | BAD_RECORD (unknown kind, wrong n_args, slot overflow) |
| 0x8000_0005 | BAD_DEP (dep at or beyond its own index) |
| 0x8000_0006 | SCRATCH (the op cannot be planned in the ring) |
| 0x8000_0007 | CRC |

Codes from 0x8000_0000 up are negative as int32, so the runtime answers DONE STATUS KERNEL_ERR with them in RET
(§6.4).

Overlap (D3). The executor runs ahead of the units, limited only by credits and the ring. Independent ops
overlap on different units: Q, K and V projections, gate and up, and a ST of one op beside the MVM of the next.

Open MUL_MAT records (SW-90, SW-91). The DMA unit runs its queue in order, so the ST of a MUL_MAT holds back every
LD pushed after it until the MVM is done. A MUL_MAT_BEGIN leaves its ST to a later MUL_MAT_END, and the records
between them run under its MVM (§7.4). BEGIN keeps its ring block held and enters itself in the table of open records
(`exec.hpp` `mm_open`, reached through the ring, cleared at every launch, SW-4): its op index, the SPM lines of its y
rows, the block's release slot, the destination handle and stride, T, the lines per row and the MVM's ticket. END
finds its BEGIN by the op index, pushes the ST with a dependency on that MVM, releases the block with the ST and
returns the ST. BEGIN's own ticket is its last LD, a DMA ticket: a record that overwrites the x rows or the addend
waits for it (the DMA queue order implies it), and a record that reads y depends on END. Records between BEGIN and
END do not read or write the BEGIN's y rows (the builder's rule, §9.3; the race detector reports a violation).
The table has eight entries. Four rules make every list legal, whatever the order of its records (the builder
pairs BEGIN and END, the rules are the safety net):

1. END of an open BEGIN pushes the STs, releases the block and frees the entry.
2. A BEGIN that finds eight entries open closes the oldest first: it pushes its STs and releases its block as its
   END would. The BEGIN is marked closed (a bit per op) and its last ST replaces its ticket in the ticket table. Its
   END then pushes nothing and returns that ticket.
3. A ring allocation that is refused (`spm_ring::alloc` answers `SPM_NONE`, which ends a launch with SCRATCH) while
   BEGINs are open closes every open BEGIN and allocates once more. Every kind allocates through `kf::alloc_g`, and
   a fast path whose allocation fails returns to its general path, so this is one function. The retry's deps are the
   closed blocks' release tickets, as for any released block. The rule does not ask whether a held block caused the
   refusal: a multi-tile record's probe for a second buffer that finds no room beside its live block closes the open
   BEGINs too, and their overlap with the records after them is lost (the result stays correct). A list that
   wants the overlap keeps the held blocks and the distance from BEGIN to END small against the ring's budget (§6.7).
4. At the end of the list, and when the loop stops on a refused record, every open BEGIN is closed before
   `join_all()`. When the executor stopped on a unit error (STOP_ON_ERROR) or a failed executor load, nothing more
   is pushed and the open BEGINs stay open: the next launch starts with an empty table.

An END that names no open or closed BEGIN (none at that index, END twice, a MUL_MAT, a later record) is BAD_RECORD,
as is a BEGIN of more than one T-tile, with kind flags, or with a flag combination MUL_MAT refuses. An ST pushed by
rule 2, 3 or 4 lies in the push-index range of the record that triggered it, and an error of that ST is reported
against that record. END's own ST lies in END's range: a DRAM error on the y rows names END, an error of the LD,
QACT or MVM names BEGIN. All four rules depend on the list and the ring only, so the pushes are the same under
every schedule (§4.7).

Hot path (SW-35). The per-record RISC-V cost sets how far the executor runs ahead (§7.8). The rules:

- Records are read in place. The kind table in .rodata holds per kind the handler, word0's expected n_args and
  reserved bits and the minimum slot count, so the record checks are two compares. Variants of the loop
  (`op_loop`) exist for in-place and streamed lists, and without MARK and SERIAL. With MARK (a PROF launch)
  the record's NODE_BEGIN marker comes before the record is read, so a malformed record has its marker too.
- MUL_MAT's decode fast path (`k_mulmat.hpp`, `mulmat_t1_fast`): for T = 1 a leaf function reads its argument
  words in place, plans with `plan.hpp`'s `mm_plan` (shifts only, no divide), allocates with
  `spm_ring::alloc_dma_first` (the ring's release tickets of the blocks it reuses are earlier ops' STs, which
  the DMA queue order implies for the first LD: no deps and no software join), takes one `ISSUE_CREDIT` read
  for the op's 4–5 pushes when the per-unit fields and the issue-FIFO bound cover them, and pushes exactly the
  ops, words and deps of `kind_mulmat`. Every other case (T not 1, a record `kind_mulmat` refuses, a ring
  wrap, reused blocks released by another unit) returns before changing anything, and `kind_mulmat` runs it.
- MUL_MAT_BEGIN and MUL_MAT_END have fast entries of the same form (`kind_mulmat_begin_fast`, `kind_mulmat_end_fast`,
  called through the kind table). BEGIN's takes T = 1 and the cases `mulmat_t1_fast` takes, with a free table
  entry. END's takes an open BEGIN whose rows are one ST (T = 1 or dense rows) and a record with no dependency
  but DMA ones. Everything else is the handler's general path. END meets the 350-cycle requirement of §7.8, BEGIN
  does not: it pushes what MUL_MAT's fast path pushes except the ST, and costs about as much as MUL_MAT, which is
  not one of the short kinds of §7.8 either (SW-95).
- `spm_ring` (§6.7) is O(1) amortized (a power-of-two table of 4-word records, 128 blocks): the executor can
  run further ahead before a full table makes `alloc` join its oldest block.
- `exec_state` (`opl.hpp`, symbol `__tsr_exec_state`) counts the MUL_MAT records that left the fast path and
  the ring's software joins; a launch rejected before step 2 reports 0 (nothing carries over, SW-4).

A fast path never changes what is pushed: the tile-op order, operand words, deps and scratch placement of
every record are fixed by the kind. The tests pin it: `fw_m6_e2e` and `fw_exec_rv` compare digests of their
captured launch traces (push records, DONE, expect regions; `tests/fw_trace_digest.h`) with recorded ones;
`fw_kernels_host` runs T = 1 records through `mulmat_t1_fast` and through the general path on twin simulators
and compares every push, and a MUL_MAT_BEGIN followed by its END (fast entries and general paths) with the MUL_MAT; `fw_hdr_host` compares the ring's blocks, deps and joined tickets with the reference
algorithm; `fw_exec_rv`, `fw_m6_e2e` and `fw_m6_perf` assert PERF PUSH_STALL = 0 (CC §7.3). A deliberate
change of these pushes is a decision: record it here and update the digests. Planning stays in the firmware
(SW-20).

Full-mode kinds in the executor (SW-36, SW-37, SW-39):

- Kind table. Kinds 0x11–0x1B have handlers (`exec.hpp`), argument counts and, for the ten short kinds (all but
  FLASH_ATTN), a fast entry `kind_<name>_fast`; `zz_kind_stubs.cpp` defines each weakly (a handler as BAD_RECORD
  "not in this image", a fast entry as "not taken") and a kernel source's strong definitions replace them. A
  wrong n_args is the record check's BAD_RECORD, before any handler.
- Dispatch (SW-37). A full-mode record goes to its fast entry first, with the record's argument words in place, its
  kind flags and d from the loop's registers: a leaf in its common path, which takes the record and returns
  its ticket, or returns KIND_NOT_FAST having pushed and changed nothing. The executor then calls the kind's
  handler out of line. The handler begins with the same fast entry, so both push the same ops. FLASH_ATTN and
  the test kinds keep the direct handler call.
- The one-tile block (SW-36). Every single-tile record of a DMA-bracketed kind uses one fixed SPM block below
  the preload area (`plan.hpp` `one_block_lines`: 1,024 lines on the U200) instead of a ring block: ADD, MUL,
  SCALE, RMS_NORM, GLU, ROPE and UNARY (their only tile), GET_ROWS and CPY (every copy tile) and SET_ROWS_KV
  (every run). A tile is DMA-bracketed when its first write to the block is an LD, its last read a DMA op (ST,
  KVST) and every other op on it lies between them by deps. The DMA unit runs its queue one op after another
  (CC §8.3), so the next such tile's first LD starts after this tile's last DMA op: the lines need no dep, no
  ring record and no release, and no concurrency is lost. MUL_MAT and FLASH_ATTN keep the ring, whose planning
  budget `ring_budget` is 60,144 lines on the U200. The block size is a trade: the budget sets MUL_MAT's
  prefill T-tile, and 1,024 lines keep the T-tile of the common output heads. A GLU row that does not fit the
  block takes a ring block. `plan.hpp` pins the T-tiles of the test shapes by `static_assert`.
- s-register shadow. `kind_ctx::sreg_valid` and `sreg_val` record, per launch, the s registers whose last
  writing push was an `SOP.MOVI` and its value; `sreg_movi` pushes a MOVI only when the shadow does not
  already hold the value (RMS_NORM's 1/n and eps, ROPE's TS and M, SCALE's s and b repeat across records). A
  push that writes s[i] otherwise (RED with TO_S, SOP other than STS) clears bit i (`sreg_clobber`) in the
  same record. The shadow starts empty at every launch (SW-4) and depends only on the pushes (§4.7).
  Registers: RMS_NORM s1 (RED TO_S result), s2 = 1/n, s3 = eps; ROPE s4 = M, s5 = TS, s6 = freq_scale; SCALE
  and scalar-b ADD and MUL s12, s13.
- Staged-word reuse (SW-39). A fast path's push skips the `ISSUE_W` stores of words the previous push of the
  same record staged with the same value (CC §5.1 keeps staged words; WMASK is unchanged, so the pushed words
  are exactly the op's). The SKIP claims are static per call site, and host builds store every word and check
  each claim.

DTCM state is rebuilt at every launch (SW-4).

### 7.4 MUL_MAT kernel

The kernel follows the lowering of [spec](../spec.md) §12, so its numerics match the recorded model traces bit for
bit (`traces/model-v1conv` checks this). Every trace of that set has T_MAX 1, so the push-stream comparison there
covers single-tile ops only; for T > T_MAX the kernel pushes the LD of tile t+1 before the ST of tile t (the double
buffering below). Per T tile (`plan.hpp`, T_MAX and the ring budget):

1. LD x (tile).
2. If an addend is present, LD the addend rows into the y block (the bias row repeated when its stride is 0).
3. QACT (A32 for Q8_0, A256 for Q4_K).
4. MVM with ACC when there is an addend or ACC_DST.
5. ST y.

Fusing a bias or residual through ACC gives y = addend + W·x with one f32 addition. f32 addition is commutative, so
this is bit-identical to ggml's separate ADD on the device. Tiles are double-buffered in the ring: the LD of tile
t+1 waits only for the QACT that read its buffer.

MUL_MAT_BEGIN and MUL_MAT_END (0x20 and 0x21) split a MUL_MAT of one T-tile into two records. BEGIN pushes steps 1 to
4 with the ops, words, deps and order of MUL_MAT's, in one ring block of T × lpt lines that it does not release, and
returns the ticket of its last LD. END pushes step 5, the ST of the y rows (one ST for dense rows, else one per row,
the first with a dependency on the MVM), releases the block with the last ST and returns it. The numerics are
MUL_MAT's: the same tile ops on the same operands. A BEGIN and an END that follow each other push exactly the ops of
a MUL_MAT record. The records between them run under the MVM, which streams the weights, while the DMA queue is free
for their LDs. The executor keeps the open records in a table and closes them when a rule needs it (§7.3). A BEGIN
closed before its END pushes its ST without END's dependencies, so every dependency of the ST (an earlier reader or
writer of the y rows) belongs on the BEGIN: the ST follows the BEGIN's LDs in the DMA queue, so what the BEGIN waits
for the ST waits for too.

### 7.5 Full-mode kernels

Kernel sources: `sw/ctrl/kernels/k_elem.cpp` (ADD, MUL, SCALE, UNARY, FILL and the element-wise tile engine),
`k_glu.cpp`, `k_rows.cpp` (GET_ROWS, CPY), `k_norm.cpp` (RMS_NORM), `k_rope.cpp`, `k_kv.cpp` (SET_ROWS_KV),
`k_fattn.cpp` (FLASH_ATTN); planners `tsr/plan_elem.hpp`, `plan_norm.hpp`, `plan_attn.hpp`; references
`sw/ctrl/ref/elem_ref.cpp`, `rmsnorm_ref.cpp`, `rope_ref.cpp`, `kv_ref.cpp`, `fattn_ref.cpp`. Each kernel's header
comment states its tile-op sequence; the table summarizes them.

| Kind | Tile composition (primitives from VU/AT) | Scratch (lines, per tile) | Numerics reference |
|---|---|---|---|
| ADD/MUL/SCALE | per row tile (one at decode shapes; else MUL_MAT's double-buffered tiles, §7.4): LD the a rows, LD the b part (b rows, b row 0 for a broadcast, the p rows of a period, or the scalars' line(s)); VOP ADD / MUL in place (b stride L, or 0 for a broadcast; one VOP per period block, VU §9); with FLAG_B_SCALAR VOP ADDC / MULC with `cmode` 2 (the scalars as a c vector: one row, per-row scalars such as Gemma's `inp_scale_rows`) or `cmode` 1 (one scalar for several rows: SOP.LDS s12 from the loaded line); SCALE: SOP.MOVI s12 = s (s13 = b when b ≠ 0) through the s-register shadow, VOP.MULC c = s12, then VOP.ADDC c = s13 (the bits of MULCADD with a b row of copies of b); ST | rows·L + the b part (the VOPs are in place); a single tile in the one-tile block (§7.3) | `elem_ref.cpp` (`tsr_ref_vop` per row) |
| RMS_NORM (+weight) | per row tile, block [x rows \| w \| per-row vector]: LD x, LD w (one row for period 1, the tile's rows for p > 1; tiles never cross a period block), `SOP.MOVI` s2 = 1/n and s3 = eps through the shadow, `RED.SUMSQ` (post RMS, sk = s2, se = s3; after the tile's last LD) → s1 (one row) or the per-row vector, `VOP.MULCB` in place (`cmode` 1 / 2, b = w with stride 0 for period 1), or `VOP.MULC` without weight; ST. Per-head norms (Gemma q / k / v norms) are the same ops with rows = n_head·T and n = head_dim (VU §8.1; one record per tensor: VU §8.1's fused q / k / v form has one weight and no OPL record) | rows·L + w + ⌈rows/16⌉ | `rmsnorm_ref.cpp` (same order); bit-identical to the spec's 7-op lowering `docs/spec.md` §9 (VU §6.2) |
| GLU | LD gate rows, LD up rows, VOP SWIGLU / GEGLU16 / GEGLU in place on the gate rows, ST | 2·rows·L | `elem_ref.cpp` (`tsr_m_silu`, `tsr_m_gelu16`, `tsr_m_gelu_tanh`) |
| ROPE | per token tile (one at decode; else multiples of 16 tokens so the positions start on a preload line): LD x (H = n_heads·head_dim/16 lines per token), LD the freq-factor (or A) table (per tile), `SOP.MOVI` TS, M and freq_scale through the shadow (freq_scale only when ≠ 1.0), ROPE over the tile's tokens in place (positions: the I32 words in the preload area, read by the VU as an SPM operand), ST | tokens·H + table | `rope_ref.cpp` (`tsr_ref_vu` ROPE, VU §6.7) |
| GET_ROWS | per tile: one LD per run of consecutive ids when the source rows are dense, else per id (the RISC-V reads the ids from the preload area), one ST for dense dst rows; a row beyond half the budget moves in chunks | tile rows·row lines; the one-tile block when it fits | copy (`elem_ref.cpp`) |
| SET_ROWS_KV | per run of consecutive cells (index order, at most 64 rows): LD the source rows, QACT A32 (K = E, at most T_MAX rows per QACT), KVST of the run (AT §5.1) | run·(E/16 + QA_LINES(A32, E)); the one-tile block when it fits | `kv_ref.cpp` (`tsr_qact` + `tsr_ref_kvst` per row) |
| FLASH_ATTN | AT §6.6 (normative; reconciled with `tsr_ref_fa`: query tiles, the head subsets inside each chunk, the shared chunk planner `sw/sim/include/tsr_fa_plan.h`): per query tile LD Q, QACT per token; per chunk ATTQK per head subset (FAST) or ATTQK + AMASK (GENERAL), ASMAX, ATTPV per head subset (LSUM), AMERGE, with ATTPV / AMERGE issued one chunk behind ATTQK / ASMAX; ANORM; ST. Buffers S[3], P[2], MK[4] and, for GENERAL chunks, the mask rows M[2] (AT §7.1; the mask LD into M[k mod 2] waits for the AMASK of chunk k − 2), every op ≤ 2 deps | one ring block per op (`plan_attn.hpp` `fa_plan`: 18,948 lines for Qwen2.5-32B decode) | `fattn_ref.cpp` (`tsr_ref_fa`, AT §13.1) |
| CPY | LD rows, ST rows (one run when dense on both sides); rows beyond half the budget in chunks | block; the one-tile block when it fits | copy (`elem_ref.cpp`) |
| UNARY | LD, VOP func in place (TANH, GELU16, SILU, EXP, GELU, SIGMOID), ST | rows·L | `elem_ref.cpp` (`tsr_ref_math`) |
| HC_MIX | per tile of tokens in one ring block: LD x and the norm weight, RED.SUMSQ and VOP.MULCB (RMS_NORM with a weight of period hc), QACT, MVM of the down matrix, VOP.MULC by S_DOWN, ST of the inject line, VOP.SILU, QACT, MVM of the up matrix, VOP.SIGMOID, VOP.MUL, the sum over the streams as VOP.ADDC (p_0 and +0; HEAD: VOP.ADD of p_0 and p_1), VOP.ADD and a closing VOP.ADDMULC, ST | one tile's block (`plan_hc.hpp` `hc_mix_layout`) | `hc_ref.cpp` (`tsr_ref_hc_mix`) |
| HC_POST | LD res, x and the inject lines; VOP.SIGMOID and VOP.MULC by 2 on the inject lines; per token VOP.MULCADD with x at row stride 0 and the weights as the row vector; ST | tile tokens · ((hc + 1) L + 1) lines | `hc_ref.cpp` (`tsr_ref_hc_post`) |
| PLE_GATE | LD k, q and the value; VOP.MUL, RED.SUM, VOP.MULC by the scale; per stream SOP ops for |s| = MAX(s, FM(s, -1)), the clamp, SQ and the sign (MIN(MAX(FM(s, 2^127), -1), 1)); VOP.SIGMOID; per token VOP.MULC of the value (row stride 0) by the gates; ST | tile tokens · ((2 hc + 1) L + 2) lines (GATE_ONLY: 2 hc L + 2) | `hc_ref.cpp` (`tsr_ref_ple_gate`) |
| FILL | `SOP.MOVI` s12 = value (through the shadow), one `VOP.SETC` (c = s12) over a ring block of one tile, one ST per tile from that block (every row is the same bits). No LD: the VOP waits for the block's ring deps, the first ST for the VOP and the op's deps. No fast path | tile rows·L | `elem_ref.cpp` (a raw store, SW-109) |
| QSA_SCORE | one ring block of the layout of `plan_qsa.hpp`: raw store per tile of 16 rows (LD, QACT, KVST); pooling per tile of 16 entries (LD ids and positions, join, RISC-V one-hot lines, per member ATTPV + AMERGE INIT, VOP ADD x3, MULC 0.25, RED.SUMSQ, VOP.MULCB, ROPE, QACT, KVST x4); score per row and chunk (ATTQK per head subset, VOP MAX, MULC, MULCADD, RED MAX, two ST). A SYNC NOP carries the ring deps to the first op of each unit. No fast path | stage 1 to 3 in one block (about 9,000 lines at 4 heads, 512 groups) | `qsa_ref.cpp` (`tsr_ref_kvst`, `tsr_ref_attpv`, `tsr_ref_amerge`, `tsr_ref_attqk`, the VU references) |
| QSA_SELECT | per row, one ring block [mask \| score lines \| maxima \| zero \| pool indices \| pool cells]: VOP.SETC -inf over the mask row, LD the score lines (a LINEAR row: its groups; else all lines and the pool lists), join, RISC-V select (sample and band of a LINEAR row, else radix), the VU mask ops of a LINEAR row, join, RISC-V corrections, ST. One join per phase, as MOE_ROUTE. No fast path | per row: 2 L(n_kv) + the lists | `qsa_ref.cpp` (the selection by sorting, the VU functions of the indicator) |

The numerics of a composite kernel are defined by its tile-op sequence. A host C++ reference in `sw/ctrl/ref/`
composes the same `tsr_ref` calls in the same order, and the kernel tests compare the firmware against it
bit-exactly. Changing a sequence changes logits, so the change is a kind revision (§6.9) with new klcheck
baselines.

### 7.6 `selftest` kernel (SW-28)

| Id | Test |
|---|---|
| 1 | LD/ST round trips on every channel: 1, 63, 64, 65 and 4,096 lines, cross-channel copies |
| 2 | QACT A32/A256 on host-written data |
| 3 | MVM Q8_0 and Q4_K: T = 1, T = T_MAX, ACC |
| 4 | each VU function and reduction |
| 5 | each AT op |
| 6 | concurrency: a pipeline of independent matrix-vector ops on all units |
| 7 | errors: DRAM_RANGE, ILLEGAL_OP, BAD_DEP, DEP_FAILED chain, QABORT then QCLEAR recovery |
| 8 | SPM window byte/half/word, ordering of a store before a push |
| 9 | log records and PING |
| 10 | credits: fill every queue under QHOLD; each credit must read 0 (exact under the hold, §4.7) |
| 11 | GDN: four heads of 20 × 128 (two out of place, two in place) with LD, `SOP MOVI` of alpha and beta, the op and ST; runs only when `CAPS` bit 8 is set, otherwise the kernel returns RET CAPS (VU §7.12) |

`tsr-selftest` runs each test on the device and, in process, on the simulator with the same image, inputs and
args. It compares DONE, every output byte and the per-unit completion counts.

### 7.7 `replay` kernel

1. LD chunk 0 (and chunk 1) of `push.bin` into the buffers, then read `base_u` = `ISSUED_SEQ[u]` for every unit
   and `pidx0` = `ISSUE_PIDX`, so that no push of the kernel lies between the replayed records of a stream of up
   to two chunks.
2. Stream `push.bin` through SPM in double-buffered chunks (at most 1,364 records = 1,023 lines; without BUF the
   two buffers sit just below the runtime argument range). The kernel's own later chunk LDs are added back when
   DMA deps are mapped.
3. For each record:
   - kind 0: issue the words with the push value and deps mapped back as (u, base_u + rel_seq); with flag SERIAL,
     the deps are replaced by the ticket of the previous kind-0 record (a dependency chain: with I1 this gives
     strictly sequential execution);
   - kind 1: write QCTRL;
   - kind 2: write TRACE_MARK.
4. Run `join_all()`. RET = 0 if no unit is in error state, else 1 + (`ERR_PIDX` of the first error - `pidx0` - the
   kernel's own chunk LDs pushed before it), i.e. relative to the first replayed record; the runtime reports the
   error record itself in DONE r3–r6 (EX §4.6). Negative RET (KERNEL_ERR): 0x8000_0101 BAD_ARGS, 0x8000_0102
   TOO_LONG (more than 130 chunks), 0x8000_0103 STREAM (a chunk LD failed).

### 7.8 Performance targets (estimates)

These are design targets. The test harnesses `fw_exec_perf`, `fw_m6_perf`, `fw_exec_perf_m7`, `fw_kernels_*_perf`,
`fw_kvfa_perf` and `fw_m7_layer_perf` measure them on the simulator with `TSR_SIM_SCHED=fixed` and report "work",
the RISC-V's busy cycles up to the launch's last op push without the iterations of wait loops after their first
test (`fw_prof.h`).

- Executor: at most 400 RISC-V cycles of work per graph op on average, on the CC §3.2 maxperf configuration with
  deep queues. For a small decode layer (about 25 ops per layer against about 230 µs of MVM time) the RISC-V then
  stays ahead of the MVM, which never idles on issue. The design requirement is the issue rate, not the cycle
  count.
- Short full-mode kinds: at most 350 RISC-V cycles of work per decode record for ADD, MUL, SCALE (also with a bias),
  RMS_NORM, GLU, ROPE, UNARY, GET_ROWS, CPY, SET_ROWS_KV and MUL_MAT_END at the decode shapes, checked by `fw_exec_perf_m7`
  (`--strict` asserts it for every kind). Records outside those shapes may exceed it: per-head norms with more
  than one row, ROPE with a freq-factor table or freq_scale other than 1, and records whose s-register values
  change (each MOVI is one push more).
- Issue loss: against a near-ideal issuer (F_RV = 4 · F_CORE), `fw_m7_layer_perf` reports the cost of the
  RISC-V's speed for one whole decoder layer. It comes from the DMA queue depth (8 entries fill with the decode
  chain's LD and ST ops waiting behind an ST that waits for its MVM) and from FLASH_ATTN's own planning time on
  the critical path between V and the output projection.
- Launch: EX §4.11 (empty-launch round trip at most 10 µs; descriptor push to kernel entry at most 5 µs; answer
  record to host at most one poll interval).
- Image size: ITCM at most 120 KiB of 128 KiB (SW-116); DTCM at most 56 KiB of 64 KiB including the 8 KiB stack,
  the 512 B trap stack and the 32 KiB executor tables. The budget applies to the production image
  (`tsr-fw.elf`; `fw_elf_image`, `fw_elf_test_image`); test images (production plus test kernels) are stamped
  against the whole ITCM. `tsr-elf size` reports the sections.

### 7.9 MoE kinds (SW-60 to SW-66, SW-76, SW-77)

Sources: `sw/ctrl/kernels/k_moe.cpp`, planners `tsr/plan_moe.hpp`, references `sw/ctrl/ref/moe_ref.cpp` and
`tsr_ref_moe_route` (`sw/sim/tsr_ref_vu.c`), backend `tsr-build.{h,cpp}` and `ggml-tesseract.cpp`. The spec
side is [spec](../spec.md) §4 (expert tensors) and §13.

The graph. llama.cpp's `build_moe_ffn` emits per layer: the router MUL_MAT (`ffn_gate_inp`, F32 in the GGUF),
SOFT_MAX, ARGSORT (descending) with a VIEW of the first k, GET_ROWS of the probabilities by those numbers,
SUM_ROWS, CLAMP, DIV, the expert input norm, MUL_MAT_ID for gate and up (one tensor `ffn_gate_up_exps` or two),
the GLU, MUL_MAT_ID for down (with `ffn_down_exps.scale` as its operand src[3], `ggml_mul_mat_id_ext`, SW-110),
the MUL by the normalized weights, and the VIEWs and ADDs that sum the experts. Models
differ in the router input (some put RMS_NORM, SCALE and MUL by `ffn_gate_inp.scale` in front), in the expert
tensors (one gate-up tensor with a GEGLU of two views, or two tensors with a SWIGLU) and in the per-expert
output scale (without it the down MUL_MAT_ID is lowered alone). `hparams.expert_weights_scale` is 0 for the
Qwen3 MoE family, so no SCALE node follows the DIV. Nothing is patched in llama.cpp (SW-77).

SW-60 Expert tensors (EXP_STRIDE). A 3D tensor `[K, N, n_expert]` whose name contains `_exps` is placed as a
weight with `n_expert` matrices of N × K: expert e at `W_OFF + e × EXP_STRIDE` on every channel, with
`EXP_STRIDE` = `R × ROW_BEATS` beats ([spec](../spec.md) §4); one expert MVM uses all four channels, as a
dense MUL_MAT does. `tsr_store_expert_rows` and `tsr_load_expert_rows` scatter and gather per expert. The
conversion at load is the dense one (Q5_0 and Q6_K to Q8_0), a split upload stages the tensor and stores it
when complete, and an ANY-buffer source converts lazily with the expert count in the cache key. Other 3D
tensors stay raw. The router is an ordinary 2D weight converted to Q8_0 ([spec](../spec.md) §5). A float 2D weight of fewer than 16
rows is a gain table and stays raw like a 1D vector (SW-117).

SW-61 MOE_ROUTE (0x1E, 9 words `LOGITS, LOGITS_STRIDE, IDS, IDS_STRIDE, W, N_EXPERT, N_USED, T, FLAGS`;
`opl::moer`). Per tile of 64 tokens (one ring block, `plan_moe.hpp`):

1. LD the logits rows; the softmax on the VU (RED.MAX to a vector, VOP.EXPSUBC with that vector as c, RED.SUM
   with post-op RCP, VOP.MULC); join.
2. The RISC-V selects per token the k largest probabilities by integer compares on the words and writes the
   selected values to one line and the numbers to another. RED.SUM with post-op RCP over the k values and
   VOP.MULC give the weights; join.
3. For T > 1 the RISC-V packs the weights (k words per token). The STs write the numbers into the first line
   of each row of the IDS tensor (rows `IDS_STRIDE` lines apart, words k to 15 of the line are 0) and the
   weights, packed, into W (the DIV result `[k, T]`).

The arithmetic is `tsr_ref_moe_route` (VU §6.2 trees, EXPK, RC): `m` = max, `e` = EXPSUB(l, m), `r` = RC(tree
sum of e), `p` = FM(e, r); `(id, q)` = the top k of `p`; `r2` = RC(tree sum of the k values q in selection
order), `w` = FM(q, r2). ggml's graph does the same with `expf`, a double sum and a true division, so the
device differs at rounding level and its weights sum to 1 within 1e-6. The CLAMP is not computed: the k largest
of n probabilities sum to at least k/n, so the clamp is the identity for every row without a NaN (the builder
requires `clamp_min × n <= k`), and a NaN passes it.

SW-63 Tie rule and NaN. The selection is the order of the VU TOPK (VU §6.8): the DAZ'd value under the total
order (-inf < … < +inf < NaN), larger first, equal values by the smaller index; every NaN is the canonical NaN,
ranks first, and ties by the smaller index. The firmware insertion loop (`select_topk`) is checked against
`tsr_ref_topk` (`fw_kernels_moe_host`); its scan is SW-135. ggml's CPU sorts the indices with `std::sort`, so equal values come out
in an unspecified order and NaN breaks the strict weak ordering; the device's order is the defined one.

SW-62 MUL_MAT_ID (0x1F, 17 words `DST, DST_STRIDE, X, X_SLOT_STRIDE, X_TOK_STRIDE, IDS, IDS_STRIDE (bytes), W_OFF,
EXP_STRIDE, FMT, N, K, T, N_USED, N_EXPERT, SCALE, FLAGS`; `opl::mmid`). A (token, slot) pair is one row of a
MUL_MAT against `W_OFF + id × EXP_STRIDE`. The x rows are shared by the slots (`X_SLOT_STRIDE` 0: gate-up) or one per
slot (down); y row (token, slot) is row `token × N_USED + slot` of the dense dst. With a `SCALE` table (F32
`[n_expert]`) a y row is multiplied by `table[id]` (VOP.MULC with an s register) before its ST. The handler LDs a
chunk of the ids rows (up to 128 lines) and the scale table into the one-tile block, joins, and reads the numbers
with the RISC-V. An id outside [0, N_EXPERT) gets W_OFF 0xFFFF_FFFF: the MVM fails with DRAM_RANGE and the launch
ends with TILE_ERR on this op. The returned ticket is the last ST. The numerics are the dense MUL_MAT's
(`mulmat_ref_token`), then `tsr_ref_vop_elem(MULC)` with the scale. A row does not depend on the other rows of its
tile, on T or on the number of weight streams, so every path gives the same bits. The planner
(`tsr/plan_moe.hpp`: `mmid_geometry`, `mmid_grouping`, shared with the host's `supports_op`) names the path of a
record.

The per-token path takes T = 1 (a decode token) and every record without a grouped geometry. It takes one ring block
per token, `[x | QA | y_0 … y_(k-1)]`, runs one MVM of one row per slot, and pushes LD, QACT and MVM of slot j + 1
before the ST of slot j (MUL_MAT's double buffering).

The grouped path takes a record with T > 1 when a tile of at least two rows plans. `group`, the rows of a full tile,
is the T-tile of `mm_plan` for T tokens: at most T_MAX, at most T, two tiles in the ring budget. The head block in
the one-tile block then holds the ids chunk, the scale table and a pending table. The pending table has, for each of
the first 256 experts, a slot of the least power of two of at least `group − 1` words for the pairs
`(token << 4) | slot` that wait for a full tile. A byte count per expert on the stack says which entries are valid.
The handler visits the pairs in order, token by token and slot by slot. A pair of an expert at or above 256, or with
a bad id, runs alone in a tile of one row. A pair of an expert with fewer than `group − 1` pending pairs is stored.
Any other pair runs in one tile with the `group − 1` pending pairs of its expert. After the last token the experts in
order run their pending pairs, one tile each. So every expert runs in full tiles except one partial tile per record,
whatever the size of the ids chunk. A planner that finds no tile of two rows (T_MAX 1, or a ring budget below four rows) or
a head block above the one-tile block gives the per-token path.

A tile of m rows of expert e is one ring block `[x_0 … x_(m−1) | QA_0 … QA_(m−1) | y_0 … y_(m−1)]`. Its front is m LDs
(row i from `X + token × X_TOK_STRIDE + slot × X_SLOT_STRIDE`; with a shared x row each pair still loads the row of
its token), one QACT of m rows and one MVM of m rows against the weights of e. Its back is, with a scale table,
`SOP.MOVI` of the scale of e and one VOP.MULC over the m rows (one per row when the rows are further apart than a VU
stride reaches), then m STs. The pushes follow `mulmat_tiles`: the front of tile 0; for every further tile its
front, then the back of the tile before; the back of the last tile at the end. The DMA queue so sees the LDs of tile
i + 1 before the STs of tile i, and they run while the MVM of tile i streams. The handler holds the one tile whose
back is not pushed. When the ring has no room for the next block beside it, the back of the held tile goes first.
Every op depends only on ops pushed before it, so no queue depth can make the pushes wait for an op that is pushed
later. The pending table needs no dep: only the RISC-V touches it, after the join of the first ids LD. The pushes
depend only on the record, the ids and the ring (§4.7).

Joins. Both kinds wait inside the op stream, which the executor contract forbids to other kinds
(`tsr/exec.hpp`): MOE_ROUTE twice per tile of 64 tokens, MUL_MAT_ID once per chunk of ids (a single-token record that hits the launch's cache of the numbers, SW-137, joins on its scale table and weights only, after its first MVMs are queued). The wait is on the
handler's own ops; records already pushed keep running and only the issue of later records stops. A grouped
MUL_MAT_ID joins with a tile held: its MVM is queued and runs during the join.

SW-64 Backend: fusion of the router and the scale chain. supports_op takes MUL_MAT_ID and, with the kinds in
the image, the nodes of the two chains by their local shape. `tsr_build_fusion` finds the groups node for node
with the use counts of llama.cpp's graph. The SOFT_MAX heads six nodes that become one MOE_ROUTE record (ids
into the ARGSORT tensor, weights into the DIV tensor). The MUL_MAT_ID heads REPEAT, GET_ROWS and MUL: its
record carries the scale table, writes its own tensor, and a CPY record moves the result into the MUL's tensor
(no record when the allocator put both at the same address). A group member that did not fuse aborts at
graph_compute naming the node: a graph other than llama.cpp's `build_moe_ffn` is not supported. `TSR_KINDS`
without MOE_ROUTE leaves the router chain on the CPU; without MUL_MAT_ID the experts stay on the CPU.
The scale chain is the form of the graphs that llama.cpp builds when the per-expert scale is not an operand of the
MUL_MAT_ID; the pinned llama.cpp passes it as src[3] (SW-110), and the chain remains in the builder for synthetic graphs.

SW-135 The scan of the selection. `select_topk` fills a table of the k largest keys (descending, a key behind equal keys) from
the first k words, then scans the rest in three stages that give the table the plain insertion scan gave. While the k-th key is
below 2^31 (a negative number is among the k largest; a softmax never gives that) the scan is the plain one. Otherwise the k-th
key `kmin` has bit 31 set, and a word whose raw bits are not above `kmin - 2^31` has a key that is not above `kmin`: a positive
finite or zero word has the key `bits | 2^31`, a subnormal the key 2^31 of zero, and under the NaN key every positive NaN too. One
unsigned compare of the raw bits so rejects the word; a word above the threshold computes its key (a positive finite normal number by
one OR) and may still be rejected. A word enters only with a key above `kmin` and goes behind equal keys, and `kmin` only grows, so
the table and the order of equal keys by index are those of the plain scan. The values are read again from the words at the end.
Tests: `fw_kernels_moe_host` (rows of random words, special words, positive words of every exponent, ties at the threshold, softmax-like rows;
tsr_ref_topk) and `fw_kernels_moe_rv`; `test_fw_moe_rv IMAGE perf` prints the core cycles of the routing record.

SW-136 MUL_MAT_ID FOLD. The down projection of one token can fold the multiplication by the router's weights and the sum of
the slots into its record, which replaces `ffn_moe_weighted` (a MUL by `[1, k, T]`), the views of its rows and the k - 1 ADDs of
`build_moe_ffn`. FLAGS bit 0 (`opl::mmid::FLAG_FOLD`; T = 1, N_USED >= 2, a VU) changes two words: DST is one row of N elements and
DST_STRIDE is the handle of the weights, k packed f32 of the token (what MOE_ROUTE writes). The handler LDs the weights line behind
the ids and reads the weights with the RISC-V after the join of the ids. After the MVM and the scale of slot j it pushes
`SOP.MOVI s12 = w_j` and one VOP: for slot 0 `MULC` (y_0 = FM(y_0, w_0)), for the others `MULCADD` with y_0 as d and b (y_0 =
FA(FM(y_j, w_j), y_0)). The VOP of slot j runs under the MVM of slot j + 1, and one ST after the last slot writes the sum.
FA is commutative, so the sum is ((e_0 + e_1) + e_2) ..., the order of the ADD chain, with e_j = FM(y_j, w_j) as the MUL kind's
broadcast computes it (`tsr_fmul`, VU §6): the bits of the unfused records. The reference is the unfused sequence
(`mul_mat_id_ref`). The builder takes the group by structure (`tsr_moe_fold_match`: a MUL_MAT_ID read only by the MUL, the MUL read
only by its views, each view by one ADD of the chain) when the MUL_MAT_ID has one token and the image has the kind; the MUL and
the ADDs have no record, the last ADD's tensor is the record's DST. The nodes of the group must follow each other with no node that
does work between them (a view node may lie there; PV-23 puts the view of the router's weights in front of the MUL): the record writes
the last ADD's tensor where the MUL_MAT_ID is, and ggml-alloc gave that tensor its place at the last ADD. The record reads its inputs before its one ST, so a DST over a dead input is safe. Tests: `fw_kernels_moe_rv` (the `fold` suite against the references: scale table, any weights, ids and
weights from a MOE_ROUTE), `fw_kernels_moe_rv_errors`, `ggml_tesseract_moe_fold` (the same graphs with the fold off and on, bit
for byte). The knob `TSR_MOE_FOLD=0` turns the group off.

SW-137 The launch's cache of the expert numbers. The gate-up, the up and the down projection of a layer read the same ids tensor. The
first single-token MUL_MAT_ID record of a launch LDs the ids, joins and keeps the numbers and the handle (file-static words of `k_moe.cpp`, valid while the launch's context holds N_USED for them); every
MOE_ROUTE record clears that word. A single-token record with the same handle and N_USED and no MOE_ROUTE record between skips the LD and the
join: it pushes its first MVMs from the cached numbers, and the scale table and the router weights (LDs it pushed first) are joined
after the first slots' MVMs are queued, so the MVM unit does not wait for the control core. Inside a launch only MOE_ROUTE writes
ids (the allocator reuses the ids tensor from layer to layer, and each layer's router writes it again); a host write, a snapshot
restore, a replay of a Gated DeltaNet layer and the fallback of the snapshot slots are other launches, which start with no cache. The
pushes depend only on the record and the ids, never on the data of a hit (§4.7). Tests: `fw_kernels_moe_rv` (the `idscache`
suite: records that hit, with the FOLD and the scale table; a second MOE_ROUTE that writes the same ids and weights tensors with
other logits; host ids shared by records of another N_USED).

SW-65 Matmul and full modes. Matmul mode (`TSR_KINDS=m6,+MUL_MAT_ID`; klcheck and numcheck `--phase m6` set it): the device
runs the matrix products (the router MUL_MAT, both MUL_MAT_IDs per layer); llama.cpp's own CPU ops do the
softmax, the top-k, the renormalization, the GLU, the scale, the weights and the sums, so the CPU's selection
is the reference. Full mode: the whole layer is part of the one launch per token. The selection is software on the
RISC-V in both modes: nothing needs the TOPK RTL (`CAPS` bit 3), which the release image leaves off.

SW-66 Prefill and token grouping. A record with T > 1 groups its (token, slot) pairs by expert (SW-62), so the
weights of an expert are read once per tile of up to `group` pairs and not once per pair, as a dense matrix is read
once per T-tile. The routing decides the tiles: an expert that few pairs choose runs a smaller tile at the end of the
record, and an expert at or above 256 runs one pair at a time. A tile of m rows of one expert takes the weight phase
of an MVM of m rows, so the grouping pays most when T × k / n_expert is at least T_MAX; it also shortens a
verification batch of a few tokens, which share experts. A decode token (T = 1) keeps the per-token path. The numerics do not
change.

SW-76 Outputs of a route with several tiles. A route of more than 64 tokens does not write the ids and the
weights where the graph has them: the MOE_ROUTE record writes them to a scratch window of the device (`T`
lines of ids, then `ceil(T k / 16)` lines of packed weights), and two CPY records after it move them into the
ARGSORT and DIV tensors. The record reads the logits tile by tile, and ggml-alloc may put the DIV or ARGSORT
tensor over logits that a later tile still has to read; the CPY records run after the record is done, so no
placement of the two tensors can hurt. The scratch window is taken at the first such route from the top of IO,
grown when needed and shared by all layers (the OPL builder orders the next route's record after the CPYs that
read it). A route of up to 64 tokens is one tile with its outputs in place. The record's words and numerics
do not change, so there is no kind revision. Without CPY (`TSR_KINDS`) the router of a graph of more than 64
tokens stays on the CPU. Test: `ggml_tesseract_moe` (`run_route_layouts` in `test-tsr-moe.cpp`).

Limits. n_expert at most 512 for MOE_ROUTE and a multiple of 16 (the ids rows are whole lines); k at most 16;
at most 4,096 experts per tensor; N a multiple of 16; K a multiple of the format's block; softmax gating with
a normalized top-k only (no bias, group selection, sigmoid or softmax-after-top-k: those graphs run the
router on the CPU).

### 7.10 Gated DeltaNet and the Qwen3.5 / 3.8 layer graph (SW-67 to SW-74, SW-78, SW-79, SW-82, SW-112, SW-113)

The three kinds SOFTPLUS, SSM_CONV and GATED_DELTA_NET, their planners, references, the backend lowering and
the tests cover a whole decode graph of the family in one launch per token. The kinds compose existing VU
operations, so they run on any image that has the VU (`CAPS` bit 0). GATED_DELTA_NET has a second, fused path
for an image whose VU has the GDN op (`CAPS` bit 8, VU §7.12): numerics revision 2, chosen at run time
(SW-78). The release image has the op. No llama.cpp patch is needed (SW-73).

The models. llama.cpp calls the family `qwen35`. It is hybrid: layer `il` is full attention when
`(il + 1) % full_attention_interval == 0` (interval 4), otherwise Gated DeltaNet (GDN). The sizes that matter
are E (hidden), S_v (value head size, 128), H_k and H_v (key and value heads), `d_conv` (4) and the conv
channels `C = 2 · H_k · S_v + H_v · S_v`. The attention layers use D 256, a joint Q and gate projection,
per-head q and k norms, `ROPE` in IMROPE mode, `FLASH_ATTN_EXT` and a SIGMOID gate on the attention output.
IMROPE carries four position streams; for text all three section streams equal the token position (the
fourth is 0), which makes IMROPE the NEOX rotation over `n_dims` (SW-72). `graph_compute` checks the streams
of the position input and stops with a message if they differ (vision positions).

The GDN layer graph (one token; nodes in graph order) and its device records:

| Step | ggml nodes | Device |
|---|---|---|
| norm, projections | `RMS_NORM` + `MUL`; `MUL_MAT` qkv (C), z, alpha, beta | RMS_NORM with weight (SW-42), MUL_MAT |
| conv state | a `FILL` of the zero cell, `GET_ROWS` of `cache_r_l` and a `CPY` of its rows into the cells (rows only when a sequence moves), `CONCAT` of a view of the cells with the transposed qkv, `SSM_CONV`, `SILU`, a `CPY` of the last `d_conv - 1` columns | CPY ×2 at the CONCAT (the window), one SSM_CONV (SILU and the state CPY folded in), SW-71 |
| q, k | views of the conv output, `RMS_NORM` and `SCALE` by 1 / sqrt(S_v) | RMS_NORM, SCALE |
| gates | `ADD` dt bias, `SOFTPLUS`, `MUL` ssm_a to g; `SIGMOID` of beta | ADD, SOFTPLUS, MUL, UNARY SIGMOID |
| state | the same `FILL`, `GET_ROWS` and move `CPY` on `cache_s_l` (rows only when a sequence moves); the recurrence reads a view of the cells | FILL, GET_ROWS, CPY (records only when they have rows) |
| recurrence | `GATED_DELTA_NET` (scalar gate, K = 1) on the view of the cells, a `CPY` of the new state into the same cells | one GATED_DELTA_NET record with `STATE_IN` = `STATE_OUT` = the cell and the `CPY` folded in (SW-82) |
| output | `RMS_NORM` + `MUL`, `SILU` of z, `MUL`, `MUL_MAT` ssm_out, residual `ADD` | RMS_NORM, UNARY SILU, MUL, MUL_MAT |

With `n_rs_seq > 0` (multi-token prediction, §7.11) llama.cpp builds the replay form of the conv state, the recurrence and the
pending rows: the conv window is `GET_ROWS`, `CONCAT` along dim 1, `CONT` and a `CPY` of the commit (SW-113), and the
recurrence is `GATED_DELTA_NET` with the pending rows as operands (two records, SW-112).

State layouts. `cache_s_l` is `H_v` states per cell, state `h` being `S_v` rows of `S_v` f32, row `j` holding
`S[.][j]` (the ggml-cpu layout; one row is `S_v / 16` lines). The recurrence of `ggml_gated_delta_net`, per
token and head, is `S *= exp(g); delta_j = (v_j - S_j · k) β; S_j += k delta_j; o_j = (S_j · q) / sqrt(S_v)` (q
and k head `h mod H_k`). `cache_r_l` holds `d_conv - 1` rows of `C` f32 per cell (time-major rows of channel
vectors), not ggml's channel-major order. The caches are in a Tesseract buffer (a device window, SW-72) and only
the device reads them, so the layout is the device's; llama.cpp copies and clears whole cells, which are byte
copies. The conv taps (`ssm_conv1d.weight`, `[d_conv, C]` tap-fastest in the GGUF) are re-laid out as `d_conv`
rows of `C` f32 when the weight is uploaded.

Kinds (record words in `tsr/opl.hpp`, planners in `tsr/plan_gdn.hpp`, handlers in `kernels/gdn_kinds.cpp`,
references in `ref/gdn_ref.cpp`). SOFTPLUS and SSM_CONV are at numerics revision 1, GATED_DELTA_NET at revision 2
(`kind_revs.txt`, SW-78).

| Kind | Id | Words | Tile composition | Numerics |
|---|---|---|---|---|
| SOFTPLUS | 0x2D | dst, dst stride, src, src stride, n, rows | row tile of 5 buffers; 20 VOPs (SW-69) | `softplus_ref` |
| SSM_CONV | 0x2E | dst, dst token stride, x, x token stride, state in, state out, taps, C, d_conv, T, n_seqs, flags (bit 0 SILU) | per sequence and channel tile: LD tap k with state row k as a pair, then the last tap and the token rows (the op of tap k waits for the last LD it reads; a tile of fewer than 384 lines loads taps, state rows and token rows in turn, SW-131); `d_conv` VOP.MUL, `d_conv - 1` VOP.ADD in tap order; optional VOP.SILU; ST the T output rows and the new state rows (SW-68) | `sconv_ref` |
| GATED_DELTA_NET | 0x2F | dst, state out, state in, q / k / v with head and token strides, g and beta with token strides, S_v, H_k, H_v, T, n_seqs, scale | composed path: per (sequence, head) LD the state tile, then per token 13 VU ops (below); ST the state tile. Fused path: per (sequence, token) LD the operands of a group of heads into a token block, per (sequence, token) one `VOP.EXP`, per head two `SOP.LDS` and one `GDN`, then one `VOP.MULC` and one ST for the group; the state tile of each head is one LD and one ST (SW-67, SW-70, SW-78) | `gdn_ref` (`gdn_ref_step` composed, `gdn_ref_step_fused`) |

GATED_DELTA_NET per head and token on the composed path: `SOP.EXP` alpha = exp(g); `VOP.MULC` S = S alpha;
`VOP.MUL` P = S · k (broadcast of k over the rows) and `RED.SUM` u (one value per row; the fixed 128-partial
tree of VU §6.2); `VOP.SUB` and `VOP.MULC` delta = (v - u) β; `VOP.MULCADD` S = k δ + S (δ_j a per-row scalar);
`VOP.MUL` P = S · q and `RED.SUM` w; `VOP.MULC` o = w · scale. The composed path runs head by head: heads in
order with the next head's state loading while the VU works on the current one, and the next token's vectors loading
two tokens ahead (SW-70). One ring block holds two state tiles, the product tile and two token slots
(3 · S_v · L + 2 (5 L + 2) lines, L = S_v / 16; 3,156 lines for S_v = 128; S_v up to 256 fits). A fused record
that the token block pipeline below does not take runs the same way, with one `GDN` op in place of the VU ops of
the step: per head and token `SOP.LDS` g, `SOP.EXP` alpha = exp(g), `SOP.LDS` β, `GDN` (d = a = the state tile, in place;
k, q, v, o in the token slot; m = rows = S_v), `VOP.MULC` o = o' · scale. The result tensor is `[S_v H_v, T n_seqs + S_v n_seqs]` rows: the attention rows, then the new states.

The fused path (SW-78, numerics revision 2). When the device has the GDN op (`CAPS` bit 8 with the VU) and S_v
is 64 or more (the op's range of `m` is 64 to 256, VU §7.12.4), the handler runs one `GDN` op per head and
token in place of the 13 VU ops. The choice is `plan::gdn::use_fused(caps, S_v)` in `tsr/plan_gdn.hpp`, read from the
device's `CAPS` at each launch; the firmware, the references and the tests use that function and nothing else. The
record is the same for every device. The plan depends on `CAPS` through that function: the host and the firmware
plan with the device's limits.

The token block pipeline (SW-70). A fused record whose block fits the ring budget runs the pipeline of
`gdn_run_tok` in `kernels/gdn_kinds.cpp`; the planner (`plan_gated_delta_net`) makes the choice and records it in
`kind_plan` (`aux[2]` state tiles R and `aux[3]` heads per group Gs, both 0 for the head by head pipeline).

- Token block. A step is one (sequence, token) of a group of Gs heads. The operands of all the group's heads load
  together into one token block of lines `[ g | beta | alpha | k | q | v | o ]`: g, beta and alpha take
  Lg = ⌈H_v / 16⌉ lines each, k and q the H_k key rows of the token (L lines each, packed), v and o the Gs rows of the
  group's heads. g and beta are one LD each, k and q one LD each when the head stride is L (else one per row), v the
  same. `VOP.EXP` turns the H_v words of g into alpha in place of one `SOP.EXP` per head; the two are the same
  function, so `VOP.EXP` then `SOP.LDS` reads the bits that `SOP.LDS` then `SOP.EXP` gives. Two token blocks
  alternate by step, so the rows of the next step load while this step computes.
- Head step. `SOP.LDS` alpha, `SOP.LDS` beta (words h of the two vectors), `GDN` (d = a = the head's state tile, in
  place; k and q the rows h mod H_k; v row and o row h − h0 of the block; m = rows = S_v). After the last head of
  the step, one `VOP.MULC` (o = o' · scale) over the Gs rows and one ST of Gs L lines to the result rows of the
  token, which are contiguous. A `GDN` op depends on the latest DMA op among the head's state LD (a group's first
  token), the last LD of the block's rows and the ST that last read its o rows; the op's extents hold the state tile,
  k and o only (VU-35), so these dependencies order q and v. VU queue order orders alpha and beta. The LDs of the rows of
  step s + 2 into a block depend on the `VOP.MULC` of step s, the last VU op that reads the block.
- Groups and state tiles. With T = 1 a group is the whole sequence (Gs = H_v) and two state tiles serve the heads of
  the sequences in order: the state of the head after next loads into a tile after the ST of the state that used it
  (DMA queue order). With T > 1 a group is Gs heads, the largest number whose block fits the budget, each with its own
  tile (R = Gs), and the T tokens run with the tokens outer and the heads inner, so the states stay in the SPM. During
  the first token the state of head j + 2 loads after the step of head j (the first two load before the group's first
  step); during the last token the state ST follows each `GDN` op. The next group reuses the tiles after those STs in
  the DMA queue. One ring block holds R tiles of S_v L lines and the two token blocks of 3 Lg + 2 (H_k + Gs) L
  lines, for the whole record: the block may take up to the whole budget (the head by head block is held to half). The first LD carries the op's dependencies and
  the block's ring dependencies; the returned ticket is the last ST, the o rows of the last step, which follows every
  state ST in the DMA queue.
- No deadlock. Every dependency names an op that was pushed earlier, so the oldest op that has not completed has all its
  dependencies and every op ahead of it in its queue done, whatever the queue depths (DMA 8, VU 16) make a push wait for.
- The head loop has no divide and no 64-bit multiply: lines and addresses are carried from head to head. A group of Gs
  heads gives the VU one `GDN` op per head with two `SOP.LDS` between the ops; the units, not the control core, pace
  the loop.

A fused record whose block does not fit (T = 1 with Gs = H_v, or T > 1 not even with one head) runs the head by head
pipeline; a record on a device without the bit and every record with S_v of 16 or 32 runs the composition on it.

What revision 2 changes, for a record with S_v at least 64 on a device with `CAPS` bit 8 (everything else
produces revision 1's bits):

- The two dot products per row, S_j · k and S_j · q, are exact integer sums in a block-floating-point frame,
  rounded once to f32 (VU §7.12.3, VU-29), not `RED.SUM` trees of products rounded to f32: the vector (k scaled
  by αβ, or q) is a table of 24-bit entries relative to its largest exponent (round half up), and the row's
  elements are 26-bit windows below the row's largest exponent (truncation, shifts of 26 or more give 0).
- α is not applied to the state before the first dot product. The op uses u' = αβ (S_j · k) (k scaled by
  FM(α, β) first), e_j = FS(FM(β, v_j), u'_j), S'_ji = FA(FM(α, S_ji), FM(e_j, k_i)) and
  o_j = FA(FM(α, w_j), FM(e_j, κ)) with w_j = S_j · q on the old state and κ = k · q. It is the same recurrence
  mathematically; the rounding points differ.
- A row with Inf or NaN in its elements, or a k or q with one, gives canonical NaN for that row's e, S' and o
  (the head's, for k or q).
- The scale is applied to the output vector after the op, as on the composed path (`o = FM(o', scale)`).

The pipelines differ in what they push, not in what any (head, token) computes: both run the same `GDN` op on the same
operands and the same multiply for the scale, so the bits do not depend on the pipeline.

The oracle `gdn_ref` takes the `CAPS` of the device it models and calls `tsr_ref_gdn` (VU §7.12,
`sw/sim/tsr_ref_gdn.c`) for the fused path. `fw_gdn_ggml` checks both paths against float64 and ggml-cpu up to
512 tokens: the error of either path equals the CPU's own.

SW-82 The state on its cache cell. The recurrence reads the recurrent state of the sequence and writes the new state
into its own result, and a `CPY` moves it into the sequence's cache cell. Done as the graph says, the state passes
through DRAM more than once per layer and token. The record reads the cell and writes the new state back into it
(`STATE_IN` = `STATE_OUT` = the cell; in-place state is a case of `fw_gdn_rv`, for both paths), one pass.
`tsr_build_fusion` (`tsr_gdn_state_group`) recognizes the group at the `GATED_DELTA_NET` node in two graph shapes
(`tsr_gdn_state_shape` tries the first, then the second).

- The state read from the cache (`build_rs` `from_cache`: every graph without rollback snapshots). The state
  operand is `RESHAPE` nodes over a `VIEW` of the cells the sequences own (`rs_head …`), the new state's only reader is
  one `CPY` into the same cells, and nothing else reads the view or the new state. The gather and the move that a new
  sequence or a rejection needs (`GET_ROWS` of the cells by `rs_s_copy`, then a `CPY` of its rows into the cells)
  are nodes of their own ahead of the `GATED_DELTA_NET`; they have no rows while every sequence keeps its cell
  (`rs_in_place`: every decode token and every prefill ubatch after the first of a sequence). Whatever they
  moved, the cells hold the state when the `GATED_DELTA_NET` runs, so the group is in place by structure: the
  matcher reads no index values and the plan keeps no ids. The state is one pass per token and layer.
- The state gathered (the rollback snapshots, SW-83). The state operand is `RESHAPE` / `VIEW` over
  `GET_ROWS(RESHAPE(cache), ids)` with one id per sequence, and the `CPY` writes rows of the same cache. The
  record is in place only if the ids are the identity (`ids[j] = kv_head + j`); the backend reads them at the launch,
  the plan cache keeps the answer and reads the ids again at every reuse (`tsr_plan_state_holds`), and another answer
  rebuilds the plan with the gather and the copy (three passes).

In both shapes no node between the state's first read and the `CPY` touches the cache rows the `CPY` writes
(checked by address), and no other node reads the gathered copy, the cell view or the result's state rows. The
replay form (`GATED_DELTA_NET` with sources 6 to 9, SW-112) is a group of the first shape. The gathered form is
what the deprecated `ggml_gated_delta_net(…, K)` and the synthetic graphs of the unit tests build; no llama.cpp graph of the
pinned tree builds it, and the matcher stays until upstream removes the API. `TSR_GDN_CELL=0` turns the group off;
the results are bit-identical with and without it. `TSR_STATS` prints how many records ran on their cell.

SW-69 Softplus. The ggml node is `softplus(x) = log(1 + exp(x))`; the CPU computes `x > 20 ? x : logf(1 + expf(x))`,
which loses the relative accuracy of small results. `SOFTPLUS` computes the stable form
`max(x, 0) + log1p(exp(-|x|))`. The VU has no log: `log1p(h)` for `h = exp(-|x|)` in (0, 1] is `2 atanh(s)` with
`s = h / (2 + h)` in (0, 1/3], by the odd series to `z^5` (`z = s²`, coefficients `2 / (2k + 1)`), 20 VOPs for
any row length. Against float64 the error is below 5 ulp for results above 1e-3 and below 4.2e-7 relative for
every result above 1e-30.

Not supported: more than one sequence in a ubatch end to end (the kinds and the lowering take `n_seqs` > 1 and
the kind tests cover it; no llama.cpp run does), vision positions and a KDA gate. Snapshots and rollback are
§7.11.

The PLE convolution of Qwen4 (SW-120). `build_ple` runs a depthwise convolution of 4 taps at a dilation of 3 over the normed gated
value: the `CONCAT` of the 9 columns of history with the tokens, an `IM2COL` (kernel 4, dilation 3), a batched `MUL_MAT` by
`ple_conv1d` of `[4, 1, C]` (F32 or BF16, C = 8192), `PERMUTE`, `CONT`, `SILU` and the store of the last 9 columns into
`cache_ple_r_l<N>`. It is the kind `SSM_CONV` with d_conv 10, `out[t] = sum over k of w[k] x[t + 3 k]`, and the taps `W'[3 k] = w[k]`
with six zero rows between. The backend stores `ple_conv1d` as those 10 rows of C f32 when the weight is uploaded (BF16 to F32 is
exact) and gives the weight's own bytes back. The `MUL_MAT` is the anchor of the group: the `CONCAT` fills the window with two `CPY`
records as for the Gated DeltaNet conv, the `IM2COL` and the `CONT` have no record, and the one `SSM_CONV` record folds in the state
`CPY` and the `SILU`. supports_op judges each node of the chain by its own sources, so the chain never splits between the device and
the CPU: the `CONCAT` over `cache_ple_r_l<N>` is a window only for a history of 9 columns, the `IM2COL` only for kernel 4 at dilation 3
over such a window, the `MUL_MAT` only for the weight and that `IM2COL`, the `CONT` only behind that `MUL_MAT`. The record reads the
window after the `IM2COL`, when ggml-alloc has freed it, and the result tensor (the `SILU`'s, else the `CONT`'s) may lie over it. The
builder compares the two ranges: if they overlap, the record writes the result to the device scratch and a `CPY` record at the group's
last node moves the rows; else it writes the result tensor directly. The two forms give the same bits (`TSR_PLE_CONV_HOP=1` takes the
second one always). Against ggml-cpu the output differs at the level of the CPU's own rounding: with BF16 taps it rounds the
activations to BF16 and sums in double, and the device sums F32 products in tap order. The six zero taps add a signed zero, so a
non-finite value in a skipped column would propagate through `0 × Inf`.

### 7.11 Multi-token prediction: the verification batch on the device (SW-83, SW-85, SW-86, SW-88, SW-112 to SW-115)

The verification batch, the draft head and the rollback run on the device with no RTL, firmware, record or ABI
change: everything is host lowering of the graphs the pinned llama.cpp builds.

What the pinned llama.cpp does. `llama_context_params.n_rs_seq = K` makes the recurrent memory of the hybrid models
(Qwen3.5, Qwen3.8, Qwen4) replay (`rs_replay`). Every cell holds the committed state, the committed conv history and
the inputs of its last `K + 1` tokens as pending rows (the key, the value, the gate and the beta of each token, in the
caches `cache_spk_l`, `cache_spv_l` and `cache_spgb_l`). A ubatch of `T` tokens with `2 <= T <= K + 1` keeps its
tokens pending: the cell keeps the state after the pending tokens that came before, the conv window as it was, and the
inputs of the new tokens are stored behind. Any other ubatch commits its final state. `llama_memory_seq_rm(seq, p0, -1)`
only lowers the count of pending tokens. The next graph first replays the `r` tokens that are left (the I32 input
`rs_rep_n`; the conv window is chosen by `rs_rep_cols`, columns `r … r + d_conv - 2` of the cell's history), then runs
its own tokens. Gemma 4 has no recurrent layer and rolls back by KV removal. The MTP drafter (`--spec-type draft-mtp`)
is three decodes per step: the draft context runs K single-token steps (an `eh_proj` of the concatenated normed
embedding and hidden state, one full-attention layer with its FFN, the output head), the target decodes
`[id_last, d_0 … d_{K-1}]` with every row an output, and the draft context then catches up on the same `K + 1` tokens.
The MTP block is in the target GGUF or in a second model (`-md`).

SW-112 The replay as two records of the one kind. For a layer with `T` new tokens, `r` pending tokens to replay and
`keep` (op params 1 and 2 of the node are `n_pend = K + 1` and `keep`), the node `GATED_DELTA_NET` with the pending
operands (sources 6 to 9: the gathered copies of the rows and the I32 count `rs_rep_n`) is two records of the kind
`GATED_DELTA_NET`, no new kind.

| Word | A (only when `r > 0`) | B |
|---|---|---|
| `DST` | a sink slot of this layer (`r` token rows used) | the node's attention rows |
| `STATE_OUT` | the cell (group), else the node's state rows R | group: `keep` ? R : the cell; else `keep` ? sink Y : R |
| `STATE_IN` | the cell (group), else the state | group: the cell; else `r > 0` ? R : the state |
| `Q`, `K` | the gathered pending keys (`Q` = `K`) | the node's `q`, `k` |
| `V`, `G`, `BETA` | the gathered pending values, gates and betas | the node's |
| `N_TOKENS` | `r` | `T` |

A runs the `r` pending tokens, B the new tokens. Each record is the per-token step of the K = 1 record with the state
passing through DRAM as f32, so the pair is bit for bit one record over the `r + T` tokens (the chain of SW-83;
`fw_gdn_rv` `gdn_replay` checks it against the reference, also with A split into records of one token). `q` reaches the
attention rows only and A's rows go to a sink, so A's `Q` names the keys. With the state group (SW-82) both work on
the cell in place: A moves the cell to the state after the replay, and with `keep` B writes the node's state rows,
which nothing reads (the matcher checks it), so the cell stays at the state after the replay; without `keep` B writes
the cell. Without the group (`TSR_GDN_CELL=0`, or a node the matcher refuses) A writes R and B continues from R; with
`keep` B's final state goes to the sink Y, and with `r = 0` one `CPY` first copies the state into R, so that the
graph's `CPY` of R into the cell is right. The sinks are one area of the backend (`tsr_sink_prepare`): the state sink
Y and one slot of `n_pend · H_v · L` lines per replay layer of the graph, so the replay records of two layers have no
dependency between them. They are taken before a graph is built and never grown while one is lowered.

The plan depends on `r`: the graph key mixes in the value that `rs_rep_n` holds (the backend reads it at every
`graph_compute`; the plan stores it and a hit compares it), one plan per value in the plan cache. If the count cannot be
read the backend stops with a message that names the tensor. Scope of the device form: one sequence in the ubatch, a
scalar gate, `H_v` a multiple of 16, `S_k = S_v`, `1 <= n_pend <= 16`, the caches in a Tesseract buffer. Everything
else is refused (KDA models, more than one sequence, caches in another backend's memory, the replay conv windows of
Qwen4) and runs on the CPU: the cache copies and stores still lower, so the scheduler does not stop. In a ubatch of
two or more sequences the conv window, the `SSM_CONV`, the q and k norms and the recurrence run on the CPU. Its rows
are close to plain decoding on the
device but not always bit for bit: ggml-cpu's `SSM_CONV`, as built here, sums the taps with fused multiply-adds (the
compiler contracts its loop), while the SSM_CONV kind rounds each product (`d_conv` VOP.MUL, then VOP.ADD in tap order,
§7.10), so a conv output can differ in its last bit. The q8_0 activations of the next `MUL_MAT`
absorb most such differences, but not all of them. The states that ubatch writes carry the difference into the
sequence's later steps. A replay record can run at the last of the three
gathers of the pending rows instead of at the node, when every node of the layer that fills, gathers or moves the cells
of the state comes before it; else it runs at the node. The graphs of llama.cpp put every such node before the gathers,
so a real run always takes the first case; `test_gdn_replay_lowering` pins the second on a graph whose state fill comes after
the last gather. The three gathers are a unit of Tesseract Pivot that the search moves (PV-17).

SW-113 The replay conv window. llama.cpp builds, for one sequence, `W = GET_ROWS(history, rs_rep_cols)` (the columns
of the cell's history that the window starts at, `[C, d_conv - 1]`), `cols = CONCAT(W, x, dim 1)`, a `CPY` of the last
`d_conv - 1` columns of `cols` (with `keep` all `d_conv - 1 + T`) into the cell, and `conv_input = CONT(TRANSPOSE(cols))`,
which the `SSM_CONV` reads. `cache_r_l` keeps ggml's layout here: `n_conv + n_pend` rows of `C` channels per cell (a
row is `C / 16` lines), so the device's rows of channels are the rows of `cols`. `W` is a `GET_ROWS` record (the ids
`rs_rep_cols` reach the device through the preload table, and the source declares the whole history of the cell read,
because the ids are data), the `CONCAT` along dim 1 is two `CPY` records, the commit is one `CPY` record. The `CONT`
is one `CPY` record that copies `cols` into `conv_input` as rows of channels: that tensor holds the device's window,
not the transposed values. The `SSM_CONV` record reads its window there and its state output is the window's own first
rows (`STATE_OUT = STATE_IN`, which the kind allows); the commit is the `CPY` of `cols`. It does not read `cols`:
ggml-alloc frees `cols` after the `CONT`, and the result of the `SSM_CONV` may take its bytes. The matcher
(`tsr_conv_rep_of_cont`) requires one sequence, a `CONT` of the `TRANSPOSE` of a `CONCAT` along dim 1 whose first operand
is a `GET_ROWS` of a view of `cache_r_l<N>` by an I32 leaf, the `CONT` read by the `SSM_CONV` only, `C` a multiple of 16
and `d_conv - 1 <= 9` (`D_CONV_MAX`, SW-120). The PLE history of Qwen4 is `cache_ple_r_l<N>`, not a `cache_r_l<N>`, so the
matcher refuses its replay window and it runs on the CPU. A `CONT` of this shape
that reaches `graph_compute` without its `SSM_CONV` in the same graph stops
the backend with a message, because the CPU would read the device's layout. The `SILU` after the `SSM_CONV` folds into
its record. `r` reaches the conv through the ids only, so the conv records need no plan variant.

SW-114 `CPY` with dense rows. A `CPY` that the equal-row and regrouping rules above do not take is tried with the rows
that remain after joining dimensions that follow each other (`nb[d] = elements so far · 4`) on each side: the same row
length and row count on both sides, every row a whole number of lines, the strides of each side its own. The pending
rows of a layer are stored this way: `v` is a view of the conv output (heads `S_v` apart, tokens `C` apart) and goes into
the cells' dense rows as `n_st` rows of `H_v · S_v / 16` lines; the gate and the beta are one row of `n_st · H_v` values
each; the conv window of two sequences is two rows of `(d_conv - 1) · C` values. When no row length fits both sides, dimensions
2 and 3 are copied one slice at a time (a record each, at most 16). The old rules go first, so every copy they took has
the words it had.

SW-83 Snapshots by chains of K = 1 records. A record has one `STATE_OUT`, so a node with `nw = min(T, K + 1)`
slots (the deprecated `ggml_gated_delta_net(…, K + 1)`, which returns the attention rows followed by `nw` state
snapshots and is not built by any graph of the pinned llama.cpp) becomes `nw` records on its one sequence: the first
runs tokens `0 … T - nw` and stores slot `nw - 1`, and record `j >= 1` runs token `T - nw + j` from the state record
`j - 1` wrote and stores slot `nw - 1 - j` (`tsr_lower_gdn_slots`). Each is the K = 1 record of its tokens, so a
snapshot is bit for bit what a kernel that stored its tile after each token would write, and the attention rows are
those of one record of `T` tokens. The `SSM_CONV` record writes slot 0 itself; slots `1 … nw - 1` are `CPY` records
from the window into the group (`tsr_lower_conv_group`). More than one sequence with more than one slot per ubatch is
refused with a message. The lowering stays for the synthetic graphs of the tests until upstream removes the API.

SW-115 Snapshot slots of the replay. A layer on its cell with `keep` runs its `T` new tokens as `T` records of one
token, in a chain on the one kind: token `t` reads the state before it and writes it to slot `t` of an area of the
backend that holds `n_pend` states per state cache (`tsr_snap_prepare`; one window of the device, one range per
cache; the window grows when more is needed, and goes back when the buffers are gone). Bits are the same as for one record over the tokens (SW-83). With valid
slots the `r` pending tokens of the next step are not replayed: the state after them is slot `r - 1` of the step
before. That slot is copied into the cell by one `CPY` record (the cell must hold the state after the replay, for
`seq_cp`, state saves and the fallback), and the first new token reads the slot directly, so it does not wait for the
copy's write of the cell (at `r = 1` it waits only for the copy's read of slot 0). A step without valid slots runs record A of SW-112 as before and writes its slots all the same.

The slots are the backend's own, so it decides before each launch whether they are valid, and the answer is part of
the plan's identity (`tsr_snap_decide`; the plan key mixes it in). They are valid for a layer iff all of this holds:
the step that wrote them ran with `keep` on the same cell (the head view offset of the cell CPY); no node of the
graph other than the layer's own state CPY writes the state cache (a `FILL` of a new sequence, a move of cells: a
`seq_cp`, a cell that changed owner); no graph wrote the cell since (a step without `keep` records that it did); the
buffer of the cache had no write since the launch of the writing step (its write generation: a host write, or any
other launch that wrote it, such as a state load, a clear, a ubatch whose recurrence ran on another backend, or another
split); and the step before had at least `r` tokens. The decision is all layers or none, because one plan holds them all. Every graph with replay layers sets
the record of each layer after its launch: with `keep` the slots, else none. A second sequence takes the slots over
(one set per layer), so alternating sequences replay. A cache that is freed takes its slots and records with it.
`TSR_GDN_SNAP=0` turns the slots off. When the device has no room for the area (it grows with the draft length and is one window in one channel), the backend turns the slots off for the device, prints one warning on stderr that names the size that did not fit, and runs the replay without slots: the plans are dropped and the graph is keyed again, and the result bits are the same. A replacement window that is not larger than the one in use counts as no room, so contexts that need the area in turn do not clear it at every switch. `TSR_TEST_SNAP_CAP_KIB=<n>` caps the area for the tests: `test-tsr-mtp` runs with the cap from the first launch and with the cap set after a context took its slots (`late`), and checks the rows against plain decoding, that the counters hook reports one turn-off and that no step takes a slot after it, and that Pivot's cost form is the one of the open. With a cap that lets the window double (`grow`) the slots stay on and serve both contexts. Tesseract Pivot sees neither `r` nor the validity of the slots, so its replay unit costs the copy of one state when the slots are on at the open and the replay cell is on (`TSR_GDN_CELL` not 0), and record A otherwise (PV-18); a device that turns the slots off later keeps the cost model of the open (one order per structure, PV-16); the unit and its order edges are the same for both forms. The counters hook reports the layer steps that took a slot and those that
replayed. Tests: `test_gdn_replay_lowering` pins the words; `test-tsr-mtp` runs a state reload, a new sequence on a
used cell, two sequences and a sequence copy and compares every row with plain decoding, bit for bit. It also runs a
joint ubatch of two sequences, whose conv and recurrence run on the CPU (SW-112 above). The rows of that ubatch and of
the steps after it are checked against plain decoding by cosine. The ubatch is also checked bit for bit against the same
ubatch with the sequences in the other order, and the steps after it against a second context that loaded the states of
both sequences after the ubatch.

With `GGML_SCHED_DEBUG=2` the verification graph and the draft graph are two scheduler splits (the CPU's
token-embedding lookup and one Tesseract split); `TSR_STATS` shows one launch per verification, per draft step
and for the catch-up decode.

SW-85 CONCAT of two rows. The MTP head's `concat(e_norm, h_norm)` (dim 0, F32, rows of whole lines) is two
`CPY` records into the result's rows (`tsr_lower_concat`); nothing changes numerically, and the draft graph has
no CPU island.

SW-88 The output head in row blocks. `mm_plan` tiles `T` by `t_tile = (budget / 2) / (x + QA + y lines per token)`
and every tile streams all the weight rows again; for a large vocabulary matrix (N = 248,320, y = 15,520 lines
per token, budget 60,144 lines) that is one token per tile. A matrix for which T_MAX tokens do not fit one tile
is therefore stored at upload (`tsr_place`) as `P` in {2, 4, 8} row blocks of `N / P` rows (N a multiple of
`16 P`; the smallest `P` whose block plans `t_tile = T_MAX`), each symmetric-allocated over the channels like an
expert (`n_exp = P`, EXP_STRIDE). A `MUL_MAT` is one record per block, block `p` writing its `N / P` values of
every token's row at line `p · N / (16 P)` of the row (`Y_STRIDE` stays the whole row's). Every weight row is
streamed once for all `T <= T_MAX` tokens; the bits are unchanged (an output row does not depend on `N`).
`T = 1` also takes `P` records. Epilogues are not fused into a split head. `TSR_HEAD_SPLIT=0` keeps matrices
whole.

SW-97 The soft cap of a head in row blocks. Gemma's head is followed by a logit soft cap: a `SCALE`, a `UNARY` tanh
and a `SCALE` over the `N` logits of every token row. After the last block it would run with the MVM unit idle, as
three passes over all the logits. When the blocks can be deferred (§9.3), the builder gets the nodes in the order
block 0, block 1, cap 0, block 2, cap 1, ..., block `P - 1`, cap `P - 2`, cap `P - 1`, where cap `p` is the three
records `SCALE`, `UNARY`, `SCALE` over the slice of block `p`. The list is then `MUL_MAT_BEGIN` 0, `MUL_MAT_BEGIN` 1,
`MUL_MAT_END` 0, cap 0, `MUL_MAT_BEGIN` 2, `MUL_MAT_END` 1, cap 1, ..., `MUL_MAT_END` `P - 1`, cap `P - 1`. The cap of
block `p` runs on the DMA and VU units while the MVM of block `p + 1` streams, and only the cap of the last block runs
with the MVM idle. At most two BEGINs of the head are open. Slice `p` of a cap record has the DST and SRC handles of
the whole-row record moved by `p · N / (16 P)` lines and the element count `N / P`; the rows `T` and the row strides
are those of the whole row (the rule of a block's y run). The rule applies when all of these hold:

- the weight is stored in `P > 1` row blocks and the `MUL_MAT` is followed by the chain: a `SCALE` that is the only
  user of the head's result, a `TANH` and a `SCALE`, each free to move to the head's position. The fusion pass notes
  the chain in `cap_first`, `cap_mid` and `cap_tail` whether or not the image has the fused kind; the fused
  `MUL_MAT_SOFTCAP` is still never used for a head in row blocks;
- the builder may defer (`MUL_MAT_BEGIN`, `MUL_MAT_END` and `JOIN` in the image, `TSR_MM_DEFER` not 0) and the
  firmware's plan for one block (`mm_plan` of `N / P` rows) is one T-tile;
- the three chain nodes lower as `SCALE`, `UNARY`, `SCALE` records over `N` elements of `T` rows with no preload
  entries;
- no chain node shares bytes with the head's x. The cap of block `p` runs before blocks `p + 2` to `P - 1`, which
  still read x, and an allocator may give the bytes of a dead x to a chain node.

When a condition fails, the head is `P` plain `MUL_MAT` records and the three cap records follow over the whole row. A
head in row blocks without a soft cap is `P` plain `MUL_MAT` records. Every element goes through the same VU
operations, so the logits are bit-identical to those of the unsplit lowering. `TSR_MM_DEFER=0` and `TSR_HEAD_SPLIT=0`
give the earlier lists. The three chain nodes belong to the head's group, and each record is filed under its own node
in the profile dump.

SW-86 Tools and tests. `tsr-mtp` (`sw/tools/tsr_mtp.cpp`) is llama.cpp's `speculative-simple` loop with the
device counters (hook `ggml_backend_tesseract_counters`) read around the draft, verify, process and `seq_rm`
phases, a plain greedy mode on a second target context (the token-equality baseline), `--mtp-k-list`,
`--mtp-rounds`, `--mtp-force-reject`, the generated ids per prompt and a JSON summary. `klcheck run --verify-k K`
replays a token file in windows of up to `K + 1` tokens with every row an output, the accepted length cycling
through `0 … K` (the tokens behind it replaced by wrong ones, then `seq_rm`); `klcheck all --verify-k K
--verify-identical` adds it as a device phase compared with the CPU against the floor and with the plain
device run. `test-tsr-mtp` (ctest `ggml_tesseract_mtp_*`, §10.2) checks every accepted length 0 … K and every
rollback: all rows of the verification batches are bit-identical to plain decoding on the same device, within
`cos >= 0.9995` of the CPU, and every verification is one launch. It also runs a plain one-token decode between
verifications, a prompt that continues a sequence with pending tokens, a sequence copy of such a sequence followed by
a step on the copy, and asserts that the replay records ran and that every `GATED_DELTA_NET` record worked on its cell.

Not supported: more than one sequence with pending tokens in one ubatch on the device (the node runs on the CPU); the draft head's own `K` chain heads
(`step35`: one head per draft step); a DFlash drafter's layer-input buffer in device memory (DFlash takes host copies, below);
probabilistic (sampled) drafting.

A DFlash drafter (`--spec-type draft-dflash2`, target and drafter on the device) gets the inputs of the target's layers through host
copies (SW-145). llama.cpp can keep them in a buffer on the target's device that the target graph fills with `SET_ROWS`
(`llama_set_embeddings_layer_inp_dev`), but the device runs a `SET_ROWS` only into a KV cache (§8 R1). The pinned llama.cpp checks that a
backend of the target context can run that write when it allocates the buffer and takes host copies when none can, so the
scheduler never stops on the buffer. `LLAMA_DFLASH_DEV=0` asks for host copies on any backend. `test-tsr-dflash` (ctest
`ggml_tesseract_dflash_dev_sim` and `_dev_cpu`, §10.2) runs a tiny DFlash2 drafter next to its target with the default settings: the drafter
ends in the mode the backend allows, and its drafts and the target's tokens are those of `LLAMA_DFLASH_DEV=0`.

### 7.12 The hyper-connection and per-layer-embedding kinds (SW-122, SW-123)

llama.cpp's `qwen4exp` keeps hc = 4 residual streams per token, `[n_embd, hc, T]`, in place of layer norms. Each block has a mixer that
turns the streams into the block's input and a combine that adds the block's output back to every stream, and each layer gates a
per-layer embedding. Three kinds run them (§7.2):

- `HC_MIX` is `build_hc_mix`: the grouped RMS_NORM (the weight is `[n_embd, hc]`, the factor is per stream row), the MUL_MAT of the down
  matrix (`n_lo + hc` rows when the matrix also holds the inject rows), the SCALE by 1/hc, the SILU of the first `n_lo` rows, the MUL_MAT of the up
  matrix and the DSV4_HC_PRE node (the sigmoid of the gate times xn, summed over the streams, times 1/hc).
- `HC_POST` is `build_hc_combine`: the SIGMOID and SCALE 2 of the inject words and the DSV4_HC_POST node.
- `PLE_GATE` is the gate of `build_ple`: MUL of the key and the query, SUM_ROWS, SCALE, ABS, CLAMP, SQRT, SGN, MUL, SIGMOID, and the MUL of the
  gate with the REPEAT of the value.

The kinds use existing tile ops only (LD, QACT, MVM, VOP, RED, SOP, ST) and have no fast path. HC_MIX multiplies the up matrix in one MVM of
`hc n_embd` rows: the weight rows are spread over the channels by the row count of the op, so separate MVMs of one stream's rows would read other
rows. The references are `sw/ctrl/ref/hc_ref.cpp`; `tsr/plan_hc.hpp` plans the records for the firmware and `supports_op`; `tsr_k_hc_mix`,
`tsr_k_hc_post` and `tsr_k_ple_gate` encode them without ggml.

The backend takes the groups in `tsr_build_fusion` (matchers in `tsr-build.h`, `tsr_hc_mix_match`, `tsr_hc_post_match`, `tsr_ple_gate_match`; the
members are the nodes before the head that have no other reader in the whole graph, and none is an output of the graph; a node between the members and the head that
writes what the record reads, or lies on what it writes, refuses the group):

- The mixer is one record at the DSV4_HC_PRE node, for any token count. For one token (a decode graph) the record writes the scaled
  product `[n_lo + hc]` into the tensor of the SCALE, where the inject view reads it, so that the SIGMOID of the combine finds the inject words in place.
  The product's row is `n_lo + hc` words, so the inject words begin at word `n_lo`, a line start when `n_lo` is a multiple of 16. For more than one
  token (a prefill ubatch, the verification of a draft, several sequences) the product rows are `n_lo + hc` words apart, which are not whole lines,
  so no view of them is made of whole lines: the record then writes the inject words of token t as line t of the hyper-connection area (below) and
  leaves the product tensor unwritten. It runs the tokens in tiles of T_MAX. The inject views of the product may be read in another split (the combine of a
  sparse-attention layer lies behind the indexer's CPU island): their readers run on the device through the lines, which `supports_op` guarantees.
- The combine is one record at the DSV4_HC_POST node, for any token count. For one token it reads the inject words in place, from the inject view. For more
  than one token it reads them from the hyper-connection area: line t for row t of the view or, in the last layer, where llama.cpp crops the rows to
  the outputs (a GET_ROWS of the inject view by the output ids), the lines after those of the view, where the GET_ROWS record picked the rows. The standalone
  DSV4_HC_POST with `w` given (the POST form) needs `w` rows of whole lines.
- The hyper-connection area is a window of device memory of two lines per token of the largest graph that has a mixer or a combine of more than one token
  (the inject lines, then the picked rows). The backend takes it from the top of IO before such a graph is lowered (`tsr_hc_prepare`); a larger one replaces
  it and moves the placement epoch, so the cached plans are rebuilt. Every layer of a graph shares it: the mixer of the next block writes it after the
  combine of the last one has read it, because the streams the combine writes are the mixer's input.
- The SILU of the lo view, the SIGMOID of the inject source (the inject view, or the GET_ROWS of it) and the DSV4_HC_POST of the weights made from it
  have no record of their own at more than one token: their sources' rows are 1,040 bytes or `hc` words apart. `supports_op` accepts each by its
  producers (`tsr_hc_member_probe`) when HC_MIX and HC_POST are both in the image and refuses it otherwise, so that without either kind the CPU runs
  the chain on the product that the SCALE wrote. A member that the group did not take stops the backend with the reason.
- The PLE gate is one record at the last MUL. The REPEAT of the value is not a member: the record reads the first stream row of its result, so
  the REPEAT runs where the scheduler placed it (the group takes its result also as the input of a split that the scheduler cut after the REPEAT: the scheduler's copy of it, which the backend's name marks with a `#`; the REPEAT must broadcast `[n_embd, 1, T]` along the streams). The chain's nodes without a record of their own (SUM_ROWS, the SCALE after it, ABS, SGN, CLAMP,
  SQRT, the product of the sign and the root, the SIGMOID and the MUL by the REPEAT) are accepted by `supports_op` through their producers
  (`tsr_ple_member_probe`) and run only as members of the group.
- The weights of the mixer are 2-D and a type the device loads (a float weight is converted to Q8_0 on first use, as for a MUL_MAT); the norm
  weight is raw F32. A group whose record the planner refuses is not taken.

The FULL form needs the image to have the kind. An image without HC_MIX keeps the DSV4_HC_PRE node on the CPU, and llama.cpp then runs the
decomposed mixer; an image without HC_POST does the same for the combine.

llama.cpp decides each fused flag once per context, from a probe graph of `n_seq_max` tokens. The mixer, the combine and the gate chain take any token
count, so the probe keeps the fused flags at any `n_seq_max`. A ubatch of more than T_MAX tokens has one device split for a layer stack of Gated DeltaNet
layers; the CPU keeps the score and the selection of the indexer of a sparse-attention layer (§7.13) and the gather of the per-layer embedding, so
every such layer is one more CPU island.

### 7.13 The indexer of a sparse-attention layer (SW-124 to SW-126)

A sparse-attention layer of `qwen4exp` (`build_qsa_sel`) pools every four cells of the index cache into one key, scores the pools with
the query rows, keeps the K best pools and the incomplete tail of each token, and hands that selection to FLASH_ATTN as its mask. The index
cache `cache_idx_k_l<n>` holds a raw key (128 values) and a pooled key (128 values) in each 272-byte row. Two kinds run the layer (§7.2, §7.5):

- `QSA_SCORE` stores the raw keys of the new tokens, pools the new pools (the mean of the four raw keys, the RMS norm, the rotation of the
  position of the first member) into the cache, and scores the query rows against the pooled keys of the cache.
- `QSA_SELECT` keeps the K best pools of each row and writes the f32 mask that FLASH_ATTN reads, or nothing when every visible pool is kept.

The cache is two planes of E = 128 per layer (SW-124, AT-23): RAW in the V layout and MEM in the K layout. `tsr-kvbuf` converts them to ggml's rows
on get and set. The matcher (`tsr_qsa_match`, `tsr-qsa-match.h`) finds the region of nodes in the graph: the raw and the pooled stores, the
gathers of the members, the mean, the norm and the rotation of the pooled key, the gather of the pooled keys, the score, the top-k and the
selection. The query chain and the projections keep their records. The backend takes the region as a group in `tsr_build_fusion`, in one of two forms:

- Full form, a ubatch of at most T_MAX tokens (a decode token, a short verification window). The region is two records. `QSA_SCORE` stands where the
  `LIGHTNING_INDEXER` node is, after the query's records. `QSA_SELECT` stands where the `TOP_K_MASK` node is. The `FLASH_ATTN` node of the layer reads
  its mask through the layer's mask summary, so the selection never reaches the host.
- Pool-only form, a longer ubatch (prefill). One `QSA_SCORE` record with `FLAG_POOL_ONLY` does the stores and the pooling at the pooled store.
  `supports_op` refuses `LIGHTNING_INDEXER`, `TOP_K` and `TOP_K_MASK` for such a ubatch, so the CPU runs the score, the top-k and the mask, and the
  scheduler copies the mask to the device for FLASH_ATTN (SW-119). The CPU's score reads the pooled keys, the `GET_ROWS` of the cache's pooled half.
  That node is a device node the host fills after the launch: it reads the cache back as ggml's q8_0 rows, takes the rows of the pool cells and
  writes the F32 result into the node's tensor. The record does not read its descriptor, so its entry in the preload is the header (`pdesc_score_bytes`),
  and a ubatch of any size up to 2,040 tokens (the cell indices are 8 bytes per token of the 16 KiB preload, the header one line) takes this form.

The nodes of the region need no record of their own and are accepted by `supports_op` through their producers (`tsr_qsa_node_probe`): the stores
(`SET_ROWS` into the cache), the gathers (`GET_ROWS` of a view of the cache), the rotation of the pooled key (whose positions are the input
`kpool_new_pool_pos`, named by patch 0004) and, for at most T_MAX tokens, the score, the top-k and the selection. The cache must be a Tesseract KV
buffer with one stream, and the worst shapes of its context must plan: QSA_SCORE at T_MAX tokens with up to 8 heads, n_new = one new pool per four
cells, n_kv = the cells of the cache, and its pool-only form; QSA_SELECT at T_MAX tokens (`tsr_qsa_shapes_ok`). A graph built later is never bigger.
A region the group cannot take is an error, because the cache lives on the device and no other backend can run its stores: the backend stops with the
reason of the matcher and says to run with `TSR_KINDS=all,-QSA_SCORE`.

The same answer is the probe of patch 0003. llama.cpp asks, before it places the index cache, whether the device takes a `SET_ROWS` into the pooled
half of a row. The backend answers yes only when QSA_SCORE and QSA_SELECT are in the image and enabled (`TSR_KINDS`) and the worst shapes of the context
plan (contexts of 4,096, 32,768 and 131,072 cells all do). Otherwise the cache stays in host memory, every node of the layer runs on the CPU, and
the run goes through. With `n_seq_max` above T_MAX the probe graph's `TOP_K_MASK` has too many tokens, runs on the CPU, and patch 0003 keeps llama.cpp's
fused top-k mask on: a decode step of one sequence still takes the device form, and a ubatch of more than T_MAX tokens the pool-only form.

The descriptor and the mask summary change with every ubatch, and the plan of a graph is cached. Before each launch of a graph with the full form
the backend reads the inputs of the layers, which all share them (`pool_cells`, `pool_idxs`, `pool_mask`, `tail_idxs`, and the positions of the new
pools of an IMROPE model), builds the descriptor and the FLASH_ATTN mask summary with `tsr_qsa_build`, and writes both into one area of the device
(`tsr_qsa_layout_of`): the scores, the f32 mask, the descriptor and the summary. The layers use the area one after the other, so it holds one
layer's scores and mask; the records order the layers by their hazards. The area is taken before the graph is lowered and replaced by a larger one when a
graph needs it (the plans are then rebuilt). A ubatch the device cannot take, for example a `pool_mask` row that is not one run of zeros, a cell outside the
cache, or positions of an image in an IMROPE model, stops the backend with a message that names the cause.

The records run where the score is, after the nodes of the region that read their operands, and ggml-alloc gives the memory of a tensor to another
tensor once its last reader in the graph has run. A graph input is freed after its last reader like any tensor (only the scheduler's copies are
protected), so the cells of the tokens, the lists of the new pools and their positions, and the pool lists are no longer where they were when the
record starts. The raw keys, the result of the layer's key projection, are freed after the CONCAT that reads them. The area therefore also holds a copy of each:
the backend copies the inputs into it before the launch, a CPY record copies the raw keys into it at the CONCAT, and the records read the copies.

Tesseract Pivot costs the score as an attention unit and the selection as a BLOCK unit (PV-19). The layer's projections come in front of the
indexer in llama.cpp's graph (PV-20). The score leads them, in front of the first, and the selection runs while they stream (PV-25), so the order of
the records is the indexer's products, the score, the projections' BEGINs, the selection, their ENDs and consumers, the attention.

---

## 8. One launch per decode token: what llama.cpp's graph needs

The full-mode target is that every decode graph produces exactly one Tesseract split. This needs:

1. R1, every node after the input layer is supported (§9.3 supports_op table), including the nodes of the reserve
   graph (prefill T up to n_ubatch). A node whose pre-allocated tensor sits in a Tesseract buffer must be
   supported, or the scheduler aborts ([llama-pin.md](../llama-pin.md)); that applies to SET_ROWS into the KV
   cache. `GGML_OP_DUP` and a SET_ROWS whose dst is not a KV tensor stay unsupported: the unselected embedding
   branches of `ggml_build_forward_select` appear in every decode graph, and a supported DUP there would create a
   second Tesseract split. supports_op does not test `GGML_TENSOR_FLAG_COMPUTE` (test-backend-ops asks before
   the flag is set); `graph_compute` skips flagless nodes and makes no launch for a split that has none (SW-40).
2. R2, token embedding stays on the CPU. llama.cpp keeps the input layer on the CPU. Its GET_ROWS forms a CPU split
   before the device split and costs no launch. The scheduler copies the n_embd f32 result in with `set_tensor`.
3. R3, KV cache on the device (full mode): run without `-nkvo` (`offload_kqv` = true), with `-ctk q8_0 -ctv q8_0` and
   `-fa on`. The pinned llama.cpp refuses a quantized V cache without FA. Matmul mode runs with `offload_kqv` = false
   (§10.4).
4. R4, Hadamard KV rotation off (SW-16). With a quantized KV cache and head_dim % 64 = 0, llama.cpp rotates Q, K
   and V and un-rotates the attention output by `MUL_MAT(rot, x)` with the hint `GGML_HINT_SRC0_IS_HADAMARD`, where
   `rot` is an F32 matrix (`cache_k_rot_l<N>`, `cache_v_rot_l<N>`) that llama.cpp creates beside the KV cache. That src0
   is not a weight the loader placed and cannot become an MVM weight, so the rotations would split attention into CPU
   islands. Device runs and every baseline therefore set `LLAMA_ATTN_ROT_DISABLE=1`. The backend refuses a `MUL_MAT` with
   the hint and warns once.
5. R5, graph inputs (`inp_pos`, `kq_mask`, `k_idxs`, `v_idxs`, `inp_out_ids`) are written by the scheduler through
   `set_tensor` before the launch. They are copies, not launches. The builder lists the index inputs in the
   preload table.
6. R6, compute buffers fit the device (SW-26, SW-46). A buffer gets one window: ch0 IO, else the low 512 MiB of
   ch1–3, else symmetric WEIGHT-heap reservations of at least 64 MiB between the weights and the KV planes;
   `get_max_size` is 512 MiB (at least the largest single tensor). Chunks are sized from the reserve graph, so
   the reserved logits chunk (vocabulary × n_ubatch × 4 bytes) stays on the device. A chunk that still does not
   fit is staged and runs in its own launch (one extra launch per token, reported by TSR_STATS as "staged
   chunks"); only MUL_MAT is staged, because the full-mode kinds address their operands in place (SW-53). supports_op
   refuses a full-mode op with an operand in host memory or in a buffer that will be (an ANY buffer of leaf data
   only: control vectors and LoRA adapters; every buffer under `TSR_FORCE_HOST`), which then runs on the CPU. A
   compute buffer that gets no window is placed at its first data access, after the scheduler split the graph:
   graph_compute then aborts naming the buffer and the remedies (a smaller `-ub` or `-c`, or `TSR_KINDS=m6`).
   With the KV cache on the device, `TSR_FORCE_HOST` needs `-nkvo`.
7. R7, graph reuse. llama.cpp reuses the graph while the KV bucket (256 cells) is unchanged
   ([llama-pin.md](../llama-pin.md), KV padding and graph reuse). The backend caches the op list by (graph
   identity, node addresses). Per token the host writes the inputs, launches once and reads the logits. A new
   bucket builds one new op list.
8. R8, trailing CPU ops are allowed. A final logit softcap (SCALE, TANH, SCALE) runs on the device: the VU has TANH
   (VU §6.5).
9. R9, no backend sampling (`-bs`) in full mode. Sampling stays on the host.
10. R10, not supported in full mode: context shift (K-shift RoPE on a q8_0 cache), KV defrag through ggml ops, and
    multi-sequence streams above 1. supports_op logs once, before the scheduler stops on the pre-allocated cache
    tensor, an op other than SET_ROWS writing into the device cache and a refused SET_ROWS into it, naming the
    cause: several sequence streams (`-np N` without `--kv-unified`: use `--kv-unified` or `-nkvo`), more than
    2,048 cells per ubatch (the I64 indices are one preload entry of at most 256 lines: use `-ub` of at most
    2048) or another reason (for example `TSR_FORCE_HOST`).

Ops in the two model families (pinned llama.cpp):

| Model | Ops on the device in full mode |
|---|---|
| Qwen2.5 (`src/models/qwen2.cpp`) | RMS_NORM, MUL, MUL_MAT (+ bias ADD, fused), ROPE NEOX, SET_ROWS (K, V), FLASH_ATTN_EXT (GQA), ADD (residual, fused), GLU SWIGLU, GET_ROWS (`inp_out_ids`), MUL_MAT (head) |
| Gemma 4 dense (`src/models/gemma4.cpp`) | MUL by `inp_scale_rows` (the sqrt(n_embd) embedding scale as an F32 graph input [1, T]: VOP.MULC with a per-row c vector; in the leading CPU split or on the device, one launch either way), RMS_NORM (+MUL; per-head q/k norm; V without weight), MUL_MAT, ROPE NEOX (freq_factors on full-attention layers; a different freq_base on SWA layers), SET_ROWS into two caches (iSWA), FLASH_ATTN_EXT (scale 1.0, SWA mask), ADD, GLU GEGLU (GEGLU16), MUL (`layer_output_scale`), GET_ROWS, MUL_MAT (head, tied to `token_embd`), [SCALE, TANH, SCALE] |

The Gemma 4 12B shape used by the tests: 48 layers (pattern 5 SWA : 1 full), n_embd 3840, n_head 16, n_head_kv 8
(SWA) / 1 (full), head_dim 256 / 512, n_ff 15,360, vocabulary 262,144, n_swa 1024, rope base 1e6 / 1e4 (SWA), rope
dims 512 / 256 with `rope_freqs` [256] on full layers, final logit softcap 30, no `attn_v` on full layers (V = K
projection), no `output.weight` (tied), `layer_output_scale` [1]. The pinned llama.cpp loads it as
`LLM_TYPE_UNKNOWN` (no size label), which changes nothing in the graph.

---

## 9. Host software

### 9.1 Transport API (`sw/transport/tsr_transport.h`)

EX §10.1 is the API, verbatim: open / close / name / config / write / read / csr_read / csr_write,
`tsr_image_open` / `close` / `kernel` / `id` (64-bit), `tsr_transport_boot` (warm if possible, else cold; HELLO
checked), `tsr_transport_launch(t, const tsr_launch *, uint32_t *seq)` with `tsr_launch {type, flags, kernel,
arg[7]}` (blocks only at `LQ_DEPTH` outstanding), `tsr_transport_wait(t, seq, timeout_ns, tsr_record *)`,
`tsr_transport_call`, `_cancel`, `_stop`, `_set_event_cb`, `_soft_reset` (`SOFT_RESET`, wait `SR_BUSY` = 0) and
`_log_drain`. SW adds only conveniences on top of it, not a second protocol: `tsr_image_open_default` (`$TSR_IMAGE`
or the build's `tsr-fw.elf`), `tsr_image_path`, `tsr_transport_image` (the booted image or NULL), the version
queries `tsr_image_versions`, `tsr_transport_versions`, `tsr_basis_version` and `tsr_versions_str` (§6.9),
`tsr_record_decode` (the fields of a record: type, status, error code, SEQ, RET, the first error's ticket, info,
w0 and push index, DURATION in core cycles, 0 for an OK DONE or PONG because EX §4.8's minimal reads skip r7),
`tsr_status_name` and `tsr_transport_get_stats` (launches, wall time, CSR and byte counts, log words and drops,
staged chunks).

Protocol layer (`tsr_kdev.cpp`, SW-18). One implementation serves every kind and follows EX §2.1, §3, §4.8 and
§10.2:

- Open:
  1. Read and check `ID` (0x5453_5231), the `VERSION` major (1), `CFG*`, `CAPS`, `CFG3`, `CTL_ID` not 0, `RV_CFG`,
     `Q_DEPTH` and `RV_FREQ` not 0 (else "no `clk_rv`").
  2. Clear `ADAPTER_STATUS`.
  3. Read the host counters (`LQ_SEQ`, `LCQ_RD`, `LOG_RD`) and the `LQ_W` shadow from the device: the rings count
     on across processes, only a card reset zeroes them.
  4. Unless `TSR_ATTACH=1`: `SOFT_RESET` and wait `SR_BUSY` = 0 (`TSR_RESET_MS`), which stops a control core left
     running by an earlier process and discards the records and log words it left unread (counted in one
     message, not decoded); then bind (channel bases, `MEM_EN`, EX §9.2); then, with a DBG block, write
     `DBG_CTRL.HIST_CLEAR` (DB §5.6), after a message if the history ring was frozen.
  5. If DB's configuration is armed (`SERIAL`, `ERR_STOP`, `HUNG_STOP`, `HALT_ON_BOOT`, an enabled TBP, a stop:
     DB keeps them across `SOFT_RESET`, DB §7.3), report it; every wait then reads `DBG_STATUS` and `DBG_CFG` at
     its backoff polls, as with `TSR_TILE_SERIAL=1` or a debugger's CSR write.
- Boot: per EX §3.3–§3.5: warm restart when VERIFY of every ITCM segment matches, else a cold load (`LOAD_ADDR`,
  `LOAD_DATA` words, receive CRC, VERIFY CRC); `RV_BOOT` = 0; `RV_RUN` = 1; wait for HELLO (`TSR_BOOT_MS`) and
  check the image id, the Basis ABI, the kind table signature, the kernel count and the Tesseract Basis version
  (§6.9).
- Launch: EX §4.8: at most `LQ_DEPTH` launches outstanding (host-side credit, no read); write the `LQ_W` words
  that differ from the shadow copy; write `LQ_PUSH`.
- Wait:
  - Consume the LCQ (EX §4.8): read `LCQ_WR`, read r0 of each new record (r2–r6 only when needed), deliver events
    to the callback, write `LCQ_RD`.
  - Poll policy: busy-poll while the elapsed time is below the last service time of the same kernel (measured by
    the host from the push or the previous answer, since the minimal reads skip r7 DURATION), then poll every
    max(10 µs, 1 % of that time) with sleeps; between polls call `kdev::idle()` and release the transport mutex
    (DB's in-process debug service needs it). The simulated kinds (`sim`, `mock`, `vkernel`) count timeouts and
    the poll policy in device time (MTIME at the nominal core clock), `xrt` in host time.
  - Drain the log every poll if `TSR_LOG` is set, else every 10 ms.
  - Timeout (`TSR_LAUNCH_TIMEOUT_MS`, default 60,000; 0 = none): time counts only while `STATUS.RV_HALTED` = 0
    and `DBG_STATUS.STOP_ACTIVE` = 0 (read once per backoff poll); with `DBG_CFG.SERIAL` = 1 the timeout is off
    (DB §4.1). On a timeout the transport follows DB's recovery ladder (DB §7.3): level 0 hang dump
    (`TSR_DUMP_DIR`), level 2 `LQ_CANCEL` covering the outstanding launches and a wait of `TSR_ABORT_MS` for
    DONE / ABORTED, then level 3 `SOFT_RESET` + warm restart (EX §3.5) if the RISC-V is stuck. A hung unit
    (`UNIT_HUNG`) ends with "card reset needed" (EX §8.6).
- TRAP record: drain the log, report the decoded trap (cause, `mepc` to function and line); attach GDB if
  `TSR_GDB_WAIT` asks for it, else `SOFT_RESET` + warm restart.
- PLAT_ERR (EX §8.6): one report per episode (`STATUS.PLAT_ERR` at a backoff poll or a DONE PLAT_ERR answer). The
  episode covers the launches pushed before it was seen; `ADAPTER_STATUS` (W1C, which drives `plat_err_i`) is
  cleared once all of them have answered, so they answer PLAT_ERR and later launches answer normally even when
  launches are pipelined. An adapter error raised during the episode extends it to the launches pushed so far.
- Watermarks (EX §4.9): a watermark written since the last `SOFT_RESET` is rewritten just below the oldest
  unanswered launch 2^30 launches after its write, so it never wraps onto new launches (it would after 2^31).

kdev (EX §10.2). Methods: `reg_read`, `reg_write`, `mem_read`, `mem_try_read`, `mem_write`, `num_ch`, `ch_bytes`, `buf_bytes`, `ch_addr`,
`detect_capacity`, `describe`; `KREG_ADAPTER_CTRL` and `virtual void idle(uint32_t poll_iter, uint64_t interval_ns)` (EX's `advance`
hint), with `now_ns()` (the time base), `simulated()`, `has_adapter()` and `sim()` (`sw/transport/tsr_kdev.h`).

| kdev | `idle()` and specifics |
|---|---|
| `sim` | in-process simulator behind the core CSR port; `idle()` = `tsr_sim_advance(budget)`; a host read of `LCQ_WR`, `STATUS` or `LOG_WR` first runs the model to the next host-visible event (EX §10.2) |
| `mock` | the `sim` kdev plus the `ap_ctrl_none` adapter register model (channel bases, `MEM_EN`, `ADAPTER_STATUS`, error injection) |
| `vkernel` | the Verilated kernel server with two clocks; `idle()` runs the server's clocks |
| `xrt` | `ap_ctrl_none` compute unit opened through `xrt::ip` with exclusive access; registers through `read_register` and `write_register`; one device-only BO per channel (memory topology from `xrt::xclbin`, EX §9.1) whose usable size is the capacity measured at open; `idle()` sleeps (backoff) |

The `xrt` kdev reads the `TSR_XRT_DMA*` and `TSR_XRT_CH_GIB` settings.

### 9.2 Environment (host)

| Variable | Meaning | Default |
|---|---|---|
| `TSR_DEVICE` | `sim`, `mock`, `vkernel`, `xrt`, `none` | `sim` |
| `TSR_IMAGE` | firmware ELF (EX §10.2) | build tree `tsr-fw.elf` |
| `TSR_LAUNCH_TIMEOUT_MS`, `TSR_ABORT_MS`, `TSR_BOOT_MS`, `TSR_RESET_MS` | wait timeout per launch (debug-aware, §9.1), cancel wait, HELLO wait, `SOFT_RESET` wait (EX §10.2) | 60000, 10000, 2000, 15000 |
| `TSR_LOG`, `TSR_LOG_LEVEL` | decode the log to `stderr` or a file; `LOG_CFG.LEVEL` 0 FATAL … 5 TRACE (DB §6.1) | off, 3 |
| `TSR_ATTACH` | open without `SOFT_RESET` or load (debugger, post-mortem) | 0 |
| `TSR_TRACE` | per-launch trace dumps | off |
| `TSR_STATS` | launches per token, ops per launch, fused ops, staged chunks (DB §8.6) | off |
| `TSR_MON`, `TSR_MON_DIR`, `TSR_MON_PERF_MS`, `TSR_MON_KEEP`, `TSR_MON_MODEL` | the live monitor record of the owner (SW-87, [prof-dbg.md](../prof-dbg.md) §7): `0` turns it off; directory; least ms between PERF reads; keep the file at exit; model name | on, `/dev/shm`, 100 |
| `TSR_GDB`, `TSR_GDB_WAIT`, `TSR_DEBUGGER`, `TSR_DUMP_DIR`, `TSR_TILE_SERIAL`, `TSR_PROF*` | DB §9.5 | off |
| `LLAMA_ATTN_ROT_DISABLE` | must be 1 for device runs and baselines (R4) | set by klcheck, numcheck and the tests |

### 9.3 `sw/ggml-tesseract`

Matmul mode: attention stays on the CPU (`offload_kqv` = false, §10.4). `graph_compute(split)` builds an OPL with
one MUL_MAT record per MUL_MAT node (and one MUL_MAT_ID record per MUL_MAT_ID node), plus JOINs (two MUL_MATs
are dependent only if one reads the other's output; host-side hazard analysis over DRAM byte ranges covers WAR
and WAW), stages host-memory chunks (`tsr_lower_staged`, `tsr_act_loc`), writes the OPL into the OPL cache (an
LRU in the 64 MiB OPL region, keyed by content hash), launches `graph` and waits. On DONE STATUS TILE_ERR it
maps RET-1 to the ggml node and aborts with the node name, the error code and `ERR_INFO`. `supports_op`
(MUL_MAT rules) gives one launch per split. `tsr-opl.{h,cpp}` holds the builder, hazards, encoding and cache;
tiling is in `plan.hpp`. MUL_MAT src0 is resolved by `tsr_resolve_weight`; a raw-buffer src0
(`test-backend-ops` puts src0 in non-WEIGHTS buffers) is converted lazily (`tsr_lazy_*`).

Full mode. Builder passes:

1. Drop no-op nodes (NONE, VIEW, RESHAPE, PERMUTE, TRANSPOSE).
2. Resolve each tensor to a handle and line stride.
3. Fuse (SW-42): MUL_MAT + ADD whose other operand is a bias or the residual (via the MUL_MAT addend); RMS_NORM +
   MUL(weight).
4. Compute dependencies (RAW, WAR, WAW over the DRAM byte ranges of ggml-alloc addresses, `kind_ranges`),
   transitively reduce them, and emit JOINs above two.
5. Build the preload table (index inputs, positions, MSUMs; SW-43).
6. Encode.

The result is cached per graph identity (R7, SW-45).

Deferred MUL_MAT (SW-92, SW-93). The ST of a MUL_MAT holds back the DMA queue until its MVM is done (§7.3), so the
builder lowers a MUL_MAT as a MUL_MAT_BEGIN and a MUL_MAT_END (§7.4) when the records after it can run under its
MVM. A node is eligible when the booted image has MUL_MAT_BEGIN, MUL_MAT_END and JOIN, the record is a plain
MUL_MAT (a fused bias or residual ADD included; not MUL_MAT_SCALE or MUL_MAT_SOFTCAP) of one weight part, it is
not staged, the firmware's plan for it (`mm_plan` on the device's CFG values) is one T-tile, and `TSR_MM_DEFER` is
not 0. The exception to "one weight part" is the blocks of a head in row blocks with a soft cap behind it (SW-97,
§7.11): each block is an eligible record, and the backend adds the cap of block `p` after the record of block
`p + 1`, so the builder emits the END of block `p` before that cap and the cap runs under the MVM of block `p + 1`,
with at most two BEGINs of the head open. The builder keeps an eligible record pending until the next record is
added. The next record decides: if its ranges touch the y rows of the pending record, the pending record is
emitted as a MUL_MAT; otherwise it is emitted as a MUL_MAT_BEGIN. A pending record with nothing after it (a cut,
the end of the graph) is a MUL_MAT.

The END of an open BEGIN is added lazily: before the first record whose ranges touch the BEGIN's y rows, before
every cut of the list (`tsr_flush`, whatever its reason) and at the end of the graph. So no record between a BEGIN
and its END touches the y rows (the rule of §7.3), and a BEGIN and its END are always in one list. At most eight
BEGINs are open at once: the END of the oldest comes before a ninth BEGIN. `add` answers NO_ROOM early enough that
the pending record and the ENDs of the open BEGINs still fit the 4096 records of the list.

Dependencies of a split MUL_MAT. A BEGIN has the ranges and the dependencies of its MUL_MAT: it reads x, the addend,
y with ACC_DST and the weight rows, and writes y. The write is there for the records before it: a BEGIN that the
executor closes early (§7.3) pushes its ST without END's dependencies, so an earlier reader or writer of the y rows
belongs before the BEGIN. An END reads nothing, writes y and has its BEGIN as an explicit predecessor
(`tsr_opl_builder::add`'s `pred`). The ranges give the same edge, since the END's write of y overlaps the BEGIN's
write; the explicit one is kept so that the edge does not depend on the ranges. The BEGIN is its only dependency. A
record that reads or writes y depends on the END (which implies the BEGIN). A record that overwrites x or the addend
depends on the BEGIN, whose ticket is its last LD. BEGIN and END carry the tag of the node, so an error in either
names the node. The profile (`TSR_DUMP_PLAN`) gives the BEGIN the reads, the weight bytes and the ideal MVM cycles
and the END the write bytes; the ST joins to the END, and the sum of the two records is the node's.

`TSR_STATS` counts the records of each kind, BEGIN and END included; the MUL_MAT count of a launch line and of the
statistics is the number of matrix products (MUL_MAT and MUL_MAT_BEGIN records), and the line names the BEGIN and END
counts after it.

supports_op (full mode). Every condition below also requires every operand's base offset and row stride to be
multiples of 64 bytes.

| Op | Supported when |
|---|---|
| NONE, RESHAPE, VIEW, PERMUTE, TRANSPOSE | always |
| MUL_MAT | the matmul-mode rules (`docs/spec.md` §12); no scale operand (src[2], src[3]), no Hadamard hint, and no src1 precision above Q8 |
| ADD, MUL | F32; src1 broadcast by whole rows (a row period) or a single scalar |
| SCALE | F32; rows as for UNARY (below) |
| RMS_NORM | F32 rows |
| GLU | SWIGLU, or GEGLU lowered to GEGLU16 (the CPU's fp16-table form, VU §6.5); split form or non-swapped single form |
| ROPE | NORM/NEOX, F32, I32 positions that are a graph input, freq_factors F32 or none, head_dim a multiple of 16 (≤ 1024) and n_dims a multiple of 32 (NEOX) or 16 (NORM) (VU §5.4); IMROPE as NEOX when the positions are llama.cpp's `inp_pos` input and its streams are equal (text, SW-72); no other mrope / vision modes |
| GET_ROWS | F32 src0 in a compute buffer, I32 ids that are a graph input; the crop of the inject view of a mixer of more than one token (SW-127: HC_MIX and HC_POST in the image, a record that picks the rows from the hyper-connection area into the lines after them); the gathers of the cells of a recurrent-state cache (the pending rows of the replay) and of a conv history by `rs_rep_cols` (SW-112, SW-113) |
| SET_ROWS | dst in a KV buffer, F32 src, I64 ids that are a graph input (any other SET_ROWS: false, R1) |
| SET_ROWS into `cache_idx_k_l<n>`, GET_ROWS of a view of it, the ROPE of the pooled key (positions `kpool_new_pool_pos`) | QSA_SCORE and QSA_SELECT in the image; the cache one stream in a Tesseract KV buffer (two planes of E = 128, AT-23) whose worst shapes plan (§7.13). The stores, the gathers and the rotation are the same for every token count; they run in the QSA_SCORE record (or, for the GET_ROWS of the pooled keys of a ubatch the CPU selects for, filled by the host after the launch) |
| LIGHTNING_INDEXER, TOP_K (of its score), TOP_K_MASK | the same, and at most T_MAX tokens (`ne[1]`); a longer ubatch runs them on the CPU. They run as members of the group (QSA_SCORE at the score, QSA_SELECT at the TOP_K_MASK); one the group did not take stops the backend with the matcher's reason (§7.13) |
| FLASH_ATTN_EXT | AT §2.6: Q F32; K/V q8_0 views in KV buffers; D = DK = DV ∈ {64, 128, 256, 512}; mask F16 or none; `max_bias` = 0; `logit_softcap` = 0; no sinks; `n_kv_max` is a hint and is ignored (SW-119); no K/V rows or bias operand (src[5] to src[7]); the mask is a tensor named `*kq_mask*` or a `RESHAPE` of an F16 tensor with such a name (AT-24) |
| CPY, CONT | F32 → F32 with contiguous rows; a copy whose two sides have rows of different length but the same values, into one dense run, regroups into the source's rows (the new GDN state into its cache cell); else the dense rows of SW-114 (the pending rows of the replay, a conv window of several sequences). The CONT of a replay conv window is a CPY into the device's channel rows (SW-113) |
| UNARY | TANH; GELU lowered to GELU16; SILU; SIGMOID; SOFTPLUS (kind SOFTPLUS, SW-69). A tensor whose rows break the 64-byte rule is one flat row when it is contiguous (the `[1, H_v]` gate tensors); a view whose leading dimensions follow each other takes rows of those dimensions joined, each side with its own whole-line row stride (the `[1, H_v, T]` beta view of the merged beta and alpha product, the `[d, H_v, T]` z view of the merged projection of a Gated DeltaNet layer) |
| GATED_DELTA_NET | F32; scalar gate (`g->ne[0] = 1`), K state snapshots (K > 1 with one sequence only: a chain of records, §7.11), the replay form with one sequence, `H_v` a multiple of 16, `S_k = S_v` and `n_pend <= 16` (two records, SW-112), S_v a multiple of 16 up to 256, H_v a multiple of H_k, g / beta contiguous with H_v a multiple of 16 when there is more than one token, state contiguous; q / k / v rows with heads and tokens 64-byte spaced (§7.10) |
| CONCAT, SSM_CONV, CPY of a conv state | the group of §7.10 (SW-71): CONCAT(state, transposed tokens) along time, SSM_CONV with F32 taps, d_conv 2 … 10, C a multiple of 16, and the state CPY (one per rollback slot, §7.11), with the state cache in a Tesseract buffer; the replay form of that group (SW-113): `GET_ROWS` of the history, CONCAT along dim 1 (one slice, F32, rows of whole lines: two CPY records), the commit CPY, the CONT and the SSM_CONV that reads it, one sequence; any other CONCAT: F32 along dim 0 with rows of whole lines (two CPY records, SW-85) |
| MUL_MAT of `ple_conv1d`, IM2COL, CONT, CONCAT and state CPY of the PLE convolution | the group of §7.10 (SW-120): the CONCAT of the 9-column history (`cache_ple_r_l<N>`) with the tokens, the dilated IM2COL (kernel 4, dilation 3, one dimension, no padding), the `MUL_MAT` by the weight `[4, 1, C]` (F32 or BF16, C a multiple of 16, in a Tesseract buffer), the `PERMUTE` and `CONT` of its result, an optional `SILU`, and the state CPY; each node is accepted by the shape of its own sources, so the chain is never split |
| REPEAT | `[n, 1, T]` → `[n, hc, T]`, F32, n a multiple of 16, hc 2 … 16, a result tensor of its own: hc `CPY` records (SW-118); the per-expert scale of a MoE layer (`ne[0]` = 1) is the other shape (§7.9) |
| DSV4_HC_PRE, DSV4_HC_POST | HC_MIX and HC_POST in the image; F32 streams `[n_embd, hc, T]` with `n_embd` a multiple of 16, whose tokens are a multiple of 64 bytes apart; DSV4_HC_PRE is the gated form (`mixed`, one use of the gate), as PRE_ONLY at any T; DSV4_HC_POST without a fourth operand, with `w` rows of whole lines (one token) or, for more tokens, the weights SCALE 2 of the SIGMOID of an inject source (SW-127). The chains before them (§7.12) are the nodes of §7.12's groups, accepted as the nodes they are (RMS_NORM with MUL, MUL_MAT, SCALE, SILU, SIGMOID); at more than one token the SILU of the lo view and the SIGMOID of the inject source are accepted by their producers (HC_MIX and HC_POST in the image) |
| SUM_ROWS, SCALE, ABS, SGN, CLAMP, SQRT, MUL, SIGMOID of the PLE gate chain | PLE_GATE in the image and the producers of the node up to the MUL of the key and the query, which must be the two grouped norms of §7.12 (each a MUL of an RMS_NORM by a weight leaf, at most 16 streams: the engram gate of DeepSeek V4 and Hy V4 has the same chain with another product and stays on the CPU) (`tsr_ple_member_probe`); the node runs only as a member of the PLE_GATE group (else the builder stops with a message that names the chain) |
| FILL | F32 (or F16 of zeros, as words of zeros: the keep value of `TOP_K_MASK`), contiguous, in a Tesseract buffer: a view of a recurrent-state cache or a tensor of its own. A view starts and ends on a 64-byte line (the stores write whole lines). A view of no rows is supported and makes no record. What is refused runs on the CPU when the tensor is its own; a view of a cache in a Tesseract buffer cannot move, and the scheduler stops with an error. A destination of more than 4,096 lines is written as rows of 4,096 lines and a record for the rest, which the ring budget can lower (SW-109) |
| GET_ROWS, SCALE, CPY on a recurrent-state cache | when the cache is in a Tesseract buffer; a cache in another backend's memory keeps the op on the CPU (SW-72) |
| DUP, nodes without `GGML_TENSOR_FLAG_COMPUTE` | false (R1) |
| MUL_MAT_ID | `MUL_MAT_ID` kind in the image; weights a loadable 3D expert tensor (WEIGHTS buffer, or raw bytes converted at graph_compute, or llama.cpp's unallocated probe leaf), `N` a multiple of 16, x F32 rows of whole lines, ids I32 rows, result of its own; a weight scale operand src[3] an F32 vector of `n_expert` (a shape and raw-address check in the probe, SW-110), no src[4] (§7.9, SW-62) |
| SOFT_MAX, ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV, REPEAT of the MoE chains | `MOE_ROUTE` (the router chain) or `MUL_MAT_ID` + `CPY` + `MUL` (the scale chain) in the image, and the node's own sources match `build_moe_ffn` (§7.9, SW-64); the fusion pass takes the group |
| everything else | false |

One lowering for supports_op and the builder (SW-20, SW-41). `tsr_lower_m7` turns a node into its record (§7.2
words); supports_op runs it in probe mode (handles 0, the KV shape from `tsr_kv_identify`, no device state) and
asks the kind's planner (`plan_kind` on the device's CFG0–3 and CAPS values) and `opl::check_args`, so the host
refuses exactly what the firmware cannot plan or the builder cannot encode (`ggml_tesseract_units` sweeps
shapes of every kind against independently built words). The 64-byte rule: every row operand's base and row
stride are multiples of 64 bytes, and a result that is a view must have rows of whole lines (n·4 % 64 = 0),
because the kinds store whole lines and a row ending inside a line would overwrite the viewed tensor's bytes
after it; a result of its own may be one row ending inside a line (ggml-alloc pads it). KV views must be the
ones llama.cpp builds with one stream: starting at the plane's cell 0, cells `row_size(E)` and heads
`row_size(D)` apart. Operands in host memory are refused (R6, §8).

Preload table (pass 5, SW-43). One entry per (source handle, size): positions, K indices, V indices, the MSUM
and the last layer's `inp_out_ids` (and per cache for iSWA models); index inputs must be graph leaves. FA_NEW
(word 21) names the indices of the SET_ROWS_KV that wrote the record's K plane earlier in the same
graph_compute, as its own entry when that record went into an earlier list, so the chunk order (hence the
output) does not depend on where the builder cut its lists. A list is cut early at 4096 records or when an
entry does not fit the 256-line preload area; a FLASH_ATTN's own entries, the MSUM (ceil((32 + 16 T) / 64)
lines) and FA_NEW's K indices (ceil(8 T / 64)), must fit one fresh list together: T at most 680. supports_op
refuses a FLASH_ATTN of more tokens, which then runs on the CPU. FA_NEW across a cut reads the K indices from
DRAM at the start of the FLASH_ATTN's list. The FLASH_ATTN is not a ggml consumer of the indices, so ggml-alloc may
reuse their bytes after the last SET_ROWS_KV that reads them. In a layer with its own KV only the V SET_ROWS_KV lies
between the two (llama.cpp's `build_attn` expands q, k and v before the cache writes). A layer that shares KV (Gemma 3n
and 4, E2B and E4B) attends to a plane that an earlier layer wrote, with the nodes of the layers in between, and their
results lie on the indices. When a node between a K SET_ROWS_KV and the last FLASH_ATTN that reads its plane overwrites
the indices (the byte ranges of the node results), graph_compute puts a CPY record right after the SET_ROWS_KV that
copies the indices to a device area of its own (`tsr_lower_kidx_snapshot`; 8 slots of 8 KiB, one per index tensor,
taken at the first use like the MOE_ROUTE scratch). A FLASH_ATTN in a later list than the CPY preloads FA_NEW from
the copy; one in the list of the CPY reads the original, which is still intact at the start of that list. The words
and the chunk order are the same, so the output bits do not depend on the copy. When the copy cannot be taken (no room
for the area, an image without CPY), graph_compute checks that no node between the two writes the indices whenever a
cut separates them, and aborts naming the node otherwise.

Plan cache (R7, SW-45). A graph's lists are kept under `tsr_graph_key` (node and source addresses, ops, flags,
shapes, strides, op parameters; not values) salted with a placement epoch; a hit re-registers the FLASH_ATTN
mask readers, checks their words and runs the lists. A build that stages a MUL_MAT is not kept. A build that
converts a weight lazily (a 1-D float tensor of a weight buffer used as a matrix of one row: the shared-expert gate of a MoE
layer) is kept with the conversions it names (SW-128).

Compute heap (R6, SW-46). `get_alloc_size` pads to 64 bytes only where ggml allows it (`[TAG_ALLOC_SIZE_EXPAND]`:
leaves, views, quantized types, MUL_MAT, FLASH_ATTN_EXT); ggml-alloc pads every block to the 64-byte alignment,
which holds a single row's whole-line store.

Order of the nodes (SW-96). The backend's `graph_optimize` hook orders the nodes of each split before ggml-alloc runs and
before the builder lowers them, so that independent matrix products run where the MVM unit is idle and become the
MUL_MAT_BEGIN and MUL_MAT_END records above. The scheduler is Tesseract Pivot, area PV ([design/07-graph-scheduler.md](07-graph-scheduler.md)):
the adapter forms units from the nodes with the builder's own fusion matchers, a core with a cost model of the control core,
the glue pipeline and the MVM unit searches the order, and a node-level validator checks it. The builder derives its records
from the final order and the byte ranges, so nothing else changes. The backend remembers the order of the first graph of each
structure and gives it to every later graph of that structure after a check (PV §6.6), because ggml-alloc replays its plan by node index.

Knobs. `TSR_MM_DEFER=0` lowers every MUL_MAT as one MUL_MAT record (read once; default on). The device output of a
graph is the same with and without it. `TSR_PIVOT=0` turns the node ordering off (read once at open; default on); the pass
is also off when `TSR_MM_DEFER` is 0 or the image lacks MUL_MAT_BEGIN or MUL_MAT_END (PV §8.1). The device output is the same
with and without it. `TSR_KINDS=m6` restricts the device to MUL_MAT (the matmul mode; the matmul-mode e2e ctests run with it and
`TSR_COMPUTE_WINDOWS=io`); `TSR_KINDS=m6,+MUL_MAT_ID` adds MUL_MAT_ID (§7.9). `klcheck` and `tsr-numcheck`
`--phase m6` set the matmul-mode restriction (SW-49).

Versions (§6.9, SW-54). At open the backend refuses an image whose Tesseract Basis (major, minor) is older than
its own and builds a kind mask from the booted image's `.tsr_kinds` (`TSR_KINDS=m6` intersects it with NOP,
JOIN and MUL_MAT); supports_op, the MUL_MAT path included, refuses a kind outside the mask ("kind ADD is not in
the booted image (Tesseract Basis X.Y.Z, image <id>)", at `TSR_DEBUG=2`), so a subset image leaves those ops on
the CPU; the builder asserts the mask before each launch. The description reads "Tesseract Core 1.0 (VU ATT
GDN; sim, C=4, …), Tesseract Basis 1.10.2 (ABI 1, N kinds, image <id>)";
`get_proc_address("ggml_backend_tesseract_versions")` returns the `tsr_versions` of the opened device. `sw/rt`
applies the Basis rule and requires MUL_MAT.

Weight placement. llama.cpp places a weight by a probe op (`src/llama-model-loader.cpp`); its ROPE probe has
every parameter 0, which the planner would refuse, so probe mode plans a ROPE with `n_dims` 0 and a freq-factor
tensor as a full rotation: a model's `rope_freqs` lives on the device (else every full-attention layer's ROPE
would read it from the CPU and cut the split).

KV buffers (SW-17, SW-47). `init_tensor` records each tensor; a buffer of usage ANY whose tensors are all
`cache_<tag>k_l<n>` or `cache_<tag>v_l<n>`, q8_0, 3D contiguous `[E, kv_size, n_stream]` with E % 64 = 0,
64 <= E <= min(K_MAX, 511 · 64), LG < 2^16 and a plane < 2^28 beats is a KV candidate (AT §4.6; a buffer with
any other tensor keeps the ordinary buffer rules). Its planes are placed at the first data access (llama.cpp's
clear): one plane per (tensor, stream), top-down in the symmetric WEIGHT heap (`alloc_top`, the same offset on
every channel, 4 KiB aligned, the first tensor highest); when they do not fit, the lazily converted weights are
dropped and the allocation retried, else the backend aborts suggesting a smaller context or `-nkvo`.
`set_tensor`, `get_tensor`, `memset_tensor` and `clear` take any byte range and convert in windows of whole
local groups (8 MiB of plane bytes) with AT's `tsr_kv_set_bytes` and `tsr_kv_get_bytes`; a window is read from
the device only when the access does not cover all its rows. llama.cpp's state save and load is lossless
(`ggml_tesseract_kvstate`). llama.cpp's size-0 dummy buffers of the memory-fit pass have no context; supports_op
treats their cache tensors as KV tensors (the builder's `kv_probe`).

Mask summaries (SW-32, SW-44, SW-48). A tensor is a mask when its name contains `kq_mask`, F16,
`[n_kv, n_q, 1, 1]`, in device memory; supports_op also requires n_kv = K's cells and n_q = Q's tokens.
`get_alloc_size` reserves, behind the mask, its MSUM (32 + 16 · n_q bytes) and one f32 copy (n_q · 64 ·
ceil(n_kv/16) bytes). Each FLASH_ATTN is registered as a reader (scale, E, D, G) on every build and every
cached reuse; the reader set only grows until the mask's shape changes or its buffer is freed or reset. On each
`set_tensor` or `memset_tensor` of a mask the producer writes the MSUM (`tsr_msum_build_f16`), plans every
query tile of every reader with the shared planner (`tsr_fa_plan`) and writes the f32 copy of a scale
(`tsr_msum_mask_f32`, fdiv(m, scale)) only when the MSUM is GENERAL or a tile takes the GENERAL path. When the
planner would refuse a tile (AT §6.6 rule 5 and 6), the producer promotes the MSUM to GENERAL (flags bit0,
header word 4 = the reserved copy's handle) and writes the copy, so the executor never refuses for mask data
and there is no CPU fallback. One copy per distinct scale: the first in the reservation, further ones as side
allocations of the WEIGHT heap (never evicting weights); an all-±0 / -inf mask gives one image for every scale.
FLASH_ATTN word 13 always names the copy of its scale (§7.2), so the cached list stays valid while the mask
changes. An FA without a mask gets an all-visible MSUM (`nomask`). Summaries are forgotten on buffer free,
reset and LINEAR clear; after a partial `set_tensor` or a memset the mask is read back from the device.
`TSR_STATS` adds the mask summary counts. Test hooks: `ggml_backend_tesseract_kv_plane`, `_mask_summary`,
`_att_cfg`.

### 9.4 `sw/rt` and `sw/torch`

`tsr_rt::linear` emits one `graph` launch per IO tile, with one MUL_MAT record per N part × K part (K parts after
the first with ACC_DST). The OPL cache holds the op lists. The public API and the numerics are defined in the
header comment of `sw/rt/tsr_rt.h`. The runtime boots the image like the ggml backend (§6.9): its Basis major and
minor must be at least the host's, and it must provide MUL_MAT and JOIN.

- Token tiling. A record carries the call's T (one IO tile). The firmware cuts it into tiles of min(T_MAX, its
  scratch ring) tokens (SW-20), so the runtime does not tile. On the release image T_MAX is 4: a 32-token call is
  eight tiles inside one launch, and the weight stream is read once per tile, not once per token. The tests run
  `tsr_rt` and the PyTorch suite at T_MAX 1, 4 and 8 (`rt_sim`, `rt_sim_tmax4`, `rt_sim_tmax8`, `torch_pytest`,
  `torch_pytest_tmax4`, `torch_pytest_tmax8`); the bits do not depend on T_MAX.
- Scaled result. `try_linear_scale` runs MUL_MAT_SCALE (0x1C) when the image has the kind and
  `CAPS.MVM_LOCAL_SCALE` and the weight has one K part. It returns false, with nothing transferred, otherwise; the
  caller then runs `linear` and multiplies on the CPU. The release image has no such capability.
- Graph API. `tsr_rt` also runs a program of several ops as op lists of the full-mode kinds (SW-98). `graph_create`
  takes a straight-line program over float32 `[T, n]` values (MUL_MAT with an addend, ADD, MUL, SCALE, RMS_NORM, GLU,
  UNARY, ROPE, attention, CPY), and `graph_run` runs T rows through it. The planner works per T and caches the plan
  (16 per graph; SW-100):
  - Placement. Inputs, positions, KV cell indices and mask summaries sit at the bottom of the IO region of
    channel 0, where no record writes. Every other value is placed above them by liveness, in a graph with KV slots
    the out values first, as one block (SW-108). Constants (norm weights, bias rows, the RoPE angle table,
    `const_upload`) are in AUX. An attention op without a KV slot has its
    own K and V planes, zero-filled at `graph_create`, at the top of the WEIGHT heap. An attention op with a KV slot
    reads and writes a KV object (SW-103).
  - Records. Each op is encoded by `sw/ggml-tesseract/tsr-kinds.{h,cpp}` and added to the `tsr_opl_builder` of the
    ggml backend (§9.3: hazards, JOINs, preload table and the deferred `MUL_MAT_BEGIN` / `MUL_MAT_END`, SW-92). An
    attention op is two SET_ROWS_KV records and one FLASH_ATTN. A list that reaches 4096 records (SW-29) is cut and
    the next list started, and the lists are launched in order.
  - Oracle. `graph_run_ref` runs the same lists on the host with `tsr::ref::opl_exec` (`sw/ctrl/ref/opl_ref`) on an
    image of the constants and weights read back from the device (SW-99).
  - Limits. A run whose T is above `kv_size` or above 680 with an attention op that has no KV slot, whose values do
    not fit the IO region, or whose mask has a value other than 0 and -inf throws an error whose text contains "does not fit". A
    full KV heap at `graph_create` gives the same text, and a program the device refuses is an error there too
    (SW-101). A graph whose attention ops all have a slot is run in chunks of rows instead of being refused for T
    above 680 (SW-103).
  - KV objects and cached attention. `kv_create` makes the K and V planes of a cache, which outlive graphs and runs.
    A graph binds one object to each KV slot at every run (`graph_state`: the handles and `pos0`), and row t of the run
    is cell `pos0 + t` (SW-103).
- Shared record code. `tsr-rec.{h,cpp}` (the record, its preload entries, ranges, dependencies and JOINs) and
  `tsr-kinds.{h,cpp}` (one encoder per kind over handles, row counts and strides) are in `tsr_lower` and use no ggml
  (SW-102).
- PyTorch. `sw/torch` has two modes (SW-98). In matmul mode it partitions the aten inference graph of a
  `torch.compile`d model and sends each weight matmul (`mm`, `addmm`, `linear`, `matmul`, `mv` with one weight
  operand) to `tsr_rt` as one launch. Bias, scale factors that do not qualify for MUL_MAT_SCALE, activations,
  norms, attention and embeddings run on the CPU. A bounded FX path takes a bias-free FP32 right-weight `mm`,
  `matmul` or `linear` followed by a sole positive power-of-two scalar multiply in [1, 2^127] as MUL_MAT_SCALE when
  the image allows; FP16 and BF16 casts stay on the ordinary path. Weights that arrive as ggml blocks (Q8_0, Q4_K)
  go through `QuantLinear` (SW-81). In full mode, the default, it forms regions of the graph that lower to the
  kinds above, and each runs as one launch through the graph API; what no pattern covers stays on the CPU and cuts
  the region. The option `attention` (`device`, the default, or `cpu`) says where attention runs: on the device it
  has the q8_0 numerics of the llama.cpp path, and with `cpu` it runs in float32 on the CPU and ends the regions.
  With a Hugging Face static KV cache the attention of a generation step is a cached attention: the device keeps a
  q8_0 shadow of the host cache across calls (SW-104 to SW-107). [torch-backend.md](../torch-backend.md) §3.5, §3.7,
  §3.10, §4 and §8 describe the regions.
- Checks. `rt_*` (device against an independent model, bit for bit), `rt_graph_*` and `ggml_tesseract_kinds*` (the
  graph API and the encoders against the per-kind references and the host executor, bit for bit),
  `torch_pytest*` (the extension against the numpy spec model; compiled models against eager with
  `reference_linears()`; full mode against the reference executor with `TSR_TORCH_VERIFY`, and against eager
  statistically), and `sw/torch/tools/hf_check.py` (logits of the device against the reference model, the llama.cpp
  path's oracle; `--full-mode` for a region forward, `--attention cpu` with attention on the CPU, and `--save-logits`
  with `--expect` for the bit-identical check between device kinds), and `sw/torch/tools/fuzz_full.py` (a differential
  fuzzer of full mode against eager and matmul mode, with the judge classes of torch-backend.md §6). `hf_check.py
  --generate` checks `generate` with a static cache: one region call for the prefill, one region call and one launch per
  decode step, every call verified with the cache checks, a second generation without upload or plan miss, and the
  logits against the stateless forward (NMSE at most 1e-10) and against eager.

### 9.5 Tools

| Tool | Function |
|---|---|
| `tsr-selftest` | identity (Tesseract Core capability, CSRs, `CTL_ID`, `RV_FREQ`, `Q_DEPTH`, adapter); the image's and the host's versions and kinds (§6.9; `--version`); host memory tests; load + VERIFY + HELLO + image id + PING round-trip time and pipelined launch rate (EX §4.11); the `selftest` kernel tests with in-process sim shadow; `--traces DIR` replays through `replay` or full launches; `--debug` DMI halt/resume/step smoke (DB's checks); log drain |
| `tsr-trace-gen` | `ops` traces: `--ops m2|m3|vu|at|ctrl`, errors, concurrency, fixed seeds |
| `tsr-trace-replay` | replay on the simulator (full or tile-only), `--schedules N` determinism mode; `--device KIND` replays through a transport |
| `tsr-trace-conv` | converts `traces/model` into `traces/model-v1conv` (§5.6) |
| `tsr-elf` | image id, kernel table, kind table (`kinds`: one line per kind and revision, the signature), `.note.tsr` (`note`: `cap_min` and `basis_version` as versions), sizes, `.tsr_logfmt` dump, `--version` |
| `tsr-log` | decode raw log words (DB §6.1 header) with an ELF |
| `klcheck`, `numcheck` | settings: FA on (SW-22, §10.4; `--fa` records `on`); KV type q8_0/q8_0; `offload_kqv` = false in matmul mode and true in full mode; `LLAMA_ATTN_ROT_DISABLE=1` in every phase (recorded in the `.klc` header and the numcheck run metadata). numcheck's per-node observation (`cb_eval`) makes the scheduler compute one node per `graph_compute`, which is one launch per node, so numcheck needs no device mode (SW-27). klcheck runs the SWA layers' KV cache as the ring llama-cli and llama-server use (`--swa-full off`, the default; recorded in the `.klc` header, 0 = full-size), so long Gemma 4 prompts wrap it. The `embd` and floor inputs of klcheck and numcheck carry the token-row scale the graph gives token rows only (sqrt(n_embd) for Gemma 3, 3n and 4, `inp_scale_rows`). `klcheck -v` marks each `llama_decode` (the graph tests' launch count per decode). A device run records the Tesseract Core capability, the Tesseract Basis version and the kind table signature (`.klc` header, 0 = not recorded; `report.json` `versions`); numcheck's device run records them with every kind's revision (`meta.json` and `report.json` `versions`) |
| `tsr_bw` | separate DRAM bandwidth kernel |
| `tsr-mtp`, `tsr-dbg`, `tsr-prof`, `tsr-top` | multi-token prediction loop (§7.11); debug client (DB §9); trace writer and PERF summary (DB §8; [prof-dbg.md](../prof-dbg.md)); live monitor (SW-87) |

### 9.6 Toolchain installation without sudo (SW-7)

The build host needs no root. The tools live in user space, with versions pinned in `docs/design/toolchain.lock`
and installed by `sw/ctrl/tools/install-toolchain.sh`, which verifies every pin and writes the observed facts to
`installed.lock`. CMake finds the tools through `TSR_RISCV_PREFIX`, `TSR_SPIKE` and `PATH`.

| Tool | Plan |
|---|---|
| RISC-V GCC + GDB | xPack GNU RISC-V Embedded GCC `riscv-none-elf-gcc`, the pinned release tarball checked against its sha256 and unpacked under the install prefix. It includes `riscv-none-elf-gdb`, which serves for GDB over DMI (D18). The multilib rv32imc/ilp32 matches `-march=rv32imc_zicsr_zifencei -mabi=ilp32` |
| Clang (optional) | conda-forge `clang` and `lld` in a separate conda environment; uses the xPack `libgcc.a` |
| dtc | built from source (`make NO_PYTHON=1 NO_YAML=1`); Spike calls it at run time |
| Spike | `riscv-isa-sim` at a pinned commit; the build needs no Boost for the features used |
| riscv-tests, riscv-arch-test | pinned clones built by the harness (`sw/sim/rvtests.cmake`) with XLEN 32 |

---

## 10. Verification

The C simulator in `sw/sim` is the bit-exact oracle. RTL blocks, firmware kinds and the host stack are checked
against it. Every output bit that a change moves needs a reason, and a firmware change that moves a kind's output
bits is a kind numerics revision (§6.9, `fw_kind_revs`). Checks run in this order: unit semantics against the C
references, firmware against the host references, the whole stack against ggml on the CPU (NMSE and KL), then the
same image on every transport.

### 10.1 Oracle chain for this area

| Object | Oracle | Check |
|---|---|---|
| `tsr_ref_math.c` | (a) an independent numpy bit model in `sw/sim/tests/ref_math_np.py`, written from the VU document; (b) double-precision libm for accuracy | (a) bit-exact over all 2^32 inputs per unary function (opt-in `slow`; default: 2^24 strided + specials); (b) max ulp error at most VU's bound, reported; (c) RTL: VU blocks against the C function, exhaustively on a Verilator C++ bench (opt-in), 10^6 random + specials by default |
| `tsr_m_gelu16` | the pinned ggml CPU table `ggml_table_gelu_f16` (built by `ggml_gelu_f32` with libm `tanhf`) | all 65,536 fp16 inputs enumerated; mismatches reported; target (VU §6.5): below 1 % of the entries, no sign-of-zero mismatch, more than 1 fp16 ulp only where GELU16 is correctly rounded and the table entry is not (the residual is the table's own f32 error, which the VU does not reproduce) |
| VU and AT references in `tsr_ref_vu.c` and `tsr_ref_at.c` | numpy spec models (numcheck B1b, [spec](../spec.md) §17) | bit-exact on generated vectors; directed RED cases where a subtree sums to -0 (for example 0x80C00000 + 0x00800000) at m = 8k + r (VU §6.2) |
| `tsr_rv` | Spike | on the test bus profile (§4.2: RAM at 0x8000_0000, HTIF): riscv-tests rv32ui/um/uc/mi `-p` and riscv-arch-test RV32IMC/Zicsr signatures; random programs (in-house Python generator, placed at 0x8000_0000 on both) compared retire by retire with `spike --log-commits`; `test_ref_fp.c` built for RV32 and run on both |
| Queue model | EX §7–§8 and CC §7–§9 | directed tests through `tsr_sim_push`; invariants I1–I3 asserted inside the model on every run |
| Race detector | none | positive and negative cases; mutated executors (a dropped WAR dep, a dropped ring release) must be reported |
| Firmware kernels | `sw/ctrl/ref` C++ references; the host build | RV build on sim bit-exact with the reference and with the host build; 8 schedules; race `fatal` |
| Backend and executor | ggml CPU | `test-backend-ops` NMSE per supported op (sim); klcheck KL (sim, then card) |
| Cross-transport | sim | identical logits and DRAM outputs on `mock`, `vkernel`, `xrt` for the same image and inputs |
| Launch traces | fresh-boot replay | every `TSR_TRACE` capture in ctest replays bit-exact on a freshly booted simulator (catches DTCM state leaks, SW-4) |

### 10.2 ctest plan

`ctest -N` lists the tests; the groups below say what each one pins. Every RISC-V test runs the fixed and 7
random schedules with the race detector fatal (§4.7) and compares outputs bit for bit with the reference of
the kind.

| Group | Tests and what they check |
|---|---|
| References | `ref_*` (layouts, fp helpers, ggml fp16, QACT and dequant against ggml, dot products, ctypes); `ref_math_<fn>` including `ref_math_gelu16` (the 65,536 fp16 inputs against the pinned table); `ref_vu`, `ref_at` |
| RISC-V model | `rv_isa`, `rv_arch`, `rv_lockstep`, `rv_random` (riscv-tests and arch-test signatures on `tsr_rv` and, when Spike is installed, on Spike; commit logs compared retire by retire) |
| Simulator models | `sim_basic` (EX §15 item 2 on the simulator), `sim_mvm`, `sim_queue`, `sim_race`, `sim_sched_determinism`, `sim_vu`, `sim_at`, `sim_dm`, `sim_dbg`, `sim_trace`, `sim_transport`, `sim_w1b_e2e` (all models together on the test firmware: 8 schedules, launch capture with fresh-boot replays, a GDB-style DMI session that leaves the results unchanged) |
| Runtime | `fw_runtime` (R1–R10: boot, HELLO id, PING, BAD_DESC, argument block, 8 outstanding launches, back-pressure with a full LCQ, cancel and stop watermarks, TRAP record, panic as a TRAP with `mcause` 24, log drop and BLOCK, QCLEAR after an RV reset), `fw_runtime_stale` (a mutant image gives exactly one `SPM_STALE`) |
| Image and versions | `fw_elf*` (`tsr-elf`, `link.ld`, image id, test images, the note's versions, the kind table and its mutations, HELLO r4 and r6), `fw_kind_revs` (§6.9: every kind's output digest on a fixed corpus against `sw/ctrl/tests/kind_revs.txt` at its revision; the image declares exactly the kinds with a revision; each launch takes its fast or general path), `ggml_tesseract_versions_*`, `rt_sim_basis_old`, `rt_sim_no_mulmat` |
| Executor and headers | `fw_hdr_*` (builders, tickets, `group`, `spm_ring` against the reference algorithm), `fw_exec_*` (the op list format and the executor; streamed lists' trace digests pinned; PERF PUSH_STALL = 0), `fw_m6_e2e` (the production image through the loader with VERIFY, HELLO, PING, a two-layer MUL_MAT list, `selftest` ids 1–10, `replay` of trace samples; every captured launch replayed on fresh simulators), `fw_m6_perf`, `fw_selftest_sim`, `fw_replay_sim` |
| Kernels | `fw_kernels_host` (ASan/UBSan; fast against general path push for push on twin simulators), `fw_kernels_rv`, `_rv_v1conv`, `_rv_shapes` (`slow`), mutant images that must be caught (`_mutant_race`, `_mutant_v1`); the full-mode kinds: `fw_kernels_elem_*`, `fw_kernels_normrope_*` (planner invariants, handler lists against `elem_ref`, refusals, `_perf`, `_ggml` in LLAMA builds), `fw_kvfa_*` (the shared chunk planner, GENERAL tiles, the MSUM n_kv and preload-extent refusals, NMSE at most 1e-9 and row-softmax KL at most 1e-12 against ggml-cpu), `fw_opl_m7`, `fw_plan_cxx17`, `fw_exec_perf_m7` (the 350-cycle gate, §7.8), MoE `fw_kernels_moe_host`, Gated DeltaNet `fw_gdn_rv`, `_errors`, `_composed`, `fw_gdn_host` (the plans, the push sequence of the token block pipeline, random records under ASan + UBSan), `fw_gdn_ggml` (§7.10) |
| Whole layers | `fw_m7_layer_qwen05b`, `fw_m7_layer_gemma12b` (one decoder layer per OPL list: every record's output and both KV planes bit-exact against the per-kind references composed in op order, no write outside them), `fw_m7_layer_ggml` (against ggml-cpu), `fw_m7_layer_perf` (§7.8) |
| Backend and runtime on the transports | `ggml_tesseract_e2e*` (among them the cached plan of a raw 1-D weight, SW-128), `ggml_tesseract_scalar_nmse`, `ggml_tesseract_backend_ops` (`_bigt` is `slow`) and `ggml_tesseract_backend_ops_<op>` (test-backend-ops on `sim` per full-mode op filter: every supported case passes, a minimum number is supported, the unsupported cases are counted), `rt_sim*`, `rt_mock*`, `rt_vkernel_k4t1` (opt-in), `torch_pytest*` (`TSR_WITH_TORCH`), `transport_*`, `ggml_tesseract_units` (OPL builder, fusion, supports_op against independently built words), `ggml_tesseract_opl_launch*` |
| Whole graphs from PyTorch (SW-98 to SW-108) | `rt_graph_sim`, `_sim_tmax4`, `_sim_tmax8`, `_mock` (`test-tsr-rt-graph`: `graph_run` against `graph_run_ref`, against the per-kind references called with argument words written in the test and against `linear_ref`, bit for bit; each op alone at T of 1 to 17, N and K parts, Q8_0 and Q4_K, strided arguments, the mask forms, a Qwen2.5-0.5B layer and three layers as one program, the OPL and plan caches, the limits and their error texts, malformed and refused programs, freeing, two threads, negative controls; cached attention: KV objects against an independent quantizer, slots, sequences over several objects, runs in chunks, `graph_info` with slots, refusals of handles, cells and masks; the transfers of a run: one read for the out block, one read per chunk, the writes of a run that hits its plan, a graph with positions and no attention, the plan when the out block does not fit, a graph without slots), `ggml_tesseract_kinds`, `_tmax4`, `_tmax8` (`test-tsr-kinds`: every encoder of `tsr-kinds` through the builder on the transport against the host executor and the per-kind references, a Qwen2.5-0.5B layer as one list, negative controls, the refusals of a kind the image lacks), `test_encoders_agree` in `ggml_tesseract_units` (the argument words of the ggml lowerers against those of the encoders, for ADD, MUL, SCALE, RMS_NORM, GLU, UNARY, ROPE in its recurrence form, CPY, SET_ROWS_KV and FLASH_ATTN), `torch_pytest*` with `test_lower.py` (the patterns, near misses, regions, programs and recipes on captured aten graphs, no device) and `test_graph.py` (full mode with `TSR_TORCH_VERIFY`: every pattern, the decoder as one region and one launch, masks, dynamic lengths, changes in place, the fallbacks, the modes and the option `attention`, bf16, the layout and storage sharing of outputs, two regions in one graph, regions that read each other through CPU ops and the order of the regions, attention with one KV head and with one head, the order of a region call before in-place updates, negative controls, a program as one graph against its ops one by one, the handle lookups of a warm region call: all hits without cache calls, every change that must upload again, blocks weights, weights of one storage, inference tensors, a closed device), `test_fuzz.py` (the differential fuzzer `fuzz_full.py` on the fixed seeds and on fresh seeds of both generators, its judge on hand-made records (NaN and non-finite mismatches, unstable per output, low energy with the float64 reference, strides, sharing) and its one-ulp probe), `test_kvcache.py` (full mode with a Hugging Face `StaticCache`: a cached step against the stateless run of the whole sequence, `generate`, every transition of the device shadow against a fresh run on a copy of the host cache, the verify checks against a corrupted plane, the pool and the full heap, the refusals, chunked prefill, symbolic cache lengths, the transfers of a decode step), the cached attention parts of `test_lower.py` (the idiom, its near misses, the programs) and `test_ext.py` (KV objects and cached programs through the bindings), and the opt-in full-mode cases of `test_hf.py` (`hf_check.py --full-mode`, with device and with CPU attention, and `--generate`) |
| KV and attention | `ggml_tesseract_attn` (SET_ROWS + FLASH_ATTN with a KV buffer in llama.cpp's `build_attn` graph shape: D 64 to 512, GQA, decode and prefill, causal, SWA, wrapped ring, holes; per run the device cache equals the history plus `quantize_row_q8_0_ref` of the new rows, the output equals `tsr_ref_fa` on the device's own cache, NMSE against the CPU at most 5e-4 (1e-6 for ±0 and -inf masks); a second FLASH_ATTN on the same plane with the K indices overwritten, as in layers that share KV, equal to `tsr_ref_fa` bit for bit, SW-89), `_tmax8`, `_split1` (every record its own list); `ggml_tesseract_kvbuf` (identification, placement, conversion against independent `tsr_kv_pack_row` images, MSUMs and copies, rule-5 and rule-6 promotion at a small PCAP); `ggml_tesseract_kvstate` (llama.cpp's state API: device to device logits bit-identical, the device's state file read by a CPU context byte for byte) |
| Split MUL_MAT (SW-92 to SW-94) | `ggml_tesseract_units` (the builder: BEGIN, MUL_MAT and END of independent products, the lazy END, no BEGIN when the next record reads or writes y, the explicit predecessor, eight open at most, the reserve at a full list with plain and with deferred records, a random property check against the eager hazards), `ggml_tesseract_opl_launch*` (section I: random chains of MUL_MATs and CPYs on the device, built as MUL_MAT records and as BEGIN and END, equal to the spec model in every slot), `ggml_tesseract_defer_*` (klcheck on the dense, Gemma 4, Qwen3.5 and MoE tiny models with and without `TSR_MM_DEFER`, also with T_MAX 8 and with the lists cut after 7 records: bit-identical logits, the default run launches BEGIN and END records in equal numbers per list) |
| Soft cap per row block (SW-97) | `ggml_tesseract_headcap` (`test-tsr-headcap` on the simulator at T_MAX 4: the head with the cap in 2 and 4 row blocks (N = 131072 and 262144) at T = 1, 2, 3, 4 and 8 (above T_MAX a block needs two T-tiles and nothing is deferred), with separate buffers, with the chain in place on y (ggml's graph allocator), with x sharing bytes with the first chain node (the cap stays whole) and without a cap (plain blocks); the logits byte for byte between the default lowering, `TSR_MM_DEFER=0`, `TSR_HEAD_SPLIT=0` and lists cut after 5 records, the NMSE against the CPU backend, the cached-plan rerun, the record kinds in order and the slice arguments (`check_headcap.py` on `TSR_DEBUG=2`), the node of each record in the profile dump and the `TSR_DUMP_RE` dumps), `ggml_tesseract_headcap_fault1`, `_fault2` (`TSR_TEST_CAP_FAULT`: a slice one line off, a slice 16 elements short; the comparison must fail), `ggml_tesseract_units` (the fusion pass: `cap_*` with and without the kind, a TANH with a second user, a node between the head and the chain that blocks the hoist) |
| Graph order (SW-96, PV §8.3) | `ggml_tesseract_pivot` (the core: the model's arithmetic, the validator, hand-built graphs, random DAGs with the valid, never-slower, deterministic and fixed-point properties), `ggml_tesseract_pivot_graph` (the adapter on Gemma 4 and Qwen3.8 layer shapes: units and costs, the groups of the builder inside one unit, the order constraints, the node validator's refusals, the same permutation for 1, 2, 8 and 64 tokens, the structure key and the memo, a conflict that stops the process), `ggml_tesseract_pivot_*` (the dense, Gemma 4 MoE, Qwen3.5 and Qwen3 MoE tiny models with and without `TSR_PIVOT=0`: bit-identical logits for the prompt, decode tokens and verification windows, the same records but for BEGIN and END, one search per structure) |
| Whole graphs | `ggml_tesseract_graph_qwen_tiny*`, `_gemma_tiny`, `_gemma_tiny_shared*` (the last two layers share the KV of the first two, as in Gemma 4 E4B; one run cuts the op lists in prefill), `_qwen05b` (label `model`), `_qwen35_tiny*`, `_qwen3moe_tiny*`, `ggml_tesseract_mtp_*`, `ggml_tesseract_dflash_dev_*`, `ggml_tesseract_verify_*`, `ggml_tesseract_gdn_logits_*`, `ggml_tesseract_head_blocks`: exactly one Tesseract split per decode graph (`GGML_SCHED_DEBUG=2`), one launch per decode token and per prefill ubatch, the embd identity, and klcheck's criterion against the CPU on synthetic tiny models (SW-21; `klcheck run --phase m7 -v` on `sim`, `tiny.cmake`, `m7_tests.py`); the MTP tests check every accepted length and rollback bit-identical to plain decoding (§7.11); the DFlash tests the drafter's mode and its drafts against host copies |
| Qwen4 on the CPU | `ggml_tesseract_cpu_qwen4_tiny`, `_tiny_wide`, `_tiny_q4km` (`m7_tests.py cpu-ubatch` on the tiny `qwen4exp` models: klcheck generates in ubatches of 16 and replays the tokens in ubatches of 16 and of 512; no non-finite logit, the two replays agree in top-1 at every position, bit for bit on the Q8_0 models and within a top-1 of 95 % and a mean KL of 2e-2 on the Q4_K_M model, whose BF16 products depend on the batch size; the generating run agrees in 95 %), `ggml_tesseract_gen_qwen4_tiny` (the four Qwen4 files regenerate byte for byte, and each file keeps the properties that decide a device path: 4 streams of low rank 256 with a down_inject of 260 rows, a PLE history of 9, 32 experts with 8 used, G = 8, the IMROPE sections, pools of 4 cells with a budget of 16 or 256 cells, and n_embd, expert width and shared width all different), `ggml_tesseract_iq4nl_encoder` (the generator's IQ4_NL encoder equals ggml's `quantize_row_iq4_nl_ref` byte for byte, and in scale and values on an all-zero block, whose nibbles ggml leaves stale), `tools_load_qwen4_tiny_mtp` (the multi-token prediction sidecar and the trunk file load), `tools_idxdump_qwen4_tiny` (`tsr-idxdump` and its report: the mask of the graph agrees with the pools mapped to KV cells, the selection is active and touches fewer groups than are visible, the observation changes no token) |
| Qwen4 kinds and indexer on the device (SW-122 to SW-126) | `ggml_tesseract_qwen4_kind_hc_mix_tiny`, `_hc_post_`, `_hc_both_` (the tokens of the full-kind run replayed with `TSR_KINDS=all,-HC_MIX` and so on: bit-identical logits), `_ple_gate_` (a mean KL of at most 1e-4 against the full-kind run and a top-1 of at least 0.97), `_qsa_`, `_qsa_wide_`, `_qsa_tmax4_`, `_qsa_wide_tmax4_` (the indexer on the CPU against the device: bit-identical for the narrow model, a mean KL of at most 5e-4 and at least 0.85 of the rows bit-identical for the wide one (four prompts, so that its selection is active), whose 64 kept pools can differ at a near tie; the run with the kinds has QSA_SCORE records and the other none), `_qsa_2pool_`, `_qsa_2pool_tmax4_` (the eight-layer model with two k-pool layers: a mean KL of at most 5e-2, because a pool at a near tie in an early row moves the recurrent states and the KV of the layers behind it), `ggml_tesseract_qwen4_indexer_state`, `_state_tmax4` (`test-tsr-qwen4-indexer`: a state saved on the device and loaded into another device context, the same bytes back and the next tokens bit for bit, the state of one sequence, a sequence removed and decoded again), `_ctx_4096`, `_ctx_32768`, `_ctx_131072` (the probe and the reserve plan on the device: "fused top-k mask enabled", the cache on the device, a decode), `_np2`, `_np5`, `_np5_tmax1` (two and five sequences at T_MAX 4, 8 and 1), `_np2_hostsel`, `_np5_hostsel` (the same runs against the run with `TSR_KINDS=all,-QSA_SCORE,-QSA_SELECT`: the CPU's selection of the general rows on the device's inputs gives the device's logits bit for bit), `_chunk64`, `_chunk8_tmax4`, `_ub2048` (a ubatch of more tokens than a QSA_SCORE record takes: the stores in several records, against the cache on the host), `_no_qsa` (`TSR_KINDS=all,-QSA_SCORE`: the cache on the host, no abort), `_rot_default` (llama.cpp's attention rotation on: the cache on the host, no abort), `ggml_tesseract_qwen4_2pool_sched`, `_sched_tmax1`, `_pivot` (the eight-layer model with two k-pool layers: a random schedule of the simulator and `TSR_PIVOT=0` give the default's logits bit for bit), `ggml_tesseract_pivot_qwen4`, `_qwen4two` (Tesseract Pivot on and off: bit-identical logits, QSA_SCORE in front of QSA_SELECT, and a matrix product that streams under QSA_SELECT has its BEGIN behind the score), `ggml_tesseract_units` (`test_qwen4_qsa_group`: the full and the pool-only group of the indexer on a synthetic `build_qsa_sel` graph, the words of both records and of the raw-key CPY, every member folded into the head, the IMROPE positions of the new pools, `supports_op` of each node with and without the kinds, above T_MAX and at a context of 2^21 cells, the F16 `FILL`), `ggml_tesseract_pivot_graph` (a sparse-attention layer in llama.cpp's node order: the score is an attention unit and the selection a BLOCK unit, the projections in front of them, and after the pass the score leads the first projection and the selection stands under its stream; the hyper-connection mixer streams both matrices), `ggml_tesseract_pivot` (the lead of the core: the move, its refusals, the pin, the fixed point), and in `ggml_tesseract_units` the ranges of QSA_SELECT and QSA_SCORE and the FLASH_ATTN that depends on the selection and the pool-only group of 4,500 tokens in three records, `fw_qsa_rv_*` (a descriptor entry of the header only with `FLAG_POOL_ONLY`) |
| Qwen4 on the device, host groundwork (SW-117 to SW-121) | `ggml_tesseract_graph_qwen4_tiny`, `_tiny_wide`, `_tiny_q4km` (`m7_tests.py graph --no-floor` on the tiny `qwen4exp` models in full mode: a decode token is one launch and one device split, a prefill ubatch several; the `_tmax4` variants run T_MAX 4 with ubatches of 4; the 1-ulp floors are left out because an embedding row gives the PLE n-gram hash another input than the token, and the bound is the absolute mean KL against the CPU and a top-1 floor), `ggml_tesseract_qwen4_repeat` (`test-tsr-qwen4`: `REPEAT` of `[n, 1, T]` bit for bit against the CPU, a raw `[n, 4]` gamma read back as written and its `RMS_NORM` × gamma), `ggml_tesseract_qwen4_ple`, `_ple_tmax4` (the PLE convolution of one and two sequences with F32 and BF16 taps over steps of 1 to 7 tokens, the history carried, NMSE against the CPU at most 1e-10 for F32 and 3e-4 for BF16; the result lies over the window, so every step runs through the device scratch), `ggml_tesseract_qwen4_conv` (the Gated DeltaNet conv group with d_conv 4, 9 and 10), `ggml_tesseract_qwen4_ple_hop_tiny` (the tiny model with `TSR_PLE_CONV_HOP=1`: bit-identical logits, the log shows the scratch), `ggml_tesseract_qwen4_placement` (the gammas raw, the PLE taps as tap rows, the BF16 matrices and the F32 routers converted to Q8_0), `ggml_tesseract_units` (`test_qwen4_host`: the `REPEAT` records, `n_kv_max`, every node of the PLE chain accepted by its own sources and refused for another dilation or history, the group in `tsr_build_fusion`, the direct and the scratch form of the record, the foreign node between the `IM2COL` and the group's last node, `REPEAT` of a strided source; d_conv 9 and 10 at the conv probe, the state `CPY` and the replay window), `ggml_tesseract_attn` (the QSA mask with about a hundred runs per row and `n_kv_max` against the CPU and `tsr_ref_fa`, and the `RESHAPE` view of an F16 mask accepted, any other view refused), `ggml_tesseract_pivot_graph` (the PLE group is one unit with its state `CPY` in front), `fw_gdn_*` (SSM_CONV with d_conv 9 and 10 on the firmware, the plan's range and its bound on T) |
| Qwen4 decode lowering (SW-130, SW-131, PV-22, PV-23) | `ggml_tesseract_qwen4_qkvz`, `_qkvz_whole`, `_qkvz_small` (`test-tsr-qwen4 qkvz`: a merged qkvz weight of Q8_0 and Q4_K stored in two blocks (the log shows the blocks; `TSR_QKVZ_SPLIT=0` stores it whole, and so does the default for a z block below the size limit), written whole, in shuffled pieces that cut rows and updated in part, is read back as written: whole, inside each block, across the block boundary, at row and at byte offsets), `ggml_tesseract_qwen4_qkvz_split0_*`, `_qkvz_split2_*`, `_pivot_gate0_*` (the tiny Q8_0 and Q4_K_M models with `TSR_QKVZ_SPLIT=0`, `TSR_QKVZ_SPLIT=2` and `TSR_PIVOT_GATE=0`: bit-identical logits against the default, launch for launch; the default's log shows the two blocks, the run with 2 defers the qkv block only), `ggml_tesseract_pivot_graph`, `_pivot_graph_gate0` (the gate rules only for a merged beta / alpha product), `fw_gdn_*` (SSM_CONV in the pair order with the dependencies of its taps) |
| Qwen4 prefill on the device (SW-127) | `ggml_tesseract_units` (`test_qwen4_hc_groups`: the mixer and the combine of 2, 5 and 8 tokens, with and without the crop of the last layer, the words of the records against the framework-free encoders, the area handles, the members accepted by their producers and refused without either kind, no area; `test_ew_joined_rows`: the beta and z views of a Gated DeltaNet layer), `ggml_tesseract_graph_qwen4_tiny` and its variants (`--max-prefill-splits`: a prefill graph has one Tesseract split and one more for each sparse-attention layer above T_MAX tokens; one at T_MAX 4 with ubatches of 4), `ggml_tesseract_qwen4_kind_hc_both_tmax4_tiny`, `_tmax8_tiny` (the default run against `TSR_KINDS=all,-HC_MIX,-HC_POST`, with the tiles of a prefill ubatch of 16 tokens), `ggml_tesseract_qwen4_hc_grow_tmax1_tiny`, `_tmax4_tiny` (`TSR_TEST_HC_STEP_KIB=1`: the area is replaced twice by a larger one, the sizes and the placement epochs rise, the last area holds two lines per token of the 32-token ubatch, and the logits equal the default's bit for bit); `tsr_graph_hc_bytes` (the area's size: none at one token, two lines per token of the largest mixer or combine, the mixer's and the combine's own splits) is in `ggml_tesseract_units` |
| Tools and traces | `tools_klcheck_*`, `tools_numcheck_*` (FA on, q8_0 KV, rotation off), `tools_selftest_mock*`, `tools_trace_gen_replay`, `tools_trace_replay_device`, `tools_log_selftest`, `tools_klcheck_identity_qwen05b` (label `model`: generate on `sim`, replay the tokens on `sim` and `mock`, `compare --expect-identical`), `trace_v2_roundtrip`, `trace_conv_model` |
| Transport | `transport_protocol` (EX §15 item 2, one binary for every kind: cold and warm boot, image-id mismatch, VERIFY with an injected TCM fault on vkernel, 0–7 args, credit rule, forced `LQ_OVERFLOW` and `RING_RD_BAD`, events while waiting, the debug-aware timeout, TRAP decoding against `addr2line`, the log paths; it runs on `sim` and `mock`, `vkernel` only with `TSR_VKERNEL_SERVER` or `TSR_VKERNEL_SOCKET` set), `transport_kdev` (protocol on mock: timeouts, stale core at open, adapter faults), `transport_xrt_noop` (`TSR_WITH_XRT`) |

### 10.3 tb (pytest) plan

The RTL areas own the RTL benches. The layout of the benches:

| Group | Benches |
|---|---|
| Core and platform | `tb/core` (issue-port tile-only replays of `push.bin`, MVM concurrency under queues); `tb/fastreplay` (C++ tile-only replay, then the full-system bench with Ibex and RVFI lockstep); `tb/platform` (`ap_ctrl_none` adapter; regmap, errors, misaligned access and reset directed tests); `tb/platform/vkernel` (two clocks); `tb/run_all.sh` |
| Units | `tb/dma`, `tb/fp`, `tb/mvm`, `tb/mvmback`, `tb/mvmfront`, `tb/qact`, `tb/spm`, `tb/tech` (unit ports; `tb/spm` and `tb/dma` extended by EX and AT for round robin and banking) |
| Control core, VU, AT, debug | `tb/ctrl` (issue path, two clocks), `tb/vu`, `tb/at`, `tb/rv` (riscv-tests from ITCM, signatures against Spike), `tb/dbg` |

### 10.4 Pass criteria

Common baseline settings (SW-22): `-fa on`, `-ctk q8_0 -ctv q8_0`, `LLAMA_ATTN_ROT_DISABLE=1`, klcheck's other fixed
settings ([klcheck.md](../klcheck.md), Settings fixed in every phase). `offload_kqv` is false in matmul mode
(attention on the CPU) and true in full mode. The CPU reference and floor runs use the same KV type, FA and
rotation settings.

Matmul-mode criteria (the spec criterion; MVMs are issued by RISC-V kernels; `offload_kqv` = false, so attention runs on the
CPU and the device AT ops are verified by the selftest, `traces/at` and `ggml_tesseract_attn`, AT §13.6):

1. `tsr-selftest --device xrt` passes every test, including VU, AT and errors, with sim shadow, plus replays of
   `traces/m3`, `traces/vu`, `traces/at`, `traces/ctrl` and `traces/model-v1conv`.
2. 0.5B Q8_0: `klcheck run --device xrt` generates; `klcheck run --device sim --tokens` replays the same tokens;
   `klcheck compare --expect-identical` must report every row bit-identical (8 prompts × 64 tokens).
3. 32B Q4_K_M: `klcheck all --device xrt` meets the KL criterion (mean KL at most 3 × floor, top-1 at least 80 %,
   [spec](../spec.md) §17).
4. GDB smoke on the card (DB): halt, register read, breakpoint in a kernel, step, resume, with the launch then
   completing correctly.
5. Recorded only: tokens per second, launches per token, launch wall time.
6. Before the card: the same 0.5B identity on `vkernel` (2 tokens) and items 2 and 3 on `sim`.

Full-mode criteria:

1. Qwen2.5-0.5B Q8_0, Qwen2.5-32B Q4_K_M and Gemma 4 12B (Q8_0 and Q4_K_M) decode with exactly one launch per
   decode token, KV cache on the device (`offload_kqv` = true). Checked with `TSR_STATS` over at least 64
   generated tokens with `GGML_SCHED_DEBUG=1` showing one Tesseract split per decode graph, and "staged chunks =
   0" for Gemma 4 12B at `-ub 512` (R6). Prefill is one launch per ubatch.
2. Logits on the card bit-identical to sim for Qwen 0.5B (8 × 64) and Gemma 4 12B (2 prompts × 16 tokens).
3. KL criterion on the card for Qwen 32B and the Gemma 4 models of item 1, including the 2K and 16K long-prompt
   runs of AT §13.6 (multiple chunks, prefill CAUSAL tiles, SLIDE, the wrapped SWA ring).
4. `test-backend-ops` on sim passes every supported op, and `ggml_tesseract_attn` passes.
5. Recorded only: DDR utilization U ([spec](../spec.md) §14) with the H/G/F/E split; the Gemma 4 12B KL with
   the CPU reference built with and without `GGML_GELU_FP16` (the residual of GELU16, VU §6.9).

Hybrid models (Gated DeltaNet, §7.10) and MoE models (§7.9) use the same full-mode criteria: one launch per decode token,
logits bit-identical between sim and card, and the KL criterion. Multi-token prediction adds `klcheck all
--verify-k K --verify-identical` (§7.11). A prefill ubatch above about 450 tokens (Qwen2.5) or 240 (Gemma 4) is
cut into several launches by the 256-line preload area, and a FLASH_ATTN of more than 680 tokens runs on the CPU
(SW-43).

---

## 11. Release configuration

| Item | Value |
|---|---|
| Tesseract Core capability | 1.0 (`VERSION` 0x0000_0100; EX §7.5) |
| Tesseract Basis | 1.10.2, Basis ABI 1 (§6.9) |
| Image | `tsr_u200_k4`: four channels, `T_MAX` 4, the dual weight stream ([rtl-mvm.md](../rtl-mvm.md) §15), VU with 8 front, 8 EXP and 4 back lanes behind two lane-pipe stages, the QACT scale pipeline (`QACT_PIPE` 1), `CAPS` 0x30121 (VU, ATT, GDN, MVM_DUAL, QACT_PIPE), core clock 200 MHz, `clk_rv` 100 MHz (CC §14) |
| Firmware kinds | the 29 kinds of §7.2 (MUL_MAT_SCALE and MUL_MAT_SOFTCAP are declared but need `CAPS` bits 13 and 14, which the image does not have; TOPK, DQROW and VMASK are not in the image) |
| Firmware size | ITCM at most 120 KiB of 128 KiB, DTCM at most 56 KiB of 64 KiB (§7.8) |
| Simulator | `TSR_SIM_CARD=k4qpipe` with `TSR_SIM_GDN=1` models the image (§4.5, §4.9) |
| Execution modes | Matmul mode and full mode ([design/README.md](README.md) §2) |

---

## 12. Interfaces with other areas

| Area | SW assumes from it | SW provides to it |
|---|---|---|
| EX (execution model) | the host CSR map (EX §5); the launch protocol (LQ / LCQ, descriptor and record formats, STATUS precedence, runtime contract R1–R10, cancel and stop watermarks, EX §4); image format, 64-bit image id, loader with VERIFY and warm restart (EX §3); `SOFT_RESET` (EX §8.5); unit ids and the opcode table (EX §7); error codes 1–8, 11–13 and the check order (EX §8.1); PERF (EX §6); the `ap_ctrl_none` adapter (EX §9); the transport API (EX §10); the DRAM map (EX §11) | the simulator models of every EX register and ring (deterministic advance); the SDK runtime; the base kernels `graph`, `replay`, `selftest`; the trace format and the trace sets; the table generator |
| VU | encodings, checks and numerics of VOP, RED, ROPE, TOPK, SOP, DQROW and GDN (VU §5–§6, §7.12), including GELU16 and GEGLU16 and the RoPE angle recurrence; AT's vector ops on the VU (VU §5.11); the `tsr_ref_math` algorithms with coefficients as bit patterns; per-op cycle model | `tsr_ref_math.c` and its exhaustive tests; VU semantics in sim; `traces/vu`; kernels and the generated `vu.hpp` builders; host-computed constants (TS, M, 1/n, eps) |
| AT | the KV plane layout and its C conversion (AT §4); KVST, ATTQK, ATTPV and the vector ops (AT §5–§6); the normative FA sequence (AT §6.6); the MSUM format (AT §7.3); the `supports_op` contract (AT §2.6); the SET_ROWS_KV and FLASH_ATTN argument layout (AT §12) | SET_ROWS_KV and FLASH_ATTN kernels; KV buffers in the backend; the MSUM producer and f32 mask copies; AT semantics in sim; `traces/at`; `ggml_tesseract_attn` |
| CC | Ibex configuration and CSR list; the RISC-V address map and control window (CC §4–§5) including `ISSUE_PIDX`; TCM sizes; vector table and boot at `RV_BOOT` + 0x80; reset sequence and SR sequencer; interrupt map; `MTIME`; `RV_FREQ`; RVFI in simulation builds; F_RV | `link.ld` and crt0 matching the map; `tsr_rv` modeling the configuration (and its test bus profile); Spike harness; riscv-tests on RTL; lockstep co-simulation bench |
| DB | debug module behind DMI at CSR 0xC00–0xDFC; halt, resume, step, triggers, `HOLD_ON_HALT`; the GDB RSP server design; tile-level debug semantics; the log record header (DB §6.1); the trap and panic contract (DB §6.3); the debug-aware wait and recovery ladder (DB §4.1, §7.3) | `tsr_transport_csr_read` and `_write`; `tsr_dm.c` and the DB simulator models; `libtsr_dbg` and `tsr-dbg`; `tsr-prof` `trw`; firmware with DWARF, `__tsr_dbg`, `__tsr_crash` and the launch hook; `riscv-none-elf-gdb` in the toolchain; the log decoder |

---

## 13. Decisions

| ID | Decision | Reason |
|---|---|---|
| SW-1 | RISC-V model: the in-house `tsr_rv` interpreter inside `sw/sim`; Spike only as test oracle, on a separate test bus profile at 0x8000_0000 | Keeps the simulator one deterministic C library with exact co-scheduling against the tile model and MMIO hooks, usable inside the llama.cpp backend. |
| SW-2 | Time model: event-driven on core cycles, `fixed` by default, `random:<seed>` for determinism tests, spin and WFI fast-forward | Untimed hides every ordering bug and cycle-by-cycle is slow on large shapes. Randomized durations expose schedule dependence cheaply, and fast-forward bounds the cost of polling joins. |
| SW-3 | Race detector policy: vector clocks; `fatal` in ctest, `off` in model runs, `report` for nightly runs | The 2–3 times cost (estimate) matters only on long model runs. Every kernel and executor path is already covered by ctest with `fatal`. |
| SW-4 | Launches are stateless: results depend only on image, args and DRAM; `SPM_STALE` check; fresh-boot trace replay | Makes every per-launch trace self-contained and replayable on any target from a fresh boot. The op list and tables are small enough to reload per launch. |
| SW-5 | Trace layout: one directory per launch; a single push-ordered `ops/push.bin` with relative tickets; images shared by id | Replay needs the global push order (a dep must not point to an unpushed ticket), and the per-unit view is a filter of it. Relative tickets make traces independent of history, and shared images avoid copies. |
| SW-6 | Trace sets: generate m2, m3 and gen with `tsr-trace-gen` and fixed seeds; convert the recorded model traces as a serial chain (`replay` SERIAL) | Generators and seeds exist, and the error expectations come from the simulator. Model traces are large and error-free and convert exactly, which gives a strong unit-equivalence check against the recorded results. |
| SW-7 | Toolchain: xPack `riscv-none-elf-gcc` (with GDB) in user space, the only supported compiler; Spike and dtc from source; Clang optional | No sudo is needed, versions are pinned and the result is reproducible. The xPack bundle includes GDB for D18, and Clang alone lacks an rv32 compiler-rt. |
| SW-8 | Firmware language rules: freestanding C++20, no heap, exceptions or RTTI, `-Os` (hot path `-O2`, SW-34), libgcc only, no libstdc++ headers; no f32 math in firmware (the host precomputes constants) | Avoids soft-float cost and any firmware-side fp rounding path (the spec fp rules stay in host-computed constants and device ops). C++ templates keep the op builders zero-cost (D6). |
| SW-9 | Image identity (EX §3.2): build-time SHA-256 over the `PT_LOAD` segments, first 8 bytes as a little-endian `uint64`, stored in an 8-byte `.tsr_id`, echoed in HELLO r2 and r3 | Hashing on Ibex would take tens of milliseconds. 64 bits tell builds apart, and the load CRC and VERIFY prove the transfer. Excluding the not-loaded log strings keeps the id stable across log-text edits. |
| SW-10 | Host to RISC-V protocol: EX's LQ / LCQ protocol (EX-1 to EX-5) with the runtime contract R1–R10; up to `LQ_DEPTH` launches outstanding | EX owns the launch protocol. The queue lets the host pipeline launches with posted writes only, and one channel carries launches, answers, HELLO, TRAP and events. |
| SW-11 | Logging: binary records (format-string address plus args) with DB's header (DB §6.1) through EX's log ring; whole-record drop with a counter; runtime filter `LOG_CFG.LEVEL` | No TCM is spent on strings, and the ring is readable even when queues are wedged, unlike a DRAM ring that needs a working DMA. Whole-record drop keeps the stream parseable. |
| SW-12 | Graph execution model: the host builds a pre-resolved ggml-level op list (OPL), computes the dependencies and caches it per graph; firmware kernels per kind | Static tile programs cannot express per-token KV write rows without register-relative addressing (not in the ISA, D14). Parsing ggml views and hazards in firmware would cost TCM and RISC-V cycles. |
| SW-13 | Data placement in full mode: tensors stay in DRAM between ops; per-op SPM scratch from a ring with release tickets; fusion of bias and residual through MVM ACC and of RMS_NORM × weight | DRAM round trips cost about 2 % of a large-model token (estimate) and are simple to make race-free. Fusion through ACC is bit-identical (one commutative f32 add) and removes the most common round trips. |
| SW-14 | Matmul mode: the same `graph` executor with MUL_MAT-only op lists, one launch per split (adopted by EX as EX-29) | One mechanism for both modes, so full mode only adds kinds and supports_op entries. The splits depend only on the MUL_MAT rules of `supports_op`. |
| SW-15 | Index inputs: preload all RISC-V-read graph inputs at launch start with one join: KV write indices, row ids, positions and each KQ mask's MSUM | A join per SET_ROWS or FLASH_ATTN would stall run-ahead behind every queued DMA op, two or three times per layer per token. One join at the start costs one DMA latency. |
| SW-16 | KV rotation: `LLAMA_ATTN_ROT_DISABLE=1` in device runs and in every baseline | The rotation matrix is an F32 tensor beside the KV cache that MVM cannot use, and leaving the rotation on the CPU breaks one launch per token. |
| SW-17 | KV buffers (details: SW-47): recognize llama.cpp KV buffers by tensor names at first access; AT layout in a KV heap; converting get and set accessors; context shift unsupported in full mode | llama.cpp allocates the KV cache through the device buffer type without a usage flag ([llama-pin.md](../llama-pin.md), KV cache placement), so names are the stable signal. Converting accessors keep state save and load working whatever layout AT picks. |
| SW-18 | Host protocol: one protocol layer over all kdevs implementing EX §10; `sim` is a kdev with `idle()` | The exact host code path that runs on the card (bind, load, VERIFY, launch, wait, recovery, log) is then tested on every sim and mock run. |
| SW-19 | Test access to queues: `tsr_sim_push` and `tsr_sim_qctrl` test hooks in the simulator library, never in `tsr_transport` | Lets directed queue tests and tile-only sim replays run without firmware, while D15 still holds for every real device path. |
| SW-20 | Planning code: `plan.hpp` is freestanding and compiled for host and firmware | `supports_op` must reject exactly what firmware cannot plan; one source makes that true by construction. |
| SW-21 | Test models: synthetic tiny Gemma 4 (also with shared KV), Qwen2, Qwen3.5-style and Qwen3 MoE GGUFs generated by a gguf-py script at build time; real models for the pass criteria | The smallest real dense Gemma 4 is too slow for ctest on sim. Generated models cover SWA and global layers, per-head norms and GEGLU in seconds without binaries in git. |
| SW-22 | Baselines: FA on, q8_0 / q8_0 KV, rotation off for device and CPU runs in both modes; KV on host (`offload_kqv` = false) in matmul mode, on device in full mode | D17 requires FA on. Fixing the KV type and rotation in both modes keeps baselines constant, so the full-mode delta measures the device attention only. |
| SW-23 | Approximate-math verification: exhaustive 2^32 bit-exact check against an independent numpy model, ulp bounds against double, RTL exhaustive opt-in; GELU16 enumerated over all 65,536 fp16 inputs against the pinned ggml table | Unary f32 functions are fully enumerable, which leaves no gap for coding errors. The numpy model is written from the VU text and shares no code. Double precision is enough for f32 ulp classification. |
| SW-24 | Launch watchdog: 60 s default, counted only while the RISC-V is not halted and no tile stop is active, off in SERIAL mode; the mutex is released between polls; on timeout DB's ladder: dump, `LQ_CANCEL`, then `SOFT_RESET` + warm restart | A wedged queue or a parked hart must not hang llama.cpp, but a GDB user stopped at a breakpoint must not have the device reset under them (D18). The dump preserves the post-mortem before any destructive step. |
| SW-25 | Kernel test builds: a host build (ASan, UBSan) plus an RV build on the simulator, the RV build being the reference | The host build finds logic bugs in milliseconds with sanitizers; only the RV build proves control flow, MMIO timing behavior and ABI. |
| SW-26 | Compute buffers (amended by SW-46): chunks are placed per channel between the weights and the KV planes, sized from the reserve graph; `get_max_size` is at least the largest tensor | A large logits chunk fills a fixed window. Sizing from the reserve graph keeps every chunk on the device (one launch per token) and spreads activation DMA over the channels. |
| SW-27 | Numcheck launches: rely on per-node observation, which gives one launch per node | llama.cpp's `cb_eval` already splits the graph per observed node, so no backend mode means no second code path to keep correct. |
| SW-28 | Card selftest: the `selftest` kernel with an in-process sim shadow comparison | D15 requires kernels. Running the same image on the simulator gives exact expectations for any test parameters without stored golden files. |
| SW-29 | Op-list size: at most 4096 ops per launch (32 KiB of DTCM tables); larger graphs are split by the builder | Decode graphs need on the order of 1,300 to 2,000 ops (estimate). A fixed cap keeps DTCM use static and the executor simple. |
| SW-30 | Timing independence: firmware never lets a timing-dependent read influence pushes, deps, stores or records (only waits); the ring allocator decides deps by count; `ISSUE_PIDX` and `ISSUED_SEQ` are exact | This is what makes programs valid in the sense of §4.7, so card logits can be bit-identical to the simulator. |
| SW-31 | GELU in llama.cpp graphs: GGML GELU and GEGLU map to the VU's GELU16 and GEGLU16 (the CPU's fp16-table form); the exact tanh GELU stays for PyTorch | The pinned ggml CPU defines `GGML_GELU_FP16` and rounds x and the result to fp16 (relative error up to 3.9e-3). Matching that form removes an fp16-level difference on every GEGLU element. |
| SW-32 | Mask summaries (amended by SW-48): the backend writes the MSUM (and, for GENERAL masks, an f32 copy) on `set_tensor` of tensors named `kq_mask`, reserving the bytes through `get_alloc_size`; the FA record refers to it through the preload table | The VU has no f16. The summary keeps the cached op list valid per token and lets ATTQK skip masked bandwidth (AT-14). |
| SW-33 | Unselected graph branches (flag rule amended by SW-40): `GGML_OP_DUP` and non-KV SET_ROWS are unsupported; `graph_compute` skips flagless nodes and makes no launch for an empty split | `ggml_build_forward_select` leaves unselected embedding branches in every decode graph, and the scheduler ignores the flag when it assigns backends; a supported DUP would add a second split and launch per token. |
| SW-34 | Firmware optimization flags: `-Os` for the image; the executor and kind sources (`kernels/graph.cpp`, `kernels/k_*.cpp`) add `-O2` (§6.1) | The cheap records bound the issue rate, and at `-Os` GCC divides by a constant with `divu`. The whole image at `-O2` adds code size for nothing per record. |
| SW-35 | Executor hot path: records read in place through the line-buffered alias after the op's control-window accesses; a streamed list's chunk LD after the record's check and before its handler | Per-record RISC-V cost sets how far the executor runs ahead of the units (§7.3, §7.8). |
| SW-36 | The one-tile block: one fixed SPM block below the preload area (1,024 lines on the U200; `one_block_lines`) for every single-tile record of a DMA-bracketed kind (ADD, MUL, SCALE, RMS_NORM, GLU, ROPE, UNARY; every tile of GET_ROWS and CPY; every SET_ROWS_KV run), in the fast and the general path alike | The DMA queue runs one op after another, so DMA-bracketed tiles are serialized whatever their SPM lines: the fixed block needs no dep, no record and no release and costs no concurrency. 1,024 lines keep MUL_MAT's tiling of the common model sizes, at the cost of a ring block for GLU rows that do not fit. |
| SW-37 | Full-mode dispatch: the kind table holds a fast entry per short kind (`kind_<name>_fast`, a leaf in its common path, KIND_NOT_FAST when it does not take the record, weak "not taken" stubs); the executor calls it with (args, kflags, d) and falls back to the handler out of line, re-reading word0 and word1 | The handler's prologue saves registers and the refusal tests were laid out as fall-through; the leaf form saves cycles on every short record. |
| SW-38 | ITCM budget for the production image: 80 KiB with the full-mode kinds, amended by SW-75; test images are stamped against the whole ITCM | The per-kind leaf fast paths are what meets the issue-rate requirement; CC-3 sized the ITCM for the graph executor, the model families, MoE, sampling and debug formatting. |
| SW-39 | Staged-word reuse and hot entries: `kf::push_s<SKIP, TICKET>`: a fast path's push without the `ISSUE_W` stores of words the previous push of its record staged with the same value (CC §5.1 keeps staged words; WMASK unchanged, so the pushed words are the op's) and without unused `ISSUE_TICKET` reads; host builds check every SKIP claim | Meets the 350-cycle short-record requirement (§7.8) without an OPL change. The SKIP claims are static per call site and checked on the host, and the RISC-V tests check the results bit for bit. |
| SW-40 | Flagless nodes: supports_op does not test `GGML_TENSOR_FLAG_COMPUTE`; DUP, a SET_ROWS whose destination is not a KV-cache tensor and the quantized `tok_embd` GET_ROWS are refused by their own rules; `graph_compute` skips flagless nodes and makes no launch for a split without computed nodes | test-backend-ops asks supports_op before `ggml_build_forward_expand` sets the flag, so the rule would refuse every op there and the test-backend-ops gate item would test nothing. |
| SW-41 | supports_op of the full-mode kinds: supports_op and the builder share one lowering (`tsr_lower_m7`): probe mode (handles 0, the KV shape from `tsr_kv_identify`, no device state), then `opl::check_args` and the kind's planner (`plan_kind` on the device's CFG0–3 and CAPS). The 64-byte rule: every row operand's base and row stride are multiples of 64 bytes, and a result that is a view has rows of whole lines. KV views as llama.cpp builds them with one stream; operands in host memory refused (SW-53). A ROPE weight-placement probe with a freq-factor tensor is planned as a full rotation | The host refuses exactly what the firmware cannot plan or the builder cannot encode, by construction. Refusing the probe would leave a model's `rope_freqs` on the CPU and cut each token into extra launches. |
| SW-42 | Fusion conditions (§9.3 pass 3, SW-13): MUL_MAT + ADD (a bias row: addend stride 0; the residual: its row stride) and RMS_NORM + MUL (a weight of row period 1 or dense per-row weights) when the first node's ggml use count over the whole graph is 1, it is not a view or an output, every operand is in device memory, and no node in between writes the other operand or reads or writes the result (byte ranges); the fused record takes the first node's place | Bit-identical to the unfused device records (`ggml_tesseract_opl_launch`); whole-graph use counts keep consumers in other splits and observed nodes safe. |
| SW-43 | List cuts and FA_NEW: a split is one list unless it reaches 4,096 records or a preload entry does not fit the 256-line area; FA_NEW names the indices of the SET_ROWS_KV that wrote the FA's K plane earlier in the same `graph_compute`, added as a preload entry of the FA's own list when the lists were cut between them | One launch per decode token; the chunk order, hence the output, does not depend on the cuts. |
| SW-44 | Data-dependent FA refusals: the mask producer plans every query tile of every registered reader at `set_tensor` (and on a new reader); a tile the planner would refuse promotes the MSUM to GENERAL with the f32 copy, so the executor never refuses for mask data | Keeps one launch per token. The GENERAL path is implemented by the firmware and `tsr_ref_fa`, and the simulator reads the same MSUM, so it stays the bit-exact oracle. |
| SW-45 | Plan cache: a graph's launched lists are kept under `tsr_graph_key` (node and source addresses, ops, flags, types, shapes, strides, op parameters; not values) salted with a placement epoch (bumped on a buffer free, a weight release, a lazy eviction) | A decode token reruns its list and its inputs change only through the preload table, so almost every token is a cache hit. |
| SW-46 | Compute windows: a LINEAR buffer gets one window in one channel: ch0 IO, else the low 512 MiB of ch1–3 (the channel with the most free bytes), else symmetric WEIGHT-heap reservations of at least 64 MiB between the weights and the KV planes, shared out per channel; `get_max_size` is 512 MiB | Reservations from the WEIGHT heap need no reserve-graph pass, and the logits chunks at `-ub 512` stay on the device (no staged chunks). |
| SW-47 | KV buffers (SW-17 in detail): recognized from the `init_tensor` records (every tensor `cache_<tag>k_l<n>` or `cache_<tag>v_l<n>`, q8_0, 3D contiguous, E % 64 = 0, 64 <= E <= min(K_MAX, 511 · 64), LG < 2^16, plane < 2^28 beats); planes placed at the first data access | ggml decides a buffer's usage after `init_tensor`. Top-down planes stay clear of the bottom-up weights and the compute-heap reservations, and state files are bit-identical to the CPU's (`ggml_tesseract_kvstate`). |
| SW-48 | Mask readers and f32 copies: masks are tensors named `*kq_mask*`, F16 `[n_kv, n_q, 1, 1]`; every FLASH_ATTN registers as a reader (scale, E, D, G) on every build and cached reuse; the reader set only grows until the shape changes or the buffer is freed or reset | The scales are known only from the graph. A growing reader set keeps copy handles stable, so cached lists stay valid while the mask changes per token; rule-3 GENERAL tiles (prefill rows with two runs, holes, a wrapped SWA ring) need the copy although the MSUM is not GENERAL. |
| SW-49 | Device kinds per mode: `TSR_KINDS=m6` restricts the device to MUL_MAT; `klcheck run` and `tsr-numcheck run` set it to m6 for `--phase m6` and keep the caller's value for `--phase m7` (unset: every kind; recorded in report.json `tsr_kinds` and meta.json `info.TSR_KINDS`) | SW-14: matmul mode uses the MUL_MAT-only splits; with the full-mode kinds and `offload_kqv` false the matmul mode phase would be a hybrid of neither mode. |
| SW-50 | Full-mode graph tests: tiny Qwen2 (Q8_0 and pure Q4_K, no Q6_K) and Gemma 4 (Q8_0) from `gen_tiny_models.py`; `m7_tests.py graph` counts launches per `llama_decode` from `klcheck -v` markers and TSR_DEBUG launch lines, splits from `GGML_SCHED_DEBUG=2` | The Q4_K_M mix converts Q6_K to Q8_0 on the device, so a tiny model's floor cannot absorb it. A 4-layer random model's 1-ulp floor is degenerate, so the Gemma threshold is set from injected-error runs (sliding window, RoPE base, eps). |
| SW-51 | klcheck settings for SWA models: `--swa-full off` (default): the SWA ring llama-cli and llama-server use, recorded in a spare header word (0 = older file, read as full-size); the `embd` and floor rows carry llama.cpp's token-row scale (sqrt(n_embd) for Gemma 3, 3n and 4), in klcheck and numcheck | Long Gemma 4 prompts must wrap the ring (full mode gate item 3). Without the scale the Gemma 4 floor is meaningless; with it the embd path equals the token path bit for bit. |
| SW-52 | test-backend-ops coverage of the full-mode kinds: one ctest per op filter (`ggml_tesseract_backend_ops_<op>`) with a minimum count of supported cases (0 for SCALE and SOFTCAP, whose cases have 10- or 100-float rows, and for SET_ROWS, ROPE_SET_ROWS and FLASH_ATTN_EXT, whose tensors are not KV-cache tensors) | Per-op reports; the minimum stops a supports_op regression from passing as "everything unsupported". test-backend-ops cannot place its K, V and dst in a KV buffer (amends AT §13.6). |
| SW-53 | Host memory and the full-mode kinds: only MUL_MAT is staged; supports_op refuses a full-mode op with an operand in a HOSTED buffer or one that will be (ANY with leaf data only: control vectors, LoRA adapters; every buffer under `TSR_FORCE_HOST`), so it runs on the CPU | Correct runs with a control vector and `TSR_FORCE_HOST -nkvo` instead of aborts. Staging all kinds is a lowering of its own for a case that does not occur at `-ub 512 -c 4096`. |
| SW-54 | Versions (§6.9, EX §7.5, EX-12): four numbers: the Tesseract Core capability in `VERSION`; the Tesseract Basis SemVer in `tsr/version.h` (`.note.tsr` word 6, HELLO r6); the Basis ABI; a numerics revision per kind (`opl::kind_rev`, `.tsr_kinds`, HELLO r4[31:16] = the kind table signature), guarded by `fw_kind_revs`. Images name the capability they need (`cap_min`); a core without the control core is refused by `CTL_ID` = 0; the backends refuse an image of an older Basis (major, minor) and route only the booted image's kinds | The capability is the hardware contract and the Basis version the software's, so a software release never regenerates RTL packages. The bit-exact tests compare kernels with references that move with them, so only a digest guard makes (kind, revision) a reproducibility key; recording revisions in reports is enough for reproducibility, and enforcing them would break subset images. |
| SW-60 | Expert tensors: a 3D tensor whose name contains `_exps` is a DEVWEIGHT of n_expert matrices at `W_OFF + e × EXP_STRIDE` per channel (`EXP_STRIDE` = `R × ROW_BEATS`), stored, read back and converted lazily per expert; other 3D tensors stay raw | Every expert MVM keeps the four-channel stream of a dense MUL_MAT and the address is one multiply; per-expert allocations would give no stride. The name is the only information at upload time, and a wrong guess only costs a lazy conversion. |
| SW-61 | MOE_ROUTE: one kind: softmax on the VU, top-k by integer compares on the RISC-V, weights renormalized on the VU, two joins per tile of 64 tokens, ids into the argsort tensor's first line per row, weights packed | No RTL change and no float in the firmware. The VU already holds the exact softmax pieces (RED, EXPSUB, RC), and the unit tests compare the firmware with `tsr_ref_moe_route`, built from the same VU references. |
| SW-62 | MUL_MAT_ID: a (token, slot) pair is one MUL_MAT row at `W_OFF + id × EXP_STRIDE`; a decode token (T = 1) and a record without a grouped geometry run one MVM of one row per pair, a batch runs the pairs of one expert as the rows of one tile of up to T_MAX rows; ids read by the RISC-V from DRAM (a chunk in the one-tile block, one join), optional scale `table[id]` applied by VOP.MULC after the dot product, an out-of-range id gives DRAM_RANGE on the MVM | The op list stays static and cacheable (the ids change per token, the list does not). The row of a tile does not depend on the other rows, so the path does not change the bits. ggml's order (scale, weight after the down MVM, slot-order adds) keeps the CPU a fair reference. |
| SW-63 | Selection order: the order of the VU TOPK: DAZ'd value under the total order, larger first, NaN first, equal values by the smaller index | A rule that does not depend on a library's sort; the firmware loop and `tsr_ref_topk` agree on ties, NaN, ±0 and subnormals. |
| SW-64 | Graph fusion of the MoE chains: `tsr_build_fusion` takes the router chain (SOFT_MAX to DIV, six nodes) into one MOE_ROUTE record and the scale chain into the MUL_MAT_ID record plus a CPY into the MUL's tensor; supports_op accepts the chain nodes by their own sources; a member that did not fuse aborts at graph_compute naming it | The router is one data-dependent step. The allocator may put the MUL's result over the MUL_MAT_ID's inputs (no in-place write is safe), so the record writes its own tensor and a CPY moves it. supports_op cannot see consumers, so an unusual graph fails loudly instead of reading unwritten tensors. |
| SW-65 | MoE paths in matmul mode and full mode: `--phase m6` (klcheck, numcheck) sets `TSR_KINDS=m6,+MUL_MAT_ID`: the device runs the matrix products and the CPU selects; full mode runs everything in one launch; no path needs the TOPK RTL | The matmul-mode baseline for a MoE model is llama.cpp's own selection, so the full-mode delta measures the firmware selection. Matmul mode needs the firmware image with the MUL_MAT_ID kind but no bitstream change. |
| SW-66 | Prefill and token grouping: the pairs of a batch are grouped by expert while the ids are read (streaming: up to `group − 1` pending pairs per expert below 256 in the head block, a full tile when the next pair completes it, one partial tile per expert at the end of the record, experts at or above 256 alone); the per-token path when no tile of two rows plans or the pending table does not fit the one-tile block; the decode token keeps its code | A tile of several rows reads the weights of an expert once. Streaming needs no sort and no pair list beyond the pending table, works for every ids chunk size, and the pushes depend only on the ids (§4.7). The numerics are the same either way. |
| SW-67 | Gated DeltaNet recurrence: `GATED_DELTA_NET` (0x2F) composes the delta rule from existing VU operations (`SOP.EXP`, `VOP.MULC`, `VOP.MUL` + `RED.SUM`, `VOP.SUB`, `VOP.MULCADD`) per head and token, FP32 state in DRAM, head tiles in the SPM; order and rounding are `gdn_ref_step` | No RTL, no new opcode, the numerics are the oracle's, and it runs on any image with the VU. It is the baseline against which the fused op (SW-78) is measured. |
| SW-68 | Convolution kind and conv state: `SSM_CONV` (0x2E) works on channel vectors: the window of `d_conv - 1 + T` rows of C channels, taps as `d_conv` rows of C, summed in tap order, SILU optional; the state cache holds `d_conv - 1` rows of C per cell and belongs to the device; the taps are re-laid out at weight upload | Channel vectors are what the VU lanes take, and the state needs no transpose. llama.cpp only copies, clears and saves whole cells, which are byte copies. |
| SW-69 | Softplus: `SOFTPLUS` (0x2D) is the stable composition `max(x, 0) + log1p(exp(-|x|))` with `log1p` from the odd atanh series: 20 VOPs; UNARY gains SIGMOID (func 5) | The VU has no log. The composition is within 5 ulp of float64 (above 1e-3) and costs one launch's worth of cycles per layer; a new VU function would be RTL for H_v values per layer. |
| SW-70 | Tiling of the recurrence: one ring block per op; S_v a multiple of 16 up to 256; the planner (`plan_gdn.hpp`) is shared by firmware and host. Head by head pipeline (the composed path, and a fused record the next one does not take): two state tiles, the product tile and two token slots; heads in order, the next head's state loads during the current head; tokens in order. Token block pipeline (a fused record whose block fits the budget): the operands of a group of heads in one token block, two token blocks alternating by (sequence, token) step; with T = 1 two state tiles in turn over the heads of the sequences, with T > 1 one resident tile per head of a group of Gs heads, tokens outer and heads inner | The recurrence is serial in tokens and independent in heads. Prefetching the next head's state hides its DMA, and a block per op gives the planner one decision. One head step of the fused path is two `SOP.LDS` and one `GDN` op, with no per-head loads of operands, so the units, not the control core, bound the loop; with T > 1 the operands of a token load once per group and not once per head, and each state loads and stores once per record. |
| SW-71 | The SSM_CONV group and ggml-alloc lifetimes: the pinned graph is `CONCAT`, `SSM_CONV`, `SILU` with a state `CPY`. At the CONCAT two CPY records fill the CONCAT's result buffer with the window (state rows, then token rows); at the SSM_CONV one record reads the window, folds in the SILU and writes the new state rows into the cache | ggml-alloc frees the CONCAT's inputs after the CONCAT and may give their memory to nodes before the SSM_CONV, so the record must not read them there. |
| SW-72 | Recurrent state caches and IMROPE: buffers holding `cache_r_l*` and `cache_s_l*` are device windows (not leaf data); `GET_ROWS`, `FILL` (clearing a cell), `CPY` and the group records address them in place; a cache in another backend's memory (`-nkvo`) keeps every op that touches it on the CPU. Text positions are `[p, p, p, 0]` | The graph reads and writes the state in place; one copy per token would be the cost of the state. |
| SW-73 | llama.cpp is unchanged for GDN: no `third_party/patches/0003-*` for it: the backend takes the fused `GATED_DELTA_NET` node, the conv group and the state nodes as the pinned graph emits them | `resolve_fused_ops` keeps the fused node when the backend supports it. The llama.cpp-side facts needed (recurrent memory names, the build_rs form, the mixed input select) are in the pinned source. |
| SW-74 | GDN test method: tiny Qwen3.5-style models (S_v 32 and 128, 3 GDN + 1 attention layer) with klcheck graph tests; `test-tsr-gdn-logits` compares the logits of every step of 1, 2, 5 and 17 token prompts with the CPU's (cosine at least 0.9995, largest difference at most 3 % of the logit range) | klcheck's KL missed a convolution that returned zeros on the tiny model: a random tiny model hides a wrong hidden state. The embedding input path must give an M-RoPE model four section-major positions per token (`[p, p, p, 0]`), as llama.cpp reads them, so that the CPU's embd path equals its token path. |
| SW-75 | ITCM budget of the production image: 96 KiB (98,304 B), with 32 KiB of the 128 KiB ITCM left for sampling and debug formatting (amends SW-38); `tsr-elf` takes 96 KiB as its default and `sw/ctrl/CMakeLists.txt` passes it to the production image as `--budget-itcm`; test images stay stamped against the whole ITCM | The MoE and Gated DeltaNet kinds together exceed 80 KiB. The general paths are already compiled for size, and each fast path is a leaf because a shared body costs 22–29 cycles per record. No feature is removed and no kind loses its fast path. |
| SW-76 | MOE_ROUTE outputs with several tiles: a route of more than 64 tokens writes its ids and weights to a device scratch window (taken from the top of IO, grown when needed, shared by all layers) and two CPY records move them into the ARGSORT and DIV tensors after the record. One tile (decode, up to 64 tokens): unchanged. No firmware change, no kind revision: same words, same output bits | The allocator's layout is not a fact the record can rely on: a record that reads for a long time cannot be told apart from its outputs by address. |
| SW-77 | MoE graph variants: llama.cpp's `qwen3moe` graph (the router group of SW-64, separate gate and up experts with SWIGLU, no per-expert scale, Q and K norms) runs on the existing kinds and lowering | `build_moe_ffn` is the same function for every MoE model, so the fusion pass already finds the group by its nodes; the missing scale group only means the down MUL_MAT_ID is lowered alone. |
| SW-78 | Fused GATED_DELTA_NET path and numerics revision 2: `GATED_DELTA_NET` runs the VU's GDN op (opcode 0x39) per head and token when `CAPS` bit 8 and the VU are present and S_v is at least 64, else the composition of revision 1. The choice is made per launch by `plan::gdn::use_fused(CAPS, S_v)`, which the firmware, `gdn_ref` and the tests share. The record does not change; the plan depends on `CAPS` through `use_fused` (SW-70). The kind is at revision 2: its outputs change on a device with the bit (block fixed-point dot products, α folded into k, output from the old state and κ = k · q, NaN rows), and are revision 1's on a device without it and for S_v below 64 | The kind stays one kind with one record, so the host lowering is untouched and an image with or without the op runs the same op lists. The revision key of [versioning.md](../versioning.md) includes `CAPS`, and the bits on a device with the bit change, so the revision goes up. The composed path is the revision-1 oracle and its digest in `kind_revs.txt` does not move. |
| SW-79 | Test method of the two paths: `fw_kind_revs` has two rows for GATED_DELTA_NET: the run on the simulator's `CAPS` (fused for S_v at least 64; the corpus adds S_v 128 and 256) and a second run on a simulator without bit 8 (the composed path, the corpus of revision 1, so its digest is revision 1's). `fw_gdn_rv` runs with the simulator's `CAPS`, `fw_gdn_rv_composed` without bit 8, and the reference takes the `CAPS`. The `sim` transport has `TSR_SIM_GDN=0` to clear `CAPS` bit 8, for a matched replay of an image without the op Every fused record of the corpus takes the token block pipeline; the head by head fallback of a fused record (a block that does not fit the budget) is checked bit for bit against `gdn_ref` by `fw_gdn_rv` (`gdn_tok_small`) and is not in the digest. | Without the second row the composed path could change unseen, because the simulator reports bit 8 and every default run takes the fused path. |
| SW-80 | The VU, QACT, store and MVM cycle models follow the RTL and the card (§4.5; VU §7.9, §7.13): the VU's cycles come from its lanes (`tsr_sim_opts.vu_timing`, `TSR_SIM_VU_TIMING`; the default is the U200 image's 16 / 16 / 8 lanes, the release image is `k4`) and from latencies measured on the RTL unit (dependent ops, the reduction's partial ring, the two-stage ROPE, the AT vector ops). QACT A256 17 cycles per 256-block + 72, A32 16 per 32-block + 44, or with `CAPS` bit 17 `T * (2 * b + 2 * ceil(b / 16)) + 53` for b = K / 32 blocks. Store lines + 110, MVM fill 144. `TSR_SIM_CARD=k4full` is the card configuration | A simulator that undercharges the VU and QACT cannot explain card timing. The unit overlaps independent ops (VU §7.8), so the model slightly overcharges a stream of small independent ops. The default stays 16 lanes because the lane count is an elaboration parameter and the unit tests and trace replays are not the card. |
| SW-81 | Weights as ggml blocks in the PyTorch backend: `tesseract_torch.QuantLinear` holds a Q8_0 or Q4_K weight as a uint8 buffer of ggml blocks `[N, row_bytes]` and calls the custom op `tesseract::linear_blocks`, which uploads the blocks unchanged (`Device.upload_blocks`, cached by storage, format and K like a float weight) and runs `linear` (QACT A32 or A256, f32 result) | The blocks stay byte-identical (the test reads them back) and y equals the numpy spec model of the format; a Q4_K weight is read at 0.5625 bytes per element, a Q8_0 weight at 1.0625. |
| SW-82 | The GDN state on its cache cell: the `GATED_DELTA_NET` record reads the cell its state `CPY` writes and writes the new state back into it (`STATE_IN` = `STATE_OUT` = the cell). With the state read from a view of the cache the group is in place by structure; with the state gathered it is in place when the ids of the gather say that every sequence keeps its cell (`rs_s_copy[j]` = `kv_head + j`) | The record already supports `STATE_IN` = `STATE_OUT`; the graph was the obstacle. ggml's result is a new tensor, so true in-place needs a match on the graph. A state read from a view of the cache names the cell the `CPY` writes, so the structure decides, with no index values to read. Only the gathered state needs the ids, which are runtime data. |
| SW-83 | Rollback snapshots as chains of K = 1 records: with `n_rs_seq` = K the `GATED_DELTA_NET` node (K + 1 slots) is a chain of `min(T, K + 1)` records on its one sequence: the first runs the tokens up to `T - nw` and stores slot `nw - 1`, each later record one token from the state before it and stores the next slot | No firmware, record, ABI or numerics change: each record is the K = 1 record of its tokens, so every snapshot and every attention row is bit-identical to a record that stores its tile after each token. No graph of the pinned llama.cpp builds snapshots (SW-112); the lowering stays for the deprecated `ggml_gated_delta_net(…, K)` and the unit tests' synthetic graphs, and goes when upstream removes the API. |
| SW-84 | The profile dump of the ggml backend ([prof-dbg.md](../prof-dbg.md) §3.1): `TSR_DUMP_PLAN=<dir>` makes the backend write the plan of every graph it builds (nodes with placement, fusion groups, records with arguments, DRAM ranges, weight bytes, ideal MVM cycles and SPM tile plan, the reason each list ended), one line per launch with its PERF deltas, the nodes `supports_op` refused with the reason, and the trace writer's records; it starts and stops the trace writer in the process (a ring window taken from the IO allocator) and turns the PROF bit on. It reads what the builder decided and changes no record, no schedule and no output bit | `cb_eval` cuts splits and changes what is measured (prof-dbg.md §6). A llama.cpp patch is not needed: the splits come from `GGML_SCHED_DEBUG=2` and the refusals from `supports_op`. A tool outside the backend cannot know which node a record came from or what the builder fused. |
| SW-85 | `CONCAT` of two rows as two `CPY` records: `concat(e_norm, h_norm)` along dim 0 (F32, rows of whole lines) is two `CPY` records into the result's rows | Without it the draft graph has two CPU islands and two device launches per step; with it one split and one launch. The concatenated row is what the CPU quantizes block by block, so nothing changes numerically. |
| SW-86 | Multi-token prediction runs on llama.cpp unchanged: the pinned drafter (`--spec-type draft-mtp`) drives a target context with `n_rs_seq` = K (which replays its pending tokens, SW-112) and a draft context built from the MTP block on the same device: per step K draft launches, one verification launch with every row an output, one catch-up launch | Everything the graphs need is in the pinned source (SW-73's argument again). |
| SW-87 | The live monitor ([prof-dbg.md](../prof-dbg.md) §7): the process that owns the card publishes a one-page record in shared memory (`/dev/shm/tsr-mon-<pid>`, `sw/transport/tsr_mon.h`: a versioned layout behind a seqlock) from `tsr_opl_dev`, so the ggml backend and `tsr_rt` both publish; it is on by default (`TSR_MON=0` turns it off), updates its counters after every launch (`tok_decode` counts the tokens the main context generates, accepted drafts of speculative decoding included, `tok_prefill` its prompt tokens, `passes` every context's scheduler passes) and reads the PERF counters at most every `TSR_MON_PERF_MS` (100 ms). `tsr-top` (Python `curses`, `sw/tools/top`) reads the records, the board sensors from `xbutil` and the PCIe link from sysfs, and never opens the compute unit while an owner is alive; `tsr-mon-probe` (attach mode, `tsr-top --probe`) is opt-in for an idle card | A monitor that opens the card itself would fail while a run is on the card (the XRT open is exclusive) and could make a starting run fail. Nothing the owner does changes: PERF does not move between launches, the record is a copy, and klcheck logits are bit-identical with the publisher on and off. |
| SW-88 | The output head in row blocks: a matrix for which T_MAX tokens do not fit one tile of `mm_plan` is stored at upload as `P` in {2, 4, 8} row blocks of `N / P` rows (N a multiple of `16 P`; the smallest `P` that plans `t_tile` = T_MAX), each symmetric over the channels like an expert | A very large vocabulary matrix gets `t_tile` 1, so a verification batch would read the matrix once per token and the MVM would not be weight-bound at T above 1. |
| SW-89 | FA_NEW across a cut with a copy of the K indices: when ggml-alloc puts a node's result on the K indices of a SET_ROWS_KV before a later FLASH_ATTN on the same plane (layers that share KV), a CPY right after the SET_ROWS_KV copies them into a backend area, and a FLASH_ATTN in a later list preloads FA_NEW from the copy (SW-43, §9.3) | Without it the FLASH_ATTN of a sharing layer read overwritten bytes whenever a cut separated it from the SET_ROWS_KV (a ubatch of a few hundred tokens), so Gemma 4 E4B aborted in prefill at `-ub 512`. Re-emitting or reordering would change the list structure of every graph; the copy costs one CPY per index tensor and only in graphs that need it. The result bits do not change. |
| SW-90 | A MUL_MAT whose ST comes later is two kinds: MUL_MAT_BEGIN (0x20: LD x, the addend LD, QACT, MVM; one T-tile; the ticket of its last LD) and MUL_MAT_END (0x21: the ST of the y rows with a dependency on the MVM; releases the block). The two push exactly the ops of a MUL_MAT record; the kind revision of each is 1 and MUL_MAT's stream is unchanged | The DMA unit runs its queue in order, so the ST of a MUL_MAT waits in the queue for the MVM and holds back every LD behind it: the records after a MUL_MAT cannot start while its weights stream, and the MVM unit idles while they run. Two kinds are gated per launch by the kind table (an image without them is not sent them); a kind flag on MUL_MAT would leave the table unchanged and an older image would answer BAD_RECORD. One tile because the multi-tile loop's LD of the next tile interleaves with the ST. |
| SW-91 | The table of open BEGIN records and its four rules (§7.3): END of an open BEGIN stores and frees it; a ninth BEGIN closes the oldest; a refused ring allocation closes all and allocates again (one function, `kf::alloc_g`); the end of the list closes the rest. A closed BEGIN is marked in a bit per op and its ticket kept in the ticket table, so an END after a closing returns it. The ST of a closing lies in the push-index range of the record that triggered it | A held block is refused by every allocation, so a list the builder pairs correctly could still end in SCRATCH when the ring wraps onto a block that waits for its END, or when the ring's 128-record table fills behind it. The rules make every list legal and depend only on the list and the ring, so the pushes are the same under every schedule. The bit per op (512 bytes) lets any number of BEGINs wait for their ENDs with eight table entries; an eight-entry table that kept closed entries could not hold a ninth BEGIN. Attribution is by push index, so the ST of a closing names the record that pushed it. |
| SW-92 | A MUL_MAT node is lowered as MUL_MAT_BEGIN + MUL_MAT_END when the image has both kinds and JOIN, the record is a plain MUL_MAT (a fused ADD included) of one weight part (a head in row blocks: SW-97) and one T-tile of the firmware's plan, it is not staged and `TSR_MM_DEFER` is not 0, and the next record the builder adds leaves the y rows alone. The builder keeps the record pending until then (`tsr_opl_builder::mul_mat` with `set_defer`), emits it as a MUL_MAT when the next record touches y or nothing follows, and adds the END before the first record that touches y, before every cut and at the end of the graph; at most eight BEGINs are open, and `add` answers NO_ROOM early enough that the ENDs fit the list | The records between a BEGIN and its END must not touch y, and the executor cannot carry a block across a launch (SW-4), so the pair stays in one list and the END is placed by the ranges of the records that follow. One record of lookahead is the smallest state that decides BEGIN against MUL_MAT without a second pass over the graph. A MUL_MAT whose result the next record reads gains nothing from a split, and its BEGIN would only cost a record. The limit of eight is the executor's table (SW-91); a ninth BEGIN would close the oldest anyway, so the builder adds that END itself and every pair is complete. The reserve keeps the limit of 4096 records (SW-29) from being broken by the ENDs that a flush adds. |
| SW-93 | A BEGIN has its MUL_MAT's ranges and dependencies (y is a write); an END reads nothing, writes y and has its BEGIN as an explicit predecessor (`tsr_opl_builder::add`'s `pred`); both carry the node's tag. A record that reads or writes y depends on the END, a record that overwrites x or the addend on the BEGIN | A BEGIN that the executor closes early (SW-91) pushes its ST without END's dependencies, so every earlier reader or writer of y has to come before the BEGIN; the ranges of a MUL_MAT give exactly that. END's edge to its BEGIN is also given explicitly (the overlap of their y writes already gives it), so it does not depend on the ranges, and the transitive reduction drops the BEGIN from every later reader of y. One tag per node keeps the error name, the profile's node sum and the `NODE_BEGIN` markers of both records on the same node. |
| SW-94 | `TSR_MM_DEFER=0` turns the lowering of SW-92 off (read once, default on); the device output of a graph is bit-identical with and without it, and the records of a launch counted per kind (`TSR_STATS`) include BEGIN and END. The MUL_MAT count of a launch line and of the statistics is the number of matrix products (MUL_MAT and MUL_MAT_BEGIN records) | The split moves a ST, not a value (SW-90), so a graph test can compare the two runs bit for bit (`ggml_tesseract_defer_*`). The knob is the way to measure what the split gains in the same build and to take it out of the way of a failure. Tools that read the launch line keep their fields. |
| SW-95 | MUL_MAT_END is held to the 350-cycle requirement of §7.8; MUL_MAT_BEGIN is not: it is held to a regression ceiling of 450 cycles per decode record (`fw_exec_perf`), as MUL_MAT is not a short kind | BEGIN pushes the LD, the addend LD, QACT and MVM of MUL_MAT's fast path and enters the open table; it costs about what a MUL_MAT record costs, and a BEGIN with its END stays under the 400 cycles per op of the executor requirement. Reaching 350 would take a cheaper push path for every MUL_MAT-shaped record, not a change of this kind. |
| SW-96 | Nodes are ordered before they are lowered: the backend implements `graph_optimize` (Tesseract Pivot, [PV](07-graph-scheduler.md)), which permutes the nodes of a split before ggml-alloc and validates the new order node by node, and restores the original order when the validator refuses; the order of the first graph of a structure is remembered per backend instance and given to every later graph of that structure (PV §6.6). It is on by default, read once at open (`TSR_PIVOT=0` turns it off), and does nothing for `TSR_MM_DEFER=0` or an image without MUL_MAT_BEGIN or MUL_MAT_END | Split MUL_MAT (SW-92) overlaps a product with the records after it only when independent records are there, and llama.cpp's node order puts independent products late. The hook is the place where ggml lets a backend change the order, and nothing in ggml checks it, so the backend does. The output of a graph does not change: the same records run on the same operands. |
| SW-97 | The logit soft cap of a head in row blocks is lowered per block: the builder gets the nodes in the order block 0, block 1, cap 0, block 2, cap 1, ..., block `P - 1`, cap `P - 2`, cap `P - 1`, the blocks are deferred (`MUL_MAT_BEGIN` / `MUL_MAT_END`, at most two BEGINs of the head open) and cap `p` is the records `SCALE`, `UNARY`, `SCALE` over the slice of block `p` (DST and SRC moved by `p · N / (16 P)` lines, `N / P` elements, `T` and the row strides of the whole row). It applies when the three chain nodes are free to move to the head, the builder may defer, one block is one T-tile, the chain lowers as three records without preload entries and no chain node shares bytes with the head's x; otherwise the head is `P` plain `MUL_MAT` records followed by the whole-row cap. `TSR_MM_DEFER=0` and `TSR_HEAD_SPLIT=0` give the earlier lists | The cap of a decode token is three DRAM round trips and VU passes over all the logits with nothing for the MVM unit to run. Per block it hides under the weight stream of the next block, and deferring the blocks also takes the ST of block `p` out of the way of the LD of the x of block `p + 1`. It is a lowering choice of the head group only, so it needs no kind, no firmware change and no change of the node order, and the bits are those of the unsplit lowering. The x condition: blocks `p + 2` onward still read x, and an allocator may give the bytes of a dead x to a chain node. |
| SW-98 | Full mode of the PyTorch backend: the aten inference graph is partitioned into regions of ops that lower to op list kinds that exist (MUL_MAT, ADD, MUL, SCALE, RMS_NORM, GLU, UNARY, ROPE, SET_ROWS_KV, FLASH_ATTN), and a region runs as one op list through `tsr_rt`'s graph API, in several lists when it has more than 4096 records. A region has at least two lowered ops (a lone matmul stays a `device_mm` node), holds float32 values only (a bf16 or f16 graph gets matmul nodes), and is convex (no path from a value of the region through a CPU node back into it; two regions never read each other through CPU nodes). An op that matches no pattern, or that the device refuses when asked per op, runs on the CPU and cuts the region. Matmul mode, one launch per weight matmul, is unchanged. Full mode is the default: `tt.compile(model, mode="full" \| "matmul", kv_size=4096)`, `options={"mode": ...}` of `torch.compile`, or `TSR_TORCH_MODE`, and an explicit `mode` wins over the variable. The option `attention` (`"device"`, the default, or `"cpu"`; `tt.compile(model, attention=...)`, `options=`, `TSR_TORCH_ATTENTION`) says where attention runs: on the device, with Q, K and V as q8_0, or on the CPU in float32, where a region ends at each attention | The activations of a layer stay in device memory, so a forward is one launch and only the region's inputs and outputs cross the host link, as in the ggml backend's full mode. A region of one op gains nothing over the matmul node, which keeps its parts, scale path and churn guard. The device computes in float32 and would not round after each op as eager bf16 does, so those graphs keep the matmul nodes. Attention on the device has the numerics of llama.cpp's q8_0 path, so a user who needs float32 attention has a switch, paid for in launches. Convexity makes the region one call: a path through a CPU node would need the call to run before and after it. Asking the device per op puts every device limit in one place, the encoders. No new kind and no firmware change: the kinds are the full mode's of the ggml path. |
| SW-99 | The oracle of a region is the reference executor `tsr_opl_ref` (`sw/ctrl/ref/opl_ref.{hpp,cpp}`): the op lists of the plan executed on the host with the per-kind references, on an image of the device's constants and weights (`graph_run_ref`). `TSR_TORCH_VERIFY=1` compares every region output with it bit for bit and raises on a difference. Eager PyTorch is a statistical target only (NMSE, KL): the norms, activations, RoPE and attention of a region have device numerics, and device attention is the q8_0 path (AT §2 and §6), so `hf_check.py --full-mode` reports KL against eager float32 and against eager with q8_0 attention. The check covers the device's execution of the planner's lists; it does not cover the stored weights (`read_blocks` tests) or the placement of values (the test that runs a program as one graph and as its ops one by one) | The kinds are defined by their references, which the firmware tests pin bit for bit, so a composition of them is exact on every transport and needs no tolerance. PyTorch's float32 norms and attention are not the device's arithmetic, so equality with eager is not a property of the design, and a bound on the difference to eager float32 would mix the effect of the q8_0 attention with errors of the device. The executor runs the planner's own lists, so it cannot see a planner error, which the composition test, independent of the placement, does. |
| SW-100 | The region contract: a region is polymorphic in one number, T, the rows of its values; every row length is fixed when the region is formed. The plan (placement, records, lists) is made per T and mask shape at the first call with it and cached, 16 per graph. Values cross the boundary as 2D float32 `[T, n]` tensors of token-major rows, and the aten `view`, `reshape` and `transpose` nodes that give them their model shape stay in the graph around the call. Weights are given by handle through the weight cache and norm weights, biases and the RoPE `inv_freq` table by handle through a constant cache with the same identity rules, uploaded once to AUX; a weight, a constant or a lifted scalar that changed makes a new device graph. A region output has the strides that the node has in eager (the rebuilt form, or a contiguous copy, else the op stays on the CPU). The outputs that share storage in eager (no copying op between them along the view chain) share storage after the rewrite, and outputs that a copy separates do not. The region call runs before any in-place update of the values it reads. The regions are rewritten in an order in which a region comes after every region whose value it reads, directly or through CPU nodes. Scalars and constants are runtime values only through float32 or float64 casts | The sequence length changes between calls (a prompt, a generation step) and nothing else does, so one number is enough, and Dynamo's symbolic shapes carry it. Rows in one layout give the kinds the operands they read without shape arithmetic inside the region. The cache identity of weights is the rule that already holds for the matmul nodes, so an in-place update (`load_state_dict`) is seen the same way. |
| SW-101 | A region call falls back to its saved aten subgraph on the CPU, with one `RuntimeWarning` per region and a count (`region_cpu_fallback_calls`), when the call does not fit the device (T above `kv_size` or above 680 with an attention op that has no KV slot, the IO region or a heap full, a mask value that is not 0, -inf or at most -1e9) and when the device refuses the whole program at `graph_create` (the region then runs its saved subgraph on the CPU for that key, and the device is not asked again for it; a malformed program is an error). Every other error is raised: a transport or execution error, a mismatch of verify, a planner error such as a value read after its slot was released. If forming the regions of a graph raises, that graph runs in matmul mode with a warning (an error under `strict`). Additive float32 masks with a value at most -1e9 are turned into -inf; a row whose keys are all masked by finite values at most -1e9, and a mask with another non-zero value, run the region on the CPU with the warning | Placement depends on the call and on the heap, not on the model, so the same compiled function must keep working for a call that does not fit. An error of the device or of a check says that the result cannot be trusted, and a silent CPU run would hide it. The mask rule is Hugging Face's: `finfo.min` plus a score is zero after the exponential in float32, as -inf is, and only a row with every key masked differs from eager, which gives a uniform softmax there, so that row runs on the CPU. |
| SW-102 | The record type of the op-list builder (`tsr-rec.{h,cpp}`) and one encoder per kind over plain descriptors (`tsr-kinds.{h,cpp}`: handles, row counts, row lengths, strides, f32 bit patterns) are in `tsr_lower` and use no ggml. Each encoder writes the argument words that the ggml backend's lowerer writes for the same operation, validates the record with the firmware's own checks (`tsr::opl::check_args`, the planners with the device's limits) and refuses a kind that the booted image does not have, returning the reason. The ggml backend's behaviour does not change: the record code was moved out of `tsr-build`, not rewritten | A front end without ggml has no node to lower: it knows handles, row counts and strides. The same words give the same records in the same builder. `test-tsr-kinds` pins the encoders against the per-kind references with argument words written by hand, as the ggml tests pin the lowerers, and `test_encoders_agree` (ctest `ggml_tesseract_units`) compares the argument words of the ggml lowerers with those of the encoders for ADD, MUL, SCALE, RMS_NORM, GLU, UNARY, ROPE (recurrence form), CPY, SET_ROWS_KV and FLASH_ATTN, so both front ends are held to one definition. ROPE with the angle table and MUL_MAT are not compared. Validating in the encoder with the firmware's checks makes a refusal a reason string at planning time, not a launch error. |
| SW-103 | KV objects outlive graphs. `kv_create(E, cells)` makes the K and V planes of a cache from the top of the WEIGHT heap, zero-filled, until `kv_free`. A graph declares KV slots (`graph_desc::kv_slots`), an `attn` op names its slot (`kv`) and owns no planes, and its mask is `[T, cells]` (`cols`). A run binds one object to each slot (`graph_state`: handles and `pos0`), row t is cell `pos0 + t`, and the op attends over the cells of the planes. A graph whose attention ops all have a slot runs in chunks of rows when T is above 680 or the plan does not fit the IO region, and `graph_info` answers with the plan of the first chunk | Generation needs the K and V of earlier calls, and a graph's own planes hold only the T rows of one run, so a decode step recomputed the sequence. A plane that outlives the graph can be bound to any graph of the same geometry, so a program made again (a changed weight or scalar) keeps the rows. `pos0` is a run argument, not part of the program, so one plan serves every step. A prefill longer than the 680 rows that one attention op takes (the mask summary and the cell indices of an op share one preload area) is cut by the runtime, and a graph with a slot-less attention op keeps its old errors. |
| SW-104 | With a Hugging Face static cache the host tensors stay the cache: they are updated in place as in eager and always hold the complete float32 cache. The device holds a q8_0 shadow, and its validity follows the tensors' version counters: a change of a counter that the device did not make, or a call that ran on the CPU, makes the runtime store the missing rows again from the host before the next device call. A write that bumps no counter is not seen, and verify mode catches it | A cache class that lives only on the device would need its own API and would break every Hugging Face cache feature (reset, rewind, reading the cache), and a call that the device does not take would have no cache to run on. With the host cache every fallback and every feature stays exact and the user changes no model code; the cost is that the new rows cross to the host at every step and the host keeps the float32 cache. |
| SW-105 | The lowering recognizes the cache idiom in the aten graph (`index_copy` of the new rows into the cache, the grouped-KV expansion, SDPA over the cache with a mask `[T, L]` or `is_causal` over the first cells of a fresh cache), and the rewrite turns the update into one in-place write of the T new rows after the region call, in place of the functional `index_copy` and the `copy_` of the new cache into its input. The saved subgraph still recomputes the update itself | Left as aten ops the update copies the whole cache twice per layer for every token, and the attention would read the cache from the host. The write moves T rows, and the CPU fallback keeps its exact form. A near miss is not recognized and stays on the CPU with a reason, because a wrong match would change results. |
| SW-106 | The cache length may be a symbol of the graph: transformers sizes a new cache to the longest so far and Dynamo compiles one graph for the lengths that follow a longer one, so the cells of a slot are read from the cache tensors at each call. A region has one device graph at a time, and a call with another cache length makes the graph of that length | A graph per length would recompile for every prompt, and the program of a slot needs the cells for the plane geometry and the mask width. Reading the cells at the call keeps one aten graph for all lengths. One device graph per region keeps the device memory of the programs small; calls that alternate between lengths make the graph again each time. |
| SW-107 | The oracle of a cached step is the stateless full-mode run of the whole sequence: they give the same bits (the same q8_0 rows through the same attention kind). `TSR_TORCH_VERIFY` runs the reference executor on every cached call and compares the shadow with an independent quantizer of the host rows, before the call for the cells `[0, p0)` and after it for the cells the call wrote | The reference executor reads the history from the device, so it agrees with a stale shadow and cannot find it. The comparison with the host rows finds a shadow that the state machine wrongly trusts. The stateless run is the oracle that tells a wrong cached step from a different quantization. |
| SW-108 | A graph run moves its data in few transfers. The inputs are written in address order (positions, cell indices, mask summaries and f32 masks, then the input rows), and writes whose byte ranges touch go out as one transfer; a write of 64 KiB or more goes out on its own. For a graph with KV slots the out values are placed right after the inputs, as one block, and out values whose byte ranges touch are read in one transfer. When that plan does not fit the IO region, the graph is planned with every out value placed when its writer is reached, and that result or error stands; a graph without KV slots is always planned that way. The bytes moved for the inputs and the out values are the same as with one transfer per piece. | A decode step returns the new K and V rows of every layer, and a transfer has a fixed cost that does not depend on its size, so many small transfers cost more than the rows they carry. An out value is never released, so placing it early is valid, and the fallback keeps every plan that fits. A gap between two ranges is never written or read: memory that this open of the device did not write must not be read ([xrt-host.md](../xrt-host.md) §4.4). |
| SW-109 | FILL (0x22) is a kind of its own: a raw store of one f32 word with no source, built from existing operations (`SOP.MOVI` of the value, `VOP.SETC`, `ST`). It is not a SCALE by 0 and not a CPY from a line of zeros. llama.cpp clears the recurrent-state cell of a new sequence with an in-place `ggml_fill` of a view of the cache, and that cell holds what the sequence before it left, or what a card image download left in the DRAM. `FM(NaN, 0)` and `FM(inf, 0)` are NaN, so a multiplication keeps such content. A CPY with a source stride of 0 would repeat a line, but that line must hold the value in device memory that the host wrote in this open, and the host would keep one in every buffer. `VOP.SETC` copies the bits of the s register, so every value is exact, NaN payloads included. A destination above 4,096 lines is written as rows of 4,096 lines, with a record of its own for the rest: the ring budget bounds a row, and the state of one layer is 32,768 lines or more | The clearing must not depend on the old bytes, and no existing kind changes its revision. The record needs no memory beyond the destination. The writers and readers of a state cell are DMA records in one in-order queue; the op's dependencies matter for FILL only against a non-DMA writer. |
| SW-110 | The per-expert output scale of a MUL_MAT_ID is the node's operand src[3] (`ggml_mul_mat_id_ext`, llama.cpp's `ffn_down_exps.scale` of Gemma 4 26B-A4B). The record takes the table's address as its SCALE word, writes its own tensor, and no node follows it. Only an F32 vector of `n_expert` is lowered; a per-tensor scalar, `[n_out, n_expert]` and a scale for x (src[4]) are refused. The loader's weight-placement probe passes an unallocated scale of the file's shape, so the probe checks the shape, the strides and the raw-address rule, which accepts that tensor; a build resolves the table in the buffer it lives in (the weights buffer, where llama.cpp puts a scale beside its weight, or the compute buffer copy that the scheduler makes of a scale in host memory) | The scale goes where the weight goes, so a probe that refused an unallocated scale would load every `ffn_down_exps` into host memory, and a probe that skipped the scale would accept a record the build refuses. The firmware already applies `table[id]` after the dot product (SW-62), so the numerics do not change with the form of the graph. A scalar needs a table of `n_expert` words that the loader does not make; refusing it moves the weight to the CPU, the safe failure. |
| SW-111 | The pruned rows of a Gemma 4 model with shared KV layers (E2B, E4B) reach the device as the inputs the backend already lowers: the pruned masks carry the name `attn_inp_kq_mask_pruned` / `attn_inp_kq_mask_swa_pruned`, the pruned positions are an I32 graph input `inp_pos_pruned` that `llm_graph_input_gemma4_prune::set_input` writes from `ubatch->pos` at the kept rows, and the input of the output rows is named `inp_out_ids_pruned`, the name the token counter looks for (`out_ids`, one entry per output row). The change is `third_party/patches/0002-gemma4-prune-inputs.patch`; the backend itself has no rule for it | The backend summarizes a KQ mask by its name and reads ROPE positions from a graph input only (SW-15, SW-32). Without the patch the masks have no name and the positions are computed by a GET_ROWS, so FLASH_ATTN_EXT and ROPE of every shared layer would run on the CPU and the decode token would split into several launches. A rule in the backend for a computed position vector would be a second form of the same input; one name and one graph input keep one form. The patch changes no value that llama.cpp computes on the CPU: the rows kept, their positions and their masks are the same |
| SW-112 | The replay of llama.cpp's `rs_replay` (`GATED_DELTA_NET` with the pending operands, §7.11) is two records of the kind `GATED_DELTA_NET`: A over the `r` pending tokens with `Q` = `K` and a sink for its rows, then B over the new tokens; plans keyed by the value of `rs_rep_n`, read at every `graph_compute`; sinks in an area of the backend; A runs at the last gather of the pending rows when every node that fills, gathers or moves the state's cells is before it, else at the node. A new kind with the replay in one record (0x2C: the words of 0x2F, the pending rows and the count) is kept in reserve | No firmware, kind table, kind revision or ABI change. Each record is the per-token step of the K = 1 record with the state through DRAM as f32, so the pair is bit for bit one record over the tokens (SW-83). Two records keep the replay a unit of its own, whose inputs come from the previous step, so Tesseract Pivot can put it under the streaming of a matrix product (PV-17); one record would wait for the new tokens' `q`, `k` and `v` and keep the replay on the dependency chain. A new kind would save two state passes per layer and step and needs a Basis minor. |
| SW-113 | The replay conv window is `GET_ROWS` of the cell's history by `rs_rep_cols` (preload ids), `CONCAT` along dim 1 as two `CPY` records, the commit `CPY`, the `CONT` of the transposed window as a `CPY` into the device's channel rows, and `SSM_CONV` at revision 1 reading that tensor with `STATE_OUT` = `STATE_IN`. In replay mode `cache_r_l` has ggml's layout (`n_conv + n_pend` rows of `C`), so the device-owned layout of SW-68 applies without replay only | The `CONT` has to be a `CPY` of its own and the `SSM_CONV` must not read `cols`: the allocator frees `cols` after the `CONT` and may give its bytes to the `SSM_CONV`'s result, which the record would then read while it writes it. If the `SSM_CONV` taps are in another backend's memory (`-ot ssm_conv1d=CPU`), the `CONT` still lowers and the `SSM_CONV` does not, and the scheduler stops with a message that names the `CONT`; the taps belong in the Tesseract buffer. No kind or revision change. |
| SW-114 | `CPY` with dense rows: the rows after joining the dimensions that follow each other on each side, whole lines, a stride of its own per side; slices of dimensions 2 and 3 when no row length fits (at most 16); tried after the old rules fail | llama.cpp stores the pending rows of the replay as views whose dimensions do not nest (`v` heads against tokens, `g` and `beta` as one row). Without the rule the scheduler stops, because a view of a cache in a Tesseract buffer cannot move. The old rules go first, so the words of every copy they took are unchanged. |
| SW-115 | The replay takes the state after the `r` pending tokens from snapshot slots that the new tokens of the step before left (one `GATED_DELTA_NET` record per new token with `keep`, each writing its slot), instead of replaying them; the slots are used only when the backend can show that nothing but its own records wrote the cell since (same cell, no other writer in the graph, no non-keep step, no write of the buffer since, enough tokens), else record A of SW-112 runs | No firmware, kind or ABI change; the state after each token is what the K = 1 record writes, bit for bit the state record A computes from the cell (SW-83). The replay's vector work leaves the dependency chain, and what remains is a state copy that needs no vector unit. The cost is one more state pass per layer and step and `n_pend` states per layer in device memory. |
| SW-116 | ITCM budget of the production image: 120 KiB (122,880 B), with 8 KiB of the 128 KiB ITCM left as a margin (amends SW-75); `tsr-elf` takes 120 KiB as its default and the production image is stamped against it; test images stay stamped against the whole ITCM | The kinds that Qwen4's sparse attention and hyper-connections need do not fit the 3.4 KiB that SW-75 left. Sampling and debug formatting on the device, for which SW-75 kept 32 KiB, are not built. A larger ITCM would need a new image, and an image above 128 KiB would not run on the current cores. Code overlays from the OPL region come next if 120 KiB is not enough. |
| SW-117 | A float weight of two dimensions with fewer than 16 rows stays raw (the grouped-norm gammas `[n_embd, hc]` of Qwen4); a `MUL_MAT` that does use one converts it lazily, as it does for a 1D vector | A result row of fewer than 16 floats is less than a line: such a tensor is a gain table, not a projection. As a Q8_0 matrix of 4 rows it failed the raw-operand rule, so every grouped-norm `MUL` ran on the CPU, which read back values rounded to Q8_0. No weight of the other supported models has this shape. |
| SW-118 | `REPEAT` of `[n, 1, T]` to `[n, hc, T]` is hc `CPY` records, record s writing stream s of every token (destination rows hc rows apart); the result is a tensor of its own and n·4 a multiple of 64 | Qwen4's hyper-connection layers repeat the block output over the residual streams (80 combines, the first residual, the PLE value and the MTP embedding). A `CPY` with a source stride of 0 would be one record per token but is not an accepted form, and hc records are one per stream, independent of T. The MoE chain's `REPEAT` (`ne[0]` = 1) is the other shape. |
| SW-119 | `FLASH_ATTN_EXT` ignores `n_kv_max`, and its mask may be a `RESHAPE` of an F16 tensor (contract: AT-24) | `n_kv_max` only bounds the finite entries of a mask row, and ggml-cpu does not read it, so the dense masked attention is the same result. Qwen4's sparse attention hands the selection to the attention as such a view of a tensor that only the host makes (the device has no F16 tensor): the scheduler gives the device a copy of the view, a tensor of its own with the view's name, and the mask summary is made from it. |
| SW-120 | The PLE convolution of Qwen4 is one `SSM_CONV` record of d_conv 10 with taps `W'[3 k] = w[k]` and zero between; `D_CONV_MAX` is 10 and the planner bounds T by the record's d_conv; every reader of the limit takes d_conv 9 and 10 (the taps detection, the loader's probe, the conv window, the replay window); the state `CPY` of a conv group is accepted only with its group; the result goes through the device scratch when it lies over the window | An existing, tested kind does the work in one record where the chain of the graph is a dozen nodes. The planner's old bound used the largest d_conv for every record. The window is dead for ggml-alloc after the `IM2COL`, so the record's result may overlap it, which the builder checks on the addresses. A conv `CPY` accepted before its group could be matched left a state copy that no record had written the window for. Cases at d_conv 9 and 10 stand at each reader (`test_qwen4_host`, `test_conv_replay_group`, `fw_gdn_*`, `ggml_tesseract_qwen4_*`). |
| SW-121 | Patch `0003-qwen4-host-indexer.patch`: the indexer cache of a k-pool model lives on the layers' device only if that device supports the `SET_ROWS` of the pooled key into the second half of a cache row (a probe with the cache's own name, type and shape in a buffer of no bytes), else in host memory; and llama.cpp keeps the fused top-k mask on the CPU when the device has no kernel for it | A cache tensor that llama.cpp allocates on the device is pre-allocated: a node that writes it and that no backend takes stops the scheduler, whatever the node's own device is. The probe keeps every refusal known at context creation (a q8_0 cache is required, one stream, the kinds in the image) on the CPU instead of an abort. The fused top-k mask on the CPU is one node where the unfused chain is about 22 that the scheduler scatters over both devices. |
| SW-122 | HC_MIX (0x23) and HC_POST (0x24) are kinds of their own, one record for the hyper-connection mixer chain (8 to 13 records of existing kinds) and for the combine. The mixer has the FULL form (with the inject words), the HEAD form and the PRE_ONLY form (the DSV4_HC_PRE node alone); the combine has the POST form for a node whose weights are given. The sum over the streams is `((((+0 + p_0) + p_1) + ...) × 1/hc` in FULL and PRE_ONLY, the order of ggml-cpu, and `(p_0 + p_1) + ...` in HEAD, the order of the decomposed final mixer. The up matrix is one MVM of `hc n_embd` rows. The kinds start at revision 1. | The mixer and the combine are 81 and 80 chains per token, each of 8 to 13 records of the older kinds and now one record. The sign of an all-zero sum is the one corner where FULL and the decomposed graph differ (the sum of four -0 is -0 in HEAD and +0 in FULL and PRE_ONLY, as in ggml-cpu). The weights' rows are spread over the channels by the row count of one MVM, so the up matrix cannot be four MVMs of a stream's rows. |
| SW-123 | PLE_GATE (0x27) is one kind for the gate chain of the per-layer embedding: the sign is `MIN(MAX(FM(s, 2^127), -1), 1)` (a normal s gives at least 2 in magnitude, a zero or subnormal s gives 0), |s| is `MAX(s, FM(s, -1))` (the VU has no ABS), the floor is `MAX(|s|, CLAMP_MIN)`, and the value is read once per token and multiplied by the gate of every stream (the record does not take the REPEAT, whose result it reads) | The chain is 10 records per layer, and the stream dot product, the root and the sigmoid are the VU's. The VU has no ABS and no MINC / MAXC, so the sign and the absolute value are spelled out with SOP ops on the stream gates. The REPEAT stays a node of its own: llama.cpp's scheduler may split the graph between the REPEAT and the gate, and the record then still finds the value in memory. |
| SW-124 | The index cache `cache_idx_k_l<n>` (E = 256: raw 128 \| pooled 128) is two device planes of E = 128 per stream: RAW in the V layout, so ATTPV forms the pool's mean, and MEM in the K layout with the pooled key at all four member cells, so ATTQK gives one score per cell that lines up with the attention K / V groups. 2 x 136 bytes per cell, as ggml's 272. `tsr-kvbuf` converts per half on get / set / fill (a half-row that is only partly covered is read, patched and written back). The raw half is byte-identical to the CPU's; the pooled half differs at the non-representative cells of a pool (the CPU keeps the pooled key at the last member only, llama.cpp reads it there and re-pools every pool after a state read), an exception to AT §4.6 recorded as AT-23 | No pool ordinals on the device, no rebuild launch with several sequences, and the VU builds the mask per cell. The state files of a device and a CPU context load into each other because llama.cpp re-pools after a state read |
| SW-125 | QSA_SCORE (0x25): the raw store, the pooling and the scores of one layer in one record (§7.5). A member's raw key comes from its own ATTPV with the weight 1.0 (exact up to the pair of block scales of a slice) and the four keys are added in the CPU's order and scaled by 1/4, so the mean does not depend on how the members lie in the groups; a single ATTPV with weight 1/4 over the four members would round once and depend on whether the pool spans two groups. New-pool lists are device tensors of any length (padding entries, four equal cells, are skipped), the descriptor and the cells of the tokens are preload entries. The score needs T <= T_MAX; with POOL_ONLY or SKIP_SCORE any T, and the preload entry of the descriptor is its header, because the record does not read it (a record that scores with a shorter descriptor entry than T rows is refused). The cell indices of the tokens are a preload entry of 8 bytes a token, so the backend lowers the pool-only form of a ubatch of more than 2,000 tokens as records of at most 2,000 tokens, the stores first and the pooling in the last (`TSR_TEST_QSA_CHUNK` takes a smaller chunk for a test). Planners accept the shapes of the two graphs llama.cpp reserves (n_new = n_pool_max at T = n_seq_max and at T = n_ubatch). The backend takes a layer in the full form for at most T_MAX tokens and in the pool-only form (the stores and the pooling on the device, the score and the selection on the CPU) for more; the CPU's score reads the pooled keys that the host gathers from the cache after the launch (§7.13) | The pooled key is as close to the CPU's as the quantized raw keys allow and layout independent; an ubatch with many new pools (a re-pool after a state read) costs ten ops per pool and stays correct |
| SW-126 | QSA_SELECT (0x26) semantics: candidates are the visible pools whose score is not NaN (QSA_SCORE rectifies, so a score is >= +0 or NaN), kept = min(K, candidates) largest, at the K-th value the smaller pool first, mask +0.0 / -inf; a NaN score is never kept (the VU's MIN(NaN, 0) = 0 would keep it, so the RISC-V corrects it); with nv <= K every pool is kept without reading a score. How the K-th value is found does not change the result (SW-140). The host builds the descriptor (`tsr_qsa_build`, which also refuses a ubatch whose IMROPE positions of the new pools differ between the sections 0 to 2, because QSA_SCORE rotates the pooled key with the first) and the FLASH_ATTN mask summary: FAST (one run [a, a + 4 nv + n_tail) per row) when every row is LINEAR with nv <= K, else GENERAL with QSA_SELECT's mask as its f32 copy. The backend makes both before every launch from the inputs that llama.cpp wrote, into one device area that the layers share, and the FLASH_ATTN of the layer reads them there. Patch 0004 names the inputs of the k-pool indexer (`kpool_*`), so that `supports_op` knows the positions of the pooled key; patch 0003's probe answers yes only for a context whose worst shapes plan (§7.13) and whose attention rotation is off (with the rotation on, its CPU products split the indexer's nodes over two splits, so the cache stays in host memory) | The set is exact over the device scores; against ggml-cpu it differs at near ties and where the K-th value is tied (partial_sort's choice is unspecified). The device selection is for T <= T_MAX with several pools to read; the general path (rows that are not consecutive cells) reads the pool lists |
| SW-127 | The mixer and the combine of Qwen4 are groups at any token count. For more than one token the HC_MIX record writes the inject words of token t as line t of a device area of the backend's (the hyper-connection area, two lines per token of the largest graph), HC_POST reads them there, and the crop of the last layer (a GET_ROWS of the inject view by the output ids) is a GET_ROWS record that picks the rows into the lines after them; the product tensor is not written. The SILU of the lo view, the SIGMOID of the inject source and the DSV4_HC_POST of their weights are accepted by `supports_op` through their producers when HC_MIX and HC_POST are both in the image, and refused otherwise. SCALE takes the rows of UNARY, and UNARY and SCALE take rows of joined leading dimensions (the beta and z views of a Gated DeltaNet layer). No kind changes: the records already had a token count and an inject stride, so there is no kind revision. The logits of a Qwen4 prefill ubatch, a verification of a draft and a ubatch of several sequences are not those of the lowering before this decision: the combine rounds twice (HC_POST) and the SILU and SIGMOID of the mixer are the device's, as at decode; `TSR_KINDS=all,-HC_POST` gives the old bits. The rows move at the level of a rounding, and where a near tie decides a pool of the indexer they move more. The models of the README do not move. A member accepted by its producers is planned when its group is lowered at `graph_compute`; a model whose mixer the planners refuse (a weight type or an `n_lo` they cannot plan) stops the backend there with the message of the group, as the members of the PLE chain do, where at one token the same shapes fall back to the CPU; the shapes of Qwen4 (2048, 4, 256 in Q4_K or Q8_0) plan. The area is replaced by a larger one, with a placement epoch bump, when a graph needs more lines than it has (floor 64 KiB: 512 tokens); `TSR_TEST_HC_STEP_KIB` makes the floor and the step smaller for the tests | The product's rows are 1,040 bytes apart for the real shapes (N_DOWN 260), so a view of them cannot be read in whole lines, and the chains split the graph at every layer of a prefill ubatch (about six splits for each). One line per token is what HC_POST reads, and the area is not a tensor of the graph, because ggml-alloc frees the product after its last reader and may reuse the memory before the combine's record runs. The two kinds are tied in `supports_op` because a CPU that read the product of a mixer that wrote lines instead would read nothing. The beta and z views are rows of H and H d values a projection row apart: the 64-byte rule holds for the joined rows. |
| SW-128 | A plan is kept when its build converted weights lazily. It records each conversion it addressed: the key of the conversion, its heap offset, the source buffer and the generation of that buffer the conversion was made from. A hit runs only while every conversion is still in the table at that offset, made from that generation, and the source buffer has not been written since | A weight that the loader leaves raw (a 1-D float tensor read as one row, `ffn_gate_inp_shexp`) is converted at the first graph that uses it and found in the table afterwards. The plan named the weight's heap offset only, so it was rebuilt for every launch: Qwen4's decode graph of 5,400 nodes, the lowering of which is the largest host cost of a step, never hit the cache. Every write to a buffer moves its generation (host writes, device writes of lists), so a weight written again ends the plan, which is what rebuilding every time did. Only the bytes of a weight buffer are kept this way: a conversion whose source is in a compute buffer (a tensor that a list of the graph may produce, so that its generation says nothing about what the next launch converts) still ends the cache, as does a staged MUL_MAT, which moves host data between launches. Case: `run_raw_weight_plan_cache` in `test-ggml-tesseract` (a hit twice, a build and a hit after the weight is written, a plan built after another graph converted the weight, the results bit-identical to the reference each time) and `run_src0_from_device_chain` (a conversion whose source a list of the graph produces, with nothing writing its buffer after the conversion: not kept) |
| SW-129 | The matchers of the builder and of the indexer region answer "where is this node", "who reads this tensor (through views)" and "which node uses this one first" from an index of the graph while a `tsr_graph_scope` lives on the thread (`tsr-graph-index.{h,cpp}`): a hash of the nodes and the readers of every tensor in node order, built once. Without a scope they scan the graph. The answers are the same. The fusion pass and Tesseract Pivot's analysis hold a scope; the nodes of the graph do not change while it lives | Each match scanned the whole graph several times: the 160 hyper-connection matches of a Qwen4 decode graph and its 10 indexer regions took most of the time of the fusion pass and of Pivot's analysis, quadratic in the node count. A scope keeps the matchers' code and their answers, and costs one pass over the nodes. `test_graph_index` compares every matcher on Gemma, Qwen, hyper-connection, indexer and replay graphs with and without a scope |
| SW-130 | The merged qkvz weight of a Gated DeltaNet layer (`blk.N.attn_qkv_gate.weight`, rows `[qkv \| z]`) is stored at upload in two blocks, the qkv rows and the z rows, each symmetric-allocated over the channels (the first block's rows are the channels of the layer's `ssm_conv1d`; `split_rows` of the weight record), and a `MUL_MAT` of it is two records, one per block, each writing its rows of every token's row of y (the rule of SW-88). Both blocks are deferred (`MUL_MAT_BEGIN`, SW-92), so the builder emits the END of the qkv block in front of its first reader and the END of the z block in front of the first reader of z, behind the recurrence. `TSR_QKVZ_SPLIT=1` (the default) does this, `2` lowers the z block as a plain `MUL_MAT`, `0` keeps the weight whole; a z block of fewer than `TSR_QKVZ_SPLIT_MIN_KIB` KiB (1,024 by default) is not split | The weight rows of a product stream only on the channels that hold them (R = ⌈N / C⌉ rows per channel). In one tensor of 12,288 rows the z rows lie on two channels, so a product of the qkv rows alone takes as long as the whole tensor, and z cannot run as a product of its own. Two blocks give each product all four channels, and the z product's stream then runs under the convolution and the recurrence. The z stream shares channel 0 with the recurrence's state traffic, which the simulator does not model; the knob lets a card run compare the layouts. A small z block hides less than the second record costs the control core, so a small model keeps the weight whole. A row of y does not depend on the other rows, so the bits are those of the whole weight |
| SW-131 | A SSM_CONV channel tile of at least 384 lines loads tap k and state row k as a pair and the op of tap k depends on the last LD it reads (the state row `k + T - 1`, or the token row `k + T - d_conv`), not on the last LD of the tile; a smaller tile loads the taps, the state rows and the token rows in turn, and its first op waits for the last LD | The first products and sums run while the later taps and rows load. The pairs do not pay in a small tile, where the per-tap dependencies cost more than the overlap gains (the tile of 48 lines of the tiny Qwen3.5 model); every model of a real size has a tile of 384 lines or more. The ops, their operands and their order are those of before |
| SW-135 | The selection's scan has a raw-bits fast reject against the k-th key and one insertion function | The scan was most of the time of a routing record because every word computed its key and the insertion loop moved three arrays. A raw compare rejects most words at two instructions, the key is computed only above the threshold, and the table holds keys and indices; the order of equal keys is that of the plain scan by construction (SW-135 text) |
| SW-136 | MUL_MAT_ID FOLD: the weights and the sum of the slots in the down record for one token | The MUL by the weights and the k - 1 ADD records were serial records after the last MVM; the VU does the work under the next MVM, and FA and FM are the ops the records use, so the bits are unchanged. The flag reuses DST_STRIDE (unused at T = 1 in this form) so the record keeps its 17 words and no kind or ABI changes |
| SW-137 | The ids of a launch's single-token MUL_MAT_ID records are read once per MOE_ROUTE epoch | Three records per layer join on the same ids, each waiting for a DMA before the MVM unit gets its first address. The launch's context is the one place that every launch starts empty, so a host write between launches, a replay, a snapshot restore and a fallback need no rule; only MOE_ROUTE writes ids inside a launch, and each record of it is an epoch |
| SW-140 | QSA_SELECT finds the K-th value of a LINEAR row of at least 512 pools (and of K below 32,768) by a sample and a band, in DTCM, and keeps the radix as the fallback. The sample has S keys at a fractional stride (S = 128 below 2,048 pools, 256 below 5,000, 512 below 20,000, else 1,024; a key is the score's bits shifted left once, a NaN counts as 0). It is partly ordered by Wirth's selection with a median of three and a work budget. With r = K S / nv and m three standard deviations of the sample's count plus one, the keys at the ranks r - m and r + m bound the band. One pass over the pools counts the keys above the band and the NaN scores and stores the band's keys (at most 1,024); the K-th value is the (K - count)-th largest key of the band. The band is taken only when more than K pools have a score and count < K <= count + band (a row of at most K scores is the radix's, which keeps them all); otherwise, when it overflows, or when a selection runs out of budget, the radix runs on the row. The result (tau, the ties taken, the number of tied pools, the NaN count) is the same as the radix's for every row, so the mask and the kind revision do not change. The record no longer loads the group maxima, and the radix has no group bound. A row that is not LINEAR, or with fewer than 512 pools, takes the radix | The radix reads every pool four times at about 16 instructions a read, and the group bound saves reads only when the scores cluster in groups. The sample only chooses the bounds, the counts prove the band, so a sample that misleads (a periodic row, ties wider than the band) costs the fallback and never a wrong set. The band lives in a static DTCM array: the SPM window of the ring block is read through a line buffer that any store invalidates (CC §10.5), so a band kept there would cost a bridge access per entry. The array is 4 KiB of the free DTCM, outside the 8 KiB stack. Tests: `fw_qsa_rv_select` (rows of every distribution that the band meets: periodic, unbalanced, NaN heavy, ties wider and narrower than the band, all equal, the four sample sizes at their limits) against `qsa_ref.cpp` and the brute-force top-K |
| SW-141 | `TSR_SIM_CARD=k4dual` and `k4qpipe` set the memory rate of the MVM cycle model to 1.4 weight beats per cycle and channel unless `TSR_SIM_MEM_RATE` is set; `k4full` and the plain simulator keep the unbounded memory | The card delivers about 1.4 weight beats per cycle and channel over both ports of a stream; with the unbounded memory the simulator runs MVMs fast, and an order that overlaps work with an MVM looks better than it is. Results never depend on the rate. The tests that hold cycle counts of the card configuration check ratios and sums, or set the rate themselves |
| SW-142 | HC_MIX: the first RED.SUMSQ of a tile depends on the load of `x` and the first VOP.MULCB on the load of the norm weight | The sum of squares reads `x` alone, so it can run while the weight loads. The DMA queue is in order, so one ticket per load implies the earlier loads. The same ops in the same order: the results do not change |
| SW-143 | The profile report skips a launch that has no dumped plan (plan 0, the chunk of a staged prefill) when it groups the launches by plan | The dump's launch log has such launches between the launches of a prefill; the report's table of launch groups indexed their plan and stopped |
| SW-144 | R9 also QCLEARs when `ISSUE_PIDX` is 2^24 or more past its value before the runtime's last QCLEAR (boot or R9); a launch pushes fewer than 2^27 - 2^24 entries, and the runtime logs one that does not | The dispatcher's clause "pushed before the last QCLEAR" is wrong for a ticket more than 2^27 pushes past its unit's clear point (CC §8.3), and only a QCLEAR moves the clear point. A long process that never has an error would otherwise poison the next op with a fresh dependency (BAD_DEP, ERR_INFO 0). The push index counts every ticketed push, so it is at least each unit's count since its clear; it is read before the QCLEAR is pushed, so it is never newer than the real clear point, and a QCLEAR that a kernel pushes inside a launch (`replay`, `selftest`) only moves the real point later. The condition depends on pushes, not on time, and a launch's pushes are a function of its inputs, so the QCLEAR sits at the same place in the push order under every schedule (SW-4, SW-30). It costs one control-window read and one compare per launch and, in a long run, one SYNC push every 2^24 pushes with the queues idle. No output changes. Tests: `sim_queue` (the rule of the oracle at the boundary), `fw_kernels_moe_rv_aging` (the real image: the counters aged and started by the simulator's internal test hooks, `tsr_sim_int.h`), `sim_aging_slow` |
| SW-145 | A DFlash drafter takes the target's layer inputs through host copies on the device: llama.cpp checks, when it allocates the layer input buffer, that a backend of the target context can run the `SET_ROWS` that fills it (patch 0005) | The device runs a `SET_ROWS` only into a KV cache (R1), so with the buffer in device memory the scheduler stopped on the first target graph, and a drafter on the device aborted the server in its default configuration. The check asks the backends the scheduler's own question (supports the buffer type and the op) of the node the graph builds, so it needs no knowledge of Tesseract and keeps the buffer on the backends that can write it (the CPU). A `SET_ROWS` into a plain device tensor would be a new record kind (a kind revision, a MINOR change); the host copies leave every result as it is |

---

## 14. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| `tsr_rv` diverges from Ibex in a corner (CSR WARL, misaligned split, interrupt timing) | sim and card differ in firmware behavior | Spike signatures and random lockstep; RVFI lockstep in the full-system bench; the timing rule makes timing differences harmless |
| Host hazard analysis misses a dependency | racy op lists; card results differ from sim | race detector `fatal` on every ctest graph; 8 schedules; executor mutation tests; the `SERIAL` flag and DB's serial mode for bisecting on the card |
| The RISC-V cannot stay ahead on small models (SPM-window reads of op records) | the MVM waits for issue | compact pre-resolved records (at most 1 slot for most kinds); the line-buffered SPM alias; `TRACE_MARK` records and `MVM_EMPTY` to see it |
| llama.cpp graph features outside supports_op (rotation, context shift, new ops after a pin bump) | extra splits or scheduler aborts | R1–R10 checked in the graph ctests with `GGML_SCHED_DEBUG`; rotation off by default; clear errors for unsupported KV operations |
| GELU16 cannot reproduce the CPU's libm `tanhf` table entries exactly | a residual fp16-ulp difference on some GEGLU elements | `ref_math_gelu16` (target of VU §6.5) and the Gemma 4 KL with and without `GGML_GELU_FP16` |
| Toolchain availability (xPack multilib, Spike build dependencies) | blocks the firmware build | the libgcc fallback multilib; Clang + conda as a second route; Spike optional for the build, needed only for `rv_*` tests |
| Simulator speed for large models with RV interpretation | slow tests on sim | fast-forward; race detector off by default; `TSR_SIM_THREADS`; short prompts for the sim identity runs |
| Log ring full during long kernels | lost diagnostics | whole-record drop with counters; host drains during waits; levels; BLOCK mode |
| Composite-kernel sequence changes after baselines | KL baselines silently stale | sequence documented per kernel; a kind revision (§6.9) forces a new baseline |
