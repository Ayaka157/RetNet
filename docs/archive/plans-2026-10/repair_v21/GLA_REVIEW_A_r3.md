# GLA_REVIEW_A_r3 — final verification of GLA_PLAN_v3

Reviewer A, round 3 (final verification). Inputs: `GLA_PLAN_v3.md` (= `GLA_PLAN.md`, the final
record), `GLA_RESPONSE_r2.md`, delivered code (`gla_kernel.py`, `gla_convert.py`, `gla_train_patch.py`,
`gla_bench.py`, `gla_probe.py`, `gla_tests.py`), and my own measurements. No GPU runs; no cloud spend.
Independence kept: I have not read `GLA_REVIEW_B_*`.

**Status: FINAL — A FINAL: APPROVE (v3.2).** The two Step-0p items in §2 were delivered in v3.1
(`GateStatCheck` + T13; `GLA_CORE_LR`/`GLA_GATE_LR` readers + exports + T14), and the GC1
false-fail calibration was fixed in v3.2 (relative decay bound + T13b; training-path fp32 pin
`pin_gates_fp32`/`assert_gates_fp32` + T15). Re-ran on CPU: `gla_tests.py` **16/16 pass**;
`gla_train_patch.py --selftest` passes. One **non-blocking documentation note**: §4/§6/R5 still
state the absolute "max decay ≤ 0.999" while the delivered callback uses the correct relative bound
`dec ≤ max(0.999, init_dec + 0.002)` (design-γ revived heads are exempt) — sync the plan text when
convenient; code behaviour is the verified one. C1, C4, C5 verified closed; C2/C3 closed.

## 1. The five closures — verified

**C1 (rung-by-rung early stop) — CLOSED.** §4/§7 now run R1 = 763 steps (`tasks/gla_r1.json` +
763-step plan, core absolute LR 0, gates 2e-4) → in-run eval → `plan_eval --ctx-ablation` → if the
Δ_marginal delta vs C-end is < +0.02 CFE, stop and revert (≈¥5.3); R2 = a *separate* 763-step run
(100 M total, core 5e-6) only after the trend gate; R3 = a third run (150 M, core 2e-6, gates 1e-4)
only under the GC5/underspend rule. There is no 2,289-step run before the 50 M decision; the default
100 M worst case (≈¥9.5) is inside the full-repair GLA cap ¥11.86. ✓ (I re-added the cost rows:
R1 stop-and-adopt 5.68–5.93, R2 8.99–9.49, R3 12.31–13.06; revert rows 5.18–5.43 / 8.49–8.99 /
11.81–12.56 — all match v3's table within ¥0.05.)

**C2 (executable P8 patches) — CLOSED except R2 below.** (i) Step 0p copies `gla_kernel.py` and
`gla_train_patch.py` into `retnet_hf/`, so `from .gla_kernel import …` resolves ✓. (ii) Absolute
`lr_abs` per group is implemented (`build_param_groups`, `apply_lr_abs`, `pre_spend_lr_check`), and
the patched `_set_lr` honours `lr_abs` before the plan LR — the 5e-6 gate-collapse bug is impossible
in the module ✓ (but see R2: the per-rung values are not sourced yet). (iii) `FreezeCoreUntil` binds
the trainer by reference and never reads callback kwargs (transformers 4.57 calls
`on_step_begin(args, state, control)`) ✓ — T10 passes. (iv) `gla_convert.pin_gates_fp32` + `load_gla`
keep gates fp32 after a bf16 load ✓ — T11/T12 pass. (v) gate LR via `GLA_GATE_LR` env is a valid
alternative to a CLI flag ✓ (but needs the per-rung exports — R2).
`gla_train_patch.py --selftest` now passes (re-ran: `[selftest] absolute gate LR + freeze-callback-
no-kwargs OK`); `gla_tests.py` = 13/13 pass (re-ran).

**C3 (probe/gate commands) — CLOSED except R1 below.** (a) GC0c uses `tasks/gla_probe.json`, a
100-step config/plan (not the non-existent `--max_steps`) ✓. (b) GC1's 10/20 M gate-stat check is
*scheduled* in §4/§6 via "P8.5 callback at steps 152/305", but the callback has no delivered code —
this is R1. (c) GC0b is paired (C-end then converted, same 2-window/file subset) ✓. (d) GC5 asserts
the printed key count = 425 (365 + 3 gate tensors/layer × 20) ✓.

**C4 (arithmetic) — CLOSED.** Repair GPU-h **16.868** (not 17.23); combined GPU-billed 17.66 h ⇒
¥246.7 + staging 0.49 = **¥247.2 ≤ ¥248**; elapsed wall 19.7–20.0 h with the 20.5 h combined wall
stop (definitions stated) ✓. Overrun line: cap at repair ¥241.19 is ¥6.81 and R1 (worst ¥5.93) fits
at any p∈[2,15 %], R2/R3 defer ✓. §9 #4 = ¥22.1–31.6 ✓; §9 #2/#6 rewritten with clean per-rung
arithmetic ✓. E[spend] = `.15·5.8 + .10·9.25 + .05·12.7 + .70·5.3` = **6.07** ✓ and
P(pass|continue)=1.0 is stated ✓.

**C5 (minor) — CLOSED.** Delivered G=1 kernel keeps `T @ U_flat` with a data-dependent per-batch T;
the grouped `einsum("bhgnm,bhmgk->bhngk")` belongs only to the non-delivered G>1 path ✓. fp32 mask
memory corrected to **23 MB/layer, 462 MB/model** (≈0.9–1.4 GB with temporaries) ✓. `min_free_gb=30`
+ explicit pre-ladder cleanup ✓. Task/plan JSONs are a numbered Step 2 with exact content ✓. Each
rung has its own plan JSON ✓. P(pass|continue) stated ✓. The repair runbook's shutdown is explicitly
deferred until the GLA addendum completes ✓.

## 2. Remaining items (must be in the plan/files before Step 0p ends; both CPU-checkable)

**R1 — P8.5 gate-stat callback is not delivered.** GC1 at steps 152/305 depends on it; v3 line 281
mentions it only as a Step-0p comment, and `gla_train_patch.py` contains no such callback (no
`GateStat`/median-Δb code in any delivered `gla_*.py`). Required: ~20-line `GateStatCheck` callback in
`gla_train_patch.py` computing `|median Δb|` vs the conversion init and max decay at steps 152/305,
logging and hard-failing the GC1 bounds, plus a CPU test (T13) with a fake optimizer/model.

**R2 — per-rung LR values have no source.** `build_param_groups(..., core_lr=None)` requires the
absolute core LR (0 / 5e-6 / 2e-6), and R3 needs gate 1e-4; but the task-JSON keys `core_lr`/`gate_lr`
are not forwarded by `run_task.py`/`train.py`, there is no `GLA_CORE_LR` env reader, and runbook
Steps 4–6 export no `GLA_GATE_LR`. As written P8.2's `gla_gate_lr`/`core_lr` are undefined, or (with
defaults) R1's core follows the plan LR 5e-6 instead of 0 (core drift — breaks the main-goal
protection) and R3's gates train at 2e-4 instead of 1e-4. Required: add `GLA_CORE_LR` (and per-rung
`GLA_GATE_LR`) env readers + the export lines in Steps 4–6 (or forward the JSON keys), and have the
pre-spend print at steps 1/3/764 cover both groups.

## 3. Independent numbers I stand behind (unchanged)

Kernel (3070, bf16, seq 2048, C=128, B=1, fwd+bwd, exclusive): baseline 2.265–2.330 ms/layer;
planner GLA-S 3.884–3.924 (+67–73 %); end-to-end 301.5 ms, attention share 15.0–15.5 % ⇒ derived
all-layer +10.3 %, last-4 +2.1 %; corrected vectorised G=8 16.928 (+647 %, not delivered); constant-
gate equivalence 9.8e-4 bf16; gradient equivalence dq 8.5e-3/dk 4.2e-3/dv 4.2e-3 rel (bf16 level).
Conversion: fp32 real-token `max|Δlogits|` 5.34e-5; bf16 criterion loss delta **+2.53e-4 nat** over
10 real windows (per-file −3.6e-4…+9.1e-4). Params: 229,240 (0.0455 %); last-4 45,848; G=8 256,960;
per-channel 478,720; full 39,677,440. Gate init: W2 grads nonzero, W1 exactly 0 (LoRA-style cascade).
Costs/limits: cap 11.86; R1 ≈5.7–5.9; R2 ≈9.0–9.5; R3 ≈12.3–13.1; E[spend] ≈6.1; P(success) 0.30
(assumption, honest).

## 4. Sign-off

**Reviewer A: A FINAL: APPROVE (v3.2).** Evidence at sign-off: `gla_tests.py` **16/16 pass** on CPU
(including T9/T14 absolute rung LRs and env wiring, T10 freeze callback without kwargs, T11/T12/T15
fp32 gates on the bf16 training path, **T13/T13b** GC1 callback pass-at-init/fail-on-drift and the
design-γ relative bound); `gla_train_patch.py --selftest` passes; `gla_convert.py --check`,
`--selftest`, runbook Step 0p/2/4–6 with env exports and the delivered `GateStatCheck` verified by
reading the code; C1–C5 closures verified against v3.1/v3.2. No cloud spend was made by me; no GPU
runs this round. Residual limits (unchanged, accepted): GLA-S is not full per-channel GLA (additional
goal partially met), P(success)≈0.30 is an assumption, the 2-card compiled kernel penalty is measured
only at execution (GC0c), the GLA export is training/chunkwise-eval only, and 2-rank DDP freeze is a
paid-instance smoke. One non-blocking doc note: sync the plan's absolute "max decay ≤ 0.999" wording
to the delivered relative bound (`max(0.999, init_dec + 0.002)`).
