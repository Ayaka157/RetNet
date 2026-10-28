# CODING_FINAL — code complete; the executing agent only trains

Written by the Lead, 2026-10-25. Same team (`planner`, `reviewer-a`, `reviewer-b`). **No cloud
spend; all verification was local/free (RTX 3070, CPU).** The planning round is closed; the coding
round is closed; the next agent executes training against this tree.

## 1. Verdict

**CODE COMPLETE — both independent reviewers signed the final tree.**

| role | verdict | evidence |
|---|---|---|
| Reviewer A | **A FINAL: APPROVE (coding)** | `CODING_REVIEW_A.md` (final hashes, B-A1 re-measured, 504 M identity) |
| Reviewer B | **B FINAL: APPROVE (coding)** | `CODING_REVIEW_B.md` (final hashes, five probes, B-CODING-1 corruption test) |
| Planner | complete | `CODING_LOG.md` §1–§9 (diff summary, tests, hashes) |
| Lead | **ACCEPTS** | this file; `CODE_BASE.md` pinned |

Both reviewers re-ran the suites themselves; the code is not accepted on the planner's word.

## 2. What is in the tree (applied, not prose)

- `retnet_hf/train.py` — P0 manifest preflight (revived + dead-shell gated, bit-zero regions,
  `nonzero_at_rest`), P2 `GammaGuard(model)`, P3 1,920-slab DDP-safe `SlabAudit` (`os._exit(3)`),
  P8.2 GLA-aware load (`from_pretrained(dtype=bf16)` → `reload_gates_fp32` → step-1 asserts),
  absolute-LR optimizer groups (`core_decay` wd .1 / `core_no_decay` wd 0 / `gate` wd 0), pre-spend
  checks at steps 1/3/764, `GateStatCheck(152,305)`, optional `FreezeCoreUntil`.
- `retnet_hf/plan.py` — P8.3 `_set_lr` honors `lr_abs`; `ImportError`-only fallback; ordinary groups
  keep exactly the plan LR.
- `retnet_hf/modeling_retnet.py` — P8.1 `gla_rank/gla_groups/gla_layers`, registered fp32
  `HeadGate` (`W2=0`, `b=log γ` preserved through `_init_weights`), chunkwise routing through
  `gla_chunkwise`; `gla_rank=0` bit-identical to clean `f378a1d`.
- `retnet_hf/gla_kernel.py`, `retnet_hf/gla_train_patch.py` — byte-identical to `scripts/repair/`.
- `scripts/repair/plan_eval.py` — GLA gate pin + **approved** ctx-ablation P=512 arm
  (`x[1536:]`, 256 context); the drifted 768-token arm is gone.
- `scripts/repair/gla_convert.py` — non-vacuous GC0a: explicit scalar reference; corrupted-gate copy
  fails.
- 15 `tasks/*.json` — repair run 1/2, P0.5 rev/ctl, GLA probe/r1/r2/r3 + plans; sums 85,000 /
  4,000 / 3×763; parsed by the real loaders.
- `tests/test_plan_integration.py` — 10 integration checks; full suite **66 passed**.

## 3. Key blockers found and closed during the review

1. **GC0a was vacuous.** `gla_convert.check()` built the "base" from the converted dir; with P8.1 it
   built gates in the base too (GLA-vs-GLA). A corrupted gate copy still passed. Fixed with an
   explicit scalar reference, chunkwise both sides, vocab-sized ids; negative test added. Real
   504 M: clean **1.526e-5** (A) / **1.621e-5** (Lead); corrupted copy **6.813e-2 → fail (rc≠0)**.
2. **Offline eval loaded bf16 gates.** `plan_eval` did not pin gates fp32; GC0b/GC2/GC3 would have
   measured the bf16-gate model. Fixed: `load_model` reloads/pins fp32 gates for `gla_rank>0`.
3. **Ctx-ablation arm drift (B-A1).** The P=512 arm was a 768-token pass (512 context) instead of the
   approved 512-token pass (256 context); `delta_marginal` read −0.0011 instead of the published
   −0.0127. Fixed; A re-measured **−0.0153** CFE / **+0.0181** wiki; `delta_ablate`
   +0.25432/+0.19840; the published-baseline test is tightened and the arm geometry is pinned.
4. **LR plumbing was 40× slow** in the plan's own patch; absolute `lr_abs` groups + pre-spend checks
   at steps 1/3/764; gates 2e-4/1e-4, core 0/5e-6/2e-6; 1-D core params wd=0 (repair
   `--no_decay_1d` preserved).
5. **GC1 false-fail on design-γ heads** (γ≈0.999999): decay bound is relative to init; T13b.

## 4. Execution boundary — what the next agent does and does not do

**Does:** verify `CODE_BASE.md` (hashes/tests), stage data, run P0, P0.5, R1, R2, exports, optional
GLA-S ladder, report at each gate. **Does not:** write/modify code, apply patches, edit task JSONs,
or touch `20261024_Submit_pre-audit/` / `20261024_verification/`. The step-by-step is
`EXECUTION_CHECKLIST.md`; the end-to-end plan is `FULL_TRAINING_PLAN.md`; the authoritative code
state is `CODE_BASE.md`.

**Residual limits (not code defects):** no 2-rank DDP / paid-instance run locally (the first-paid-hour
smoke covers the callbacks); GLA-S quality remains P(success)≈0.30 and is measured by the pilot's
50 M/100 M gates; the additional goal is partially met (scalar, not full per-channel GLA).

## 5. Files

| file | role |
|---|---|
| `CODE_BASE.md` | applied code, hashes, real 504 M checks, pre-flight |
| `FULL_TRAINING_PLAN.md` | end-to-end execution plan (repair + GLA-S) |
| `EXECUTION_CHECKLIST.md` | run sheet |
| `PLAN.md`, `GLA_PLAN.md` | detailed approved plans |
| `CODING_LOG.md` | diff summary, tests, hashes, fix rounds |
| `CODING_REVIEW_A.md`, `CODING_REVIEW_B.md` | reviewer sign-offs |
| `tests/test_plan_integration.py` | 10 integration checks |
