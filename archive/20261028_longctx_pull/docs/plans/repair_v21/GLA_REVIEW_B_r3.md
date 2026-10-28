# GLA REVIEW B — round 3 (final verification of v3.2)

Reviewer B, 2026-10-25 09:4x Asia/Shanghai. Scope: re-verify only the items that were open after my
r2 and A's final (C1–C4 closures in `GLA_PLAN_v3`/`v3.1`/`v3.2`), no GPU. I did not read Reviewer A's
files.

**B FINAL: APPROVE.**

`GLA_PLAN_v3.2` closes every open item. I re-ran the delivered checks and read the changed code/runbook.

## Verified closures

| item | evidence |
|---|---|
| C1 LR plumbing (gates would have run at plan LR 5e-6) | `gla_train_patch.py`: absolute `lr_abs` groups — core {0, 5e-6, 2e-6}, gates {2e-4, 2e-4, 1e-4} with wd=0; `apply_lr_abs` used as the patched `_set_lr`; `print_group_lrs`/`pre_spend_lr_check` at steps 1/3/764. v3.2 Step 0p exports `GLA_CORE_LR`/`GLA_GATE_LR` before R1/R2/R3. |
| C2 gate/core LR source (runbook JSON keys were not forwarded) | env readers `gate_lr_from_env`/`core_lr_from_env`/`resolve_lrs` delivered; `export GLA_CORE_LR=0 GLA_GATE_LR=2e-4` (R1) / `5e-6,2e-4` (R2) / `2e-6,1e-4` (R3) present in Steps 0p/4/5/6. |
| C3 import path + loader verification | Step 0p copies `gla_kernel.py` → `retnet_hf/gla_kernel.py` (resolves `from .gla_kernel`); `gla_convert.py --check` asserts 229,240 gate params, all fp32, fp32 identity ≤1e-4; added `load_model_for_gla` smoke with the same asserts. |
| C4 task/plan JSONs + probe | Step 2 writes `tasks/gla_probe.json` (100-step GC0c plan) and `gla_r1/r2/r3` + `plan_gla_r*` with exact content; the invalid `--max_steps` command is gone. |
| **P8.2 training-path dtype (my last hold)** | v3.2 Step 0p P8.2 is now exact code: `from_pretrained(model_dir, dtype=torch.bfloat16)` → `pin_gates_fp32(model)` → step-1 asserts `next(model.parameters()).dtype == bfloat16`, `next(model.blocks[0].msr.gate.parameters()).dtype == float32`, `assert_gates_fp32(model) == 229,240` → env-based `build_param_groups`. This matches the repair's bf16-weight regime and keeps the gate path fp32. |
| typo `glA_gate_lr` | fixed to `gate_lr_from_env()`. |
| A's GC1 relative-decay item | `GateStatCheck` compares against the **init** decay (`allowed = max(max_decay, d0 + 0.002)`), so the repaired checkpoint's design-γ revived heads (≈0.999999) do not false-trip. |

## Checks I ran myself in this round

* `python scripts/repair/gla_tests.py` → **17 passed, 0 failed** (T1 identity 1.359e-5, forward+gradient
  equivalence, registration, save→load round-trip, converted-load gate count/fp32, absolute LR groups,
  no-kwargs callback, group wd, frozen-core invariance, gate-grad audit, G>1 `NotImplementedError`,
  `GateStatCheck` pass/fail incl. the relative decay bound).
* `python scripts/repair/gla_train_patch.py --selftest` → "absolute gate LR + freeze-callback-no-kwargs
  + GateStatCheck + rung env LRs OK".
* CPU check of `from_pretrained` dtype semantics (justifies the pin): without a `dtype` argument the
  loader keeps the checkpoint dtype (fp32 for the converted dir) and ignores `config.torch_dtype`; with
  `dtype=torch.bfloat16` the core is bf16 and the gates would be cast to bf16 unless pinned — hence
  P8.2's load+pin+assert is the correct fix.

## Remaining non-blocking notes (not conditions)

1. The plan's §3/§7 should say the converted dir is loaded **bf16 + pinned fp32** (it does in v3.2
   Step 0p; the one sentence "all fp32 on the bf16 model" is now consistent with the code).
2. Cost/expected-spend, GC0a/b/c, GC1–GC5, 50 M trend gate, ¥248 combined stop / draw cap, post-D
   insertion, GLA-S label and the inactive G=8 branch are unchanged from my r2 audit and remain
   correct.
3. Execution-time measurements are still required (GC0c on-target probe, ladder Δ_marginal), as the
   plan states; they are gates, not assumptions.

**Bottom line:** the cheapest credible GLA recovery for the approved repair is the post-D, heldout-only
GLA-S pilot (229,240 params, 50 M ≈¥6 first rung, default cap 100 M, ≤¥9.9 worst case at full repair
spend, conditional 150 M), with a measured 2–15 % kernel carry and P(success) ≈0.30 — and its plan,
gates, artifacts and pre-spend checks are now executable and verified. APPROVE.
