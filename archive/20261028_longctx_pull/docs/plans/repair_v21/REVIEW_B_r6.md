# REVIEW B — final approval memo (round 6)

Reviewer B, 2026-10-25 02:2x Asia/Shanghai. This memo closes the four conditions I attached to my
round-5 verdict (`REVIEW_B_r5.md`). It is written against `PLAN_v5.md` as revised at **01:58:41**,
`RESPONSE_r2.md` at **01:57:18**, and the artifacts at 01:54–01:58.

**VERDICT: APPROVE (unconditional from Reviewer B).** All four r5 conditions are now closed in the
current plan/artifacts, verified by re-reading the revised sections and by re-running the delivered
tests. No new finding was introduced by the fixes.

## Condition closure

| r5 condition | status | verification |
|---|---|---|
| **C1** P0/P3 patches must import `json`, `os`, `torch.distributed` (`NameError` otherwise) | **CLOSED** | `PLAN_v5.md` §App. A now begins the P0 patch with "First add the module-level imports …" and a code block `import json` / `import os` / `import torch.distributed as dist` (lines 1185-1193), explicitly crediting r5 C1. Header of `retnet_hf/train.py` is the only place they are needed; the patch is now coherent. |
| **C2** `SlabAudit` must bind the model (`kw.get("model", self.model)` cannot work in transformers 4.57) | **CLOSED** | `PLAN_v5.md` lines 1254-1288: constructor stores `self.model = model`; `_check(args, state, self.model)`; comment records the 4.57 callback-kwargs fact and credits r5 C2. |
| **C3** Regenerate `audit_slabs.json` (test was 8 passed / 1 failed) | **CLOSED** | `logs/repair_v21_planner/audit_slabs.json` regenerated at 01:57:42 (118,669 B) and now contains `slab_hist`. I re-ran `python scripts/repair/plan_tests.py --slow` → **10 passed, 0 failed** (includes `test_grad_coverage_and_slabs`, `test_identity_exact`, `test_gated_gate_stays_zero`, `test_ctx_metrics_match_published_baseline`, `test_manifest_matches`, `test_eval_default_is_five_files`). |
| **C4** RESPONSE addendum for B17–B20 and the two GLA annex conditions | **CLOSED** | `RESPONSE_r2.md` Part 3 answers B17 (contiguous two-arm protocol; delivered evaluator reproduces CFE Δ_ablate +0.2522 / Δ_marginal +0.0101, wiki +0.2080/−0.0013, validation ≤3.3e−4 — consistent with the Lead's +0.247/+0.009 and my −0.013/+0.018), B18 (dead-shell manifest + `RETNET_ALLOW_DEAD_SHELL`), B19 (2×2,000 + D 5,000, ¥236.14 / ¥13.86), B20 (regenerated audit + exact DDP-safe P3). `PLAN_v5.md` §10 (lines 796-818) now requires `_recurrent_retention` / `_parallel_final_state` conversion (or an explicit training-only scope) and states the inter-chunk per-channel decay is an `einsum`-shaped operation, not the unchanged scalar closed form. |

## Final state I am approving (one paragraph)

`PLAN_v5` revives all 504,179,896 parameters with a step-0 bit-identical (one-sided) function-preserving
surgery, proven by an exact identity test and a 1,280-slab gradient audit (868 read-side slabs at step
1 → 0 from step 2; 868/210,501,632 params reproduced independently); trains 85,000 GPU steps
(5.5706 B tokens) on the intact local corpus (2.50 Chinese / 1.82 EN-math passes, eos id 2 at 0.073 %)
in two runs behind a real 2×2,000-step A/B revival gate, then boundary gates G1–G4 with numeric
thresholds and rollbacks; measures the 5-file criterion with the training-path evaluator (3.5023
baseline; targets ≤2.85 / ≤3.10) and the corrected two-metric context probe
(`Δ_ablate ≈ +0.25`, `Δ_marginal ≈ 0.00`, 2k target `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`, claim
"partially addressed"); costs ¥236.14 committed with ¥13.86 contingency and a ¥240 S5 hard stop; and
defers full GLA with arithmetic instead of pretending it fits. The residual risks (P(≤2.85)≈0.55,
revival transient, γ-curriculum recovery, effective-context goal) are stated in the plan and gated.

**Reviewer B: APPROVE.**
