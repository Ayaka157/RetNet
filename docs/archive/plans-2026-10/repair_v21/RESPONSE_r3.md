# RESPONSE_r3 — planner's final answers: B r5 C1–C4, A r4 E1–E5, and the audit trail

Written 2026-10-25 02:0x Asia/Shanghai, against `PLAN.md` (= `PLAN_v5.md` + B r5 C1/C2/C4 fixes) and the
delivered artifacts. Reviewer A r4 = **APPROVE**; Reviewer B r5 = APPROVE WITH CONDITIONS C1–C4; this
file records closure of those conditions and of A's editorial items. `CONSENSUS.md` carries the
signatures.

---

## 1. Reviewer B r5 conditions

| ID | Condition | Verdict | Closure / evidence | Where |
|---|---|---|---|---|
| **C1** | P0/P3 patch snippets `NameError` because `json`, `os`, `dist` are not module-level imports in `retnet_hf/train.py` | **ACCEPT — CLOSED** | Appendix A now opens with the exact patched import block to add at the top of `retnet_hf/train.py`: `import json`, `import os`, `import torch.distributed as dist`. (Current file imports `json` only inside `_sync_resume_state`, `os` only as `_os` inside `main`, and `dist` not at all.) | App. A P0, first code block |
| **C2** | `SlabAudit` cannot find the model: 4.57's `on_step_end`/`on_evaluate` pass no `model` kwarg and `self.model` is never set | **ACCEPT — CLOSED** | `SlabAudit.__init__(self, model)` stores `self.model`; both callbacks use `self.model`; the registration line is shown as `trainer.add_callback(SlabAudit(model))`. Exact code block in Appendix A P3. | App. A P3 |
| **C3** | Regenerate `audit_slabs.json` with the current `plan_verify.py` and get a green slow suite | **ACCEPT — CLOSED** | `audit_slabs.json` regenerated with the final verifier (duplicate output-dict bug fixed). Content: `slab_hist = [868, 0, 0, 0, 0]` dead slabs at steps 1–5, `survivor_count = 0`, non-zero 504,179,894/504,179,896 at step 5. Test runs: `python scripts/repair/plan_tests.py --slow` → **10 passed, 0 failed**; `python -m pytest scripts/repair/plan_tests.py -q` → see §4 for the recorded output (the first pytest run exposed an inference-tensor cache interaction between tests; the test now clears `retention_fast._INDEX_CACHE`, then passes). | logs/repair_v21_planner/audit_slabs.json, plan_tests.py |
| **C4** | RESPONSE for B17/C1–C3 and A E1–E5; §10 needs the two GLA conditions | **ACCEPT — CLOSED** | This file answers by ID; §10 now adds conditions (7) "the conversion must patch `_recurrent_retention` and `_parallel_final_state` as well as the chunkwise kernel — training-only is not allowed", and (8) "inter-chunk per-channel decay is an einsum (per-key-channel weighted sum over chunks), **not** the unchanged scalar closed form `T[None] @ U_flat`". | §10, this file |

## 2. Reviewer B17 (the marginal-context arm) — final status

**ACCEPT — CLOSED.** The delivered evaluator implements the settled **contiguous two-arm** protocol:
P=512 arm `forward(x[1536:], offset=1536)`, P=1792 arm `forward(x[256:], offset=256)`, CE on the last 256
positions, `Δ_marginal = CE(P=512) − CE(P=1792)`; `Δ_ablate` = zero-state tail vs full window.
Reproduced baselines (5-file default, bf16 fast chunkwise): CFE `Δ_ablate +0.2522 / Δ_marginal +0.0101`,
wiki `+0.2080 / −0.0013`, validation ≤3.3e-4 — matching Reviewer A's independent check
(−0.0133/+0.0169) and the Lead's (+0.012/−0.041/+0.056, mean +0.009) within noise. Reviewer A's r4
§1.1 also verified the equivalent immediate-256-state formulation with the same conclusion. §4.4's
algebra cannot collapse the two metrics, and `test_ctx_metrics_match_published_baseline` locks the
published ranges (`Δ_ablate ∈ [0.18,0.28]`, `Δ_marginal ∈ [−0.03,+0.03]`, validation ≤5e-3) on CFE.
C-T1 targets `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`; the published claim is "2 k window processing +
no long-position degradation + 2 k effective context **partially addressed**".

## 3. Reviewer A r4 editorial checklist (E1–E5)

| ID | A's item | Status | Where |
|---|---|---|---|
| **E1** | Name `Δ_ablate` vs `Δ_marginal` in G0.6/G1/G2/§8.8; require recording `Δ_marginal₀` | **CLOSED** | §8.1 G0.6: "record `Δ_ablate₀` (expect +0.18…+0.28) and `Δ_marginal₀` (expect −0.03…+0.03); refuse to report if the validation row fails"; G1/G2 name `Δ_ablate`/`Δ_marginal`; §8.8 "record both Δ_ablate and Δ_marginal" |
| **E2** | Rejected-alternative #3 ends "the block stays closed", contradicting the accepted self-opening | **CLOSED** | §13 #3 now reads "rejected as a **hard one-shot switch**; the accepted default is the gradual co-trained opening monitored by P3 (R17), with the `plan_freeze.py` fallback" |
| **E3** | Add `test_ctx_metrics_match_published_baseline` | **CLOSED** | Delivered in `plan_tests.py` (slow tier); asserts the published ranges and validation ≤5e-3 on CFE |
| **E4** | Runbook step 3 must run `plan_tests.py --slow` and state its runtime | **CLOSED** | §12 step 3 now runs `python scripts/repair/plan_tests.py --slow` (identity + slab coverage, **≈7 min CPU**, inside the ¥5.59 P0 line) |
| **E5** | RESPONSE must map AC1–AC5 | **CLOSED** | `RESPONSE_r2.md` Part 4 maps A's r3 AC1–AC5; this file maps A's r4 E1–E5 |

## 4. Recorded test/suite outputs (C3 evidence)

```
$ python scripts/repair/plan_tests.py --slow
[PASS] test_beta_bytes_preserved
[PASS] test_ctx_metrics_match_published_baseline
[PASS] test_eval_default_is_five_files
[PASS] test_gamma_edit_only_touches_gamma
[freeze] L18/19 768:1024 gates frozen: 1280 params (requires_grad=False, zeroed); ...
[PASS] test_gated_gate_stays_zero
[PASS] test_grad_coverage_and_slabs
[PASS] test_identity_exact
[PASS] test_manifest_matches
[PASS] test_new_rows_filled
[PASS] test_read_side_columns_zero
10 passed, 0 failed

$ python -m pytest scripts/repair/plan_tests.py -q
10 passed in 29.16s
$ python scripts/repair/plan_verify.py audit --revived logs/repair_v21_planner/revived \
      --seq 128 --steps 5 --lr 1e-4 --device cpu --out logs/repair_v21_planner/audit_slabs.json
last lines: step 5 nonzero=504,179,894/504,179,896; dead_slabs=0; zero-grad survivors: 0
```

## 5. One-line audit trail

A r1 REJECT (B1–B7) → A r2 REJECT (B8–B16) → A r3 APPROVE WITH CONDITIONS (AC1–AC5) → **A r4 APPROVE**.
B r1 REJECT (B1–B9) → B r2 REJECT (B1–B9) → B r3 REJECT (B10–B16) → B r4 REJECT (B17–B20) →
**B r5 APPROVE WITH CONDITIONS (C1–C4) → B r6 APPROVE UNCONDITIONAL** (Lead relay). Planner accepts;
`CONSENSUS.md` records the three signatures and the residual risks.
