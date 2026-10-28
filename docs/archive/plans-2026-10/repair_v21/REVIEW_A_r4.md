VERDICT (round 4, final, on `PLAN_v5.md` + `RESPONSE_r2.md`): **APPROVE**.

All blocking findings from rounds 1–3 are resolved in the current plan or explicitly accepted by the
Lead with evidence. I verified the decisive ones myself. What remains is a five-item editorial
checklist (E1–E5 in §4) that must be applied to the final `PLAN.md`/runbook before execution; none
of them changes the training plan, the budget, the surgery, or the success claim, and all are
checkable at P0 for ¥5.59. I would not withhold approval for them, but I expect to see them in the
final artefact.

# REVIEW_A — round 4 (final)

Reviewer A (numbers & evidence). Inputs: `PLAN_v5.md` (latest; 1,2xx lines), `RESPONSE_r2.md`,
`PLAN_v3`/`v4` deltas, Lead's settled context-metric definitions (Δ_ablate / Δ_marginal, immediate
256-token state arm), my own measurements and scripts. Independence kept: I did not read
`REVIEW_B_*` files; B's numbers were cross-checked against my own runs where the Lead relayed them.

## 1. Decisive verification I ran for this verdict

### 1.1 The fixed context evaluator is now the settled one (this closed AC1)

`plan_eval.py` (updated 01:54) implements: `Δ_ablate` from a zero-state tail vs the full window, and
`Δ_marginal` from the **256 tokens immediately before the tail** (`pre_m = xb[:, cut-256:cut]`,
`offset=cut-256`, tail at `offset=cut`). I ran it on `v21_export` (RTX 3070, bf16, fast chunkwise,
2 windows/file, 5-file default):

```
chinese_fineweb_edu_v2   d_ablate=+0.2539  d_marginal=-0.0133  full=3.3973 ctx=3.3971 marg=3.3838 valid=2.5e-04
wikipedia_zh             d_ablate=+0.1996  d_marginal=+0.0169  full=4.1414 ctx=4.1420 marg=4.1589 valid=5.8e-04
weighted                 d_ablate=+0.2268  d_marginal=+0.0018  valid_max=5.79e-04
```

This reproduces the Lead's settled baselines (Δ_ablate +0.247/+0.259/+0.243; Δ_marginal
+0.012/−0.041/+0.056, mean +0.009) and Reviewer B's sweep (−0.013 CFE / +0.018 wiki) within
measurement noise. The validation row `|T_ctx1792 − T_full|` = 2.5e-4/5.8e-4 bf16, inside the
≤5e-3 gate. **The “2k metric” definition and the delivered code now agree.** My independent
cross-check of the correct contiguous arms (saved in `REVIEW_A_marginal.json`) gave −0.0127 CFE /
+0.0182 wiki, the same conclusion.

### 1.2 Everything else from r1–r3 that still matters

| item | status | evidence |
|---|---|---|
| surgery identity + β preservation | verified | `max|Δlogits|=0.000e+00` fp32 CPU on the planner's `logs/repair_v21_planner/revived` (my re-run); β-zeroed control 6.93 |
| manifest preflight (B1/L1) | resolved | `plan_surgery.py` writes `surgery_manifest.json`; exact P0 diff in App A; `test_manifest_matches` PASS; dead-shell manifest for the unrevived control arm accepted via a guarded `RETNET_ALLOW_DEAD_SHELL=1` |
| P0.5 A/B (B2) | resolved + upgraded | 2×2,000 steps (0.262 B total, ¥10.10), **sequential**; Δ-from-own-step-0 removes the γ1 offset; 4-way decision table incl. heal-first and gate-freeze; step-0 `revived_g1` eval added |
| L18/19 gate self-opening (B3/B8) | resolved | default = accept gradual co-trained opening (mechanism stated, gate vectors logged every eval); freeze fallback `plan_freeze.py` with full gate set + `test_gated_gate_stays_zero`; one-sided identity wording final; honest frozen count 502,081,720/2,098,176 |
| 5-file baseline (B9) | resolved | `plan_eval.py` defaults to 5 criterion shards (`--all-files` for skypile); expected per-file 3.8609/2.8393/3.5005/2.7465/3.7320 → 3.5023 |
| context metric (B10) | resolved | two metrics, C-T1 on Δ_marginal (+0.05 CFE/+0.08 wiki), truncation probe deleted, validation row present (see 1.1) |
| budget/disk/S5 (B6/B13/B14) | resolved | 85,000 steps = 5,570,560,000 tokens; ¥214.69 + ¥21.45 = **¥236.14**; contingency **¥13.86 (5.54 %)**; GLA 8.00 → residual **¥5.86**; S5 ¥240 / 17.0 h; conditional disk gate 70/50 GB; `save_total_limit=4` |
| artifacts/tests (B7/B12) | resolved | `plan_eval.py`, `plan_tests.py` (9 tests; fast run **7 passed / 0 failed** in my run), `plan_surgery.py` + manifest, `plan_verify.py`, `plan_build_data.py`, `plan_freeze.py`; runbook step 0 applies P0/P2/P3 and runs the tests |
| data/passes (X7/X9) | resolved | 2.50 Chinese passes this round / 3.50 cumulative; EN per-source 1.73/1.78/1.85 (now matches my re-derivation); eos id 2; `_FlatStage` global mixing claim correct |
| quality target (X13) | accepted | T1 ≤2.85, T2 ≤3.10, stretch 2.70; three-slope central 2.79 [2.60, 3.02]; my independent view 2.75–2.90 for a sane execution |
| GLA (X15) | accepted | full GLA +39.68 M params (+7.9 %) not affordable within ¥250; static/grouped variant only as conditional ¥8 pilot; default NO-GO |

## 2. Independent X-table, final values

| # | quantity | value |
|---|---|---|
| X1–X3 | total / non-zero / zero params | 504,179,896 / 165,983,160 (32.9208 %) / 338,196,736 (67.0792 %) |
| X4–X5 | live widths / heads | 18×d768/H12 live-out + 2×d1024 live-in(16 heads) with **residual write width 768 in all layers**; live heads 248/440 |
| X6 | growth affines | 78/82 zero; 4 live `beta_new[0:256]` (absmax 0.0287/0.2516/0.0412/0.2099) |
| X7 | tokens | 2,811,343,623 total; 1,247,202,821 zh; 1,060,043,719 EN/math; skypile 504,097,083; criterion eval 4,454,400 |
| X8 | plan training tokens | 5,570,560,000 (85,000 steps × 65,536) + criterion evals |
| X9 | passes | 2.50 zh this round / 3.50 cumulative; EN 1.76 this round |
| X10 | cost | ¥35.0370/1B pure; ¥38.5407/1B incl 10 %; ¥2.5258/1,000 steps |
| X11 | plan total | committed ¥236.14 + contingency ¥13.86 = ¥250.00; 16.868 GPU-h (+1.50 non-training) |
| X12 | tokens/param | 11.05 nominal; 33.56 live; 47.33 new (write-side 117.7 M) |
| X13 | expected final | 2.79 central, interval [2.60, 3.02]; T1 ≤2.85, floor 3.2659, T2 ≤3.10 |
| X14 | context | Δ_ablate₀ ≈ +0.20…+0.26; Δ_marginal₀ ≈ 0 (CFE −0.013, wiki +0.018); C-T1 Δ_marginal ≥+0.05/+0.08; C-min no-loss |
| X15 | GLA | full +39,677,440 (+7.87 %) not funded; static per-channel 28,160 / grouped-G8 3,520; default NO-GO |

(Note X12 uses the smaller 5.57056 B token count; values shift by <1 % from earlier rounds.)

## 3. Residual risks I explicitly accept (Lead-owned, written in the plan)

1. The 2k **effective-context** goal is genuinely uncertain (any all-head γ raise costs +0.18…+0.71
   nat at step 0; selective raises are cheap but unproven to raise Δ_marginal). The plan states
   “partially addressed” unless C-T1 holds, and does not let it endanger the loss goal — correct.
2. The quality target is an assumption-based scenario range, not a promise; central 2.79 with
   P(≤2.85) ≈0.55. My independent read of the slopes is slightly more optimistic (≈0.6–0.7), but the
   plan's conservative number is the right one to carry into execution.
3. Throughput (1.69 it/s), eval overhead (10 %) and disk (≥70 GB free) are unverified until P0;
   G0.7/G0.10/G0.6 cover them with stop rules. If effective overhead exceeds 13 %, the D/C trim
   table applies — acceptable.
4. The retained-instance data may be missing (R1): upload path and 8.5 GB estimate are in the runbook;
   cost impact <¥1 and 1–3 h.
5. GLA remains deferred; the annex's default NO-GO is the correct posture.

## 4. Pre-execution editorial checklist (E1–E5; not conditions of approval)

- **E1 (labels, C12):** G0.6 still says “`Δ_ctx₀` (state-reset) ≥ +0.10”; change to “record
  `Δ_ablate₀` (expect +0.18…+0.28) and `Δ_marginal₀` (expect −0.03…+0.03); refuse to report if the
  validation row fails”. Same for G1/G2 lines (“Δ_ctx ≥ Δ_ctx₀ − …” → name `Δ_ablate`); §8.8 “record
  both Δ_ctx values” → “record both Δ_ablate and Δ_marginal”.
- **E2 (stale string):** rejected-alternatives #3 ends “Rejected; the block stays closed.” — this
  contradicts the accepted self-opening default; reword to “rejected as a hard one-shot switch; the
  accepted default is the gradual co-trained opening monitored by P3 (R17), with the freeze patch as
  fallback”.
- **E3 (tests):** add `test_ctx_metrics_match_published_baseline` to `plan_tests.py` (on `v21_export`
  with a few CFE windows: Δ_ablate ∈ [+0.18, +0.28], Δ_marginal ∈ [−0.03, +0.03], validation
  ≤5e-3 bf16). This locks the protocol I verified in §1.1.
- **E4 (P0):** runbook step 3 should run `python scripts/repair/plan_tests.py --slow` (identity +
  slab/coverage, minutes) and record it, not only the fast suite; state the expected runtime so it is
  inside the ¥5.59 P0 line.
- **E5 (records):** `RESPONSE_r2.md` should add the AC1–AC5 mapping to my r3 (the file answers my r2
  B1–B16 and Reviewer B's items, but not the round-3 conditions), so the audit trail is complete.

## 5. What I verified myself (this round) vs could not

**Verified with commands/output:** the fixed `plan_eval.py` two-metric run on `v21_export` (§1.1,
`REVIEW_A_plan_eval_check.jsonl`); `plan_tests.py` fast suite 7/7 pass; `plan_eval.py` code path for
the immediate-256 marginal arm (read + executed); v5 budget re-derived row by row
(5.05+5.05+35.36+101.03+55.57+12.63 = 214.69; +21.45 = 236.14; +13.86 = 250.00; GLA residual 5.86);
v5 data/pass arithmetic (2,621,440,000×0.5406 etc. → 2.50/3.50 passes; EN 1.73/1.78/1.85);
runbook step 0/3/4 content; App A code blocks; `plan_freeze.py` presence and the fast
`test_gated_gate_stays_zero`.

**Could not verify:** two-card throughput and precision (P0 G0.7); `plan_tests.py --slow` runtime;
the patched `train.py` actually applied on the instance; retained-instance disk size; GLA kernel
(default NO-GO). All are covered by P0 gates or explicitly out of scope.

## 6. Addendum — editorial checklist closed in the latest `PLAN_v5` (01:56) and final test status

After I filed §4, the planner updated `PLAN_v5.md` (01:56:21) and `plan_tests.py` (01:56:19). I
re-checked the five editorial items:

- **E1 CLOSED** — G0.6 now records `Δ_ablate₀ ∈ [0.18, 0.28]` and `Δ_marginal₀` (“contiguous
  protocol; CFE expected ≈+0.25/−0.01”); G1/G2 lines name `Δ_marginal`/`Δ_ablate` explicitly.
- **E2 CLOSED** — the “block stays closed” sentence is gone from the rejected alternatives; the
  accepted gradual-opening default + R17 + freeze fallback is the only statement.
- **E3 CLOSED** — `test_ctx_metrics_match_published_baseline` exists in `plan_tests.py` (asserts
  `Δ_ablate ∈ [0.18,0.28]`, `Δ_marginal ∈ [−0.03,+0.03]` on CFE) and passes.
- **E4 CLOSED** — runbook step 3 now requires `plan_tests.py --slow` (exact identity + per-slab).
  I ran the full slow suite twice: **10 passed / 0 failed in 76 s**; `plan_verify.py audit`
  (5 steps, CPU) takes **43 s** and writes `slab_hist = [(1,868),(2,0),(3,0),(4,0),(5,0)]`,
  survivor 0. Both fit comfortably inside the ¥5.59 P0 line.
- **E5 open (documentation only)** — `RESPONSE_r2.md` still answers my r2 B8–B16 and Reviewer B's
  items but not my r3 AC1–AC5; add the one-line mapping for the audit trail. This does not affect
  the plan or execution.

One operational note from my runs: during a first attempt the slow suite transiently failed with
“audit JSON has no per-slab history” **because the planner and I were rewriting the same artifacts
concurrently** — after a clean re-run it is green. The runbook should state the order explicitly:
(P0 step 3) regenerate the slab audit → then run `plan_tests.py --slow`; that removes the only way
this test can look red on a fresh instance.

**With E1–E4 closed and E5 being a documentation line, my verdict is unchanged and final: APPROVE
PLAN_v5 for execution** under the Lead's FINAL_DECISION conditions. I am signing the Reviewer A row
as APPROVE.

## 7. Bottom line

`PLAN_v5` is a faithful, numerate, execution-grade plan: the diagnosis is measured, the surgery is
provably function-preserving at step 0 and gradient-covered from step 2, the data/mix arithmetic is
exact, the budget is exact to the yuan and has a real contingency, the evaluation is on the training
path with a now-corrected two-metric context protocol, and the quality claim is stated as a scenario
range with a floor and a minimal deliverable. **I approve it for execution** subject to the Lead's
FINAL_DECISION conditions and the five editorial items above.
