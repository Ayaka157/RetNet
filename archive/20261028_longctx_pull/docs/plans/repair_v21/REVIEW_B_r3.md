# REVIEW B — round 3 (full audit of `PLAN_v2.md`; r2 findings closed out)

Reviewer B, 2026-10-25 02:0x Asia/Shanghai. Inputs: `PLAN_v2.md` (1,106 lines),
`RESPONSE_r1.md`, the delivered planner code (`plan_surgery.py` 01:47, `plan_verify.py` 01:47,
`plan_eval.py` 01:46, `plan_build_data.py` 01:40), the planner's verification logs
(`logs/repair_v21_planner/audit_slabs.log`, `revived/surgery_manifest.json`, `surgery_v2.log`),
`FINAL_DECISION.md` (Lead), and my own re-measurements. No Reviewer-A file was read.

**VERDICT: REJECT — narrowly.** `PLAN_v2` closes *seven* of my nine r2 blocking findings and is
much better than v1 (manifest preflight, per-slab liveness with honest wording, woken trap removed,
P0.5 A/B gate, real per-slab+manifest code, GLA annex corrected, γ-top made a pure extension, eos id
fixed, disk plan, budget line fixed). It is still not executable end-to-end because of **B10–B16**
below: the runbook launches a tool that does not have the flags it passes; the P0.5 control arm (and
the heal-first fallback) are still refused by the preflight it just patched; a "stays closed
permanently" claim is false for trainable gates; the context success metric measures local context
(and my new measurement shows the baseline's *long-range* context value is 0.00); several budget
contradictions remain; and six test files + three patches are declared but do not exist. All are
small, concrete fixes; if `PLAN_v3` applies them and answers B1–B9 and B10–B16 in
`RESPONSE_r2.md`, my verdict becomes **APPROVE**.

---

## 1. Status of my round-2 findings against v2 (verified independently where possible)

| r2 finding | v2 status | my verification |
|---|---|---|
| **B1** preflight rejects the 58.81 % surgery checkpoint | **FIXED (design)** — `surgery_manifest.json` + P0 patch; `plan_surgery.py` now writes it (`logs/repair_v21_planner/revived/surgery_manifest.json`: 140 declared-zero regions / 207,618,048 params, 1d=66) | I read the manifest and the P0 spec; the mechanism is right. **But** see B10: the control arm has no manifest. |
| **B2** per-tensor liveness audit misses slabs; NaN passes | **FIXED (code + measurement)** — `plan_verify.py::_slab_specs/_slab_audit`, `isfinite`; v2 §2.5/§3.6/§11.12 state it honestly | **Independently reproduced**: I ran the planner's current `plan_verify.py audit` on the planner's `revived` checkpoint (CPU fp32, seq 128, 5×AdamW 1e-4): step 1 `dead_slabs=868 (210,501,632 params)`, step 2 `dead_slabs=0`, steps 3–5 **0**; `grad_nonfinite=0`; `nonzero=504,179,896 at step 3`. Identical to the planner's log. |
| **B3** `--save-woken` lr=1e-4 overfit trap | **FIXED** — audit never saves; fallback `--save-woken` only with lr=1e-6 + |Δloss|≤1e-3 + Δ_ctx±0.01 + per-tensor bounds (§8.1.1) | spec read; acceptable |
| **B4** no A/B before the ¥32 heal spend | **FIXED** — P0.5 2×1,500 steps, 0.197 B, ¥7.58, decision table + funded fallback (§6.2, §8.8) | arithmetic ✓ (2×98.304 M × 38.5407e-9 = ¥7.58). **Launch mechanics broken, see B13.** |
| **B5** Δ_ctx position-confounded; baseline satisfies the "2k" definition | **HALF FIXED** — the *delivered* evaluator `scripts/repair/plan_eval.py` implements exactly my state-reset counterfactual with preserved absolute offsets and prints `ablation_valid_max`; but `PLAN_v2` §4.4 still contains the v1 formula, App. P1 still describes truncation, and the runbook calls a different tool (B11). And the *criterion* still tests the wrong quantity (B14). | read + re-derived; see B14 for the new measurement |
| **B6** P0 reads 3.5773 (6 files) instead of 3.5023 (5 files) | **FIXED in the tool, BROKEN in the runbook** — `plan_eval.py` defaults to the 5 criterion shards; every runbook eval command still calls `scripts/eval_holdout.py` (B11) | `plan_eval.py` docstring + code: `CRITERION` list excludes skypile; `--all-files` for diagnostics |
| **B7** GLA annex mislabelled / wrong kernel claim / recurrent path | **MOSTLY FIXED** — states full GLA not affordable (+39.68 M params, +15–35 % step) and labels the pilot "per-channel constant diagonal, not full GLA"; conversion `g=log γ` sound; go/no-go default NO-GO | remaining: (i) "no closed-form break for the cross-chunk state" is imprecise — the closed-form `T[None] @ U_flat` must become a per-channel weighted `einsum` or a scan; (ii) `_recurrent_retention`/`_parallel_final_state` are not covered (train/eval vs decode mismatch); both are *conditions* because the annex is optional |
| **B8** internal inconsistencies | **PARTIALLY FIXED** — model_dir=revived_g1 ✓, eos id 2 ✓, staging ¥0.49 ✓, γ-top now `torch.maximum` (verified in `plan_surgery.py:145`, so my "33 shortened heads" objection is gone) | still open: T1 wording, interval vs pessimistic case, `save_total_limit` 10 vs 4, R10 ¥236 vs §8.6 ¥242, G0.1 ≥70 GB vs the 50 GB adapter → **B15** |
| **B9** P0 must gate disk and the exact final config | **FIXED** — G0.1 ≥70 GB, disk plan with 50 GB adapter, 100-step throughput check with the final config; arithmetic ✓ | — |

My r2 context-sweep outlier (full-context tail 8.4/10.3 nats) was a **protocol bug on my side** (an
off-by-one label misalignment in the full-window branch). Corrected and re-run with a validation
row; see B14. It is not used as evidence anywhere in this review.

---

## 2. Blocking findings against PLAN_v2

### B10 — The P0.5 control arm and the heal-first fallback are still refused by the patched preflight
**Claim in v2:** P0 patch accepts a model iff `<model_dir>/surgery_manifest.json` validates;
otherwise "keep the current behaviour" (§8.1, App. A P0). §12 step 4 launches
`tasks/repair_p05_ctl.json` with `model_dir = checkpoints/retnet_500m_v21_export`.
**Evidence:** `v21_export` is **165,983,160 / 504,179,896 = 32.92 % non-zero** and has **no
`surgery_manifest.json`** → the patch falls through to `live_param_ratio` and raises `SystemExit`
(`train.py:228-231`). The same applies to the §8.8 fallback (a) "run R1-A unrevived from
`v21_export`" and to any unrevived control run.
**Why it changes the plan:** the mandatory A/B gate (the thing that protects ¥141 of A+B spend) and
the written fallback both cannot start.
**Required fix:** make the dead shell a first-class case: `plan_surgery.py --src v21_export
--dst <same> --manifest-only` (or `plan_analyze.py manifest`) writes a `surgery_manifest.json` that
declares the 338 M structural zeros and the 32.92 % live ratio; the P0 patch accepts it only when
`manifest.kind == "dead_shell"` **and** `--allow-dead-shell` is passed in the control task config
(run_task must forward it). Add both to §12 step 4 and to the fallback. Include the control arm's
expected preflight output (`32.92 % live, dead-shell manifest accepted`).

### B11 — The runbook calls a tool that cannot run its own flags (phantom P1)
**Claim in v2:** all gate evals run "`scripts/eval_holdout.py` + patch P1" and the runbook commands
pass `--by-position --ctx-ablation` (§8, §12 steps 3/6/7). App. A P1 describes patching
`eval_holdout.py`.
**Evidence:** `scripts/eval_holdout.py` on disk has neither flag (its argparse has only
model/val-glob/seq-len/chunk-size/batch/max-tokens/tag/device/out) and still globs 6 val files. The
delivered evaluator is a **new file** `scripts/repair/plan_eval.py` (01:46) with exactly those flags,
5-file default, `--all-files`, `--rows`, live_ratio and the correct ctx-ablation. So the executed
commands in the runbook are currently invalid, and P1's description no longer matches what exists.
**Why it changes the plan:** every gate in §8 references the evaluator; P0 G0.6 and G1–G4 would fail
with "unrecognized arguments".
**Required fix:** (a) replace every runbook eval command with
`python scripts/repair/plan_eval.py --model ... --tag ... --seq-len 2048 --chunk-size 128 --batch 4
[--by-position] [--ctx-ablation]`; (b) rewrite App. A P1 as "delivered as `scripts/repair/plan_eval.py`
(this file, sha256 …)" and keep the eval_holdout patch only as an optional convenience; (c) add a
one-line Step-0 check that runs each runbook command with `--help` and parses it.

### B12 — "Layers-18/19 trained 768:1024 block stays closed permanently" is false; the gates are trainable
**Claim in v2:** §4.1 rule (iv) "the 18/19 trained-1024 block stays **closed permanently**"; §3.2
rule 3 sets `norm1/norm2.gamma_new[0:256] = 0`; §4.3's only guard is the clamp to [0.05, 1−1e-6] on
`msr.gamma` (not on `gamma_new`).
**Evidence:** those 4×256 `gamma_new` entries are `nn.Parameter` with a non-zero gradient from step 1
on (`x_new[768:1024] ≠ 0` from layer 17/18 write rows; `∂L/∂new ≠ 0` because the trained
`q/k/v/g[:,768:1024]` blocks read them). Reviewer A measured them growing 0 → 1e-4 → 5e-4 in five
steps at lr 1e-4; at 5.7 B tokens they will move substantially, i.e. the "closed" block opens during
the run — a functional change the plan neither budgets (`+0.224 nat` at t=0 was rejected on exactly
this basis) nor monitors.
**Why it changes the plan:** it invalidates a stated design invariant and the cost argument built on
it; it also means the model's function changes mid-run outside any gate.
**Required fix (choose one, write it into §3.2/§4.1/§8):**
(a) **freeze** — zero the gradient of `blocks.18/19.norm1/norm2.gamma_new[0:256]` in a callback (or
via a forward hook that detaches those entries), plus a test/callback assertion that after N steps
`max|gamma_new[0:256]| == 0` exactly; S-rule if not. This is the option consistent with the plan's
cost model; or
(b) **accept and monitor** — remove "permanently", add a per-eval metric
`max|gamma_new[0:256]|` for L18/19 and a stop/threshold (e.g. >0.05 triggers a measured decision),
and add a recovery allowance if it opens.
Either way the claim must be replaced by what is enforced or measured.

### B13 — P0.5 launches both arms concurrently on one 2-GPU box with the same rendezvous port
**Claim in v2:** §12 step 4 runs `nohup ... repair_p05_rev.json &` then
`nohup ... repair_p05_ctl.json &`; both configs have `nproc: 2`, `master_port: 29500` (§6.4).
**Evidence:** two `run_task.py` DDP jobs with the same master port on the same host → the second
torchrun rendezvous fails (address in use / port collision); even with different ports, two
batch-16×2048 504 M training jobs cannot both fit the two GPUs. Also the decision formula in §8.8
needs each arm's **t=0 criterion** (`crit_rev(0)`, `crit_ctl(0)`); only `crit_ctl(0)=3.5023` is
measured (G0.6), while `revived_g1`'s t=0 criterion is never measured in P0.
**Required fix:** (a) run the two arms **sequentially** (1,500 steps ≈ 15 min + ~8 min compile each
→ ≈45–50 min, inside the stated ≈1 h line and the ¥7.58 training cost); (b) add to P0 step 3 one
`plan_eval.py` run on `revived_g1` (`--tag p05_rev_t0`, ~¥0.3) and record `crit_rev(0)` and its
Δ_ctx; (c) state the expected numbers (crit_ctl(0)=3.5023, crit_rev(0)≈3.52 ±0.02 from the measured
+0.02 γ1 cost) and the decision formula with both measured values.

### B14 — The context criterion conflates two different metrics; the plan must report both and target the marginal one
**Claim in v2:** C-min/C-T1 are defined by `Δ_ctx ≥ +0.20 / +0.25` where
`Δ_ctx = L(tail | no state) − L(tail | full)` (§2.5; §4.4 still carries the stale
"L(only last 256 tokens)" text; §8.4 gates on C-T1).
**Two-metric evidence (independently cross-validated with the Lead's 3070 protocol run on CFE
windows 0–1, `common_ctx_protocol.py`):**
1. **Ablation — "does context help at all?"** Tail re-run with the recurrent state reset at the cut but
   the **absolute rotary offsets preserved**: real and large. Lead **+0.248** (3.788 no-state vs 3.540
   full) on CFE; the planner's truncation probe (+0.239, offset=0) happens to agree on this sample; my
   two-window check with a 512-token tail gives +0.143. The benefit comes from the most recent
   ~256 tokens.
2. **Marginal — "does context *beyond* 256/512 help?"** Same tail tokens, prefix length P varied,
   offsets preserved, exactness row verified (`P=1792` state-tail == full-window tail, |Δ|=0):
   | file | P=256 | P=512 | P=1024 | P=2048 | marginal 256→2048 |
   |---|---:|---:|---:|---:|---:|
   | CFE | 3.38286 | 3.39416 | 3.39559 | 3.39633 | **−0.013** |
   | wiki | 4.15799 | 4.14346 | 4.14920 | 4.14045 | **+0.018** |
   So the baseline's **effective context is ≈256 tokens**; beyond it the curve is flat (±0.02).
**Consequences.** (i) The ablation metric is already ~satisfied at t=0 (+0.20…+0.25) — it cannot be a
"restoration" gate and a +0.25 threshold is not defensible as a 2k criterion. (ii) The mission's
"handles 2,048 tokens" is a statement about the *marginal* metric, which starts at exactly 0.00 —
a clean target. (iii) The Lead's ablation value is **not** a position artifact (his offset-controlled
short pass reproduces it); the two metrics are simply different questions and both are valid.
**Required fix:** `plan_eval.py` must report **both**:
- `delta_ctx_ablation` — already implemented (no state vs full, offsets preserved, validation row),
  kept as **C-min** = "must not fall below baseline − 0.02";
- `delta_ctx_marginal` = `L(tail | prefix from cut−512, state carried)` − `L(tail | full)`; this is the
  **C-T1 "2k" target**, e.g. **≥ +0.05 (CFE) / ≥ +0.08 (wiki)** with the measured 0.00 baseline and
  a paired-window uncertainty; and C-T1 also keeps "last-256 loss improves ≥ D+0.05", requires
  "2,048-token windows run with no NaN/Inf", and "by-position profile does not degrade".
Re-base §2.5 / §4.4 / §8.4 on those two metrics, delete the stale §4.4 truncation sentence, and state
the exactness tolerance (`ablation_valid_max` ≤ 2e-2 bf16 / ≤1e-3 fp32). The final result table must
say **"partially addressed (effective context 256 → X tokens)"**, not "2k context restored".

### B15 — Budget and tier contradictions (all small, all in the money/claim path)
**Evidence (re-derived v2 table: every row checks: 87,000 steps = 5,701,632,000 tokens; training
¥219.74 = 5.7016 B × 38.5407e-9; non-training ¥21.45; committed ¥241.19; contingency ¥8.81;
241.19+8.81 = 250.00 ✓).** The contradictions are claims attached to that table:
1. §4.2 γ2 rollback says "wasted ≤0.25 B = ¥9.6, covered by contingency" — contingency is **¥8.81**.
   Fix: make the rollback cost-neutral by *shortening stage C by the wasted 0.25 B* (E18 permits
   shortening) so no extra ¥ is needed, or trim B to 40,000 steps (+¥5.05 contingency).
2. §8.4 says opening the L18/19 gates "is a contingency decision (contingency ≥¥12)" — contingency
   can never be ≥¥12 → state "not available in v2" (this also follows from B12's freeze/accept
   decision).
3. §10 GLA condition 2 ("spend at G3 ≤¥218, contingency ≥¥8") ignores that the ¥8.00 pilot is drawn
   **before** stage D: after the draw and D the residual is ¥0.81. Make the condition post-D:
   `250 − spend(G3) − 15.15 − 8.00 ≥ 2.00`, i.e. `spend(G3) ≤ ¥224.85`.
4. `save_total_limit` = 10 in §6.1 vs 4 in §6.3/§6.4 and in the disk plan.
5. R10 "S5 hard stop at ¥236" vs §8.6 S5 "≥¥242.0" (the latter is the one consistent with S5's own
   worst-case arithmetic 241.19+5.05=246.24).
6. G0.1 requires "≥70 GB free" while §6.3's adapter is written for a 50 GB disk → G0.1 would stop
   before the adapter can be used. State "≥70 GB preferred; 50–70 GB → adapter (limit 2, pruning)
   and record the choice in the P0 table".
7. §2.2 "T1 ≤2.85 — beat the pre-forgetting best 2.8471": 2.85 > 2.8471. Either ≤2.84 or
   "match 2.8471 within eval noise".
8. §2.4 80 % interval [2.60, 3.02] excludes its own pessimistic scenario 3.07. Widen to [2.60, 3.07]
   or explain the percentile construction.

### B16 — Six test files, three patches and the RESPONSE for B1–B9 do not exist
**Claim in v2:** §3.5 "The tests that must fail on a wrong recipe (**each is a real test file**)"
lists `test_surgery_identity`, `test_beta_bytes_preserved`, `test_grad_coverage_5step`,
`test_live_ratio`, `test_ffn0_rows_and_outproj_rows`, `test_ddp_no_unused`. App. A P0/P2/P3 are
prose "proposed diffs"; only P1 (as `plan_eval.py`) and P5 (`plan_build_data.py`) are real.
`RESPONSE_r1.md` (01:45) answers L1–L15 and Reviewer A only; it says my B items "will be appended
when received" — they are not there.
**Evidence:** `tests/` contains none of the six names; `retnet_hf/train.py` contains no
manifest/`surgery` code (grep: 0 hits); `rg "manifest" retnet_hf/ trains*` → nothing.
**Why it changes the plan:** the Lead's own FINAL_DECISION condition 8 requires files or exact diffs;
without them the "tests have teeth" argument is unbacked, and the runbook's Step 0 ("apply the three
patches") cannot be executed as written.
**Required fix:** (a) write the six tests (they are small; the β-zeroed negative control 6.93/7.43
and the shipped-recipe ~325 M dead params are the fixtures) or replace §3.5 with an exact pytest
specification and move its delivery into Step 0 of the runbook; (b) give the exact diff for P0
(train.py `_preflight`), P2 (`GammaGuard`) and P3 (`GradAudit`), including the per-slab expected set
and the exit behaviour in DDP; (c) `RESPONSE_r2.md` must answer **B1–B9 and B10–B16** one by one with
accept/reject + evidence, as the protocol requires.

---

## 3. Independent calculations (v2 numbers, re-derived)

| v2 quantity | my re-derivation | verdict |
|---|---|---|
| 87,000 steps × 65,536 = 5,701,632,000 | 1,500+1,500+14,000+42,000+22,000+6,000 = 87,000; ×65,536 = 5,701,632,000 | ✓ |
| training ¥219.74 | 5.701632 B × 38.5407e-9 = ₹219.74 | ✓ |
| non-training ¥21.45 | 1.50 h × 13.97 + 0.49 = 21.445 | ✓ |
| committed 241.19, contingency 8.81, total 250.00 | 219.74+21.45 = 241.19; +8.81 = 250.00 | ✓ |
| P0.5 ¥7.58 | 2 × 98,304,000 × 38.5407e-9 = 7.578 | ✓ |
| Chinese passes 2.55 (3.55 cumulative) | (0.9175+2.7525)·0.540571 + 1.4418·0.831608 = 3.1829 B / 1.2472 B = 2.552; +1 = 3.55 | ✓ |
| EN/math passes 1.86? (not stated; recompute) | 3.6700·0.459429 + 1.4418·0.168392 = 1.686+0.243 = 1.929 B / 1.060 B = 1.82 this round, 2.82 cumulative | — (v2 does not state; should) |
| disk peak ≈65 GB, ≥70 GB gate | 6.3+2.0+2.0+2.0+10.2+14.4+14.4+9.3+4.0 = 64.6 | ✓ |
| slab audit step1 = 868 slabs / 210,501,632 params; step2 = 0 | **independently reproduced** (my run on the planner's checkpoint) | ✓ |
| γ1 as pure extension (`max`) | `plan_surgery.py:145 torch.maximum` verified; the 33 already-long heads are no longer shortened | ✓ (r2 B8.5 closed) |
| surgery manifest | 140 regions / 207,618,048 params declared; nonzero_at_rest 296,510,377 | ✓ |

**New measurement (B14):** with the state-reset, absolute-offset protocol and the exactness
cross-check (`P=1792 state-tail == full-window tail`, |Δ| = 0):
CFE `L(tail|P) = 3.38286 (256) / 3.39416 (512) / 3.39559 (1024) / 3.39633 (2048)`;
wiki `4.15799 / 4.14346 / 4.14920 / 4.14045`. Marginal long-range context value = **−0.0022 (CFE)**
and **+0.0030 (wiki)** nat — i.e. the baseline has **no measurable use of context beyond ≈512
tokens**, which is both an honest reason to keep mission item 2 and the right zero-point for the
C-T1 target. (This supersedes my r2 outlier; the earlier 8.4/10.3 numbers were an off-by-one label
bug in the full-window branch.)

---

## 4. C1–C12 status for PLAN_v2

| C | status | note |
|---|---|---|
| C1 fact base | **PASS** | §1/§2.3/§11.1–11.2 match my X-table exactly; 78/82 corrected; 4 β_new values correct; live ratios/medians correct |
| C2 surgery | **PASS with B12** | recipe + code + manifest + identity + per-slab audit all verified; only the "permanently closed" gate claim fails |
| C3 context/γ | **FAIL (B12, B14)** | curriculum direction/γ0/γ1/γ2 evidence-based; but the metric and the closed-block invariant are wrong |
| C4 data | **PASS** | inventory, mixes, val_pack, passes, eos id 2 (measured 0.073 %), disjointness all verified |
| C5 budget | **PASS arithmetic / FAIL claims (B15)** | table exact; three budget claims contradict the ¥8.81 contingency |
| C6 gates | **FAIL (B10, B13, B14)** | gates numeric/actionable; control arm cannot start, A/B launch invalid, context gate mis-specified |
| C7 training systems | **FAIL (B11, B16)** | optimizer/compile/DDP/resume/disk plans sound; runbook tool mismatch; patches/tests absent |
| C8 evaluation | **FAIL (B11, B14)** | plan_eval.py is correct but unused by the runbook; criterion tool default fixed; context criterion fixed |
| C9 GLA | **PASS (conditions)** | correctly deferred; conditions: recurrent path coverage, per-channel inter-chunk formula, "no closed-form break" wording |
| C10 runbook | **FAIL (B10, B11, B13)** | ordering right; three concrete command-level defects |
| C11 risks | **PASS with additions** | R14/R15/R16 added; add "control-arm preflight", "runbook tool mismatch", "gate self-opening" |
| C12 consistency | **FAIL (B15, B16)** | eight concrete inconsistencies listed |

---

## 5. X-table update for v2 (planned quantities)

| # | v2 value | my check |
|---|---|---|
| X8 | 5.702 B training tokens (87,000 steps; +0.197 B for A/B) | ✓ |
| X9 | Chinese 2.55 passes this round / 3.55 cumulative; EN 1.82 / 2.82 (not stated — add) | ✓ (2.55/3.55); EN missing |
| X10 | ¥35.0370 pure / ¥38.5407 incl 10 %; 1,000 steps ¥2.5258 | ✓ |
| X11 | committed ¥241.19; contingency ¥8.81; total ¥250.00; 17.23 GPU-h | ✓ |
| X12 | 5.702 B / 504.18 M = 11.31 tok/param nominal; /166.0 M = 34.4 tok/live (not stated) | derived |
| X13 | 2.78 point, 80 % interval [2.60, 3.02], P(≤2.85)≈0.55 | interval/scenario inconsistency (B15.8) |
| X14 | Δ_ctx baseline +0.204 (P=0 metric); C-T1 Δ_ctx ≥+0.25; **long-range baseline 0.00** | my measurement (B14) |
| X15 | full GLA +39.68 M params (+7.87 %), +15–35 % step, deferred; static per-channel pilot 28,160 params / grouped 3,520 | ✓ |

---

## 6. Non-blocking conditions (must be adopted or answered in RESPONSE_r2)

1. **Chat target**: current v21_export chat-val is 2.4595; v2's T2 is ≤2.60 (a regression
   allowance). Set T2 ≤2.46 (no regression) and hard-fail >2.60; stretch ≤2.30.
2. **γ0 / design formula in fp32**: h≥20 rounds to exactly 1.0 (no decay) for 40 heads; v2 §3.2
   states the float64 value. P2 clamps at the first step; document the saved-at-rest value and add
   an upper-bound check `γ ≤ 1−1e-6` to the preflight manifest path (currently only `min γ > 0.05`).
3. **Fused CE**: `RETNET_FUSED_CE=1` is in the training config but absent from the 1.69 it/s
   measurement provenance; G0.7's 100 steps cover it — state that explicitly and keep the
   "unmeasured component" caveat in §6.1.
4. **From_pretrained round-trip export check**: `verify_export` only greps `_orig_mod.`; add a
   load-and-compare (365 keys, tied lm_head, logits vs trainer model) to Step 7.
5. **Deadman/watchdog**: S1–S8 run inside the training process; a hung/compiling process burns the
   ¥8.81 contingency. Reuse the v21 external guard (stop file / GPU-wall kill).
6. **Crash-resume command**: Step 0 should include the exact `run_task.py --config … --resume` and a
   check that `optimizer.pt` exists (the plan-callback re-applies LR, so the LR trap is mitigated,
   but the batch trap remains and `_sync_resume_state` covers it — state that).
7. **P0.5 t=0 values** (see B13): record crit_rev(0), crit_ctl(0), Δ_ctx(0) for both arms before the
   decision table is applied.
8. **plan_eval probe cost**: `--ctx-ablation` is ~2.1× the plain eval in tokens (full + prefix + 2
   tails); the 0.35 h probe line still fits, but state it.

---

## 7. What I verified with a command this round / what I could not

Verified: (a) the planner's per-slab audit — I re-ran `plan_verify.py audit` on
`logs/repair_v21_planner/revived` and reproduced `dead_slabs=868 / 210,501,632 params` at step 1 and
`0` from step 2, plus 504,179,896 non-zero at step 3 and zero non-finite gradients; (b) the surgery
manifest exists and declares 140 zero regions / 207,618,048 params; (c) `plan_surgery.py` now uses
`torch.maximum` for γ-top (pure extension) and writes the manifest; (d) `plan_eval.py` implements the
offset-preserving state-reset Δ_ctx with a validation row and a 5-file default; (e) the new marginal
context measurement in B14 (with the exactness cross-check = 0); (f) the v2 budget arithmetic line
by line; (g) the absence of the six test files and of any manifest code in `train.py`.

Could not verify: the paid-instance throughput, the P0.5 A/B outcome, the final criterion trajectory,
the GLA kernel penalty (all correctly deferred to P0/execution); and I have not re-run the planner's
identity test (it is reproducible from `plan_verify.py` and the Lead re-ran it).

---

## 8. Exact acceptance list for `PLAN_v3` / `RESPONSE_r2`

To change my verdict to **APPROVE** I need:
1. B10: dead-shell manifest + `--allow-dead-shell` in the control/fallback configs, with the
   expected preflight lines written into §12.
2. B11: every runbook eval command switched to `scripts/repair/plan_eval.py`; App. A P1 replaced by
   "delivered file + sha256"; a Step-0 `--help` parse check.
3. B12: freeze-or-accept decision for `blocks.18/19.norm1/norm2.gamma_new[0:256]`, with a test; the
   "permanently closed" sentence removed or replaced by the enforced rule.
4. B13: P0.5 arms sequential; `crit_rev(0)`/`crit_ctl(0)`/Δ_ctx(0) measured and in the decision table.
5. B14: `delta_ctx_long` (P=512) added to `plan_eval.py`; C-T1 requires it ≥ +0.05; §4.4 replaced by
   the operational definition + tolerance.
6. B15: the eight inconsistencies fixed (rollback funded without extra ¥, gate-opening option marked
   unavailable, GLA post-D condition, save_total_limit one value, S5 ¥242, G0.1/50 GB adapter
   reconciled, T1 wording, interval).
7. B16: six tests delivered (or exact pytest spec + Step-0 delivery), exact diffs for P0/P2/P3, and
   `RESPONSE_r2.md` answering B1–B9 + B10–B16 with accept/reject + evidence.
8. Non-blocking conditions §6.1–6.8 adopted or answered with a written reason.

If those land, the plan's strategy, surgery, data, budget arithmetic and gate structure are sound and
I would APPROVE with the residual risks stated in the plan itself (P(≤2.85)≈0.55, revival transient,
γ-curriculum recovery).
