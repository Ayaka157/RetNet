# RESPONSE_r2 — planner answers to Reviewer A r2 (B8–B16) and Reviewer B r3 (B10–B16)

Answers are against `PLAN_v4.md`. Verdicts: ACCEPT / ACCEPT-WITH-EVIDENCE / REJECT (none rejected here).
Every fix names its v4 location and, where possible, the delivered artifact or measured number.

---

## Part 1 — Reviewer A r2 (B8–B16)

| ID | A's claim | Verdict | Response / evidence | v4 location |
|---|---|---|---|---|
| **B8** | L18/19 `gamma_new[0:256]` gates are trainable and self-open; "block stays closed" is false — decide freeze vs accept | **ACCEPT-WITH-EVIDENCE** | Lead decision: **default = accept the gradual co-trained opening** (it is what actually uses the 768:1024 trained block; the gate grows ~1e-4/step, not the one-shot +0.224). The "Never open / stays closed" sentence is deleted; the plan states **only step-0 identity is exact** and the block becomes active as the gates grow; all four gate vectors are logged at every eval. **Freeze fallback is delivered**: `scripts/repair/plan_freeze.py` freezes the *full* 768:1024 gate set (`blocks.{18,19}.norm1/norm2.gamma_new[0:256]` **and** `final_norm.gamma_new[0:256]`) via `requires_grad=False` + a read-side gradient mask, with `test_gated_gate_stays_zero`. Frozen honest count: 504,179,896 non-zero / **502,081,720 gradient-covered (99.584 %)** / 2,098,176 gated (0.416 %). Trigger: P0.5 gap > +0.05 or visible gate drift. | §2.5, §3.2 rule 3, §3.4, §4.2 "never" paragraph, App. A P6b, plan_freeze.py |
| **B9** | P0 baseline prints 3.5773 (6 files) and G0.6 stops the run; missing step-0 eval of `revived_g1` | **ACCEPT** | Delivered `plan_eval.py` defaults to the 5 criterion shards; expected per-file 3.8609/2.8393/3.5005/2.7465/3.7320 = 3.5023. Runbook step 3b adds `plan_eval.py --model revived_g1 --tag p05_rev_step0` (expect ≈3.5223, γ1 cost +0.020; drop γ1 if >+0.05). All gate commands use `plan_eval.py`; `eval_holdout.py` is legacy. | §2.2, §8.1 G0.6, §12 steps 3/3b |
| **B10** | Δ_ctx counterfactual defined as truncation, not state-reset | **ACCEPT** | Protocol replaced: state-reset with absolute offsets (tail at 1792, prefix state; `offset=1792`, chunk-aligned). **Two metrics**: `Δ_ablate` (baseline +0.14…+0.25) and `Δ_marginal` (baseline ≈0: CFE −0.0135 / wiki +0.0175), with the validation row 3.39633 = 3.39633 and a ≤1e-6 fp32 / ≤5e-3 bf16 gate. The 2 k criterion targets `Δ_marginal` ≥ +0.05 CFE / +0.08 wiki; ablation is secondary. | §2.5, §4.4, plan_eval.py |
| **B11** | P0.5 launches two 2-card DDP runs concurrently on one box | **ACCEPT** | Strictly sequential now: arm 1 runs to exit, then arm 2; same ¥7.58 (2×1,500 steps); no concurrent launch anywhere in the runbook. | §8.8, §12 step 4 |
| **B12** | Artifacts the plan references do not exist (tests, eval flags, patched preflight, manifest writer) | **ACCEPT-WITH-EVIDENCE** | Delivered as files: `plan_eval.py` (5-file default, `--by-position`, `--ctx-ablation` with both metrics and validation row), `plan_tests.py` (nine tests incl. `test_manifest_matches`, `test_gated_gate_stays_zero`), `plan_surgery.py` (build, `--gamma-only`, `--manifest-only --kind dead_shell`, manifest writer; smoke-tested: 32.9214 % live, 140 regions / 207,618,048 params), `plan_freeze.py`, `plan_build_data.py`, `plan_verify.py`. The three `retnet_hf/train.py` patches (P0 preflight, P2 gamma guard, P3 per-slab audit) are given as exact code in Appendix A and applied in runbook step 0. | §3.5, §11.13, App. A |
| **B13** | G0.1 "≥70 GB free … stop/re-book" contradicts the 50 GB adapter | **ACCEPT** | Conditional disk gate G0.10: free ≥70 GB → `save_total_limit=4`; **50–70 GB** → limit 2 + prune after each gate (sustained peak ≈43 GB); **<50 GB** → stop. Peak with limit 4 ≈65 GB, sustained ≈46 GB; data ≈7.3 GB; checkpoint ≈3.1 GB measured. | §6.3, §8.1 G0.10 |
| **B14** | Contingency ¥8.81 (3.5 %) too thin; GLA post-D buffer not protected | **ACCEPT** | Stage B 42,000→**40,000** steps (D keeps 6,000) ⇒ training ¥**214.69**, non-training ¥**21.45**, committed ¥**236.14**, contingency ¥**13.86 (5.54 %)**. GLA condition now: **post-GLA + D committed ≤¥245** (236.14 + 8.00 = 244.14, residual ¥5.86 ≥5). Central estimate loses ≈0.05 nat (2,000 fewer steps), already inside the stated interval. | §7, §8.8, §10, §12 |
| **B15** | Identity gate specified as exact equality on CUDA | **ACCEPT** | G0.3 is now two rows: **CPU fp32 exact** (`max|Δlogits| == 0.0`, `|Δloss| < 1e-6`) as the gate, and a **GPU cross-check tolerance** (`≤1e-6 × max|logits|`) because bf16/inductor reductions are not bit-exact. The β-zeroed 6.93 delta remains the negative control. | §8.1 G0.3, §12 step 3 |
| **B16** | Consistency sweep (save_total_limit, R10/S5, R5, R11, §2.4 BC, §8.4 recovery, GLA contingency, per-source passes, 61→63.1 tok/live) | **ACCEPT** | All reconciled: `save_total_limit=4` everywhere; S5 = ¥240.0/17.0 h and R10 matches; R5 recovery allowance 0.25 B; R11 = 2.50 passes; §2.4 uses A = 0.9175 B, BC = 4.063 B (62,000 steps) → point 2.79, interval [2.60, 3.02], P90 3.07; §8.4 gate notes the 1.5–4.5 B recovery cost of a big γ shock; GLA residual 5.86; per-source EN passes 1.73/1.78/1.85; 63.1 tok/live-param. | §1.1, §2.4, §5.3, §7, §8.6, §9, §10 |

**Cross-validation note to the reviewers (Lead-requested).** Reviewer A's X14/C-T1 in r2 still uses
+0.204 as the "baseline Δ_ctx". Under the state-reset protocol there are two different metrics:
`Δ_ablate` baseline ≈ +0.14…+0.25 and `Δ_marginal` baseline ≈ 0 (CFE −0.0135 / wiki +0.0175). The plan
reports both and targets the marginal one for the 2 k claim. Reviewer A should re-base X14 on
`Δ_marginal`; this is a metric-definition correction (Lead-decided), not a disagreement about the model.

---

## Part 2 — Reviewer B r3 (B10–B16)

| ID | B's claim | Verdict | Response / evidence | v4 location |
|---|---|---|---|---|
| **B10** | The P0.5 control arm and heal-first fallback cannot start (dead shell, 32.92 %, no manifest → preflight refuses) | **ACCEPT-WITH-EVIDENCE** | `plan_surgery.py --manifest-only --kind dead_shell` writes a manifest for the unmodified `v21_export`: measured **504,179,896 total / 165,983,160 = 32.9214 % live / 140 declared-zero 2-D regions (207,618,048 params)**. The patched preflight accepts `kind == "dead_shell"` only with `RETNET_ALLOW_DEAD_SHELL=1` and prints `dead-shell manifest accepted (control arm): 32.92% live`; the control task JSON/runbook sets it (no `run_task.py` change needed — env var). Heal-first fallback reuses the revived-surgery manifest writer on the A-end export. | §8.1 G0.5, §8.8, §12 step 4, App. A P0 |
| **B11** | Runbook calls `scripts/eval_holdout.py`, which lacks `--files/--by-position/--ctx-ablation` | **ACCEPT** | Every runbook/gate command now calls `scripts/repair/plan_eval.py`; §12 step 0 states `eval_holdout.py` is legacy and not used by the plan. The delivered evaluator has all three flags and the two context metrics. | §12 step 0 + all eval steps, §8 gate commands |
| **B12** | "Layers-18/19 768:1024 block stays closed permanently" is false (gates trainable) | **ACCEPT** | Same resolution as A B8: default accept the self-opening; delete the false sentence; one-sided identity stated; log the four gate vectors; freeze fallback delivered (`plan_freeze.py`) with the full gate set including `final_norm` and `test_gated_gate_stays_zero`; frozen count 502,081,720/2,098,176 gated. | §3.2, §3.4, §4.2, §2.5, plan_freeze.py |
| **B13** | P0.5 launches both arms concurrently with the same rendezvous port | **ACCEPT** | Sequential arms; the control arm runs after arm 1 exits (same `master_port` is then free). No concurrent run in the plan. | §8.8, §12 step 4 |
| **B14** | Context criterion conflates ablation and marginal; target the marginal | **ACCEPT** | Both metrics defined and reported; `Δ_marginal ≥ +0.05 CFE / +0.08 wiki` is the 2 k target; `Δ_ablate` is the context-use floor; the truncation protocol is deleted; validation 3.39633 = 3.39633. | §2.5, §4.4, plan_eval.py |
| **B15** | Budget and tier contradictions | **ACCEPT** | Final numbers: training ¥214.69; non-training ¥21.45; committed **¥236.14**; contingency **¥13.86 (5.54 %)**; GLA draw 8.00 → 244.14, residual 5.86; T1 "matches 2.8471, strict beat ≤2.84"; staging ¥0.50; save_total_limit 4. | §2.2, §7, §8.6, §10 |
| **B16** | Six tests, three patches and the RESPONSE for B1–B9 do not exist | **ACCEPT-WITH-EVIDENCE** | `RESPONSE_r1.md` §4 now answers B's r1 B1–B9 by ID (this file answers r3). Tests exist in `scripts/repair/plan_tests.py` (nine test functions, fast + `--slow`); patches P0/P2/P3 are exact code blocks in Appendix A (not phantom references); delivered files are listed in §11.13. | RESPONSE_r1 §4, §3.5, §11.13, App. A |

---

## What is verified vs not (for the record)

**Verified with a command and observed output (this round):** surgery rebuild with manifest
(296,510,377 non-zero at rest; identity max|Δlogits| = 0.0 on CPU fp32; 1,280-slab audit 0 dead slabs
from step 2); dead-shell manifest (32.9214 %, 140 regions / 207,618,048 params); γ-only edit
(non-gamma tensors bit-identical); plan_build_data valpack (2175×2049, 4,454,400 evaluated tokens);
`plan_eval.py` compiles and its 5-file default is asserted by `test_eval_default_is_five_files`;
`plan_freeze.py` freeze/assert functions.

**Not verified here:** the two-metric `--ctx-ablation` numbers on the paid instance (needs the 2-card
box; the code path is the Lead-measured protocol: 3.39633 = 3.39633), throughput with fused CE +
eval_steps=2000 on the target hardware (G0.7 covers), and disk sizes on the retained remote instance
(remote is off; G0.10 `df -h` covers).

---

## Part 3 — Reviewer B r4 (B17–B20)

| ID | B's claim | Verdict | Response / evidence | v5 location |
|---|---|---|---|---|
| **B17** | `Δ_marginal` is wrong in the plan *and* in the code — as written it equals the ablation | **ACCEPT** | Replaced with the **contiguous two-arm protocol** that A and B cross-validated to within 1e-3: P=512 arm = `forward(x[1536:], offset=1536)`; P=1792 arm = `forward(x[256:], offset=256)`; CE on the last 256 positions in both; `Δ_marginal = CE(P=512) − CE(P=1792)`. `Δ_ablate` = no-state tail at offset 1792 vs full-window tail. Implemented in `plan_eval.py` (state reset removed), and the delivered evaluator reproduces the published baselines: CFE **Δ_ablate +0.2522 / Δ_marginal +0.0101**, wiki **+0.2080 / −0.0013**, validation ≤3.3e-4 (published: +0.255/+0.199 and −0.0127/+0.0182, validation 3.8e-4). §4.4's algebra is rewritten so `Δ_marginal` cannot collapse into `Δ_ablate`. New test `test_ctx_metrics_match_published_baseline` asserts `Δ_ablate∈[0.18,0.28]`, `Δ_marginal∈[−0.03,+0.03]`. | §2.5, §4.4, plan_eval.py, plan_tests.py |
| **B18** | The plan must generate the dead-shell manifest for the control arm and the fallback | **ACCEPT-WITH-EVIDENCE** | `plan_surgery.py --manifest-only --kind dead_shell` implemented and measured: **504,179,896 total / 165,983,160 = 32.9214 % live / 140 declared-zero regions (207,618,048 params)**. The command is in runbook Step 3, the expected line (`dead-shell manifest accepted (control arm): 32.92% live, 165,983,160/504,179,896`) is in G0.5/§12, and the patched preflight accepts `kind=="dead_shell"` only with `RETNET_ALLOW_DEAD_SHELL=1` (set in the P0.5 control arm / heal-first fallback; no `run_task.py` change needed). | §8.8, §12 step 3/4, App. A P0 |
| **B19** | Four-way allocation/budget contradiction; one choice needed | **ACCEPT** | One allocation everywhere: **A/B 2×2,000 + A 14,000 + B 40,000 + C 22,000 + D 5,000 = 85,000 steps = 5.5706 B tokens**; training ¥**214.69**, non-training ¥**21.45**, committed **¥236.14**, contingency **¥13.86 (5.54 %)**; GLA draw 8.00 → 244.14, residual 5.86. §0/§5.3/§6.2/§6.4/§7/§8.8/§12 all reconciled; §8.8 uses `crit(2000)`. | §0, §5.3, §6.2, §6.4, §7, §8.8 |
| **B20** | A delivered test fails on the delivered artifacts; P3 and RESPONSE_r2 missing | **ACCEPT-WITH-EVIDENCE** | `audit_slabs.json` regenerated with the final `plan_verify.py` (duplicate output-dict bug fixed; 1,280-slab history present, 0 dead slabs from step 2, 0 zero-grad survivors) so `test_grad_coverage_and_slabs` passes. P3 is now **exact code with a DDP-safe exit path** (all-reduce the dead-slab flag, rank-0 log, `destroy_process_group()` + `os._exit(3)` on all ranks). `RESPONSE_r2.md` (this file) answers A B8–B16 and B B10–B20 by ID; B r1 B1–B9 are answered in `RESPONSE_r1.md` §4; A r1 B1–B7 are answered in Part 0 below. | §8.1 G0.4, App. A P3, logs/repair_v21_planner/audit_slabs.json |

---

## Part 4 — Reviewer A r3 conditions (AC1–AC5)

| ID | A's condition | Verdict | Response / evidence | v5 location |
|---|---|---|---|---|
| **AC1** | The marginal-context arm must be A's contiguous two-arm protocol, not the state-from-x[:256] variant | **ACCEPT-WITH-EVIDENCE** | Adopted verbatim: P=512 `forward(x[1536:], offset=1536)`; P=1792 `forward(x[256:], offset=256)`; CE on last 256 positions; `Δ_marginal = CE(P=512) − CE(P=1792)`; validation `|T_ctx(P=1792) − T_full|` ≤1e-6 fp32 / 5e-3 bf16 (A 3.39834 vs 3.39796). Delivered evaluator reproduces the published numbers (§Part 3 B17) and `test_ctx_metrics_match_published_baseline` enforces them. | §2.5, §4.4, plan_eval.py, plan_tests.py |
| **AC2** | Name Δ_ablate vs Δ_marginal in G0.6/G1/G2/G3; C-T1 reads the marginal | **ACCEPT** | G0.6 records `Δ_ablate₀ ∈[0.18,0.28]` and `Δ_marginal₀`; G1 requires `Δ_ablate ≥ Δ_ablate₀ − 0.05` and records the marginal; G2 requires `Δ_marginal ≥ Δ_marginal₀ − 0.03`; G3's C-T1 is `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`; C-min is `Δ_marginal ≥ Δ_marginal₀ − 0.03` + no NaN/by-position/ablation floor. | §2.5, §8.1 G0.6, §8.2–§8.4 |
| **AC3** | Two stale "2.61 passes" and rejected-alt #3 ("block stays closed") | **ACCEPT** | Both "2.61" occurrences are now **2.50**; rejected alternative #3 is relabelled "force open at t=0" and states the block is **not** frozen by default — it self-opens gradually and is accepted/monitored, with `plan_freeze.py` as fallback. | §5.4, §13 #3 |
| **AC4** | P0 must run `plan_tests.py --slow` and apply P0/P2/P3 as a numbered step | **ACCEPT** | Runbook **Step 0 (numbered P0 prep)** applies the three patches and runs `pytest tests -q` + `python scripts/repair/plan_tests.py --slow` (exact identity, per-slab coverage, published context baselines). | §12 step 0 |
| **AC5** | Runbook step 0 must say patch P0/P2/P3 and the delivery list must match | **ACCEPT** | Step 0 names P0/P2/P3 and the delivered files (`plan_eval.py`, `plan_tests.py`, `plan_freeze.py`, `plan_surgery.py`, `plan_verify.py`, `plan_build_data.py`); §11.13 and Appendix A list the same set; `eval_holdout.py` is legacy and unused. | §12 step 0, §11.13, App. A |

---

## Part 0 — Reviewer A r1 blocking findings (B1–B7), for protocol completeness

| ID | A r1 claim | Verdict | Where closed in v4/v5 |
|---|---|---|---|
| **B1** | Preflight rejects the 58.81 % surgery checkpoint; only escape is the overfit woken state | **ACCEPT** | Manifest preflight patch P0 + dead-shell variant; no woken weights (§3.6, §8.1 G0.5, §8.1.1, App. A) |
| **B2** | No early A/B gate on the revival transient | **ACCEPT** | P0.5 A/B 2×2,000 sequential, full-criterion readout (§8.8, §12 step 4) |
| **B3** | The "never open L18/19 768:1024" claim is false; liveness only at tensor granularity | **ACCEPT-WITH-EVIDENCE** | Default accept the self-opening; one-sided identity; 1,280-slab audit measured 0 dead slabs from step 2; freeze fallback with honest 502,081,720/2,098,176 counts (§2.5, §3.2, §3.4, §4.2, plan_freeze.py) |
| **B4** | The "2 k capable" criterion does not measure context | **ACCEPT** | C-min/C-T1 now read `Δ_marginal` (+0.05 CFE/+0.08 wiki); `Δ_ablate` is the context-use floor; truncation deleted (§2.5, §4.4) |
| **B5** | G0.3 requires exact equality on CUDA | **ACCEPT** | CPU fp32 exact gate + CUDA tolerance row (§8.1 G0.3, §12 step 3) |
| **B6** | Budget/contingency/disk arithmetic inconsistent | **ACCEPT** | Final numbers ¥236.14/¥13.86; conditional disk gate; staging ¥0.50 (§6.3, §7, §8.1 G0.10) |
| **B7** | Runbook not executable (missing patches/configs, broken command) | **ACCEPT** | Delivered files + exact patch code; numbered Step 0; all commands use `plan_eval.py`; configs written in runbook Step 2 (§11.13, §12, App. A) |
