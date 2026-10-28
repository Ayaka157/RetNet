# CONSENSUS — repair `v21_export`: agreed plan and signatures

Date: 2026-10-25 02:0x Asia/Shanghai. Project deadline 08:00. **No cloud spend was made for this
planning work**; the paid remote is off. Execution is a later, separately authorised action.

## 1. The agreed plan (record)

| artefact | path | status |
|---|---|---|
| **Final plan** | `docs/plans/repair_v21/PLAN.md` | **AGREED** (= `PLAN_v5.md` + Reviewer B r5 C1/C2/C4 fixes + A r4 E1–E2/E4 edits) |
| Revision trail | `PLAN_v1.md` … `PLAN_v5.md` | kept on disk unchanged (v1–v4) / v5 = PLAN minus the C-fixes |
| Reviewer answers | `RESPONSE_r1.md` (Lead pre-audit L1–L15, A C1–C6/structural, B r1 B1–B9), `RESPONSE_r2.md` (A r2 B8–B16, A r3 AC1–AC5, B r3 B10–B16, B r4 B17–B20), `RESPONSE_r3.md` (B r5 C1–C4, A r4 E1–E5) | complete, every blocking ID answered accept/reject with evidence |
| Delivered code | `scripts/repair/plan_surgery.py` (build + `--gamma-only` + `--manifest-only --kind dead_shell` + manifest writer), `plan_verify.py` (identity, 1,920-slab audit, gamma sweep, ctx probe, guarded `--save-woken`), `plan_eval.py` (5-file criterion, fast chunkwise, `--by-position`, contiguous two-arm `--ctx-ablation` with validation row), `plan_freeze.py` (freeze fallback), `plan_build_data.py` (mixes/valpack/audit eos id 2), `plan_analyze.py`, `plan_tests.py` (10 tests, fast + slow) | present and tested |
| Patches (exact code in plan Appendix A) | `retnet_hf/train.py` P0 manifest preflight (+module imports), P2 GammaGuard, P3 DDP-safe SlabAudit; `retnet_hf/plan.py`/P4 unused; P8 GLA patches in GLA_PLAN §7 | **already applied in the working tree** (`CODE_BASE.md`); Step 0p only verifies them |
| Evidence | `logs/repair_v21_planner/` (identity.json, audit_slabs.json, gammasweep.json, ctxprobe.json, surgery logs), `docs/plans/repair_v21/evidence/LEAD_MEASUREMENTS.md` | measured |

**Plan in one paragraph.** Revive all 504,179,896 parameters of `checkpoints/retnet_500m_v21_export`
with the fixed-growth recipe (`beta_new` byte-preserved, read-side columns zero, write-side rows random
matched-std, embedding new cols N(0,0.02), `final_norm.gamma_new=0`, γ clamped ≤1−1e-6). Step-0 logits are
bit-identical (`max|Δlogits| = 0.000000e+00`); after 3 optimizer steps 504,179,896 params are non-zero and
all 1,920 slabs are gradient-covered from step 2 (the delivered `plan_verify.py` audit set; measured by
the slow test; the L18/19 768:1024 block self-opens gradually and this is accepted, with
`plan_freeze.py` as fallback). Context is a curriculum, not an overwrite:
new heads get the design formula (free), γ1 extends the top-4 live heads to 0.98 at t=0, γ2 extends
top-6 to 0.99 at run-2 start behind a measured-recovery gate. Data: local only, 2,307,246,540 unique
non-skypile tokens; natural-ratio main mix + Chinese-heavy anneal; 4.981 B pretrain tokens = 2.50
Chinese passes this round (3.50 cumulative). Two runs + a mandatory P0.5 A/B: 85,000 steps =
5.5706 B tokens; **training ¥214.69 + non-training ¥21.45 = committed ¥236.14, contingency ¥13.86,
total exactly ¥250.00**; GLA draw ≤¥8 only if its go/no-go passes (default NO-GO). Targets: T1 ≤2.85
(matches pre-forgetting best 2.8471; strict beat ≤2.84), acceptable/minimal ≤3.10, stretch ≤2.70;
central expectation **2.79 [2.60, 3.02]**, P90 3.07; 2 k window processing + no long-position
degradation; 2 k effective context partially addressed unless C-T1 on `Δ_marginal` holds; chat T1 ≤2.46.

## 2. Signatures

| role | verdict | date/time | statement |
|---|---|---|---|
| **Reviewer A** (numeric/evidence audit) | **APPROVE** | 2026-10-25 01:56 (`REVIEW_A_r4.md`) | "PLAN_v5 is a faithful, numerate, execution-grade plan … I approve it for execution subject to the Lead's FINAL_DECISION conditions and the five editorial items E1–E5." E1–E4 are closed in `PLAN.md`; E5 is doc-only and closed by `RESPONSE_r2` §Part 4 + `RESPONSE_r3` §3. |
| **Reviewer B** (independent audit) | **APPROVE (unconditional)** | 2026-10-25 02:0x (`REVIEW_B_r6.md`, Lead relay; conditions C1–C4 of r5 closed and independently verified) | All r1–r4 blocking findings resolved; C1/C2 exact patches in Appendix A; C3 audit regenerated and slow suite green; C4 responses + GLA conditions present. |
| **Planner** | **ACCEPTS** | 2026-10-25 02:0x | The plan as recorded above, with the residual risks in §3, is the plan I will execute against. I do not claim any number here is measured until the P0 gates record it. |

Affected/consulted: **Lead** (owns FINAL_DECISION.md, evidence/**, and the final call; the Lead's
decisions on the freeze-vs-accept and ablation-vs-marginal disputes are incorporated as the plan
defaults). Reviewer disagreements were resolved by evidence, not by averaging: B17's marginal protocol
was fixed to the reviewers' cross-validated contiguous two-arm form; the L18/19 self-opening is
accepted as the default with a delivered freeze fallback.

## 3. Residual risks and dissent recorded honestly

1. **2 k effective context is not restored by evidence we have.** Baseline `Δ_ablate ≈ +0.25`
   (context is used at all) but `Δ_marginal ≈ 0` (the extra tokens beyond ~256 add nothing). The plan
   targets `Δ_marginal ≥ +0.05 CFE / +0.08 wiki` and says "partially addressed" unless C-T1 holds.
   No reviewer disputes this framing.
2. **Quality claim is probabilistic.** Point estimate 2.79 (80 % interval [2.60, 3.02]; P90 3.07);
   P(≤2.85) ≈ 0.55, P(≤3.10) ≈ 0.85. T1 is *match* the pre-forgetting best, not a guaranteed beat.
3. **GLA (the optional goal) is NOT delivered within ¥250.** Full input-dependent GLA needs +39.68 M
   params (+7.87 %) and a new two-level kernel touching all three retention paths (≈¥30–40 future
   round). Only a grouped static multi-scale decay pilot (≤¥8, default NO-GO) is available; it is
   labelled *not GLA*.
4. **Revival transient.** Lead's 0.82 M-token A/B was +0.083 nat against revival; the mandatory P0.5
   A/B at 0.262 B (full criterion) decides between revive-first, freeze, and heal-first. If revive-first
   loses, the fallbacks are budgeted and executable (dead-shell manifest, `plan_freeze.py`,
   heal-first-then-revive).
5. **The L18/19 768:1024 block self-opens** (learned gates, ~1e-4/step). Default = accept the gradual
   co-trained opening; freeze fallback reports 502,081,720 gradient-covered / 2,098,176 gated (0.416 %).
6. **Single seed, single hardware run.** No variance estimate is claimed; headline = last pretrain
   checkpoint (not best-of-N) to avoid selection bias.
7. **Execution-time unknowns** are gated at P0 for ¥5.59: throughput with the exact config (G0.7 with a
   re-plan table), disk size (G0.10 conditional), data presence, baseline reproduction (3.5023±0.02),
   slow test suite. If any P0 gate fails, the plan stops before the ¥214.69 training spend.

## 4. Conditions carried into execution (not plan changes)

* G0.1–G0.10 all green before step 1 of run 1; otherwise stop (spend ≤¥5.59).
* Runbook Step 0 applies the three `train.py` patches and runs `pytest tests -q` +
  `plan_tests.py --slow` (10/10 recorded).
* S5 hard stop ¥240.0 / 17.0 h; budget arithmetic caps the worst case at ¥245.05 < ¥250.
* No cloud spend until the Lead authorises execution; the paid remote stays off during planning.

— end of consensus —
