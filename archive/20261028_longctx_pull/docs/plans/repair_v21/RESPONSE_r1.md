# RESPONSE_r1 — planner answers to the Lead pre-audit and Reviewer A round-1 findings

Inputs answered here: `REVIEW_A_r1.md` (§1 corrections C1–C6, §3 revival, §6 criteria), Reviewer A's
per-slab surgery check (relayed by the Lead 02:0x), and the Lead's pre-audit (L1–L15). Reviewer B's
round-1 file had not been delivered when this was written; its blocking IDs will be appended as
`B*` below when received, without changing the numbering of the items here.

Convention: **ACCEPT** = the finding is correct and PLAN_v2 changes; **ACCEPT-WITH-EVIDENCE** = correct,
answered with a measurement; **REJECT** = wrong or does not change the plan, with the evidence.
Every "v2 location" refers to `PLAN_v2.md`.

---

## 1. Lead pre-audit (L1–L15)

| ID | Lead claim | Verdict | Response and evidence | v2 location |
|---|---|---|---|---|
| **L1** | Preflight rejects the 58.81 %-non-zero surgery checkpoint before step 1 (`train.py:228` raises below 95 %) | **ACCEPT** | Real: the pure surgery is 58.81 % non-zero by design (read-side columns must start at 0). Chosen fix is (b) Reviewer B's B3, not the woken-weight hack: `plan_surgery.py` writes `surgery_manifest.json` (declared zero regions + expected counts) and a small `_preflight` patch validates it (declared regions exactly zero, count matches, gamma checks pass) and prints `surgery manifest accepted`. The run starts from the exact `v21_export` function. A `--save-woken` path exists only as a diagnosed fallback with `lr=1e-6` plus three assertions (§8.1.1), and is explicitly not the default. | §3.6, §8.1 G0.5, §8.1.1, App. A P0 |
| **L2** | γ1 is created but run 1 uses `revived` | **ACCEPT** | Fixed: `tasks/repair_v21_r1.json.model_dir = checkpoints/repair_v21/revived_g1`; the pure `revived` keeps the identity claim; γ1's measured cost is the +0.020 from the dose–response table and is charged at t=0 (inside the heal slope). | §6.4, §8.1 G0.3, §12 step 3 |
| **L3** | `--gamma-only` / `--gamma-top` edit mode does not exist | **ACCEPT** | Implemented in `scripts/repair/plan_surgery.py`: `--gamma-only --gamma-top top4:0.98` rewrites **only** `blocks.*.msr.gamma` (all other tensors are saved unchanged; live-head counts 12/16 are taken from the measured structure). Local test: `layer0_before = [0.9557, 0.9182, 0.8859, 0.7684]` → set to 0.98; output dir has 365 keys, non-gamma tensors bit-identical (byte comparison test in the accompanying script run; recorded in §11.9). Stale flags removed from the runbook. | §4.2, §11.9, §12 steps 3/6, App. A |
| **L4** | The GLA annex calls a static grouped gate "full GLA" | **ACCEPT** | Annex rewritten: it defines full GLA (input-dependent per-channel, `W_g: 1408→1408` = **+39.68 M params, +7.87 %**), explains that *input dependence* (not channel count) breaks the closed-form scan, and states plainly: **the additional goal is not met within ¥250**. The optional pilot delivers a per-key-channel *constant* diagonal gate (`g[h,c]`, 28,160 params; grouped G=8 = 3,520 for the kernel prototype), explicitly labelled a **variant, not full GLA**; full GLA is costed as a future round (≈¥30–40, kernel + 0.5–1 B retrain). | §10 |
| **L5** | Context target only requires "do not lose" | **ACCEPT** | Added **C-min** (no-loss floor: Δ_ctx ≥ +0.20 and ≥ baseline−0.02) and **C-T1 restoration tier**: Δ_ctx ≥ +0.25 **and** last-256 loss improvement ≥ overall criterion improvement D + 0.05 (long positions must improve faster than the average), plus the by-position shape check. γ2 is judged against C-T1, not C-min. | §2.5 |
| **L6** | "exactly 100.0000 %" overstates | **ACCEPT** | Wording changed to ≥99.9999 % non-zero with measured values (504,179,896 step 3 / 504,179,894 step 5) and "0 zero-grad *tensors* from step 2"; the residual entries are gate scalars. | §0.2, §2.5, §11.10 |
| **L7** | Saved woken model = 5-step overfit; using it would start the 5.7 B run from a damaged point | **ACCEPT** | Adopted the cleaner path (manifest preflight, L1); the audit is run **without** saving. If the patch cannot be applied, the fallback is explicitly gated: `--save-woken` at **lr=1e-6**, and three assertions before launch (|Δloss| ≤1e-3 on the criterion subset, Δ_ctx within ±0.01, per-tensor max|Δ| ≤1e-3 except declared read-side columns). | §8.1.1, §11.10 |
| **L8** | γ1/gamma flags stale in the runbook | **ACCEPT** | Runbook now uses `--gamma-only --gamma-top top4:0.98` and `top6:0.99`, and `model_dir = revived_g1`; manifest copied next to it. | §12 |
| **L9** | Budget sum is off by ¥0.30 | **ACCEPT** | Re-derived exactly: step-based 219.74 + non-training 21.45 = **241.19**; contingency 8.81; **total 250.00**. The non-training lines are now given in GPU-h too (1.50 h × 13.97 + 0.49 staging = 21.45). The P0.5 A/B (¥7.58) is a budget line funded by trimming B 44,000→42,000 steps. | §7 |
| **L10** | eos audit counts id 1 (bos) instead of id 2 (eos) | **ACCEPT** | `plan_build_data.py` counts id **2**; §5.5 states the id map and that `_FlatStage._check_boundaries` already hard-fails on missing id-2 in the first 2M tokens, so the audit is the second independent check. | §5.5, App. A P5 |
| **L11** | Checkpoint disk: limit 10 × ~3 GB breaks a 50 GB disk | **ACCEPT** | `save_total_limit=4` per run, measured checkpoint size **≈3.1 GB** (2.02 model + ~1.0 8-bit Adam + scheduler), disk plan with peak ≈65 GB, G0.1 requires ≥70 GB free, `min_free_gb=30`, and a written 50 GB adapter (limit 2 + pruning). | §6.3, §8.1 G0.1, §12 |
| **L12** | Revival short-horizon transient: control −0.0685 vs revived +0.0145 at 0.82 M tokens; G1 is too late | **ACCEPT-WITH-EVIDENCE** | The new **P0.5 A/B gate** (2×1,500 steps = 0.197 B tokens, ¥7.58) compares revived (`revived_g1`) vs control (`v21_export`) on identical data/LR and decides at 0.1 B: gap ≤+0.02 → revive-first; (+0.02, +0.05] → revive-first + optional write-side-only arm C; >+0.05 → **heal-first, revive later** (revive the A-end export, then run B) with the token budget unchanged. This turns R14 from an excuse into a measured decision. | §8.8, §9 R14, §11.11 |
| **L13** | The 2,300-step γ2 recovery allowance does not recover +0.106 nat by the data slope | **ACCEPT** | Arithmetic shown: at 0.05 nat/B, 0.25 B tokens of data slope gives only 0.0125 nat, so recovery must come from the optimizer reverting the six edited heads (Adam moves a γ param ≈lr/step at 3.5e-5 ⇒ closing 30–70 % of the gap takes 10²–10³ steps = 0.01–0.07 B). The allowance is raised to **0.25 B tokens (3,815 steps, already inside stage C)** with a hard rollback trigger: criterion at +0.25 B > pre-γ2 + 0.03 → restore the run-1 export and relaunch R2 without γ2 (wasted ≤¥9.6, covered by contingency). | §4.2, §8.8 note, §9 R5 |
| **L14** | Per-slab audit needed; ~2.1 M params may stay inert; do not claim 100 % gradient coverage | **ACCEPT-WITH-EVIDENCE** | Implemented a 1,280-slab audit (22 head slabs per q/k/v/g per layer; out_proj/ffn.2 rows 0:768/768:1024/1024:1408; ffn.0 row slabs) and ran it: step 1 = 868 dead slabs / 210,501,632 params (the expected read-side cascade), **step 2 = 0 dead slabs, step 5 = 0 dead slabs**, non-zero 100.000000 % at step 3. Crucially, the L18/19 `out_proj`/`ffn.2` 768:1024 slabs (2,097,152 params) are **not** inert in this recipe: step 1 updates `final_norm.gamma_new` (grad 0.0063) off zero and they receive gradient on step 2. A no-optimizer-step probe cannot see this — that is the artifact. The claim is now: *504,179,896 non-zero; all 1,280 slabs gradient-covered from step 2 (measured)*; in-run P3 verifies at steps 1/5/100/2,000 and any slab still zero-grad at 2,000 is reported as gated capacity (worst case 2.12 M = 0.42 %), with the gate-opening alternative costed (+0.224 nat, ≈0.2 B recovery) as a contingency decision. | §3.6, §8.1 G0.4, §8.4, §11.12, App. A P3 |
| **L15** | Reviewer A's "2.1 M permanently dead" caveat applies to the Lead's prototype (`v21_revived2`), not the planner's recipe | **ACCEPT** | Confirmed and stated: the planner's recipe fills rows 768:1408 in every layer (`RESID_OUT=768`), giving 296,510,377 non-zero at rest vs 290,481,068 for the prototype, identity 0.0, and 0 dead slabs at step 2/5. §11.12 records both numbers so the caveat cannot leak back into the plan. | §3.2, §11.12 |

---

## 2. Reviewer A round-1 corrections (C1–C6) — all accepted and already in the numbers

| ID | Reviewer A finding | Verdict | Where used |
|---|---|---|---|
| C1 | 16 live heads in layers 18/19, not 12 | **ACCEPT** | §1.1 table (q/k out 1,024 = 16 heads), §3.1 live-width table, surgery spec |
| C2 | residual write width is 768 in all layers; the 768:1024 band is a trained constant carried by `beta_new`, not contextual width | **ACCEPT** | §1.1, §1.2, §3.2 rules 3–5 (gate closed, beta preserved), §4.2 ("never open the 18/19 1024 block"; measured +0.224 nat, no Δ_ctx gain) |
| C3 | criterion evaluator consumes 4,454,400 tokens, not 4,463,629 | **ACCEPT** | §2.2, §5.1, §5.5, budget/eval arithmetic |
| C4 | cost is ¥35.0370/1B pure, ¥38.5407/1B with overhead (not 35.28/38.81) | **ACCEPT** | §7 constants and every stage row |
| C5 | live-head γ medians are 0.6849 (v21) / 0.8400 (ep3), not 0.55–0.58 | **ACCEPT** | §1.3 |
| C6 | 338,120,704 vs 338,196,736 dead-param definitions | **ACCEPT** | §1.1 uses the measured 338,196,736 and names the definition; §3.2 count of write-side rows = 117,702,656 |

## 3. Reviewer A additional structural points (§2.2, §3 of `REVIEW_A_r1.md`)

| ID | Finding | Verdict | Response |
|---|---|---|---|
| A3.1 | `grow_500m.py` verbatim is not the right surgery for `v21_export` (272M asserts, beta reset, one uniform old width) | **ACCEPT** | The plan ships a new `plan_surgery.py` with per-layer `(old_d, old_vd) ∈ {(768,1536)×18, (1024,2048)×2}`, `beta_new` preserved, and per-layer write-side rules; identity is measured 0.0 and the beta-zeroed variant fails at 6.93. §3.2. |
| A3.2 | Choose revival variant A or B by name, measure the loss | **ACCEPT** | Chosen variant: **write-side-only revival with all read-side columns zero, `beta_new` preserved, L18/19 768:1024 gates closed** (the Lead's "A"), *plus* write-side rows 768:1024 of out_proj/ffn.2 filled in every layer (identity still exactly 0). Measured at step 0: identity 0.0; short-horizon A/B is now a P0.5 gate (§8.8) instead of an assumption. |
| A6.2 | Baseline comparability is a blocking risk | **ACCEPT-WITH-EVIDENCE** | Lead measured 3.5023 exactly on the fast path; P0 re-measures in place; every gate is a delta vs P0. |
| A6.3 | Selection bias, SE, single seed | **ACCEPT** | Headline = last pretrain checkpoint (not best-of-N); margins ≥0.03–0.05; single-seed labelled as such; per-file table required. |
| A6.5 | "ep3 γ=0.848 is not 2k-capable"; design reset needed for a 2k head | **ACCEPT** | The plan does not claim γ=0.848 is 2k. Long-context capability comes from γ0 (new heads at design values, free) + γ1/γ2 selective extensions, and the 2k claim is tested by C-T1 (Δ_ctx ≥ +0.25 and last-256 improvement > overall + 0.05), not by γ values. |
| A4.3 | Fresh data is cheap in money; a plan rejecting it as "too expensive" is wrong | **ACCEPT-IN-PART** | The plan does **not** reject it as expensive; it rejects it for metric relevance (criterion is on local sources), 2.55-pass sufficiency, and the documented 10-class pipeline risk, and keeps it as optional A0 with four explicit conditions. Money line: ¥0.49. |
| A per-slab check | L18/19 out_proj/ffn.2 768:1024 zero-grad at steps 1–3 | **ACCEPT-WITH-EVIDENCE** | Confirmed in a no-optimizer-step probe; **not** true with optimizer steps in this recipe: 0 dead slabs at step 2 (measured §11.12). Claim rewritten per L14. |
| A. §6.4 | target plausible but must be a range with recovery-slope arithmetic | **ACCEPT** | §2.2/§2.4: T1 ≤2.85, T2 ≤3.10, stretch 2.70; three-slope table gives 2.78 [2.60, 3.02]. |

---

## 4. Reviewer B round-1 blocking findings (answered against PLAN_v4)

B's r1 findings were written against the v1 code/prototype; each is answered with the v4 location and
the measurement/artifact that closes it.

| ID | B's claim (r1) | Verdict | Response / evidence | v4 location |
|---|---|---|---|---|
| **B1** | Run 1 cannot start: `_preflight` rejects the 58.81 %-non-zero surgery checkpoint | **ACCEPT** | Fixed by the **manifest preflight** (P0 patch): `plan_surgery.py` writes `surgery_manifest.json` (declared 2-D/1-D zero regions, `nonzero_at_rest`, expected wake); preflight validates exactness and accepts, printing `surgery manifest accepted`. The **dead-shell** variant (`--manifest-only --kind dead_shell`, measured 32.9214 % live, 140 regions / 207,618,048 params) is accepted only with `RETNET_ALLOW_DEAD_SHELL=1` for the P0.5 control arm. No woken weights are used. | §3.6, §8.1 G0.5, §12, App. A P0 |
| **B2** | The liveness claim is per-tensor while 2.1 M params are slab-dead at steps 1–3 | **ACCEPT-WITH-EVIDENCE** | Per-slab audit implemented (1,280 slabs) and measured: step 1 = 868 dead slabs (210.5 M, the expected read-side cascade); **step 2 = 0 dead slabs; step 5 = 0**. The L18/19 `out_proj`/`ffn.2` 768:1024 slabs are covered from step 2 because `final_norm.gamma_new` moves off zero on step 1 (grad 0.0063). A no-optimizer-step probe cannot see this — that is Reviewer A's artifact. `torch.isfinite` is used. Claim now: "504,179,896 non-zero; all 1,280 slabs gradient-covered from step 2 (measured)"; freeze fallback reports 502,081,720 gradient-covered / 2,098,176 gated (0.416 %). | §2.5, §3.6, §8.1 G0.4, §11.12, App. A P3 |
| **B3** | `--save-woken` is a 5-step memorisation trap | **ACCEPT** | Not used. The script **hard-refuses** `--save-woken` unless `lr ≤ 1e-5`; the only permitted fallback is `lr=1e-6`, ≥16 distinct batches, criterion diff ≤1e-3, non-zero ≥99 %, per-tensor |Δ| ≤1e-3 except declared columns, Δ_ctx ±0.01, with pure `revived` as the G0.3 reference. | §8.1.1, §11.10 |
| **B4** | No early A/B gate on the revival transient before the ¥35 heal | **ACCEPT** | **P0.5 A/B**: 2×1,500 steps, strictly sequential (one 2-GPU box), ¥7.58, read out on the full 2,175-window criterion (SE ≈0.005–0.015), with a decision table (GO / freeze / heal-first / stop). Funded by the final stage-B/D trim. | §8.8, §9 R3/R14, §12 step 4 |
| **B5** | Δ_ctx position confound; "2k-capable" already satisfied by the baseline | **ACCEPT-IN-PART** | Two metrics are now reported: `Δ_ablate` (zero state, same absolute offset; baseline +0.14…+0.25, real context use) and `Δ_marginal` (state from 256 vs 1,792 tokens; baseline ≈0: CFE −0.013, wiki +0.018). The **2 k criterion targets `Δ_marginal` ≥ +0.05 CFE / +0.08 wiki**; `Δ_ablate` is secondary. The truncation probe is deleted; `plan_eval.py` implements both and validates the state-carrying arm against the full-window tail (3.39633 = 3.39633). | §2.5, §4.4, plan_eval.py |
| **B6** | P0 baseline command reads 6 files (3.5773) and G0.6 stops the run | **ACCEPT** | Delivered evaluator `scripts/repair/plan_eval.py` defaults to the **5 criterion shards** (skypile excluded; expected per-file 3.8609/2.8393/3.5005/2.7465/3.7320 → 3.5023). Every runbook/gate command uses it; `scripts/eval_holdout.py` is declared legacy and unused. | §2.2, §8.1 G0.6, §12 |
| **B7** | The GLA annex is not GLA; the kernel spec is wrong in two places | **ACCEPT** | §10 rewritten: **full GLA is not delivered within ¥250** (input-dependent per-channel, +39,677,440 params = +7.87 %, two-level kernel, all **three** retention paths; ≈¥30–40 future round). The only optional pilot is a **grouped static multi-scale decay** (3,520 params), explicitly labelled *not GLA*; the per-channel inter-chunk formula replaces the scalar closed form; the pilot is a non-regression test, not a quality claim. | §10 |
| **B8** | Internal inconsistencies (model_dir, T1 "beats", interval vs scenario, staging line, γ1 set-not-extend, design-γ fp32=1.0, eos id) | **ACCEPT** | All fixed: `model_dir = revived_g1`; T1 wording "matches 2.8471, strict beat ≤2.84"; interval [2.60, 3.02] + P90 3.07; staging ¥0.50; γ1 is `max(γ,0.98)` (33 heads already above stay); design γ clamped to ≤1−1e-6 in the script; eos id **2**. | §2.2, §2.4, §3.2, §5.5, §6.4, §7 |
| **B9** | No pre-money gate on throughput / disk / fused-CE assumptions | **ACCEPT** | G0.7 measures 100 steps with the exact R1 config (fused CE on, eval 2000) plus a re-plan table for 1.60/1.50/1.45 it/s; G0.10 is a conditional disk gate (≥70 / 50–70 / <50 GB); S5 = ¥240.0 / 17.0 h. | §8.1, §6.3 |

## 5. Independent calculations (for the reviewers' X-table cross-check)

| quantity | value in PLAN_v2 | how it is derived |
|---|---|---|
| param arithmetic | 504,179,896 = 20×23,800,854 + 20,000×1,408 + 2,816 | `[file] config.json`; matches Reviewer A X1 |
| live / dead | 165,983,160 / 338,196,736 | measured `p!=0`; matches X2/X3 |
| write-side revived entries | 117,702,656 | 18×5,898,240 + 2×5,767,168 (per-tensor rule §3.2); measured by the surgery script |
| non-zero at rest | 296,510,377 (58.8104 %) | 165,983,160 + 117,702,656 + 24,576 (γ gates) + 12,800,000 (embedding) − overlaps; measured |
| training tokens | 5,701,632,000 | 87,000 steps × 65,536 = P0.5 2×1,500 + A 14,000 + B 42,000 + C 22,000 + D 6,000 |
| pretrain Chinese passes | 2.55 (this round) / 3.55 cumulative | 3,182,953,900 / 1,247,202,821; +1 for v21 stage-0 |
| pure cost per 1B | ¥35.0370 | 13.97×1e9/(110,755.84×3600) |
| with 10 % overhead | ¥38.5407 / 1B; ¥2.5258 / 1,000 steps | ×1.1 |
| step-based cost | ¥219.74 | 5.701632×38.5407 |
| non-training lines | ¥21.45 | 1.50 GPU-h ×13.97 + ¥0.49 staging |
| committed total | **¥241.19**; contingency **¥8.81**; sum **¥250.00** | 219.74+21.45; 250.00−241.19 |
| tokens / parameter | 11.31 nominal (504 M) · 34.35 live (166 M) · 48.44 new (117.7 M write-side) | 5.701632 B ÷ each |
| expected final | 2.78, 80 % CI [2.60, 3.02] | three-slope arithmetic §2.4 |
| Δ_ctx baseline / targets | +0.204 measured; C-min ≥+0.20; C-T1 ≥+0.25 | Lead 30,720-token sample; planner probe +0.203…+0.239 |
| GLA full added params | +39,677,440 (+7.87 %) | 1,983,872/layer ×20 |
| GLA variant (static per-channel) | 28,160 params (full) / 3,520 (G=8 prototype) | 22·64·20 / 22·8·20 |
