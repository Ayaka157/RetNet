# GLA recovery — final decision (round 2 of the v21_export project)

Belongs to: `docs/plans/repair_v21/`. Lead: `lead`. Team: `planner`, `reviewer-a`, `reviewer-b`.
Protocol: `REVIEW_PROTOCOL.md`; charter: `GLA_CHARTER.md`. Approved plan: `GLA_PLAN.md`
(final copy of `GLA_PLAN_v3.2.md`). Consensus: `GLA_CONSENSUS.md`. Date: 2026-10-25.

## 1. Decision

**APPROVE — the GLA-S post-repair pilot is the lowest-cost credible GLA recovery.** The additional
goal is **partially met**: the delivered variant is input-dependent **scalar** decay (GLA-S, one gate
per head per token, low-rank r=8, **229,240 params = 0.045 %**), **not** full per-channel GLA. A full
per-channel (G=8) branch is not priced; it needs a production kernel first.

No cloud spend is authorised by this document; the pilot is an execution-time add-on to the approved
repair, funded from the ¥13.86 contingency under a combined S5 stop of **¥248.0**. The repair's
85,000 steps / ¥236.14 and its non-GLA held-out + chat deliverables are unchanged.

Both independent reviewers approved the final plan: **Reviewer A — APPROVE** (`GLA_REVIEW_A_r3.md`,
v3.2; 16/16 tests), **Reviewer B — APPROVE** (`GLA_REVIEW_B_r3.md`, v3.2; 17/17 tests). Planner
accepts; the planning project stops here.

## 2. The lowest-cost answer (measured, not assumed)

| item | value | evidence |
|---|---|---|
| variant | GLA-S: `g = min(W2(W1x)+b, 0)`, `b=log γ`, rank 8, all 20 layers | defined in `GLA_PLAN.md` §1 |
| params | **229,240 (0.0455 %)**; gate wd=0; fp32 gate path | measured (registration 229,240 / 60 keys) |
| conversion | fp32 `max|Δlogits|` **5.34e-5** (A), 1.36–1.53e-5 (planner); **bf16 criterion loss Δ +2.53e-4** (A, 10 windows) / **+3.17e-4** (B, 2 windows) | measured on real tokens |
| kernel | **GLA-S all layers +14.7 %** step time (B, exclusive 3070, uncompiled eager upper bound); A's derived +10.3 %; last-8 +6.1 %, last-4 +3.2 % | A/B independent; carry 2–15 % |
| insertion | **post-D**: repair runs once unchanged (C then D on the non-GLA C-end); then the C-end checkpoint is adapted; **heldout-only / training-only export** | `GLA_PLAN.md` §4 |
| ladder | R1 50 M (gates 2e-4, core 0) → probe → stop/revert if Δ_marginal delta < +0.02 CFE; R2 100 M (core 5e-6); R3 150 M (core 2e-6, gates 1e-4) only if repair spend ≤¥234.7 and the R2 trend is positive | §4/§6 |
| cost | **R1 ≈¥5.7–5.9** (failure ≈¥5.3), **R2 ≈¥9.0–9.5**, **R3 ≈¥12.3–13.1**; **E[spend] ≈¥6.1**; combined stop ¥248, `gla_draw_cap = 248 − repair_spend` (¥11.86 at full repair) | A/B re-derived |
| success | `Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` CFE/wiki; held-out ≤ C-end +0.02; P(success) ≈ **0.30** | honest scenario |
| failure | revert to the non-GLA C-end; cost ≤¥9.5 (R2) and no repair weights changed | rollback |

## 3. Why this is the lowest cost, and what it is not

- **Token-dominated.** The gate is 0.045 % of the model; the kernel adds 2–15 %; the adaptation
  tokens are the bill. A 50 M first rung is **≈¥6**; that is the cost floor.
- **GLA-S is the cheapest input-dependent variant.** It is data-dependent (unlike the old scalar γ),
  but still scalar per head. The user asked for full GLA **or a relevant variant**; GLA-S is that
  variant, labelled honestly until the end.
- **Full per-channel G=8 is not cheap.** The loop prototype is +1050 %/layer; A's corrected
  vectorised kernel is +647 %/layer (≈+97 % end-to-end B=1). A production kernel ≤1.3×/layer must
  be delivered and tested before a 100 M G=8 branch (≈¥10.5) can be priced; not the lowest-cost path.
- **The main goal is protected.** Post-D insertion, heldout-only export, delta-vs-C-end gate,
  revert on any held-out regression; the non-GLA repaired chat model remains the headline.

## 4. What would change the decision

- 50 M trend gate negative → stop at rung 1 (~¥5.3), report the measured failed pilot.
- On-target 100-step probe >15 % → use last-4 layers (+3.2 %) or stop.
- Repair overrun to ¥241.19 → GLA draw ≤¥6.81; R1 only, or defer.
- A production G=8 kernel ≤1.3×/layer delivered and tested → a 100 M G=8 branch (~¥10.5) may be added;
  otherwise G=8 stays rejected.

## 5. Conditions of approval — all closed in `GLA_PLAN_v3.2` (execution checks remain)

1. Post-D insertion; D once on the non-GLA C-end; GLA export heldout-only/training-only.
2. GC0a fp32 identity ≤1e-4; GC0b bf16 criterion |Δloss| ≤0.005 (measured 2.5–3.2e-4); GC0c
   on-target 100-step probe ≤15 %.
3. GC3 is **delta vs C-end** ≥ +0.02 CFE/wiki; criterion ≤ C-end +0.02; 50 M trend gate.
4. Rung-by-rung early stop (763-step plans; R2/R3 only after the prior probe); default cap 100 M;
   150 M only if repair ≤¥234.7 + R2 trend positive.
5. Absolute per-group LR (`lr_abs`): core 0/5e-6/2e-6, gates 2e-4/2e-4/1e-4; `GLA_CORE_LR`/
   `GLA_GATE_LR` env exports; pre-spend LR/dtype asserts; core bf16, gates fp32 (`pin_gates_fp32`
   after `from_pretrained(dtype=bfloat16)`).
6. GC1 gate-stat: `|median Δb| ≤0.05`; decay bound **relative to init**
   `dec ≤ max(0.999, init_dec + 0.002)` because the repaired design-γ heads start at ≈0.999999.
7. Combined S5 **¥248.0**; `gla_draw_cap = 248 − repair_spend_at_C_end`; no repair-token cut.
8. Artifacts: `gla_kernel.py`, `gla_convert.py`, `gla_train_patch.py`, `gla_tests.py` 17/17,
   `tasks/gla_*`, Step 0p patches; `verify_export` 425-key check.
9. GLA-S label everywhere; additional goal **partially met**.

## 6. Sign-off

| role | name | verdict | evidence |
|---|---|---|---|
| Reviewer A | reviewer-a | **APPROVE (final)** | `GLA_REVIEW_A_r3.md` (v3.2) |
| Reviewer B | reviewer-b | **APPROVE (final)** | `GLA_REVIEW_B_r3.md` (v3.2) |
| Planner | planner | **ACCEPTS** | `GLA_CONSENSUS.md`, `GLA_RESPONSE_r2.md` |
| Lead | lead | **APPROVE** | this file |

The planning project stops here. No cloud spend was made (all measurements on the free RTX 3070/CPU).
Execution is a separate, explicitly authorised step under `GLA_PLAN.md`'s GC0/GC5 gates and the
combined S5 stop (¥248 / 18.0 h).
