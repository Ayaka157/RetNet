# GLA_CONSENSUS — GLA recovery round: agreed plan and signatures

Date: 2026-10-25 (round 2 of the v21_export project). **No cloud spend was made.** The plan is an
execution-time add-on to the approved repair; it does not modify the repair's deliverables.

## 1. The agreed plan (record)

| artefact | path | status |
|---|---|---|
| **Final plan** | `docs/plans/repair_v21/GLA_PLAN.md` | **AGREED** (= final record copy of `GLA_PLAN_v3.2.md`) |
| Revision trail | `GLA_PLAN_v1.md`, `GLA_PLAN_v2.md`, `GLA_PLAN_v3.md`, `GLA_PLAN_v3.1.md`, `GLA_PLAN_v3.2.md` | kept unchanged on disk |
| Reviewer answers | `GLA_RESPONSE_r1.md` (A r1 B1–B8, B r1 B1–B15), `GLA_RESPONSE_r2.md` (A r2 C1–C5, B r2 C1–C4) | every ID answered; all conditions closed |
| Lead decision | `GLA_FINAL_DECISION.md` | APPROVE (all plan conditions closed in v3.2) |
| Delivered code | `scripts/repair/gla_kernel.py` (GLA-S kernel + gate), `gla_convert.py` (convert/load/check, `pin_gates_fp32`), `gla_train_patch.py` (P8 optimizer/LR module: absolute `lr_abs`, `FreezeCoreUntil`, **`GateStatCheck`** (GC1, relative decay bound), `GLA_CORE_LR`/`GLA_GATE_LR` rung wiring, pre-spend group-LR print, `--selftest`), `gla_bench.py`, `gla_probe.py`, `gla_tests.py` (**17/17 pass**: identity, forward+gradient equivalence, registration, round-trip, converted-load gate count/fp32, absolute LR groups, env rung LRs, freeze callback no-kwargs, GateStatCheck + design-γ relative bound, group wd, frozen-core invariance, gate-grad audit, G>1 `NotImplementedError`), `gla_smoke.py` (quarantined run) | tested on CPU; no GPU runs this round |

**Plan in one paragraph.** Add the cheapest credible input-dependent gating — **GLA-S**: one
input-dependent scalar log-decay per head, `g = min(W2(W1x)+b, 0)`, `b = log γ`, low-rank r=8,
**229,240 params (0.0455 %)**, function-preserving at conversion (fp32 `max|Δlogits| = 1.36–1.53e-05`;
bf16 criterion loss delta **+2.53e-4 nat** `[measured-A]`). Insert **post-D**: the repair runs once
unchanged (C then D on the non-GLA C-end; approved chat deliverable), then the instance stays warm and
the **C-end checkpoint** is adapted; the GLA export is **heldout-only** and the non-GLA model remains
the headline/serving model. **Rung-by-rung early stop**: R1 (763 steps = 50 M; core absolute LR 0,
gates 2e-4) → eval + `ctx-ablation` → if `Δ_marginal` delta vs C-end < +0.02 CFE, stop and revert
(≈¥5.3); else R2 (100 M; core 5e-6, gates 2e-4) → probe → R3 (150 M; core 2e-6, gates 1e-4) only if
the repair underspent (≤¥234.7) and the R2 trend is positive. Combined stop **¥248.0**;
`gla_draw_cap = 248 − repair_spend_at_C_end` (¥11.86 at full repair ⇒ default R1–R2). Cost: R1
≈¥5.7–5.9, R2 ≈¥9.0–9.5, R3 ≈¥12.3–13.1; **expected spend ¥6.1**; failed-pilot default ≈¥5.3–9.0.
Gates: GC0a fp32 identity ≤1e-4, GC0b bf16 criterion |Δloss| ≤0.005 nat, GC0c on-target 100-step
kernel probe ≤15 %, GC1 gate-stat (`|median Δb| ≤0.05`; decay bound **relative to init**, `≤ max(0.999, init_dec+0.002)`, because the repaired design-γ heads start at ≈0.999999), GC2 held-out ≤C-end+0.02,
GC3 delta vs C-end ≥+0.02 CFE/wiki, GC4 training-only scope, GC5 export verified (425 keys for r=8).
Kernel carry is the measured bracket **2–15 %** (A derived +10.3 %, B measured +14.7 % exclusive,
B=1); G=8 is **not priced** (no production kernel; A's corrected design +647 %/layer).

## 2. Signatures

| role | verdict | statement |
|---|---|---|
| **Reviewer A** | **A FINAL: APPROVE** (r3, on `GLA_PLAN_v3.2`) | r2 C1–C5 closed in v3; final items 1–3 closed in v3.1/v3.2: delivered `GateStatCheck` GC1 callback (+T13), per-rung `GLA_CORE_LR`/`GLA_GATE_LR` wiring (+T14), and the **design-γ relative decay bound** (`dec ≤ max(0.999, init_dec + 0.002)`, revived γ≈0.999999 heads exempt from the absolute bound, +T13b); P8.2 core-bf16/gates-fp32 dtype pin verified. A's one non-blocking doc note (absolute 0.999 wording) is applied in v3.2. A's test count at sign-off: **16/16** (planner suite prints **17/17** incl. the real-model identity test). |
| **Reviewer B** | **B FINAL: APPROVE** (r3, on `GLA_PLAN_v3.2`) | r2 C1–C4 closed in v3; final items: (1) `GLA_CORE_LR`/`GLA_GATE_LR` readers + Step 0p/4–6 exports (verified closed in v3.1), (2) **P8.2 training-path `from_pretrained(..., dtype=torch.bfloat16)` + `pin_gates_fp32(model)` + step-1 assert core bf16 / gates fp32** (v3.2, real code), (3) `glA_gate_lr` typo fixed to `gate_lr_from_env()`; GC1 bound made relative to init for design-γ heads. B's test count at sign-off: **17/17**. |
| **Planner** | **ACCEPTS** | executed the review protocol to the letter; final plan `GLA_PLAN.md` = `GLA_PLAN_v3.2.md`; no GPU, no cloud spend. |
| **Lead** | **APPROVE** (`GLA_FINAL_DECISION.md`) | all plan conditions are closed in v3.2; the remaining GC0/GC5 checks are execution gates, not plan conditions. Round closed on the r3 signatures. |

## 3. Residual risks and residual dissent

1. **The additional goal is partially met, not met.** GLA-S is input-dependent but **scalar per head**;
   full per-channel/grouped GLA is not delivered in this envelope (no production kernel; measured
   corrected G=8 prototype +647 %/layer ≈ +97 % end-to-end). The G=8 branch is conditional only.
2. **Quality is probabilistic.** P(`Δ_marginal` delta ≥+0.02 by 150 M) ≈ **0.30** `[assumption]`; the
   baseline effective context is ≈256 tokens (`Δ_marginal ≈0`), so this is a genuinely uncertain
   experiment, not a promised recovery. The 50 M trend gate bounds the spend (~¥5.3 expected failure).
3. **Kernel penalty on the real 2-card compiled stack is unmeasured** (no cloud spend). GC0c measures
   it on the rented instance and aborts >15 %; the cost carry is the measured bracket 2–15 %, and the
   last-4/last-8 variants (+3.2 %/+6.1 % measured-B) are the fallback if the probe is too high.
4. **2-rank DDP freeze behaviour is untested locally** (one 3070); the design freezes via absolute
   `lr_abs=0` and never toggles `requires_grad`, precisely to be DDP-safe; the 2-rank smoke is a
   paid-instance test, stated not claimed.
5. **The GLA export is training/chunkwise-eval only** (decode/prefill stay scalar γ); it is not a
   serving candidate, and the non-GLA repaired chat model remains the deliverable.
6. **No repair token is cut** in the recommended path; if the repair overruns, the GLA draw shrinks by
   the `gla_draw_cap` rule (R1 only at cap ¥6.81; R2/R3 deferred or a separate short instance at the
   Lead's explicit choice).

**Final-test evidence (v3.2):** `python scripts/repair/gla_tests.py` → **17/17 pass** (16 fast + real-model identity; `T13b` design-γ and `T15` training-path included); `python scripts/repair/gla_train_patch.py --selftest` → OK (absolute LR groups, no-kwargs freeze callback, GC1 GateStatCheck with relative bound, rung env LRs).

— end of consensus —
