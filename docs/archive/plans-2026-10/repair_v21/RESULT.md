# RESULT — repair `v21_export` + GLA-S

Status: **in progress** (R1 training, 2026-10-27 ~12:15). This file is filled at each gate; the live
execution log is `RUN_STATE.md`, per-gate evidence in `P0_EVIDENCE.md`, code state in `CODE_BASE.md`.

## Headline numbers (to fill)

| item | value |
|---|---|
| Baseline criterion | **3.5027** (published 3.5023; per-file 3.8609/2.8393/3.5005/2.7466/3.7320) |
| P0.5 A/B | rev 3.5221→2.9943 (Δ−0.5278); ctl 3.5027→3.0100 (Δ−0.4927); gap −0.0351 → **GO revive-first** |
| G1 (step 14,000) | **criterion 2.7270** (baseline 3.5027, T1 target 2.85 already beaten). Per-file 3.1128 / 1.8336 / 2.8208 / 2.4180 / 2.6747. Δ_ablate +0.2011, Δ_marginal +0.0170, valid 4.3e-03. Gate rule ≤3.08 → **continue unchanged**. |
| G2 (step 54,000) | **criterion 2.5209** (baseline 3.5027). Per-file 2.8952 / 1.6249 / 2.6373 / 2.2446 / 2.4422. Δ_ablate +0.2075 (γ2 applied), Δ_marginal +0.0202. Gate ≤2.95 → continue (R2 launched). |
| G3 (C-end, step 76,000) | **criterion 2.4885** (baseline 3.5027) → **T1 met** (target ≤2.85). Per-file 2.8187 / 1.6407 / 2.6485 / 2.2485 / 2.3742. Δ_ablate +0.2105, Δ_marginal +0.0211 (C-min PASS; C-T1 not met: CFE 0.0209 < +0.05, wiki 0.0184 < +0.08 — as the plan predicted, long context partially addressed). Liveness 1.0. |
| G4 (after chat, step 81,000) | **chat-val 2.2573** on the chat export (C-end 3.1064) → T1 ≤2.46 met, stretch ≤2.30 met; post-D held-out criterion 2.5898 = C-end+0.1013 → **0.0013 over the +0.10 bound**, so per plan the headline stays the C-end export and the chat model is labelled separately. Both exports: 365 keys, 0 prefixed, 504,179,896 non-zero (100 %). |
| Train−val gap at C-end | pending |
| Liveness | **504,179,896 / 504,179,896 non-zero (100.000000 %)** at checkpoint-14000; in-run `[gamma] live=100.000000 %`; slab audit silent after the expected step-1 cascade (868). The "half the parameters never train" bug is fixed. |
| Δ_ablate / Δ_marginal at C-end | pending |
| Chat-val (after D) | **2.2573** (chat export); 3.1064 on the C-end export |
| Spend | balance ¥144.50 at 20:07 → estimated R ≈¥79.6 at 00:45 (13.97/h); G0.0 cap = ¥60 → full 13,000-step long-context plan funded |
| GLA-S | pending (budget cap decides; additional goal only) |

## Incidents (all fixed; details in `P0_EVIDENCE.md`)

1. SlabAudit sampled grads in a callback → backward-hook rewrite.
2. FreezeReadSide same bug → backward hooks; freeze wiring added.
3. **Fused CE backward wrong in this env** → root cause of all divergences; training now runs with the
   chunked weighted CE (`RETNET_FUSED_CE` unset, code interlock requires `RETNET_ALLOW_FUSED_CE=1`).

## Files / paths

- Instance `autodl2`, repo `/root/autodl-tmp/RetNet`.
- R1: `checkpoints/repair_v21/run1/` (54,000 steps); gates copied to `checkpoints/repair_v21/gates/`.
- R2: `checkpoints/repair_v21/run2/`; C-end = `checkpoint-22000`.
- Exports (planned): `checkpoints/retnet_500m_repair_heldout/` (C-end, 365 clean keys),
  `checkpoints/retnet_500m_repair_chat/` (R2 final).
- Logs: `logs/repair_v21_planner/{run1.out,run2.out,g1_eval.log,g2_eval.log,g3_eval.log,health.log}`.





## Final verdict (repair phase, 2026-10-28 01:35)

- **Main target achieved:** held-out 5-file criterion **2.4885** vs baseline **3.5027** (−1.014 nats),
  T1 target ≤2.85 met with margin; every file improved (3.8609→2.8187, 2.8393→1.6407, 3.5005→2.6485,
  2.7466→2.2485, 3.7320→2.3742). Liveness **504,179,896 / 504,179,896 (100 %)** at the C-end.
- **Chat:** chat-val **2.2573** on the chat export (C-end 3.1064) — T1 ≤2.46 and stretch ≤2.30 met.
  Post-D held-out criterion 2.5898 = C-end + 0.1013, i.e. **0.0013 over the +0.10 bound**, so per plan the
  headline is the **C-end export** and the chat model is delivered separately (labelled variant).
- **Context (2k metrics):** C-min PASS (Δ_ablate +0.2105, Δ_marginal +0.0211); **C-T1 not met**
  (CFE +0.0209 vs +0.05, wiki +0.0184 vs +0.08) — exactly the plan's registered expectation, and the
  reason the long-context phase was authorised next.
- **Exports:** both 365 clean keys / 0 `_orig_mod.` prefixes / 100 % non-zero, `from_pretrained` loads,
  finite loss on real val tokens.
- **GLA-S:** **not trained** — Tier-0 long-context phase takes the remaining budget (O3, documented in
  `docs/plans/long_context/DECISION.md`); conversion/identity checks deferred.
- **Budget:** balance ¥144.50 at 20:07; repair consumed to R ≈ ¥70 at 01:25 (13.97/h); G0.0 cap ¥60 →
  the 13,000-step long-context run is funded; projected end balance ≈ ¥22.
- Incidents: three execution bugs found and fixed (slab-audit grad timing, freeze grad timing, fused-CE
  backward) plus three evaluator bugs during the long-context P0; all documented in
  `P0_EVIDENCE.md` / `CODE_BASE.md` / `docs/plans/long_context/EXECUTION_STATE.md`.
