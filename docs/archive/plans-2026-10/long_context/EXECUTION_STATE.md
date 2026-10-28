# Long-context phase — execution state (updated 2026-10-28 01:30)

## Status: G1 nearly complete → GO expected

Repair finished 00:42 (C-end criterion **2.4885**; chat-val **2.2573**; exports 365 keys / 100 % live).
Staging fired 00:42, G1 block 00:45. Evaluator had three bugs (Lead-fixed, listed below); C-end dev
criterion and C1/C3 costs are measured, the 16 k rate gate is measured, baseline suite is finishing.

## G0 (all gates)

- **G0.0 balance:** ¥144.50 @20:07 − 13.97/h → **R ≈ ¥70.5 at 01:25 → cap = min(60, R−10) = ¥60** →
  full **13,000-step** plan (committed 57.90 + contingency 2.10 ≤ 60, reserve ≈10).
- **G0.1 data:** strict audit **50/50 PASS** (incl. MinHash); mixA1 90.0021 % / mixA2 60.0000 % single-doc.
- **G0.2 code:** instance pytest **84/84**; all task/plan `--dry` OK.
- **G0.3 export/γ:** C-end export 365 keys / 20 γ / 0 prefixed / 100 % non-zero; γ audit fp32 written;
  C1 n_changed=20 (1 head/layer → 0.99995), C3 n_changed=39.
- **G0.4 instance:** 2×PRO6000, ≥30 GB free after prune, ¥13.97/h.

## G1 (P0) results

| item | value |
|---|---|
| C-end dev criterion (fp32-γ) | **2.4885** (repair-comparable bf16-γ label 2.4958) |
| calibrated base C1 cost | **+0.0243 nat** (≤ +0.10 ✓, preferred) |
| calibrated base C3 cost | +0.0460 nat (≤ +0.10 ✓) |
| selected `base_g16k` | **C1** (1 head/layer → γ 0.99995) |
| 16 k compiled rate | **1.66 it/s** (60-step probe; 65,536 tok/step → 108.8 k tok/s) |
| 16 k eager rate | **OOM at batch 2/GPU** → eager fallback must use batch 1/GPU |
| peak GPU memory (compiled) | **≈83.1 GiB/GPU** (GO bound ≤88 GiB ✓) |
| chat-val C-end / calibrated base | 3.1064 / 3.1402 |
| baselines | dev+eval by-position 4/8/16 k + needle 120/depth for C-end (done) and calibrated base (running); 32 k zero-shot done |

## Lead fixes during G1 (evaluator only; no data/model change)

1. `reload_gamma_fp32` routed through `load_state_dict`, which casts fp32 γ into the bf16 parameter
   (0.99995→1.0) and failed its exactness assert → replaced with direct fp32 assignment.
2. `eval_bypos` used the shared `_ce_from_logits` helper without importing it → NameError on the first
   by-position run → call-time import from `scripts.repair.plan_eval`.
3. My own baseline shell passed `--all` as a metric selector (it is a slice option) and used a wrong path
   for the calibrated base → corrected and rerun.

## GO/NO-GO line (sign after baselines finish)

> **GO** iff (R ≥ 60 ✓ 70.5) AND (audit ALL PASS ✓) AND (G1 candidate cost ≤ +0.10 ✓ +0.0243; fp32 γ ✓)
> AND (R16 ≥ 1.25 it/s ✓ 1.66; peak ≤ 88 GiB ✓ 83.1) → launch
> `nohup bash logs/longctx/_launch_longctx.sh tasks/longctx_run.json` (13,000 steps; A1 7,000 / A2 4,500 /
> A3 1,500; lr 2e-5→2e-6; save/eval 1,000; monitor pack `val_16k_flat`).

## Run monitoring

- G2 at step 7,000 / G3 at 10,800 via offline checkpoint evals; G4 at 13,000 (`_lc_post_run.sh` runs the
  full suite: eval criterion, by-position 4/8/16/32 k, needle 120/depth, two-arm, γ-revert control,
  chat-val, export check).
- In-run monitor = `val_16k_flat` 100 rows; S2 stop rule on two consecutive +0.10 rises.
- Stop rules S1–S10 per PLAN_v2 §4.5. Eager fallback needs batch 1/GPU (documented).
