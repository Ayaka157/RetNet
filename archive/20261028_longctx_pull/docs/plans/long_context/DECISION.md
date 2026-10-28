# DECISION — long-context phase (`docs/plans/long_context/`)

**Status: SIGNED by the Lead (2026-10-27 ~21:00). USER AUTHORISED TIER 0 at 21:03: "Execute Tier 0 tonight".**

## Signature

- Approved document: **`PLAN_v2.md`** (the `PLAN_v1.md` + both reviews are kept as the audit trail).
- Planning procedure completed: draft (`PLAN_v1.md`) → independent reviews (`REVIEW-A.md` numerical,
  `REVIEW-B.md` systems; both **APPROVE-WITH-FINDINGS**) → v2 with a finding→fix map in `§0.1`
  (every blocker/major/minor addressed) → Lead signature here.
- Registered success criterion: **T2** (T1 is stretch). 32 k is a zero-shot probe in Tier 0, not trained.

## Binding decisions

1. **Track: A (long-context continued pretraining at 16 k)**, from the repair **C-end held-out export**,
   with the A3 16 k chat tail. Full post-training (B1/B2) only in Tier 1/2.
2. **Budget rule (G0.0):** balance `R` is re-read after repair's final bill; phase spend cap
   `= min(60, R − 10)`. At the current trajectory `R ≈ ¥67` → cap ≈ **¥57**, which selects the **12,000-step**
   row of §6.3 (`A1 6,800 / A2 3,700 / A3 1,500`), committed ≈ ¥55–57, reserve ≥ ¥10.
3. **GLA-S:** no training rung funded from this phase (it is a 2 k pilot and competes with the 16 k goal).
   Conversion + GC0a/b/c identity checks (≈¥2.5) only if `R ≥ ¥80`; otherwise deferred and reported.
4. **O4:** no no-GPU staging (0.5-core limit); staging/build is GPU-instance time (~15 min).
5. **O5:** publishable-clean pool only (Wikimedia + Gutenberg; community corpora excluded from the
   published lineage).
6. **No long training starts before the §13 GO/NO-GO line.** Hard stops: phase spend ≥ cap, 16 k rate
   < 1.05 it/s → 8 k fallback, two-window monitor regression, liveness < 99.99 %, disk < 15 GB.
7. **Deliverable:** `checkpoints/longctx_16k` export (or 8 k fallback), a result table separating
   "more tokens" from "γ calibration" (γ-revert control), honest limitations, and the machine stopped
   after the local pull unless the user recharges first.

## Execution authorization

- The user must authorise spending the remaining ≈¥57 on Tier 0. If the answer is "hold", the plan is
  executed later against a recharged balance; the plan file is self-contained and resumable.
- Default if no answer by the time repair exports finish (~01:40): **do not start the phase**; stop the
  machine after exports/verification to protect the reserve, and report the plan as ready-to-run.

