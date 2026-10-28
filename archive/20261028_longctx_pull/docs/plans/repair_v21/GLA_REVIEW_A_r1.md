VERDICT (round 1, on `GLA_PLAN_v1.md`): **REJECT** — 8 blocking findings (B1–B8). The direction is
right (post-repair, function-preserving conversion, early-stop ladder paid from the ¥13.86
contingency, non-GLA headline kept, honest P≈0.30), but v1 mislabels the recommended variant as GLA,
has a cost table that does not reconcile and double-charges cold starts, contradicts its own ¥248
combined stop, has no 50 M trend gate (so a failed pilot can cost ~¥10–13), ships a grouped kernel
path that crashes, and lists runbook artifacts that do not exist. All are fixable; none requires new
cloud spend.

# GLA_REVIEW_A_r1 — independent audit of GLA_PLAN_v1

Reviewer A (numbers & evidence). Inputs: `GLA_CHARTER.md`, `GLA_PLAN_v1.md`, `GLA_LEAD_COST_NOTES.md`,
planner artifacts (`scripts/repair/gla_kernel.py`, `gla_bench.py`, `logs/repair_v21_planner/gla_*.json`),
and my own 3070 measurements (`scripts/repair/verify_a_gla_*.py`, saved in
`docs/plans/repair_v21/GLA_REVIEW_A_measurements.json`). Independence kept: I did not read
`GLA_REVIEW_B_r1.md`.

## 0. What I measured myself (the numbers this review rests on)

All on the free RTX 3070, bf16, seq 2048, chunk 128, H=22, kd=64, vd=128, real tensor shapes,
fwd+bwd over the retention call (5–8 iterations after warm-up; runs done while the GPU was otherwise
idle — confirmed 200–900 MiB used, 5–15 % before each run):

| kernel (per layer, seq 2048, B=1) | fwd+bwd ms | vs baseline | notes |
|---|---:|---:|---|
| shipped baseline `retention_fast.chunkwise_batched` | **2.265–2.330** | — | current repair kernel |
| **planner's shipped G=1 kernel** | **3.884–3.924** | **+67…73 %** | works; constant-gate equivalence max&#124;Δout&#124; = 9.8e-4 bf16 (my harness) |
| **planner's shipped G=8 path** | — | — | **CRASHES**: `einsum` subscripts mismatch after permute (see B5) |
| **my corrected vectorised G=8** (same design, subscripts fixed) | **16.928** | **+647 %** | works; constant-gate equivalence 9.8e-4 bf16 |
| my earlier loop-based G=8 prototype | 26.795 | +1050 % | the number the plan quotes; not the delivered design |

B=2: baseline 4.025 ms, loop G=1 6.745 (+67.6 %), loop G=8 42.160 (+948 %). End-to-end 504 M model
(`v21_export`, B=1, seq 2048, fwd+bwd, no optimizer state): **301.5 ms**, peak 5.76 GiB; 20 baseline
kernel calls = 45.3–46.6 ms ⇒ **attention share 15.0–15.5 %** on this un-compiled batch-1 path — an
*upper bound* for the 2×PRO6000 compiled batch-16 training stack, not a transferable measurement.
Derived end-to-end penalties: all-layer G=1 **+10.3 %** (B=1), last-4 **+2.1 %**, corrected G=8 all
**+97 %** (not +162 %). **None of these substitutes for an on-target measurement** (B8).

Parameter arithmetic (re-derived, matches my formula `r·d + r·H·G + H·G` per layer):

| variant | per layer | total | % of 504,179,896 | input-dependent |
|---|---:|---:|---:|---|
| V1 G=1 r=8 (recommended) | 11,462 | **229,240** | **0.0455 %** | yes (scalar/head) |
| V2 G=1 r=8, last 4 | 11,462 | 45,848 | 0.0091 % | yes, partial depth |
| G=1 r=4 / r=16 | 5,742 / 22,902 | 114,840 / 458,040 | 0.023 / 0.091 % | yes |
| V3 G=8 r=8 | 12,848 | 256,960 | 0.0510 % | yes (8-channel groups) |
| V4 per-channel r=8 | 23,936 | 478,720 | 0.0950 % | yes (per channel; needs G=64 kernel) |
| per-head linear d→H | 30,998 | 619,960 | 0.1230 % | yes |
| V5 full d→H·kd | 1,983,872 | 39,677,440 | 7.8697 % | yes (per channel) |
| static per-channel | 1,408 | 28,160 | 0.0056 % | **no** |

`[derived]`; V1 totals match the plan exactly, and "173× smaller than V5" checks out
(39,677,440/229,240 = 173.1).

## 1. Blocking findings

**B1 (C1 — claim honesty; Lead decision.) The headline is an input-dependent *scalar* gate (GLA-S),
not GLA.** The exec summary recommends "input-dependent scalar decay (grouped GLA with G=1)" and
§9 rejects G=8, i.e. the delivered additional goal is a scalar-decay variant. Per the Lead's written
decision, V1 must be labelled exactly **“input-dependent scalar decay (GLA-S), not per-channel GLA”**,
the additional goal recorded as **partially met**, and G=8 kept as a **conditional branch** — 100 M
adaptation, ≈¥10.5, allowed only if a production grouped kernel measures **≤1.3×/layer** — not as a
cheap default and not as "grouped GLA with G=1". Required: rename in §0/§1/§6/§9, add the conditional
G=8 branch with its kernel acceptance criterion, and state the partial-met status in the exec summary.

**B2 (C5/C10 — budget vs the ¥248 combined stop.)** The Lead's fixed rule: combined stop **¥248.0**,
`gla_draw_cap = 248.0 − repair_spend_at_C_end`; at full repair commitment ¥236.14 the cap is
**¥11.86**, so rungs 1–2 are the default and the 150 M rung is allowed only if
`repair_spend_at_C_end ≤ ¥234.7` **and** the 100 M trend is positive. v1 says this in prose in §5 but
its table states “**all rungs fit the ¥13.86 contingency**” and recommends a 150 M cap; its own
numbers contradict that: rung-3 total **12.77–13.23** > **11.86**. Required: exec summary, §5 and
GC5 must all use the ¥248 rule; default recommendation = **100 M cap**, rung 3 conditional on the
measured C-end spend.

**B3 (C5 — fixed-cost line double-counts; rung totals do not reconcile.)**
(a) The plan charges “3 extra cold starts (ladder run, D restart, export) = 3×0.07 h×13.97 = ¥2.93”.
The insertion point is C-end on the same instance: conversion+identity are minutes, the ladder starts
with one warm compile (¥0.7–1.0), D continues from the adopted/non-adopted model in the same session,
and export is only paid on adoption. The correct fixed cost is **≈¥1.5–2.0**, not ¥2.93 plus a
separate D restart.
(b) The rung totals are not reproducible from the rows: my sum for rung 1 (conv 0.70 + starts 2.93 +
tokens 1.97–2.12 + evals 0.30 + probes 1.70 + D 0.25–1.26) = **7.85–9.01**, not the stated 8.27–8.42;
rung 2 and 3 only reconcile if tokens are counted as *cumulative* (correct: 3.85–4.24 at 100 M,
5.90–6.36 at 150 M) — but then the rung-1 lower bound is wrong by ~0.4. The 100 M token row prints
“2.93–4.24” (lower bound should be **3.93**), the revert row prints “12.52–11.97” (reversed), and
“6 evals × 0.05 = 0.30” has no units (0.05 h would be ¥4.19; 0.05 ¥ is too low for a 4.45 M-token
eval).
(c) Corrected with the Lead's fixed-cost guidance: **50 M ≈ ¥5.5–6.5, 100 M ≈ ¥7.5–8.5,
150 M ≈ ¥9.5–11.0** (with kernel penalty; +D penalty 0.25–1.26 only if adopted). Failure at 150 M
without adoption ≈ **9.4–10.4**, still above the “failed pilot ≤¥9” guidance → B4.
Required: one itemized ¥ table with explicit units, cumulative token accounting, corrected fixed cost,
and totals matching the rows.

**B4 (C6 — failed-pilot cost and the missing 50 M trend gate.)** GC3 (Δ_marginal pass) is only
evaluated “at the candidate rung where the held-out condition is first met”; since conversion is
identity-preserving, GC2 passes at rung 1, so the plan can run to the 150 M cap before learning that
Δ_marginal never moved — cost ≈¥9.4–10.4 (no D) or ≈¥12.8–13.2 as printed, above both the Lead's
≤¥9 guidance and the ¥11.86 cap. Required: **50 M trend gate** — at rung 1 require
`Δ_marginal ≥ +0.02` CFE (or a monotone improvement ≥+0.02/100 M, measured with the full
`plan_eval.py --ctx-ablation` probe) else stop and revert (cost ≈¥5.5–6.5); at rung 2 require
`≥ +0.03`/positive trend before funding rung 3. Budget **3 ctx probes** (the plan counts 2×0.85).

**B5 (C3/C10 — the shipped grouped kernel crashes; the G=8 cost is quoted from a non-delivered
design.)** `scripts/repair/gla_kernel.py::gla_chunkwise` G>1 path raises
`RuntimeError: size of tensor a (8) must match tensor b (128) at non-singleton dimension 5`: after
`qr = q.view(B,H,nc,C,G,kdg).permute(0,1,2,4,3,5)` the tensor is `(b,h,n,G,C,kdg)`, but the einsum
subscripts `"bhncgk,bhndgk->bhncgd"` treat dim 3 as C and dim 4 as G. The plan's §3 claims the
grouped kernel is “implemented … T[b,h,g,i,j] contracted with einsum” while §10.3 admits the path was
“erroring … and is being fixed for v2” — those two statements cannot both stand. I built the
corrected vectorised version of the planner's design and measured it: **16.928 ms/layer (+647 %)**,
constant-gate equivalence 9.8e-4 bf16 — i.e. the design is real but ~1.6× cheaper than the +1050 %
loop prototype the plan quotes; end-to-end at B=1 it is ≈+97 %, not +162 %. Required:
(i) state the kernel status honestly (G=1 delivered/working; G>1 broken, not measured, not claimed);
(ii) if G=8 is to be a conditional branch, ship a fixed kernel + correctness test and use its measured
number (my corrected design is a starting point, not a production kernel);
(iii) never cite “measured G=8 equivalence” until it passes.

**B6 (C8/C10 — runbook references files and patches that do not exist.)** Verified absent:
`scripts/repair/gla_convert.py`, `tasks/gla_l1.json`, `tasks/gla_l2.json` (and `gla_r*.json`), the P8
patches to `retnet_hf/modeling_retnet.py` (gate submodule + three retention paths) and to
`retnet_hf/train.py` (gate/core param groups, per-group LR schedule for `--resume`), and the repair-plan
amendment that splits R2 at the C-end (76,000) so the ladder and D can run as described. Without them
runbook steps 1–6 fail at the first command. Required: ship the files/diffs (or exact code blocks),
plus: a `--resume` path that changes per-group LR (the plan relies on resuming R1 with core lr=5e-6 and
gates 2e-4), and the amended repair runbook fragment (C-stop, ladder, D-from-chosen-model, S5
amendment).

**B7 (C6/C7 — adoption gate misses the chat/export conditions.)** GC0–GC5 cover identity, stability,
held-out, Δ_marginal, decode and spend, but the final GLA export is adopted into the repair run whose
D stage then determines chat quality: GC5 must include the repair plan's G4 conditions —
**chat-val ≤2.60** on the final export and **`verify_export` clean (365 keys + gate keys, no
`_orig_mod.`)** — otherwise a GLA export with worse chat could be adopted while only the criterion is
checked. Also state the GC4 decode tolerance numerically (e.g. 32-token continuation ≤1e-3 relative in
bf16) and that the parallel-prefill⇄chunkwise equivalence test must pass after P8.

**B8 (C4 — step-time is measured on the wrong configuration; the 2–10 % is an assumption.)** §3
honestly says the 2-card compiled penalty is not measured, but then carries “2–10 %” into every cost
line and the exec summary. The charter requires the measured penalty for the chosen variant. My 3070
B=1 numbers (attention share 15.5 % un-compiled) bound the *kernel* cost but not the training stack.
Required: add an on-target **G0.7-GLA probe** to the runbook — convert, run 100 steps at the real
config (batch 16/GPU, compiled, 2 cards), compare to 1.69 it/s; abort/re-plan if >15 % (plan has the
threshold but no command or cost line); budget ~¥0.5. Report V1, V2 and (conditional) production-G=8
penalties separately.

## 2. Corrections of numbers (with arithmetic)

| # | v1 statement | corrected value | arithmetic |
|---|---|---|---|
| 1 | “all rungs fit the ¥13.86 contingency”; rung 3 12.77–13.23 | rung 3 violates the **¥248** rule at full repair (cap 11.86); default rungs 1–2 | 248−236.14 = 11.86 < 12.77 |
| 2 | 3 cold starts ¥2.93; rung1 ¥8.27–8.42; 150M ¥12.77–13.23 | fixed ≈¥1.5–2.0; **50M ≈5.5–6.5, 100M ≈7.5–8.5, 150M ≈9.5–11.0** | recomputed rows, cumulative tokens, corrected starts |
| 3 | 100 M token row “2.93–4.24” | **3.93–4.24** | 3.85×1.02…1.10 |
| 4 | revert row “12.52–11.97” | ≈**9.4–10.4** (no D) / ≤11.6 (with D) | corrected range, ordered |
| 5 | G=8 prototype +1050 % → all-layer +162 % | design-level **+647 %** → **+97 %** end-to-end at B=1 | my corrected vectorised kernel: 16.928 vs 2.265 ms |
| 6 | V4 “really V3 with more params” | **no**: per-channel needs a G=64 kernel; V3 is G=8 | param formula r·d + r·H·G + H·G |
| 7 | “expected ≈¥11.5” | ≈**¥8–9.5** after fixed-cost correction (P=0.30, mostly 50–100 M stops) | expected-value over corrected rung costs |
| 8 | kernel equivalence “6.1e-4 = 3e-7 relative” | state the **bf16 tolerance** (e.g. ≤5e-3) and keep the fp32 identity gate absolute ≤1e-4 | plan's own identity 1.53e-5 fp32 passes |
| 9 | “6 evals × 0.05 = 0.30” | 3 evals for a 150 M ladder (every 750 steps over 2,289 steps) ≈¥0.4–0.7; units must be ¥ | 2,289/750 = 3.05 |

## 3. Independent cost/feasibility table (for cross-validation)

| item | my number |
|---|---|
| conversion identity (upstream claim) | 1.53e-5 fp32 CPU ≤1e-4 ✓ (plan's own JSON) |
| V1 gate params | 229,240 = 0.0455 % (✓ plan) |
| kernel penalty V1 (all layers) | +67–73 % kernel; **+10.3 %** end-to-end at 3070 B=1 (upper bound); on-target unmeasured |
| kernel penalty V2 (last 4) | +2.1 % at B=1 (derived from V1) |
| G=8 corrected design | +647 % kernel; +97 % end-to-end at B=1; **not production-ready** |
| contingency / combined cap | 13.86 / 248−236.14 = **11.86** |
| corrected ladder totals | 50 M 5.5–6.5 · 100 M 7.5–8.5 · 150 M 9.5–11.0 |
| failed pilot (no pass, no adoption) | at 50 M ≈5.5–6.5; at 150 M ≈9.4–10.4 → needs the 50 M trend gate |
| Δ_marginal targets | +0.05 CFE / +0.08 wiki (same as repair C-T1), baseline ≈0 |
| P(success) | 0.30 is defensible (I would not contest 0.2–0.4); P(Δ_marginal move at 50 M) lower |
| in-run hybrid all-layer G=1 | +10.3 % × ¥214.69 = **¥22.1** upper / ¥4.3 lower → not fundable at upper bound; and it would make GLA the headline (policy conflict) — rejection stands |

## 4. What is right in v1 (credit where due)

- Post-repair insertion at C-end + function-preserving conversion + frozen-core gates-only phase +
  low-LR unfreeze is the correct cheap structure; no repair tokens cut; non-GLA headline kept.
- Parameter arithmetic, gate-compute overhead (0.02 %) and memory estimate are correct.
- The parameterization fix is right (`g=min(z,0), b=log γ, exp(g)=γ`; charter's `log σ`/`b=log γ`
  would be wrong and needs `logit`), and the plan states it.
- The early-stop ladder idea, per-rung held-out bit (GC2 ≤ pre+0.02), Δ_marginal target, exact
  rollback, separate export and honest P≈0.30 are the right ingredients.
- The kernel-equivalence direction is sound: constant-gate GLA reproduces the scalar kernel in my
  independent test (9.8e-4 bf16 absolute; relative small).

## 5. Non-blocking suggestions

1. Gate LR 5e-4 for 229 k new parameters is aggressive; the γ dose–response says decay changes cost
   held-out. Consider 1–2e-4 with a monotone `decay ∈ [0.05,1]`/held-out check at 25 M (cheap) before
   the 50 M gate.
2. The adaptation mix is `repair_anneal` (83 % zh); add one English/math diagnostic at adoption (the
   repair plan's per-file criterion table already gives it) so an English regression is visible.
3. Note that the low-rank `W1` gets no gradient while `W2=0` (standard LoRA-style init); state it so
   the first rung is understood as learning `W2,b` only.
4. The G=8 conditional branch (Lead-mandated) should reuse my corrected kernel as the reference
   implementation and define the acceptance test: production kernel ≤1.3×/layer vs baseline,
   constant-gate equivalence ≤5e-3 bf16, decode path present, then cost it at 100 M (~¥10.5).
5. V2 (last-4 layers) is the natural fallback if the on-target probe shows >15 %; keep it costed and
   labelled “partial depth”.

## 6. What I verified myself / what I could not

**Verified with commands and observed output:** kernel fwd+bwd timings (baseline, planner G=1,
planner G=8 crash, corrected G=8, loop prototypes) at B=1/B=2; end-to-end 301.5 ms and 15.5 %
attention share at B=1; parameter table by formula; budget rows and corrected totals; artifact
existence checks for every runbook path; plan-vs-notes consistency reads; the planner's own
identity/equivalence JSONs.

**Could not verify:** 2-card PRO 6000 compiled step time (no cloud spend — must be a P0 probe);
decode/prefill paths (not implemented); the ladder's Δ_marginal trajectory and P(success) (that is the
pilot's job); a production grouped kernel (does not exist).

**Bottom line for v2:** the plan can be approved once (i) V1 is labelled GLA-S and the G=8 conditional
branch is stated, (ii) the ¥248 rule/cost table/fixed-cost/trend-gate corrections (B2–B4) are in, (iii)
the grouped kernel is either fixed+tested or honestly declared non-delivered (B5), (iv) the runbook
artifacts/patches exist (B6), (v) adoption includes chat/export gates (B7), and (vi) an on-target
step-time probe is in the runbook (B8).
