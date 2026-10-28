# GLA recovery — team charter (round 2 of the v21_export project)

Written by the Lead, 2026-10-25 08:55 Asia/Shanghai. Same team, same protocol
(`REVIEW_PROTOCOL.md`), new objective. Budget: the repair plan's **¥250** envelope is fixed; the
team token budget remains 500 M. **Deadline: 12:00 today.** No cloud spend; the RTX 3070 is free and
may be used for measured prototypes.

## 0. Why this round exists

The approved repair plan (`PLAN.md`) deliberately **deferred full GLA**: the priced variant was
`W_g: d_model→d_model` per layer, +39.7 M params (+7.9 %), a new two-level kernel, +15–35 % step
time, and only a static per-channel pilot (≤¥8, default NO-GO). The user now asks:

> **Investigate the lowest cost to also do the GLA recovery.**

The previous NO-GO is **not** the answer we are looking for by default. The Lead wants a genuine
cost search: find the cheapest credible way to add input-dependent GLA (full or a relevant variant)
to the repair, measure the real kernel/parameter/token cost on the 3070, and show exactly how it fits
the ¥250 envelope — or prove with numbers that no variant fits.

## 1. The fixed context (do not re-litigate)

- Approved repair plan: `docs/plans/repair_v21/PLAN.md`; consensus `CONSENSUS.md`.
  85,000 steps = 5.5706 B tokens; training ¥214.69 + non-training ¥21.45 = **¥236.14 committed**,
  **¥13.86 contingency**, hard **¥250.00**; S5 stop ¥240 / 17.0 h.
- Repair shape: 2× RTX PRO 6000, ¥13.97/h, 110,755.84 tok/s, seq 2048, chunk 128, fast chunkwise,
  bf16, AdamW-8bit, `--no_decay_1d`. 1,000 steps = ¥2.5258; 1 B tokens = ¥38.5407 with 10 % overhead.
- Current model: `v21_export` is 166 M live; the repair revives 504,179,896 params (identity 0.0,
  100 % non-zero by step 3). Baseline effective context is **~256 tokens**: Δ_ablate +0.20…+0.26,
  Δ_marginal ≈0.00 (CFE −0.013 / wiki +0.018). The 2k target is a `Δ_marginal ≥+0.05` CFE / +0.08 wiki.
- Current decay is a scalar per head (`msr.gamma`, 22/layer, live median 0.685). `use_gla=true` only
  makes that scalar learnable; it is **not** GLA.

## 2. What "GLA" means here (be precise)

Input-dependent diagonal gating:
`S_t = diag(exp(g_t)) S_{t-1} + k_t v_tᵀ`, `g_t = log σ(W_g x_t + b_g)`, with `g_t` per key channel
(full) or per group of key channels (relevant variant). The current scalar γ is the special case
where all channels of a head share one constant log-decay.

A conversion is **function-preserving** if at init the gate reproduces the current scalar decay:
`b_g = log γ_h`, `W_g = 0`. The conversion test must be `max|Δlogits| ≤ 1e-4` (fp32, real tokens)
before any training.

## 3. The cost questions to answer (with measurements, not estimates)

1. **Parameter cost of the gate.** Compare:
   - full `W_g: d_model→H·k_d` (the previous +39.7 M assumption),
   - low-rank `W1: d_model→r`, `W2: r→H·k_d` for r = 4/8/16 (+0.22…0.9 M),
   - per-head scalar input-dependent `W_g: d_model→H` (+0.62 M),
   - grouped `G=8` / `G=4` gates.
   State params, % of 504 M, and whether it is genuinely input-dependent.
2. **Kernel cost.** Implement a prototype of the cheapest credible variant on the 3070 and measure
   step time vs the current fast-chunkwise kernel at seq 2048, batch 1–2:
   - intra-chunk: per-channel/group masks or `einsum` (no `[C,C,d]` blow-up),
   - inter-chunk: per-channel state decay (einsum or scan; the scalar closed-form `T@U` does not
     survive unchanged),
   - recurrent/parallel paths for decode/prefill must be covered or the plan must declare a
     training-only scope and a decode fallback.
   Report **measured % step-time penalty**, not the previous 15–35 % assumption.
3. **Training cost.** Two insertion points:
   - **Throughout the repair** (GLA from step 0): the step-time penalty applies to 85,000 steps;
     cost = ¥214.69 × penalty (e.g. +10 % = ¥21.5) — exceeds the ¥13.86 contingency unless tokens
     are cut.
   - **Post-repair recovery** (cheapest): convert the repaired checkpoint at the C-end, freeze the
     core, train gates only for N tokens, then unfreeze for M tokens; cost = (N+M) × ¥38.5407/1B
     + evals. Estimate N, M, the held-out risk, and the Δ_marginal gain.
   - **Hybrid**: start the last K layers or the longest heads on GLA during the anneal, scalar
     elsewhere; cost the partial kernel.
4. **Quality/recovery risk.** A short post-repair adaptation may not recover the pre-conversion
   quality; a full-run conversion may slow the main loss recovery. Give gates: conversion identity
   ≤1e-4; post-conversion held-out ≤ pre-conversion +0.05 after N tokens; Δ_marginal ≥+0.05 (CFE) /
   +0.08 (wiki); else revert. State the probability of success and the fallback.
5. **Where the money comes from.** Options: (a) the ¥13.86 contingency; (b) cut repair tokens
   (1,000 steps = ¥2.5258) — show the loss impact; (c) cut/trim the chat stage (5,000 steps =
   ¥12.63); (d) a small incremental budget if the user allows, stated explicitly. Recommend the
   **lowest-cost** credible option and show the arithmetic.

## 4. Deliverable

`docs/plans/repair_v21/GLA_PLAN_v1.md` (then v2, …), sections:

0. Executive summary: the cheapest credible GLA variant, total incremental ¥, where it fits, expected
   Δ_marginal/held-out, and the honest probability.
1. Definition of the variant (input-dependent? per-channel/grouped/low-rank, layers/heads covered).
2. Parameter table (params, %, where they attach).
3. Kernel prototype: code path, measured step-time at seq 2048 on the 3070, correctness/equivalence
   test, decode/prefill coverage or declared scope.
4. Insertion point and schedule: post-repair vs in-run vs hybrid; tokens, steps, LR, freeze/unfreeze.
5. Cost table in ¥: kernel/adaptation/evals/overhead; where the money comes from; total ≤¥250.
6. Recovery gates and rollback: numeric, measured before/after; revert rule.
7. Risk register: quality, kernel, throughput, decode mismatch, time.
8. Runbook: exact commands to convert, train, evaluate, export; both checkpoints kept (GLA and
   non-GLA), adopt only if it wins.
9. Rejected variants with the arithmetic that rejects them.
10. Local measurements actually run (commands + output).

Every number tagged `[measured]` / `[file]` / `[derived]` / `[assumption]`.

## 5. Process

- Same independent, identical audit protocol (`REVIEW_PROTOCOL.md`): both reviewers fill the same
  cost/evidence table, audit the same C1–C10 GLA checklist, do not read each other, send verdicts to
  the Lead only.
- Round 1: planner `GLA_PLAN_v1.md` by 10:00; reviewers `GLA_REVIEW_A_r1.md` /
  `GLA_REVIEW_B_r1.md` by 10:30.
- Round 2: planner `GLA_PLAN_v2.md` + `GLA_RESPONSE_r1.md` by 11:15; reviewers' r2 by 11:40.
- Consensus `GLA_CONSENSUS.md` + Lead `GLA_FINAL_DECISION.md` by 12:00.
- If the measured cost cannot fit ¥250 without endangering the main goal, the honest answer may still
  be NO-GO — but it must be a **measured** NO-GO with a cost table, not a repeat of the old
  assumption. The Lead will decide.

## 6. Reviewer checklist (C1–C10, same for both)

C1 definition honest (input-dependent vs static, full vs variant, layers/heads).
C2 parameter arithmetic (params, %, low-rank math).
C3 kernel correctness (conversion identity; scalar-equivalence when gates equal; decode/prefill).
C4 measured step-time (3070, seq 2048; not assumed).
C5 training cost arithmetic (tokens × ¥38.5407/1B + evals; where the money comes from).
C6 recovery gates and rollback (numeric, before/after, revert).
C7 main-goal protection (held-out not worse; Δ_marginal target; do not trade 0.05 nat of held-out for
   a context claim).
C8 runbook executability (convert, freeze, train, eval, export, adopt/revert).
C9 risk register (quality/kernel/decode/throughput).
C10 internal consistency (numbers agree across sections).

## 7. Reference map

`PLAN.md`, `CONSENSUS.md`, `FINAL_DECISION.md`, `REVIEW_A_r4.md`, `REVIEW_B_r6.md`,
`evidence/LEAD_MEASUREMENTS.md`, `Papers/03_Gated-Linear-Attention_2312.06635.pdf`,
`retnet_hf/modeling_retnet.py`, `retnet_hf/retention_fast.py`, `scripts/repair/plan_*.py`.
