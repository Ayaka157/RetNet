# Final decision — repair `v21_export` under ¥250

Belongs to: `docs/plans/repair_v21/`. Lead: `lead`. Team: `planner`, `reviewer-a`, `reviewer-b`.
Protocol: `REVIEW_PROTOCOL.md`. Approved plan: [`PLAN.md`](PLAN.md) (copy of `PLAN_v5.md`).
Consensus: `CONSENSUS.md`. Date: 2026-10-25, 02:0x Asia/Shanghai.

## 1. Decision

**APPROVE — the plan is complete and authorised for execution, subject to its own P0 gates and S5
hard stop.** Both independent reviewers approved without remaining blocking findings:

- Reviewer A: **APPROVE** (round 4, `REVIEW_A_r4.md`; E1–E4 closed, E5 documentation).
- Reviewer B: **APPROVE, unconditional** (round 6, `REVIEW_B_r6.md`; C1–C4 closed and re-verified).
- Planner: accepts the final state and records it in `CONSENSUS.md`.

This document authorises **planning completion**, not cloud spend by itself. Execution starts with
the plan's P0 gates (`PLAN.md` §8.1) and stops on S5 (¥240 / 17.4 h GPU). The committed budget is
**¥236.14** with **¥13.86** contingency against the hard **¥250** cap; 85,000 GPU steps = 5.5706 B
tokens on 2× RTX PRO 6000 at ¥13.97/h.

## 2. What the plan actually delivers

| user goal | plan | honest status |
|---|---|---|
| **Use the full 504 M parameters** | function-preserving revival: 296.5 M non-zero at rest (read-side columns must start at 0), **504,179,896 non-zero after 3 AdamW steps**, all 1,920 slabs gradient-covered from step 2 (the delivered `plan_verify.py` set); step-0 logits bit-identical (`max|Δlogits| = 0`) | **measured**; the L18/19 768:1024 block opens after step 0 (one-sided identity), intended and monitored |
| **2 k long context** | measured baseline: Δ_ablate **+0.25** (context helps), Δ_marginal **≈0.00** → effective context ≈256 tokens. γ0 free long-decay new heads, γ1 top-4 live heads →0.98 (+0.02), γ2 top-6 →0.99 at run-2 start (+0.106, conditional) | **partially addressed, not restored**; the 2 k target is a measured `Δ_marginal ≥ +0.05` (CFE) / `+0.08` (wiki); C-T1 may fail and the plan says so |
| **Various text types** | natural-ratio mix (54.06 % zh / 45.94 % en+math), per-domain 5-file profile, Chinese-heavy anneal (83.16 % zh), 0.328 B chat SFT | plausible; the local corpus has no code data, so code ability is not claimed |
| **Lower loss / PPL** | 3.5023 → **T1 ≤2.85**, central **2.79**, 80 % interval [2.60, 3.02], P(≤2.85) ≈0.55, P(≤3.10) ≈0.85 | **to be measured**; the 3.5023 start is a forgetting artefact (the same architecture reached 2.8471 at 1.147 B balanced tokens) |
| **Additional: full GLA** | full input-dependent GLA costs +39.7 M params (+7.9 %) and a new two-level kernel (+15–35 % step); not funded. A static per-channel (grouped) variant is offered as a conditional ¥8 pilot, explicitly **not** full GLA | **deferred, not silently dropped**; the main goal is not guaranteed (P≈0.55), which is exactly the condition under which the additional goal may be deferred |

Plan shape: 85,000 GPU steps (A/B 2×2,000 + heal 14,000 + main 40,000 + anneal 22,000 + chat 5,000),
two runs, one cosine per run, seq 2048, chunk 128, fast chunkwise, bf16, AdamW-8bit,
`--no_decay_1d`, fused CE. Training ¥214.69 + measurement/staging/restart ¥21.45 = **¥236.14**;
contingency **¥13.86**; a GLA pilot would leave **¥5.86**. Wall ≈19.5 h; 20 h rental window.

## 3. Why this is the right plan

- **Revival is the only route to goal 1.** The checkpoint is a 166 M model in a 504 M paid shell;
  shrinking is a scaling-law tie at fixed FLOPs and fails the "full 504 M" goal. The fixed-growth
  surgery is function-preserving at step 0 and trainable by step 2; keeping the shell dead is
  strictly dominated.
- **The quality target is evidence-based.** v21 reached 2.8666 at 0.983 B and 2.8471 at 1.147 B on
  the same local pretrain data before the code/math phase destroyed it; the repair replays that data
  without a code-only phase. 2.79 is a three-slope scenario, not a promise; the minimal deliverable
  (≤3.10) is still a large improvement on 3.5023.
- **The risk is gated.** A 2×2,000-step A/B measures the revival transient before the ¥141 A+B
  spend; heal-first and gate-freeze/write-side-only fallbacks are written and funded. G1/G2/G3 have
  numeric stop actions; S5 stops at ¥240.
- **The limitations are in the plan.** 2k effective context is not guaranteed (baseline ~256);
  full GLA is not funded; the 5-file criterion uses the same sources as training (2.50 Chinese
  passes), with repetition and train/val gap monitored.

## 4. What would change the decision

- P0.5 gap > +0.05 nat against revival and the fallback fails → the all-504 M goal is at risk; the
  minimal deliverable is the healed unrevived model plus the revival artifact, reported honestly.
- G0.6 baseline outside 3.5023 ± 0.02 → re-derive every threshold from the printed formula.
- G0.7 throughput <1.45 it/s → stop; 1.45–1.60 → drop D / trim C.
- G1 >3.35 or G2 >3.10 → stop, export the best checkpoint, do not spend the contingency on a new idea.
- C-T1 fails at G3 → report "2 k effective context partially addressed", not "restored".

## 5. Residual risks accepted in writing (Lead)

1. **Context**: effective context is ~256 tokens today; the plan targets `Δ_marginal ≥ +0.05` but
   C-T1 may fail. This is the weakest goal; it must not endanger the loss goal.
2. **Quality**: 2.79 central with P(≤2.85) ≈0.55 is a scenario, not a guarantee; the minimal
   deliverable is ≤3.10.
3. **Revival transient**: measured +0.083 nat at 0.82 M tokens against revival; gated by P0.5 at
   0.1–0.26 B, with fallbacks.
4. **Data**: 2.50 Chinese passes / 1.82 EN passes on the local corpus; no code data; the criterion
   is on the same sources as training.
5. **GLA**: deferred; a static per-channel pilot may run only if T1/T2 is met and ≥¥5 remains after
   D. Full GLA is a future round.
6. **Execution**: throughput/disk/eval overhead are assumed until P0 measures them; the plan has
   explicit gates for each.

## 6. Sign-off

| role | name | verdict | evidence |
|---|---|---|---|
| Reviewer A | reviewer-a | **APPROVE** | `REVIEW_A_r4.md`, `REVIEW_A_audit_slabs.json` |
| Reviewer B | reviewer-b | **APPROVE (unconditional)** | `REVIEW_B_r6.md` |
| Planner | planner | **ACCEPTS** | `CONSENSUS.md`, `RESPONSE_r3.md` |
| Lead | lead | **APPROVE** | this file |

All three team members agree, and the Lead's final judgment is recorded above. **The planning
project stops here.** No cloud spend was made (the paid remote stayed off; all local work used the
free RTX 3070 or CPU). Execution is a separate, explicitly authorised action under `PLAN.md`'s P0
gates and S5 stop (¥240 / 17.0 h); the worst-case committed spend is ¥245.05 < ¥250.

Residual limitations the user should read before authorising execution: 2 k effective context is
**partially addressed, not restored** (baseline `Δ_marginal ≈ 0`, effective context ≈256 tokens;
target `+0.05` CFE / `+0.08` wiki); the quality point estimate 2.79 is a scenario with P(≤2.85)≈0.55;
full GLA is **not** delivered within ¥250 (only a labelled static per-channel pilot, default NO-GO);
the corpus is local-only (no code data) and the criterion shares sources with training (2.50 Chinese
passes). These are in the plan and in `CONSENSUS.md` §3.
