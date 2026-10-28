# Reviewer protocol — identical, independent, cross-validated

Both reviewers audit the **same plan against the same checklist with the same arithmetic**, and
neither sees the other's draft. The Lead diffs the two independent result tables afterwards. This
is deliberate: agreement between two independent measurements is evidence; a division of labour
between them is not.

## 0. Inputs

Both reviewers get: `BRIEF.md`, the repository, and (after their independent phase) the current
`PLAN_v*.md`. No reviewer-specific hints, no private numbers from the Lead that are not in
`BRIEF.md` or the evidence directory. If the Lead later supplies a measurement, both get it.

## 1. Phase 1 — independent derivation (before reading the plan)

Fill the table below from the repo yourself. Put it in `REVIEW_*_rN.md` §"Independent
cross-check". Every row needs the command/formula you used. Do not peek at the planner's numbers
first; the point is to have two clean measurements.

| # | quantity | how to derive |
|---|---|---|
| X1 | total parameters | config arithmetic or `state_dict` sum |
| X2 | non-zero parameters (value) | count `p != 0` |
| X3 | exactly-zero parameters | X1 − X2 |
| X4 | live hidden width per layer (list) | non-zero columns of `q_proj` |
| X5 | live heads / value width per layer | non-zero rows of `q`/`v` and `out_proj` cols |
| X6 | `gamma_new`/`beta_new` zero pattern (which of the 82 are truly zero) | direct tensor check |
| X7 | `pretrain_v2` tokens: total / Chinese / English / skypile / val | sum `.npy` headers; classify by filename |
| X8 | proposed training tokens and Chinese share (from the plan, recomputed independently) | stage steps × token/step |
| X9 | Chinese passes = Chinese train tokens / 1.247B; English passes likewise | arithmetic |
| X10 | cost per 1B tokens (pure and with overhead) | ¥13.97/h ÷ 3600 ÷ 110,756 tok/s |
| X11 | grand total ¥ and GPU-hours of the plan | sum stage table |
| X12 | tokens per parameter: nominal (504M) and live (~166M) | X8 ÷ X1 / X2 |
| X13 | expected final held-out and Δ vs 3.5023, with uncertainty | plan's own claim + your check |
| X14 | Δ_ctx baseline and target | plan's definition + your check |
| X15 | GLA added params, step-time penalty, go/no-go | plan annex + your estimate |

## 2. Phase 2 — full-plan audit, fixed checklist

Audit **every** row, not a specialty subset. Mark `PASS` / `FAIL` / `UNVERIFIABLE` with evidence.

- **C1 Fact base**: are the diagnosis and baselines right (params, dead structure, γ, per-domain
  losses)? Any claim contradicted by the files?
- **C2 Surgery**: is the tensor-level surgery complete and correct for both layer classes
  (18×d768 and 2×d1024)? Is step-0 function preservation actually proved, not asserted? Is
  gradient coverage proved by a test that fails on the broken recipe? Are init scales justified?
- **C3 Context/γ**: is the target γ schedule defensible, is the transition cost measured or at
  least bounded, is Δ_ctx measurable with the current code, and is the "2k capable" threshold
  meaningful?
- **C4 Data**: token counts, unique tokens, passes, Chinese share, acquisition cost/lead time,
  tokenizer compatibility, eos/document-boundary audit, val/train disjointness, packing.
- **C5 Budget**: every multiplication, overhead, contingency, total ≤¥250, wall-clock ≤ the
  deadline of the rental; is the token count physically reachable at the assumed throughput?
- **C6 Gates**: numeric, measurable before money is spent, with a real action and a defined
  minimal deliverable if a gate fails.
- **C7 Training systems**: optimizer/decay groups, LR, batch/seq, DDP, compile, fused CE,
  checkpoint retention, resume semantics, export key count and loading.
- **C8 Evaluation**: are baselines measured on the same path as training (fast chunkwise, 2048,
  chunk 128)? Is the documented 3.5023 comparable? Single seed caveats? Chat-val protocol?
- **C9 GLA**: is full/grouped GLA actually specified (kernel, mask, state, init), is it
  function-preserving at step 0, what is the measured/estimated throughput cost, and is the
  go/no-go rule sufficient to protect the main goal?
- **C10 Runbook**: can a cold, off instance execute it in order? Missing steps, wrong paths,
  restart traps, data staging, export, shutdown.
- **C11 Risks**: are the top risks the right ones, with probability/impact/mitigation/trigger?
- **C12 Consistency**: do the numbers agree across sections (abstract vs tables vs runbook)?

## 3. Verdict rules (identical for both)

- `APPROVE`: no unresolved blocking finding; all C1–C12 are PASS or explicitly out of scope with
  a written reason.
- `APPROVE WITH CONDITIONS`: only non-blocking conditions remain, each with an owner and a
  check that can be run before spending money.
- `REJECT`: any C-row FAIL that changes the recommended plan, the budget, or the success claim.

Blocking findings use IDs `B1, B2, …` and the format: **claim → evidence → why it changes the
plan → required fix**. The planner must answer each ID in `RESPONSE_rN.md` with
accept/reject + evidence; a rejected blocking finding escalates to the Lead, it does not silently
disappear.

## 4. Cross-validation by the Lead

The Lead compares the two reviewers' X1–X15 tables. Any disagreement beyond rounding is resolved
by a third measurement by the Lead before the final decision. Both reviewers must also state:
**what I verified with a command and saw output for**, and **what I could not verify**. An
unverified claim is not a PASS.

## 5. Independence

- Do not read the other reviewer's file before submitting your own round-N review.
- Do not coordinate verdicts with the other reviewer.
- You may read the planner's `RESPONSE_rN.md` and `PLAN_vN.md`, and must re-audit the changed
  sections; unchanged sections may be carried forward with a note.
- Send your review to the Lead only (`send_message target="lead"`); the Lead forwards summaries.
