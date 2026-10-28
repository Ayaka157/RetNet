# Cross-validation of the two independent reviewers (round 1)

Purpose: the user asked for two *independent, identical* auditors so their results can be
cross-checked. Reviewer A (numbers/evidence) and Reviewer B (code/systems) were given the same
`BRIEF.md` and the same `REVIEW_PROTOCOL.md`, worked without reading each other's files, and filled
the same X1–X15 table + C1–C12 checklist. This note compares their independent measurements. It is
not a substitute for their reviews; it records where two separate measurements agree and where the
plan must resolve a difference.

## 1. Agreements (independent measurements, same value)

| # | quantity | A | B | status |
|---|---|---|---|---|
| X1 | total params | 504,179,896 | 504,179,896 | agree |
| X2 | non-zero params | 165,983,160 (32.92 %) | 165,983,160 (32.916 %) | agree |
| X3 | exactly zero | 338,196,736 | 338,196,736 | agree |
| X4 | live widths | 0–17 in 768 / out 768; 18–19 in 1024 / qk-out 1024; residual write 768 all layers | same | agree |
| X5 | live heads | 12/22 (0–17), 16/22 (18–19); value 1536/2048 | same | agree |
| X6 | growth-affine zeros | 78/82; 4 β_new[0:256] at L18/19, absmax 0.028721 / 0.251610 / 0.041152 / 0.209913 | same | agree |
| X7 | data tokens | train non-sky 2,307,246,540; zh 1,247,202,821; en/math 1,060,043,719; skypile 504,097,083; val 5,470,698; criterion 4,454,400 | same (total 2,816,814,321 incl. val) | agree |
| X10 | cost | ¥35.0370/1B pure, ¥38.5407/1B w/ 10 % | ¥35.04 / ¥38.54; ¥250 = 6.49 B | agree |
| X12 | tokens/param | 12.87 nominal, 39.10 live, 19.19 new | 12.9 / 39.1 | agree |
| X13 | baseline | 3.502742 (4,454,400 tok); documented 3.5023 | 3.502742 | agree |
| — | revival identity | 0.000 (seq 128) | 0.000 (seq 256, 2 chunks) | agree |
| — | β-zeroed negative control | 6.93 (seq 128) | 7.430345 (seq 256) | agree, different seq |
| — | step-0 non-zero ratio | 290,481,068 / 504,179,896 = 57.61 % | same | agree |
| — | gradient coverage | per-tensor: 72 zero-grad tensors at step 1, 0 at step 2 | per-element: 48.05 % → 6.86 % → 0 % at steps 1/2/3 | **B is stricter; use B's metric** |

## 2. Differences that are protocol, not fact

1. **X14 baseline Δ_ctx**: A adopted the Lead's +0.2038 (15×2048 windows, tail 256);
   B measured +0.1435 (2×2048 windows, tail 512, state-reset with absolute rotary offsets).
   Both are positive and both contradict the "Δ_ctx ≈ 0" suspicion. The difference is the tail
   length/sample, not a contradiction. Resolution: the plan must fix **one** protocol
   (B's state-reset with absolute offsets is the technically correct counterfactual; the Lead's
   simpler last-256 truncation is cheaper). Quote the protocol with the number.
2. **X9 passes**: A computed 6.0 B @55 % zh = 2.65 passes; B computed 6.4 B @55 % = 2.8 passes.
   Different assumed total, same formula. Resolution: the plan's own stage table decides.
3. **X15 GLA parameterisation**: A counted **28,160 direct per-(layer, head, key-dim) decay
   parameters** (20×22×64) — a learned vector γ, *not input-dependent*; B counted
   **+46,464 params/layer (+0.93 M, 0.18 %) for an input-dependent low-rank gate** and
   +31,022/layer for a scalar input-dependent gate. These are different designs, not different
   arithmetic. Resolution: the plan must name the variant and its parameterisation explicitly.
   The additional goal ("full GLA, not just scalar γ") requires the input-dependent form; a direct
   vector γ is only a per-channel constant and would not satisfy it.

## 3. Where both reviewers independently reached the same *negative* conclusion

- One-shot γ reset is budget-destroying: B measured +2.27…+2.70 nat and Δ_ctx flipping negative;
  the Lead's sweep measured +2.0…+2.6 and the same sign flip. No reviewer disputes the direction.
- The reference bf16 chunkwise path is broken; the fix is one dtype cast, and the training path is
  `RETNET_FAST_CHUNKWISE=1` (import-time). Both reviewers reproduced the crash/fix.
- The 95 %-live preflight rejects the correct revival (57.61 % at step 0). B measured the
  `SystemExit`; A's plan audit must require the manifest+gradient replacement.
- `grow_500m.py` cannot be the repair vehicle (no 272 M local, wrong assumptions); the in-place
  per-layer surgery is the only route. Both agree.

## 4. Context: the one apparent contradiction, resolved (added 02:05)

Reviewer A/Lead reported Δ_ctx = +0.20…+0.24; Reviewer B's state-carry sweep reported ≈0
(−0.013 CFE / +0.018 wiki). Both are right:
- **Ablation** (zero state, same absolute offset 1792): short-pass loss 3.788 vs full 3.540 → **+0.248**
  (Lead re-run, `scripts/repair/common_ctx_protocol.py`, windows 0–1). Context helps.
- **Marginal** (state from 256 tokens vs full 2048): **−0.0135 CFE / +0.0175 wiki** → the extra 1536
  tokens add nothing. Effective context ≈256 tokens.
So the plan must report **both** metrics and target `Δ_marginal` for the 2k goal; the ablation +0.20
is not 2k evidence. This is a metric-definition cross-validation, not a factual disagreement.

## 5. Consequence for the final decision

The two auditors are measuring the same object and agree on every hard number except the two
protocol choices above and the GLA parameterisation. That is the cross-validation the user asked
for. The plan is acceptable only if it (a) uses B's stricter per-element gradient audit, (b) fixes
one Δ_ctx protocol and quotes it, (c) names the GLA variant and parameter count, and (d) resolves
the 57.61 % preflight blocker with a manifest, not a threshold change.

Round-2 numbers (after PLAN_v1/v2) will be appended here if they move.
