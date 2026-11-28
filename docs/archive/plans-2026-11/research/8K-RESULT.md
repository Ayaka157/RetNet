# 8k GLA-S experiment — result (2026-11-13)

**Verdict: long-document adaptation PASS; effective 8k context FAIL. Not released.**
The final model is `checkpoints/posttrain/lm8k_gla_chat` (remote checkpoint; instance shut down).


> **Gate status note (2026-11-13):** the evaluator returns a point estimate for the two-arm metric;
> the registered +0.02/CI>0 gate cannot be formally evaluated. The point estimate is negative and the
> checkpoint is not released. This is a “point estimate not passed / CI unavailable” result, not a
> proven zero.

## Run

- Budget session: **¥88.12 available**, 2×RTX PRO 6000 at ¥16.72/h; GPU container started
  07:12:44 and was shut down at ~11:05 (≈3.87 h, **≈¥64.7** estimated provider time).
- Base: `base_8k_c1_99975` converted to GLA-S `base_8k_c1_gla8` (rank 8, 20 layers,
  +229,240 gate params; function-preserving max|Δlogits| 1.2e-5).
- Training: **12,000 steps @8,192**, batch 4/GPU ×2, 0.786 B tokens, frozen γ,
  `GLA_CORE_LR=5e-6`, `GLA_GATE_LR=2e-4`; then **1,000 steps @2,048** repair with
  `GLA_CORE_LR=2e-6`, `GLA_GATE_LR=1e-4`.
- Data: `data_cache/8k/mix8k` 70/20/10; held-out eval unchanged.
- GLA serving and training paths were validated locally before spending.

## Seed-relative result

| metric | seed v21.3 | `lm8k_gla_chat` | Δ / gain | gate |
|---|---:|---:|---:|---|
| 2k criterion | 2.591362 | 2.559693 | **−0.031669** | PASS (≤+0.03) |
| 8k long-tail | 3.243222 | 2.964826 | **−0.278396** | PASS (≤−0.15) |
| 8k two-arm | +0.049144 | +0.045053 | **−0.004091** | **FAIL** (need +0.02) |
| chat concise cap | 0/18 | 0/18 | 0 | PASS |
| chat unclosed | 0/18 | 0/18 | 0 | PASS |
| chat median tokens | 64 | 56 | −8 | PASS (20–150) |
| needle digit acc @8k | — | 0.1206 (360 items, fixed template) | diagnostic only | — |
| γ / gate integrity | 20 heads, max .999750 | same, equality 0.0 | — | PASS |

`docs/8k-gate.json` equivalent: T2 2k PASS, long-tail PASS, two-arm FAIL. The run is a
**negative on effective 8k context**: the GLA-S model improved within-document LM loss and
chat/retention, but did not improve the paired two-arm metric.

## Interpretation

- Long-document modelling at 8k works: within-document long-tail loss dropped 0.278 nat while
  2k quality improved.
- Effective 8k context did not: the two-arm marginal gain stayed flat (and was 0.004 lower than seed).
  This matches the v21.2/v21.3 pattern: LM-only long-context training does not create long-range
  retrieval behaviour at this scale/budget.
- The chat gate passes, but that gate measures stopping/length, not identity/relevance quality; the
  known weak identity/greeting behaviour is unchanged.
- No HF release and no change to the served v21.3 chat model. The 8k checkpoint is an experiment
  artifact, not a release.

## Next options (not executed)

1. Add held-out-template long-range retrieval/needle supervision to the 8k mix (explicit objective,
   not LM-only) and gate on held-out two-arm/needle; this is the only remaining route to effective
   context within the architecture.
2. Accept a clearly labelled 8k long-document variant (long-tail + 2k/chat pass) without claiming
   effective context.
3. Do not repeat the scalar C1 route: it degraded two-arm at step 0 and was rejected.
