# GLA G=8 extension — feasibility and conditional branch (Lead addendum)

Written by the Lead, 2026-10-25, after the closed GLA round. **Status: optional, not part of the
approved default.** **User clarification (same day): this is a suggestion, not a hard requirement.**
The approved plan remains `GLA_PLAN.md` (GLA-S, post-D, 50/100 M ladder); the G=8 branch is documented
flexibility only and no work is authorised on it unless the user asks. This addendum records that G=1
can be extended to G=8 without redesigning the gate or the conversion, and defines the exact
conditional branch that would let the user switch on future training performance.

## 1. Is G=1 → G=8 possible? Yes.

The GLA-S gate is the `G=1` special case of the grouped gate. The extension is mechanical:

| piece | G=1 (delivered) | G=8 extension |
|---|---|---|
| gate output | `W2: r→H` (22) | `W2: r→H·G` (176) |
| bias | `b ∈ R^H` | `b ∈ R^{H·G}`, init `b[h,g]=log γ_h` for every g |
| params/layer (r=8) | 11,462 | `r·d + r·H·G + H·G` = 12,848 |
| total, 20 layers | 229,240 (0.045 %) | **256,960 (0.051 %)** |
| kernel | scalar cumulative mask `[B,H,nc,C,C]` | per-group cumulative mask `[B,H,nc,C,C,G]`, per-group `q_g·k_g`, sum over g |
| conversion | `b=log γ` | same, broadcast over groups; function-preserving |

The math is the grouped-GLA chunkwise form (GLA paper §4.2): within a chunk,
`Σ_g (q_g k_gᵀ) ⊙ D_g` with `D_g[i,j]=exp(G_i,g−G_j,g)`; across chunks the state decay is per key
group. The `G=1` code is the `g=1` slice of that tensor. The current `gla_kernel.py` G>1 path raises
`NotImplementedError`; Reviewer A built a corrected vectorised prototype at **16.928 ms/layer** vs
**2.265 ms** scalar (**+647 %/layer**, ≈+97 % end-to-end at B=1). The FLOP lower bound is ~+7 %;
the gap is implementation/launch overhead, not mathematics.

**So the blocker is performance, not possibility.** A production kernel (fused group matmuls, one
`einsum` with the group dim, or a Triton kernel) must be delivered and measured at **≤1.3× scalar
per layer** before a G=8 arm is affordable. That is a local engineering task (3070, no cloud spend),
not a ¥ item. If it measures >1.3×, the branch stays off and GLA-S remains the plan.

## 2. The conditional branch (only if the GLA-S pilot is positive)

The GLA-S R1 50 M rung is the first decision point. If its `Δ_marginal` delta vs C-end is **≥ +0.02
CFE** (positive trend), the user may choose the G=8 head-to-head **instead of** the GLA-S 100 M
extension:

| arm | tokens | kernel | cost | what it measures |
|---|---:|---|---:|---|
| GLA-S R1 (already run) | 50 M | +14.7 % (upper bound) | **≈¥5.7–5.9** | does input-dependent scalar gating help? |
| G=8 arm (optional) | 50 M | ≤1.3×/layer production kernel | **≈¥6.2** (at 1.3×) | does per-channel grouping beat GLA-S at equal tokens? |
| **combined** | 100 M | | **≈¥11.9–12.1** | head-to-head at the same C-end, same data, same tokens |

Both arms start from the same **post-D C-end** checkpoint, use the same 50 M tokens, the same
`val_pack`, and the same `plan_eval --ctx-ablation` probe. Adopt G=8 only if:
`Δ_marginal(G=8) − Δ_marginal(GLA-S) ≥ +0.02` CFE (or wiki), held-out ≤ C-end +0.02, and the combined
spend ≤ the ¥248 stop. Otherwise keep GLA-S.

**Budget fit:** ¥5.9 + ¥6.2 = **¥12.1** at the 1.3× kernel target, inside the ¥13.86 contingency
(≈¥1.8 buffer). At a 1.5× kernel it is ≈¥12.5 (≈¥1.4 buffer); at 2.0× it is ≈¥13.5 (≈¥0.4), too thin
to recommend. This branch **replaces** the GLA-S 100 M extension; it does not add a third arm. If the
repair underspends (≤¥234.7), the 150 M rung remains a separate option; otherwise the 50+50 M
head-to-head is the maximum that fits.

## 3. What the user gets

- **Default:** GLA-S, as approved — 50 M ≈¥6, 100 M ≈¥9, P(success) 0.30, additional goal partially
  met.
- **Optional switch:** if the GLA-S 50 M trend is positive **and** a production G=8 kernel measures
  ≤1.3×/layer, run the 50 M G=8 arm (≈¥6.2) for a measured GLA vs GLA-S head-to-head on this model.
  If G=8 wins, the additional goal upgrades from "partially met" (GLA-S) to "relevant variant
  delivered" (per-channel grouped GLA); if not, GLA-S stays.
- **No change to the repair, the default budget, or the S5 ledger**; the branch is inside the same
  ¥248 combined stop and only activates on a positive GLA-S trend and a measured kernel.

## 4. Evidence and limits

- Parameter arithmetic: `r·d + r·H·G + H·G` = 11,264 + 1,408 + 176 = 12,848/layer; ×20 = 256,960.
- Kernel: A's corrected vectorised G=8 is +647 %/layer; the loop prototype +1050 %; the FLOP lower
  bound +7 %; production-kernel target ≤1.3× remains **unmeasured** (that is the gate).
- Quality: the only GLA vs GLA-S comparison is the GLA paper's Table 4 (340M/7B, from-scratch
  training ppl): full GLA 14.77, data-dependent scalar gate 15.56, RetNet 16.55 — ≈5 % ppl advantage
  for full GLA over GLA-S. It is not a measurement on `v21_export`; the 50 M head-to-head is what
  would produce one.
- The branch is a **flexibility**, not a promise; the default plan and the "partially met" status
  stand until the G=8 arm actually wins.
