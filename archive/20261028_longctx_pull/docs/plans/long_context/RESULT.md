# RESULT — long-context phase (PLAN_v2 Tier 0)

Status: **run in progress** (started 2026-10-28 01:31:55; 13,000 steps; ETA ≈03:50).
Fill every `pending` cell after `_lc_post_run.sh` completes; numbers come from
`logs/longctx/longctx_eval.jsonl` + `gates_baseline.json` + `g1_baselines_summary.json`.

## Run

| item | value |
|---|---|
| base | `checkpoints/longctx/base_g16k` = C1 (1 head/layer → γ 0.99995; step-0 cost +0.0243 nat) |
| plan | A1 long-docs 7,000 → A2 mixed 4,500 → A3 chat16k 1,500 = **13,000 steps = 0.852 B tokens** |
| seq / batch | 16,384 · batch 2/GPU (65,536 tok/step) · chunk 128 · chunkwise · compiled |
| lr | 2e-5 → 2e-6 cosine, warmup 100 |
| throughput | **1.67 it/s** (≈109 k tok/s); 75.9–83.1 GiB/GPU |
| data | mixA1 90.0021 % single-doc / mixA2 60.0000 %; clean pool 353 M (≥4 k) / 166.4 M (≥16 k); 2.81 passes |
| eval protocol | within-document by-position (4/8/16/32 k), needle 120/depth (10-way + null, pooled endpoint, Holm), 2 k criterion (fp32-γ + labelled bf16), two-arm Δ_marginal_long, γ-revert control |

## Gates (to fill)

| gate | rule | measured | verdict |
|---|---|---|---|
| G2 (step 7,000) 2k total vs C-end | ≤ +0.10 | pending | pending |
| G2 incremental vs calibrated base | ≤ +0.05 | pending | pending |
| G2 16 k long-tail vs P0 dev | ≤ −0.10 | pending | pending |
| G3 (step 10,800) eval 2k total | ≤ +0.10 T2 / +0.05 T1 | pending | pending |
| G3 16 k within-doc long-tail | ≤ −0.20 T2 / −0.30 T1 | pending | pending |
| G3 needle @16 k, pooled eval | Δ ≥ +0.10 and abs ≥0.18 (CI > 0) | pending | pending |
| G3 two-arm Δ_marginal_long | ≥ +0.03 T2 / +0.05 T1 | pending | pending |
| G4 final + chat-val | chat-val before/after A3 | pending | pending |
| γ-revert control | Δ(calibration) reported | pending | pending |
| 32 k zero-shot | reported (not trained) | pending | pending |
| liveness | 100 % | pending | pending |
| export | `checkpoints/longctx_16k`, 365 keys, finite | pending | pending |

## Budget

- Balance ¥144.50 at 20:07; G0.0 read R ≈ ¥70.5 at 01:25 → cap min(60, R−10) = **¥60**.
- Committed: training ¥38.6 + non-training ≈¥19.3 = ¥57.9 + ¥2.1 contingency; reserve ≈¥10.
- Projected balance after export/stop ≈ **¥20**.

## Honest verdict (to fill)

- Did 16 k context improve? by-position long-tail, needle, two-arm, and the γ-revert control together
  decide; T2 is the registered success, T1 is stretch; 32 k is a zero-shot probe only (not trained).
- Task 1 (repair) is complete and delivered separately (`docs/plans/repair_v21/RESULT.md`): criterion
  2.4885, chat-val 2.2573, exports verified. GLA-S was deferred by the O3 budget rule.
