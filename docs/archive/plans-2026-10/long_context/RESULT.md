# RESULT — long-context phase (PLAN_v2 Tier 0)

Status: **COMPLETE 2026-10-28 04:20.** Run: 13,000/13,000 steps, `TRAINING DONE`, 1.55–1.67 it/s.
Export: `checkpoints/longctx_16k` (365 clean keys, 0 prefixed, finite loss).

## What ran

| item | value |
|---|---|
| base | `checkpoints/longctx/base_g16k` = C1 (1 head/layer → γ 0.99995; step-0 criterion cost +0.0243) |
| plan | A1 long-docs 7,000 → A2 mixed 4,500 → A3 chat16k 1,500 = **13,000 steps = 0.852 B tokens** |
| seq/batch | 16,384 · batch 2/GPU (65,536 tok/step) · chunk 128 · chunkwise · compiled; 75.9–83.1 GiB/GPU |
| lr | 2e-5 → 2e-6 cosine, warmup 100 |
| data | mixA1 90.0021 % single-doc / mixA2 60.0000 %; clean pool 353 M (≥4 k) / 166.4 M (≥16 k); 2.81 passes |
| eval | within-doc by-position 4/8/16/32 k, needle 120/depth (10-way + null, pooled endpoint), 2 k criterion (fp32-γ + labelled bf16), two-arm Δ_marginal_long, γ-revert control |

## Final gate table (G4, eval slice, fp32-γ pinned)

| metric | baseline (C-end / calibrated) | final | gate | verdict |
|---|---|---|---|---|
| 2 k criterion total | 2.4885 (C-end) | **2.5524** | T2 ≤ +0.10 / T1 ≤ +0.05 | **T2 PASS** (+0.0639), T1 fail |
| 2 k incremental | 2.5128 (calibrated base) | 2.5524 | T2 ≤ +0.05 | **PASS** (+0.0396) |
| 16 k within-doc long-tail | 3.2841 (C-end eval) | **2.5942** | T2 ≤ −0.20 / T1 ≤ −0.30 | **PASS both** (−0.690) |
| by-position 4 k / 8 k long-tail | 3.2124 / 3.2300 | 2.5941 / 2.5967 | — | −0.62 / −0.63 |
| needle @16 k, pooled eval (120/depth) | 0.1000 (chance ≈ 0.10) | 0.0978 | T2 Δ ≥ +0.10 and abs ≥ 0.18 | **FAIL** (Δ −0.002) |
| needle @8 k / @4 k | 0.1161 / 0.2678 | 0.1117 / 0.2572 | — | −0.004 / −0.011 (flat) |
| two-arm Δ_marginal_long @16 k | +0.0418 (C-end) | **+0.0407** | T2 ≥ +0.03 absolute | PASS absolute, **no margin gain** |
| 32 k zero-shot by-position | not trained | long-tail 3.0214 (slope +0.231) | reported only | degraded as expected |
| chat-val after A3 | 3.1064 (C-end) | 2.6193 | reported only | better than C-end, worse than the repair chat export 2.2573 |
| liveness | 100 % | 100 % | — | PASS |
| export | — | 365 keys / 0 prefixed / finite | — | PASS |

## γ-revert control (calibration contribution)

Same final weights with the 20 calibrated heads reverted to the C-end values:
by-position 16 k long-tail **2.6036** vs 2.5942 (Δ ≈ −0.009 nat), needle 0.0930 vs 0.0978.
→ The γ calibration contributed **≈0.01 nat at most**; the long-context LM gain came from the
long-document training data/distribution, not from the decay calibration. The calibrated heads also
relaxed during training (max γ 0.99995 → 0.99945 by step ~9 k), so the prior eroded.

## Verdict (honest)

- **Registered success criterion T2 is NOT fully met**, because the needle-in-haystack gate fails
  (16 k retrieval stays at chance). The phase nevertheless delivers a real, measured long-context result:
  within-document long-tail LM loss improves by **−0.69 nat** at 16 k (T1 level), the 2 k criterion
  regresses only **+0.064** (T2 level), 4 k/8 k improve equally, and the exported checkpoint is clean.
- The mechanism is **not** the γ calibration (control shows ≈0.01 nat); it is the long-document training
  data. The plan's core hypothesis ("16 k ability is a decay problem") is therefore **falsified in this
  Tier-0 form**: fitting long documents improves long-range LM loss, but functional retrieval does not
  emerge at 0.5 B/0.85 B tokens.
- 32 k was never trained (zero-shot only, degraded: long-tail 3.02, slope +0.23) — the user's 32 k goal
  needs Tier 1/2 funding and likely a retrieval-oriented objective (e.g., needle-style training), not just
  long-document LM.
- G2/G3 intermediate checkpoint gates could not be recomputed post-hoc: `save_total_limit=4` pruned
  `checkpoint-7000/10800`; the in-run monitor (val_16k_flat, steps 1 k…13 k: 2.354 → 2.353, flat, no S2
  trigger) and the final G4 numbers stand. Documented deviation.
- Chat: A3 restored part of the chat ability (chat-val 3.1064 → 2.6193) but the repair's chat export
  (2.2573) remains the product chat model.

## Budget

- Balance ¥144.50 at 20:07; repair ended with R ≈ ¥70.5 (01:25) → G0.0 cap ¥60.
- Long-context phase: training ¥38.6 + non-training ≈¥20 = ≈**¥59**; projected end balance ≈**¥22–25**
  (13.97/h). Reserve intact.

## Artifacts

- `checkpoints/longctx_16k/` — 16 k long-context export (365 keys).
- `checkpoints/retnet_500m_repair_heldout/` — repair C-end export (headline).
- `checkpoints/retnet_500m_repair_chat/` — repair chat export (labelled variant).
- Logs: `logs/longctx/{longctx_eval.jsonl,gates_baseline.json,gates_final.json,post_run.log}`, plans/reviews.
