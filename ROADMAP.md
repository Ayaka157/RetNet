# ROADMAP

Status: 2026-11-29.

Current mainline: **SWA-RetNet-v2 (513M, 4k)** pretrained from scratch on `5.45B` bilingual tokens (`SWA-RetNet-v2-0.5B-Base`), followed by **SFT v3 (`SWA-RetNet-v2-0.5B-Tide`)** with 5-mode `<|think|>` control, short-turn anti-echo fixes, and local serving at `127.0.0.1:8077/play/`.

## Completed milestones (measured)

| Milestone | Artifact | Measured result |
| --- | --- | --- |
| Legacy v21 repair & 16k analysis (2026-10/11) | `v21.1`, `v21.3-chat`, `v21.2` | Repaired 504M live params (`2.4885` criterion); documented why scalar retention failed 16k retrieval (`docs/ANALYSIS.md`) |
| SWA-RetNet-v2 architecture ablation (Gate 0) | `retnet_hf/modeling_retnet_v2.py` | 4-layer MQAR `99.7%`, Overwrite `100.0%` (vs scalar RetNet `37.4% / 49.5%`) |
| SWA-RetNet-v2 pretraining (2k WSD -> 4k decay) | `SWA-RetNet-v2-0.5B-Base` | `5.45B` unique bilingual tokens; 4k val CE `2.6035`; 4k beyond-SWA `Δ_marginal` EN `+0.0480`, ZH `+0.0332` |
| SFT v2 bilingual 2k–4k baseline | `milestone_sft_4k/stage2_final` | `14/14` on local update/correction suite (vs `v21.3-chat` `4/14`); exposed short-turn filler-supervision bug |
| SFT v3 「汐 / Tide」 (Tier C+, 5,600 steps) | `SWA-RetNet-v2-0.5B-Tide` | `132,919` rows (`97.1M` sup. tok, `16,370` balanced CoT rows); val `dialogue 1.7677`, `tide 1.7376`, `lm 2.6420`; 4k `Δ_marginal` EN `+0.0565`, ZH `+0.0254`; 6/6 short-turn anti-echo |
| Dual-model local play service (`serve/`) | `serve/v2_runtime.py`, `serve/retnet_play_server.py`, `serve/index.html` | Serves Tide (4k, 5-mode thinking, `max_new_tokens` up to `2048`) alongside `v21.3-chat` (2k), 64-turn token-budget history, SQLite accounts/titles |

## Possible next steps

### 1. Context extension to 8k / 16k from `milestone_base_4k`
- **Why:** `milestone_base_4k` preserves full FP32 AdamW + RNG state and already shows `+0.0480` beyond-SWA gain at 4k. Extending to 8k/16k with long-document + long-dialogue replay would test how far the 19-layer gated Delta-Retention state scales.
- **What is needed:** 8k/16k packed long-document mix + RoPE base retune check + two-arm `Δ_marginal` gate at 8k/16k before any SFT branch.
- **Rough estimate:** ~2–3h on 2×RTX PRO 6000 (~¥35–50) for an 8k stage.

### 2. Targeted preference tuning (DPO / SimPO) on Tide SFT v3
- **Why:** SFT v3 fixed short-turn repetition and added controllable thinking, but 0.5B arithmetic inside `<|think|>` still makes occasional slip-ups and `auto` mode can still over-trigger thinking on some ambiguous prompts.
- **What is needed:** 5k–10k preference pairs comparing accurate/well-calibrated thinking turns against verbose/incorrect ones, starting from `milestone_sft_v3_tide`.
- **Rough estimate:** ~1h on 2×RTX PRO 6000 (~¥17–25).

### 3. Continual pretraining from `milestone_wsd_stable_2k`
- **Why:** `milestone_wsd_stable_2k` sits at peak LR `6e-4` with full FP32 AdamW state (zero cosine-restart penalty), allowing additional tokens (e.g. 5B -> 15B) if a larger knowledge/math budget is ever funded.

## Explicit non-goals for now
- Production multi-tenant hosting (the local RTX 3070 service stays single-worker demo scale).
- Scaling beyond 0.5B without a separate compute budget.
- Claiming benchmark parity with multi-billion-parameter general assistants.
