# Roadmap

Updated: 2026-12-05.

The active line is **SWA-RetNet-v2 (513M, 4k)** pretrained from scratch on `5.45B` bilingual tokens (`SWA-RetNet-v2-0.5B-Base`), followed by **Tide / SFT v3** (`SWA-RetNet-v2-0.5B-Tide`) with 5-mode `<|think|>` control, short-turn anti-echo fixes, and local serving on `127.0.0.1:8077/play/`.

## What is done

| Milestone | Artifact | Measured outcome |
| --- | --- | --- |
| Legacy v21 repair & 16k post-mortem | `v21.1`, `v21.3-chat`, `v21.2` | Revived all 504M params (`2.4885` criterion); traced why scalar retention failed 16k retrieval (`docs/ANALYSIS.md`) |
| SWA-RetNet-v2 ablation | `retnet_hf/modeling_retnet_v2.py` | 4-layer MQAR `99.7%`, Overwrite `100.0%` (vs scalar RetNet `37.4% / 49.5%`) |
| 2k -> 4k WSD pretraining | `SWA-RetNet-v2-0.5B-Base` | `5.45B` tokens, 4k val CE `2.6035`, 4k beyond-SWA `Δ_marginal` EN `+0.0480` / ZH `+0.0332` |
| SFT v2 baseline | `v2-sft-v2` | `14/14` on local update suite (vs `v21.3-chat` `4/14`); surfaced the filler-supervision echo bug |
| Tide (SFT v3, 5,600 steps) | `SWA-RetNet-v2-0.5B-Tide` | `132,919` rows (`16,370` balanced CoT); val `dialogue 1.7677`, `tide 1.7376`, `lm 2.6420`; 4k EN `+0.0565`; `6/6` anti-echo |
| Dual-model local play service | `serve/` | Serves Tide (4k, 5-mode thinking, `max_new_tokens ≤ 2048`) alongside `v21.3-chat` (2k), SQLite accounts & auto-titles |

## Ideas for what comes next

### 1. Continual pretraining from the 2k WSD plateau
`milestone_wsd_stable_2k` was saved at peak LR (`6e-4`) with full FP32 AdamW and RNG state, so token scaling (e.g. `5B -> 15B+` tokens) can resume smoothly without a cosine-restart loss spike, followed by a fresh 4k annealing pass.

### 2. Extending context to 8k / 16k from Base
The 4k base already shows `+0.0480` beyond-SWA gain with slowest decay head half-life above `13k` tokens. Pushing context to 8k or 16k with long-document + long-dialogue replay and checking two-arm `Δ_marginal` before SFT would tell us how far the 19-layer gated Delta-Retention state carries.

### 3. Light preference tuning (DPO / SimPO) on Tide
SFT v3 cleaned up short-turn echo and gave usable 5-mode thinking, though arithmetic inside `<|think|>` still slips occasionally and `auto` mode sometimes over-thinks casual prompts. A small set of 5k–10k preference pairs plus a focused English overwrite slice should tighten both without touching base LM quality.

## Out of scope

- Multi-tenant production hosting — the local RTX 3070 server is intentionally a single-worker demo.
- Trying to match multi-billion-parameter general assistants on broad world knowledge or competition math.
