# SFT v3 Record: 「汐 / Tide」 (SWA-RetNet-v2 · 513M · 4k)

- **Date:** 2026-11-29 (completed, verified, deployed locally, published to HF)
- **Base checkpoint:** `milestone_base_4k` (`step_020800`, 5.453B tokens, 4k val CE `2.6035`, `SHA256: 8e4dcfe1...`)
- **Output checkpoint:** `milestone_sft_v3_tide` (`step_005600`, `SHA256: a87f34ce85fb6dc1087cfa0f817e7268a7db22ea27ced9ee659e78f7febd9a5d`), published as `Ayaka157/SWA-RetNet-v2-0.5B-Tide`
- **Cloud compute:** 2×RTX PRO 6000 (`16.72 CNY/h`), ~5.77h total session (build + 4.60h training + backup), ~¥96

## 1. Problems addressed from SFT v2

1. **Short-turn Chinese repetition:** `build_sft_v2.py` recycled 8 fixed `ZH_DISTRACTORS` 14–56× per conversation and supervised them under `code=4` (`memory`). SFT v3 masks all filler assistant turns as `code=2` (zero loss), samples unique fillers per conversation from real everyday dialogue plus 64 ZH / 48 EN fallback pairs, and adds a 5,000-row short-turn predicate-switch pack (`short_switch_zh/en`).
2. **English safety/age roleplay noise:** Removed `systemchats-30k` in favor of `smol-magpie-ultra`, `openhermes-100k`, `self-oss-instruct`, and `smol-constraints`, plus regex filtering (`BAD_NOISE_RE`).
3. **Persona and honest uncertainty:** Added the 「汐 / Tide」 persona (relaxed, friend-like bilingual 513M local companion), core science/geography/math facts, and self-aware playful riffing (admitting uncertainty first, then marking improvised riffs as `【汐式野生脑洞版】`).
4. **Controllable thinking:** Activated reserved single tokens `8:<|think|>` and `9:<|/think|>` with 5 control modes (`off`, `auto`, `low`, `medium`, `high`).

## 2. 5-mode thinking protocol

System prompt tag appends `[思考：关闭|自动|轻|中|深]` (EN: `[Thinking: off|auto|low|medium|high]`).

| Mode | Training think length | Serving think cap (`serve/v2_runtime.py`) | Runtime guard |
| :--- | :---: | :---: | :--- |
| `off` | 0 tok | 0 tok | Token `8:<|think|>` masked to `-inf` |
| `auto` | 0 tok on casual; 20–640 tok on reasoning/updates | ≤384 tok | Auto-injects `<|/think|>` on cap or premature EOS |
| `low` | 20–160 tok | ≤160 tok | Same |
| `medium` | 161–420 tok | ≤420 tok | Same |
| `high` | 421–1024 tok | ≤1024 tok | Same |

Serving default `max_new_tokens = 1024`, hard cap `2048` (`v2` 4k slot).

## 3. Built dataset (`scripts/retnet_v2/build_sft_v3.py`)

Built on cloud from ModelScope direct mirrors + curated generators (`132,919` train rows, `2,612` disjoint val rows, `97.10M` supervised tokens):

| Pool | Objective (`wcode`) | Train rows | Supervised tokens | Sources |
| :--- | :---: | :---: | :---: | :--- |
| `zh_chat` | `dialogue` (`1`) | 50,854 | *(combined 52.09M)* | `opencsg/smoltalk-chinese` (16 subsets incl. coding/math/reasoning), `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`, `short_switch_zh` |
| `en_chat` | `dialogue` (`1`) | 32,715 | *(see above)* | `HuggingFaceTB/smoltalk` (`everyday`, `smol-magpie-ultra`, `openhermes-100k`, `smol-rewrite`, `smol-summarize`, `self-oss-instruct`, `smol-constraints`), `short_switch_en` |
| `tide` | `tide` (`5`) | 25,669 | 15.63M | `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT` (`score >= 8`), `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B`, curated Tide persona/commonsense/riffing/5-mode calibration |
| `memory` | `memory` (`4`, fillers `2`) | 11,681 | 0.79M *(30.80M masked)* | 0–3.5k bilingual fact update, correction, condition-choice, abstention, roleplay |
| `lm` | `lm` (`3`) | 12,000 | 28.58M | 1024/2048/4096 replay from `retnet_v2_data` |

`<|think|>` balance audit: `16,370 / 16,370` train rows balanced, `350 / 350` val rows balanced.

## 4. Training run & results (`scripts/retnet_v2/train_sft_v3.py`)

- **Schedule:** `5,600` steps (`batch_size=8 × grad_accum=4 × 2 GPUs = 64 seq/step`), micro-step slot rotation (`zh 22 / en 12 / tide 14 / memory 8 / lm 8`), objective weights `0.44 / 0.28 / 0.14 / 0.14`, `warmup=200`, cosine `3e-5 → 2.5e-6`, steady `86.0k tok/s` (`4.60h`).
- **Validation progression (`step 0 → 5,600`, best = final):**
  - `weighted`: `2.6619 → 1.6366`
  - `dialogue`: `2.3847 → 1.7677` (`-0.186 nat` below SFT v2's `1.9534`)
  - `tide`: `2.6582 → 1.7376`
  - `memory`: `3.5924 → 0.0168`
  - `lm`: `2.6101 → 2.6420` (`+0.032 nat` drift)
- **Local RTX 3070 eval:**
  - 4k two-arm `Δ_marginal` (`logs/retnet_v2/eval_context_sft_v3_tide_4k.json`): EN **`+0.0565`** (`[+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).
  - Behavioral checks (`logs/retnet_v2/eval_tide_v3_behavioral.json`): 6/6 short-turn predicate switches without repetition, accurate Newton gravity & basic arithmetic, playful `【汐式野生脑洞版】` on hard physics/sci-fi prompts, and 17–20 tok/s live SSE on `127.0.0.1:8077/play/`.
