# Tide (汐) — SFT v3 Training Specification & Results

- **Release:** [`Ayaka157/SWA-RetNet-v2-0.5B-Tide`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) (513,081,852 params, 4k context)
- **Base checkpoint:** [`Ayaka157/SWA-RetNet-v2-0.5B-Base`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) (`step 20,800`, 5.453B pretraining tokens, 4k val CE `2.6035`)
- **Training compute:** 2× RTX PRO 6000 (DDP, BF16 autocast + FP32 master AdamW), 5,600 steps (4.58h, `85.9k tok/s`)

## 1. Defects addressed from SFT v2

1. **Short-turn Chinese repetition:** `build_sft_v2.py` recycled 8 fixed `ZH_DISTRACTORS` 14–56× per conversation and supervised them under `code=4` (`memory`). SFT v3 masks all filler assistant turns as `code=2` (zero loss), samples unique fillers per conversation from real everyday dialogue plus 64 ZH / 48 EN fallback pairs, and adds a 5,000-row short-turn predicate-switch pack (`short_switch_zh/en`).
2. **English safety/age roleplay noise:** Removed `systemchats-30k` in favor of `smol-magpie-ultra`, `openhermes-100k`, `self-oss-instruct`, and `smol-constraints`, plus regex noise filtering (`BAD_NOISE_RE`).
3. **Persona and honest uncertainty:** Added the 「汐 / Tide」 persona (relaxed, friend-like bilingual 513M local companion), core science/geography/math facts, and self-aware playful riffing (admitting uncertainty first, then explicitly marking improvised riffs as `【汐式野生脑洞版】`).
4. **Controllable thinking:** Activated reserved single tokens `8:<|think|>` and `9:<|/think|>` with 5 control modes (`off`, `auto`, `low`, `medium`, `high`).

## 2. Five-mode thinking protocol

The system prompt appends `[思考：关闭|自动|轻|中|深]` (English: `[Thinking: off|auto|low|medium|high]`).

| Mode | Training think span | Serving think cap (`serve/v2_runtime.py`) | Runtime guardrail |
| :--- | :---: | :---: | :--- |
| `off` | 0 tok | 0 tok | Token `8:<|think|>` masked to `-inf` |
| `auto` | 0 tok (casual) / 20–640 tok (reasoning) | ≤384 tok | Auto-injects `<|/think|>` on cap or premature EOS |
| `low` | 20–160 tok | ≤160 tok | Same |
| `medium` | 161–420 tok | ≤420 tok | Same |
| `high` | 421–1,024 tok | ≤1,024 tok | Same |

Serving default `max_new_tokens = 1024`, hard cap `2048` (`v2` 4k slot).

## 3. Dataset composition (`scripts/retnet_v2/build_sft_v3.py`)

`132,919` training rows and `2,612` entity-disjoint validation rows (`97.10M` supervised tokens + `30.80M` strictly masked `code=2` context and filler tokens):

| Pool | Objective (`wcode`) | Train rows | Supervised tokens | Sources |
| :--- | :---: | :---: | :---: | :--- |
| `zh_chat` | `dialogue` (`1`) | 50,854 | *(combined 52.09M)* | `opencsg/smoltalk-chinese` (16 subsets incl. coding/math/reasoning), `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`, `short_switch_zh` |
| `en_chat` | `dialogue` (`1`) | 32,715 | *(see above)* | `HuggingFaceTB/smoltalk` (`everyday`, `smol-magpie-ultra`, `openhermes-100k`, `smol-rewrite`, `smol-summarize`, `self-oss-instruct`, `smol-constraints`), `short_switch_en` |
| `tide` | `tide` (`5`) | 25,669 | 15.63M | `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT` (`score >= 8`), `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B`, curated Tide persona/commonsense/riffing/5-mode calibration |
| `memory` | `memory` (`4`, fillers `2`) | 11,681 | 0.79M *(30.80M masked)* | 0–3.5k bilingual fact update, correction, condition-choice, abstention, roleplay |
| `lm` | `lm` (`3`) | 12,000 | 28.58M | 1024/2048/4096 continuous pretraining replay |

`<|think|>` balance audit: `16,370 / 16,370` train rows balanced, `350 / 350` val rows balanced.

## 4. Training run & evaluation (`scripts/retnet_v2/train_sft_v3.py`)

- **Schedule:** `5,600` steps (`batch_size=8 × grad_accum=4 × 2 GPUs = 64 seq/step = 262,144 tok/step`), micro-step slot rotation (`zh 22 / en 12 / tide 14 / memory 8 / lm 8`), objective weights `0.44 / 0.28 / 0.14 / 0.14`, `warmup=200`, cosine `3e-5 → 2.5e-6`, steady `85.9k tok/s` (`4.58h`).
- **Validation progression (`step 0 → 5,600`, best = final):**
  - `weighted`: `2.6619 → 1.6366`
  - `dialogue`: `2.3847 → 1.7677` (`-0.186 nat` below SFT v2's `1.9534`)
  - `tide`: `2.6582 → 1.7376`
  - `memory`: `3.5924 → 0.0168`
  - `lm`: `2.6101 → 2.6420` (`+0.032 nat` drift)
- **Local RTX 3070 evaluation:**
  - 4k two-arm `Δ_marginal`: EN **`+0.0565`** (95% CI `[+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).
  - 14-item structured comparison: `9/14` overall (`2/2` deep 2.5k updates, `1/1` role correction, `1/1` unknown abstention; vs SFT v2 `14/14` and legacy `v21.3-chat` `4/14`).
  - Behavioral probes: `6/6` short-turn predicate switches without repetition, accurate Newton gravity & basic arithmetic, self-aware playful `【汐式野生脑洞版】` riffing, and `18.1–20.0 tok/s` decode throughput within `2.02 GiB` peak VRAM at 4k.
