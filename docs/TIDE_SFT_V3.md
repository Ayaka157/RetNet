# Tide (汐): SFT v3 Notes and Results

- Weights: [`Ayaka157/SWA-RetNet-v2-0.5B-Tide`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) (`513,081,852` params, 4k context)
- Starting base: [`Ayaka157/SWA-RetNet-v2-0.5B-Base`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) (`step 20,800`, `5.453B` pretraining tokens, 4k val CE `2.6035`)
- Training run: 2× RTX PRO 6000 (DDP, BF16 autocast + FP32 master AdamW), 5,600 steps (`4.58h`, `85.9k tok/s`)

## 1. What SFT v3 fixed from SFT v2

The SFT v2 baseline scored well on structured long-context updates (`14/14`), but manual chat testing turned up four concrete problems:

1. Short-turn Chinese repetition: `build_sft_v2.py` reused 8 fixed `ZH_DISTRACTORS` 14–56 times per conversation and left them supervised under `wcode=4` (`memory`). SFT v3 masks every filler assistant turn to `wcode=2` (zero loss), samples unique fillers per conversation from real everyday chat plus 64 ZH / 48 EN fallbacks, and adds 5,000 short-turn predicate-switch examples (`short_switch_zh/en`).
2. English roleplay/safety boilerplate: we dropped `systemchats-30k` in favor of `smol-magpie-ultra`, `openhermes-100k`, `self-oss-instruct`, and `smol-constraints`, filtered with `BAD_NOISE_RE`.
3. Persona and honest uncertainty: we added the 「汐 / Tide」 persona (a relaxed, bilingual 513M local companion), core science/geography/math facts, and a playful riffing convention where Tide admits uncertainty first and clearly tags improvised riffs as `【汐式野生脑洞版】`.
4. Controllable thinking: we activated reserved single tokens `8:<|think|>` and `9:<|/think|>` with five modes (`off`, `auto`, `low`, `medium`, `high`).

## 2. Five-mode thinking protocol

The system prompt carries `[思考：关闭|自动|轻|中|深]` (English: `[Thinking: off|auto|low|medium|high]`):

| Mode | Training think span | Serving cap (`serve/v2_runtime.py`) | Runtime behaviour |
| :--- | :---: | :---: | :--- |
| `off` | 0 tok | 0 tok | Token `8:<\|think\|>` masked to `-inf` |
| `auto` | 0 tok (casual) / 20–640 tok (reasoning) | ≤384 tok | Auto-injects `<\|/think\|>` on cap or premature EOS |
| `low` | 20–160 tok | ≤160 tok | Same |
| `medium` | 161–420 tok | ≤420 tok | Same |
| `high` | 421–1,024 tok | ≤1,024 tok | Same |

Serving defaults to `max_new_tokens = 1024` (hard cap `2048`) on the `v2` 4k slot.

## 3. Dataset (`scripts/retnet_v2/build_sft_v3.py`)

`132,919` training rows and `2,612` entity-disjoint validation rows (`97.10M` supervised tokens + `30.80M` strictly masked `code=2` context and filler tokens):

| Pool | Objective (`wcode`) | Train rows | Supervised tokens | Sources |
| :--- | :---: | :---: | :---: | :--- |
| `zh_chat` | `dialogue` (`1`) | 50,854 | *(combined 52.09M)* | `opencsg/smoltalk-chinese` (16 subsets), `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`, `short_switch_zh` |
| `en_chat` | `dialogue` (`1`) | 32,715 | *(above)* | `HuggingFaceTB/smoltalk` (7 clean subsets), `short_switch_en` |
| `tide` | `tide` (`5`) | 25,669 | 15.63M | `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT` (`score >= 8`), `Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B`, curated Tide persona / commonsense / riffing / 5-mode calibration |
| `memory` | `memory` (`4`, fillers `2`) | 11,681 | 0.79M *(30.80M masked)* | 0–3.5k bilingual fact update, correction, condition-choice, abstention, roleplay |
| `lm` | `lm` (`3`) | 12,000 | 28.58M | 1024/2048/4096 continuous pretraining replay |

All `16,370` train CoT rows and `350` val CoT rows passed the `<|think|>` / `<|/think|>` balance check (`100%` closed).

## 4. Training run and evaluation (`scripts/retnet_v2/train_sft_v3.py`)

Training ran for `5,600` steps (`64 seq/step = 262,144 tok/step`), rotating micro-batch slots across `zh 22 / en 12 / tide 14 / memory 8 / lm 8` with objective weights `0.44 / 0.28 / 0.14 / 0.14`, `warmup=200`, and cosine LR `3e-5 -> 2.5e-6` (`85.9k tok/s`, `4.58h`).

Held-out validation (`step 0 -> 5,600`, `best == final`):
- `weighted`: `2.6619 -> 1.6366`
- `dialogue`: `2.3847 -> 1.7677` (`-0.186 nat` below SFT v2's `1.9534`)
- `tide`: `2.6582 -> 1.7376`
- `memory`: `3.5924 -> 0.0168`
- `lm`: `2.6101 -> 2.6420` (`+0.032 nat` drift)

Local RTX 3070 checks:
- 4k beyond-SWA two-arm `Δ_marginal`: EN **`+0.0565`** (`95% CI [+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).
- 14-item structured comparison: `9/14` overall (`2/2` deep 2.5k updates, `1/1` role correction, `1/1` unknown abstention; vs SFT v2 `14/14` and legacy `v21.3-chat` `4/14`).
- Behavioural checks: `6/6` short-turn predicate switches without repetition, accurate Newton gravity and basic arithmetic, explicit `【汐式野生脑洞版】` riffing, and `18.1–20.0 tok/s` decode within `2.02 GiB` peak VRAM at 4k.
