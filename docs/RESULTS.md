# RESULTS — consolidated current results

Measured results for the current **SWA-RetNet-v2 / Tide (SFT v3)** mainline and the legacy **v21** scalar RetNet line. Legacy figures are explicitly labelled. Evaluation protocol definitions are in [`EVAL.md`](EVAL.md).

## 0. SWA-RetNet-v2 (513M) & Tide (SFT v3), 2026-11

From-scratch 513,081,852-parameter hybrid linear-recurrent model (`retnet_hf/modeling_retnet_v2.py`):
19 Multi-Scale Gated Delta-Retention layers + 5 Local Sliding-Window GQA Attention layers (`[4, 9, 14, 19, 23]`, `W=512`, `kv_heads=2`), SwiGLU (`3200`), Pre-RMSNorm, tied `32,768` bilingual ZH+EN BPE vocab, strict **O(1) inference memory (14.79 MiB constant decode cache, zero global KV cache)**.

- **Local Architecture Ablation (4-layer, 600 steps, `seq=128`, `W=32`):** `swa_retnet` achieved loss `0.459`, MQAR `99.7%`, Overwrite `100.0%` (vs legacy `retnet_vanilla` `1.498 / 37.4% / 49.5%` and `gla_s` `2.434 / 1.7% / 1.4%`).
- **Pretraining (`2× RTX PRO 6000`, `85.7k tok/s` @ both 2k and 4k, FP32 master AdamW + BF16 autocast, `5.45B` unique bilingual tokens):**
  - `v2-wsd-2k` (`step 18,000`, `4.72B` tok, peak LR `6e-4`, `15.41h`): 2k val CE mean **`2.7649`** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`), `α_max = 0.999946`.
  - **`SWA-RetNet-v2-0.5B-Base`** (`step 20,800`, `5.45B` tok, 4k WSD cosine decay `6e-4 → 6e-5`, `2.40h`): 4k val CE mean **`2.6035`** (`en_edu 2.844 / zh_edu 2.830 / zh_hq 2.801 / math 1.939`), `-0.1614 nat` annealing drop, `α_max = 0.999948` (half-life `13,330` tokens).
- **SFT v2 Baseline (`v2-sft-v2`, 2 stages, 2,900 steps, `2.39h`):**
  - Held-out SFT val: `dialogue 2.6158 → 1.9534`, entity-disjoint `memory 2.0324 → 0.0043`, continuous `lm` drift `+0.013–0.018 nat` at 4k.
  - 4k Beyond-SWA Two-Arm Context Gain (`512` vs `4096` on final 256 tokens): EN **`Δ_marginal = +0.0501 nat`** (95% CI `[+0.0315, +0.0747]`), ZH **`Δ_marginal = +0.0330 nat`** (95% CI `[+0.0166, +0.0547]`).
- **SFT v3 — 「汐 / Tide」 (`SWA-RetNet-v2-0.5B-Tide`, trained fresh from 4k base for `5,600` steps / `4.58h` on 2× RTX PRO 6000):**
  - Corpus: `132,919` clean bilingual train rows (`97.10M` supervised tokens across `zh_chat 50,854 / en_chat 32,715 / tide 25,669 / memory 11,681 / lm 12,000`), including `16,370` balanced open-domain bilingual CoT rows (`8:<|think|>` / `9:<|/think|>` `100%` closed), `30.80M` strictly masked filler/context tokens (`code=2`), Tide persona + self-aware playful riffing, and 5-mode thinking (`off / auto / low / medium / high`).
  - Held-out SFT v3 val (`step 0 → 5,600`, `best == final`): `weighted 2.6619 → 1.6366`, **`dialogue 2.3847 → 1.7677`** (`-0.186 nat` below SFT v2), `tide 2.6582 → 1.7376`, `memory 3.5924 → 0.0168`, `lm 2.6101 → 2.6420` (`+0.032 nat` drift).
  - **4k Beyond-SWA Two-Arm Context Gain:** EN **`Δ_marginal = +0.0565 nat`** (95% CI `[+0.0236, +0.1025]`), ZH **`Δ_marginal = +0.0254 nat`** (95% CI `[+0.0112, +0.0445]`).
  - **Behavioral Verification:** `6/6` short-turn predicate-switch anti-echo (`美国首都 → 美国大洲 → 中国首都 → 中国大洲 → 2*3 → 1+3` zero repetition), accurate Newton gravity/physics, self-aware playful riffing (`【汐式野生脑洞版】`), and 5-mode thinking with premature-EOS auto-close guardrail.

- **Head-to-Head Local RTX 3070 Comparison (14-item multi-turn update/chat suite + O(1) scaling):**

| Model | Overall | Short Upd | 1k Beyond-SWA | 2.5k Deep-4k | EN Upd | Correction | Abstention | Everyday Chat | Loops | Decode `tok/s` (512 / 2k / 4k) | Peak VRAM (2k / 4k) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA-RetNet-v2 Tide (SFT v3)`** | **`9/14`** | `1/2` | `1/2` | **`2/2`** | `0/2` | **`1/1`** | **`1/1`** | `3/4` | `1/14` | `20.0 / 18.9 / 18.1` | `1.50 / 2.02 GiB` |
| `SWA-RetNet-v2 (SFT v2 stage2)` | **`14/14`** | `2/2` | **`2/2`** | **`2/2`** | **`2/2`** | **`1/1`** | **`1/1`** | `4/4` | **`0/14`** | `14.4 / 15.0 / 14.6` | `1.50 / 2.02 GiB` |
| `SWA-RetNet-v2 (SFT v2 stage1)` | `11/14` | `2/2` | `1/2` | `2/2` | `0/2` | `1/1` | `1/1` | `4/4` | `0/14` | `15.1 / 14.6 / 14.0` | `1.50 / 2.02 GiB` |
| `v21.3-chat` (legacy) | `4/14` | `0/2` | `0/2` | `0/2` | `0/2` | `0/1` | `0/1` | `4/4` | `1/14` | `25.3 / 21.6 / —` | `2.38 GiB / —` |

- **Local Serving (`serve/`):** `127.0.0.1:8077/play/` serves **「汐 / Tide (SWA-RetNet 0.5B · 4k)」** by default with live 5-mode thinking controls (`off / auto / low / medium / high`, thinking caps up to `1024` tok, `max_new_tokens` up to `2048`), dual-model switcher (`v21.3-chat` preserved for comparison), and 64-turn token-budget history delivery.

---

## 1. Legacy v21 Repair Round — `v21.1` / `v21.1-chat` (2026-10)

81,000 training steps (R1 heal 14k + main 40k; R2 anneal 22k + chat 5k); DDP 2× RTX PRO 6000, BF16, chunkwise, 65,536 tokens/step.

**Primary criterion** (5 files, 4,454,400 held-out tokens):

| | CFE | cosmo | fineweb | math | wiki | weighted criterion |
| --- | --- | --- | --- | --- | --- | --- |
| baseline v21.0 | 3.8609 | 2.8393 | 3.5005 | 2.7466 | 3.7320 | **3.5027** |
| repaired v21.1 (C-end) | 2.8187 | 1.6407 | 2.6485 | 2.2485 | 2.3742 | **2.4885** |
| Δ | −1.0422 | −1.1986 | −0.8520 | −0.4981 | −1.3578 | **−1.0142** |

- **Liveness:** 504,179,896 / 504,179,896 parameters non-zero (**100%**), 0 dead slabs from step 2.
- **Chat variant (`v21.1-chat`):** chat-val **2.2573** (vs C-end 3.1064); post-chat held-out criterion 2.5898 (`+0.1013` vs C-end).
- **2k context metrics:** `Δ_ablate +0.2105`, `Δ_marginal +0.0211`.

## 2. Legacy v21 Long-Context Round — `v21.2` (2026-10)

13,000 steps at seq 16,384 (0.852B tokens) from C-end with 20 heads' `γ` calibrated:

| Metric | Baseline | v21.2 | Notes |
| --- | --- | --- | --- |
| 2k criterion | 2.4885 | **2.5524** | `+0.0639` regression |
| 16k within-doc long-tail | 3.2841 | **2.5942** | `−0.690` nat uniform level shift |
| by-position long-tail 4k / 8k | 3.2124 / 3.2300 | 2.5941 / 2.5967 | `−0.62 / −0.63` |
| needle@16k (120/depth, pooled) | 0.1000 | **0.0978** | chance (`Δ −0.002`) |
| two-arm `Δ_marginal_long`@16k | +0.0418 | +0.0407 | no gain |
| 32k zero-shot by-position | — | long-tail 3.0214, slope +0.231 | degraded |

Re-measurement showed `γ_max` relaxed to `0.99957979` (half-life 1,649 tokens) during training; full post-mortem in [`ANALYSIS.md`](ANALYSIS.md).

## 3. Legacy Retrieval Pilot & Answer-Only Negative Results (2026-10 / 2026-11)

- **1,500-step retrieval pilot from `v21.2`:** official needle@16k `0.1402` vs null arm `0.1343` (`Δ ≈ +0.006`, `item_acc = 0.000`).
- **14,000-step answer-only needle run:** overfit the fixed template at 16k (`item_acc = 1.0`, null `Δ ≈ +0.88`) while collapsing general 2k LM criterion to `4.56` (8k) and `6.65` (16k) with negative two-arm gain (`−0.150 / −0.106`). Not released.

## 4. Legacy Post-Training Chat Release — `v21.3-chat` (2026-11-12)

8,000 concise/IF SFT steps + 2,000 low-LR replay repair steps from `v21.1-chat`:

| Metric (concise, n=18) | v21.1-chat seed | v21.3-chat |
| --- | ---: | ---: |
| cap-hit | 33.3% | **0%** |
| unclosed `<think>` | 5.6% | **0%** |
| median reply | 107 tok | **63 tok** |
| held-out criterion (5 files) | 2.5898 | **2.5914** (`+0.0016`) |
| 10-item IF diagnostic | 2/10 | **4/10** |

Published as [`Ayaka157/RetNet-0.5B-v21.3-chat`](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat) and retained as the `v21` comparison slot in `serve/`.

## 5. Legacy 8k GLA-S & Short-Foundation Pilots (2026-11-13 / 2026-11-15)

- **8k GLA-S experiment (12k steps @ 8k + 1k 2k repair):** 2k criterion `2.5597` (`−0.0317`), 8k long-tail `2.9648` (`−0.2784`), 8k two-arm `+0.0451` vs seed `+0.0491` (`−0.0041`, did not pass). Not released.
- **Short-foundation pilot (2026-11-15):** FP32 core storage with BF16 compute improved distinct procedural skills from `5/38` to `24/38`, but repair/role continuation remained `0` and 5-file criterion regressed `2.5595 → 2.7010` (`+0.1414`). Not released.

## 6. Legacy `bench/` Benchmark (v15b & paired 204-item comparison)

- Legacy `v15b` full 1,020-item `bench/` score: weighted total `0.1037` (95% CI `0.032–0.130`), think-leakage `59.61%`, truncation `72.94%`.
- Paired 204-item subset: `v21.1-chat` `0.1645` (`0.090–0.218`, `70.1%` cap-hit, `38.2%` leakage) vs `ep3` `0.0923` (`0.013–0.139`, `77.5% / 63.7%`, McNemar `p = 0.003`).
