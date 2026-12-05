# Results

Measured numbers for SWA-RetNet-v2 / Tide (SFT v3) and for the earlier v21 scalar RetNet line. Legacy runs are labelled explicitly. Evaluation protocols are defined in [`EVAL.md`](EVAL.md).

## 1. SWA-RetNet-v2 (513M) and Tide (SFT v3)

SWA-RetNet-v2 (`retnet_hf/modeling_retnet_v2.py`) has 513,081,852 parameters: 19 Multi-Scale Gated Delta-Retention layers and 5 local sliding-window GQA layers (`[4, 9, 14, 19, 23]`, `W=512`, `kv_heads=2`), SwiGLU (`3200`), Pre-RMSNorm, a tied 32,768-token bilingual BPE vocabulary, and a constant 14.79 MiB O(1) decode state.

### Architecture ablation and pretraining

On the 4-layer controlled ablation (`seq=128`, `W=32`, 600 steps), `swa_retnet` reached loss `0.459`, MQAR `99.7%`, and Overwrite `100.0%`, compared with `1.498 / 37.4% / 49.5%` for scalar `retnet_vanilla` and `2.434 / 1.7% / 1.4%` for `gla_s`.

Full-scale pretraining ran on 2× RTX PRO 6000 (`85.7k tok/s` at both 2k and 4k, BF16 autocast + FP32 master AdamW, `5.45B` unique bilingual tokens):
- `v2-wsd-2k` (`step 18,000`, `4.72B` tok, peak LR `6e-4`, `15.41h`): 2k val CE mean **`2.7649`** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`), `α_max = 0.999946`.
- **`SWA-RetNet-v2-0.5B-Base`** (`step 20,800`, `5.45B` tok, 4k WSD cosine decay `6e-4 -> 6e-5`, `2.40h`): 4k val CE mean **`2.6035`** (`en_edu 2.844 / zh_edu 2.830 / zh_hq 2.801 / math 1.939`, `-0.1614 nat` drop), `α_max = 0.999948` (half-life `13,330` tokens). 4k beyond-SWA two-arm context gain (`512` vs `4096` on final 256 tokens): EN **`+0.0480`**, ZH **`+0.0332`**.

### SFT v2 baseline and Tide (SFT v3)

The earlier two-stage SFT v2 baseline (`2,900` steps, `2.39h`) brought `dialogue` val CE from `2.6158` to `1.9534`, entity-disjoint `memory` from `2.0324` to `0.0043` (`+0.013–0.018 nat` LM drift), and reached 4k `Δ_marginal` EN `+0.0501` (`[+0.0315, +0.0747]`) / ZH `+0.0330` (`[+0.0166, +0.0547]`), scoring `14/14` on our local comparison suite — but showed short-turn Chinese echo caused by supervising recycled filler turns.

**`SWA-RetNet-v2-0.5B-Tide`** (SFT v3) was trained fresh from the 4k base for `5,600` steps (`4.58h`, `85.9k tok/s`) on `132,919` clean bilingual conversations (`97.10M` supervised tokens, `30.80M` strictly masked `code=2` context/filler tokens, `16,370` balanced bilingual CoT rows on `8:<|think|>` / `9:<|/think|>`):
- Held-out SFT v3 validation (`step 0 -> 5,600`, `best == final`): `weighted 2.6619 -> 1.6366`, **`dialogue 2.3847 -> 1.7677`** (`-0.186 nat` below SFT v2), `tide 2.6582 -> 1.7376`, `memory 3.5924 -> 0.0168`, `lm 2.6101 -> 2.6420` (`+0.032 nat` drift).
- 4k beyond-SWA two-arm context gain: EN **`+0.0565`** (`95% CI [+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).
- Behavioural checks: `6/6` short-turn predicate switches with zero repetition, accurate basic physics/arithmetic, self-aware playful riffing (`【汐式野生脑洞版】`), and 5-mode thinking with premature-EOS auto-close.

### Head-to-head local RTX 3070 comparison (14-item suite and O(1) scaling)

| Model | Overall | Short Upd | 1k Beyond-SWA | 2.5k Deep-4k | EN Upd | Correction | Abstention | Chat | Loops | Decode `tok/s` (512 / 2k / 4k) | Peak VRAM (2k / 4k) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA-RetNet-v2 Tide (SFT v3)`** | **`9/14`** | `1/2` | `1/2` | **`2/2`** | `0/2` | **`1/1`** | **`1/1`** | `3/4` | `1/14` | `20.0 / 18.9 / 18.1` | `1.50 / 2.02 GiB` |
| `SWA-RetNet-v2 (SFT v2 stage2)` | **`14/14`** | `2/2` | **`2/2`** | **`2/2`** | **`2/2`** | **`1/1`** | **`1/1`** | `4/4` | **`0/14`** | `14.4 / 15.0 / 14.6` | `1.50 / 2.02 GiB` |
| `SWA-RetNet-v2 (SFT v2 stage1)` | `11/14` | `2/2` | `1/2` | `2/2` | `0/2` | `1/1` | `1/1` | `4/4` | `0/14` | `15.1 / 14.6 / 14.0` | `1.50 / 2.02 GiB` |
| `v21.3-chat` (legacy) | `4/14` | `0/2` | `0/2` | `0/2` | `0/2` | `0/1` | `0/1` | `4/4` | `1/14` | `25.3 / 21.6 / —` | `2.38 GiB / —` |

## 2. Legacy v21 repair round (`v21.1` / `v21.1-chat`)

81,000 steps (R1 heal 14k + main 40k; R2 anneal 22k + chat 5k) on 2× RTX PRO 6000, BF16, chunkwise, 65,536 tokens/step. Primary 5-file criterion (`4,454,400` held-out tokens):

| | CFE | cosmo | fineweb | math | wiki | weighted criterion |
| --- | --- | --- | --- | --- | --- | --- |
| baseline `v21.0` | 3.8609 | 2.8393 | 3.5005 | 2.7466 | 3.7320 | **3.5027** |
| repaired `v21.1` (C-end) | 2.8187 | 1.6407 | 2.6485 | 2.2485 | 2.3742 | **2.4885** |
| Δ | −1.0422 | −1.1986 | −0.8520 | −0.4981 | −1.3578 | **−1.0142** |

All 504,179,896 parameters were non-zero (`100%` live, 0 dead slabs from step 2). `v21.1-chat` reached chat-val `2.2573` (vs C-end `3.1064`) with post-chat held-out criterion `2.5898` (`+0.1013`). 2k context metrics: `Δ_ablate +0.2105`, `Δ_marginal +0.0211`.

## 3. Legacy v21 16k long-context round (`v21.2`)

13,000 steps at `seq=16,384` (`0.852B` tokens) from C-end with 20 heads' $\gamma$ calibrated:

| Metric | Baseline | `v21.2` | Notes |
| --- | --- | --- | --- |
| 2k criterion | 2.4885 | **2.5524** | `+0.0639` regression |
| 16k within-doc long-tail | 3.2841 | **2.5942** | `−0.690 nat` uniform level shift |
| by-position long-tail 4k / 8k | 3.2124 / 3.2300 | 2.5941 / 2.5967 | `−0.62 / −0.63` |
| needle@16k (120/depth, pooled) | 0.1000 | **0.0978** | chance (`Δ −0.002`) |
| two-arm `Δ_marginal_long`@16k | +0.0418 | +0.0407 | no gain |
| 32k zero-shot by-position | — | long-tail 3.0214, slope +0.231 | degraded |

Re-measurement showed $\gamma_{\max}$ relaxed back to `0.99957979` (half-life `1,649` tokens) during training. Full post-mortem in [`ANALYSIS.md`](ANALYSIS.md).

## 4. Legacy v21 post-training (`v21.3-chat`) and negative pilots

`v21.3-chat` added 8,000 concise/IF SFT steps + 2,000 low-LR replay steps on `v21.1-chat` (`Ayaka157/RetNet-0.5B-v21.3-chat`, kept as the `v21` comparison slot in `serve/`):

| Metric (concise, n=18) | `v21.1-chat` seed | `v21.3-chat` |
| --- | ---: | ---: |
| cap-hit | 33.3% | **0%** |
| unclosed `<think>` | 5.6% | **0%** |
| median reply | 107 tok | **63 tok** |
| held-out criterion (5 files) | 2.5898 | **2.5914** (`+0.0016`) |
| 10-item IF diagnostic | 2/10 | **4/10** |

Unreleased legacy pilots (kept as negative results):
- 1,500-step retrieval pilot from `v21.2`: needle@16k `0.1402` vs null arm `0.1343` (`Δ ≈ +0.006`, `item_acc = 0.000`).
- 14,000-step answer-only needle run: memorized the fixed template (`item_acc = 1.0`) while collapsing 2k LM criterion to `4.56` (8k) / `6.65` (16k) with negative two-arm gain (`−0.150 / −0.106`).
- 8k GLA-S pilot (12k steps @ 8k + 1k 2k repair): 8k long-tail dropped `−0.2784` (`2.9648`), but 8k two-arm gain regressed (`+0.0451` vs seed `+0.0491`).
- Short-foundation FP32-core pilot: procedural skills rose `5/38 -> 24/38`, but role continuation stayed `0` and 5-file criterion regressed `2.5595 -> 2.7010`.

## 5. Legacy `bench/` numbers (`v15b` and paired `v21.1-chat`)

The full 1,020-item `bench/` run on the legacy `v15b` model scored `0.1037` weighted total (`95% CI 0.032–0.130`, `59.61%` think-leakage, `72.94%` truncation). On a paired 204-item subset, `v21.1-chat` scored `0.1645` (`70.1%` cap-hit, `38.2%` leakage) vs `ep3` `0.0923` (`77.5% / 63.7%`, McNemar `p = 0.003`).
