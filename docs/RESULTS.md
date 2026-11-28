# RESULTS — consolidated current results

Current measured results include the released-model runs and the 2026-11-15
short-foundation pilot. Legacy numbers appear only where explicitly labelled. Raw evidence: archived plan
reports under [`archive/plans-2026-10/`](archive/plans-2026-10/), current logs under `logs/`, live
service health at `http://127.0.0.1:8077/play/api/health`.

Definitions of every criterion, tier and metric are in [`EVAL.md`](EVAL.md).

## 0. RetNet-v2 (500M SWA-RetNet, from-scratch modernization), 2026-11-28

From-scratch 513,081,852-parameter hybrid linear-recurrent model (`retnet_hf/modeling_retnet_v2.py`):
19 Multi-Scale Gated Delta-Retention layers + 5 Local Sliding-Window GQA Attention layers (`[4, 9, 14, 19, 23]`, `W=512`, `kv_heads=2`), SwiGLU (`3200`), Pre-RMSNorm, tied `32,768` bilingual ZH+EN BPE vocab, strict **O(1) inference memory (zero global KV cache)**.

- **Gate 0 Local Ablation (4-layer, 600 steps, `seq=128`, `W=32`):** `swa_retnet` achieved loss `0.459`, MQAR `99.7%`, Overwrite `100.0%` (vs legacy `retnet_vanilla` `1.498 / 37.4% / 49.5%` and `gla_s` `2.434 / 1.7% / 1.4%`).
- **Gate 3A + 3B Pretraining (`2× RTX PRO 6000`, `85.7k tok/s` @ both 2k and 4k, FP32 master AdamW + BF16 autocast, `5.45B` unique clean bilingual tokens):**
  - `milestone_wsd_stable_2k` (`step 18,000`, `4.72B` tok, peak LR `6e-4`): 2k val CE mean **`2.7649`** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`), `alpha_max=0.999946`.
  - `milestone_base_4k` (`step 20,800`, `5.45B` tok, 4k WSD cosine decay `6e-4 → 6e-5`): 4k val CE mean **`2.6035`** (`en_edu 2.844 / zh_edu 2.830 / zh_hq 2.801 / math 1.939`), `-0.1614 nat` annealing drop.
- **Gate 4 Two-Stage Bilingual 2k–4k SFT (`milestone_sft_4k/stage2_final`):**
  - Held-out SFT val: `dialogue 2.6158 → 1.9534`, entity-disjoint `memory 2.0324 → 0.0043`, continuous `lm` drift `+0.013–0.018 nat` at 4k (zero catastrophic forgetting).
  - **4k Beyond-SWA Two-Arm Context Gain (`eval_context_sft_stage2_4k.json`, `512` vs `4096` on final 256 tokens):**
    - EN `en_edu`: **`Δ_marginal = +0.0501 nat`** (95% CI `[+0.0315, +0.0747]`, 2.4× legacy `v21.1`'s `+0.0211`), 8-bucket slope `-0.2638 nat`.
    - ZH `zh_edu`: **`Δ_marginal = +0.0330 nat`** (95% CI `[+0.0166, +0.0547]`), 8-bucket slope `-0.2122 nat`.
- **Head-to-Head Local RTX 3070 Comparison (`logs/retnet_v2/eval_full_comparison.json`):**

| Model | Overall | Short Upd | 1k Beyond-SWA | 2.5k Deep-4k | EN Upd | Correction | Abstention | Everyday Chat | Loops | Decode `tok/s` (512 / 2k / 4k) | Peak VRAM (2k / 4k) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA-RetNet-v2 (stage2_final)`** | **`14/14`** | `2/2` | **`2/2`** | **`2/2`** | **`2/2`** | **`1/1`** | **`1/1`** | `4/4` | **`0/14`** | `14.4 / 15.0 / 14.6` | `1.54 / 2.07 GB` |
| `SWA-RetNet-v2 (stage1_best)` | `11/14` | `2/2` | `1/2` | `2/2` | `0/2` | `1/1` | `1/1` | `4/4` | `0/14` | `15.1 / 14.6 / 14.0` | `1.54 / 2.07 GB` |
| `v21.3-chat` (legacy) | `4/14` | `0/2` | `0/2` | `0/2` | `0/2` | `0/1` | `0/1` | `4/4` | `1/14` | `25.3 / 21.6 / —` | `2.43 GB / —` |

- **Gate 4B Tier C+ SFT v3 — 「汐 / Tide」 (`milestone_sft_v3_tide`, 2026-11-29, trained fresh from `milestone_base_4k` for `5,600` steps / `4.60h` on 2×RTX PRO 6000):**
  - Corpus: `132,919` clean bilingual train rows (`97.10M` supervised tokens across `zh_chat 50,854 / en_chat 32,715 / tide 25,669 / memory 11,681 / lm 12,000`), including `16,370` balanced open-domain bilingual CoT rows (`8:<|think|>` / `9:<|/think|>` `100%` closed), `100%` masked non-repeating fillers (`code=2`, `30.80M` tokens) eliminating SFT v2 short-turn repetition, Tide persona + self-aware playful riffing, and 5-mode thinking (`off / auto / low / medium / high`).
  - Held-out SFT v3 val (`step 0 → 5,600`): `weighted 2.6619 → 1.6366`, **`dialogue 2.3847 → 1.7677`** (`-0.186 nat` below SFT v2), `tide 2.6582 → 1.7376`, `memory 3.5924 → 0.0168`, `lm 2.6101 → 2.6420` (`+0.032 nat` drift).
  - **4k Beyond-SWA Two-Arm Context Gain (`eval_context_sft_v3_tide_4k.json`):** EN **`Δ_marginal = +0.0565 nat`** (CI `[+0.0236, +0.1025]`), ZH **`Δ_marginal = +0.0254 nat`** (CI `[+0.0112, +0.0445]`).
  - **Local Behavioral Verification (`logs/retnet_v2/eval_tide_v3_behavioral.json`):** 6/6 short-turn predicate-switch anti-echo (`美国首都 → 美国大洲 → 中国首都 → 中国大洲 → 2*3 → 1+3` zero repetition), accurate Newton gravity/physics, self-aware playful riffing (`【汐式野生脑洞版】`), and 5-mode thinking with premature-EOS auto-close guardrail (`17–20 tok/s` on RTX 3070).
- **Preserved Milestones (SHA256-verified on `D:\RetNet-backups\retnet_v2\`, `RESUME_MANIFEST.json`):** `milestone_wsd_stable_2k` (FP32 AdamW/RNG), `milestone_base_4k` (FP32 AdamW/RNG), `milestone_sft_4k/{stage1_best,stage2_final}`, and **`milestone_sft_v3_tide`** (`step 5,600`).
- **Local Serving (`serve/`):** Upgraded `127.0.0.1:8077/play/` to serve **「汐 / Tide (SWA-RetNet 0.5B · 4k)」** by default with live 5-mode thinking controls (`off / auto / low / medium / high`, thinking caps up to `1024` tok, `max_new_tokens` up to `2048`), dual-model switcher (`v21.3-chat` preserved for comparison), and 64-turn token-budget history delivery.

## Short-foundation pilot, 2026-11-15

The pilot failed continuation gates; no 8k/16k training or release followed.
FP32 core storage with BF16 compute improved distinct procedural skills from
5/38 to 24/38, but repair/role continuation remained at zero and full five-file
criterion regressed from 2.559538 to 2.700962 (+0.141423, limit +0.05).
These authored diagnostics are not population estimates. See the
[complete pilot report](research/LONG-DIALOGUE-PILOT-2026-11-15.md) for raw/deduplicated
rates, natural retention, limitations, missed checks and recovery state.

## 1. Repair round — v21.1 / v21.1-chat

Goal: revive the dead capacity of the v21 export and recover the held-out loss it lost to catastrophic
forgetting, without destroying chat. 81,000 training steps = R1 (heal 14k + main 40k) + R2 (anneal 22k +
chat 5k); DDP 2× RTX PRO 6000, bf16, chunkwise, 65,536 tokens/step.

**Primary criterion** (5 files, 4,454,400 held-out tokens, skypile excluded):

| | CFE | cosmo | fineweb | math | wiki | weighted criterion |
| --- | --- | --- | --- | --- | --- | --- |
| baseline v21.0 | 3.8609 | 2.8393 | 3.5005 | 2.7466 | 3.7320 | **3.5027** |
| repaired v21.1 (C-end) | 2.8187 | 1.6407 | 2.6485 | 2.2485 | 2.3742 | **2.4885** |
| Δ | −1.0422 | −1.1986 | −0.8520 | −0.4981 | −1.3578 | **−1.0142** |

Verdict: **T1 primary target ≤ 2.85 met** with margin (stretch ≤2.70 not met). All five files improved.

**Gates** (each measured on the full criterion):

| Gate | Step | Criterion | Requirement | Result |
| --- | --- | --- | --- | --- |
| G0.6 baseline | 0 | 3.5027 | reproduce 3.5023 ±0.02 | pass |
| P0.5 A/B | 2,000 | rev 3.5221→2.9943; ctl 3.5027→3.0100 | gap ≤ +0.02 → GO | **GO** (gap −0.0351) |
| G1 | 14,000 | **2.7270** | ≤3.08 continue | pass |
| G2 | 54,000 | **2.5209** | ≤2.95 continue | pass |
| G3 (C-end) | 76,000 | **2.4885** | T1 ≤2.85 / T2 ≤3.10 | T1 met |
| G4 (after chat) | 81,000 | chat-val **2.2573** (C-end export: 3.1064) | T1 ≤2.46, stretch ≤2.30 | both met |

**Liveness.** 504,179,896 / 504,179,896 parameters non-zero **(100 %)**, slab audit 0 dead slabs from
step 2, in-run `[gamma] live=100.000000 %`. The "half the parameters never train" defect is fixed.

**Chat export.** Post-chat held-out criterion 2.5898 = C-end + 0.1013; the plan's bound was +0.10, so the
chat model is delivered as a **labelled variant** (`v21.1-chat`) and the headline stays the C-end export.

**Context (2k metrics).** C-min PASS (`Δ_ablate` +0.2105, `Δ_marginal` +0.0211); C-T1 **not met**
(CFE +0.0209 vs +0.05 required; wiki +0.0184 vs +0.08) — as registered in the plan, and the reason the
long-context phase was authorised next.

## 2. Long-context round — v21.2

Tier 0: 13,000 steps at seq 16,384 (= 0.852 B tokens), base = C-end with 20 heads' γ calibrated
(C1 candidate), data = within-document Wikimedia/Gutenberg packs. Final gate table (eval slice, fp32 γ):

| Metric | Baseline | v21.2 | Gate | Verdict |
| --- | --- | --- | --- | --- |
| 2k criterion | 2.4885 (C-end) | **2.5524** | T2 ≤ +0.10; T1 ≤ +0.05 | **T2 pass** (+0.0639); T1 fail |
| 16k within-doc long-tail | 3.2841 | **2.5942** | T2 ≤ −0.20; T1 ≤ −0.30 | **pass both** (−0.690) |
| by-position long-tail 4k / 8k | 3.2124 / 3.2300 | 2.5941 / 2.5967 | — | −0.62 / −0.63 |
| needle@16k (120/depth, pooled) | 0.1000 (chance) | **0.0978** | Δ≥+0.10 and abs ≥0.18 | **fail** (Δ −0.002) |
| needle@8k / @4k | 0.1161 / 0.2678 | 0.1117 / 0.2572 | — | flat |
| two-arm `Δ_marginal_long`@16k | +0.0418 | +0.0407 | T2 ≥ +0.03 | absolute pass, **no gain** |
| 32k zero-shot by-position | not trained | long-tail 3.0214, slope +0.231 | report only | degraded |
| chat-val after A3 | 3.1064 (C-end) | 2.6193 | report only | better than C-end, worse than v21.1-chat 2.2573 |
| liveness / export | 100 % | 100 %; 365 keys, finite | — | pass |

**γ-revert control.** Same weights with the 20 calibrated heads reverted to C-end values: long-tail
2.6036 vs 2.5942 (Δ ≈ 0.01 nat), needle 0.0930 vs 0.0978. Conclusion: the **γ calibration contributed
≈0.01 nat at most**; the gain came from long-document training data. The calibrated heads also relaxed
during training (max γ 0.99995 → 0.99945 by ~9k steps). The 2026-10-29 analysis re-measured the export:
γ_max = 0.99957979 (half-life 1,649 tokens), no head with a 16k memory path, and the −0.69 nat gain is a
uniform level shift at every position — see [`ANALYSIS.md`](ANALYSIS.md) §4 for the mechanism, the local
distance benchmark and the γ-restore experiment.

**Honest verdict.** Registered success (T2) was **not fully met** because the needle gate failed. The
phase nevertheless delivers a measured long-context LM improvement (−0.69 nat at 16k, −0.62/−0.63 at
4k/8k) at a +0.064 regression at 2k, with a clean export. The plan's core hypothesis — "16k ability is a
decay problem" — is falsified in this Tier-0 form: long-document LM training improves long-range loss but
does not create functional retrieval at 0.5 B / 0.85 B tokens.

**Known deviation.** G2/G3 intermediate checkpoint gates could not be recomputed after the run because
`save_total_limit=4` pruned `checkpoint-7000/10800`. The in-run monitor (val_16k_flat 2.354 → 2.353,
flat, no S2 trigger) and the final G4 table stand; this is documented rather than hidden.

## 3. Retrieval pilot — negative result (not a release)

1,500 steps at 16k from v21.2 on needle-augmented within-document packs (2,000 rows, one needle per row,
depth 0.1/0.5/0.9, exact evaluator template), lr 5e-6 → 1e-6.

| Measurement | Result |
| --- | --- |
| natural `val_16k_flat` (forgetting guard) | 2.3698 → 2.3748 (+0.005 over the run) |
| teacher-forced probe (200 fixed dev rows) digit accuracy | 0.107 → 0.111 → 0.111 at steps 500/1000/1500 |
| teacher-forced `item_acc` (all 5 digits right) | **0.000** |
| official evaluator needle@16k | **0.1402** (baseline 0.1000) |
| **null arm** (same evaluator, no needle) | **0.1343** |
| needle@8k | 0.1394 |
| natural criterion / 16k long-tail after pilot | 2.5496 / 2.5667 |

Verdict: the apparent gain over baseline is mostly **answer-digit bias**, not retrieval (Δ vs null
≈ +0.006; `item_acc` 0). 1,500 steps of needle-style fine-tuning do not create retrieval in this model.
A real retrieval objective needs much more data/steps and probably architectural help — see
[`../ROADMAP.md`](../ROADMAP.md) §2.

## 4. Chat serving — current live state

- Model: `checkpoints/retnet_500m_repair_chat` (v21.1-chat), bf16, context 2048, one worker.
- Local `http://127.0.0.1:8077/play/` · public `https://retnet.ayaka157.icu/play/` (cloudflared tunnel).
- Health JSON at last check: `"ok":true, "model":"checkpoints/retnet_500m_repair_chat",
  "device":"cuda", "dtype":"bf16", "params":504179896, "workers":1, "context_max":2048`,
  `last_tok_per_s` ≈ 25.5 on the local RTX 3070; uptime ~14 h in this serving session.
- UI/browser fixes in `serve/index.html`: stats rendered under the reply, mobile layout, default 384 new
  tokens, AES preset, context-overflow trim that keeps BOS/system. Details: [`DEPLOY.md`](DEPLOY.md).

## 5. Benchmark (legacy scoring basis — label clearly)

`bench/` (bench v1, 1,020 items, 15 categories, 44-predicate DSL) was last fully run on the **v15b-era
0.5B model**: weighted total **0.1037** (95 % CI 0.032–0.130), think-leakage 59.61 %, truncation
72.94 %; among non-truncated items the score is 0.152. Category detail and caveats are in the technical
report and `bench/CONTRACT.md`. The 2026-10-29 analysis ran a **paired 204-item subset** (every 5th item,
same seed) on the current chat model and the historical ep3 model: **v21.1-chat 0.1645 (95 % CI
0.090–0.218), 70.1 % cap-hit, 38.2 % leakage** vs **ep3 0.0923 (0.013–0.139), 77.5 % / 63.7 %** (paired
McNemar p = 0.003, chat better; long-context, code and math are 0.00 for both). The subset is **not
comparable** to the legacy full-1,020 number — do not attribute 0.1037 to v21.x, and do not quote the
subset as a full score. Full tables: [`ANALYSIS.md`](ANALYSIS.md) §3.4/Appendix A.5.

## 6. Budget (actual)

| Item | Amount |
| --- | --- |
| AutoDL balance at 2026-10-27 20:07 | ¥144.50 |
| Repair round (81,000 steps, R1+R2, incl. P0/P0.5 and exports) | ≈ ¥70 (ended 01:25) |
| Long-context phase (13,000 steps @16k + eval/export/staging) | ≈ ¥59 |
| Retrieval pilot + serving checks (later session) | small; balance consumed to ≈ ¥18 before the final stop |
| Machine state | instance stopped 2026-10-28 04:20, later restarted briefly for the pilot, stopped again |
| Reserve | ¥10 target kept |

Hardware price: 2× RTX PRO 6000 ¥13.97/h; 1× RTX PRO 6000 ¥6.98/h; RTX 3090 ¥1.48/h; local 3070 free;
no-GPU instance ¥0.10/h.

## 7. Where the evidence lives

- Plan/review/result documents: [`archive/plans-2026-10/repair_v21/`](archive/plans-2026-10/repair_v21/)
  (`RESULT.md`, `P0_EVIDENCE.md`, `CODE_BASE.md`, `PLAN.md`), [`archive/plans-2026-10/long_context/`](archive/plans-2026-10/long_context/)
  (`RESULT.md`, `SUMMARY.md`, `DECISION.md`, `PLAN_v2.md`, reviews),
  [`archive/plans-2026-10/FINAL_REPORT.md`](archive/plans-2026-10/FINAL_REPORT.md) (incl. retrieval pilot
  addendum).
- Current logs: `logs/longctx/` (`gates_baseline.json`, `gates_final.json`, `longctx_eval.jsonl`),
  `logs/needle/`, `logs/repair_v21/` (summaries), `logs/serve*`, `logs/play_state.json`.
- Pulled artefact bundle and model copies: [`../archive/20261028_longctx_pull/`](../archive/20261028_longctx_pull/).
- Old-machine provenance for the data packs: [`../archive/20261028_recover/MANIFEST.md`](../archive/20261028_recover/MANIFEST.md).


## 6. Post-training round — 2026-11-12 (current)

**Chat: PASS and released as a labelled demo variant.**

Starting from the latest post-fixed v21.1-chat, the run did 8,000 concise/IF SFT steps (117,712
prompt-aligned rows), then a 2,000-step low-LR replay repair on a 20 % general-pretrain mix. The first
8k model passed behaviour but failed the criterion gate (2.6978, +0.108 vs seed); the replay repair
restored it without losing stopping behaviour.

| Metric (concise, n=18) | v21.1-chat seed | v21.3-chat |
| --- | ---: | ---: |
| cap-hit | 33.3 % | **0 %** |
| unclosed think | 5.6 % | **0 %** |
| median reply | 107 tok | **63 tok** |
| held-out criterion (5 files) | 2.5898 | **2.5914** (+0.0016) |
| 10-item IF diagnostic | 2/10 | **4/10** |

**Gate: PASS** (cap ≤10 %, unclosed ≤2 %, median 20–150, criterion Δ ≤+0.02 vs seed).
Weights: `checkpoints/posttrain/chat_main_v211_replay`; SHA256
`40a919bca43dfad776203af463598c79cd0f340b40c39a592995e518250fc54e`.
HF: [`Ayaka157/RetNet-0.5B-v21.3-chat`](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat),
commit `1cdd244`. The local demo at `http://127.0.0.1:8077/play/` serves it. This is a short, stopping
assistant under the concise preset, not a knowledge/code model.

**Caveat (manual screenshot test, 2026-11-12):** the gate measures stopping/length, not semantic
relevance. The same model still self-identifies as DeepSeek, can return an empty reply to “中午好”, and
answers “?” with punctuation. Do not call it human-like; the 18-prompt gate is insufficient for chat
quality. The screenshot showing the old `retnet_500m_v21_export` was a stale service launch, not this
checkpoint.

**Retrieval: FAIL, not released.**

Base_C1 with frozen γ; 2,000 replay steps + 14,000 answer-only needle steps at 16k. The answer-only
supervision produced a pathological overfit: needle/item accuracy 1.0, null-arm Δ ≈ +0.88, but the
2k criterion collapsed to **4.56 at 8k** and **6.65 at 16k**, and the two-arm marginal was negative
(−0.150 / −0.106). Gate failure is unambiguous. This is a clean negative for answer-only LM training
at this data/token budget: it learns the label format while destroying general language modelling. No
retrieval checkpoint was released; `longctx_16k` remains the prior long-context reference.

**Budget.** Remote compute ran roughly 6 h on 2×PRO 6000 at ¥13.97/h (≈¥84), inside the ¥163 cap. The
local RTX 3070 served final chat validation/demo; no paid run is left active.

**Deferred.** Code/math probe and wider IF evaluation were not run; chat/16k were the priority and the
retrieval result consumed the remaining time.
## 7. 8k GLA-S experiment (2026-11-13)

- 12k steps @8k + 1k 2k repair on GLA-S; cost ≈3.87 GPU-h / ≈¥64.7 of ¥88.12.
- 2k criterion **2.5597** vs seed 2.5914 (Δ **−0.0317**, pass).
- 8k long-tail **2.9648** vs seed 3.2432 (Δ **−0.2784**, pass).
- 8k two-arm **+0.0451** vs seed +0.0491 (gain **−0.0041**, point estimate; required +0.02; registered CI not emitted).
- Chat gate PASS; needle diagnostic 0.1206; γ equality PASS.
- **Not released.** The checkpoint is a long-document experiment, not an effective-8k release; v21.3-chat remains served. Full report: [research/8K-RESULT.md](research/8K-RESULT.md).
