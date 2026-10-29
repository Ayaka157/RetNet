# RESULTS — consolidated current results

All numbers below are **current, measured** results from the 2026-10-27/28 runs (and the serving session
that followed). Legacy numbers appear only where explicitly labelled. Raw evidence: archived plan
reports under [`archive/plans-2026-10/`](archive/plans-2026-10/), current logs under `logs/`, live
service health at `http://127.0.0.1:8077/play/api/health`.

Definitions of every criterion, tier and metric are in [`EVAL.md`](EVAL.md).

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
