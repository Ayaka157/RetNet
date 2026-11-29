# EVAL — criteria, protocols, tiers and gates

Everything that decides whether a result counts. Commands are in [`../RUNBOOK.md`](../RUNBOOK.md) §4;
the numbers they produced are in [`RESULTS.md`](RESULTS.md).

## 1. Primary criterion (2k, held-out)

`criterion = Σ_file (tokens_file × loss_file) / 4,454,400` on the **5 non-skypile validation files** of
`data_cache/pretrain_v2`, evaluated at seq 2048 / chunk 128 / bf16 / fast chunkwise by
`scripts/repair/plan_eval.py` (5-file default). The fixed validation images are packed in
`data_cache/val_pack` (2,175 × 2,049 rows), so the number is comparable across all models.

| File | Tokens | Weight |
| --- | --- | --- |
| chinese_fineweb_edu_v2 (CFE) | 1,900,544 | 42.67 % |
| cosmopedia (cosmo) | 808,960 | 18.16 % |
| fineweb_edu | 1,077,248 | 24.19 % |
| open_web_math (math) | 299,008 | 6.71 % |
| wikipedia_zh (wiki) | 368,640 | 8.28 % |
| **total** | **4,454,400** | 100 % |

`--all-files` (6 files, + skypile) gives a **diagnostic** number only (≈3.5773 for the v21.0 baseline);
never quote it as the criterion. The 2026-10-24 audit established that the evaluator must default to the
5 files — one of several evaluator fixes.

## 2. Repair-round tiers and secondary criteria

| Tier | Criterion | Meaning |
| --- | --- | --- |
| stretch | ≤ 2.70 | new capability level |
| **T1 primary** | **≤ 2.85** (strict beat ≤ 2.84) | recover the pre-forgetting best (2.8471) |
| T2 acceptable | ≤ 3.10 | minimal deliverable |
| failure | > 3.10 | no publishable claim |

Secondary criteria (both must be reported at every gate):

- **Liveness:** 504,179,896 / 504,179,896 non-zero (**100 %**); 0 dead slabs at step ≥5 on the
  1,920-slab audit; in-run `[gamma] live=100.000000 %`. If the freeze fallback is used the honest
  wording is 504,179,896 non-zero / 502,081,720 gradient-covered (99.584 %).
- **Context at 2k:** two contiguous two-arm metrics on the last 256 positions:
  - `Δ_ablate = L(tail | no preceding tokens, offset=1792) − L(tail | full 2048)` — context-use floor
    (baseline ≈ +0.24…+0.26 CFE / +0.20 wiki);
  - `Δ_marginal = CE(tail | forward x[1536:], offset=1536) − CE(tail | forward x[256:], offset=256)` —
    the effective-context (2k) metric (baseline ≈ −0.0127 CFE / +0.0182 wiki, i.e. effective context
    ≈256 tokens in the v21.0 baseline).
  - **C-min:** `Δ_marginal ≥ Δ_marginal₀ − 0.03`, no NaN at 2048, by-position last bucket ≤ first +0.05,
    `Δ_ablate ≥ 0.15`. **C-T1:** `Δ_marginal ≥ +0.05` CFE and `≥ +0.08` wiki; `Δ_ablate ≥ Δ_ablate₀ − 0.02`.
- **Chat:** chat-val T1 ≤2.46 (do not lose the last trained chat state), acceptable ≤2.60, stretch ≤2.30,
  hard-fail >2.80.

## 3. Gate ladder (repair round)

| Gate | When | Rule |
| --- | --- | --- |
| G0.1–G0.10 | preflight | hardware check, data audit `ALL PASS`, identity `max|Δlogits|=0`, 5-step liveness/slab audit, manifest preflight, baseline reproduce 3.5023 ±0.02, EOS audit, disk branch |
| P0.5 | 2 × 2,000 steps | revived vs control, full criterion; GO if gap = Δrev − Δctl ≤ +0.02 (measured −0.0351) |
| G1 | 14,000 | criterion ≤3.08 → continue unchanged; 3.08–3.25 → continue with trims; >3.35 → stop |
| G2 | 54,000 | ≤2.95 → continue; 2.95–3.10 → skip γ2; >3.10 → stop, no R2 |
| G3 | 76,000 (C-end) | T1 ≤2.85 / T2 ≤3.10; context C-min/C-T1; export verification |
| G4 | 81,000 (after chat) | chat-val ≤2.46; post-chat held-out ≤ C-end +0.10, else headline stays C-end export |

## 4. Long-context evaluation

> **2026-11 campaign note.** The current retrieval run uses the same registered T2 gate below, but a
> new data design: 20,000 needle rows with **answer-only** loss (last five tokens weight 1) staged
> separately from 8,000 long-doc + pretrain replay rows. The replay stage runs first (2k steps), then
> the answer-only needle stage (14k steps). `item_acc ≥ 0.001` is a smoke gate, not a claim of
> retrieval: the claim bar remains the T2 Δ and absolute needle gate below. Old `retrieval_mix`
> numbers are legacy and must be labelled as such.


Protocol (all measured on the **eval slice** of the document-hash holdout, fp32 γ pinned):

| Metric | Definition | Purpose |
| --- | --- | --- |
| 2k criterion | §1 criterion on the long-context model | regression guard |
| by-position long-tail | within-document loss of the last positions at 4k / 8k / 16k (and 32k zero-shot); reported as `long-tail` at the exact position bucket | does long-range LM improve? |
| `Δ_marginal_long` | two-arm forward: CE on the tail after 512 vs 1792 tokens, at their absolute offsets | effective-context gain |
| needle-in-haystack | 120 items/depth (0.1/0.5/0.9), 10-way digits, pooled endpoint; **a null arm without the needle is mandatory**; digit accuracy and `item_acc` | functional retrieval |
| chat-val | chat validation loss on `chat_pack_v13` val | chat regression |

Tiers (registered before the run):

| Metric | T2 (success) | T1 (stretch) |
| --- | --- | --- |
| 2k criterion total | ≤ C-end + 0.10 | ≤ C-end + 0.05 |
| 16k within-doc long-tail | ≤ −0.20 nat | ≤ −0.30 nat |
| needle@16k | Δ ≥ +0.10 absolute **and** absolute ≥ 0.18 | (same) |
| `Δ_marginal_long`@16k | ≥ +0.03 absolute | (same) |

**"bytest"** in older planning notes means the **by-position test** (the by-position long-tail table);
it is run with `plan_eval.py --by-position` (2k packs) or `longctx_eval.py --bypos` (16k packs). It is
not a byte-level metric.

Interpretation rules learned from the run:

- A needle gain without a null-arm comparison is not evidence of retrieval (the pilot's 0.1402 came with
  a 0.1343 null arm — the honest delta is ≈+0.006).
- `item_acc` (all five digits correct) is a stricter, less gameable secondary metric; the pilot showed
  digit-level accuracy can rise by bias while `item_acc` stays 0.
- The γ-revert control (same weights, calibrated decays reverted) separates "more tokens/data" from
  "γ calibration"; contribution < ~0.02 nat means the calibration is not the mechanism.

## 5. Chat validation

`python scripts/longctx/chat_val.py --model <dir> --tag <name>` — validation loss on
`data_cache/chat_pack_v13`'s val split (833 × 2,049 rows). **It is plain, unweighted teacher-forced CE
over all positions** (prompt and pad included; 45.7 % of the windows are mid-conversation continuation
rows). It is a distribution-fit metric, **not** a chat-ability metric; default-behaviour measurements are
in [`ANALYSIS.md`](ANALYSIS.md) §3. Current values, with the protocol labelled: v21.1-chat **2.2573**,
v21.2 **2.6193**, v21.1 C-end export **3.1064** (all plain CE); the v21_export plain-CE anchor is
**2.4741**, while the historical best chat state `v15b_ep3` scored **1.9459 wcode-weighted ≈ 1.975 plain**.
The G4 T1 = 2.46 threshold was inherited from v21's 2.4595, a wcode-weighted in-domain trainer eval whose
`val_dir` was also a training corpus (flagged as untrustworthy in `retnet_hf/train.py`), so the "pass" is
against a low reference. `chat_pack_v13` reply statistics: per-turn median 22 tokens, token-weighted median
458, fresh (prompt-aligned) turns median 402 / mean **587** — the older "median reply ≈ 570" is a mean, not
a median.

## 6. Benchmark v3 (legacy scoring basis)

`bench/` holds a frozen 1,020-item benchmark: 15 categories, E/M/H tiers, a 44-predicate grading DSL,
per-request RNG streams, and a fast decoder proven bit-exact against the reference. Run via
`scripts/bench_v3.py` (build the item bank with `scripts/compile_bench.py`, re-report with
`scripts/bench_report.py`).

Caveats: single seed for the last reported run; items cap new tokens at 16–160 while the training reply
median is ~570, so truncation (72.9 %) dominates several categories; statistically significant
comparisons need the paired McNemar report. The last full number (**weighted total 0.1037**, 95 % CI
0.032–0.130) belongs to the **v15b-era model** and is a legacy number — the current v21.1/v21.2 models
have not been re-scored. See `bench/CONTRACT.md` for the item/DSL contract.

## 7. Verification suite (code-level gate)

`python -m pytest tests -q` (run **without** `RETNET_FAST_CHUNKWISE`). What it protects:

| Group | Tests |
| --- | --- |
| model math | `test_model` (three-form equivalence, toy scale), `test_fast_chunkwise`, `test_parallel_chunkwise_equiv`, `test_head_group_norm` |
| training stack | `test_plan_pipeline`, `test_plan_integration`, `test_plan_gc`, `test_plan_reschedule`, `test_control`, `test_live_params`, `test_no_decay_1d`, `test_train_config_guards`, `test_runner_lockstep` |
| data | `test_build_scripts`, `test_eos_present`, `test_val_disjoint`, `test_longctx` |
| serving | `test_play_v2_prompt` |
| bench | `test_checkers` (all 44 predicates), `test_bench_equivalence` (bit-exact decoders) |
| regressions | `test_regressions_extra`, `test_growth_trainable`, `test_gamma_reinit`, `test_gla_gamma_init` |

**Free post-run checks (not in `pytest`; they load a model):**

- `python scripts/chat_behaviour_suite.py --model checkpoints/retnet_500m_repair_chat` — cap-hits,
  unclosed `<think>`, stop reasons, length, tok/s on the fixed 18-prompt suite. Baseline and thresholds:
  [`ANALYSIS.md`](ANALYSIS.md) §3.4.
- `python scripts/check_export_gamma.py --model <export> --claim-context 16384` — a "16k" export must
  retain at least one head with weight ≥ 0.1 at 16k; `longctx_16k` fails by design (0 heads).
  Both are documented in [`../RUNBOOK.md`](../RUNBOOK.md) §4b.

## 8. Reporting rules

1. Report the **5-file criterion**, per-file values, and the gate tier it meets — not a selected metric.
2. Report the null arm for every retrieval number; report `item_acc` alongside digit accuracy.
3. Label variants: the headline is the C-end export; the chat model is a labelled variant.
4. Report `Δ_ablate`/`Δ_marginal` with both baseline and final values, plus the validation row.
5. Keep negative results (retrieval pilot, 32k zero-shot, chat regression) in the same table as gains.
6. Label legacy numbers whenever an old model's figure appears.


### 8k campaign gates (2026-11-12, seed-relative to v21.3-chat)

The 8k campaign is a long-document/context adaptation, not a retrieval claim by default. All deltas are
paired against the seed v21.3-chat on the same windows/items.

| Metric | T2 | T1 |
|---|---|---|
| 2k criterion Δ | ≤ +0.03 | ≤ +0.02 |
| 8k within-document long-tail Δ | ≤ −0.15 | ≤ −0.25 |
| 8k two-arm `Δ_marginal_long` gain | ≥ +0.02 and CI > 0 | ≥ +0.04 |
| chat (concise, n=18 directional) | cap ≤10 %, unclosed ≤2 %, median 20–150 | no worse than seed |
| decay integrity | 20 heads with w(8k) ≥0.1; only γ changed; frozen equality | — |

The 8k needle result is **diagnostic only** (chance ≈0.1161 at 8k); it is not a release gate. If
long-tail passes but two-arm does not, the release is labelled "8k long-document adaptation", not
"effective 8k context". See [`RESULTS.md`](RESULTS.md) §5 and the bilingual legacy technical reports for the executed outcome.
