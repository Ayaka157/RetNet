# Evaluation

How checkpoints and code changes are measured. All numbers produced by these evaluations are collected in [`RESULTS.md`](RESULTS.md); commands are in [`../RUNBOOK.md`](../RUNBOOK.md).

## 1. SWA-RetNet-v2 & Tide

### Held-out validation CE (2k and 4k)
Measured on the four disjoint `val/*.bin` shards (`en_edu`, `zh_edu`, `zh_hq`, `math`, 10M tokens total) at `seq=2048` and `seq=4096`. We report each domain separately plus the unweighted mean (`SWA-RetNet-v2-0.5B-Base`: **`2.6035`** at 4k).

### 4k beyond-SWA context gain (`scripts/retnet_v2/eval_context_v2.py`)
Because the five SWA layers cover `W=512` tokens, any perplexity drop between `512` and `4,096` tokens has to come from the 19 Multi-Scale Gated Delta-Retention layers. On 24 held-out 4k windows per language (`en_edu`, `zh_edu`), we score the **final 256 tokens** twice: once with only 512 tokens of prefix (`CE_short`) and once with the full 4,096 tokens (`CE_full`), reporting $\Delta_{\text{marginal}} = \text{CE}_{\text{short}} - \text{CE}_{\text{full}}$ and a 95% bootstrap CI:
- `SWA-RetNet-v2-0.5B-Base`: EN **`+0.0480`**, ZH **`+0.0332`**.
- `SWA-RetNet-v2-0.5B-Tide`: EN **`+0.0565`** (`[+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).

### SFT v3 multi-objective validation
Scored on `2,612` entity-disjoint validation rows across `dialogue`, `tide`, `memory`, `lm`, and their weighted total (`0.44 / 0.28 / 0.14 / 0.14`). Tracking `lm` alongside chat loss catches forgetting early (`2.6101 -> 2.6420`, `+0.032 nat`).

### Local comparison suite and O(1) scaling (`scripts/retnet_v2/eval_full_comparison.py`)
Runs side-by-side on a single 8 GB RTX 3070 across `Tide`, `SFT v2`, and legacy `v21.3-chat`:
- 14 structured prompts covering short updates (2), 1k beyond-SWA updates (2), 2.5k deep updates (2), English updates (2), role correction (1), abstention on unknown facts (1), and everyday bilingual chat (4), plus a repetition-loop count.
- Decode speed (`tok/s`) and peak VRAM (`GiB`) across `512`, `2,048`, and `4,096` prefill lengths (`Tide`: `20.0 / 18.9 / 18.1 tok/s`, `1.50 / 2.02 GiB` at 2k / 4k).
- Extra behavioural checks on Tide: 6-turn rapid predicate switches (`6/6` zero repetition), basic science/math sanity, self-aware playful riffing, and 5-mode `<|think|>` adherence.

### Architecture ablation (`scripts/retnet_v2/ablation_gate0.py`)
A 4-layer controlled test (`seq=128`, `W=32`, 600 steps) on Overwrite-MQAR and condition-choice selection (`swa_retnet` scored `99.7% / 100.0%` vs scalar `retnet_vanilla` `37.4% / 49.5%`).

## 2. Unit and integration tests (`tests/`)

Run from the repository root with `RETNET_FAST_CHUNKWISE` and `RETNET_FUSED_CE` unset:

```powershell
python -m pytest tests -q
```

Current status: **`462 passed, 2 skipped`**. The suite covers:
- SWA-RetNet-v2 & Tide: `test_retnet_v2.py` (parameter counts, chunkwise vs recurrent equivalence, O(1) state, SWA ring buffer) and `test_sft_v3_tide.py` (`code=2` filler masking, balanced `<|think|>`, dataset/trainer checks).
- Dual-model serving: `test_serve_dual_model.py` (v2/v21 routing, 5-mode thinking guardrails, premature-EOS `<|/think|>` auto-close, 64-turn token budget), `test_play_accounts.py`, `test_play_titles.py`, `test_play_v2_prompt.py`.
- Legacy v21 model, trainer, data, and `bench/`: `test_model.py`, `test_fast_chunkwise.py`, `test_parallel_chunkwise_equiv.py`, `test_plan_*.py`, `test_control.py`, `test_live_params.py`, `test_no_decay_1d.py`, `test_train_config_guards.py`, `test_longdialog_*.py`, `test_checkers.py`, `test_bench_equivalence.py`, and regression tests.

## 3. Legacy v21 metrics (for reading historical tables)

- 5-file 2k criterion (`scripts/repair/plan_eval.py`): token-weighted CE across `4,454,400` held-out tokens (`CFE` 42.67%, `fineweb_edu` 24.19%, `cosmopedia` 18.16%, `wikipedia_zh` 8.28%, `open_web_math` 6.71%; SkyPile excluded). `v21.0: 3.5027 -> v21.1: 2.4885`.
- Liveness and γ integrity: all `504,179,896` parameters non-zero, 0 dead slabs on the 1,920-slab audit, and `scripts/check_export_gamma.py` for checking retained decay heads on long-context exports.
- 16k / 8k long-context gates (`scripts/longctx/longctx_eval.py`): within-document by-position CE, two-arm `Δ_marginal_long`, needle-in-haystack with a mandatory null arm and `item_acc`, and γ-revert control.
- Chat validation & behaviour (`scripts/longctx/chat_val.py`, `scripts/chat_behaviour_suite.py`): plain CE on `chat_pack_v13` val plus 18-prompt cap-hit and unclosed-`<think>` checks (`v21.3-chat`: `0/18` both).
- Frozen `bench/` harness (`bench/CONTRACT.md`): 1,020 items, 44-predicate grading DSL, bit-exact decoder. The last full score (`0.1037`) belongs to the legacy `v15b` model; SWA-RetNet-v2 has not been run on it.

## 4. Reporting conventions

Keep per-domain and per-objective breakdowns next to averages, pair long-context numbers with two-arm CIs or null arms, include regressions and caveats (such as Tide's `9/14` vs SFT v2's `14/14` on structured updates), and always label legacy v21/v15b figures when placing them beside v2 results.
