# EVAL — evaluation protocols, criteria, and test suite

How models and code changes are evaluated across the current **SWA-RetNet-v2 / Tide** mainline and the legacy **v21** baseline.
Measured numbers are tabulated in [`RESULTS.md`](RESULTS.md); commands are in [`../RUNBOOK.md`](../RUNBOOK.md).

---

## 1. Current mainline evaluation — SWA-RetNet-v2 & Tide (SFT v3)

### 1.1 Pretraining held-out validation CE (`2k` / `4k`)
Evaluated on the 4 disjoint `val/*.bin` shards (`en_edu`, `zh_edu`, `zh_hq`, `math`, 10M tokens total) at `seq=2048` (Stage 3A) and `seq=4096` (Stage 3B), reporting both per-domain CE and unweighted 4-domain mean (`SWA-RetNet-v2-0.5B-Base`: **`2.6035`** at 4k).

### 1.2 4k beyond-SWA two-arm context gain (`scripts/retnet_v2/eval_context_v2.py`)
Because the 5 local SWA layers cover `W=512` tokens, any genuine improvement from `512` to `4,096` tokens must pass through the 19 Multi-Scale Gated Delta-Retention layers.
On held-out `en_edu` and `zh_edu` 4k windows, the evaluator compares the CE on the **final 256 tokens** under two arms:
- **Short arm (`512`):** only the preceding 512 tokens visible.
- **Full arm (`4096`):** full 4,096-token document visible.
- **Metric:** $\Delta_{\text{marginal}} = \text{CE}_{\text{short}} - \text{CE}_{\text{full}}$ (positive = long context beyond `W=512` lowers perplexity), reported with 95% bootstrap confidence intervals across 24 windows.
  - `SWA-RetNet-v2-0.5B-Base`: EN **`+0.0480`**, ZH **`+0.0332`**.
  - `SWA-RetNet-v2-0.5B-Tide`: EN **`+0.0565`** (`[+0.0236, +0.1025]`), ZH **`+0.0254`** (`[+0.0112, +0.0445]`).

### 1.3 SFT v3 multi-objective held-out validation
Measured on the `2,612` entity-disjoint validation rows (`val.{ids.npy,wcode.npy}`) across all four active loss buckets plus their weighted sum (`0.44 dialogue + 0.28 tide + 0.14 memory + 0.14 lm`). Monitoring `lm` directly detects catastrophic forgetting against the 4k base (`2.6101 → 2.6420`, `+0.032 nat`).

### 1.4 Local comparison suite & O(1) scaling (`scripts/retnet_v2/eval_full_comparison.py`)
Runs head-to-head on a single 8 GB RTX 3070 across `SWA-RetNet-v2 Tide`, `SFT v2`, and legacy `v21.3-chat`:
- **14-item structured suite:** short-range updates (2), 1k beyond-SWA updates (2), 2.5k deep-4k updates (2), English updates (2), role correction (1), unknown-fact abstention (1), and everyday bilingual chat (4), plus repetition-loop counting.
- **O(1) decode scaling:** measures decode throughput (`tok/s`) and peak VRAM (`GiB`) across `512`, `2,048`, and `4,096` prefill lengths (`Tide`: `20.0 / 18.9 / 18.1 tok/s`, `1.50 / 2.02 GiB` peak VRAM at 2k / 4k).
- **Behavioral probes:** 6-turn rapid predicate-switch anti-echo (`6/6` zero repetition), core science/arithmetic sanity, playful riffing disclaimer, and 5-mode `<|think|>` adherence (`off/auto/low/medium/high`).

### 1.5 Architecture ablation (`scripts/retnet_v2/ablation_gate0.py`)
Controlled 4-layer synthetic suite (`seq=128`, `W=32`, 600 steps) measuring Overwrite-MQAR and condition-choice accuracy (`swa_retnet` `99.7% / 100.0%` vs legacy `retnet_vanilla` `37.4% / 49.5%`).

---

## 2. Code-level verification suite (`tests/` — v3)

Run from the repository root **without** `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE` exported:

```powershell
python -m pytest tests -q
```

Measured baseline: **`462 passed, 2 skipped`**. Coverage groups:
- **SWA-RetNet-v2 & Tide:** `test_retnet_v2.py` (parameter count, chunkwise/recurrent equivalence, O(1) state, SWA ring buffer), `test_sft_v3_tide.py` (builder masking `code=2`, balanced `<|think|>`, dataset/trainer invariants).
- **Dual-model serving:** `test_serve_dual_model.py` (v2/v21 routing, 5-mode thinking guardrails, premature-EOS `<|/think|>` close, 64-turn budget), `test_play_accounts.py`, `test_play_titles.py`, `test_play_v2_prompt.py`.
- **Legacy v21 model & stack:** `test_model.py`, `test_fast_chunkwise.py`, `test_parallel_chunkwise_equiv.py`, `test_head_group_norm.py`, `test_plan_*.py`, `test_control.py`, `test_live_params.py`, `test_no_decay_1d.py`, `test_train_config_guards.py`, `test_growth_trainable.py`, `test_gamma_reinit.py`, `test_gla_gamma_init.py`, `test_longdialog_*.py`.
- **Data & bench:** `test_build_scripts.py`, `test_eos_present.py`, `test_val_disjoint.py`, `test_longctx.py`, `test_checkers.py` (44 predicates), `test_bench_equivalence.py`, `test_runner_lockstep.py`.

---

## 3. Legacy v21 evaluation protocols (labelled legacy)

Retained for interpreting historical `v21.0` / `v21.1` / `v21.2` / `v21.3-chat` results in [`RESULTS.md`](RESULTS.md) §1–6:

- **Primary 2k 5-file criterion (`scripts/repair/plan_eval.py`):** Token-weighted CE over `4,454,400` tokens across `CFE` (42.67%), `fineweb_edu` (24.19%), `cosmopedia` (18.16%), `wikipedia_zh` (8.28%), and `open_web_math` (6.71%); SkyPile excluded (`v21.0: 3.5027 → v21.1: 2.4885`).
- **Liveness & γ integrity:** 504,179,896/504,179,896 non-zero params, 0 dead slabs on the 1,920-slab audit, and `scripts/check_export_gamma.py` (verifies retained decay heads for claimed long-context exports).
- **16k / 8k long-context gates (`scripts/longctx/longctx_eval.py`):** Within-document by-position long-tail CE, two-arm `Δ_marginal_long`, needle-in-haystack (120 items/depth with **mandatory null arm** and `item_acc`), and γ-revert control.
- **Chat validation & behaviour (`scripts/longctx/chat_val.py`, `scripts/chat_behaviour_suite.py`):** Plain unweighted CE on `chat_pack_v13` val (distribution-fit metric) plus 18-prompt concise cap-hit / unclosed-`<think>` regression (`v21.3-chat`: `0/18` cap-hit, `0/18` unclosed).
- **Frozen `bench/` harness (`bench/CONTRACT.md`):** 1,020 items, 15 categories, 44-predicate grading DSL, bit-exact decoder, paired McNemar significance. Last full score (`0.1037`) belongs to the legacy `v15b` era; SWA-RetNet-v2 has not been scored on it.

---

## 4. Reporting rules

1. Report full multi-domain and multi-objective breakdowns alongside headline averages — never cherry-pick one metric.
2. Pair every long-context gain with a two-arm control (and 95% CI) or a null arm for retrieval probes.
3. Document negative results and 0.5B limitations alongside improvements (e.g., SFT v3 `9/14` vs SFT v2 `14/14` on structured updates, and exact-digit needle limits beyond `W=512`).
4. Clearly label legacy `v21` / `v15b` numbers whenever they appear next to SWA-RetNet-v2 results.
