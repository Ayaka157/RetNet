# DIRECTORY_MAP — canonical directory ownership

Every functional part of this repository has one canonical path on `main`.
Authority: [`../CANONICAL.md`](../CANONICAL.md) · versions: [`../VERSIONS.md`](../VERSIONS.md) · capabilities: [`../FEATURES.md`](../FEATURES.md).

| # | Functional part | Canonical path | Version | Status |
| --- | --- | --- | --- | --- |
| 1 | Core runtime (legacy v21 math/tokenizer) | `retnet/` | runtime v2 | live (legacy compatibility) |
| 2 | HF modeling & training stack | `retnet_hf/` | hf v2 + v2-SWA | live (mainline + legacy) |
| 3 | Training launcher + run configs (legacy v21) | `run_task.py` + `tasks/` | v2 | live (legacy) |
| 4 | Data, training & evaluation tooling | `scripts/` (`retnet_v2/`, legacy subdirs) | tools v3 | live |
| 5 | Dual-model serving / deployment | `serve/` | serve v4 | live (`127.0.0.1:8077/play/`) |
| 6 | Benchmark harness | `bench/` | bench v1 | live (legacy scoring basis) |
| 7 | Verification suite | `tests/` | v3 | live (`462 passed, 2 skipped`) |
| 8 | Documentation, reports & figures | root `*.md` + `docs/` + `figures/` | docs v4 | live |
| 9 | Local runtime artefacts (gitignored) | `checkpoints/`, `data_cache/`, `logs/` | live artefacts | on disk only |
| — | Legacy chat prompt encoder | `play_v2.py` (root) | v2 | live (used by `serve/` `v21` slot) |

---

## 1. Code parts

### `retnet_hf/` — hf v2 + v2-SWA (mainline + legacy)

| File | Function |
| --- | --- |
| `modeling_retnet_v2.py` | **Current mainline:** 513M `RetNetV2ForCausalLM` (19 Multi-Scale Gated Delta-Retention + 5 Local SWA `W=512`, FLA/FlexAttention/Liger + pure-PyTorch fallback) |
| `delta_kernel.py` | Pure-PyTorch chunkwise WY and step-by-step recurrent Delta-Retention reference kernels + L2-norm |
| `objective_loss.py` | Weighted multi-objective cross-entropy helpers |
| `modeling_retnet.py` | Legacy v21 `RetNetHFConfig` / `RetNetForCausalLM` (504M scalar RetNet, `GrowthLayerNorm`, GLA routing, fused-CE interlock) |
| `train.py`, `plan.py`, `control.py`, `data.py` | Legacy v21 Trainer stack: hot-loadable stage plans, control flags, `SlabAudit`, `GammaGuard`, packed/flat datasets |
| `retention_fast.py`, `fused_ce.py` | Legacy v21 closed-form chunkwise kernel (`RETNET_FAST_CHUNKWISE`) and interlocked fused CE |
| `gla_kernel.py`, `gla_train_patch.py` | Legacy experimental GLA-S gate kernel and patch |

### `scripts/` — tools v3

| Entry | Function |
| --- | --- |
| `scripts/retnet_v2/` | **Current mainline:** `ablation_gate0.py`, `build_pretrain_data.py`, `train_v2.py`, `build_sft_v3.py`, `train_sft_v3.py`, `eval_context_v2.py`, `eval_full_comparison.py`, plus `build_sft_v2.py` / `train_sft_v2.py` |
| `scripts/repair/` | Legacy v21 repair pipeline: data mixes, weight-revival surgery, verification/slab audit, freeze fallback, 5-file criterion evaluator |
| `scripts/longctx/` | Legacy v21 16k long-context pipeline: within-doc pack builder, γ calibration, gate evaluator, chat-val, needle packs |
| `scripts/posttrain/`, `scripts/longctx8k/`, `scripts/longdialog/` | Legacy v21 post-training (`v21.3-chat`), 8k GLA-S, and long-dialogue pilot scripts |
| `scripts/bench_v3.py`, `compile_bench.py`, `bench_report.py` | Benchmark build/run/report drivers (`bench/`) |
| `scripts/chat_behaviour_suite.py`, `check_export_gamma.py` | Legacy post-run behaviour and γ-integrity audits |
| `scripts/build_*.py`, `prepare_pretrain_v2.py`, `merge_shards.py` | Legacy v21 20k-BPE corpus & chat-pack builders |
| `scripts/export_figures.py`, `plot_training_status.py` | Legacy figure generators (`figures/`) |

### `serve/` — serve v4

| File | Function |
| --- | --- |
| `v2_runtime.py` | **Current mainline runtime:** SWA-RetNet-v2 Tide 4k loader, O(1) recurrent decoding, 5-mode `<|think|>` guardrails, 64-turn token-budget history, anti-copy guard, title generator |
| `retnet_play_server.py` | FastAPI + SSE dual-model server (`v2` Tide default + legacy `v21.3-chat`), single-worker FIFO queue, accounts & conversation API, `/play/api/health` |
| `index.html` | Standalone browser UI: model switcher, 5-mode thinking selector, Markdown + KaTeX rendering, collapsible `<think>`, cancellation, accounts/sidebar, JSON/TXT export & import |
| `play_store.py` | SQLite WAL store (no torch/FastAPI): PBKDF2 users, hashed cookie sessions, conversations, messages, import/restore |
| `play_titles.py` | Same-model conversation title generation for the legacy `v21` slot |
| `start_play.ps1`, `_play_supervisor.ps1` | Windows launcher (`-NoTunnel`, `-PublicHost`, `-Status`, `-Stop`, `-Clean`, `-Foreground`, optional gitignored `serve/local.env.ps1`) and process watchdog |

### `retnet/` — runtime v2 (legacy v21 core)

Handwritten scalar RetNet core (`model.py`), 20k ByteLevel BPE wrapper (`tokenizer.py`), shared v21 dialogue encoder (`chat.py`), packing (`packing.py`), and flat-shard datasets (`data.py`, `flatdata.py`). Used by the legacy `v21` comparison slot in `serve/` (via `play_v2.py`) and legacy scripts.

### `bench/` — bench v1

Frozen 1,020-item benchmark harness (`CONTRACT.md`, `checkers.py`, `registry.py`, `runner.py`, `fastgen.py`, `analysis.py`, `render.py`, `gen_basics.py`, `items/`, `pools/`, `data/bench_v3.jsonl`).

### `tasks/` — run configs v2 (legacy v21)

Flat directory of JSON run and stage-plan configs consumed by `run_task.py` for legacy v21 repair, 16k, 8k, needle, and GLA-S runs. Current SWA-RetNet-v2 runs launch `scripts/retnet_v2/` directly.

### `tests/` — v3

Flat pytest suite covering SWA-RetNet-v2 math/kernels (`test_retnet_v2.py`), Tide SFT v3 dataset & training invariants (`test_sft_v3_tide.py`), dual-model serving & thinking guardrails (`test_serve_dual_model.py`, `test_play_accounts.py`, `test_play_titles.py`), plus legacy v21 model/plan/data/bench regression tests.

---

## 2. Documentation, reports & figures

| Path | Function |
| --- | --- |
| Root `*.md` | `README.md`, `README.zh-CN.md`, `CANONICAL.md`, `VERSIONS.md`, `RUNBOOK.md`, `ROADMAP.md`, `FEATURES.md`, `AGENTS.md` |
| `docs/*.md` | `INDEX.md`, `RESULTS.md`, `RETNET_V2_DESIGN.md`, `TIDE_SFT_V3.md`, `ARCHITECTURE.md`, `DEPLOY.md`, `TRAINING.md`, `DATA.md`, `EVAL.md`, `REPRODUCTION.md`, `ANALYSIS.md`, `ANALYSIS.zh-CN.md`, `DIRECTORY_MAP.md`, `VERSIONS.md` |
| `docs/papers/` | Published bilingual technical report PDFs (current SWA-RetNet-v2 & Tide EN/ZH + legacy v21 Long-Context EN/ZH) |
| `docs/latex/` | XeLaTeX sources, vector figure generators (`makefigs_tide.py`, `makefigs.py`), and PDF verification scripts |
| `figures/` | Legacy v21 training/analysis figures and historical UI screenshots |

---

## 3. Local artefacts (gitignored, on disk only)

| Path | Function |
| --- | --- |
| `checkpoints/` | Local downloaded weights (hosted publicly on Hugging Face; see [`../CANONICAL.md`](../CANONICAL.md) §2) |
| `data_cache/` | Local tokenized data shards and validation packs |
| `logs/` | Local runtime logs (`serve.out`, `serve.err`, `play_state.json`, `play_accounts.db`) and offline evaluation outputs |

## 4. Root files

Tracked files at the repository root:
`README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`, `run_task.py`, `play_v2.py`.
