# Directory Map

Where everything lives on `main`. See [`../CANONICAL.md`](../CANONICAL.md) for released model links and [`../VERSIONS.md`](../VERSIONS.md) for component versions.

| Area | Path | Version | Role |
| --- | --- | --- | --- |
| Model & training stack | `retnet_hf/` | hf v2 + v2-SWA | SWA-RetNet-v2 (`513M`) + legacy v21 (`504M`) HF wrapper & trainer |
| Training & eval scripts | `scripts/` | tools v3 | `scripts/retnet_v2/` (active) plus legacy `repair/`, `longctx/`, `posttrain/` |
| Local web UI & server | `serve/` | serve v4 | Dual-model FastAPI + SSE server (`127.0.0.1:8077/play/`), accounts, titles |
| Legacy v21 runtime | `retnet/`, `play_v2.py` | runtime v2 | Handwritten scalar RetNet math, 20k BPE, shared v21 chat encoder |
| Legacy v21 configs | `run_task.py`, `tasks/` | v2 | Task launcher and JSON run/plan configs for v21 runs |
| Benchmark harness | `bench/` | bench v1 | Frozen 1,020-item bank and 44-predicate grading DSL (legacy scoring basis) |
| Tests | `tests/` | v3 | Flat pytest suite (`462 passed, 2 skipped`) |
| Docs, papers, figures | root `*.md`, `docs/`, `figures/` | docs v4 | Guides, bilingual technical report PDFs (`docs/papers/`), LaTeX sources |
| Local artefacts (gitignored) | `checkpoints/`, `data_cache/`, `logs/` | — | Local weights, data packs, runtime logs, SQLite DB |

## Code layout

### `retnet_hf/`
- `modeling_retnet_v2.py` — 513M `RetNetV2ForCausalLM` (19 gated Delta-Retention + 5 local SWA `W=512`, FLA/FlexAttention/Liger + pure-PyTorch fallback)
- `delta_kernel.py` — pure-PyTorch chunkwise WY and recurrent Delta-Retention kernels + L2-norm
- `objective_loss.py` — weighted multi-objective cross-entropy helpers
- `modeling_retnet.py`, `train.py`, `plan.py`, `control.py`, `data.py`, `retention_fast.py`, `fused_ce.py`, `gla_kernel.py`, `gla_train_patch.py` — legacy v21 model and Trainer stack

### `scripts/`
- `scripts/retnet_v2/` — active pipeline: `ablation_gate0.py`, `build_pretrain_data.py`, `train_v2.py`, `build_sft_v3.py`, `train_sft_v3.py`, `eval_context_v2.py`, `eval_full_comparison.py` (plus SFT v2 baseline scripts)
- `scripts/repair/`, `scripts/longctx/`, `scripts/posttrain/`, `scripts/longctx8k/`, `scripts/longdialog/` — legacy v21 pipelines
- Flat utilities: `bench_v3.py`, `compile_bench.py`, `bench_report.py`, `chat_behaviour_suite.py`, `check_export_gamma.py`, `prepare_pretrain_v2.py`, `build_chat_mix_v13.py`, `export_figures.py`

### `serve/`
- `v2_runtime.py` — SWA-RetNet-v2 Tide 4k runtime, O(1) recurrent decode, 5-mode thinking guardrails, 64-turn token budget, anti-copy check, title generator
- `retnet_play_server.py` — dual-model FastAPI + SSE server, FIFO worker thread, auth and conversation endpoints
- `index.html` — standalone browser UI (reloaded on each request)
- `play_store.py`, `play_titles.py` — SQLite account/history store and legacy v21 title generator
- `start_play.ps1`, `_play_supervisor.ps1` — Windows launcher and process watchdog

### `retnet/`, `tasks/`, `bench/`, `tests/`
- `retnet/`: legacy v21 `model.py`, `tokenizer.py` (20k BPE), `chat.py`, `packing.py`, `data.py`, `flatdata.py`.
- `tasks/`: flat JSON configs for legacy v21 runs (`run_task.py`). SWA-RetNet-v2 launches `scripts/retnet_v2/` directly.
- `bench/`: frozen 1,020-item harness (`CONTRACT.md`, `checkers.py`, `runner.py`, `fastgen.py`, `data/bench_v3.jsonl`).
- `tests/`: flat pytest suite covering SWA-RetNet-v2, SFT v3 Tide, dual-model serving, accounts/titles, and legacy v21 regressions.

## Docs, reports, and root files

- Root markdown files: `README.md`, `README.zh-CN.md`, `CANONICAL.md`, `VERSIONS.md`, `RUNBOOK.md`, `ROADMAP.md`, `FEATURES.md`, `AGENTS.md`.
- `docs/`: markdown guides (`INDEX.md` lists them all), `docs/papers/` (published EN/ZH technical report PDFs), and `docs/latex/` (XeLaTeX sources and figure scripts).
- `figures/`: legacy v21/v15b figures and historical UI screenshots.
- Other tracked root files: `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`, `run_task.py`, `play_v2.py`.
