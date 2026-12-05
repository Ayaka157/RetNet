# FEATURES — capability → directory & version matrix

What this repository implements, which canonical directory owns each capability, and where the measured evidence lives.
For numbers see [`docs/RESULTS.md`](docs/RESULTS.md); for versions [`VERSIONS.md`](VERSIONS.md); for authoritative paths [`CANONICAL.md`](CANONICAL.md).

## 1. Current mainline — SWA-RetNet-v2 (513M) & Tide (SFT v3)

| Feature | Canonical directory / version | State | Evidence / entry point |
| --- | --- | --- | --- |
| **Hybrid linear-recurrent model (SWA-RetNet-v2)** — 513,081,852 params, 19 Multi-Scale Gated Delta-Retention + 5 Local SWA GQA (`W=512`), depthwise conv `k=4`, SwiGLU, 32k tied bilingual BPE, strict O(1) decode state (14.79 MiB constant cache) | `retnet_hf/` (`modeling_retnet_v2.py`, `delta_kernel.py`) | live | [`docs/RETNET_V2_DESIGN.md`](docs/RETNET_V2_DESIGN.md); `tests/test_retnet_v2.py` |
| **From-scratch 2k→4k WSD pretraining** — 32k bilingual tokenizer & sharded data builder (`7.58B` clean EN/ZH/Math pool), DDP BF16 + FP32 master AdamW, deterministic dataloader seeding, FLA/FlexAttention/Liger acceleration | `scripts/retnet_v2/` (`build_pretrain_data.py`, `train_v2.py`) | live | `Ayaka157/SWA-RetNet-v2-0.5B-Base` (`5.45B` tok, 4k val CE `2.6035`); [`docs/TRAINING.md`](docs/TRAINING.md) |
| **Tide SFT v3 & 5-mode `<|think|>`** — `132,919` clean bilingual conversations (`97.10M` sup. tok), strict `code=2` filler masking (`30.80M` masked), `16,370` balanced CoT rows on reserved tokens `8/9`, 5,000 short-turn predicate-switch rows, multi-objective DDP trainer | `scripts/retnet_v2/` (`build_sft_v3.py`, `train_sft_v3.py`) | live | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` (val `dialogue 1.7677`, `lm 2.6420`, 6/6 anti-echo); [`docs/TIDE_SFT_V3.md`](docs/TIDE_SFT_V3.md); `tests/test_sft_v3_tide.py` |
| **Dual-model local/tunnel play service** — FastAPI + SSE, single-worker FIFO, live hot-switch between `v2` Tide (4k, 5-mode thinking guardrails, `max_new_tokens ≤ 2048`, 64-turn token-budget history) and legacy `v21.3-chat` (2k), Markdown + KaTeX UI, cancellable streaming, SQLite accounts, auto-titles, JSON/TXT export & import | `serve/` serve v4 (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`, `_play_supervisor.ps1`) | live (`127.0.0.1:8077/play/`) | [`docs/DEPLOY.md`](docs/DEPLOY.md); `tests/test_serve_dual_model.py`, `tests/test_play_accounts.py`, `tests/test_play_titles.py` |
| **SWA-RetNet-v2 evaluation tooling** — 4-layer architecture ablation, 4k beyond-SWA two-arm `Δ_marginal` context probe, 14-item multi-turn update/chat comparison, and O(1) memory/throughput scaling benchmark | `scripts/retnet_v2/` (`ablation_gate0.py`, `eval_context_v2.py`, `eval_full_comparison.py`) | live | [`docs/EVAL.md`](docs/EVAL.md); [`docs/RESULTS.md`](docs/RESULTS.md) §0 |
| **Verification suite (`pytest`)** — equivalence, Delta-Retention kernel, SFT v3 dataset & masking invariants, dual-model serve + thinking guardrails, accounts/titles, and legacy v21 stack guards | `tests/` v3 | live (`462 passed, 2 skipped`) | [`tests/README.md`](tests/README.md); [`docs/EVAL.md`](docs/EVAL.md) §2 |
| **Bilingual technical reports & documentation** — XeLaTeX-built EN-US & ZH-CN PDFs with vector figures from measured logs, plus unified repository docs | root `*.md`, `docs/`, `docs/papers/`, `docs/latex/`, `figures/` | live (docs v4) | [`docs/INDEX.md`](docs/INDEX.md); [`docs/papers/README.md`](docs/papers/README.md) |

## 2. Legacy baseline — v21 scalar RetNet (504M, retained for comparison)

| Feature | Canonical directory / version | State | Evidence / entry point |
| --- | --- | --- | --- |
| **Scalar RetNet core & HF stack (v21)** — 504,179,896 params, 20 layers, 20k BPE, parallel/chunkwise/recurrent forms, hot-loadable stage plan, `SlabAudit`, `GammaGuard`, fused-CE interlock | `retnet/` runtime v2; `retnet_hf/` (`modeling_retnet.py`, `train.py`, `plan.py`, `control.py`); `run_task.py` + `tasks/` | legacy (maintained for comparison) | `Ayaka157/RetNet-0.5B-v21.1`, `v21.3-chat`, `v21.2`; [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §4 |
| **Repair & 16k long-context analysis pipelines** — function-preserving weight revival, 5-file criterion evaluator, 16k within-doc packs, γ calibration, null-arm needle probes, chat behaviour regression | `scripts/repair/`, `scripts/longctx/`, `scripts/chat_behaviour_suite.py`, `scripts/check_export_gamma.py` | legacy (documented findings) | [`docs/RESULTS.md`](docs/RESULTS.md) §1–5; [`docs/ANALYSIS.md`](docs/ANALYSIS.md) |
| **Frozen benchmark harness (`bench/`)** — 1,020-item bank, 44-predicate grading DSL, bit-exact decoder, paired McNemar diagnostics | `bench/` bench v1; `scripts/bench_v3.py`, `compile_bench.py`, `bench_report.py` | live (legacy scoring basis) | [`bench/CONTRACT.md`](bench/CONTRACT.md); [`docs/EVAL.md`](docs/EVAL.md) §3 |

## 3. Honest scope boundaries

- **0.5B scale limits:** Pretrained on `5.45B` unique bilingual tokens; complex multi-step arithmetic, deep technical derivations, and broad niche factual recall remain error-prone without external tools.
- **Exact-digit retrieval beyond `W=512`:** Synthetic exact-digit needle extraction beyond the local SWA window remains low on raw completion templates, whereas semantic multi-turn fact updates and role corrections work across `1k–2.5k` tokens (`Δ_marginal = +0.0565 nat` at 4k on EN).
- **Single-worker local demo service:** `serve/` intentionally processes one generation at a time on a single 8 GB GPU; accounts persist conversation history and titles, without multi-tenant compute isolation or admin controls.
- **Future stages not yet run:** Preference optimization (DPO/SimPO), 8k/16k extension from `SWA-RetNet-v2-0.5B-Base`, and larger-scale continual pretraining are listed as possible next steps in [`ROADMAP.md`](ROADMAP.md).
