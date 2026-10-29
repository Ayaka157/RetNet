# RetNet-0.5B — from-scratch retentive network, repaired, extended, served

A retentive-network language model written **from scratch** in PyTorch — no `torch.nn.Transformer`,
no packaged RetNet block. The recurrence, the chunkwise scan, the tokenizer wrapper, the packing
format and the chat encoder are all in this repository. It follows
[Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)
(paper PDF: `docs/paper/2307.08621v4.pdf`).

Current status (2026-10-29): the 0.5B model has been **repaired** (all 504M parameters live again,
held-out criterion 2.4885 vs 3.5027), given a **chat export**, and extended to a **16k long-context
export**. The chat model is served locally and publicly. The long-context export improves long-range
language modelling but **does not** give functional retrieval at 16k — that negative is documented, not
hidden. A 2026-10-29 evidence analysis ([`docs/ANALYSIS.md`](docs/ANALYSIS.md)) explains why the chat and
16k abilities still fall short of their loss-based gates, with new local benchmarks.

**Technical report (2026-10-29, bilingual):**
[English PDF](docs/latex/en/RetNet-0.5B-Technical-Report.pdf) ·
[中文 PDF](docs/latex/zh/RetNet-0.5B-技术报告.pdf) — full training ledger, measurement protocol,
capability analysis and serving details; sources in [`docs/latex/reports/0p5b_v2/`](docs/latex/reports/0p5b_v2/).

**Published weights:** [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) ·
[v21.1-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1-chat) ·
[v21.2 long-context](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2) — model cards carry the
same caveats as this repository; the headline repo also holds the two report PDFs.

```
params      504,179,896     (20 layers, d_model 1408, 22 heads, ffn/value 2816)
vocab       20,000 BPE      (ByteLevel, shared by training and inference)
context     2,048 trained   (16,384 in the long-context export; serving uses 2048)
recurrence  multi-scale retention with learnable per-head decay γ, fp32-pinned
forms       parallel (prefill) / chunkwise (training) / recurrent (decode), one set of weights
```

## Results (current)

| Version | Artifact | What it is | Numbers |
| --- | --- | --- | --- |
| v21.0 | `checkpoints/retnet_500m_v21_export` | baseline after the v21 pretrain round | 5-file held-out criterion **3.5027** |
| **v21.1** | `checkpoints/retnet_500m_repair_heldout` | **headline repaired model** (C-end export) | criterion **2.4885** (−1.014 nats), **100 % live params** (504,179,896 non-zero), per-file 2.8187 / 1.6407 / 2.6485 / 2.2485 / 2.3742 |
| v21.1-chat | `checkpoints/retnet_500m_repair_chat` | chat product variant (+5k chat steps after C-end) | chat-val **2.2573**; post-chat held-out 2.5898 (+0.1013, labelled variant) |
| v21.2 | `checkpoints/longctx_16k` | long-context export (Tier 0, 13k steps @16k) | 2k criterion **2.5524**; 16k within-doc long-tail **2.5942** (vs 3.2841); needle@16k **0.0978 ≈ chance** |
| pilot | `archive/20261028_longctx_pull/models/needle_run` | retrieval pilot (1,500 steps) — **not a release** | official needle 0.1402 vs null arm 0.1343; `item_acc` 0 → no retrieval |

The repair target (T1 ≤ 2.85) was met; the long-context registered target (T2) was **partially** met:
long-range LM improved by −0.69 nat at 16k while the needle gate failed. The 2026-10-29 analysis shows
why: the −0.69 is a uniform domain shift (Wikisource/Gutenberg), and the 16k run **optimised the
calibrated decay away** — the export has γ_max 0.99958 (half-life 1.65k tokens) and no head with a 16k
memory path, so retrieval stays at chance. The chat gate was likewise met on an in-domain loss that does
not measure default chat behaviour. Read [`docs/ANALYSIS.md`](docs/ANALYSIS.md) for the evidence, the
local behavioural/needle benchmarks, and what would actually fix each; [`docs/RESULTS.md`](docs/RESULTS.md)
keeps the gate tables.

## How the model is trained — AutoDL instances are the training platform

Training does **not** run on the local machine. The canonical training workflow is:

1. **Build tokens/data locally or on CPU** — the data builders in `scripts/` are CPU-only and free
   (`build_flat_corpus.py`, `build_chat_mix_v13.py`, `scripts/repair/plan_build_data.py`,
   `scripts/longctx/build_longctx_data.py`, …), then stage the packs to the rented instance.
2. **Rent an AutoDL GPU instance** — 2 × RTX PRO 6000 96 GB at ¥13.97/h for the mainline runs; 1 × 3090
   at ¥1.48/h for small probes; a no-GPU instance at ¥0.10/h for uploads/transfers (0.5 CPU core — never
   tokenise or train there).
3. **Launch training** — `run_task.py --config tasks/<run>.json` drives `retnet_hf/` with the stage plan
   in `tasks/plan_*.json`; DDP over the two cards, bf16, chunkwise.
4. **Evaluate and pull the results** — gate evaluations with `scripts/repair/plan_eval.py` /
   `scripts/longctx/longctx_eval.py`; pull the exported checkpoints and the small log/summary set, then
   stop the instance (the ¥10 reserve stays untouched).
5. **Serve locally** — the local RTX 3070 only runs the chat service (`serve/`, 127.0.0.1:8077 + the
   public tunnel), tests and data/eval work. It is **dev + inference**, not a training box.
   The play page defaults to the measured **"简洁：直接回答" system prompt** (without it the model rambles
   into unclosed `<think>` blocks; see [`docs/ANALYSIS.md`](docs/ANALYSIS.md) §3.4). Re-check behaviour
   with `python scripts/chat_behaviour_suite.py` and decay with `python scripts/check_export_gamma.py`
   (both documented in [`RUNBOOK.md`](RUNBOOK.md) §4b).

Earlier training setups — the local-training era, the Kaggle TPU runs, the 2026-08 early generations,
the `research/` and `legacy/` trees, the old root `train.py`/`play.py`, `hf_cache/`, and the audited
2026-10-24 snapshots — are archived history, not active parts of the workflow.

## Quickstart

Environment: Python 3.12, one CUDA GPU for training/eval, CPU is enough for data builds and tests.
`requirements.txt` lists the direct dependencies (`torch`, `transformers` via `retnet_hf`, `datasets`,
`tokenizers`, `numpy`).

```powershell
# this checkout's default interpreter
C:\Tools\Miniconda3\envs\AI\python.exe -m pip install -r requirements.txt

# tests (run WITHOUT RETNET_FAST_CHUNKWISE exported; see docs/EVAL.md)
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q

# training launcher: one JSON config per run
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json --status
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json --dry

# held-out criterion (5 files, 4,454,400 tokens) + context metrics
C:\Tools\Miniconda3\envs\AI\python.exe scripts/repair/plan_eval.py `
    --model checkpoints/retnet_500m_repair_heldout --tag heldout --by-position --ctx-ablation

# chat validation
C:\Tools\Miniconda3\envs\AI\python.exe scripts/longctx/chat_val.py `
    --model checkpoints/retnet_500m_repair_chat --tag chat

# long-context gate suite (2k criterion, by-position, needle)
C:\Tools\Miniconda3\envs\AI\python.exe scripts/longctx/longctx_eval.py `
    --model checkpoints/longctx_16k --tag g4 --all

# serve the chat model (local 127.0.0.1:8077/play/; tunnel handled by the script)
.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

Public deployment: <https://retnet.ayaka157.icu/play/> · local: <http://127.0.0.1:8077/play/> ·
live health JSON at `/play/api/health`.

## Functional parts — what is where

The repository is one project in ten functional parts; each part has exactly one version
([`VERSIONS.md`](VERSIONS.md), [`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md)).

| # | Part | Path | Version |
| --- | --- | --- | --- |
| 1 | Core runtime: tokenizer, chat encoding, packing, data, model math | `retnet/` | runtime v2 |
| 2 | HF training stack: modeling, plan runner, callbacks | `retnet_hf/` | hf v2 |
| 3 | Training launcher + run configs | `run_task.py` + `tasks/` | v2 |
| 4 | Data + evaluation tooling | `scripts/` (+ `repair/`, `longctx/`) | tools v2 |
| 5 | Serving / deployment | `serve/` | serve v2 |
| 6 | Benchmark harness | `bench/` | bench v1 |
| 7 | Verification | `tests/` | v2 |
| 8 | Documentation + figures | root md + `docs/` + `figures/` | docs v2 |
| 9 | Artefacts (models, data, logs — gitignored/on-disk) | `checkpoints/`, `data_cache/`, `logs/` | live artefacts |
| 10 | History (immutable evidence) | `archive/` | archived |
| — | Chat prompt encoder used by serve | `play_v2.py` | v2 |

Root files: `README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`,
`VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`, `run_task.py`,
`play_v2.py`.

## Where things start

| Need | Go to |
| --- | --- |
| All current documentation, one page | [`docs/INDEX.md`](docs/INDEX.md) |
| Model architecture, training stack, data formats | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Every directory and what owns it | [`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md) |
| Which version is canonical | [`VERSIONS.md`](VERSIONS.md) · [`CANONICAL.md`](CANONICAL.md) |
| Consolidated results, honest negatives | [`docs/RESULTS.md`](docs/RESULTS.md) |
| Why chat and 16k ability fell short; local evidence + benchmarks | [`docs/ANALYSIS.md`](docs/ANALYSIS.md) |
| Train / eval / serve commands | [`RUNBOOK.md`](RUNBOOK.md) · [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) |
| Training stages and gates | [`docs/TRAINING.md`](docs/TRAINING.md) |
| Evaluation criteria and protocols | [`docs/EVAL.md`](docs/EVAL.md) |
| Data packs and their shapes | [`docs/DATA.md`](docs/DATA.md) |
| Serving and the public tunnel | [`docs/DEPLOY.md`](docs/DEPLOY.md) |
| What is done / next / explicitly not planned | [`ROADMAP.md`](ROADMAP.md) |
| Feature → directory matrix | [`FEATURES.md`](FEATURES.md) |

## Hardware and cost

Measured prices of the instances this project used (AutoDL, CNY/hour). Training is not currently
running; the local 3070 only serves the chat model.

| GPU | Price | Availability |
| --- | --- | --- |
| 2 × RTX PRO 6000 Blackwell 96 GB | ¥13.97 /h | rented per run; the repair + long-context runs used this |
| 1 × RTX PRO 6000 96 GB | ¥6.98 /h | not rented |
| 1 × RTX 3090 24 GB | ¥1.48 /h | not rented |
| RTX 3070 8 GB (local) | free | this machine; serves the play UI, runs tests |
| RTX 4090 Laptop (local) | free | available for local training via SSH |
| CPU-only instance (no GPU) | ¥0.10 /h | used for file transfer / staging |

Cost of the 2026-10-27/28 session: balance ¥144.50, repair consumed ≈ ¥70 (81k steps), long-context
phase ≈ ¥59 (13k steps @16k), retrieval pilot + serving checks after that; the machine was stopped on
2026-10-28 04:20 and the reserve (~¥10) was kept. See [`docs/RESULTS.md`](docs/RESULTS.md) §budget.

## Archived evidence

History is kept, not deleted; it lives under `archive/` and `docs/archive/`, and it is evidence only —
no historical directory is a runtime path.

- [`archive/20261028_reorg/`](archive/20261028_reorg/) — this reorganisation: audited snapshots
  (`snapshots/`), old root/dir trees, legacy code/scripts/checkpoints/data/logs, index and reports.
- [`archive/20261028_recover/`](archive/20261028_recover/) — rescue of three old AutoDL machines
  (models, complete log sets, dataset `RECIPES.md` rebuild instructions).
- [`archive/20261028_longctx_pull/`](archive/20261028_longctx_pull/) — pulled long-context artefacts
  and model copies (the canonical copies live in `checkpoints/`).
- [`docs/archive/`](docs/archive/) — old notes (`notes-2026-10/`), the 2026-10 plan set
  (`plans-2026-10/`), report sources (`report-src-2026-10/`) and the 2026-10-24 restored notes.

## License

MIT — see [LICENSE](LICENSE).
