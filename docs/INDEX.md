# Documentation Index

The active model line is **SWA-RetNet-v2 (513M, 4k)** and its SFT v3 chat checkpoint **Tide / 汐** (`Ayaka157/SWA-RetNet-v2-0.5B-Tide`, `Ayaka157/SWA-RetNet-v2-0.5B-Base`). Earlier **v21** scalar RetNet releases (`v21.1`, `v21.3-chat`, `v21.2`) are kept for comparison and marked as legacy.

## Quick links

| Topic | Where to look |
| --- | --- |
| Overview and headline numbers | [`../README.md`](../README.md) · [`../README.zh-CN.md`](../README.zh-CN.md) · [`RESULTS.md`](RESULTS.md) |
| Technical reports (SWA-RetNet-v2 & Tide PDFs) | [`English PDF`](papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf) · [`中文 PDF`](papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf) |
| Model design and 2k -> 4k pretraining | [`RETNET_V2_DESIGN.md`](RETNET_V2_DESIGN.md) |
| Tide SFT v3 data, anti-echo fix, 5-mode thinking | [`TIDE_SFT_V3.md`](TIDE_SFT_V3.md) |
| Local web UI, dual-model switching, accounts, tunnel | [`DEPLOY.md`](DEPLOY.md) · [`../serve/README.md`](../serve/README.md) |
| Commands and daily operations | [`../RUNBOOK.md`](../RUNBOOK.md) · [`REPRODUCTION.md`](REPRODUCTION.md) |
| Legacy v21 16k failure analysis | [`ANALYSIS.md`](ANALYSIS.md) · [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md) · [`Legacy EN PDF`](papers/RetNet-Long-Context-Technical-Report-EN-US.pdf) · [`Legacy ZH PDF`](papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf) |
| Next steps | [`../ROADMAP.md`](../ROADMAP.md) |

## Reference docs in `docs/`

- [`RESULTS.md`](RESULTS.md) — measured numbers for SWA-RetNet-v2 / Tide and legacy v21 runs
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — model math, training stacks, data layouts, and serving path
- [`TRAINING.md`](TRAINING.md) — pretraining, SFT v3, legacy v21 guards, and run checklist
- [`DATA.md`](DATA.md) — 32k BPE pretrain/SFT v3 corpora and legacy 20k BPE packs
- [`EVAL.md`](EVAL.md) — 4k beyond-SWA gain, local comparison suite, pytest, and legacy criteria
- [`REPRODUCTION.md`](REPRODUCTION.md) — step-by-step commands and compute profile
- [`DEPLOY.md`](DEPLOY.md) — serving architecture, thinking guardrails, API, and tunnel setup
- [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) — folder ownership across the repo (paired with [`../CANONICAL.md`](../CANONICAL.md) and [`../VERSIONS.md`](../VERSIONS.md))
- [`VERSIONS.md`](VERSIONS.md) — short summary pointing to root [`../VERSIONS.md`](../VERSIONS.md)
- [`papers/README.md`](papers/README.md) — PDF index and XeLaTeX build instructions
