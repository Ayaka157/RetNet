# Python Environment

Default local environment: Python 3.12 with PyTorch + CUDA for inference/training (CPU is sufficient for unit tests and dataset builders).

# Documentation Rules

- Write in English by default; add Chinese where helpful.
- Record current measured facts; clearly label legacy baseline figures as legacy.
- Entry points: [`docs/INDEX.md`](docs/INDEX.md), [`CANONICAL.md`](CANONICAL.md), [`VERSIONS.md`](VERSIONS.md), [`RUNBOOK.md`](RUNBOOK.md).

# Project Overview

From-scratch RetNet-family language models:
- **Current mainline:** **SWA-RetNet-v2** (513,081,852 params, 19 Multi-Scale Gated Delta-Retention + 5 Local SWA `W=512` layers, 32k bilingual vocab, 4k context, O(1) inference memory) and its SFT v3 chat checkpoint **Tide (汐)**.
- **Legacy baseline:** **v21** scalar RetNet (504,179,896 params, 20 layers, 20k vocab, `v21.3-chat`), retained for side-by-side comparison.

# Repository Rules

- **One mainline:** the working tree at the repo root on `main` is authoritative.
- **One version per part:** every functional part maps to one canonical directory (`retnet/`, `retnet_hf/`, `run_task.py` + `tasks/`, `scripts/`, `serve/`, `bench/`, `tests/`, documented in `VERSIONS.md`).
- Do not run destructive git commands (`checkout`, `reset --hard`, `clean`, commit) or stop the local play service on `127.0.0.1:8077` unless explicitly requested.
- Legacy v21 training env rule: use `RETNET_FAST_CHUNKWISE=1` and **never export `RETNET_FUSED_CE`** (wrong backward in PyTorch 2.8; the code interlock additionally requires `RETNET_ALLOW_FUSED_CE=1`). Run `pytest` without either flag.
