# Python Environment

Use `C:\Tools\Miniconda3\envs\AI\python.exe` as default (local, Windows).
Remote instances use `/root/miniconda3/bin/python` (prefix `export PATH=/root/miniconda3/bin:$PATH`).

# Document

English as default, Chinese when necessary.
Write only the current facts, no old records; when a legacy number must appear, label it legacy.
Start from [`docs/INDEX.md`](docs/INDEX.md). Authority: [`CANONICAL.md`](CANONICAL.md).
Versions: [`VERSIONS.md`](VERSIONS.md). Operations: [`RUNBOOK.md`](RUNBOOK.md).

# The Project

From-scratch RetNet-family language models:
- **Current mainline:** **SWA-RetNet-v2** (513,081,852 params, 19 Multi-Scale Gated Delta-Retention + 5 Local SWA `W=512` layers, 32k bilingual vocab, 4k context, O(1) inference memory) and its SFT v3 chat checkpoint **Tide (汐)**.
- **Legacy baseline:** **v21** scalar RetNet (504,179,896 params, 20 layers, 20k vocab, `v21.3-chat`), retained for side-by-side comparison.

Current docs and results live in `docs/`; do not use archived snapshots under `archive/` or `docs/archive/` as a source of truth.

# Repository Rules

- **One mainline:** the working tree at the repo root on `main` is authoritative. Archived snapshots,
  moved trees and the whole `archive/` directory are read-only evidence.
- **One version per part.** Every functional part maps to one canonical directory
  (`retnet/`, `retnet_hf/`, `run_task.py` + `tasks/`, `scripts/`, `serve/`, `bench/`, `tests/`,
  documented in `VERSIONS.md`). Superseded material moves to `archive/`; nothing canonical is renamed.
- Do not run destructive git commands (`checkout`, `reset --hard`, `clean`, commit) or stop the play
  service on `127.0.0.1:8077` unless that is the explicit task.
- Training env rules: for legacy v21 runs, use `RETNET_FAST_CHUNKWISE=1` and **never export `RETNET_FUSED_CE`**
  (wrong backward in torch 2.8 — the code interlock additionally requires `RETNET_ALLOW_FUSED_CE=1`).
  Tests run without either flag.

# Hardware setups and costs

RTX Pro6000*2 - 16.72 CNY/h (2026-11 provider price)
> access via ssh to the remote.

RTX Pro6000*1 - 6.98 CNY/h
> Not rented

RTX 3090*1 - 1.48 CNY/h
> Not rented

RTX 3070 - Local/free
> When this machine is on, it's available (serves the chat UI).

RTX 4090(Laptop) - Local/free
> access via ssh to local the device. You should apply to me for the laptop.

No-GPU Start-up - 0.1 CNY/h
> start the remote machine with no GPU, which is useful when upload/download large files.
> Caveat: the no-GPU quota is 0.5 CPU core — never run tokenisation/tests there.
