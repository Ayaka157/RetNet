# Python Environment

Use `C:\Tools\Miniconda3\envs\AI\python.exe` as default (local, Windows).
Remote instances use `/root/miniconda3/bin/python` (prefix `export PATH=/root/miniconda3/bin:$PATH`).

# Document

English as default, Chinese when necessary.
Write only the current facts, no old records; when a legacy number must appear, label it legacy.
Start from [`docs/INDEX.md`](docs/INDEX.md). Authority: [`CANONICAL.md`](CANONICAL.md).
Versions: [`VERSIONS.md`](VERSIONS.md). Operations: [`RUNBOOK.md`](RUNBOOK.md).

# The Project

A from-scratch RetNet language model (0.5B, 504,179,896 params), repaired, extended to 16k context, and
served as a chat demo. Current docs and results live in `docs/`; do not use the archived 2026-10-24
snapshots as a source of truth.

# Repository Rules

- **One mainline:** the working tree at the repo root on `main` is authoritative. Archived snapshots,
  moved trees and the whole `archive/` directory are read-only evidence.
- **One version per part.** Every functional part maps to exactly one canonical directory
  (`retnet/`, `retnet_hf/`, `run_task.py` + `tasks/`, `scripts/`, `serve/`, `bench/`, `tests/`,
  documented in `VERSIONS.md`). Superseded material moves to `archive/`; nothing canonical is renamed.
- Do not run destructive git commands (`checkout`, `reset --hard`, `clean`, commit) or stop the play
  service on `127.0.0.1:8077` unless that is the explicit task.
- Training env rules: `RETNET_FAST_CHUNKWISE=1` for training; **never export `RETNET_FUSED_CE`**
  (wrong backward in torch 2.8 — the code interlock additionally requires `RETNET_ALLOW_FUSED_CE=1`).
  Tests run without either flag.

# Hardware setups and costs

RTX Pro6000*2 - 13.97 CNY/h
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
