# CANONICAL — authoritative paths in this workspace

The working tree at the repository root on `main` is the mainline. Everything under `archive/` and `docs/archive/` is read-only historical evidence.

## 1. Canonical code & doc paths

| Part | Canonical path | Role |
| --- | --- | --- |
| SWA-RetNet-v2 model | `retnet_hf/modeling_retnet_v2.py` | 513M hybrid model (19 gated Delta-Retention + 5 local SWA layers) |
| SWA-RetNet-v2 pipeline | `scripts/retnet_v2/` | tokenizer/corpus build, 2k/4k pretrain, SFT v3 Tide build & DDP trainer, 4k evals |
| Local play service | `serve/` | dual-model FastAPI + SSE server (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`) |
| Legacy v21 stack | `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/`, `play_v2.py` | legacy 504M scalar RetNet runtime, plan runner, and serving fallback |
| Benchmarks & tests | `bench/`, `tests/` | evaluation harness and pytest suite |
| Docs & figures | root `*.md`, `docs/`, `figures/` | current documentation; archived plans under `docs/archive/` |

## 2. Canonical models (on disk, gitignored)

| Checkpoint | Path | Role |
| --- | --- | --- |
| **SWA-RetNet-v2-0.5B-Tide** | `D:\RetNet-backups\retnet_v2\milestone_sft_v3_tide` | **Currently served default** (`v2` slot on `127.0.0.1:8077/play/`) |
| **SWA-RetNet-v2-0.5B-Base** | `D:\RetNet-backups\retnet_v2\milestone_base_4k` | Clean 4k pre-SFT base (includes FP32 AdamW/RNG state) |
| `milestone_wsd_stable_2k` | `D:\RetNet-backups\retnet_v2\milestone_wsd_stable_2k` | 2k WSD stable pretrain resume checkpoint |
| `milestone_sft_4k/stage2_final` | `D:\RetNet-backups\retnet_v2\milestone_sft_4k\stage2_final` | Previous SFT v2 baseline |
| `v21.3-chat` (legacy) | `checkpoints/posttrain/chat_main_v211_replay` | Comparison slot (`v21`) in `serve/` |

Exact SHA256 hashes and resume commands for all v2 milestones live in `D:\RetNet-backups\retnet_v2\RESUME_MANIFEST.json`.

## 3. Root file set

Plain files kept at the repository root:
`README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`,
`VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`,
`run_task.py`, `play_v2.py`.
