# CANONICAL — authoritative paths in this workspace

The working tree at the repository root on `main` is the mainline.

## 1. Canonical code & doc paths

| Part | Canonical path | Role |
| --- | --- | --- |
| SWA-RetNet-v2 model | `retnet_hf/modeling_retnet_v2.py` | 513M hybrid model (19 gated Delta-Retention + 5 local SWA layers) |
| SWA-RetNet-v2 pipeline | `scripts/retnet_v2/` | tokenizer/corpus build, 2k/4k pretrain, SFT v3 Tide build & DDP trainer, 4k evals |
| Local play service | `serve/` | dual-model FastAPI + SSE server (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`) |
| Legacy v21 stack | `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/`, `play_v2.py` | legacy 504M scalar RetNet runtime, training stack, and serving fallback |
| Benchmarks & tests | `bench/`, `tests/` | evaluation harness and pytest suite |
| Docs & figures | root `*.md`, `docs/`, `figures/` | current documentation and technical reports |

## 2. Released checkpoints (weights are gitignored / hosted on Hugging Face)

| Checkpoint | Hugging Face repo | Role |
| --- | --- | --- |
| **SWA-RetNet-v2-0.5B-Tide** | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` | **Currently served default** (`v2` slot on `127.0.0.1:8077/play/`) |
| **SWA-RetNet-v2-0.5B-Base** | `Ayaka157/SWA-RetNet-v2-0.5B-Base` | Clean 4k pre-SFT base (`5.45B` tokens, 4k val CE `2.6035`) |
| `v21.3-chat` (legacy) | `Ayaka157/RetNet-0.5B-v21.3-chat` | Comparison slot (`v21`) in `serve/` |

## 3. Root file set

Plain files kept at the repository root:
`README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`,
`VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`,
`run_task.py`, `play_v2.py`.
