# Canonical Paths

The working tree at the repository root on `main` is the single source of truth.

## Code and docs

| Area | Path | Role |
| --- | --- | --- |
| SWA-RetNet-v2 model | `retnet_hf/modeling_retnet_v2.py`, `delta_kernel.py` | 513M hybrid model (19 gated Delta-Retention + 5 local SWA layers) |
| SWA-RetNet-v2 pipeline | `scripts/retnet_v2/` | 32k tokenizer/corpus builders, 2k/4k DDP pretraining, Tide SFT v3, local evals |
| Local play service | `serve/` | Dual-model FastAPI + SSE server (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, `play_store.py`, `start_play.ps1`) |
| Legacy v21 stack | `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/`, `play_v2.py` | Legacy 504M scalar RetNet runtime, trainer, and comparison slot |
| Benchmarks & tests | `bench/`, `tests/` | Frozen benchmark harness and pytest suite |
| Docs & reports | root `*.md`, `docs/`, `figures/` | Guides and bilingual technical reports (`docs/papers/`) |

## Released checkpoints (hosted on Hugging Face)

| Release | Hugging Face repo | Role |
| --- | --- | --- |
| **SWA-RetNet-v2-0.5B-Tide** | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` | Default served chat model (`v2` slot on `127.0.0.1:8077/play/`) |
| **SWA-RetNet-v2-0.5B-Base** | `Ayaka157/SWA-RetNet-v2-0.5B-Base` | Clean 4k pre-SFT base (`5.45B` tokens, 4k val CE `2.6035`) |
| `v21.3-chat` (legacy) | `Ayaka157/RetNet-0.5B-v21.3-chat` | Legacy comparison slot (`v21`) in `serve/` |

## Tracked root files

`README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`, `run_task.py`, `play_v2.py`.
