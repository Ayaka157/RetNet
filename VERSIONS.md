# Versions

One canonical directory and version per part of the codebase. See [`CANONICAL.md`](CANONICAL.md) and [`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md).

## Component versions (2026-12-05)

| Part | Path | Version | Key files |
| --- | --- | --- | --- |
| HF modeling & training stack | `retnet_hf/` | hf v2 + v2-SWA | `modeling_retnet_v2.py`, `delta_kernel.py`, `objective_loss.py` (active); `modeling_retnet.py`, `train.py`, `plan.py`, `control.py`, `gla_kernel.py` (legacy v21) |
| Data, training & eval tooling | `scripts/` | tools v3 | `scripts/retnet_v2/` (active); legacy `repair/`, `longctx/`, `posttrain/`, `longctx8k/`, `longdialog/` |
| Serving / deployment | `serve/` | serve v4 | `v2_runtime.py`, `retnet_play_server.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`, `_play_supervisor.ps1` |
| Legacy v21 core runtime | `retnet/`, `play_v2.py` | runtime v2 | `model.py`, `tokenizer.py`, `chat.py`, `packing.py`, `data.py`, `flatdata.py` |
| Legacy v21 launcher & configs | `run_task.py`, `tasks/` | v2 | `run_task.py`, per-run JSONs in `tasks/` |
| Benchmark harness | `bench/` | bench v1 | `checkers.py`, `registry.py`, `runner.py`, `fastgen.py`, `analysis.py`, `data/bench_v3.jsonl` |
| Tests | `tests/` | v3 | Flat pytest suite (`462 passed, 2 skipped`) |
| Docs & reports | root `*.md`, `docs/`, `figures/` | docs v4 | Guides, bilingual PDF reports (`docs/papers/`), XeLaTeX sources |
| Local artefacts (gitignored) | `checkpoints/`, `data_cache/`, `logs/` | — | Weights, data packs, runtime logs |

## Model checkpoints

### SWA-RetNet-v2 (513,081,852 params, 24 layers, 32k BPE, 4k context)

| Version | Hugging Face repo | Role | Key numbers |
| --- | --- | --- | --- |
| `v2-wsd-2k` | *(intermediate checkpoint)* | 2k WSD plateau (18k steps, `4.72B` tok) | 2k val CE mean **2.7649** |
| **v2-base-4k** | `Ayaka157/SWA-RetNet-v2-0.5B-Base` | Clean 4k base (20.8k steps, `5.45B` tok) | 4k val CE mean **2.6035**; beyond-SWA EN **+0.0480**, ZH **+0.0332** |
| `v2-sft-v2` | *(intermediate SFT baseline)* | Two-stage bilingual SFT | `dialogue 1.9534`; local comparison **14/14** |
| **v2-tide (SFT v3)** | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` | Default served chat (5,600 steps, `132.9k` rows) | `weighted 1.6366`, **`dialogue 1.7677`**, `tide 1.7376`, `lm 2.6420`; 4k EN **+0.0565**, ZH **+0.0254**; 5-mode thinking |

### Legacy v21 scalar RetNet (504,179,896 params, 20 layers, 20k BPE)

| Version | Hugging Face repo | Role | Key numbers |
| --- | --- | --- | --- |
| `v21.0` | `Ayaka157/RetNet-0.5B-v21` | Pre-repair baseline | 5-file criterion `3.5027`; `32.9%` live params |
| `v21.1` | `Ayaka157/RetNet-0.5B-v21.1` | Repaired base | 5-file criterion `2.4885`; `100%` live params |
| `v21.1-chat` | `Ayaka157/RetNet-0.5B-v21.1-chat` | First chat export | chat-val `2.2573` |
| `v21.3-chat` | `Ayaka157/RetNet-0.5B-v21.3-chat` | Comparison slot in `serve/` | `0/18` cap-hit; local comparison `4/14` |
| `v21.2` | `Ayaka157/RetNet-0.5B-v21.2` | 16k research export | 16k LM `−0.69 nat`; needle@16k `0.0978 ≈ chance` |

All releases are grouped in the Hugging Face collection `Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f`.
