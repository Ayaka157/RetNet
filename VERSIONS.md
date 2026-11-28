# VERSIONS — one version per functional part

Every functional part of this project has one canonical path on `main`. Superseded work moves to `archive/` or `docs/archive/`. See [`CANONICAL.md`](CANONICAL.md) and [`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md).

## 1. Part versions (as of 2026-11-29)

| # | Part | Canonical path | Version | Owner files |
| --- | --- | --- | --- | --- |
| 1 | Core runtime (legacy v21 math/tokenizer) | `retnet/` | runtime v2 | `model.py`, `tokenizer.py`, `chat.py`, `packing.py`, `data.py`, `flatdata.py` |
| 2 | HF modeling & training stack | `retnet_hf/` | hf v2 + v2-SWA | `modeling_retnet_v2.py` (current 513M SWA-RetNet-v2), `modeling_retnet.py` (legacy v21), `train.py`, `plan.py`, `control.py`, `objective_loss.py`, `delta_kernel.py`, `gla_kernel.py` |
| 3 | Training launcher + run configs (v21) | `run_task.py` + `tasks/` | v2 | `run_task.py`; per-run JSONs under `tasks/` |
| 4 | Data, training & evaluation tooling | `scripts/` | tools v3 | `scripts/retnet_v2/` (current v2 pretrain/SFT v3/eval), plus legacy `repair/`, `longctx/`, `posttrain/`, `longctx8k/`, `longdialog/` |
| 5 | Serving / deployment | `serve/` | serve v4 | `retnet_play_server.py`, `v2_runtime.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`, `_play_supervisor.ps1` |
| 6 | Benchmark harness | `bench/` | bench v1 | `checkers.py`, `registry.py`, `runner.py`, `fastgen.py`, `analysis.py`, `data/bench_v3.jsonl` |
| 7 | Verification | `tests/` | v3 | pytest suite covering SWA-RetNet-v2, SFT v3 builder/trainer, dual-model serve + thinking guards, accounts/titles, and legacy v21 |
| 8 | Documentation + figures | root `*.md` + `docs/` + `figures/` | docs v3 | current docs; superseded plans live in `docs/archive/` |
| 9 | Artefacts (gitignored, on-disk) | `checkpoints/`, `data_cache/`, `logs/`, `D:\RetNet-backups\retnet_v2\` | live artefacts | weights, data shards, local logs |
| 10 | History | `archive/` | immutable | read-only evidence |
| — | Legacy chat prompt encoder | `play_v2.py` | v2 | used by `serve/` for the legacy `v21` slot |

## 2. Model versions

### Current mainline — SWA-RetNet-v2 (513,081,852 params, 24 layers, 32k BPE, 4k context)

| Version | Local path (`D:\RetNet-backups\retnet_v2\`) | Hugging Face repo | Role | Key numbers |
| --- | --- | --- | --- | --- |
| **v2-wsd-2k** | `milestone_wsd_stable_2k` | *(local backup, with FP32 AdamW)* | 2k WSD stable checkpoint (18k steps, 4.72B tok) | 2k val CE mean **2.7649** |
| **v2-base-4k** | `milestone_base_4k` | `Ayaka157/SWA-RetNet-v2-0.5B-Base` | Clean 4k pre-SFT base (20.8k steps, 5.45B tok) | 4k val CE mean **2.6035**; beyond-SWA `Δ_marginal` EN **+0.0480**, ZH **+0.0332** |
| **v2-sft-v2** | `milestone_sft_4k/stage2_final` | *(local archive)* | Two-stage bilingual SFT baseline | SFT val `dialogue 1.9534`; local comparison **14/14** |
| **v2-tide (SFT v3)** | `milestone_sft_v3_tide` | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` | **Currently served default** (5,600 steps, 132.9k rows) | SFT v3 val `weighted 1.6366`, **`dialogue 1.7677`**, `tide 1.7376`, `lm 2.6420`; 4k `Δ_marginal` EN **+0.0565**, ZH **+0.0254**; 5-mode `<|think|>` |

### Legacy line — v21 scalar RetNet (504,179,896 params, 20 layers, 20k BPE)

| Version | Canonical local path | Hugging Face repo | Role | Key numbers |
| --- | --- | --- | --- | --- |
| v21.0 (legacy) | `checkpoints/retnet_500m_v21_export` | `Ayaka157/RetNet-0.5B-v21` | Pre-repair baseline | 5-file criterion 3.5027; 32.9% live params |
| v21.1 (legacy) | `checkpoints/retnet_500m_repair_heldout` | `Ayaka157/RetNet-0.5B-v21.1` | Repaired base | 5-file criterion 2.4885; 100% live params |
| v21.1-chat (legacy) | `checkpoints/retnet_500m_repair_chat` | `Ayaka157/RetNet-0.5B-v21.1-chat` | First chat export | chat-val 2.2573 |
| v21.3-chat (legacy) | `checkpoints/posttrain/chat_main_v211_replay` | `Ayaka157/RetNet-0.5B-v21.3-chat` | Comparison slot in `serve/` | concise 0/18 cap-hit; local comparison 4/14 |
| v21.2 (legacy) | `checkpoints/longctx_16k` | `Ayaka157/RetNet-0.5B-v21.2` | 16k research export | 16k LM −0.69 nat; needle@16k 0.0978 ≈ chance |

All current and legacy v21 release repos are grouped in Hugging Face Collection:
`Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f`.
