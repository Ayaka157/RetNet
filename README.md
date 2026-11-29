# RetNet-0.5B & SWA-RetNet-v2 (Tide)

From-scratch PyTorch implementations of retentive-network language models, trained on AutoDL GPUs and served locally on an RTX 3070.

The current mainline is **SWA-RetNet-v2 (513M, 4k context)** and its bilingual chat checkpoint **Tide (汐)**, built after the earlier **v21** scalar RetNet line ran into structural limits on long-range recall and retrieval. Both architectures live in this repository; `v21.3-chat` remains available in the local play service for side-by-side comparison.

- **Hugging Face Collection:** [RetNet-0.5B — from-scratch training line](https://huggingface.co/collections/Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f)
- **Current weights (SWA-RetNet-v2, 513M, 4k):**
  - [Ayaka157/SWA-RetNet-v2-0.5B-Tide](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) — SFT v3 chat model (`汐 / Tide`) with 5-mode `<|think|>` control
  - [Ayaka157/SWA-RetNet-v2-0.5B-Base](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) — clean 4k pre-SFT base (`5.45B` tokens, 4k val CE `2.6035`)
- **Legacy v21 weights (504M, scalar RetNet):**
  [v21.3-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat) ·
  [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) ·
  [v21.2 (16k)](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2)
- **Technical reports (SWA-RetNet-v2 & Tide, bilingual):**
  [English PDF](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf) ·
  [中文 PDF](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf)
- **Technical reports (legacy v21 era, bilingual):**
  [English PDF](docs/papers/RetNet-Long-Context-Technical-Report-EN-US.pdf) ·
  [中文 PDF](docs/papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf)

## Architecture (SWA-RetNet-v2)

Implemented in `retnet_hf/modeling_retnet_v2.py` with chunkwise prefill/training and recurrent O(1)-memory decoding:

```text
params       513,081,852 (tied embeddings)
layers       24 total = 19 Multi-Scale Gated Delta-Retention + 5 Local SWA GQA ([4, 9, 14, 19, 23], W=512)
width        d_model 1280, 10 heads (head_dim 128, kv_heads 2), SwiGLU 3200, depthwise conv k=4
vocab        32,768 bilingual ZH+EN BPE (reserved special tokens 8:<|think|>, 9:<|/think|>)
context      4,096 trained (2k WSD stable -> 4k cosine decay)
memory       strict O(1) recurrent state + W=512 local ring buffer (no global KV cache)
```

## Results

### Current mainline — SWA-RetNet-v2 (2026-11)

| Checkpoint | Stage | Key numbers |
| --- | --- | --- |
| `milestone_wsd_stable_2k` | Pretrain 2k (18k steps, 4.72B tok) | 2k val CE mean **2.7649** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`) |
| **SWA-RetNet-v2-0.5B-Base** | 4k WSD decay (+2.8k steps, 5.45B tok) | 4k val CE mean **2.6035** (`2.844 / 2.830 / 2.801 / 1.939`); 4k beyond-SWA `Δ_marginal` EN **+0.0480**, ZH **+0.0332** |
| `milestone_sft_4k/stage2_final` | SFT v2 (2-stage bilingual) | SFT val `dialogue 1.9534`; 4k `Δ_marginal` EN **+0.0501**, ZH **+0.0330**; local eval **14/14** (vs legacy `v21.3-chat` 4/14) |
| **SWA-RetNet-v2-0.5B-Tide** | SFT v3 (5,600 steps, 132.9k rows, 97.1M sup. tok) | SFT v3 val `weighted 1.6366`, **`dialogue 1.7677`**, `tide 1.7376`, `memory 0.0168`, `lm 2.6420` (`+0.032` drift); 4k `Δ_marginal` EN **+0.0565**, ZH **+0.0254**; 6/6 short-turn anti-echo; 5-mode `<|think|>` (`off/auto/low/medium/high`) |

Honest caveats at 0.5B scale:
- Multi-step arithmetic and obscure technical derivations remain unreliable without external tools. Tide is trained to admit uncertainty rather than bluff textbook answers, while still keeping playful riffing when explicitly flagged.
- Synthetic exact-digit needle extraction beyond `W=512` remains at chance on raw completion templates; semantic multi-turn updates work across 1k–2.5k tokens (SFT v2 scored `14/14` on the structured update suite; Tide SFT v3 scores `9/14` overall while preserving `2/2` deep 2.5k updates, `1/1` role correction, `1/1` abstention, and `Δ_marginal = +0.0565` at 4k).

### Legacy line — v21 scalar RetNet (2026-10 / 2026-11)

| Version | Role | Key numbers |
| --- | --- | --- |
| v21.0 | Pretrain baseline (legacy) | 5-file criterion 3.5027; 32.9% live params |
| v21.1 | Repaired base (legacy) | 5-file criterion 2.4885; 100% live params (504,179,896) |
| v21.3-chat | Previous served chat (legacy) | concise 0/18 cap-hit, 0 unclosed `<think>`; 4/14 on local comparison suite |
| v21.2 | 16k long-context export (legacy) | 16k LM improved (−0.69 nat), needle@16k stayed at chance (0.0978); analysis in [`docs/ANALYSIS.md`](docs/ANALYSIS.md) |

## Quickstart

Environment: Python 3.12, PyTorch with CUDA for inference/training (CPU is fine for tests and data builders).

```powershell
# Default interpreter in this workspace
C:\Tools\Miniconda3\envs\AI\python.exe -m pip install -r requirements.txt

# Tests (run without RETNET_FAST_CHUNKWISE or RETNET_FUSED_CE)
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py -q

# Local dual-model play service (127.0.0.1:8077/play/)
# Default slot: SWA-RetNet-v2 Tide (4k, 5-mode thinking); comparison slot: v21.3-chat (2k)
.\serve\start_play.ps1 -NoTunnel
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

Training runs on rented AutoDL GPU instances (2×RTX PRO 6000 96 GB, DDP, BF16); the local RTX 3070 8 GB is used for development, tests, evaluation, and serving. See [`scripts/retnet_v2/`](scripts/retnet_v2/) for the SWA-RetNet-v2 pretraining, SFT v3 dataset builder, trainer, and evaluation scripts.

## Repository layout

| Path | Role |
| --- | --- |
| `retnet_hf/modeling_retnet_v2.py` | SWA-RetNet-v2 (513M) model: gated Delta-Retention + local SWA |
| `scripts/retnet_v2/` | v2 pretraining, SFT v3 builder/trainer, 4k context and comparison evals |
| `serve/` | FastAPI + SSE local/tunnel play service (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, SQLite accounts & history) |
| `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/` | v21 scalar RetNet runtime and plan-based training stack (kept for legacy models and comparison) |
| `bench/`, `tests/` | Benchmark harness and pytest suite |
| `docs/` | Documentation entry: [`docs/INDEX.md`](docs/INDEX.md) |
| `archive/`, `docs/archive/` | Frozen historical evidence and superseded plans |

## Documentation

Start at [`docs/INDEX.md`](docs/INDEX.md). Key references: [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DEPLOY.md`](docs/DEPLOY.md), [`docs/PLAN-tide-sft-v3-2026-11.md`](docs/PLAN-tide-sft-v3-2026-11.md), [`ROADMAP.md`](ROADMAP.md), [`VERSIONS.md`](VERSIONS.md), [`CANONICAL.md`](CANONICAL.md).

## License

MIT — see [LICENSE](LICENSE).
