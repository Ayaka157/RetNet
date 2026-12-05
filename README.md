# RetNet-0.5B & SWA-RetNet-v2 (Tide)

[中文文档](README.zh-CN.md)

From-scratch PyTorch implementations of RetNet-family language models, trained with multi-GPU DDP and served on a single 8 GB GPU.

This repository covers two generations of 0.5B models:

- **SWA-RetNet-v2 (513M, 4k context)** and its bilingual chat checkpoint **Tide (汐)** — the active model line, built after the earlier scalar RetNet ran into a structural wall on long-range recall and state updates.
- **v21 scalar RetNet (504M, 2k / 16k)** — the earlier baseline. Its code and `v21.3-chat` weights are kept in the local web UI so you can compare the two architectures side by side.

## Weights and reports

All checkpoints are grouped in the [Hugging Face Collection](https://huggingface.co/collections/Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f).

| Release | Link | Notes |
| --- | --- | --- |
| **Tide (SFT v3)** | [Ayaka157/SWA-RetNet-v2-0.5B-Tide](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) | Bilingual chat model (`513M`, 4k, 5-mode thinking) |
| **v2 Base (4k)** | [Ayaka157/SWA-RetNet-v2-0.5B-Base](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) | Clean pre-SFT base (`5.45B` tokens, 4k val CE `2.6035`) |
| Legacy `v21` | [v21.3-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat) · [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) · [v21.2 (16k)](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2) | Earlier `504M` scalar RetNet line |

Technical reports (PDF):
- SWA-RetNet-v2 & Tide: [English](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf) · [中文](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf)
- Legacy v21 long-context study: [English](docs/papers/RetNet-Long-Context-Technical-Report-EN-US.pdf) · [中文](docs/papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf)

## Architecture at a glance

SWA-RetNet-v2 lives in `retnet_hf/modeling_retnet_v2.py` (reference kernels in `retnet_hf/delta_kernel.py`). It trains in chunkwise mode and decodes recurrently with constant memory.

```text
params       513,081,852 (tied embeddings)
layers       24 total = 19 Multi-Scale Gated Delta-Retention + 5 Local SWA GQA ([4, 9, 14, 19, 23], W=512)
width        d_model 1280, 10 heads (head_dim 128, kv_heads 2), SwiGLU 3200, depthwise conv k=4
vocab        32,768 bilingual ZH+EN BPE (reserved tokens 8:<|think|>, 9:<|/think|>)
context      4,096 trained (2k WSD plateau -> 4k cosine decay)
decode state O(1) recurrent state + W=512 local ring buffer (14.79 MiB constant, no global KV cache)
```

Replacing scalar additive decay with gated Delta-Retention lets the recurrent state overwrite old key-value associations instead of piling them on top of each other, while five local sliding-window attention layers handle exact short-range copy and formatting without breaking the O(1) memory bound.

## Measured results

### SWA-RetNet-v2 (513M)

| Checkpoint | Training | Held-out metrics |
| --- | --- | --- |
| `v2-wsd-2k` | 2k pretrain, 18k steps (`4.72B` tok) | 2k val CE mean **2.7649** (`en 2.986 / zh 2.984 / zh_hq 3.014 / math 2.075`) |
| **v2-0.5B-Base** | 4k WSD decay, +2.8k steps (`5.45B` tok) | 4k val CE mean **2.6035**; 4k beyond-SWA `Δ_marginal` EN **+0.0480**, ZH **+0.0332** |
| `v2-sft-v2` | Two-stage bilingual SFT (baseline) | `dialogue 1.9534`; 4k `Δ_marginal` EN **+0.0501**; local eval **14/14** |
| **v2-0.5B-Tide** | SFT v3, 5,600 steps (`132.9k` rows, `97.1M` sup. tok) | `weighted 1.6366`, **`dialogue 1.7677`**, `tide 1.7376`, `memory 0.0168`, `lm 2.6420`; 4k `Δ_marginal` EN **+0.0565**, ZH **+0.0254** |

Tide fixes the short-turn repetition bug from SFT v2 (passing 6/6 rapid predicate switches with zero echo), keeps LM drift small (`+0.032 nat`), and adds 5-mode `<|think|>` control (`off`, `auto`, `low`, `medium`, `high`). On a local RTX 3070 it decodes at `18–20 tok/s` within `2.02 GiB` peak VRAM at 4k.

What still breaks at 0.5B scale:
- Multi-step arithmetic and specialized derivations are unreliable without tools. Tide is tuned to say when it doesn't know instead of fabricating textbook answers, while still allowing explicitly marked playful riffs.
- Synthetic exact-digit needle extraction beyond `W=512` remains near chance on raw templates. Semantic multi-turn updates work across `1k–2.5k` tokens: SFT v2 scored `14/14` on our structured update suite, while Tide scores `9/14` overall (`2/2` on 2.5k deep updates, `1/1` role correction, `1/1` abstention) in exchange for much stronger general chat and zero short-turn echo.

### Legacy v21 scalar RetNet (504M)

| Version | Role | Key numbers |
| --- | --- | --- |
| `v21.0` | Initial pretrain checkpoint | 5-file criterion `3.5027`; only `32.9%` live parameters |
| `v21.1` | Repaired base | 5-file criterion `2.4885`; `100%` live parameters (`504,179,896`) |
| `v21.3-chat` | Earlier chat release (comparison slot) | `0/18` cap-hit, `0/18` unclosed `<think>`; `4/14` on local comparison suite |
| `v21.2` | 16k research export | 16k LM improved (`−0.69 nat`), needle@16k stayed at chance (`0.0978`); see [`docs/ANALYSIS.md`](docs/ANALYSIS.md) |

## Quickstart

Requires Python 3.12 and PyTorch with CUDA for training or GPU inference (CPU is enough for unit tests and data scripts).

```powershell
python -m pip install -r requirements.txt

# Run tests (leave RETNET_FAST_CHUNKWISE and RETNET_FUSED_CE unset)
python -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py -q

# Start the local dual-model chat UI on http://127.0.0.1:8077/play/
.\serve\start_play.ps1 -NoTunnel -V2Model <path-to-tide> -V2Tokenizer <path-to-tokenizer_32k.json>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

Mainline pretraining and SFT v3 ran on 2× RTX PRO 6000 (96 GB, DDP, BF16); day-to-day development, tests, local evaluations, and serving run on a single 8 GB RTX 3070. Training and evaluation scripts for SWA-RetNet-v2 live under [`scripts/retnet_v2/`](scripts/retnet_v2/).

## Repo map

- `retnet_hf/modeling_retnet_v2.py`, `delta_kernel.py` — SWA-RetNet-v2 model and pure-PyTorch reference kernels
- `scripts/retnet_v2/` — ablation, data builders, 2k/4k DDP pretraining, SFT v3 training, and local evals
- `serve/` — FastAPI + SSE local/tunnel web UI (`v2_runtime.py`, `retnet_play_server.py`, `index.html`, SQLite accounts & history)
- `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/` — legacy v21 runtime and training stack
- `bench/`, `tests/` — frozen benchmark harness and pytest suite (`462 passed, 2 skipped`)
- `docs/` — documentation index at [`docs/INDEX.md`](docs/INDEX.md)

## License

MIT — see [LICENSE](LICENSE).
