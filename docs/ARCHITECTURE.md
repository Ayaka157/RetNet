# Architecture

This repo contains two generations of 0.5B RetNet-family models:

- **SWA-RetNet-v2 (513M, 4k)** and its chat checkpoint **Tide (汐)** in `retnet_hf/modeling_retnet_v2.py`, `scripts/retnet_v2/`, and `serve/v2_runtime.py`.
- **v21 scalar RetNet (504M, 2k / 16k)** in `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, and `tasks/`, kept for comparison and reproducibility.

## 1. SWA-RetNet-v2 (513M)

`retnet_hf/modeling_retnet_v2.py` implements the model, with pure-PyTorch reference kernels in `retnet_hf/delta_kernel.py`. Parameter names and `state_dict` keys are identical across Linux CUDA (`fla` Triton, PyTorch `FlexAttention`, `liger-kernel`) and the Windows/CPU fallback, so checkpoints move freely between training and local serving.

```text
params       513,081,852 (tied embeddings, 41.94M = 8.17%)
layers       24 total = 19 Multi-Scale Gated Delta-Retention + 5 Local SWA GQA ([4, 9, 14, 19, 23], W=512)
width        d_model 1,280; 10 heads (head_dim 128, kv_heads 2 for SWA); SwiGLU 3,200; depthwise conv k=4
vocab        32,768 bilingual ZH+EN BPE (special IDs 0..9 incl. 8:<|think|>, 9:<|/think|>)
context      4,096 trained (2k WSD plateau -> 4k cosine decay)
decode state O(1) = 14.79 MiB/seq (11.88 MiB FP32 Delta state + 2.50 MiB BF16 SWA ring buffer + 0.42 MiB Conv1d buffer)
precision    BF16 compute, FP32 master AdamW, FP32 gates/state; dropout 0.0 during pretraining
```

### Why it is structured this way

In the earlier `v21` model, scalar additive retention (`S_t = γ S_{t-1} + k_t v_t^T`) could only pile new associations onto old ones, so fact updates and role bindings interfered across long conversations. SWA-RetNet-v2 replaces 19 of the 24 layers with Multi-Scale Gated Delta-Retention:

$$S_t = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - \alpha_t k_t^\top S_{t-1}\right), \qquad o_t^\top = q_t^\top S_t$$

Here $q_t, k_t \in \mathbb{R}^{128}$ are L2-normalized, the FP32 log-decay $g_t \le 0$ ($\alpha_t = e^{g_t}$) starts from RetNet's multi-scale bias $1 - 2^{-5-h}$, and $\beta_t = 2\sigma(z_{\beta,t}) \in (0, 2)$ controls how strongly each write erases and replaces the existing slot. Chunkwise training ($C=64$) uses the exact WY factorization so training and step-by-step decoding share the same math.

The remaining 5 layers (`[4, 9, 14, 19, 23]`) are local sliding-window GQA attention (`W=512`, `10` Q heads / `2` KV heads, QK-RMSNorm, RoPE `base=100,000`). They handle exact short-range copy and formatting via `FlexAttention` in training and a fixed `W=512` ring buffer at inference time, so memory never grows with sequence length. Every mixer is preceded by a depthwise causal Conv1d (`k=4`) + SiLU, wrapped in Pre-RMSNorm, Gated Head-RMSNorm, and fused SwiGLU (`ffn_dim=3200`) with residual output scaling $0.02 / \sqrt{2L}$.

See [`RETNET_V2_DESIGN.md`](RETNET_V2_DESIGN.md) for the ablation numbers and pretraining details.

## 2. Training and data stack (`scripts/retnet_v2/`)

```text
CPU data scripts (build_pretrain_data.py, build_sft_v3.py)
  -> multi-GPU Linux DDP (train_v2.py, train_sft_v3.py; 2x RTX PRO 6000, BF16 + FP32 master AdamW)
  -> offline evals (eval_context_v2.py, eval_full_comparison.py)
  -> local serving on single 8 GB RTX 3070 (serve/, 127.0.0.1:8077/play/)
```

Pretraining reads contiguous `uint16` `.bin` shards (32k BPE) split across `en_edu` (42%), `zh_edu` (24%), `zh_hq` (20%), and `math` (14%), plus disjoint `val/*.bin` shards. `train_v2.py` draws windows deterministically from `seed + step * 1009 + micro_idx * 37 + rank * 7919` so resumed runs see the exact same data stream.

SFT v3 packs `4096 + 1` token rows into `train/val.{ids.npy, wcode.npy, meta.jsonl}` (`uint16` IDs + `uint8` weight codes):

| `wcode` | Token role | Loss weight |
| :---: | --- | --- |
| `0` | Padding | Ignored (`0.0`) |
| `1` | Bilingual dialogue replies (`zh_chat`, `en_chat`) | `dialogue` (`0.44`) |
| `2` | System prompt, user turns, and all memory-trajectory fillers | Strictly masked (`0.0`) |
| `3` | Continuous 1k/2k/4k pretraining replay | `lm` (`0.14`) |
| `4` | Target answer in long-context update/correction/abstention | `memory` (`0.14`) |
| `5` | Tide persona, bilingual CoT, and 5-mode thinking calibration | `tide` (`0.28`) |

Details are in [`TIDE_SFT_V3.md`](TIDE_SFT_V3.md), [`DATA.md`](DATA.md), and [`TRAINING.md`](TRAINING.md).

## 3. Dual-model serving (`serve/`)

`serve/retnet_play_server.py` runs a single-worker FastAPI + SSE server on `127.0.0.1:8077` (with an optional outbound `cloudflared` tunnel).

The default `v2` slot (`serve/v2_runtime.py`) loads `SWA-RetNet-v2-0.5B-Tide` in BF16 and decodes recurrently (~`18–20 tok/s`, `2.02 GiB` peak VRAM at 4k on RTX 3070). It packs up to 64 prior turns dynamically inside the 4,096-token budget while always keeping the system prompt, applies a cross-turn anti-copy check, and enforces the 5-mode thinking protocol (`off` masks token `8`; `auto/low/medium/high` cap thinking spans and inject `<|/think|>` automatically on cap or premature EOS).

The legacy `v21` slot uses `play_v2.py` (`encode_prompt_ids` shared with `retnet/chat.py`) to serve `v21.3-chat` (2k) in the same browser UI so behaviour changes can be checked directly.

Optional user accounts, saved conversation history, and JSON/TXT export/import live in `serve/play_store.py` (SQLite WAL at `logs/play_accounts.db`, PBKDF2-HMAC-SHA256 password hashes, HttpOnly cookie sessions). Anonymous visitors keep temporary client-side chats only. `serve/index.html` is read on every request, so UI edits show up on a browser refresh without restarting the backend. See [`DEPLOY.md`](DEPLOY.md) for endpoints and flags.

## 4. Legacy v21 stack (504M scalar RetNet)

Kept for comparison and reproducibility:

- Model: `504,179,896` parameters, 20 layers, `d_model=1408`, 22 heads (`d_k=64`, `d_v=128`), `ffn_dim=2816` GELU, `chunk_size=128`, 20k ByteLevel BPE (`retnet/tokenizer.py`), xPos relative positions, `GrowthLayerNorm`, and FP32 learnable scalar decay $\gamma_i$. Implemented in both `retnet/model.py` and `retnet_hf/modeling_retnet.py` with parallel, closed-form chunkwise (`retnet_hf/retention_fast.py`), and recurrent paths. An experimental GLA-S gate (`gla_kernel.py`) exists in code (`gla_rank=0` on all releases).
- Trainer: `run_task.py` + `tasks/*.json` + `retnet_hf/{train,plan,control,data}.py`, including hot-loadable stage plans, external stop/save flags, surgery-manifest preflight, DDP-safe `SlabAudit`, `GammaGuard` (`no_decay_1d`), and the fused-CE interlock (default chunked weighted CE; fused path requires both `RETNET_FUSED_CE=1` and `RETNET_ALLOW_FUSED_CE=1`).
- Data: 20k BPE `int16` flat shards (`*.npy`) and packed rows (`ids.npy` + `wcode.npy`, where `wcode=2` down-weights prompts at `0.1`).

The full post-mortem on why scalar retention failed 16k retrieval is in [`ANALYSIS.md`](ANALYSIS.md) / [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md).

## 5. Package layout rules

- `retnet_hf/` holds both HF-style models (`modeling_retnet_v2.py` + `delta_kernel.py` for v2; `modeling_retnet.py` and the legacy Trainer stack for v21).
- `retnet/` holds the legacy v21 runtime and chat encoder; do not duplicate modules across `retnet/` and `retnet_hf/`.
- `scripts/` holds flat helper scripts, the active `retnet_v2/` pipeline, and legacy `repair/`, `longctx/`, `posttrain/`, `longctx8k/`, and `longdialog/` directories.
- `bench/`, `tasks/`, and `tests/` stay flat.
