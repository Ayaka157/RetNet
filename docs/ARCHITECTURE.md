# ARCHITECTURE — models, training stacks, data formats, serving

This repository hosts two RetNet-family model architectures:
- **Current mainline:** **SWA-RetNet-v2 (513M, 4k context)** and its SFT v3 chat model **Tide (汐)** (`retnet_hf/modeling_retnet_v2.py`, `scripts/retnet_v2/`, `serve/v2_runtime.py`).
- **Legacy baseline:** **v21 scalar RetNet (504M, 2k / 16k)** (`retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/`), retained for reproducibility and side-by-side serving comparison.

Authority: [`../CANONICAL.md`](../CANONICAL.md) · versions: [`../VERSIONS.md`](../VERSIONS.md) · directory ownership: [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md).

---

## 1. Current mainline — SWA-RetNet-v2 (513M)

Implemented in `retnet_hf/modeling_retnet_v2.py` with reference kernels in `retnet_hf/delta_kernel.py`. Parameter names and `state_dict` are identical across Linux CUDA high-speed kernels (`fla` Triton, PyTorch `FlexAttention`, `liger-kernel`) and portable Windows/CPU pure-PyTorch fallback.

```text
params       513,081,852 (tied input/output embeddings, 41.94M = 8.17%)
layers       24 total = 19 Multi-Scale Gated Delta-Retention + 5 Local SWA GQA ([4, 9, 14, 19, 23], W=512)
width        d_model 1,280; 10 heads (head_dim 128, kv_heads 2 for SWA); SwiGLU 3,200; depthwise conv k=4
vocab        32,768 bilingual ZH+EN BPE (special IDs 0..9 incl. 8:<|think|>, 9:<|/think|>)
context      4,096 trained (2k WSD stable -> 4k cosine decay)
decode cache strict O(1) = 14.79 MiB constant per sequence (11.88 MiB FP32 Delta state + 2.50 MiB BF16 SWA ring buffer + 0.42 MiB BF16 Conv1d buffer)
precision    BF16 autocast compute, FP32 master AdamW, FP32 gates/state; dropout 0.0 in pretraining
```

### Key architectural mechanisms

1. **Multi-Scale Gated Delta-Retention (19/24 layers):** Replaces scalar additive retention with an input-dependent erase-and-overwrite Delta rule:
   $$S_t = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - \alpha_t k_t^\top S_{t-1}\right), \qquad o_t^\top = q_t^\top S_t$$
   with L2-normalized $q_t, k_t \in \mathbb{R}^{128}$, FP32 log-decay $g_t \le 0$ ($\alpha_t = e^{g_t}$) initialized to RetNet's multi-scale geometric bias $1 - 2^{-5-h}$, and FP32 update rate $\beta_t = 2\sigma(z_{\beta,t}) \in (0, 2)$. Parallel chunkwise training ($C=64$) uses the exact WY representation so training and recurrent decoding share one mathematical recurrence.
2. **Local Sliding-Window GQA Attention (5/24 layers at `[4, 9, 14, 19, 23]`):** `W=512`, `10` query heads / `2` KV heads, QK-RMSNorm, RoPE (`base=100,000`). Uses compiled `FlexAttention` during training and a fixed-size `W=512` ring buffer during decoding — zero global KV cache growth.
3. **Short Depthwise Causal Conv1d (`k=4`) + SiLU:** Applied to Q/K/V before mixing for local n-gram induction and clean formatting/stopping.
4. **Backbone:** Pre-RMSNorm, Gated Head-RMSNorm on Delta outputs, fused SwiGLU (`gu_proj` + `down_proj`, `ffn_dim=3200`), and residual output scaling $0.02 / \sqrt{2L}$.

See [`RETNET_V2_DESIGN.md`](RETNET_V2_DESIGN.md) for the full design rationale and ablation results.

---

## 2. SWA-RetNet-v2 training & data stack (`scripts/retnet_v2/`)

```text
CPU data build (scripts/retnet_v2/build_pretrain_data.py, build_sft_v3.py)
  -> Multi-GPU Linux DDP training (train_v2.py, train_sft_v3.py; 2x RTX PRO 6000, BF16 + FP32 master AdamW)
  -> Offline evaluation (eval_context_v2.py, eval_full_comparison.py)
  -> Local serving on single 8 GB RTX 3070 (serve/, 127.0.0.1:8077/play/)
```

- **Pretraining shards (`uint16` `.bin`):** Contiguous 32k BPE token streams split into fixed shards across `en_edu` (42%), `zh_edu` (24%), `zh_hq` (20%), and `math` (14%), plus disjoint `val/*.bin` shards. `train_v2.py` samples deterministic windows via `seed + step * 1009 + micro_idx * 37 + rank * 7919` for reproducible WSD resumption.
- **SFT v3 packed format (`train/val.{ids.npy, wcode.npy, meta.jsonl}`):** `uint16` token rows of length `4096 + 1` paired with `uint8` weight codes:

| `wcode` | Meaning | Training objective |
| :---: | --- | --- |
| `0` | Padding | Ignored (`0.0`) |
| `1` | Bilingual dialogue assistant turns (`zh_chat`, `en_chat`) | `dialogue` loss (`weight 0.44`) |
| `2` | Prompt, system block, and **all memory-trajectory filler turns** | **Strictly masked (`0.0`)** |
| `3` | Continuous 1k/2k/4k pretraining replay (`lm`) | `lm` loss (`weight 0.14`) |
| `4` | Target answer tokens in long-context update/correction/abstention (`memory`) | `memory` loss (`weight 0.14`) |
| `5` | Tide persona, bilingual CoT (`<|think|>`/`<|/think|>`), 5-mode calibration (`tide`) | `tide` loss (`weight 0.28`) |

See [`TIDE_SFT_V3.md`](TIDE_SFT_V3.md), [`DATA.md`](DATA.md), and [`TRAINING.md`](TRAINING.md).

---

## 3. Dual-model serving architecture (`serve/` — serve v4)

`serve/retnet_play_server.py` is a single-worker FastAPI + SSE server binding `127.0.0.1:8077` (with optional outbound `cloudflared` tunnel):

- **`v2` slot (`serve/v2_runtime.py`, default):** Loads `SWA-RetNet-v2-0.5B-Tide` in BF16 (strict O(1) recurrent decode, `~18–20 tok/s` and `2.02 GiB` peak VRAM at 4k on RTX 3070). Implements:
  - Dynamic token-budget history packing (up to 64 prior turns within `4,096` tokens, always preserving the system prompt).
  - 5-mode `<|think|>` control (`off / auto / low / medium / high`): masks token `8` in `off` mode; enforces per-mode thinking caps (`≤160 / 384 / 420 / 1024` tok) and auto-injects `<|/think|>` on cap or premature EOS.
  - Cross-turn anti-copy guard and same-model title generation (`generate_v2_title`).
- **`v21` slot (legacy comparison):** Uses `play_v2.py` (`encode_prompt_ids` shared with `retnet/chat.py`) to serve `v21.3-chat` (`2k` context) in the same UI for side-by-side comparison.
- **Accounts & persistence (`serve/play_store.py`, `serve/play_titles.py`):** SQLite WAL database (`logs/play_accounts.db`, PBKDF2-HMAC-SHA256 passwords, hashed HttpOnly cookie sessions, saved conversations/messages, auto-generated titles, JSON/TXT export & import). Anonymous visitors use temporary client-held chats only.
- **Frontend (`serve/index.html`):** Standalone HTML/JS UI (read per request) with top-bar model switcher, 5-mode thinking selector, Markdown + KaTeX rendering, collapsible `<think>` blocks, and cancellable SSE streaming.

See [`DEPLOY.md`](DEPLOY.md) for API and operational details.

---

## 4. Legacy v21 architecture & training stack (504M scalar RetNet)

Retained for comparison and historical reproducibility:

- **Model (`retnet/model.py` & `retnet_hf/modeling_retnet.py`):** `504,179,896` parameters, 20 layers, `d_model=1408`, 22 heads (`d_k=64`, `d_v=128`), `ffn_dim=2816` GELU, `chunk_size=128`, 20k ByteLevel BPE (`retnet/tokenizer.py`), xPos relative positions, `GrowthLayerNorm`, and learnable per-head scalar decay $\gamma_i$ kept in FP32.
  - Three forward forms: parallel (prefill), chunkwise (training, closed-form scan in `retnet_hf/retention_fast.py`), and recurrent (decoding).
  - Optional experimental GLA-S gate (`retnet_hf/gla_kernel.py`, `gla_train_patch.py`; `gla_rank=0` on all released checkpoints).
- **Training stack (`run_task.py` + `tasks/` + `retnet_hf/train.py`):** Hot-loadable stage plans (`retnet_hf/plan.py`), external control flags (`retnet_hf/control.py`), `PackedChatDataset` (`retnet_hf/data.py`), and repair-round guards: surgery-manifest preflight, DDP-safe `SlabAudit`, `GammaGuard` (`no_decay_1d`), optional freeze fallback, and the **fused-CE interlock** (default chunked weighted CE; fused path requires both `RETNET_FUSED_CE=1` and `RETNET_ALLOW_FUSED_CE=1`).
- **Legacy data formats (20k BPE, `int16`):** Flat shards (`*.npy`) and packed rows (`train.ids.npy` + `train.wcode.npy`, where `wcode=2` down-weighted prompts at `0.1`).

Full diagnosis of why scalar retention hit a structural wall at 16k retrieval is in [`ANALYSIS.md`](ANALYSIS.md) / [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md).

---

## 5. Package boundary rules

- `retnet_hf/` owns both HF-compatible model implementations (`modeling_retnet_v2.py` + `delta_kernel.py` for current v2; `modeling_retnet.py` + legacy Trainer stack for v21).
- `retnet/` owns the legacy v21 core runtime and chat encoder (`model.py`, `tokenizer.py`, `chat.py`, `packing.py`, `flatdata.py`). Do not duplicate modules across `retnet/` and `retnet_hf/`.
- `scripts/` contains active flat utilities plus the `retnet_v2/` mainline pipeline and legacy `repair/`, `longctx/`, `posttrain/`, `longctx8k/`, `longdialog/` sub-pipelines.
- `bench/` stays flat; `tasks/` holds flat legacy v21 JSON run/plan configs; `tests/` stays flat pytest modules.
