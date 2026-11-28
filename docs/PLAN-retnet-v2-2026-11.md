# RetNet-v2 (500M SWA-RetNet) Design & Gate 0–4 Plan

**Date:** 2026-11-27  
**Goal:** Build and train a modernized, from-scratch ~500M RetNet-family model (**SWA-RetNet**) that keeps RetNet's core multi-scale linear-recurrence skeleton and strict **O(1) inference memory** (zero global KV cache), while fixing the structural, numerical, and data bottlenecks measured in the v21 lineage — within the remaining **¥472** AutoDL balance.

## 1. Architecture Specification (500M SWA-RetNet)

| Component | Legacy v21 (504M) | New RetNet-v2 (SWA-RetNet, ~513M) | Why |
| --- | --- | --- | --- |
| Sequence mixer (80%) | Scalar RetNet / GLA-S (add-only) | **Multi-Scale Gated Delta-Retention** (19/24 layers) | Erase-and-overwrite state update fixes fact updates, role binding, and associative interference |
| Sequence mixer (20%) | None | **Local Sliding-Window GQA Attention** (5/24 layers, `W=512`, `kv_heads=2`) | Exact local token comparison & copy precision with strict O(1) ring-buffer cache (~2.6 MB total at any context length) |
| Local induction | None | **Short Depthwise Causal Conv1d (`k=4`) + SiLU** on Q/K/V | Low-cost local n-gram induction, cleaner formatting and stopping |
| State geometry | 22 heads × `d_k=64, d_v=128` | **10 heads × `d_k=128, d_v=128`** (`d_model=1280`) | Larger per-head state matrix `[128, 128]`; hardware-aligned for Tensor Core / Triton |
| Decay & update gates | Static `γ` or scalar GLA-S | Data-dependent `α_t ∈ (0,1)` initialized to RetNet multi-scale `1 - 2^(-5-h)` + `β_t ∈ (0,2)` (FP32) | Retains RetNet multi-scale inductive bias while enabling content-aware forgetting and negative-eigenvalue state tracking |
| Q/K stabilization | None | **L2-Norm** (Delta layers) / **QK-RMSNorm + RoPE** (SWA layers) | Contractive Delta eigenvalues and bounded attention logits |
| FFN | GELU `2×d` (`use_swiglu=false`) | **SwiGLU** (`ffn_dim=3200`, 2.5×`d`, multiple of 128) | Higher quality per FLOP |
| Norm & residual | LayerNorm + `growth_ln` | **Pre-RMSNorm** + Gated Head-RMSNorm | Faster, cleaner, removes width-growth scars |
| Tokenizer | 20,000 BPE | **32,768 bilingual ZH+EN BPE** (tied embeddings, ~41.9M = 8.2%) | ~25–35% better Chinese token efficiency without bloating embedding share |
| Dropout / Precision | `dropout=0.1`, `AdamW8bit` | `dropout=0.0` pretrain, **FP32 master AdamW** + BF16 autocast, FP32 gates/state | Prevents sub-ULP rounding loss; eliminates legacy fused-CE bug |

**Layer layout (24 layers, 19 Delta + 5 SWA = 79.2% / 20.8%):**
- SWA layers at indices `[4, 9, 14, 19, 23]` (every 5th layer, ending on SWA).
- Delta-Retention layers at all other 19 indices.
- Total parameters: **~513.0M** (exact count verified by unit test on instantiation).

### Mathematical Form of Multi-Scale Gated Delta-Retention
For each head $h$, with L2-normalized $q_t, k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, FP32 log-decay $g_t \le 0$ ($\alpha_t = e^{g_t}$), and update rate $\beta_t = 2 \sigma(z_{\beta,t}) \in (0, 2)$:
$$S_t = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - \alpha_t k_t^\top S_{t-1}\right), \qquad o_t^\top = q_t^\top S_t$$
- Parallel chunkwise training uses the exact WY representation:
  $$M_{i,j} = \beta_i e^{G_i - G_j} (k_i^\top k_j)\,\mathbf{1}_{i>j}, \quad U = (I+M)^{-1}(\beta \odot V), \quad W = (I+M)^{-1}(\beta \odot e^G \odot K)$$
  with $V_{\text{new}} = U - W S_{\text{prev}}$ and inter-chunk update $S_{\text{next}} = e^{G_{\text{last}}} S_{\text{prev}} + (e^{G_{\text{last}} - G} \odot K)^\top V_{\text{new}}$.
- Both pure-PyTorch (`retnet_hf/delta_kernel.py`) and optional `fla` Triton dispatch share this exact recurrence.

## 2. Five-Gate Zero-Mistake Execution Plan (¥472 Budget)

| Gate | Budget | Compute | Objective & Pass Condition |
| --- | ---: | --- | --- |
| **Gate 0** | **¥0** | Local RTX 3070 | Implement `delta_kernel.py` + `modeling_retnet_v2.py`; pass exact chunkwise=recurrent forward/backward/O(1)-cache tests; run controlled mini-model ablation (`RetNet` vs `GLA-S` vs `RetNet-Delta` vs `SWA-RetNet`) on MQAR + fact-overwrite + mini-LM and confirm SWA-RetNet decisively outperforms legacy RetNet/GLA-S |
| **Gate 1** | **¥0** | Local CPU | Build/verify 32,768 bilingual tokenizer + clean deduplicated bilingual pretrain shards (~40% EN edu, ~35% ZH HQ, ~12% code/math, ~13% annealing/long-doc/dialogue) with decoded spot-checks and SHA256 manifests |
| **Gate 2** | **≤ ¥25** | Cloud 2×PRO 6000 (~1.5h) | Clean remote disk (currently 133 MiB free); verify `fla` Triton kernel + `liger-kernel` fused CE exact backward parity on PyTorch 2.8/Blackwell; confirm throughput floor (target ≥180k–260k tok/s for 500M) and finite 1B-token sanity curve |
| **Gate 3** | **~¥355** | Cloud 2×PRO 6000 (~21h) | Main WSD pretraining: ~22k steps @ seq 2048 (~5.77B tokens, Stable) + ~4.5k steps WSD Decay annealing @ seq 4096 (~1.18B tokens, ~7.0B unique clean tokens total); automated per-domain PPL + gate health + offline beyond-SWA context probes (`eval_context_v2.py`) at milestone checkpoints |
| **Gate 4** | **~¥95** | Cloud 2×PRO 6000 (~5.5h) | Two-stage clean bilingual SFT focused on **2k–4k natural multi-turn chat, fact updates, explicit user-correction uptake, and light roleplay** (no DeepSeek/think leaks, balanced ZH+EN, continuous LM replay + `objective_loss.py`). Reserve **~¥22+** buffer (never touching the ¥200 reserve) |
| **Deliverable** | **¥0** | Local `serve/` (8077) | After Gate 4 passes, add **dual-model switcher** (`v21.3-chat` vs `SWA-RetNet-v2`) and replace the 8-pair hard truncation with token-budget history delivery (2k / 4k). Do not disturb live 8077 during training |

## 3. Non-Negotiable Safety Rules

- Legacy mainline (`retnet/`, `retnet_hf/modeling_retnet.py`, `serve/`, port `8077`) remains completely untouched and green.
- Never export `RETNET_FUSED_CE`; use exact PyTorch chunked CE locally and verified `liger-kernel` CE on cloud.
- Never launch paid cloud training before Gate 0 and Gate 1 pass locally.
- **Mandatory Pre-SFT Base Preservation (user requirement):** before starting Gate 4 SFT, preserve and SHA256-verify off-instance (`D:\RetNet-backups\retnet_v2\`) BOTH:
  1. `milestone_wsd_stable_2k` (end of 2k WSD Stable phase, `step_018000` / `4.72B` tokens, full weights + optimizer/RNG state for lossless future continual pretraining without cosine-restart penalty);
  2. `milestone_base_4k` (end of 4k WSD Decay annealing, `step_020800` / `5.45B` tokens, clean pre-SFT 4k Base weights + state for clean SFT branching and base evaluation).
