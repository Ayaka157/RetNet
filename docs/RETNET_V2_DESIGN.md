# SWA-RetNet-v2 (513M) Architecture & Pretraining Specification

**Date:** 2026-11-27  
**Goal:** Build and pretrain a from-scratch ~513M RetNet-family model (**SWA-RetNet-v2**) that keeps RetNet's multi-scale linear-recurrence skeleton and strict **O(1) inference memory** (zero global KV cache), while fixing the structural, numerical, and tokenizer bottlenecks measured in the legacy `v21` lineage.

## 1. Architecture Specification

| Component | Legacy v21 (504.2M) | SWA-RetNet-v2 (513.1M) | Rationale |
| --- | --- | --- | --- |
| Sequence mixer (79.2%) | Scalar RetNet / GLA-S (add-only) | **Multi-Scale Gated Delta-Retention** (19/24 layers) | Erase-and-overwrite state update resolves fact updates, role binding, and associative interference |
| Sequence mixer (20.8%) | None | **Local Sliding-Window GQA Attention** (5/24 layers, `W=512`, `kv_heads=2`) | Exact local token comparison and copy precision with a fixed 2.50 MiB ring buffer |
| Local induction | None | **Short Depthwise Causal Conv1d (`k=4`) + SiLU** on Q/K/V | Low-cost local n-gram induction and cleaner formatting/stopping |
| State geometry | 22 heads × `d_k=64, d_v=128` (`d=1408`) | **10 heads × `d_k=128, d_v=128`** (`d=1280`) | Larger per-head state matrix `[128, 128]`; hardware-aligned for Tensor Core / Triton |
| Decay & update gates | Static `γ` or scalar GLA-S | FP32 input-dependent `α_t ∈ (0,1)` initialized to RetNet multi-scale `1 - 2^(-5-h)` + `β_t ∈ (0,2)` | Keeps RetNet multi-scale inductive bias while enabling content-aware forgetting and negative-eigenvalue state tracking |
| Q/K stabilization | None | **L2-Norm** (Delta layers) / **QK-RMSNorm + RoPE** (SWA layers) | Contractive Delta eigenvalues and bounded attention logits |
| FFN | GELU `2×d` | **SwiGLU** (`ffn_dim=3200`, `2.5×d`, aligned to 128) | Higher quality per FLOP |
| Norm & residual | LayerNorm + `growth_ln` | **Pre-RMSNorm** + Gated Head-RMSNorm | Cleaner residual stream without width-growth artifacts |
| Tokenizer | 20,000 BPE | **32,768 bilingual ZH+EN BPE** (tied embeddings, 41.94M = 8.17%) | Better Chinese token efficiency without inflating embedding share |
| Precision | `dropout=0.1`, 8-bit AdamW | `dropout=0.0` pretrain, **FP32 master AdamW** + BF16 autocast, FP32 gates/state | Prevents sub-ULP rounding loss and avoids legacy fused-CE backward bug |

**Layer layout (24 layers, 513,081,852 total parameters):**
- Local SWA layers at indices `[4, 9, 14, 19, 23]` (every 5th layer, ending on SWA).
- Multi-Scale Gated Delta-Retention layers at the remaining 19 indices.
- Constant $O(1)$ decode cache per sequence (`B=1`): **14.79 MiB** (`11.88 MiB` FP32 Delta state + `2.50 MiB` BF16 SWA ring buffer + `0.42 MiB` BF16 Conv1d buffer).

### Mathematical Form of Multi-Scale Gated Delta-Retention

For each head $h$, with L2-normalized $q_t, k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, FP32 log-decay $g_t \le 0$ ($\alpha_t = e^{g_t}$), and update rate $\beta_t = 2 \sigma(z_{\beta,t}) \in (0, 2)$:
$$S_t = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - \alpha_t k_t^\top S_{t-1}\right), \qquad o_t^\top = q_t^\top S_t$$
Parallel chunkwise training uses the exact WY representation ($C=64$):
$$M_{i,j} = \beta_i e^{G_i - G_j} (k_i^\top k_j)\,\mathbf{1}_{i>j}, \quad U = (I+M)^{-1}(\beta \odot V), \quad W = (I+M)^{-1}(\beta \odot e^G \odot K)$$
with $V_{\text{new}} = U - W S_{\text{prev}}$ and inter-chunk transition $S_{\text{next}} = e^{G_{\text{last}}} S_{\text{prev}} + (e^{G_{\text{last}} - G} \odot K)^\top V_{\text{new}}$. Both the pure-PyTorch reference (`retnet_hf/delta_kernel.py`) and the Linux CUDA `fla` Triton backend implement this exact recurrence.

## 2. Pretraining Protocol & Results

1. **Architecture ablation (`scripts/retnet_v2/ablation_gate0.py`):** 4-layer controlled comparison (`seq=128`, `W=32`, 600 steps) on Overwrite-MQAR and condition-choice selection: `swa_retnet` achieved loss **0.459**, MQAR **99.7%**, Overwrite **100.0%** (vs legacy `retnet_vanilla` `1.498 / 37.4% / 49.5%` and `gla_s` `2.434 / 1.7% / 1.4%`).
2. **Corpus mix (7.58B tokenized pool, 10M disjoint val):** `en_edu` 42%, `zh_edu` 24%, `zh_hq` (`BAAI/CCI3-HQ`) 20%, `math` (`HuggingFaceTB/finemath`) 14%.
3. **Stage 3A — 2k WSD Stable (`step 0 → 18,000`, 4.719B unique tokens, 15.41h on 2× RTX PRO 6000):** Global batch `262,144` tok/step, peak LR `6e-4`, steady `85.8k tok/s`. Held-out 2k val CE mean: **2.7649** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`).
4. **Stage 3B — 4k WSD Cosine Decay (`step 18,000 → 20,800`, +0.734B tokens, 5.453B cumulative, 2.40h):** Context doubled to `4,096` while annealing LR `6e-4 → 6e-5`, steady `85.7k tok/s`. Held-out 4k val CE mean: **2.6035** (`en_edu 2.844 / zh_edu 2.830 / zh_hq 2.801 / math 1.939`, `-0.1614 nat` annealing drop), slowest head `α_max = 0.999948` (half-life `13,330` tokens, zero decay collapse). Published as [`Ayaka157/SWA-RetNet-v2-0.5B-Base`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base).
