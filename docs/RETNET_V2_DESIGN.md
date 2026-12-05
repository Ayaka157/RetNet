# SWA-RetNet-v2 (513M) Design and Pretraining

SWA-RetNet-v2 is a 513,081,852-parameter hybrid linear-recurrent model built from scratch to keep RetNet's multi-scale linear recurrence and constant O(1) decode memory while fixing the structural, numerical, and tokenizer bottlenecks measured in the earlier `v21` line.

## 1. Architecture changes over legacy v21

| Component | Legacy v21 (504.2M) | SWA-RetNet-v2 (513.1M) | Why we changed it |
| --- | --- | --- | --- |
| Primary mixer (79.2%) | Scalar RetNet / GLA-S (add-only) | Multi-Scale Gated Delta-Retention (19/24 layers) | Erase-and-overwrite state updates fix fact updates, role binding, and associative interference |
| Local mixer (20.8%) | None | Local Sliding-Window GQA (5/24 layers, `W=512`, `kv_heads=2`) | Exact local token comparison and copy precision with a fixed 2.50 MiB ring buffer |
| Local induction | None | Depthwise causal Conv1d (`k=4`) + SiLU on Q/K/V | Cheap n-gram induction and cleaner formatting/stopping |
| State shape | 22 heads × `d_k=64, d_v=128` (`d=1408`) | 10 heads × `d_k=128, d_v=128` (`d=1280`) | Bigger per-head `[128, 128]` state matrix; Tensor Core / Triton friendly |
| Decay & update gates | Static `γ` or scalar GLA-S | FP32 input-dependent `α_t ∈ (0,1)` initialized to `1 - 2^(-5-h)` + `β_t ∈ (0,2)` | Keeps RetNet's multi-scale prior while adding content-aware forgetting and negative eigenvalues |
| Q/K stabilization | None | L2-Norm (Delta) / QK-RMSNorm + RoPE (SWA) | Contractive Delta eigenvalues and bounded attention logits |
| FFN | GELU `2×d` | SwiGLU (`ffn_dim=3200`, `2.5×d`, multiple of 128) | Better quality per FLOP |
| Norm & residual | LayerNorm + `growth_ln` | Pre-RMSNorm + Gated Head-RMSNorm | Cleaner residual stream without width-growth artifacts |
| Tokenizer | 20,000 BPE | 32,768 bilingual ZH+EN BPE (tied embeddings, `8.17%` of params) | Better Chinese compression without bloating the embedding table |
| Precision | `dropout=0.1`, 8-bit AdamW | `dropout=0.0`, FP32 master AdamW + BF16 autocast, FP32 gates/state | Prevents sub-ULP rounding at low LR and avoids the legacy fused-CE bug |

Local SWA sits at layer indices `[4, 9, 14, 19, 23]` (every fifth layer, ending on SWA), and Multi-Scale Gated Delta-Retention occupies the other 19 layers. Per-sequence (`B=1`) constant decode cache is **14.79 MiB** (`11.88 MiB` FP32 Delta state + `2.50 MiB` BF16 SWA ring buffer + `0.42 MiB` BF16 Conv1d buffer).

### Multi-Scale Gated Delta-Retention update

For each head $h$, given L2-normalized $q_t, k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, FP32 log-decay $g_t \le 0$ ($\alpha_t = e^{g_t}$), and update rate $\beta_t = 2 \sigma(z_{\beta,t}) \in (0, 2)$:

$$S_t = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - \alpha_t k_t^\top S_{t-1}\right), \qquad o_t^\top = q_t^\top S_t$$

Parallel chunkwise training ($C=64$) uses the exact WY factorization:

$$M_{i,j} = \beta_i e^{G_i - G_j} (k_i^\top k_j)\,\mathbf{1}_{i>j}, \quad U = (I+M)^{-1}(\beta \odot V), \quad W = (I+M)^{-1}(\beta \odot e^G \odot K)$$

with $V_{\text{new}} = U - W S_{\text{prev}}$ and inter-chunk transition $S_{\text{next}} = e^{G_{\text{last}}} S_{\text{prev}} + (e^{G_{\text{last}} - G} \odot K)^\top V_{\text{new}}$. Both `retnet_hf/delta_kernel.py` (pure PyTorch) and the Linux CUDA `fla` Triton kernel implement this exact recurrence.

## 2. Ablation and pretraining results

On the 4-layer controlled ablation (`scripts/retnet_v2/ablation_gate0.py`, `seq=128`, `W=32`, 600 steps), `swa_retnet` reached loss **0.459**, Overwrite-MQAR **99.7%**, and Overwrite **100.0%**, compared with `1.498 / 37.4% / 49.5%` for scalar `retnet_vanilla` and `2.434 / 1.7% / 1.4%` for `gla_s`.

The full pretraining pool holds `7.58B` tokenized bilingual tokens plus `10M` disjoint validation tokens: `en_edu` 42%, `zh_edu` 24%, `zh_hq` (`BAAI/CCI3-HQ`) 20%, and `math` (`HuggingFaceTB/finemath`) 14%.

Pretraining ran in two WSD stages on 2× RTX PRO 6000 (`262,144` tok/step, steady `85.7–85.8k tok/s`):
- Stage 3A (`step 0 -> 18,000`, `4.719B` tokens, `15.41h`): 2k context on the flat plateau (`lr=6e-4`), reaching 2k val CE mean **2.7649** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`).
- Stage 3B (`step 18,000 -> 20,800`, `+0.734B` tokens, `5.453B` cumulative, `2.40h`): context doubled to `4,096` while annealing LR `6e-4 -> 6e-5`, bringing 4k val CE mean down by `-0.1614 nat` to **2.6035** (`en_edu 2.844 / zh_edu 2.830 / zh_hq 2.801 / math 1.939`) with slowest decay head `α_max = 0.999948` (half-life `13,330` tokens, zero decay collapse). Exported as [`Ayaka157/SWA-RetNet-v2-0.5B-Base`](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base).
