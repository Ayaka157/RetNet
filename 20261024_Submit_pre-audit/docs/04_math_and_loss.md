# 04 Complete Mathematical Model and Loss of the Currently Submitted Model

> Citation convention as in `03_architecture_changes.md`: GB/T 7714—2015, sequential coding
> system; in-text citations are marked `[number]page (section)`, where page means the page index
> of the corresponding PDF in `Papers/`. Numbering in this document is reassigned by **order of
> first citation within this document**; a cross-reference table against
> `03_architecture_changes.md` / `Papers/` is appended at the end.
> Every equation is annotated with two counterparts: the function in the code
> (`retnet_hf/modeling_retnet.py` and others), and the same-named subsection in
> `01_function_reference.md` (search by the qualified function name, independent of line numbers).
> Notation follows `checkpoints/retnet_500m_v21_export/config.json`.

---

## 0.1 Master Table of Equations and Code

| Section | Mathematical content | Code (file::function/method) | Subsection in `01_function_reference.md` |
|---|---|---|---|
| 1 | Forward pass overview | `retnet_hf/modeling_retnet.py::RetNetBlock._block_forward`, `RetNetForCausalLM._forward_hidden` | same name |
| 2 | Embedding and embed_scale | `RetNetForCausalLM.__init__`, `RetNetForCausalLM._forward_hidden` | same name |
| 3.1 | LayerNorm | `RetNetBlock._norm` | same name |
| 3.2 | GrowthLayerNorm | `GrowthLayerNorm.__init__`, `GrowthLayerNorm.forward` | same name |
| 4.1 | Projections, scaling | `MultiScaleRetention.__init__`, `MultiScaleRetention._project_and_rotate` | same name |
| 4.2 | xPos rotation | `rotate_every_two`, `theta_shift`, `MultiScaleRetention._rotations` | same name |
| 4.3 | Multi-scale γ | `MultiScaleRetention.__init__` | same name |
| 4.4 | Three representations | `MultiScaleRetention._parallel_retention`, `._recurrent_retention`, `._chunkwise_retention`, `.forward` | same name |
| 4.5 | Closed-form scan | `retnet_hf/retention_fast.py::chunkwise_batched` | same name |
| 4.6 | GroupNorm and gate | `MultiScaleRetention._head_group_norm`, `MultiScaleRetention.forward` | same name |
| 5 | FFN / SwiGLU | `RetNetBlock.__init__`, `RetNetBlock._block_forward` | same name |
| 6 | Output head and tied embedding | `RetNetForCausalLM.__init__`, `.tie_weights`, `._forward_hidden` | same name |
| 7.1 | Weighted cross entropy | `RetNetForCausalLM.forward`, `_chunked_weighted_ce` | same name |
| 7.2 | Chunked CE | `_chunked_weighted_ce` | same name |
| 7.3 | Fused CE | `retnet_hf/fused_ce.py::_fused_forward`, `_fused_backward`, `FusedLinearCrossEntropy.forward`, `.backward`, `fused_linear_cross_entropy` | same name |
| 8.1 | packed data | `retnet_hf/data.py::PackedChatDataset.__getitem__`, `_PackedStage.row` | same name |
| 8.2 | flat data | `_FlatStage.row`, `_FlatStage._check_boundaries` | same name |
| 9 | Actual weight state | `retnet_hf/train.py::live_param_ratio`, `_preflight` | same name |
| 10 | Training objective | `retnet_hf/train.py::main`, `CompileSafeTrainer.get_decay_parameter_names`; `retnet_hf/plan.py::should_accept_reschedule` (plan.py is not among the 7 files covered by `01_function_reference.md`) | same name except plan.py |

> "same name" means the subsection in `01_function_reference.md` whose heading is that qualified
> function name (for example `MultiScaleRetention._chunkwise_retention`), where a line-by-line
> explanation and the complete code block can be found. Line numbers in
> `01_function_reference.md` move with the code, so searching by function name is enough.

## 0. Notation and Configuration

| Symbol | Meaning | Current value |
|---|---|---|
| $B$ | Batch size (per device) | configuration item |
| $L$ | Sequence length | 2048 |
| $D$ | `d_model` | 1408 |
| $n_l$ | Number of layers | 20 |
| $H$ | Number of heads | 22 |
| $K$ | `key_dim = D/H` | 64 |
| $V$ | `value_dim` | 2816 |
| $V_h$ | `value_head_dim = V/H` | 128 |
| $V_v$ | Vocabulary size | 20000 |
| $C$ | chunk size | 128 |
| $d_{\text{old}}$ | `growth_old_dim` | 768 |

The input is a sequence of token ids $x_{1:L}\in\{0,\dots,V_v-1\}^L$. The output is the logits at
each position $\ell_{1:L}\in\mathbb{R}^{V_v}$ together with the scalar loss $\mathcal{L}$.
Code entry point: `RetNetForCausalLM.forward`; see the same-named subsection in
`01_function_reference.md`.

## 1. Forward Pass Overview

$$
\begin{aligned}
e_t &= E[x_t]\cdot s_e, \qquad s_e=\texttt{embed\_scale}\ (\text{default }\sqrt{D}) \\
h^{(0)}_t &= \mathrm{Dropout}(e_t) \\
\tilde h^{(l-1)} &= \mathrm{Norm}_1^{(l)}\big(h^{(l-1)}\big) \\
u^{(l)} &= W_O^{(l)}\Big(\mathrm{Dropout}\big(\mathrm{SiLU}(g^{(l)})\odot
          \mathrm{GroupNorm}(\mathrm{Ret}(q,k,v))\big)\Big) \\
h'^{(l)} &= h^{(l-1)} + u^{(l)} \\
\tilde h'^{(l)} &= \mathrm{Norm}_2^{(l)}\big(h'^{(l)}\big) \\
f^{(l)} &= \mathrm{FFN}^{(l)}\big(\tilde h'^{(l)}\big) \\
h^{(l)} &= h'^{(l)} + \mathrm{Dropout}\big(f^{(l)}\big) \\
h^{\text{final}} &= \mathrm{FinalNorm}\big(h^{(n_l)}\big) \\
\ell &= h^{\text{final}} E^{\top}
\end{aligned}
$$

$E\in\mathbb{R}^{V_v\times D}$ is shared with the output head (`tie_weights=True`).

> **Placement of dropout**: the order inside MSR is `Retention → GroupNorm → SiLU(g) gate →
> Dropout → out_proj`, that is, dropout acts **before out_proj** (the equation above applies
> `W_O` last); the residual sum `h' = h + u` has **no** dropout.
> The dropout on the FFN branch comes before the residual sum and acts on `f^{(l)}`. At eval
> time (dropout off) the two placements coincide; at training time they are different
> stochastic functions with different masks and gradients, so only this order describes the
> code. The authoritative sources are `modeling_retnet.py::MultiScaleRetention.forward` and
> `RetNetBlock._block_forward`.
> **Corresponding code**: `RetNetBlock._block_forward`, `RetNetForCausalLM._forward_hidden`;
> in `01_function_reference.md`, `RetNetBlock._block_forward` and
> `RetNetForCausalLM._forward_hidden`.

## 2. Embedding

The word embedding $E\in\mathbb{R}^{V_v\times D}$ is initialized with `nn.init.normal_(std=0.02)`;
the forward pass first multiplies by `embed_scale` and then applies dropout:

$$
e_t = E[x_t]\cdot s_e .
$$

`embed_scale` is inherited explicitly during growth (currently $\sqrt{768}$, not $\sqrt{1408}$),
because growth does not change the embedding scale of the old dimensions. The consequence for
the 640 **new** dimensions is not neutral: they are multiplied by $\sqrt{768}$ as well, not by
the $\sqrt{1408}$ a fresh width-1408 model would use. Today those columns are dead
($\gamma_{\text{new}}=0$ in `final_norm`, Section 9), so the difference is invisible; once a
growth recipe revives them, the new dimensions are under-scaled relative to a from-scratch
model of the same width. Code:
`RetNetForCausalLM.__init__` and `_forward_hidden`; see the same-named subsection in
`01_function_reference.md`.

> **Corresponding code**: `retnet_hf/modeling_retnet.py::RetNetForCausalLM.__init__` (the default
> value of `embed_scale` and its inheritance), `RetNetForCausalLM._forward_hidden`
> (`x = self.embedding(input_ids) * self.embed_scale` → dropout).
> In `01_function_reference.md` the two sections `RetNetForCausalLM.__init__` and
> `RetNetForCausalLM._forward_hidden` correspond.

## 3. Normalization

### 3.1 Plain Layers: LayerNorm

For a model that has never grown, $\mathrm{Norm}$ is a standard LayerNorm (pre-LN):

$$
\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\qquad
\mu=\frac1D\sum_i x_i,\ \ \sigma^2=\frac1D\sum_i (x_i-\mu)^2 .
$$

> **Corresponding code**: `RetNetBlock._norm` returns `nn.LayerNorm` when `use_growth_ln=False`;
> in `01_function_reference.md`, `RetNetBlock._norm`.

### 3.2 Grown Layers: GrowthLayerNorm

The current 0.5B weights have `use_growth_ln=True`, and normalization is split into two segments:

$$
\mathrm{GLN}(x)=
\Big[\ \mathrm{LN}_{d_{\text{old}}}(x_{1:d_{\text{old}}})\ \Big\|\
x_{d_{\text{old}}+1:D}\odot\gamma_{\text{new}}+\beta_{\text{new}}\ \Big]
$$

where $\gamma_{\text{new}},\beta_{\text{new}}\in\mathbb{R}^{D-d_{\text{old}}}$; **the new segment
is not normalized**, it only receives a per-channel affine transform. In this way the mean/variance
of the old segment is determined by the old dimensions alone, and width growth does not dilute the
normalization statistics of the old dimensions. Code: `GrowthLayerNorm.forward`; in
`01_function_reference.md`, `GrowthLayerNorm.__init__` / `GrowthLayerNorm.forward`.

The motivation for function preservation comes from the width transformation of Net2Net (old
weights placed in the top-left corner and scaled by the number of copies) [1]3 (§2.3), the width
morphism of Network Morphism (zero on one side only, random on the other) [2]6 (§3.4.1), and the
FPI of bert2BERT (copy and scale; LayerNorm parameters are copied rather than zeroed) [3]4
(§3.3.1). The risk of zero-initializing one side is documented: StackBERT points out that
"setting the feed-forward layers close to zero and initializing the attention layers randomly"
does preserve the function, yet "most parameters in the self-attention layers are never trained"
[4]2 (§2); ReZero shows that a zero-initialized scalar gate is still learnable precisely because
it is a **learnable scalar** and not a two-sided zero [5]3 (§3); Fixup, arguing from variance
preservation, requires the residual branch to be initialized scaled by depth [6]4 (§3). In the
current weights of this project $\gamma_{\text{new}}$ is all zero (measured over 41 tensors), so
the multiplicative gate on the new segment is closed. The new segment is **not** identically zero
everywhere: $\beta_{\text{new}}$ is non-zero for 256 channels in `blocks.18/19.norm1` and `norm2`
(1,024 entries total), so those two layers see a learned constant on the new segment. Elsewhere
$\gamma_{\text{new}}=\beta_{\text{new}}=0$ and the segment is zero. This distinction matters for
the "effective width" of Section 9.

The implemented growth recipe is a **modified FPI / Network Morphism hybrid**, not exact FPI.
`grow_500m.fill` copies the old weights into the top-left corner, zeros the new **columns** and
randomises the new **rows** — Network Morphism's "zero one side, random the other", not
Net2Net's copy-with-scaling. `grow_norm` copies `ln_old.weight/bias`, but it resets the **whole**
second segment (including the part the source already had): `gamma_new` to `BLOCK_GATE=1.0` in the
blocks and `FINAL_GATE=0.0` at `final_norm`, and `beta_new` to 0. The source's learned
second-segment gates are deliberately not inherited. Function preservation comes from the zero
new **columns** plus the zero final gate (which blocks the re-randomised embedding columns); the
block gate of 1.0 is what lets the new columns receive gradient and heal. It therefore requires
a source produced by the same recipe whose new columns are still zero, not merely a source with
specific gates; a source trained away from that can fail the `--verify` logit comparison and is
refused (`rc=2`) instead of silently producing an incomparable model. For v21 all `gamma_new`
are 0, so the reset is what both preserves the function and revives the dimensions.

> **Corresponding code**: `retnet_hf/modeling_retnet.py::GrowthLayerNorm.__init__` (the definitions
> of `ln_old`, `gamma_new`, `beta_new`), `GrowthLayerNorm.forward`
> (`new = x[..., old:] * self.gamma_new + self.beta_new`), `RetNetBlock._norm` (the
> `use_growth_ln` branch).
> In `01_function_reference.md`, `GrowthLayerNorm.__init__`, `GrowthLayerNorm.forward` and
> `RetNetBlock._norm` correspond.

## 4. Retention (MSR)

### 4.1 Projections and Scaling

$$
q = W_Q\,\tilde h,\quad k = W_K\,\tilde h,\quad v = W_V\,\tilde h,\quad g = W_G\,\tilde h,
$$

where $W_Q,W_K\in\mathbb{R}^{D\times D}$ and $W_V,W_G\in\mathbb{R}^{V\times D}$, all without
bias; $q,k$ are reshaped to $[B,H,L,K]$, $v$ to $[B,H,L,V_h]$, and $g$ to $[B,L,V]$.
$k$ is first multiplied by $K^{-1/2}$:

$$
k \leftarrow k\cdot K^{-1/2}.
$$

> **Corresponding code**: `MultiScaleRetention.__init__`, `_project_and_rotate`;
> see the same-named subsections in `01_function_reference.md`.

### 4.2 xPos: Rotary Positional Encoding with Decay

For every head, every position $t$ and every dimension pair $(2i,2i+1)$, define the frequency

$$
\theta_{t,i}=t\cdot 10000^{-i/(K/2-1)},\qquad i=0,\dots,K/2-1 .
$$

This is the implemented form: `inv_freq = 1.0 / (10000.0 ** torch.linspace(0.0, 1.0,
steps=K // 2))` (`MultiScaleRetention.__init__`), so the exponent is `i/(K/2-1)`, not
`i/(K/2)`; the frequencies are evenly spaced in log space from `1` to `1e-4` (`K=64` gives
32 frequencies, the smallest `1e-4`). For `K=2` the single `linspace` step is `0`, i.e.
frequency `1`.

The rotation operator maps two adjacent dimensions to $R(\theta)(a,b)=(-b,a)$, hence

$$
\mathrm{xPos}(x)_t = x_t\odot\cos\theta_t + R(\theta_t)\,x_t\odot\sin\theta_t ,
$$

and the transform is applied to both $q$ and $k$ (to $k$ after the scaling). Code:
`rotate_every_two`, `theta_shift`, `MultiScaleRetention._rotations`; see the same-named
subsections in `01_function_reference.md`. The construction requires $K$ to be **even**:
`rotate_every_two` rotates adjacent dimension pairs, and `MultiScaleRetention.__init__` rejects
an odd $K$ at construction time instead of failing at the first forward with a shape error
(math audit F14).
This form comes from xPos: the rotation makes the inner product depend only on the relative angle,
and the exponential decay keeps long-range inner products stable [7]3 (§3.2); the original RetNet
paper likewise adopts xPos [8]3 (§2.1). What is implemented is **RetNet's scalar-decay xPos**
(RoPE rotation plus one scalar $\gamma_h$ per head in $D$), not xPos's full form: xPos Eq. (10)
applies a **per-dimension** length scaling $\zeta_i^{\,n}$ to $q$ and $\zeta_i^{-n}$ to $k$, while
RetNet Eq. (4) collapses the decay to a scalar and the code follows RetNet. The product
$qk^{\top}\odot D$ is therefore the scalar-decay special case, not a per-dimension
extrapolation.

> **Corresponding code**: `retnet_hf/modeling_retnet.py::rotate_every_two` (two adjacent dimensions
> → `(-x1, x0)`), `theta_shift` (`x·cos + rotate(x)·sin`), `MultiScaleRetention._rotations`
> (`inv_freq` and the sin/cos tables).
> In `01_function_reference.md`, `rotate_every_two`, `theta_shift` and
> `MultiScaleRetention._rotations` correspond.

### 4.3 Multi-Scale Decay

One scalar per **layer and head** $\gamma_{l,h}$, with initial value

$$
\gamma_{l,h} = 1-2^{-5-h},\qquad h=0,\dots,H-1,
$$

which yields a geometric series of half-lives from short to long. In the original RetNet
$\gamma$ is fixed **and shared across layers** [8]4 (§2.2); this project makes it a learnable
parameter per layer (`use_gla=True`), so there are $n_l\times H = 20\times22 = 440$ scalars, not
one per head. The per-layer parameter is more expressive, but it is a deviation from RetNet's
shared-decay regularisation and is not described by the $\gamma_h$ notation alone:

$$
\gamma_{l,h} \in (0,1]\ \text{(an `nn.Parameter` per layer, initialised to }1-2^{-5-h}\text{)}.
$$

**The flag name `use_gla` is a misnomer.** This is *RetNet with a learnable global decay*, not
GLA. GLA defines an **input-dependent** gate
$\alpha_t=\sigma(x_t W_{\alpha1}W_{\alpha2})$ and
$S_t=\mathrm{Diag}(\alpha_t)S_{t-1}+k_t^{\top}v_t$ [9]4 (§4.1, Eq. 3). Here
$S_t=\gamma_{l,h}S_{t-1}+k_t^{\top}v_t$ with a scalar per head: the decay can adapt over training
but cannot forget per token or per content, and the closed-form constant-$\gamma$ scan of §4.5
stays valid. GLA is cited only as the motivation for *considering* data-dependent gates; there is
no cost-free way to obtain its data dependence, and the current code is not a GLA implementation.
The parameter name and `config.use_gla` are retained for checkpoint compatibility.

$\gamma$ is a raw `nn.Parameter`, so its domain is enforced at start-up: `_preflight` rejects any
value $\le 0$ (where $\log 0$ turns the mask into NaN) or $>1$ (where $D_{nm}=\gamma^{n-m}$
**grows** with distance and the closed-form scan can overflow). The current checkpoint satisfies
the domain (440 values, min 0.1057, max 0.9989, median 0.5656).
> **Corresponding code**: `MultiScaleRetention.__init__`; see the same-named subsection in
> `01_function_reference.md`.

Define the decay matrix (for $n\ge m$)

$$
D_{nm}=\gamma_h^{\,n-m},\qquad D_{nm}=0\ (n<m).
$$

> **Corresponding code**: `retnet_hf/modeling_retnet.py::MultiScaleRetention._decay_mask` (the `D`
> mask of the parallel path), `MultiScaleRetention._chunkwise_retention` (the intra-chunk
> `inner_mask` and the cross-chunk `gamma^{t+1}`).
> In `01_function_reference.md`, `MultiScaleRetention._decay_mask` and
> `MultiScaleRetention._chunkwise_retention` correspond.

### 4.4 Three Equivalent Representations

**Parallel** (prefill / the `mode="parallel"` path, `_parallel_retention`):

$$
o_t=\sum_{m\le t}\big(q_t^{\top}k_m\big)\,D_{tm}\,v_m
\;+\;\gamma_h^{\,t+1}\,q_t\,S_{-1}\quad(\text{only when a past state }S_{-1}\text{ is supplied}).
$$

The second term matters: the code's public API accepts a past state in every mode. Before
2026-10-24 `_parallel_retention` silently dropped it, so
`_forward_hidden(..., mode="parallel", states=s)` with $s\ne0$ computed a different function from
chunkwise (measured max $|\Delta|=0.2989$; with $s=0$ the difference is 0). The cross term is the
same one the chunked path uses, so all three paths now agree for any state.

**Recurrent** (per-token decoding, `_recurrent_retention`):

$$
S_t=\gamma_h S_{t-1}+k_t^{\top}v_t,\qquad o_t=q_t S_t,\qquad S_0=0,
$$

where $S_t\in\mathbb{R}^{K\times V_h}$.

**Chunked** (the launcher's training path: `run_task.py` sets `mode=chunkwise`; running `train.py`
directly still defaults to `parallel`), `_chunkwise_retention`: the length $L$ is cut into
$n_c=L/C$ chunks, and within chunk $i$ the positions are $t=0..C-1$:

$$
\begin{aligned}
S_i &= \gamma_h^{C} S_{i-1} + \sum_{j=0}^{C-1}\gamma_h^{C-1-j}\,k_{i,j}^{\top}v_{i,j},\\
o_{i,t} &= \underbrace{\sum_{s\le t}\gamma_h^{\,t-s}q_{i,t}^{\top}k_{i,s}\,v_{i,s}}_{\text{intra-chunk}}
+ \underbrace{\gamma_h^{\,t+1}q_{i,t}\,S_{i-1}}_{\text{inter-chunk}} .
\end{aligned}
$$

All three paths share the same set of weights and the same $\gamma$. Code:
`MultiScaleRetention.forward` dispatches on `mode`; in `01_function_reference.md`,
`_parallel_retention`, `_recurrent_retention`, `_chunkwise_retention` and `forward` correspond.

**Omitted score normalisations (numerical, not mathematical).** RetNet Eq. (5) also scales the
parallel scores by $D/\sqrt{\sum D}$ and $R/\max(|\sum R|,1)$. The code keeps only the
$k\cdot K^{-1/2}$ scaling; the other two were removed so that parallel and chunkwise compute the
same function (E16). Because GroupNorm normalises each head group separately, a per-row/per-head
scalar cancels exactly (Appendix A.4), so dropping them is mathematically a no-op; what is lost
is numerical stabilisation at low precision and long $L$. That is a tradeoff, and it is stated
here rather than left implicit.
The chunked form agrees with the causal chunking of linear attention [10]3-4 (§3.2–§3.3); the
chunked form of GLA is given in [9]5 (§4.2); the original RetNet paper gives this representation
[8]4 (§2.2).

> **Corresponding code**: `retnet_hf/modeling_retnet.py::MultiScaleRetention._parallel_retention`,
> `._recurrent_retention`, `._chunkwise_retention`, `.forward` (dispatch on `mode`).
> In `01_function_reference.md` these four same-named subsections correspond; among them
> `_chunkwise_retention` is mathematically equivalent to `retention_fast.chunkwise_batched`.

### 4.5 Closed-Form Scan Used in Training

`retention_fast.chunkwise_batched` does not recurse chunk by chunk; it computes the states
preceding all chunks in one go. Let
$U_i=k_i^{\top}\big(v_i\odot\gamma_h^{C-1-j}\big)\in\mathbb{R}^{K\times V_h}$ be the state
contribution of chunk $i$ **measured at the end of chunk $i$**. To carry it to the start of chunk
$j>i$ one must decay it across the $j-i-1$ whole chunks in between, i.e. by
$(\gamma_h^{C})^{j-i-1}$; this is where the factor $C$ lives, and omitting it (as an earlier
version of this document did) gives a formula the code does not implement:

$$
S_{\text{prev}}[i]=\gamma_h^{iC}S_0+\sum_{j<i}\big(\gamma_h^{C}\big)^{i-1-j}U_j ,
$$

written in matrix form: $T[h,i,j]=(\gamma_h^{C})^{\,i-1-j}$ (for $i>j$, otherwise 0),

$$
S_{\text{all}}=T\,U_{\text{flat}}+\mathrm{diag}\big(\gamma_h^{iC}\big)S_0 ,
\qquad S_{\text{prev}}=S_{\text{all}}[:n_c],\quad S_{\text{new}}=S_{\text{all}}[n_c].
$$

Then the intra-chunk and cross-chunk terms are computed:

$$
o=\big(qk^{\top}\odot D^{\text{inner}}\big)v+\big(q\odot\gamma_h^{\,j+1}\big)S_{\text{prev}} .
$$

> **Corresponding code**: `chunkwise_batched`; see the same-named subsection in
> `01_function_reference.md`. It is mathematically equivalent to `_chunkwise_retention`; the only
> difference is "one batched matrix multiplication" versus "a loop over chunks".

### 4.6 Output Gate and GroupNorm

$$
y=\mathrm{GroupNorm}_{H}\Big(\big\|_{h=1}^{H}\mathrm{head}_h\Big),\qquad
o=W_O\Big(\mathrm{Dropout}\big(\mathrm{SiLU}(g)\odot y\big)\Big).
$$

$W_O\in\mathbb{R}^{D\times V}$. $\mathrm{GroupNorm}_H$ means grouping by head (each group has
$V_h$ channels), with every group normalized separately; $\mathrm{SiLU}(x)=x\,\sigma(x)$, i.e.
swish. Dropout is applied to the gated, normalised MSR output **before** $W_O$, matching
`MultiScaleRetention.forward`; §1 and §4.6 therefore state the same function. (The earlier
version of this document drew dropout after $W_O$, which is a different training-time function;
the prose note in §1 was right and the equation was wrong.)
> **Corresponding code**: `_head_group_norm`, `MultiScaleRetention.forward`; see the same-named
> subsections in `01_function_reference.md`.
The definition of grouped normalization in GroupNorm is given in §3 of the original paper [11]3
(§3); the MSR output gate of RetNet is given in [8]4 (§2.2, Eq. (8)).

## 5. Feed-Forward Network

The default is a two-layer MLP (`use_swiglu=False`):

$$
\mathrm{FFN}(z)=W_2\,\mathrm{GELU}(W_1 z),\qquad
W_1\in\mathbb{R}^{F\times D},\ W_2\in\mathbb{R}^{D\times F},\ F=2816 .
$$

The optional SwiGLU branch (not enabled by the current weights):

$$
\mathrm{FFN}_{\text{swi}}(z)=W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}z)\odot W_{\text{up}}z\big).
$$

> **Corresponding code**: `RetNetBlock.__init__` and `_block_forward`; see the same-named
> subsection in `01_function_reference.md`.
SwiGLU comes from the comparative experiments on GLU variants, outperforming the GELU baseline at
an equal parameter count [12]1-2 (§2).

## 6. Output Head

The final hidden state first passes through `FinalNorm`, then shares weights with the word
embedding:

$$
\ell_t = h^{\text{final}}_t E^{\top}\in\mathbb{R}^{V_v},\qquad E=\text{embedding.weight}.
$$

> **Corresponding code**: `tie_weights` in `RetNetForCausalLM.__init__` and `_forward_hidden`;
> in `01_function_reference.md`, `RetNetForCausalLM.__init__`, `tie_weights` and
> `_forward_hidden` correspond.

## 7. Loss Function

### 7.1 Definition

Each target position $t$ carries a weight code $w_t$ (supplied by the data packet, see Section 8):

$$
w_t=\begin{cases}
0, & \text{wcode}=0\ (\text{pad})\\
1, & \text{wcode}=1\ (\text{reply})\\
p, & \text{wcode}=2\ (\text{prompt}),\ p=\texttt{prompt\_loss\_weight}=0.1\\
1, & \text{wcode}=3\ (\text{plain})
\end{cases}
$$

Per-token cross entropy and total loss:

$$
\mathrm{CE}_t=-\log\frac{\exp(\ell_{t,y_t})}{\sum_{v}\exp(\ell_{t,v})},\qquad
\mathcal{L}=\frac{\sum_{t} w_t\,\mathrm{CE}_t}{\max\big(\sum_t w_t,\,1\big)} .
$$

> **Corresponding code**: the non-fused branch of `RetNetForCausalLM.forward` calls
> `_chunked_weighted_ce`; in `01_function_reference.md`, `RetNetForCausalLM.forward` and
> `_chunked_weighted_ce` correspond.
> Note that $\mathrm{CE}$ is computed in fp32 (`logits[s:e].float()`), while the logits themselves
> may be bf16.

### 7.2 Chunked Computation (Default Path)

`_chunked_weighted_ce` splits the $B\cdot L$ positions into chunks according to a **byte budget**:
the number of tokens per chunk is derived from $\lfloor \texttt{chunk\_bytes}/(4V_v)\rfloor$
(64 MB by default; 838 tokens/chunk when $V_v=20000$), and $\mathrm{CE}$ is computed chunk by
chunk while the numerator and denominator are accumulated:

$$
\mathcal{L}=\frac{\sum_{c}\sum_{t\in c} w_t\,\mathrm{CE}_t}{\sum_c\sum_{t\in c} w_t}.
$$

This is mathematically exactly equal to computing over the whole segment, **and it really does
bring peak memory down to roughly the order of `chunk_bytes`**: with $B=16,L=2048,V_v=20000$ it
splits into 40 chunks, and each chunk materializes only $838\times V_v\times 4\approx 67$ MB
instead of the whole segment's $32768\times V_v\times 4\approx 2.6$ GB.
(The old implementation hard-coded the chunk size to 262144 tokens; that shape yields a single
chunk, which amounts to no chunking at all.)
> **Corresponding code**: `_chunked_weighted_ce` and `ce_chunk_tokens`; see the same-named
> subsection in `01_function_reference.md`.

### 7.3 Fused Path (Optional)

When the environment variable `RETNET_FUSED_CE=1` is set, the code takes
`fused_linear_cross_entropy`: the forward pass computes logits chunk by chunk and saves only
`logsumexp` and the target logit; the backward pass recomputes logits chunk by chunk and derives
$\mathrm{softmax}-\mathrm{onehot}$, so the $[N,V_v]$ tensor is never stored at all.

> **A one-line detail that was wrong until 2026-10-24.** The target entry must be
> **subtracted from**, i.e. $p_y\leftarrow p_y-1$. The old code wrote
> `p.scatter_(1, target, -1.0)`, which *replaces* $p_y$ with $-1$ instead of subtracting one, so
> the target-entry gradient was $-1$ instead of $p_y-1$ — off by $+p_y$. The forward loss is
> unaffected (it uses $\mathrm{lse}-z_y$, never $p$), which is why the bug survived a
> loss-equivalence test; it biased every `RETNET_FUSED_CE=1` training step. `tests/test_fused_ce.py`
> now compares the fused loss **and both gradients** against `F.cross_entropy`, including the
> model's real forward/backward path with the environment switch on.
> The loss definition is exactly the same as in 7.1; code: `FusedLinearCrossEntropy` in `fused_ce.py`;
in `01_function_reference.md`, `_fused_forward`, `_fused_backward`,
`FusedLinearCrossEntropy.forward/backward` correspond.

> **Corresponding code**: `retnet_hf/fused_ce.py::_fused_forward` (chunked computation of
> `logsumexp` and the target logit), `_fused_backward` (chunked recomputation of
> `softmax-onehot`), `FusedLinearCrossEntropy.forward` / `.backward`,
> `fused_linear_cross_entropy` (the functional entry point). The same-named subsections in
> `01_function_reference.md` correspond.

## 8. Mathematical Form of the Data

### 8.1 packed Packet

Each sample is a row $r\in\mathbb{Z}^{L+1}$ together with a weight code $c\in\mathbb{Z}^{L+1}$:

$$
\text{input}_t=r_t,\qquad \text{label}_t=r_{t+1},\qquad w_t=c_{t+1},\quad t=0,\dots,L-1 .
$$

That is, the input and the label are offset by one position, and the weight code is shifted along
with them (the weight describes "how much weight to use when predicting this label").
> **Corresponding code**: `PackedChatDataset.__getitem__`, `_PackedStage.row`; see the same-named
> subsections in `01_function_reference.md`.

### 8.2 flat Packet

A flat shard is a one-dimensional token stream, split into rows by `seq_len+1`:

$$
r^{(k)}_t = \text{stream}[k\,(L+1)+t],\qquad w_t\equiv w_{\text{stage}},
$$

where $w_{\text{stage}}$ is the plan stage's `weight` (default 1). The earlier statement
"$w_t\equiv1$ for flat" became false when the flat branch started honouring `weight` (P2-2):
`_FlatStage.__init__(..., weight=1, ...)` fills `_wc` with that value and
`StagePackedDataset._stage` passes the plan's `weight`.

The current `_FlatStage` checks on open whether eos (id=2) exists in the shard, and refuses if it
does not. The check reads up to 2M tokens **spread across evenly spaced windows in each shard**
(8 windows per shard by default), not "the first 2M tokens": with prefix-only sampling a shard
whose eos appears late was falsely refused (math audit F13). Code: `_FlatStage.row`,
`_check_boundaries`; see the same-named subsections in `01_function_reference.md`.

> **Corresponding code**: `retnet_hf/data.py::_FlatStage.row` (slices by `width = seq_len+1`,
> `_wc` is the stage weight), `_FlatStage._check_boundaries` (8 evenly spaced windows per shard,
> eos=2).
> In `01_function_reference.md`, `_FlatStage.row` and `_FlatStage._check_boundaries` correspond.

## 9. Actual Mathematical State of the Current Weights

The equations above describe **what the code is capable of**. The 0.5B weights on disk
(`checkpoints/retnet_500m_v21_export`, re-measured on 2026-10-24) are a degenerate instance, and
the earlier version of this section confused *weight-count widths* with *functional widths*.
The measured facts are:

| Quantity | Measured value |
|---|---|
| total parameters | 504,179,896 |
| exactly zero | 338,196,736 (**67.0786 %**) |
| non-zero | 165,983,160 |
| elements with no non-zero gradient at step 1 | 325,421,504 (64.5447 %) |
| ... of which zero-weight (known dead) | 325,396,736 |
| ... of which **non-zero weight but dead** (unexplained) | **24,768 (0.0049 %)** |
| `gamma_new` tensors | 41 × 640, **all exactly 0** |
| `beta_new` non-zero entries | **1,024**, only in `blocks.18/19.norm1/norm2` (256 each) |
| per-layer `msr.gamma` | 440 values, min 0.1057 / median 0.5656 / max 0.9989 |
| `embedding` non-zero columns | 768 |
| `out_proj` non-zero rows, every layer | 768 |
| q/k non-zero rows (and columns), layers 0–17 | 768 / 768 |
| q/k non-zero rows (and columns), layers 18–19 | 1024 / 1024 |
| v/g/ffn0 non-zero rows, layers 0–17 | 1536 |
| v/g/ffn0 non-zero rows, layers 18–19 | 2048 |
| out_proj/ffn2 non-zero columns, layers 0–17 | 1536 |
| out_proj/ffn2 non-zero columns, layers 18–19 | 2048 |
| **effective q/k heads** | **12** (layers 0–17), **16** (layers 18–19) — not 22 |
| **effective value heads** | **12** (layers 0–17), **16** (layers 18–19) |

The dead-gradient rows were measured with one 1×128 random batch through the real checkpoint
(CPU, chunkwise, `RETNET_FUSED_CE` off); the head/width rows are weight statistics and do not
depend on the batch.

What those numbers do **not** say:

- The **residual stream is 768 wide in every layer**: `embedding` has 768 non-zero columns and
  every `out_proj` has 768 non-zero rows, so the residual additions never carry dimensions
  768–1407.
- The **MSR/FFN input width is 768 in layers 0–17 but 1024 in layers 18–19**, and not because the
  residual carries the new dims. $\gamma_{\text{new}}=0$ everywhere, but $\beta_{\text{new}}$ is
  **non-zero for 256 channels** in `blocks.18/19.norm1` and `norm2` (1,024 entries in total).
  The new segment of those normalisations is therefore the learned constant $\beta_{\text{new}}$,
  not zero: `blocks.18.norm1` emits a new segment with max $|\cdot|=0.0287$ on a real batch.
- The **4,194,304 q/k/v/g/ffn0 input columns 768–1023 in layers 18–19 are therefore *not*
  unused**, contrary to the first version of this section (and to the math audit's F4): they
  multiply the non-zero $\beta$ constant and receive gradient. On the same batch, 163,840 of the
  262,144 non-zero weights in `blocks.18.msr.q_proj[:,768:1024]` had a non-zero gradient. The
  earlier "functional-active ≈161.8 M" estimate was derived by subtracting them and is withdrawn;
  the non-zero count 165,983,160 stands on its own.
- The **"18×d768 + 2×d1024"** phrasing describes q/k **weight** width, not the residual width.
- The **unexplained dead-gradient mass is 24,768 elements**, all of it the per-head `msr.gamma`
  (192 values) and `group_norm.weight` channels (24,576 values) belonging to **value heads that
  are outside the live width** (10 dead heads in layers 0–17, 6 in layers 18–19). Those weights
  are non-zero but no input can reach them. This is exactly the class of defect the old
  per-parameter check could not see: the tensor has live elements, so it was counted alive. An
  exact element-wise alive-mask probe (union of `(grad != 0)` over the step, intersected with
  `(p != 0)`) returns the same 24,768, so the per-parameter allowance is not hiding anything on
  this checkpoint.
- **12,800,000 zero weights do receive a non-zero gradient** (338,196,736 − 325,396,736), so
  "67 % of the weights are zero" is not the same statement as "67 % are dead".

This is a consequence of the growth initialisation, not of the equations; its mathematical root
is the zero-initialisation boundary discussed in Section 3.2 [4]2 (§2). It also explains why two
different liveness proxies can both report "live": `live_param_ratio` counts **weight**
non-zeros, while `GradCoverageCallback` counts elements with **no gradient** and subtracts the
known zero-weight mass. For this checkpoint the unexplained dead share is 0.0049 %, which is
reported but far below the default 2 % `--dead_grad_tol`; a freshly frozen non-zero tensor would
be added on top and can trip it.
For item-by-item localisation see E01–E08 in `docs/00_error_table.md`, and for the change list
see `docs/03_architecture_changes.md`.

> **Corresponding code**: `retnet_hf/train.py::live_param_ratio` (per-tensor count of
> `(p != 0).sum()`), `_preflight` (prints the ratio and the gamma distribution; refuses when the
> ratio is below 95 % unless `--allow_dead_params` or a recorded `ratio_ref` baseline admits it,
> and refuses gamma outside `(0,1]`).
> In `01_function_reference.md`, `live_param_ratio` and `_preflight` correspond; the measured
> values are in E08 of `00_error_table.md` and in the `test_live_params.py` discussion of
> `01_function_reference.md`.

## 10. Training Objective (Minimal Set Relevant to Model Mathematics)

- Optimizer: the shipped v21 task config (`configs/tasks/v21_resume.json`) sets
  `optim: adamw_bnb_8bit` (8-bit AdamW); the code default is HF's `adamw_torch`, because
  `run_task.DEFAULTS["optim"] = None` and `--optim` is forwarded only when the task JSON sets it.
  The v22 rescue task configs (`configs/tasks/v22_*.json`) omit `optim`, so a v22 run uses
  `adamw_torch` unless the field is added. Weight decay is $0.1$, but **all 1-D parameters are not
  decayed** (`--no_decay_1d` is on by default), including $\gamma$ and the scale of each norm;
- Learning rate: warmup + cosine down to `min_lr`; the plan file can be hot-edited (a change of
  the total step count that makes the LR jump upwards is rejected by default);
- Precision: bf16 autocast, with the loss computed in fp32;
- Gradient clipping: $\|\nabla\|_2\le 1.0$;
- Token budget: the compute-optimal ratio of Chinchilla is used as the reference (model and tokens
  scaled in proportion) [13]4 (§3).

These are training settings, not the model definition; they are listed because whether $\gamma$ is
decayed directly changes the $\gamma_h$ trajectory of Section 4.3.

> **Corresponding code**: `retnet_hf/train.py::main` (`optim`, `lr_scheduler_type`,
> `weight_decay`, `max_grad_norm`, `bf16` of `TrainingArguments`),
> `CompileSafeTrainer.get_decay_parameter_names` (when `_no_decay_1d=True`, moves all 1-D
> parameters out of decay); the LR-rejection logic for plan hot-edits is in
> `retnet_hf/plan.py::should_accept_reschedule`, and **plan.py is not among the 7 files covered by
> `01_function_reference.md`**, its code block is given in E18 of `00F1_fix_matrix.md`.
> In `01_function_reference.md`, `main` and
> `CompileSafeTrainer.get_decay_parameter_names` correspond.

---

## References

[1] CHEN T, GOODFELLOW I, SHLENS J. Net2Net: accelerating learning via knowledge transfer[EB/OL]. (2015)[2026-10-23]. https://arxiv.org/abs/1511.05641. (local: `Papers/07_Net2Net_1511.05641.pdf`)

[2] WEI T, WANG C, RUI Y, et al. Network morphism[EB/OL]. (2016)[2026-10-23]. https://arxiv.org/abs/1603.01670. (local: `Papers/08_Network-Morphism_1603.01670.pdf`)

[3] CHEN C, YIN Y, SHANG L, et al. bert2BERT: towards reusable pretrained language models[EB/OL]. (2021)[2026-10-23]. https://arxiv.org/abs/2110.07143. (local: `Papers/09_bert2BERT_2110.07143.pdf`)

[4] GONG L, HE D, LI Z, et al. Efficient training of BERT by progressively stacking[C]//Proceedings of the 36th International Conference on Machine Learning. PMLR, 2019: 2337-2346. (local: `Papers/10_StackBERT_PMLR-v97-gong19a.pdf`)

[5] BACHLECHNER T, MAJUMDER B P, MAO H H, et al. ReZero is all you need: fast convergence at large depth[EB/OL]. (2020)[2026-10-23]. https://arxiv.org/abs/2003.04887. (local: `Papers/13_ReZero_2003.04887.pdf`)

[6] ZHANG H, DAUPHIN Y N, MA T. Fixup initialization: residual learning without normalization[EB/OL]. (2019)[2026-10-23]. https://arxiv.org/abs/1901.09321. (local: `Papers/14_Fixup_1901.09321.pdf`)

[7] SUN Y, DONG L, PATRA B, et al. A length-extrapolatable transformer[EB/OL]. (2022)[2026-10-23]. https://arxiv.org/abs/2212.10554. (local: `Papers/02_Length-Extrapolatable-Transformer_2212.10554.pdf`)

[8] SUN Y, DONG L, HUANG S, et al. Retentive network: a successor to transformer for large language models[EB/OL]. (2023)[2026-10-23]. https://arxiv.org/abs/2307.08621. (local: `Papers/01_Retentive-Network_2307.08621.pdf`)

[9] YANG S, WANG B, SHEN Y, et al. Gated linear attention transformers with hardware-efficient training[EB/OL]. (2023)[2026-10-23]. https://arxiv.org/abs/2312.06635. (local: `Papers/03_Gated-Linear-Attention_2312.06635.pdf`)

[10] KATHAROPOULOS A, VYAS A, PAPPAS N, et al. Transformers are RNNs: fast autoregressive transformers with linear attention[EB/OL]. (2020)[2026-10-23]. https://arxiv.org/abs/2006.16236. (local: `Papers/04_Transformers-are-RNNs_2006.16236.pdf`)

[11] WU Y, HE K. Group normalization[EB/OL]. (2018)[2026-10-23]. https://arxiv.org/abs/1803.08494. (local: `Papers/05_Group-Normalization_1803.08494.pdf`)

[12] SHAZEER N. GLU variants improve transformer[EB/OL]. (2020)[2026-10-23]. https://arxiv.org/abs/2002.05202. (local: `Papers/06_GLU-Variants_2002.05202.pdf`)

[13] HOFFMANN J, BORGEAUD S, MENSCH A, et al. Training compute-optimal large language models[EB/OL]. (2022)[2026-10-23]. https://arxiv.org/abs/2203.15556. (local: `Papers/15_Chinchilla_2203.15556.pdf`)

---

## Appendix: Number Cross-Reference with `03_architecture_changes.md` / `Papers/`

| This document | `03_architecture_changes.md` | Papers | Paper |
|---|---|---|---|
| [1] | [3] | 07 | Net2Net |
| [2] | [4] | 08 | Network Morphism |
| [3] | [5] | 09 | bert2BERT |
| [4] | [6] | 10 | StackBERT |
| [5] | [7] | 13 | ReZero |
| [6] | [8] | 14 | Fixup |
| [7] | [12] | 02 | xPos |
| [8] | [1] | 01 | RetNet |
| [9] | [2] | 03 | GLA |
| [10] | [11] | 04 | Transformers are RNNs |
| [11] | [13] | 05 | GroupNorm |
| [12] | [14] | 06 | GLU Variants |
| [13] | [15] | 15 | Chinchilla |
