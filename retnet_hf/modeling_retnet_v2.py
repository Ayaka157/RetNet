"""Modernized RetNet-v2 (SWA-RetNet): Multi-Scale Gated Delta-Retention + Local SWA.

Unified high-speed + portable implementation:
- Identical parameter names / state_dict across Linux CUDA (FLA + FlexAttention + Liger)
  and Windows / CPU pure-PyTorch fallback.
- ~80% layers: Multi-Scale Gated Delta-Retention (fused qkvg_proj, ShortConv1d k=4 + SiLU,
  L2-normalized Q/K, FP32 data-dependent alpha_t initialized to RetNet's multi-scale
  gamma_h = 1 - 2^(-5-h), FP32 beta_t in (0, 2), gated head RMSNorm output).
- ~20% layers: Local Sliding-Window GQA Attention (W=512, QK-RMSNorm, RoPE) with
  compiled FlexAttention (64x64 blocks) during training and strict O(1) ring-buffer
  KV cache during incremental decoding.
- Modern backbone: Pre-RMSNorm, fused SwiGLU (gu_proj + down_proj), tied 32k embeddings,
  GPT-2/LLaMA residual output scaling 0.02 / sqrt(2 * num_layers).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .delta_kernel import gated_delta_chunkwise, gated_delta_recurrent, l2_norm
except ImportError:
    from delta_kernel import gated_delta_chunkwise, gated_delta_recurrent, l2_norm

# Optional high-speed Triton / Liger backends (auto-detected on Linux CUDA)
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
    from fla.modules.fused_norm_gate import rms_norm_gated as _fla_rms_norm_gated
    HAS_FLA = True
except Exception:
    _fla_chunk_gdr = None
    _fla_rms_norm_gated = None
    HAS_FLA = False

try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction as _LigerRMSNormFn
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction as _LigerSiLUMulFn
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _LigerFusedCE
    HAS_LIGER = True
except Exception:
    _LigerRMSNormFn = None
    _LigerSiLUMulFn = None
    _LigerFusedCE = None
    HAS_LIGER = False

try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention
    from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
    HAS_FLEX = True
except Exception:
    _flex_attention = None
    _create_block_mask = None
    HAS_FLEX = False

_FLEX_COMPILED = None
_FLEX_MASK_CACHE: Dict[Tuple[int, int, str], object] = {}
_FLEX_KOPTS = {
    "BLOCK_M": 64, "BLOCK_N": 64,
    "BLOCK_M1": 32, "BLOCK_N1": 64,
    "BLOCK_M2": 64, "BLOCK_N2": 32,
}


def _get_flex_swa(seq_len: int, window: int, device: torch.device):
    global _FLEX_COMPILED
    if _FLEX_COMPILED is None:
        _FLEX_COMPILED = torch.compile(_flex_attention)
    key = (seq_len, window, str(device))
    if key not in _FLEX_MASK_CACHE:
        w = int(window)

        def swa_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)

        _FLEX_MASK_CACHE[key] = _create_block_mask(
            swa_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device
        )
    return _FLEX_COMPILED, _FLEX_MASK_CACHE[key]


class RetNetV2Config(PretrainedConfig):
    model_type = "retnet_v2"

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 1280,
        num_layers: int = 24,
        num_heads: int = 10,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        value_head_dim: int = 128,
        ffn_dim: int = 3200,
        swa_layers: Optional[List[int]] = None,
        swa_window: int = 512,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        rope_base: float = 100000.0,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
        tie_weights: bool = True,
        z_loss_weight: float = 0.0,
        use_fla: bool = False,
        use_liger: bool = False,
        use_flex_swa: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.value_head_dim = int(value_head_dim)
        self.ffn_dim = int(ffn_dim)
        if swa_layers is None:
            swa_layers = [4, 9, 14, 19, 23] if self.num_layers == 24 else []
        self.swa_layers = [int(i) for i in swa_layers]
        self.swa_window = int(swa_window)
        self.conv_kernel = int(conv_kernel)
        self.chunk_size = int(chunk_size)
        self.rope_base = float(rope_base)
        self.norm_eps = float(norm_eps)
        self.dropout = float(dropout)
        self.tie_weights = bool(tie_weights)
        self.tie_word_embeddings = bool(tie_weights)
        self.z_loss_weight = float(z_loss_weight)
        self.use_fla = bool(use_fla)
        self.use_liger = bool(use_liger)
        self.use_flex_swa = bool(use_flex_swa)

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")


class RMSNorm(nn.Module):
    """Exact RMSNorm with optional Liger fused Triton fast-path (identical .weight)."""

    def __init__(self, dim: int, eps: float = 1e-6, use_liger: bool = False):
        super().__init__()
        self.eps = eps
        self.use_liger = use_liger
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_liger and HAS_LIGER and x.is_cuda:
            return _LigerRMSNormFn.apply(x, self.weight, self.eps, 0.0, "llama", False)
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(orig_dtype)


class ShortCausalConv1d(nn.Module):
    """Depthwise causal 1-D convolution with SiLU and exact O(1) recurrent buffer."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
            padding=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x: [B, L, C], conv_state: [B, C, K-1] -> (y [B, L, C], new_conv_state)."""
        bsz, seq_len, ch = x.shape
        k = self.kernel_size
        xt = x.transpose(1, 2)  # [B, C, L]
        if conv_state is None and not return_state:
            # Fast single cuDNN conv1d path during training (no cat allocation)
            y = F.conv1d(
                xt, self.conv.weight, self.conv.bias,
                padding=k - 1, groups=ch,
            )[..., :seq_len]
            return F.silu(y).transpose(1, 2), None

        if conv_state is None:
            prefix = torch.zeros(bsz, ch, k - 1, device=x.device, dtype=x.dtype)
        else:
            prefix = conv_state.to(dtype=x.dtype)
        full = torch.cat([prefix, xt], dim=-1)
        y = F.silu(self.conv(full)).transpose(1, 2)
        new_state = full[:, :, -(k - 1):].detach() if k > 1 else prefix
        return y, new_state


@dataclass
class LayerCache:
    """Strict O(1) per-layer inference cache."""
    delta_state: Optional[torch.Tensor] = None
    conv_q: Optional[torch.Tensor] = None
    conv_k: Optional[torch.Tensor] = None
    conv_v: Optional[torch.Tensor] = None
    swa_k: Optional[torch.Tensor] = None
    swa_v: Optional[torch.Tensor] = None
    seen_tokens: int = 0


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    offset: int,
    base: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard half-rotated RoPE on [B, H, L, D]."""
    seq_len, dim = q.shape[2], q.shape[3]
    half = dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(offset, offset + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs)[None, None, :, :].to(q.dtype)
    sin = torch.sin(freqs)[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


class MultiScaleGatedDeltaRetention(nn.Module):
    """RetNet-v2 core layer: Multi-Scale Gated Delta-Retention + ShortConv + Gated Head-RMSNorm."""

    def __init__(self, config: RetNetV2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.value_head_dim = config.value_head_dim
        self.key_dim = self.num_heads * self.head_dim
        self.value_dim = self.num_heads * self.value_head_dim
        self.chunk_size = config.chunk_size
        self.use_fla = config.use_fla
        self.norm_eps = config.norm_eps

        # Fused Q/K/V/G projection for 1 single GEMM
        self.qkvg_proj = nn.Linear(self.d_model, 2 * self.key_dim + 2 * self.value_dim, bias=False)
        self.out_proj = nn.Linear(self.value_dim, self.d_model, bias=False)

        self.conv_q = ShortCausalConv1d(self.key_dim, config.conv_kernel)
        self.conv_k = ShortCausalConv1d(self.key_dim, config.conv_kernel)
        self.conv_v = ShortCausalConv1d(self.value_dim, config.conv_kernel)

        # Fused FP32 data-dependent forget gate alpha_t and overwrite step beta_t
        self.ab_proj = nn.Linear(self.d_model, 2 * self.num_heads, bias=True).float()
        self._init_gates()

        self.head_norm = RMSNorm(self.value_head_dim, eps=config.norm_eps, use_liger=False)
        self.dropout = nn.Dropout(config.dropout)

    def _init_gates(self) -> None:
        gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(self.num_heads, dtype=torch.float32))
        gamma = gamma.clamp(1e-4, 1.0 - 1e-5)
        target_neg_log = -torch.log(gamma)
        alpha_bias = torch.log(torch.expm1(target_neg_log).clamp_min(1e-6))
        with torch.no_grad():
            self.ab_proj.weight.zero_()
            self.ab_proj.bias[: self.num_heads].copy_(alpha_bias)
            self.ab_proj.bias[self.num_heads :].fill_(-1.1)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[LayerCache] = None,
        mode: str = "chunkwise",
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerCache]]:
        bsz, seq_len, _ = x.shape
        q_raw, k_raw, v_raw, g_raw = self.qkvg_proj(x).split(
            [self.key_dim, self.key_dim, self.value_dim, self.value_dim], dim=-1
        )

        need_state = use_cache or (cache is not None)
        cq = cache.conv_q if cache is not None else None
        ck = cache.conv_k if cache is not None else None
        cv = cache.conv_v if cache is not None else None
        q_conv, new_cq = self.conv_q(q_raw, cq, return_state=need_state)
        k_conv, new_ck = self.conv_k(k_raw, ck, return_state=need_state)
        v_conv, new_cv = self.conv_v(v_raw, cv, return_state=need_state)

        # Compute FP32 gates outside autocast (also safe when model weights are cast to pure bf16/fp16)
        with torch.autocast(device_type=x.device.type, enabled=False):
            ab = F.linear(
                x.float(),
                self.ab_proj.weight.float(),
                self.ab_proj.bias.float() if self.ab_proj.bias is not None else None,
            )
            a_raw, b_raw = ab.chunk(2, dim=-1)
            g_t = -F.softplus(a_raw)                 # [B, L, H] <= 0
            beta_t = 2.0 * torch.sigmoid(b_raw)      # [B, L, H] in (0, 2)

        prev_state = cache.delta_state if cache is not None else None
        use_fla_fast = (
            self.use_fla and HAS_FLA and x.is_cuda
            and mode == "chunkwise" and seq_len > 1
        )

        if use_fla_fast:
            # Native [B, L, H, D] layout — zero transpose overhead + fused L2-norm inside kernel!
            q_bh = q_conv.view(bsz, seq_len, self.num_heads, self.head_dim)
            k_bh = k_conv.view(bsz, seq_len, self.num_heads, self.head_dim)
            v_bh = v_conv.view(bsz, seq_len, self.num_heads, self.value_head_dim)
            o_bh, new_state = _fla_chunk_gdr(
                q_bh, k_bh, v_bh, g_t, beta_t,
                scale=1.0,
                initial_state=prev_state,
                output_final_state=need_state,
                use_qk_l2norm_in_kernel=True,
            )
            g_bh = g_raw.view(bsz, seq_len, self.num_heads, self.value_head_dim)
            if _fla_rms_norm_gated is not None:
                o = _fla_rms_norm_gated(
                    o_bh, g_bh, self.head_norm.weight, None,
                    activation="silu", eps=self.norm_eps,
                ).reshape(bsz, seq_len, self.value_dim)
            else:
                o = (self.head_norm(o_bh) * F.silu(g_bh)).reshape(bsz, seq_len, self.value_dim)
        else:
            q = l2_norm(q_conv.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2))
            k = l2_norm(k_conv.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2))
            v = v_conv.view(bsz, seq_len, self.num_heads, self.value_head_dim).transpose(1, 2)
            g_hl = g_t.transpose(1, 2)
            b_hl = beta_t.transpose(1, 2)
            if mode == "recurrent" or seq_len == 1:
                o_hl, new_state = gated_delta_recurrent(q, k, v, g_hl, b_hl, state=prev_state)
            else:
                o_hl, new_state = gated_delta_chunkwise(
                    q, k, v, g_hl, b_hl, state=prev_state, chunk_size=self.chunk_size
                )
            o_hl = self.head_norm(o_hl)
            o = o_hl.transpose(1, 2).reshape(bsz, seq_len, self.value_dim) * F.silu(g_raw)

        y = self.out_proj(self.dropout(o))

        if not use_cache:
            return y, None
        new_cache = LayerCache(
            delta_state=new_state.float() if new_state is not None else None,
            conv_q=new_cq,
            conv_k=new_ck,
            conv_v=new_cv,
            seen_tokens=(cache.seen_tokens if cache is not None else 0) + seq_len,
        )
        return y, new_cache


class LocalSlidingWindowAttention(nn.Module):
    """Local Sliding-Window GQA Attention with QK-RMSNorm, RoPE, FlexAttention, and O(1) cache."""

    def __init__(self, config: RetNetV2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.value_head_dim = config.value_head_dim
        self.window = config.swa_window
        self.rope_base = config.rope_base
        self.use_flex_swa = config.use_flex_swa

        self.q_dim = self.num_heads * self.head_dim
        self.k_dim = self.num_kv_heads * self.head_dim
        self.v_dim = self.num_kv_heads * self.value_head_dim
        self.qkv_proj = nn.Linear(self.d_model, self.q_dim + self.k_dim + self.v_dim, bias=False)
        self.out_proj = nn.Linear(self.num_heads * self.value_head_dim, self.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps, use_liger=config.use_liger)
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps, use_liger=config.use_liger)
        self.dropout_p = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[LayerCache] = None,
        mode: str = "chunkwise",
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerCache]]:
        bsz, seq_len, _ = x.shape
        offset = cache.seen_tokens if cache is not None else 0

        q_raw, k_raw, v_raw = self.qkv_proj(x).split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = self.q_norm(q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(bsz, seq_len, self.num_kv_heads, self.value_head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, offset=offset, base=self.rope_base)

        if cache is None and not use_cache and self.use_flex_swa and HAS_FLEX and x.is_cuda and seq_len >= 128:
            flex_fn, bmask = _get_flex_swa(seq_len, self.window, x.device)
            o = flex_fn(
                q, k, v,
                block_mask=bmask,
                enable_gqa=(self.kv_groups > 1),
                kernel_options=_FLEX_KOPTS,
            )
            y = self.out_proj(o.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.value_head_dim))
            return y, None

        if cache is not None and cache.swa_k is not None:
            k_full = torch.cat([cache.swa_k, k], dim=2)
            v_full = torch.cat([cache.swa_v, v], dim=2)
            past_len = cache.swa_k.shape[2]
        else:
            k_full = k
            v_full = v
            past_len = 0

        if self.kv_groups > 1:
            k_attn = k_full.repeat_interleave(self.kv_groups, dim=1)
            v_attn = v_full.repeat_interleave(self.kv_groups, dim=1)
        else:
            k_attn, v_attn = k_full, v_full

        total_kv = k_attn.shape[2]
        q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
        k_pos = torch.arange(0, total_kv, device=x.device)[None, :]
        dist = q_pos - k_pos
        allowed = (dist >= 0) & (dist < self.window)

        o = F.scaled_dot_product_attention(
            q, k_attn, v_attn,
            attn_mask=allowed,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        o = o.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.value_head_dim)
        y = self.out_proj(o)

        if not use_cache:
            return y, None
        keep = max(0, self.window - 1)
        new_cache = LayerCache(
            swa_k=k_full[:, :, -keep:].detach() if keep > 0 else k_full[:, :, :0],
            swa_v=v_full[:, :, -keep:].detach() if keep > 0 else v_full[:, :, :0],
            seen_tokens=offset + seq_len,
        )
        return y, new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0, use_liger: bool = False):
        super().__init__()
        self.use_liger = use_liger
        self.gu_proj = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gu_proj(x).chunk(2, dim=-1)
        if self.use_liger and HAS_LIGER and x.is_cuda and self.dropout.p == 0.0:
            h = _LigerSiLUMulFn.apply(g, u)
        else:
            h = self.dropout(F.silu(g) * u)
        return self.down_proj(h)


class RetNetV2Block(nn.Module):
    def __init__(self, config: RetNetV2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = layer_idx in config.swa_layers
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps, use_liger=config.use_liger)
        if self.is_swa:
            self.mixer = LocalSlidingWindowAttention(config, layer_idx)
        else:
            self.mixer = MultiScaleGatedDeltaRetention(config, layer_idx)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps, use_liger=config.use_liger)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, dropout=config.dropout, use_liger=config.use_liger)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[LayerCache] = None,
        mode: str = "chunkwise",
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerCache]]:
        h, new_cache = self.mixer(self.norm1(x), cache=cache, mode=mode, use_cache=use_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class RetNetV2ForCausalLM(PreTrainedModel):
    config_class = RetNetV2Config
    supports_gradient_checkpointing = True
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: RetNetV2Config):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([RetNetV2Block(config, i) for i in range(config.num_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps, use_liger=config.use_liger)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.embed.weight
        self.gradient_checkpointing = False
        self._liger_ce = (
            _LigerFusedCE(ignore_index=-100, lse_square_scale=config.z_loss_weight)
            if (config.use_liger and HAS_LIGER) else None
        )
        self.apply(self._init_module_weights)
        # Residual output projection scaling + RetNet multi-scale gate init
        resid_std = 0.02 / math.sqrt(2.0 * max(1, config.num_layers))
        for blk in self.blocks:
            nn.init.normal_(blk.mixer.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.down_proj.weight, mean=0.0, std=resid_std)
            if not blk.is_swa:
                blk.mixer._init_gates()

    def _init_module_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_input_embeddings(self):
        return self.embed

    def set_input_embeddings(self, value):
        self.embed = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Optional[LayerCache]]] = None,
        use_cache: bool = False,
        mode: str = "chunkwise",
    ) -> Tuple[torch.Tensor, Optional[List[LayerCache]]]:
        x = self.embed(input_ids)
        caches_out: Optional[List[LayerCache]] = [] if use_cache else None

        for i, blk in enumerate(self.blocks):
            c_in = past_key_values[i] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                x, _ = torch.utils.checkpoint.checkpoint(
                    lambda h, b=blk: b(h, cache=None, mode=mode, use_cache=False),
                    x,
                    use_reentrant=False,
                )
            else:
                x, c_out = blk(x, cache=c_in, mode=mode, use_cache=use_cache)
                if caches_out is not None:
                    caches_out.append(c_out)

        return self.final_norm(x), caches_out

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Optional[LayerCache]]] = None,
        use_cache: bool = False,
        mode: str = "chunkwise",
        return_logits: bool = True,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        hidden, caches_out = self.forward_hidden(
            input_ids, past_key_values=past_key_values, use_cache=use_cache, mode=mode
        )

        # Fast Liger fused linear CE path during training (never materializes [B, L, V] logits!)
        if labels is not None and not return_logits and self._liger_ce is not None and hidden.is_cuda:
            shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
            shift_l = labels[:, 1:].contiguous().view(-1)
            loss = self._liger_ce(self.lm_head.weight, shift_h, shift_l)
            return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=caches_out)

        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if self.config.z_loss_weight > 0.0:
                valid = shift_labels.view(-1) != -100
                if valid.any():
                    lse = torch.logsumexp(shift_logits.view(-1, shift_logits.size(-1))[valid].float(), dim=-1)
                    loss = loss + self.config.z_loss_weight * lse.pow(2).mean()

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=caches_out,
        )
