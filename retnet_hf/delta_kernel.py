"""Exact Gated Delta-Retention kernels (recurrent reference + WY chunkwise parallel).

Implements the Multi-Scale Gated Delta Rule (Yang et al., ICLR 2025):
    S_t = alpha_t * S_{t-1} + beta_t * k_t @ (v_t^T - alpha_t * k_t^T @ S_{t-1})
    o_t = q_t^T @ S_t
where:
    alpha_t = exp(g_t) in (0, 1], with g_t <= 0 (fp32 log-decay, multi-scale init)
    beta_t  in (0, 2)             (fp32 update/overwrite step size)
    k_t, q_t are L2-normalized along key_dim so (I - beta_t k_t k_t^T) stays contractive.

All decay cumsums, triangular WY solves, and recurrent states remain in fp32
regardless of bf16 autocast to prevent slow-decay underflow and sub-ULP drift.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=eps).to(x.dtype)


def gated_delta_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token reference recurrence (fp32 state & arithmetic).

    Args:
        q, k: [B, H, L, dk]
        v:    [B, H, L, dv]
        g:    [B, H, L] fp32 log-decay (<= 0)
        beta: [B, H, L] fp32 step size in (0, 2)
        state: optional [B, H, dk, dv] fp32 state
    Returns:
        out:       [B, H, L, dv] in q.dtype
        new_state: [B, H, dk, dv] in fp32
    """
    bsz, n_heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    out_dtype = q.dtype

    with torch.autocast(device_type=q.device.type, enabled=False):
        qf = q.float()
        kf = k.float()
        vf = v.float()
        gf = g.float()
        bf = beta.float()

        if state is None:
            st = torch.zeros(bsz, n_heads, dk, dv, device=q.device, dtype=torch.float32)
        else:
            st = state.float()

        outs = []
        for t in range(seq_len):
            alpha_t = torch.exp(gf[:, :, t])[..., None, None]  # [B, H, 1, 1]
            beta_t = bf[:, :, t][..., None]                    # [B, H, 1]
            k_t = kf[:, :, t, :]                               # [B, H, dk]
            v_t = vf[:, :, t, :]                               # [B, H, dv]
            q_t = qf[:, :, t, :]                               # [B, H, dk]

            st_dec = alpha_t * st                              # [B, H, dk, dv]
            # Read current value bound to k_t: [B, H, dv]
            v_pred = torch.einsum("bhk,bhkv->bhv", k_t, st_dec)
            delta = beta_t * (v_t - v_pred)                    # [B, H, dv]
            st = st_dec + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            o_t = torch.einsum("bhk,bhkv->bhv", q_t, st)
            outs.append(o_t)

        out = torch.stack(outs, dim=2).to(out_dtype)
        return out, st


def _gated_delta_chunkwise_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor],
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact WY-representation chunkwise Gated Delta Rule (fp32 scan & solve)."""
    bsz, n_heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    assert seq_len % C == 0, f"seq_len {seq_len} must be divisible by chunk_size {C}"
    nc = seq_len // C
    dev = q.device
    out_dtype = q.dtype

    with torch.autocast(device_type=dev.type, enabled=False):
        qf = q.float().view(bsz, n_heads, nc, C, dk)
        kf = k.float().view(bsz, n_heads, nc, C, dk)
        vf = v.float().view(bsz, n_heads, nc, C, dv)
        gf = g.float().view(bsz, n_heads, nc, C)
        bf = beta.float().view(bsz, n_heads, nc, C)

        # Inclusive cumulative log-decay inside each chunk: [B, H, nc, C]
        Gc = torch.cumsum(gf, dim=-1)
        idx = torch.arange(C, device=dev)
        strict_lower = idx[:, None] > idx[None, :]     # [C, C]
        causal = idx[:, None] >= idx[None, :]          # [C, C]

        diff = Gc[..., :, None] - Gc[..., None, :]     # [B, H, nc, C, C]
        diff_strict = torch.where(strict_lower, diff, torch.zeros((), device=dev, dtype=torch.float32))
        diff_causal = torch.where(causal, diff, torch.zeros((), device=dev, dtype=torch.float32))

        decay_strict = torch.exp(diff_strict) * strict_lower.to(torch.float32)
        decay_causal = torch.exp(diff_causal) * causal.to(torch.float32)

        # Unit lower triangular system (I + M), where M_{i,j} = beta_i * exp(G_i - G_j) * (k_i . k_j) for i > j
        kk = torch.matmul(kf, kf.transpose(-1, -2))    # [B, H, nc, C, C]
        M = (bf[..., :, None] * decay_strict) * kk
        eye = torch.eye(C, device=dev, dtype=torch.float32)
        L_mat = eye + M                                # [B, H, nc, C, C]

        # Solve (I + M) U = beta * V  and  (I + M) W = (beta * exp(G)) * K
        rhs_u = bf[..., None] * vf                     # [B, H, nc, C, dv]
        exp_G = torch.exp(Gc)                          # [B, H, nc, C]
        rhs_w = (bf * exp_G)[..., None] * kf           # [B, H, nc, C, dk]

        U = torch.linalg.solve_triangular(L_mat, rhs_u, upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(L_mat, rhs_w, upper=False, unitriangular=True)

        # Precompute intra-chunk attention weights & decay factors
        G_last = Gc[..., -1]                           # [B, H, nc]
        exp_G_last = torch.exp(G_last)                 # [B, H, nc]
        k_decay = torch.exp(G_last[..., None] - Gc)[..., None] * kf  # [B, H, nc, C, dk]
        q_scaled = exp_G[..., None] * qf               # [B, H, nc, C, dk]
        qk_intra = torch.matmul(qf, kf.transpose(-1, -2)) * decay_causal  # [B, H, nc, C, C]

        if state is None:
            st = torch.zeros(bsz, n_heads, dk, dv, device=dev, dtype=torch.float32)
        else:
            st = state.float()

        chunk_outs = []
        for c in range(nc):
            w_c = W[:, :, c]                           # [B, H, C, dk]
            u_c = U[:, :, c]                           # [B, H, C, dv]
            v_new = u_c - torch.matmul(w_c, st)        # [B, H, C, dv]

            # Output for chunk c: cross-chunk + intra-chunk
            o_cross = torch.matmul(q_scaled[:, :, c], st)
            o_intra = torch.matmul(qk_intra[:, :, c], v_new)
            chunk_outs.append(o_cross + o_intra)

            # Advance state to end of chunk c
            st = exp_G_last[:, :, c][..., None, None] * st + torch.matmul(
                k_decay[:, :, c].transpose(-1, -2), v_new
            )

        out = torch.stack(chunk_outs, dim=2).reshape(bsz, n_heads, seq_len, dv).to(out_dtype)
        return out, st


def gated_delta_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise Gated Delta Rule supporting arbitrary sequence lengths.

    Zero-padding k, v, g, beta on the right leaves the final state identical to
    the unpadded sequence (alpha=exp(0)=1, beta=0 => S_t = S_{t-1}).
    """
    seq_len = q.shape[2]
    C = int(chunk_size)
    if seq_len <= 1:
        return gated_delta_recurrent(q, k, v, g, beta, state=state)

    pad = (-seq_len) % C
    if pad == 0:
        return _gated_delta_chunkwise_exact(q, k, v, g, beta, state, C)

    qp = F.pad(q, (0, 0, 0, pad))
    kp = F.pad(k, (0, 0, 0, pad))
    vp = F.pad(v, (0, 0, 0, pad))
    gp = F.pad(g, (0, pad))       # log-decay 0 => alpha = 1
    bp = F.pad(beta, (0, pad))    # beta = 0 => no write
    out, new_state = _gated_delta_chunkwise_exact(qp, kp, vp, gp, bp, state, C)
    return out[:, :, :seq_len], new_state
