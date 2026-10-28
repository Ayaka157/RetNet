"""Reviewer A — independent GLA kernel cost prototype (RTX 3070, seq 2048, chunk 128).

Measures fwd+bwd time of:
  * baseline: retnet_hf.retention_fast.chunkwise_batched (current scalar-per-head gamma)
  * variant A: input-dependent per-head scalar log-decay g_t (cheapest GLA-scalar variant)
  * variant B: input-dependent grouped per-key-channel log-decay, G=8 (relevant GLA variant)
Correctness: with g_t = log(gamma_h) constant, both variants must reproduce the baseline
(max|dlogits| <= 1e-3 bf16 / 1e-4 fp32).

Run:
  python scripts/repair/verify_a_gla_kernel.py [--device cuda] [--batch 1] [--iters 10]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def timed(fn, iters: int = 10, warmup: int = 3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


# --------------------------------------------------------------------------- #
# Variant A: input-dependent per-head scalar decay
# --------------------------------------------------------------------------- #
def gla_scalar(q, k, v, g, chunk_size: int):
    """q,k [B,H,L,kd], v [B,H,L,vd], g [B,H,L] log-decay (<=0). Returns out, state."""
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = chunk_size
    nc = L // C
    dev = q.device
    gch = g.view(B, H, nc, C).float()
    cum = torch.cumsum(gch, dim=-1)                       # inclusive log decay
    Gtot = cum[..., -1]                                   # [B,H,nc]
    rel = torch.arange(C, device=dev)
    causal = (rel[:, None] - rel[None, :]) >= 0
    diff = cum[..., :, None] - cum[..., None, :]          # [B,H,nc,C,C]
    mask = torch.where(causal, torch.exp(diff), torch.zeros((), device=dev))
    mask = mask.to(q.dtype)
    cross_decay = torch.exp(cum).to(q.dtype)              # [B,H,nc,C]
    value_decay = torch.exp(Gtot[..., None] - cum).to(q.dtype)
    chr_decay = torch.exp(Gtot).to(q.dtype)               # [B,H,nc]

    qr = q.view(B, H, nc, C, kd)
    kr = k.view(B, H, nc, C, kd)
    vr = v.view(B, H, nc, C, vd)
    U = torch.matmul(kr.transpose(-1, -2),
                     vr * value_decay[..., None])          # [B,H,nc,kd,vd]
    # sequential scan with per-chunk decay (no constant-decay closed form)
    state = torch.zeros(B, H, kd, vd, device=dev, dtype=q.dtype)
    S_prev = []
    for i in range(nc):
        S_prev.append(state)
        state = chr_decay[:, :, i, None, None] * state + U[:, :, i]
    Sprev = torch.stack(S_prev, dim=2)
    inner = torch.matmul(
        torch.matmul(qr, kr.transpose(-1, -2)) * mask, vr)
    cross = torch.matmul(qr * cross_decay[..., None], Sprev)
    return (inner + cross).reshape(B, H, L, vd), state


# --------------------------------------------------------------------------- #
# Variant B: input-dependent grouped per-channel decay, G groups
# --------------------------------------------------------------------------- #
def gla_group(q, k, v, g, chunk_size: int, groups: int = 8):
    """q,k [B,H,L,kd], v [B,H,L,vd], g [B,H,L,groups] log-decay. Returns out, state."""
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = chunk_size
    nc = L // C
    dev = q.device
    gch = g.view(B, H, nc, C, groups).float()
    cum = torch.cumsum(gch, dim=-2)                        # [B,H,nc,C,G]
    Gtot = cum[..., -1, :]                                 # [B,H,nc,G]
    rel = torch.arange(C, device=dev)
    causal = (rel[:, None] - rel[None, :]) >= 0
    diff = cum[..., :, None, :] - cum[..., None, :, :]     # [B,H,nc,C,C,G]
    mask_all = torch.where(causal[None, None, None, :, :, None],
                           torch.exp(diff), torch.zeros((), device=dev)).to(q.dtype)
    cross_decay = torch.exp(cum).to(q.dtype)               # [B,H,nc,C,G]
    value_decay = torch.exp(Gtot[..., None, :] - cum).to(q.dtype)
    chr_decay = torch.exp(Gtot).to(q.dtype)                # [B,H,nc,G]
    qr = q.view(B, H, nc, C, kd)
    kr = k.view(B, H, nc, C, kd)
    vr = v.view(B, H, nc, C, vd)
    gsz = kd // groups
    state = torch.zeros(B, H, kd, vd, device=dev, dtype=q.dtype)
    out = torch.zeros(B, H, nc, C, vd, device=dev, dtype=q.dtype)
    for gi in range(groups):
        sl = slice(gi * gsz, (gi + 1) * gsz)
        qg = qr[..., sl]
        kg = kr[..., sl]
        mac = mask_all[..., gi]
        scores = torch.matmul(qg, kg.transpose(-1, -2)) * mac
        out += torch.matmul(scores, vr)
        Ug = torch.matmul(kg.transpose(-1, -2),
                          vr * value_decay[..., gi, None])
        Sprev = []
        st = torch.zeros(B, H, gsz, vd, device=dev, dtype=q.dtype)
        for i in range(nc):
            Sprev.append(st)
            st = chr_decay[:, :, i, gi, None, None] * st + Ug[:, :, i]
        state[..., sl, :] = st
        Sprev = torch.stack(Sprev, dim=2)
        cr = cross_decay[..., gi]
        out += torch.matmul(qg * cr[..., None], Sprev)
    return out.reshape(B, H, L, vd), state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--heads", type=int, default=22)
    ap.add_argument("--kd", type=int, default=64)
    ap.add_argument("--vd", type=int, default=128)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    B, H, L, kd, vd, C = args.batch, args.heads, args.seq, args.kd, args.vd, args.chunk

    from retnet_hf.retention_fast import chunkwise_batched

    torch.manual_seed(0)
    q = (torch.randn(B, H, L, kd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    k = (torch.randn(B, H, L, kd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    v = (torch.randn(B, H, L, vd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    gamma = torch.linspace(0.55, 0.95, H, device=dev, dtype=torch.float32)

    # correctness: constant g = log(gamma) must reproduce the baseline
    g_const = torch.log(gamma.clamp_min(1e-6))[None, :, None].expand(B, H, L).contiguous()
    with torch.no_grad():
        out_base, st_base = chunkwise_batched(q.detach(), k.detach(), v.detach(),
                                              gamma, None, C)
        out_a, st_a = gla_scalar(q.detach(), k.detach(), v.detach(), g_const, C)
        g_grp = g_const[..., None].expand(B, H, L, args.groups).contiguous()
        out_b, st_b = gla_group(q.detach(), k.detach(), v.detach(), g_grp, C, args.groups)
    dlog_a = float((out_a.float() - out_base.float()).abs().max())
    dlog_b = float((out_b.float() - out_base.float()).abs().max())
    dstate_a = float((st_a.float() - st_base.float()).abs().max())
    dstate_b = float((st_b.float() - st_base.float()).abs().max())
    print(f"correctness [{'fp32' if args.fp32 else 'bf16'}]: "
          f"scalar-variant max|dout|={dlog_a:.2e} max|dstate|={dstate_a:.2e} ; "
          f"grouped-variant max|dout|={dlog_b:.2e} max|dstate|={dstate_b:.2e}", flush=True)

    # random input-dependent gates: per-token log-decay in [-2.5, -0.01] (decay 0.08..0.99)
    g_dyn = (torch.rand(B, H, L, device=dev, dtype=torch.float32) * 2.49 + 0.01).log_().neg()
    g_dyn_g = g_dyn[..., None].expand(B, H, L, args.groups).contiguous()

    def run_base():
        o, _ = chunkwise_batched(q, k, v, gamma, None, C)
        o.float().sum().backward()
        for t in (q, k, v):
            t.grad = None

    def run_scalar():
        o, _ = gla_scalar(q, k, v, g_dyn, C)
        o.float().sum().backward()
        for t in (q, k, v):
            t.grad = None

    def run_group():
        o, _ = gla_group(q, k, v, g_dyn_g, C, args.groups)
        o.float().sum().backward()
        for t in (q, k, v):
            t.grad = None

    t_base = timed(run_base, args.iters)
    t_sc = timed(run_scalar, args.iters)
    t_gr = timed(run_group, args.iters)

    # forward-only
    with torch.no_grad():
        f_base = timed(lambda: chunkwise_batched(q, k, v, gamma, None, C), args.iters)
        f_sc = timed(lambda: gla_scalar(q, k, v, g_dyn, C), args.iters)
        f_gr = timed(lambda: gla_group(q, k, v, g_dyn_g, C, args.groups), args.iters)

    print(f"\nshapes B={B} H={H} L={L} kd={kd} vd={vd} C={C} dtype={dtype} dev={dev}")
    print(f"fwd+bwd ms: baseline={t_base:.3f}  scalar-gate={t_sc:.3f} (+{100*(t_sc/t_base-1):+.1f}%)"
          f"  grouped-{args.groups}-gate={t_gr:.3f} (+{100*(t_gr/t_base-1):+.1f}%)")
    print(f"fwd    ms: baseline={f_base:.3f}  scalar-gate={f_sc:.3f} (+{100*(f_sc/f_base-1):+.1f}%)"
          f"  grouped-{args.groups}-gate={f_gr:.3f} (+{100*(f_gr/f_base-1):+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
