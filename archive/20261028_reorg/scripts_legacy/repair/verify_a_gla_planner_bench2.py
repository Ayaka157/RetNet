"""Reviewer A — benchmark the planner's shipped kernel (G=1) and a *corrected* vectorised G=8 kernel.

Finding: scripts/repair/gla_kernel.py::gla_chunkwise G>1 path crashes — its einsum subscripts
do not match the permuted tensor layout:
    qr = q.view(B,H,nc,C,G,kdg).permute(0,1,2,4,3,5)   # dims (b,h,n,G,C,kdg)
    qk = einsum("bhncgk,bhndgk->bhncgd", qr, kr)       # subscript says (b,h,n,C,G,k)
so dim 3 (8=G) is treated as C and dim 4 (128=C) as G -> 'size of tensor a (8) must match 128'.
The corrected subscripts are (b,h,n,g,c,k)-style; this script measures the corrected G=8 kernel so
the plan's kernel-cost claim can be compared with a working implementation of its own design.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "repair"))

import torch  # noqa: E402

from retnet_hf.retention_fast import chunkwise_batched  # noqa: E402
from gla_kernel import gla_chunkwise, _causal, _scan_tables  # noqa: E402


def gla_g8_fixed(q, k, v, g_t, chunk_size: int):
    """Corrected vectorised grouped-GLA chunkwise kernel (same design as the planner's)."""
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = int(chunk_size)
    nc = L // C
    G = g_t.shape[-1]
    dev, dt = q.device, q.dtype
    kdg = kd // G
    g = g_t.reshape(B, L, H, G).permute(0, 2, 1, 3).reshape(B, H, nc, C, G).float()
    Gc = torch.cumsum(g, dim=3)                                # [B,H,nc,C,G]
    Gcg = Gc.permute(0, 1, 2, 4, 3)                            # [B,H,nc,G,C]
    qr = q.view(B, H, nc, C, G, kdg).permute(0, 1, 2, 4, 3, 5)  # [B,H,nc,G,C,kdg]
    kr = k.view(B, H, nc, C, G, kdg).permute(0, 1, 2, 4, 3, 5)
    vr = v.view(B, H, nc, C, vd)
    causal = _causal(C, dev)
    delta = Gcg[..., :, None] - Gcg[..., None, :]              # [B,H,nc,G,C,C]
    delta = torch.where(causal, delta, torch.zeros((), device=dev))
    mask = (torch.exp(delta) * causal.to(delta.dtype)).to(dt)
    qk = torch.einsum("bhngck,bhngdk->bhngcd", qr, kr)         # CORRECTED subscripts
    inner = torch.einsum("bhngcd,bhndv->bhngcv", qk * mask, vr).sum(dim=3)  # [B,H,nc,C,vd]
    Glast = Gcg[..., -1]                                       # [B,H,nc,G]
    val_decay = torch.exp(Glast[..., None] - Gcg)              # [B,H,nc,G,C]
    vg = (vr.float()[..., None, :] * val_decay.permute(0, 1, 2, 4, 3)[..., None]).to(dt)
    Ug = torch.einsum("bhngck,bhncgv->bhngkv", kr, vg)        # [B,H,nc,G,kdg,vd]
    Uflat = Ug.reshape(B, H, nc, G, kdg * vd).float()
    T, T2, Ce, Ce2 = _scan_tables(Glast.permute(0, 1, 3, 2), nc, dev)  # [B,H,G,nc,nc]
    Uf = Uflat.permute(0, 1, 3, 2, 4)                          # [B,H,G,nc,K]
    S_prev = torch.einsum("bhgnm,bhgmk->bhngk", T, Uf)         # [B,H,nc,G,K]
    S_prev = S_prev.reshape(B, H, nc, G, kdg, vd).to(dt)
    cross = torch.einsum("bhngck,bhngkv->bhngcv",
                         (qr.float() * torch.exp(Gcg)[..., None]).to(dt),
                         S_prev)
    out = (inner + cross.sum(dim=3)).reshape(B, H, L, vd)
    return out, None


def timed(fn, iters=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, L, kd, vd, C = 1, 22, 2048, 64, 128, 128
    dtype = torch.bfloat16
    torch.manual_seed(0)
    q = (torch.randn(B, H, L, kd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    k = (torch.randn(B, H, L, kd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    v = (torch.randn(B, H, L, vd, device=dev) * 0.1).to(dtype).requires_grad_(True)
    gamma = torch.linspace(0.55, 0.95, H, device=dev, dtype=torch.float32)
    dlog = torch.log(gamma.clamp_min(1e-6))
    g1_const = dlog[None, None, :].expand(B, L, H).contiguous()
    g8_const = g1_const[..., None].expand(B, L, H, 8).contiguous()
    with torch.no_grad():
        base, stb = chunkwise_batched(q.detach(), k.detach(), v.detach(), gamma, None, C)
        o1, s1 = gla_chunkwise(q.detach(), k.detach(), v.detach(), g1_const, None, C)
        try:
            o8shipped, _ = gla_chunkwise(q.detach(), k.detach(), v.detach(), g8_const, None, C)
            shipped_err = None
            d8s = float((o8shipped.float() - base.float()).abs().max())
        except Exception as e:  # noqa: BLE001
            shipped_err = f"{type(e).__name__}: {str(e)[:90]}"
            d8s = None
        o8, _ = gla_g8_fixed(q.detach(), k.detach(), v.detach(), g8_const, C)
    print(f"equiv G=1 shipped: max|dout|={float((o1.float()-base.float()).abs().max()):.2e}")
    print(f"equiv G=8 shipped: {shipped_err if shipped_err else f'max|dout|={d8s:.2e}'}")
    print(f"equiv G=8 corrected kernel: max|dout|={float((o8.float()-base.float()).abs().max()):.2e}")

    g1 = (torch.rand(B, L, H, device=dev, dtype=torch.float32) * 2.49 + 0.01).log_().neg()
    g8 = g1[..., None].expand(B, L, H, 8).contiguous()

    def run(fn):
        o, _ = fn()
        o.float().sum().backward()
        for t in (q, k, v):
            t.grad = None

    t_base = timed(lambda: run(lambda: chunkwise_batched(q, k, v, gamma, None, C)))
    t_g1 = timed(lambda: run(lambda: gla_chunkwise(q, k, v, g1, None, C)))
    t_g8 = timed(lambda: run(lambda: gla_g8_fixed(q, k, v, g8, C)))
    with torch.no_grad():
        f_base = timed(lambda: chunkwise_batched(q, k, v, gamma, None, C))
        f_g1 = timed(lambda: gla_chunkwise(q, k, v, g1, None, C))
        f_g8 = timed(lambda: gla_g8_fixed(q, k, v, g8, C))
    print(f"\nB={B} seq={L} chunk={C} bf16, fwd+bwd:")
    print(f"  baseline {t_base:.3f} ms | planner G=1 {t_g1:.3f} ms (+{100*(t_g1/t_base-1):+.1f}%) | "
          f"corrected G=8 {t_g8:.3f} ms (+{100*(t_g8/t_base-1):+.1f}%)")
    print(f"fwd only: baseline {f_base:.3f} | G=1 {f_g1:.3f} (+{100*(f_g1/f_base-1):+.1f}%) | "
          f"G=8 {f_g8:.3f} (+{100*(f_g8/f_base-1):+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
