"""Reviewer A — independent benchmark of the PLANNER's shipped GLA kernel (gla_kernel.gla_chunkwise).

Measures the actual delivered code (not an assumption): baseline fast chunkwise vs planner G=1
(per-head scalar input-dependent) vs planner G=8 (grouped per-channel), fwd+bwd and fwd, bf16,
seq 2048, chunk 128 on the RTX 3070. Also checks constant-gate equivalence to the scalar kernel.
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
from gla_kernel import gla_chunkwise  # noqa: E402


def timed(fn, iters=6, warmup=2):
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

    # constant-gate equivalence: G=1 and G=8 must equal the scalar kernel
    g1_const = dlog[None, None, :].expand(B, L, H).contiguous()          # [B,L,H]
    g8_const = g1_const[..., None].expand(B, L, H, 8).contiguous()       # [B,L,H,G]
    with torch.no_grad():
        out_base, st_base = chunkwise_batched(q.detach(), k.detach(), v.detach(), gamma, None, C)
        out1, st1 = gla_chunkwise(q.detach(), k.detach(), v.detach(), g1_const, None, C)
        out8, st8 = gla_chunkwise(q.detach(), k.detach(), v.detach(), g8_const, None, C)
    print(f"equiv G=1: max|dout|={float((out1.float()-out_base.float()).abs().max()):.2e} "
          f"max|dstate|={float((st1.float()-st_base.float()).abs().max()):.2e}")
    print(f"equiv G=8: max|dout|={float((out8.float()-out_base.float()).abs().max()):.2e} "
          f"max|dstate|={float((st8.float()-st_base.float()).abs().max()):.2e}")

    g1 = (torch.rand(B, L, H, device=dev, dtype=torch.float32) * 2.49 + 0.01).log_().neg()
    g8 = g1[..., None].expand(B, L, H, 8).contiguous()

    def run(fn):
        o, _ = fn()
        o.float().sum().backward()
        for t in (q, k, v):
            t.grad = None

    t_base = timed(lambda: run(lambda: chunkwise_batched(q, k, v, gamma, None, C)))
    t_g1 = timed(lambda: run(lambda: gla_chunkwise(q, k, v, g1, None, C)))
    t_g8 = timed(lambda: run(lambda: gla_chunkwise(q, k, v, g8, None, C)))
    with torch.no_grad():
        f_base = timed(lambda: chunkwise_batched(q, k, v, gamma, None, C))
        f_g1 = timed(lambda: gla_chunkwise(q, k, v, g1, None, C))
        f_g8 = timed(lambda: gla_chunkwise(q, k, v, g8, None, C))
    print(f"\nplanner kernel, B={B} seq={L} bf16:")
    print(f"  fwd+bwd ms: baseline={t_base:.3f}  G=1={t_g1:.3f} (+{100*(t_g1/t_base-1):+.1f}%)"
          f"  G=8={t_g8:.3f} (+{100*(t_g8/t_base-1):+.1f}%)")
    print(f"  fwd    ms: baseline={f_base:.3f}  G=1={f_g1:.3f} (+{100*(f_g1/f_base-1):+.1f}%)"
          f"  G=8={f_g8:.3f} (+{100*(f_g8/f_base-1):+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
