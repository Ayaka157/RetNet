"""Reviewer A — gate-only smoke training on the 3070 (core frozen, bf16, real CFE tokens).

Purpose: measure how fast the GLA-S gate statistics drift at gate lr 5e-4 vs 2e-4 over a short run
(the plan's GC1/GC2 are held-out gates and may not see a silent decay drift). Core params frozen
(equivalent to the plan's core lr=0 phase, and keeps the 8 GB card usable).
Reports: loss curve, median/percentile shift of b=log gamma per head, max decay, W2 norm.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "repair"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gla_bench import load, patch_gla  # noqa: E402


def run(lr_gate: float, steps: int = 60):
    dev = "cuda"
    m = load(device=dev, dtype=torch.bfloat16).train()
    patch_gla(m, layers="all", rank=8, groups=1, device=dev, dtype=torch.bfloat16)
    gates = [p for n, p in m.named_parameters() if ".gate." in n]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in gates:
        p.requires_grad_(True)
    b0 = torch.stack([getattr(blk.msr, "gate").w2.bias.detach().float().clone()
                      for blk in m.blocks])                     # [L,H]
    opt = torch.optim.AdamW(gates, lr=lr_gate, weight_decay=0.0)
    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    losses = []
    t0 = time.perf_counter()
    for i in range(steps):
        arr = np.asarray(a[(i % 8) * 2049:(i % 8 + 1) * 2049], dtype=np.int64)
        x = torch.from_numpy(arr[:-1])[None, :].to(dev)
        y = torch.from_numpy(arr[1:])[None, :].to(dev)
        opt.zero_grad(set_to_none=True)
        out = m(input_ids=x, labels=y)
        out.loss.backward()
        opt.step()
        losses.append(float(out.loss.detach()))
    dt = time.perf_counter() - t0
    b1 = torch.stack([blk.msr.gate.w2.bias.detach().float() for blk in m.blocks])
    shift = (b1 - b0)
    decay = torch.exp(torch.clamp(b1, max=0.0))
    w2n = torch.stack([blk.msr.gate.w2.weight.detach().float().norm() for blk in m.blocks])
    print(f"\n[lr={lr_gate:g}] {steps} steps, {steps * 2048 / 1e6:.2f} M tokens, {dt / steps * 1000:.0f} ms/step")
    print(f"  loss: {np.mean(losses[:5]):.5f} -> {np.mean(losses[-5:]):.5f} "
          f"(d={np.mean(losses[-5:]) - np.mean(losses[:5]):+.4f})")
    print(f"  bias shift |db|: median={float(shift.abs().median()):.4f} p90={float(shift.abs().flatten().kthvalue(int(0.9 * shift.numel()))[0]):.4f} max={float(shift.abs().max()):.4f}")
    print(f"  decay now: min={float(decay.min()):.4f} median={float(decay.median()):.4f} max={float(decay.max()):.6f}")
    print(f"  W2 ||.||: median={float(w2n.median()):.4f} max={float(w2n.max()):.4f}")
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for lr in (5e-4, 2e-4):
        run(lr)
