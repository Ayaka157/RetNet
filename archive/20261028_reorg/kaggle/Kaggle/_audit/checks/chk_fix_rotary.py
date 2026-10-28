"""Fix review: is the fp32 inv_freq buffer still fp32 on the real training path?

train_worker does `model.to(device=device, dtype=torch.bfloat16)` (cell 4), and
nn.Module._apply casts every floating-point *buffer* too.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402


def run_cell4(prefix: str, marker: str = "# ==================== torch_xla"):
    harness.stub_torch_xla()
    path = Path(prefix)
    full = path.read_text(encoding="utf-8")
    src = full.split(marker)[0]
    mod = types.ModuleType(path.stem.replace(".", "_") + "_mod")
    mod.__dict__.update(dict(harness.cell1_globals()))
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod.__dict__


ORIG = run_cell4(r"E:\Workspaces\RetNet\Kaggle\_extract\202610011026.ipynb.cell4.py")
FIX = run_cell4(r"E:\Workspaces\RetNet\Kaggle\_extract_fix\fix.cell4.py")
cfg = ORIG["RetNetHFConfig"].from_pretrained(str(harness.MODEL_DIR))
head_dim = cfg.d_model // cfg.num_heads
inv_exact = (1.0 / (10000.0 ** torch.linspace(0.0, 1.0, steps=head_dim // 2,
                                              dtype=torch.float32))).repeat_interleave(2)
pos = torch.arange(8192, dtype=torch.float32)
freqs_exact = torch.outer(pos, inv_exact)
sin_exact, cos_exact = torch.sin(freqs_exact), torch.cos(freqs_exact)
print("=" * 78)
print("rotary phase error against exact fp32 phase (head_dim =", head_dim, ")")
print("=" * 78)
for tag, g in (("ORIGINAL", ORIG), ("FIXED", FIX)):
    msr = g["MultiScaleRetention"](cfg)
    print(f"\n  [{tag}] inv_freq dtype right after __init__ :", msr.inv_freq.dtype)
    msr = msr.to(torch.bfloat16)     # <- what model.to(dtype=bfloat16) does
    print(f"  [{tag}] inv_freq dtype after .to(bfloat16):", msr.inv_freq.dtype)
    sin, cos = msr._rotations(8192, 0, torch.device("cpu"), torch.bfloat16)
    err = (sin.float() - sin_exact).abs()
    print(f"  [{tag}] max|sin - sin_exact_fp32|          : {float(err.max()):.3e}")
    print(f"  [{tag}] frac(|err|>0.05)                   : {float((err > 0.05).float().mean()):.4f}")
    print(f"  [{tag}] frac(|err|>0.05), t<256            : {float((err[:256] > 0.05).float().mean()):.4f}")
    print(f"  [{tag}] frac(|err|>0.05), t>=4096          : {float((err[4096:] > 0.05).float().mean()):.4f}")
    # per-component phase error at the last position
    inv_used = msr.inv_freq.float()
    theta_used = float(8191) * inv_used
    theta_exact = float(8191) * inv_exact
    dtheta = (theta_used - theta_exact).abs()
    print(f"  [{tag}] |dtheta| at t=8191: max={float(dtheta.max()):.1f} rad, "
          f"median={float(dtheta.median()):.3f} rad")
    print(f"  [{tag}] inv_freq rel err: max={float(((inv_used - inv_exact).abs() / inv_exact).max()):.2e}")

print()
print("=" * 78)
print("bf16 arange (D2 detail): where does the 31.0 come from?")
print("=" * 78)
ab = torch.arange(0, 8192, dtype=torch.bfloat16).float()
af = torch.arange(0, 8192, dtype=torch.float32)
d = (ab - af).abs()
i = int(d.argmax())
print("  argmax index:", i, "bf16=", ab[i].item(), "fp32=", af[i].item(), "err=", d[i].item())
print("  values 8190..8191:", ab[8190:8192].tolist())
print("  first inexact index:", int((d > 0).float().argmax()))
print("  count inexact:", int((d > 0).sum()), "/ 8192")

