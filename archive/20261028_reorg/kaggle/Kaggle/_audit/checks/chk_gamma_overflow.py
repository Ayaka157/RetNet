"""Does chunkwise retention survive the checkpoint's learned gamma at 8K?

The init checkpoint has 320 learned gate values (20 layers x 16 heads); the
fp32 max is 1.0117193.  gamma>1 means the decay grows with distance instead
of decaying, and the chunkwise recurrence multiplies the state by
gamma**chunk_size every chunk.
"""
from __future__ import annotations

import struct
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

g = harness.cell4_globals()
cfg = g["RetNetHFConfig"].from_pretrained(str(harness.MODEL_DIR))


def read_gamma(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n).decode())
        base = 8 + n
        rows = []
        for layer in range(20):
            e = meta[f"blocks.{layer}.msr.gamma"]
            f.seek(base + e["data_offsets"][0])
            rows.append(torch.frombuffer(bytearray(f.read(e["data_offsets"][1] - e["data_offsets"][0])),
                                         dtype=torch.float32))
    return torch.stack(rows)


G = read_gamma(str(harness.MODEL_DIR / "model.safetensors"))
print("=" * 78)
print("learned gamma stats (20 layers x 16 heads)")
print("=" * 78)
print("  min %.6f  max %.7f  #>1.0: %d  #>1.005: %d  #>0.99: %d"
      % (float(G.min()), float(G.max()), int((G > 1).sum()), int((G > 1.005).sum()),
         int((G > 0.99).sum())))
idx = (G > 1).nonzero()
for r, c in idx.tolist():
    print(f"  layer {r:2d} head {c:2d}: gamma = {float(G[r, c]):.7f}")
gmax = float(G.max())
print(f"  gamma_max ** 8192 = {gmax ** 8192:.3e}   (bf16 max 3.39e38)")
for nch in (16, 32, 64, 128):
    print(f"    chunk_decay**={nch:4d} -> gamma**{nch * 64} = {gmax ** (nch * 64):.3e}")

print()
print("=" * 78)
print("chunkwise recurrence with the real max gamma, seq 8192, chunk 64, bf16")
print("=" * 78)
msr = g["MultiScaleRetention"](cfg)
with torch.no_grad():
    msr.gamma.copy_(G[0].to(torch.float32))
    if idx.numel():
        r, c = idx[0].tolist()
        msr.gamma[c] = G[r, c]
torch.manual_seed(0)
H, K, V = cfg.num_heads, cfg.key_dim, cfg.value_dim // cfg.num_heads
for seq in (1024, 4096, 8192):
    q = torch.randn(1, H, seq, K, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, H, seq, K, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, H, seq, V, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        out, st = msr._chunkwise_retention(q, k, v, None, 64)
    head = int(torch.tensor([float(msr.gamma[c])]).argmax()) if False else c
    print(f"  seq={seq:5d}: out inf={int(torch.isinf(out).sum())} nan={int(torch.isnan(out).sum())} "
          f"max|out|={float(out.float().abs().max()):.3e} | state inf={int(torch.isinf(st).sum())} "
          f"max|state|={float(st.float().abs().max()):.3e}")
    print(f"            exploding head {c} only: out max={float(out[0, c].float().abs().max()):.3e}")

print()
print("=" * 78)
print("same question for the parallel path (mask in fp32, cast to bf16)")
print("=" * 78)
for seq in (1024, 4096, 8192):
    q = torch.randn(1, H, seq, K, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, H, seq, K, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, H, seq, V, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        try:
            out = msr._parallel_retention(q, k, v)
            print(f"  seq={seq:5d}: out inf={int(torch.isinf(out).sum())} nan={int(torch.isnan(out).sum())} "
                  f"max={float(out.float().abs().max()):.3e}")
        except Exception as e:
            print(f"  seq={seq:5d}: RAISED {type(e).__name__}: {str(e)[:80]}")
    mask = msr._decay_mask(seq, torch.device("cpu"), torch.bfloat16)
    print(f"            mask max={float(mask.float().max()):.3e} "
          f"sqrt(rowsum) fp32 max={float((msr.gamma.to(torch.float32)[:, None, None] ** torch.arange(seq, dtype=torch.float32)[:, None]).sum(-1).sqrt().max()):.3e}")
