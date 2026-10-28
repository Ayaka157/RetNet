"""CPU correctness check of the reviewer's fp32-mask GLA kernel used for timing."""
from __future__ import annotations
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_b_gla import naive_gla
from verify_b_gla_time import gla_chunkwise_fp32mask

torch.manual_seed(0)
B, H, L, kd, vd, C = 1, 2, 16, 32, 64, 8
q = torch.randn(B, H, L, kd)
k = torch.randn(B, H, L, kd) * 0.1
v = torch.randn(B, H, L, vd)
g = -torch.rand(B, L, H) * 0.4          # [B,L,H] log-decay <=0
ref, _ = naive_gla(q, k, v, g.transpose(1, 2)[..., None].expand(B, H, L, kd))
out, _ = gla_chunkwise_fp32mask(q, k, v, g, None, C)
print("fp32-mask kernel vs naive: max|d| =", float((out - ref).abs().max()))
# state carry
o1, s1 = gla_chunkwise_fp32mask(q[:, :, :L // 2], k[:, :, :L // 2], v[:, :, :L // 2],
                                g[:, :L // 2], None, C)
o2, s2 = gla_chunkwise_fp32mask(q[:, :, L // 2:], k[:, :, L // 2:], v[:, :, L // 2:],
                                g[:, L // 2:], s1, C)
print("state carry: max|d| =", float((torch.cat([o1, o2], 2) - out).abs().max()))
