"""Temporary debug for verify_b_gla scalar kernel (name kept in verify_b_* scope)."""
from __future__ import annotations
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_b_gla import (gla_scalar_chunkwise, gla_group_chunkwise, naive_gla)

torch.manual_seed(0)
B, H, L, kd, vd, C = 1, 2, 16, 32, 128, 8
q = torch.randn(B, H, L, kd)
k = torch.randn(B, H, L, kd) * 0.1
v = torch.randn(B, H, L, vd)
ld_scalar = -torch.rand(B, H, L) * 0.3
ld_chan = ld_scalar[..., None].expand(B, H, L, kd)

ref = naive_gla(q, k, v, ld_chan)[0]
out_s, _ = gla_scalar_chunkwise(q, k, v, ld_scalar, None, C)
out_g, _ = gla_group_chunkwise(q, k, v, ld_chan, None, C, sub=4)
print("scalar vs naive:", float((out_s - ref).abs().max()))
print("group  vs naive:", float((out_g - ref).abs().max()))
print("scalar vs group:", float((out_s - out_g).abs().max()))

# per-chunk decomposition: compare chunk 0 (pure intra), then later chunks (cross)
for ci in range(L // C):
    s = slice(ci * C, (ci + 1) * C)
    print(f"chunk {ci}: scalar-vs-ref {float((out_s[:, :, s] - ref[:, :, s]).abs().max()):.3e} "
          f"group-vs-ref {float((out_g[:, :, s] - ref[:, :, s]).abs().max()):.3e}")

# ---- model-level isolation: patched vs original msr forward ----
from verify_b_gla import tiny_model, patch_model_gla
import retnet_hf.modeling_retnet as MR

m = tiny_model()
ids = torch.randint(2, 256, (1, 8))
with torch.inference_mode():
    base = m(input_ids=ids).logits.float().clone()
shape = m.blocks[0].msr.q_proj.weight.shape
x = torch.randn(1, 8, 64)
msr0 = m.blocks[0].msr
with torch.inference_mode():
    o_orig = msr0(x, mode="chunkwise", chunk_size=8).float().clone()
m2 = tiny_model()
patch_model_gla(m2, kind="group8", init=True)
with torch.inference_mode():
    o_gla = m2.blocks[0].msr(x, mode="chunkwise", chunk_size=8).float()
print("msr output: patched(group8) vs original:", float((o_gla - o_orig).abs().max()))
m3 = tiny_model()
patch_model_gla(m3, kind="scalar", init=True)
with torch.inference_mode():
    o_gla2 = m3.blocks[0].msr(x, mode="chunkwise", chunk_size=8).float()
print("msr output: patched(scalar) vs original:", float((o_gla2 - o_orig).abs().max()))
with torch.inference_mode():
    base2 = m2(input_ids=ids).logits.float()
print("logits: patched(group8) vs original:", float((base2 - base).abs().max()))

# per-head different constant gates: does the group kernel still equal the scalar one?
gammas = [0.5, 0.9]
ld_ch = torch.stack([torch.full((L, kd), math.log(g)) for g in gammas], dim=0).unsqueeze(0)  # [1,H,L,kd]
ld_sc = torch.stack([torch.full((L,), math.log(g)) for g in gammas], dim=0).unsqueeze(0)
o_s2, _ = gla_scalar_chunkwise(q, k, v, ld_sc, None, C)
o_g2, _ = gla_group_chunkwise(q, k, v, ld_ch, None, C, sub=4)
print("per-head constants: group vs scalar:", float((o_s2 - o_g2).abs().max()))
with torch.inference_mode():
    msr_s = m3.blocks[0].msr(x, mode="chunkwise", chunk_size=8).float()
    msr_g = m2.blocks[0].msr(x, mode="chunkwise", chunk_size=8).float()
print("patched scalar vs patched group8 msr:", float((msr_s - msr_g).abs().max()))

# inspect the gate tensors the two patched modules actually use
for tag, mm in (("scalar", m3), ("group8", m2)):
    msr = mm.blocks[0].msr
    with torch.no_grad():
        z = msr.gate_proj(x.float())
        logd = torch.clamp(z + msr.gate_bias, max=0.0)
        print(tag, "gate_bias[:4] =", msr.gate_bias[:4].tolist(),
              "logd[0,0,:8] =", logd[0, 0, :8].tolist(), "z absmax", float(z.abs().max()))



