"""Rotation / decay-mask / chunkwise evidence for the 202610011026 audit."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

g = harness.cell4_globals()
cfg = g["RetNetHFConfig"].from_pretrained(str(harness.MODEL_DIR))
msr = g["MultiScaleRetention"](cfg)          # notebook implementation
gamma = msr.gamma.detach().clone()           # fp32 Parameter per cell-4 line 92

print("=" * 78)
print("A. _rotations: notebook (cell4 L118-123, dtype=bf16) vs reference (fp32)")
print("=" * 78)
D = torch.bfloat16
nb_sin, nb_cos = msr._rotations(8192, 0, torch.device("cpu"), D)   # real cell-4 code
inv32 = (1.0 / (10000.0 ** torch.linspace(0.0, 1.0, steps=cfg.d_model // cfg.num_heads // 2,
                                         dtype=torch.float32))).repeat_interleave(2)
pos32 = torch.arange(8192, dtype=torch.float32)
freqs32 = torch.outer(pos32, inv32)
ref_sin, ref_cos = torch.sin(freqs32).to(D), torch.cos(freqs32).to(D)

print("  notebook sin dtype:", nb_sin.dtype, " shape:", tuple(nb_sin.shape))
pos_bf = torch.arange(0, 8192, dtype=torch.bfloat16).float()
print("  max |arange(bf16) - arange(fp32)|      :", float((pos_bf - pos32).abs().max()))
print("  positions 2000..2007 as bf16           :", pos_bf[2000:2008].tolist())
for p in (300, 1000, 4096, 8191):
    err = float((pos_bf[p] - p))
    print(f"    position {p:5d}: bf16={pos_bf[p].item():9.1f}  error={err:+.1f}")
print("  max |sin_nb - sin_ref| over all 8192x64 :", float((nb_sin.float() - ref_sin.float()).abs().max()))
print("  max |cos_nb - cos_ref| over all 8192x64 :", float((nb_cos.float() - ref_cos.float()).abs().max()))
print("  frac of (t,dim) with |sin err| > 0.05   :",
      float(((nb_sin.float() - ref_sin.float()).abs() > 0.05).float().mean()))
print("  frac of (t,dim) with |sin err| > 0.05 for t<256 :",
      float(((nb_sin.float() - ref_sin.float()).abs() > 0.05)[:256].float().mean()))
print("  frac of (t,dim) with |sin err| > 0.05 for t>=256:",
      float(((nb_sin.float() - ref_sin.float()).abs() > 0.05)[256:].float().mean()))
print("  sin error at t=8191, dims 0..7 (low-freq):",
      [round(float(v), 3) for v in (nb_sin.float() - ref_sin.float())[8191, :8]])

# effect on a q.k dot product: same random q_i, k_j, rotated both ways
torch.manual_seed(0)
H, K = cfg.num_heads, cfg.d_model // cfg.num_heads


def shift(x, sin, cos):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rot = torch.stack((-x2, x1), -1).flatten(-2)
    return x * cos + rot * sin


def dot(i, j):
    qi = torch.randn(H, K)
    kj = torch.randn(H, K)
    nb = (shift(qi, nb_sin[i], nb_cos[i]) * shift(kj, nb_sin[j], nb_cos[j])).sum(-1)
    rf = (shift(qi, ref_sin[i], ref_cos[i]) * shift(kj, ref_sin[j], ref_cos[j])).sum(-1)
    rel = ((nb - rf).abs() / rf.abs().clamp_min(1e-3))
    return rel


for (i, j) in ((100, 100), (300, 0), (1000, 0), (4096, 0), (8191, 0), (8191, 8000)):
    rel = dot(i, j)
    print(f"  q{i} . k{j}: per-head relative error  mean={float(rel.mean()):.3f} max={float(rel.max()):.3f}")

print()
print("=" * 78)
print("B. decay-mask index dtype (cell4 L147-157 / L166-175)")
print("=" * 78)
idx = torch.arange(8192)
print("  torch.arange(8192) under default dtype bf16 ->", idx.dtype)
delta = idx[:, None] - idx[None, :]
print("  delta dtype:", delta.dtype, " exact:", bool((delta.float() == (torch.arange(8192, dtype=torch.float32)[:, None]
      - torch.arange(8192, dtype=torch.float32)[None, :])).all()))
print("  => no bf16 quantisation; the 2026-09-09 claim #4/#5 does NOT reproduce")

print()
print("=" * 78)
print("C. chunkwise algebra vs explicit causal recurrence (fp64)")
print("=" * 78)
ref_mod = importlib.util.spec_from_file_location("ref_modeling", r"E:\Workspaces\RetNet\retnet_hf\modeling_retnet.py")
ref = importlib.util.module_from_spec(ref_mod)
sys.modules["ref_modeling"] = ref
ref_mod.loader.exec_module(ref)

torch.manual_seed(1)
B, Hn, T, Kn, Vn = 2, 3, 256, 8, 8
C = 64
q = torch.randn(B, Hn, T, Kn, dtype=torch.float64)
k = torch.randn(B, Hn, T, Kn, dtype=torch.float64)
v = torch.randn(B, Hn, T, Vn, dtype=torch.float64)
gam = (1.0 - 2.0 ** (-5.0 - torch.arange(Hn, dtype=torch.float64)))
ref_msr = ref.MultiScaleRetention(ref.RetNetHFConfig(d_model=Hn * Kn, num_heads=Hn,
                                                     value_dim=Hn * Vn, use_gla=True))
with torch.no_grad():
    ref_msr.gamma.copy_(gam.to(torch.float32))
out_chunk, state = ref_msr._chunkwise_retention(q, k, v, None, C)
# explicit oracle: o_t = q_t @ sum_{j<=t} gamma^{t-j} k_j v_j^T
S = torch.zeros(B, Hn, Kn, Vn, dtype=torch.float64)
outs = []
for t in range(T):
    S = gam.view(1, -1, 1, 1) * S + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
    outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
oracle = torch.stack(outs, dim=2)
print("  reference _chunkwise_retention (fp64) vs explicit recurrence:")
print("    max abs diff:", float((out_chunk - oracle).abs().max()),
      " oracle scale:", float(oracle.abs().max()))
print("    final state max abs diff:", float((state - S).abs().max()))
print("  => exponents cross_decay=gamma^(i+1), value_decay=gamma^(C-1-i), chunk_decay=gamma^C are algebraically exact")

print()
print("=" * 78)
print("D. notebook chunkwise (bf16) vs reference chunkwise (bf16) vs parallel")
print("=" * 78)
torch.manual_seed(2)
B2, T2 = 1, 256
q2 = torch.randn(B2, Hn, T2, Kn).to(torch.bfloat16)
k2 = torch.randn(B2, Hn, T2, Kn).to(torch.bfloat16)
v2 = torch.randn(B2, Hn, T2, Vn).to(torch.bfloat16)
nb_msr = g["MultiScaleRetention"](g["RetNetHFConfig"](d_model=Hn * Kn, num_heads=Hn,
                                                      value_dim=Hn * Vn, use_gla=True))
with torch.no_grad():
    nb_msr.gamma.copy_(gam.to(torch.float32))
    ref_msr.gamma.copy_(gam.to(torch.float32))
with torch.no_grad():
    nb_chunk, _ = nb_msr._chunkwise_retention(q2, k2, v2, None, C)
    nb_par = nb_msr._parallel_retention(q2, k2, v2)
scale = float(nb_chunk.abs().max())


def rel(a, b):
    return float((a.float() - b.float()).abs().max()) / max(scale, 1e-9)


# reference chunkwise in plain bf16 (no autocast) -> dtype promotion crash
try:
    with torch.no_grad():
        ref_msr._chunkwise_retention(q2, k2, v2, None, C)
    print("  reference chunkwise bf16 (no autocast): ran")
except Exception as e:
    print("  reference chunkwise bf16 (no autocast): RAISED",
          type(e).__name__, "->", str(e)[:110])
    print("     (modeling_retnet.py L185-187 makes inner_mask fp32 via "
          "torch.zeros_like(delta, dtype=torch.float32) inside torch.where)")

# notebook chunkwise vs fp64 oracle (same algebra), cast oracle to bf16
with torch.no_grad():
    oc, _ = ref_msr_bk = None, None
S = torch.zeros(B2, Hn, Kn, Vn, dtype=torch.float64)
outs = []
q64, k64, v64 = q2.double(), k2.double(), v2.double()
for t in range(T2):
    S = gam.view(1, -1, 1, 1) * S + k64[:, :, t].unsqueeze(-1) * v64[:, :, t].unsqueeze(-2)
    outs.append(torch.einsum("bhk,bhkv->bhv", q64[:, :, t], S))
oracle = torch.stack(outs, dim=2).to(torch.bfloat16)
scale_o = float(oracle.float().abs().max())
print("  notebook chunkwise vs fp64 oracle (rel):",
      f"{float((nb_chunk.float() - oracle.float()).abs().max()) / scale_o:.2e}")
np_par = nb_msr._parallel_retention(q2, k2, v2)
mask = nb_msr._decay_mask(T2, q2.device, q2.dtype)
rawn = torch.matmul(torch.matmul(q2, k2.transpose(-1, -2)) * mask, v2)
print("  chunkwise vs parallel, notebook (rel)          :", f"{rel(nb_chunk, nb_par):.2e}")
print("  unnormalised parallel vs chunkwise (rel)       :", f"{rel(rawn, nb_chunk):.2e}")
print("  => chunkwise == a decay-mask-parallel WITHOUT the two per-row "
      "normalisations; the shipped parallel path has both, so the two modes "
      "compute different functions.")

