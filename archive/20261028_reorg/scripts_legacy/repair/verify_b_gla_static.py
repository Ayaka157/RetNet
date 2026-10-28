"""GLA review: registration / precision / parameter arithmetic checks (CPU only)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from retnet_hf import RetNetForCausalLM
from scripts.repair.gla_bench import patch_gla, load
from scripts.repair.gla_kernel import HeadGate, count_params

print("== 1. gate-parameter registration (does model.parameters() see the gates?) ==")
m = load(device="cpu", dtype=torch.float32)
n_before = sum(p.numel() for p in m.parameters())
names_before = {n for n, _ in m.named_parameters()}
idx, gates = patch_gla(m, layers="all", device="cpu", dtype=torch.float32)
n_after = sum(p.numel() for p in m.parameters())
names_after = {n for n, _ in m.named_parameters()}
gate_expected = sum(g.extra_params() for g in gates)
print(f"  model params before patch: {n_before:,}")
print(f"  gate params (sum of HeadGate.extra_params): {gate_expected:,}")
print(f"  model params after patch : {n_after:,}  (delta {n_after - n_before:+})")
in_model = [n for n in names_after if "gate" in n.lower()]
print(f"  gate params visible through model.named_parameters(): {len(in_model)}")
print(f"  state_dict keys after patch: {len(m.state_dict())} (gates registered? "
      f"{sum(1 for k in m.state_dict() if 'gate' in k.lower())} gate keys)")
print("  => if 0 gate keys, an optimizer/DDP/save_pretrained built from the model "
      "silently excludes the gates")

print("\n== 2. bf16 cumulative-log-decay precision (why gates must be fp32) ==")
torch.manual_seed(0)
B, H, nc, C = 1, 22, 16, 128
g32 = torch.log(torch.tensor(1 - 2.0 ** (-5.0 - torch.arange(H)))).view(1, H, 1, 1)
g32 = g32.expand(B, H, nc, C) + torch.randn(B, H, nc, C) * 0.05   # realistic log-decay
for dt in (torch.float32, torch.bfloat16):
    g = g32.to(dt)
    G = torch.cumsum(g, dim=-1)
    mask = torch.exp(G[..., :, None] - G[..., None, :])
    print(f"  cumsum dtype={dt}: last-position cumsum err vs fp32 = "
          f"{float((G.float() - g32.cumsum(-1)).abs().max()):.4f}; "
          f"mask max = {float(mask.max()):.4f}")
# matrix where the error matters: ratio mask_bf16/mask_fp32
G32 = g32.cumsum(-1)
Gbf = g32.to(torch.bfloat16).cumsum(-1).float()
r = torch.exp(Gbf[..., :, None] - Gbf[..., None, :]) / \
    torch.exp(G32[..., :, None] - G32[..., None, :])
print(f"  mask ratio bf16/fp32: max relative error = {float((r - 1).abs().max()):.3e} "
      f"(a 1 % mask error changes the retention output by ~1 %)")

print("\n== 3. parameter arithmetic for the variants ==")
for rank, label in ((8, "G=1 scalar r=8"), (16, "G=1 scalar r=16")):
    per, tot, pct = count_params(rank=rank)
    print(f"  {label:22s} per-layer {per:>8,}  total {tot:>9,}  {pct:.4f} %")
# grouped G=8: W1 r=8 -> r, W2 r -> H*G, bias H*G
for r in (8, 16):
    per = r * 1408 + r * 22 * 8 + 22 * 8
    print(f"  G=8 grouped r={r:<2d}       per-layer {per:>8,}  total {per*20:>9,}  "
          f"{100*per*20/504_179_896:.4f} %")
# full per-channel low rank r
for r in (8, 16):
    per = r * 1408 + r * 22 * 64 + 22 * 64
    print(f"  per-channel r={r:<2d}      per-layer {per:>8,}  total {per*20:>9,}  "
          f"{100*per*20/504_179_896:.4f} %")
per = 1408 * 1408 + 1408
print(f"  full d->d gate        per-layer {per:>8,}  total {per*20:>9,}  "
      f"{100*per*20/504_179_896:.2f} %")

print("\n== 4. gradient health of the planner's HeadGate init (W1 random, W2=0) ==")
torch.manual_seed(0)
gate = HeadGate(1408, 22, rank=8, gamma=1 - torch.pow(2.0, -5.0 - torch.arange(22, dtype=torch.float32)))
x = torch.randn(2, 64, 1408)
g = gate(x)
g.sum().backward()
print(f"  init: g == bias? {bool(torch.allclose(g, gate.w2.bias.expand_as(g), atol=0))}; "
      f"W1 grad absmax={float(gate.w1.weight.grad.abs().max()):.3e}  "
      f"W2 grad absmax={float(gate.w2.weight.grad.abs().max()):.3e}  "
      f"bias grad absmax={float(gate.w2.bias.grad.abs().max()):.3e}")
print("  => W2 and bias learn from step 0; W1 is dead until W2 != 0 (self-healing, 1-2 steps)")
