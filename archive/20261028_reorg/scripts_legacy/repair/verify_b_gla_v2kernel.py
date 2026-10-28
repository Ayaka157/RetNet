"""Audit the updated planner GLA kernel (09:08): G>1 correctness + mixed-precision identity."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_b_gla import naive_gla
from scripts.repair.gla_kernel import gla_chunkwise

torch.manual_seed(0)
print("== 1. updated gla_chunkwise: G=1 and G=4 vs naive O(L^2) (fp32) ==")
B, H, L, kd, vd, C = 1, 2, 16, 32, 64, 8
q = torch.randn(B, H, L, kd)
k = torch.randn(B, H, L, kd) * 0.1
v = torch.randn(B, H, L, vd)
for groups in (1, 2, 4):
    kg = kd // groups
    zg = -torch.rand(B, L, H, groups) * 0.4          # group log-decay [B,L,H,G]
    ld_chan = zg[..., None].expand(B, L, H, groups, kg).reshape(B, L, H, kd)
    ref, _ = naive_gla(q, k, v, ld_chan.transpose(1, 2))
    try:
        out, _ = gla_chunkwise(q, k, v, zg, None, C)
    except Exception as exc:
        print(f"  G={groups}: KERNEL ERROR -> {type(exc).__name__}: {exc}")
        continue
    print(f"  G={groups}: max|d| = {float((out - ref).abs().max()):.3e}")
    # state carry
    o1, s1 = gla_chunkwise(q[:, :, :L // 2], k[:, :, :L // 2], v[:, :, :L // 2],
                           zg[:, :L // 2], None, C)
    o2, _ = gla_chunkwise(q[:, :, L // 2:], k[:, :, L // 2:], v[:, :, L // 2:],
                          zg[:, L // 2:], s1, C)
    print(f"       state carry max|d| = "
          f"{float((torch.cat([o1, o2], 2) - out).abs().max()):.3e}")

print("\n== 2. mixed-precision conversion identity (tiny model, bf16 activations, "
      "fp32 gate path) ==")
from retnet_hf import RetNetHFConfig, RetNetForCausalLM
import retnet_hf.modeling_retnet as MR
from scripts.repair.gla_bench import patch_gla

cfg = RetNetHFConfig(vocab_size=256, d_model=64, num_layers=2, num_heads=2,
                     value_dim=128, ffn_dim=128, dropout=0.0, tie_weights=True,
                     use_gla=True, use_swiglu=False, use_growth_ln=False, embed_scale=8.0)
cfg.mode = "chunkwise"
cfg.chunk_size = 8
torch.manual_seed(0)
m = RetNetForCausalLM(cfg).eval()
ids = torch.randint(2, 256, (1, 32))
m16 = m.to(torch.bfloat16)
with torch.inference_mode():
    base16 = m16(input_ids=ids).logits.float().clone()
with torch.inference_mode():
    base32 = m(input_ids=ids).logits.float().clone()
print(f"  bf16 vs fp32 original model: max|d| = {float((base16-base32).abs().max()):.3e}")
idx, gates = patch_gla(m16, layers="all", rank=8, groups=1, device="cpu", dtype=torch.bfloat16)
n_gate = sum(p.numel() for n, p in m16.named_parameters() if ".gate." in n)
n_sd = sum(1 for k in m16.state_dict() if ".gate." in k)
print(f"  patched bf16 model: gate params in model.parameters() = {n_gate}, "
      f"gate keys in state_dict = {n_sd}")
with torch.inference_mode():
    conv16 = m16(input_ids=ids).logits.float()
print(f"  bf16 GLA vs bf16 original: max|d| = {float((conv16-base16).abs().max()):.3e} "
      f"(relative {float((conv16-base16).abs().max()/base16.abs().max()):.2e})")
# and with fp32 activations (the charter's gate)
torch.manual_seed(0)
m2 = RetNetForCausalLM(cfg).eval()
with torch.inference_mode():
    b32 = m2(input_ids=ids).logits.float().clone()
patch_gla(m2, layers="all", rank=8, groups=1, device="cpu", dtype=torch.float32)
with torch.inference_mode():
    c32 = m2(input_ids=ids).logits.float()
print(f"  fp32 GLA vs fp32 original: max|d| = {float((c32-b32).abs().max()):.3e}")
