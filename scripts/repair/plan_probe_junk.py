"""Planner probe: did the layers-18/19 columns 768:1024 ever get a gradient?

If they are untouched copies of the 272M-model block, then their max|Δ| across
successive checkpoints (growth product -> ep1 -> ep3 -> v21_export) is exactly
0, which proves they are random init junk that can be zeroed safely.
"""
import os
import sys

import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKS = ["checkpoints/retnet_500m", "checkpoints/retnet_500m_v15b",
       "checkpoints/retnet_500m_v15b_ep2", "checkpoints/retnet_500m_v15b_ep3",
       "checkpoints/retnet_500m_v21_export"]
KEYS = [
    "blocks.18.msr.q_proj.weight", "blocks.18.msr.k_proj.weight",
    "blocks.18.msr.v_proj.weight", "blocks.18.msr.g_proj.weight",
    "blocks.18.msr.out_proj.weight",
    "blocks.18.ffn.0.weight", "blocks.18.ffn.2.weight",
    "blocks.18.norm1.gamma_new", "blocks.18.norm1.beta_new",
    "blocks.18.norm1.ln_old.weight", "blocks.18.msr.group_norm.bias",
    "blocks.19.msr.q_proj.weight", "blocks.19.msr.out_proj.weight",
    # controls that certainly trained
    "blocks.0.msr.q_proj.weight", "blocks.12.msr.q_proj.weight",
]


def region(t: torch.Tensor, k: str):
    """Return the (layer-18/19 'junk input columns') region of a tensor."""
    if k.startswith(("blocks.18.", "blocks.19.")) and t.ndim == 2:
        if k.endswith(("out_proj.weight", "ffn.2.weight")):
            # input (column) dim is value_dim/ffn_dim; junk input cols are the
            # 272M live range 1536:2048 -> not 'junk'; the tested region is the
            # value row range. We return rows written by dead heads instead.
            return t[:2048].clone() if k.endswith("out_proj.weight") else t[:, :2048].clone()
        return t[:, 768:1024].clone()
    return t.clone()


def main():
    torch.set_printoptions(precision=6, sci_mode=False)
    res = {}
    for ck in CKS:
        with safe_open(os.path.join(ROOT, ck, "model.safetensors"),
                       framework="pt", device="cpu") as f:
            res[ck] = {k: f.get_tensor(k).clone() for k in KEYS}

    print("== max|delta| of the tested region between consecutive checkpoints ==")
    for a, b in zip(CKS, CKS[1:]):
        print(f"--- {a} -> {b}")
        for k in KEYS:
            ja, jb = region(res[a][k], k), region(res[b][k], k)
            d = (ja - jb).abs().max().item()
            print(f"  {k:38s} max|d|={d:.3e}")
    print()
    print("== L18 q_proj stats per checkpoint ==")
    for ck in CKS:
        t = res[ck]["blocks.18.msr.q_proj.weight"]
        print(f"  {ck:40s} live(0:768x0:768) std={t[:768, :768].std():.5f}  "
              f"junk cols std={t[:, 768:1024].std():.6f} absmax={t[:, 768:1024].abs().max():.5f}")
    print()
    print("== L18 out_proj per checkpoint: rows 0:768 (live) vs 768:1024 (dead-width rows) ==")
    for ck in CKS:
        t = res[ck]["blocks.18.msr.out_proj.weight"]
        print(f"  {ck:40s} rows0:768 std={t[:768].std():.5f}  rows768:1024 absmax={t[768:1024].abs().max():.3e}")
    print()
    print("== L18 ffn.0 junk input columns 768:1024 and L18 norm affines ==")
    t = res[CKS[-1]]["blocks.18.ffn.0.weight"]
    print(f"  ffn.0[:,768:1024] std={t[:, 768:1024].std():.6f} absmax={t[:, 768:1024].abs().max():.5f}"
          f"  live std={t[:, :768].std():.5f}")
    for nm in ("blocks.18.norm1.gamma_new", "blocks.18.norm1.beta_new"):
        t = res[CKS[-1]][nm]
        print(f"  {nm} nonzero={int(torch.count_nonzero(t))}")


if __name__ == "__main__":
    sys.exit(main())
