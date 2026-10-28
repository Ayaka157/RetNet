"""Round-3b: re-measure the checkpoint statistics that docs/03 §8–§9 and
docs/04 §9 quote (total / zero / nonzero params, live per-layer widths,
gamma_new / beta_new state, gamma tensors)."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

CKPT = Path(r"E:\Workspaces\RetNet\checkpoints\retnet_500m_v21_export\model.safetensors")
CFG = json.loads((CKPT.parent / "config.json").read_text(encoding="utf-8"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    f = safe_open(str(CKPT), "pt")
    keys = list(f.keys())
    total = nonzero = 0
    per_layer = {}
    zero_by_name = {}
    for k in keys:
        t = f.get_tensor(k)
        n = t.numel()
        nz = int(t.count_nonzero().item())
        total += n
        nonzero += nz
        if nz == 0:
            zero_by_name[k] = n
        if ".msr.q_proj.weight" in k or ".msr.k_proj.weight" in k:
            rows = (t.count_nonzero(dim=1) > 0).sum().item()
            cols = (t.count_nonzero(dim=0) > 0).sum().item()
            per_layer.setdefault(k.split(".")[1], {})[k.split(".")[-2]] = (rows, cols, n)
        if ".msr.v_proj.weight" in k or ".ffn.0.weight" in k:
            rows = (t.count_nonzero(dim=1) > 0).sum().item()
            cols = (t.count_nonzero(dim=0) > 0).sum().item()
            per_layer.setdefault(k.split(".")[1], {})[k.split(".")[-2] + "_out"] = (rows, cols, n)
        del t
    zeros = total - nonzero
    print(f"config d_model={CFG['d_model']} heads={CFG['num_heads']} "
          f"ffn={CFG['ffn_dim']} value={CFG['value_dim']} layers={CFG['num_layers']} "
          f"growth_old_dim={CFG['growth_old_dim']} chunk={CFG['chunk_size']}")
    print(f"TOTAL={total} ZERO={zeros} ({zeros / total * 100:.6f}%) NONZERO={nonzero}")
    print("expected docs/03: 504179896 / 338196736 (67.0786%) / 165983160")
    print("zero tensors:", len(zero_by_name), "of", len(keys))
    for name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
                 "model.norm.gamma_new", "model.norm.beta_new"):
        if name in keys:
            t = f.get_tensor(name)
            print(f"{name}: shape={tuple(t.shape)} nonzero={int(t.count_nonzero())} "
                  f"zero={int((t == 0).sum())}")
    # gamma_new / beta_new summary
    gnew = [f.get_tensor(k) for k in keys if k.endswith(".gamma_new")]
    bnew = [f.get_tensor(k) for k in keys if k.endswith(".beta_new")]
    print(f"gamma_new tensors={len(gnew)} sizes={sorted({tuple(x.shape) for x in gnew})} "
          f"total_nonzero={sum(int(x.count_nonzero()) for x in gnew)}")
    print(f"beta_new tensors={len(bnew)} sizes={sorted({tuple(x.shape) for x in bnew})}")
    for k in keys:
        if k.endswith(".beta_new"):
            nz = int(f.get_tensor(k).count_nonzero())
            if nz:
                print("  beta_new nonzero:", k, nz, "/", f.get_slice(k).get_shape()[0])
    # gamma tensors
    gammas = [k for k in keys if k.endswith(".msr.gamma")]
    sizes = {tuple(f.get_slice(k).get_shape()) for k in gammas}
    zero_gamma = sum(int((f.get_tensor(k) == 0).all()) for k in gammas)
    print(f"msr.gamma tensors={len(gammas)} shapes={sizes} all-zero tensors={zero_gamma}")
    # live widths per layer (rows of q/k/v/ffn0, cols of out_proj/ffn2)
    print("layer | q_live_rows | k_live_rows | v_live_rows | ffn0_live_rows | out_cols | ffn2_cols")
    for layer in sorted(per_layer, key=lambda x: int(x)):
        d = per_layer[layer]
        def g(name, idx=0):
            return d.get(name, ("?",))[idx]
        out_cols = None
        ffn2 = None
        # derive out_proj live columns and ffn2 live columns cheaply from stored data
        print(layer, "|", g("q_proj"), "|", g("k_proj"), "|", g("v_proj_out"),
              "|", g("0_out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
