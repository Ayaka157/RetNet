"""Read-only analysis of a RetNet HF export: live/dead channel structure.

Usage:
    python scripts/repair/analyze_weights.py checkpoints/retnet_500m_v21_export
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def tensor_stats(t: torch.Tensor) -> dict:
    nz = (t != 0)
    return {
        "shape": list(t.shape),
        "numel": t.numel(),
        "nonzero": int(nz.sum()),
        "absmax": float(t.abs().max()) if t.numel() else 0.0,
        "absmean": float(t.abs().mean()) if t.numel() else 0.0,
    }


def live_cols(w: torch.Tensor) -> int:
    """Number of input columns that are not identically zero."""
    return int((w.abs().sum(dim=0) != 0).sum())


def live_rows(w: torch.Tensor) -> int:
    """Number of output rows that are not identically zero."""
    return int((w.abs().sum(dim=1) != 0).sum())


def main(model_dir: str) -> None:
    p = Path(model_dir)
    cfg = json.loads((p / "config.json").read_text())
    out: dict = {"model_dir": str(p), "config": cfg, "layers": []}
    with safe_open(str(p / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        sd = {k: f.get_tensor(k) for k in keys}

    total = sum(t.numel() for t in sd.values())
    nonzero = sum(int((t != 0).sum()) for t in sd.values())
    out["params"] = {"total": total, "nonzero": nonzero}
    out["num_keys"] = len(keys)

    for name in ("embedding.weight", "lm_head.weight", "final_norm.ln_old.weight",
                 "final_norm.ln_old.bias", "final_norm.gamma_new", "final_norm.beta_new"):
        if name in sd:
            out[name] = tensor_stats(sd[name])
    if "embedding.weight" in sd and "lm_head.weight" in sd:
        out["tied"] = bool(torch.equal(sd["embedding.weight"], sd["lm_head.weight"]))

    for i in range(cfg["num_layers"]):
        pre = f"blocks.{i}."
        layer = {"layer": i}
        for mod in ("q_proj", "k_proj", "v_proj", "g_proj", "out_proj"):
            w = sd[pre + f"msr.{mod}.weight"]
            layer[mod] = {"shape": list(w.shape), "live_in": live_cols(w),
                          "live_out": live_rows(w), "absmax": float(w.abs().max())}
        for mod, idx in (("ffn.0", 0), ("ffn.2", 1)):
            w = sd[pre + f"{mod}.weight"]
            layer[mod] = {"shape": list(w.shape), "live_in": live_cols(w),
                          "live_out": live_rows(w), "absmax": float(w.abs().max())}
        for nm in ("norm1", "norm2"):
            layer[nm] = {
                "ln_old_w": tensor_stats(sd[pre + nm + ".ln_old.weight"]),
                "gamma_new": tensor_stats(sd[pre + nm + ".gamma_new"]),
                "beta_new": tensor_stats(sd[pre + nm + ".beta_new"]),
            }
        g = sd[pre + "msr.gamma"]
        layer["gamma"] = {"values": [round(float(x), 6) for x in g],
                          "median": float(g.median()),
                          "min": float(g.min()), "max": float(g.max())}
        out["layers"].append(layer)

    # how many parameters are in blocks 0..17 vs 18/19
    def block_params(i: int) -> int:
        return sum(t.numel() for k, t in sd.items() if k.startswith(f"blocks.{i}."))

    out["params_per_layer"] = [block_params(i) for i in range(cfg["num_layers"])]
    out["params_blocks"] = sum(out["params_per_layer"])
    # zero counts per tensor family
    fam: dict[str, int] = {}
    for k, t in sd.items():
        key = k.split(".")[0]
        fam[key] = fam.get(key, 0) + int((t == 0).sum())
    out["zeros_by_top"] = fam

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/retnet_500m_v21_export")
