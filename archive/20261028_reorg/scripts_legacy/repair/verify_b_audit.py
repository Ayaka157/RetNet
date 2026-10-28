"""Reviewer-B audit: exact zero/live structure of a RetNet checkpoint, per layer class.

Usage:
  python scripts/repair/verify_b_audit.py checkpoints/retnet_500m_v21_export
  python scripts/repair/verify_b_audit.py checkpoints/retnet_500m --compare checkpoints/retnet_500m_v21_export

Prints, per layer, the live row/col extents of every 2-D weight and the exact
zero block structure, so a surgery spec can name every tensor family and every
region. Read-only: never writes into the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def live_extent(w: torch.Tensor):
    """(rows with any nonzero, cols with any nonzero). Row/col sets are prefix-closed
    in a grown model; assert that and report the prefix lengths."""
    nz_rows = (w != 0).any(dim=1)
    nz_cols = (w != 0).any(dim=0)
    nr = int(nz_rows.sum())
    nc = int(nz_cols.sum())
    prefix_rows = bool(nz_rows[:nr].all()) and not bool(nz_rows[nr:].any())
    prefix_cols = bool(nz_cols[:nc].all()) and not bool(nz_cols[nc:].any())
    return nr, nc, prefix_rows, prefix_cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    d = Path(args.model)
    if not d.is_absolute():
        d = ROOT / d
    f = d / "model.safetensors"
    sd = load_file(str(f))
    print(f"== {d}  keys={len(sd)}  bytes={f.stat().st_size:,}")

    # group by layer index
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    fams = ["msr.q_proj.weight", "msr.k_proj.weight", "msr.v_proj.weight",
            "msr.g_proj.weight", "msr.out_proj.weight", "ffn.0.weight", "ffn.2.weight"]
    rows = []
    for li in layers:
        info = {"layer": li}
        for fam in fams:
            k = f"blocks.{li}.{fam}"
            w = sd[k]
            nr, nc, pr, pc = live_extent(w)
            info[fam] = {"shape": list(w.shape), "live_rows": nr, "live_cols": nc,
                         "row_prefix": pr, "col_prefix": pc}
        # gamma tensor
        g = sd[f"blocks.{li}.msr.gamma"]
        info["gamma"] = {"shape": list(g.shape),
                         "vals": [round(float(v), 6) for v in g],
                         "distinct": len(set(round(float(v), 6) for v in g))}
        # growth norms
        for nm in ("norm1", "norm2"):
            gn = sd[f"blocks.{li}.{nm}.gamma_new"]
            bn = sd[f"blocks.{li}.{nm}.beta_new"]
            info[nm] = {"gamma_new_nonzero": int((gn != 0).sum()),
                        "gamma_new_shape": list(gn.shape),
                        "gamma_new_absmax": float(gn.abs().max()),
                        "beta_new_nonzero": int((bn != 0).sum())}
        # groupnorm
        gw = sd[f"blocks.{li}.msr.group_norm.weight"]
        gb = sd[f"blocks.{li}.msr.group_norm.bias"]
        info["group_norm"] = {"w_nonzero": int((gw != 0).sum()), "b_nonzero": int((gb != 0).sum()),
                              "w_absmean": float(gw.abs().mean()), "b_absmean": float(gb.abs().mean())}
        rows.append(info)

    # print compact per-layer table
    print("layer | q(k) rows,cols | v(g) rows,cols | out rows,cols | ffn0 rows,cols | ffn2 rows,cols | gamma distinct | gnnz")
    for i in rows:
        def rc(fam):
            x = i[fam]
            return f"{x['live_rows']},{x['live_cols']}"
        print(f"{i['layer']:>4} | {rc('msr.q_proj.weight'):>11} | {rc('msr.v_proj.weight'):>11} | "
              f"{rc('msr.out_proj.weight'):>11} | {rc('ffn.0.weight'):>11} | {rc('ffn.2.weight'):>11} | "
              f"{i['gamma']['distinct']:>3} | {i['group_norm']['w_nonzero']}")

    # embedding / final_norm
    emb = sd["embedding.weight"]
    nr, nc, pr, pc = live_extent(emb)
    print(f"embedding: shape={list(emb.shape)} live_cols={nc} prefix={pc} "
          f"new_cols_absmax={float(emb[:, nc:].abs().max()) if nc < emb.shape[1] else 0}")
    for k in ("final_norm.ln_old.weight", "final_norm.gamma_new"):
        t = sd[k]
        print(f"{k}: shape={list(t.shape)} nonzero={int((t != 0).sum())} absmax={float(t.abs().max())}")

    # per-family zero totals
    tot = sum(int(t.numel()) for t in sd.values())
    nz = sum(int((t != 0).sum()) for t in sd.values())
    print(f"TOTAL params={tot:,} nonzero={nz:,} ({nz/tot*100:.2f}%)")

    # what a fully-revived model would still have as structural zeros:
    print("\n-- structural zeros that remain AFTER an ideal function-preserving surgery --")
    z = 0
    for li in layers:
        for fam, (orows, ocols) in (("msr.q_proj.weight", (768, 768)),
                                    ("msr.k_proj.weight", (768, 768)),
                                    ("msr.v_proj.weight", (1536, 768)),
                                    ("msr.g_proj.weight", (1536, 768)),
                                    ("msr.out_proj.weight", (768, 1536)),
                                    ("ffn.0.weight", (1536, 768)),
                                    ("ffn.2.weight", (768, 1536))):
            pass
    # computed separately in the report from the layer table
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"json -> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
