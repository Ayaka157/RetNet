"""Reviewer A — independent re-measurement of the v21_export live/dead structure.

Purpose: do NOT trust docs/plans/repair_v21/evidence/*.json or BRIEF numbers.
Every number below is recomputed from the safetensors file.

Usage:
    python scripts/repair/verify_a_params.py checkpoints/retnet_500m_v21_export --full --out out.json
    python scripts/repair/verify_a_params.py checkpoints/retnet_500m_v15b_ep3 --quick
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

MODULES = ["msr.q_proj", "msr.k_proj", "msr.v_proj", "msr.g_proj", "msr.out_proj",
           "ffn.0", "ffn.2"]


def idx_ranges(mask: torch.Tensor) -> list[list[int]]:
    """Compact [start, end) ranges of True positions."""
    idx = torch.nonzero(mask).flatten().tolist()
    if not idx:
        return []
    out = []
    s = p = idx[0]
    for i in idx[1:]:
        if i == p + 1:
            p = i
        else:
            out.append([s, p + 1])
            s = p = i
    out.append([s, p + 1])
    return out


def mat_stats(w: torch.Tensor) -> dict:
    nz = int((w != 0).sum())
    col_live = (w != 0).any(dim=0)
    row_live = (w != 0).any(dim=1)
    info = {
        "shape": list(w.shape),
        "numel": w.numel(),
        "nonzero": nz,
        "live_cols": int(col_live.sum()),
        "live_rows": int(row_live.sum()),
        "col_ranges": idx_ranges(col_live),
        "row_ranges": idx_ranges(row_live),
        "absmax": float(w.abs().max()),
        "absmean": float(w.abs().mean()),
        "std": float(w.std()),
    }
    # is the nonzero region exactly the top-left block [rows0]x[cols0]?
    r0 = info["row_ranges"]
    c0 = info["col_ranges"]
    contiguous = (len(r0) == 1 and len(c0) == 1 and r0[0][0] == 0 and c0[0][0] == 0)
    info["nz_is_topleft_block"] = contiguous
    if contiguous:
        br, bc = r0[0][1], c0[0][1]
        info["nz_block"] = [br, bc]
        info["block_full"] = bool((w[:br, :bc] != 0).all())
    return info


def region_stats(w: torch.Tensor, r0: int, r1: int, c0: int, c1: int) -> dict:
    s = w[r0:r1, c0:c1]
    if s.numel() == 0:
        return {"shape": [0, 0], "nonzero": 0, "absmax": 0.0, "std": 0.0}
    return {
        "shape": list(s.shape),
        "nonzero": int((s != 0).sum()),
        "frac_nonzero": round(float((s != 0).float().mean()), 6),
        "absmax": round(float(s.abs().max()), 5),
        "std": round(float(s.std()), 5),
    }


def load_all(model_dir: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        return {k: f.get_tensor(k) for k in keys}


def quick_compare(dirs: list[str]) -> None:
    rows = []
    for d in dirs:
        p = Path(d)
        with safe_open(str(p / "model.safetensors"), framework="pt") as f:
            keys = list(f.keys())
            tot = nz = 0
            per_layer_nz = [0] * 20
            for k in keys:
                t = f.get_tensor(k)
                tot += t.numel()
                n = int((t != 0).sum())
                nz += n
                if k.startswith("blocks."):
                    per_layer_nz[int(k.split(".")[1])] += n
            gamma18 = f.get_tensor("blocks.18.msr.gamma").tolist()
            gamma0 = f.get_tensor("blocks.0.msr.gamma").tolist()
        rows.append({
            "dir": d, "total": tot, "nonzero": nz, "dead": tot - nz,
            "dead_pct": round(100 * (tot - nz) / tot, 4),
            "per_layer_nonzero": per_layer_nz,
            "gamma0": [round(x, 4) for x in gamma0],
            "gamma18": [round(x, 4) for x in gamma18],
        })
    print(json.dumps(rows, indent=1, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", nargs="?", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--compare", nargs="*", default=None,
                    help="quick nonzero/gamma comparison across several checkpoints")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.compare is not None:
        quick_compare(args.compare)
        return 0

    p = Path(args.model_dir)
    cfg = json.loads((p / "config.json").read_text())
    out: dict = {"model_dir": str(p), "config": cfg}
    sd = load_all(p)

    total = sum(t.numel() for t in sd.values())
    nonzero = sum(int((t != 0).sum()) for t in sd.values())
    out["params"] = {"total": total, "nonzero": nonzero, "dead": total - nonzero,
                     "dead_pct": round(100 * (total - nonzero) / total, 4)}
    out["num_tensors"] = len(sd)

    fam: dict[str, dict] = {}
    for k, t in sd.items():
        top = k.split(".")[0]
        d = fam.setdefault(top, {"numel": 0, "nonzero": 0, "tensors": 0})
        d["numel"] += t.numel()
        d["nonzero"] += int((t != 0).sum())
        d["tensors"] += 1
    out["by_top_level"] = fam

    # ---- embedding / tied lm_head / final norm
    emb = sd["embedding.weight"]
    emb_col_live = (emb != 0).any(dim=0)
    out["embedding"] = {
        "shape": list(emb.shape),
        "nonzero": int((emb != 0).sum()),
        "live_cols": int(emb_col_live.sum()),
        "col_ranges": idx_ranges(emb_col_live),
        "rows_with_nz": idx_ranges((emb != 0).any(dim=1)),
        "tied_with_lm_head": (bool(torch.equal(emb, sd["lm_head.weight"]))
                              if "lm_head.weight" in sd else "no lm_head key (tie_weights)"),
    }
    fn = {}
    for k in [k for k in sd if k.startswith("final_norm.")]:
        t = sd[k]
        fn[k] = {"shape": list(t.shape), "nonzero": int((t != 0).sum()),
                 "absmax": round(float(t.abs().max()), 5)}
    out["final_norm"] = fn

    # ---- per layer
    layers = []
    for i in range(cfg["num_layers"]):
        pre = f"blocks.{i}."
        lay: dict = {"layer": i,
                     "params": sum(t.numel() for k, t in sd.items()
                                   if k.startswith(pre)),
                     "nonzero": sum(int((t != 0).sum()) for k, t in sd.items()
                                    if k.startswith(pre))}
        for mod in MODULES:
            w = sd[pre + mod + ".weight"]
            lay[mod] = mat_stats(w)
        gn = sd[pre + "msr.group_norm.weight"]
        gnb = sd[pre + "msr.group_norm.bias"]
        lay["group_norm"] = {
            "w_shape": list(gn.shape), "w_nonzero": int((gn != 0).sum()),
            "w_unique": int(gn.unique().numel()),
            "w_ones": int((gn == 1).sum()),
            "b_nonzero": int((gnb != 0).sum()),
        }
        for nm in ("norm1", "norm2"):
            d = {}
            for sub in ("ln_old.weight", "ln_old.bias", "gamma_new", "beta_new"):
                t = sd[pre + nm + "." + sub]
                d[sub] = {"shape": list(t.shape),
                          "nonzero": int((t != 0).sum()),
                          "absmax": round(float(t.abs().max()), 5)}
            lay[nm] = d
        g = sd[pre + "msr.gamma"]
        lay["gamma"] = {"values": [round(float(x), 6) for x in g],
                        "n_live_not_wd_value": int((g - 0.213622).abs().gt(1e-4).sum()),
                        "median": round(float(g.median()), 6)}
        layers.append(lay)
    out["layers"] = layers

    # ---- layer 18/19 region analysis at the two relevant boundaries
    detail = {}
    for i in (0, 17, 18, 19):
        pre = f"blocks.{i}."
        d = {}
        for mod in MODULES:
            w = sd[pre + mod + ".weight"]
            regions = {}
            for r0, r1 in ((0, 768), (768, 1024), (1024, 1408)):
                for c0, c1 in ((0, 768), (768, 1024), (1024, 1408)):
                    if r0 >= w.shape[0] or c0 >= w.shape[1]:
                        continue
                    rr1 = min(r1, w.shape[0])
                    cc1 = min(c1, w.shape[1])
                    if rr1 <= r0 or cc1 <= c0:
                        continue
                    st = region_stats(w, r0, rr1, c0, cc1)
                    if st["nonzero"] > 0:
                        regions[f"r{r0}:{rr1}_c{c0}:{cc1}"] = st
            d[mod] = regions
        detail[i] = d
    out["region_detail_18_19"] = detail

    if args.full:
        # ---- SVD spectra: trained block vs random block
        def spectrum(w: torch.Tensor) -> list[float]:
            s = torch.linalg.svdvals(w.float())
            s = s / s[0]
            # report first 8 and tail summary
            return [round(float(x), 5) for x in s[:8]] + [round(float(s[-1]), 6)]

        spec = {}
        spec_map = {
            "blocks.0.q[0:768,0:768]": ("msr.q_proj", 0, 768, 0, 768),
            "blocks.0.q[768:1024,0:768]": ("msr.q_proj", 768, 1024, 0, 768),
            "blocks.18.q[0:768,0:768]": ("msr.q_proj", 0, 768, 0, 768),
            "blocks.18.q[768:1024,768:1024]": ("msr.q_proj", 768, 1024, 768, 1024),
            "blocks.18.q[0:768,768:1024]": ("msr.q_proj", 0, 768, 768, 1024),
            "blocks.18.q[768:1024,0:768]": ("msr.q_proj", 768, 1024, 0, 768),
        }
        for name, (mod, r0, r1, c0, c1) in spec_map.items():
            lay_i = int(name.split(".")[1])
            w = sd[f"blocks.{lay_i}.{mod}.weight"][r0:r1, c0:c1]
            if w.numel() == 0 or int((w != 0).sum()) == 0:
                spec[name] = {"empty": True}
                continue
            s = torch.linalg.svdvals(w.float())
            s = s / s[0]
            k = min(8, s.numel())
            spec[name] = {
                "shape": list(w.shape),
                "nonzero_frac": round(float((w != 0).float().mean()), 5),
                "absmax": round(float(w.abs().max()), 5),
                "kurtosis": round(float(((w - w.mean()) ** 4).mean() /
                                        (w.var() ** 2 + 1e-30)), 4),
                "sv_top": [round(float(x), 5) for x in s[:k]],
                "sv_frac_top8": round(float(s[:k].sum()), 5),
                "sv_frac_top32": round(float(s[:min(32, s.numel())].sum()), 5),
            }
        out["spectra"] = spec

        # ---- exact decomposition of the nonzero count
        # hypothesis: 18 layers live block 768x768 (q/k), rows1536/cols768 (v/g/ffn0),
        # rows768/cols1536 (out/ffn2); layers 18/19 live d=1024 / vd=2048
        def predicted_nonzero(d_old: int, vd_old: int) -> int:
            q = d_old * d_old
            k = q
            v = vd_old * d_old
            g = v
            outp = d_old * vd_old
            ffn0 = vd_old * d_old
            ffn2 = d_old * vd_old
            norms = 2 * (2 * 768 + 2 * 40)  # 2 * d + 2 * (d-768) per norm? see below
            return q + k + v + g + outp + ffn0 + ffn2

        out["decomposition"] = {
            "pred_18x_d768_vd1536": 18 * (2 * 768 * 768 + 4 * 1536 * 768),
            "pred_2x_d1024_vd2048": 2 * (2 * 1024 * 1024 + 4 * 2048 * 1024),
            "pred_embed_20000x768": 20000 * 768,
            "measured": nonzero,
            "residual_after_matmul_embed": nonzero - (18 * (2 * 768 * 768 + 4 * 1536 * 768)
                                                      + 2 * (2 * 1024 * 1024 + 4 * 2048 * 1024)
                                                      + 20000 * 768),
        }

    js = json.dumps(out, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(js, encoding="utf-8")
        print(f"wrote {args.out}  total={total:,} nonzero={nonzero:,} dead={total - nonzero:,}")
    else:
        print(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
