"""Planner analysis of `checkpoints/retnet_500m_v21_export` (read-only).

Answers, by measurement rather than by trusting the brief:
  A. exact parameter / non-zero structure per tensor, and per head block;
  B. which dims of each layer are *effectively* live (activations, not weights);
  C. gamma / growth-affine values per layer per head;
  D. data inventory token counts (pretrain_v2 shards, by source).

Usage:
  python scripts/repair/plan_analyze.py tensors  --ckpt checkpoints/retnet_500m_v21_export
  python scripts/repair/plan_analyze.py acts     --ckpt checkpoints/retnet_500m_v21_export
  python scripts/repair/plan_analyze.py data     --dir data_cache/pretrain_v2
All output is JSON on stdout (progress on stderr).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def _cfg(args):
    import torch  # noqa: F401
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(args.ckpt)
    m.eval()
    return m


def cmd_tensors(args):
    """Per-tensor + per-head-block live structure straight from the file."""
    cfg = json.loads((Path(args.ckpt) / "config.json").read_text(encoding="utf-8"))
    d = int(cfg["d_model"]); H = int(cfg["num_heads"]); L = int(cfg["num_layers"])
    vd = int(cfg["value_dim"]); fd = int(cfg["ffn_dim"]); V = int(cfg["vocab_size"])
    kd = d // H; vhd = vd // H
    # head_block_*: the 143M model had d_kd768 = 768 / 64 = 12 heads.
    old = int(cfg.get("growth_old_dim", 0) or 0)

    from safetensors import safe_open
    import torch
    path = Path(args.ckpt) / "model.safetensors"
    out = {"config": cfg, "d_model": d, "heads": H, "layers": L, "kd": kd,
           "value_head_dim": vhd, "growth_old_dim": old,
           "total_params": 0, "nonzero_params": 0, "tensors": {}}
    per_layer = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        out["n_state_dict_keys"] = len(keys)
        for k in keys:
            t = f.get_tensor(k)
            n = t.numel()
            nz = int(torch.count_nonzero(t).item())
            rec = {"shape": list(t.shape), "numel": n, "nonzero": nz}
            if t.numel() and t.numel() <= 10:
                rec["values"] = [round(float(x), 8) for x in t.reshape(-1)]
            out["tensors"][k] = rec
            out["total_params"] += n
            out["nonzero_params"] += nz

            if k.endswith("msr.gamma") or k.endswith("gamma"):
                pass
            if t.ndim == 2:
                # row/col liveness
                rows = torch.nonzero(t.any(dim=1), as_tuple=False).flatten().tolist()
                cols = torch.nonzero(t.any(dim=0), as_tuple=False).flatten().tolist()
                rec["live_rows"] = (rows[0], rows[-1], len(rows)) if rows else None
                rec["live_cols"] = (cols[0], cols[-1], len(cols)) if cols else None
                # head-structured block liveness for msr projections
                if ".msr." in k:
                    o, i = t.shape
                    if k.endswith(("q_proj.weight", "k_proj.weight")):
                        rb, cb = kd, kd
                    elif k.endswith(("v_proj.weight", "g_proj.weight")):
                        rb, cb = vhd, kd
                    else:  # out_proj
                        rb, cb = kd, vhd
                    nr, nc = o // rb, i // cb
                    live = [[int(torch.count_nonzero(t[r * rb:(r + 1) * rb,
                                                     c * cb:(c + 1) * cb]).item()),
                             rb * cb] for r in range(nr) for c in range(nc)]
                    rec["head_blocks_live"] = live
                    rec["head_blocks_frac"] = [
                        (int(torch.count_nonzero(t[r * rb:(r + 1) * rb,:]).item()))
                        for r in range(nr)]
    # per-layer summary derived from the per-tensor data
    for i in range(L):
        p = f"blocks.{i}."
        row = {"layer": i}
        for name in ("msr.q_proj.weight", "msr.v_proj.weight", "msr.out_proj.weight",
                     "ffn.0.weight", "ffn.2.weight", "norm1.gamma_new", "norm2.gamma_new",
                     "msr.gamma", "msr.group_norm.weight"):
            t = out["tensors"].get(p + name)
            if t is None:
                continue
            if name == "msr.gamma":
                row["gamma"] = [round(float(x), 6) for x in
                                torch.tensor(t.get("values", []))] if "values" in t else None
                row["gamma_nonzero"] = t["nonzero"]
            elif name.endswith("gamma_new"):
                row[name] = {"nonzero": t["nonzero"], "numel": t["numel"],
                             "absmax": None}
            else:
                row[name + ".live_rows"] = t.get("live_rows")
                row[name + ".live_cols"] = t.get("live_cols")
        per_layer.append(row)
    out["per_layer"] = per_layer
    json.dump(out, sys.stdout, indent=1)
    print()


def cmd_acts(args):
    """Effective liveness by forward hook: per-dim absmax of each layer's
    norm1/norm2/final_norm output and of the residual stream."""
    import numpy as np
    import torch
    m = _cfg(args)
    m.config.mode = "chunkwise"
    m.config.chunk_size = int(getattr(m.config, "chunk_size", 128) or 128)

    val = Path(args.val) if args.val else None
    if val and val.exists():
        arr = np.load(val, mmap_mode="r")
        n = min(args.seq, int(arr.shape[0]))
        ids = np.asarray(arr[:n], dtype=np.int64)
        x = torch.from_numpy(ids).unsqueeze(0)
        src = str(val)
    else:
        x = torch.randint(1, m.config.vocab_size, (1, args.seq))
        src = "random"

    d = m.config.d_model
    rec = {}
    hooks = []

    def mk(name):
        def fn(mod, inp, outp):
            a = outp.detach()
            if a.ndim == 3:
                a = a.reshape(-1, a.shape[-1])
            amax = a.abs().amax(dim=0).float().cpu()
            # per-64-dim block; report count of blocks whose absmax > thresh
            nb = amax.numel() // 64
            blocks = amax[:nb * 64].reshape(nb, 64).amax(dim=1)
            rec[name] = {"dim": int(amax.numel()),
                         "nonzero_dims": int((amax > 1e-6).sum().item()),
                         "blocks64": [round(float(v), 6) for v in blocks]}
        return fn

    for i, blk in enumerate(m.blocks):
        hooks.append(blk.norm1.register_forward_hook(mk(f"L{i}.norm1")))
        hooks.append(blk.norm2.register_forward_hook(mk(f"L{i}.norm2")))
        # residual streams: after block
        hooks.append(blk.register_forward_hook(mk(f"L{i}.block_out")))
    hooks.append(m.final_norm.register_forward_hook(mk("final_norm")))
    with torch.inference_mode():
        out = m(input_ids=x)
    for h in hooks:
        h.remove()
    res = {"source": src, "seq": int(x.shape[1]), "acts": rec,
           "logits_absmax": float(out.logits.abs().max())}
    json.dump(res, sys.stdout, indent=1)
    print()


def cmd_data(args):
    """Token counts per pretrain shard and grouped per source."""
    import numpy as np
    d = Path(args.dir)
    files = sorted(d.glob("*.npy"))
    rows = []
    tot = 0
    for f in files:
        a = np.load(f, mmap_mode="r")
        n = int(a.size)
        tot += n
        rows.append({"file": f.name, "shape": list(a.shape), "dtype": str(a.dtype),
                     "tokens": n})
    groups = {}
    for r in rows:
        name = r["file"]
        src = name.split("_train_")[0] if "_train_" in name else (
            name.replace(".npy", "").rsplit("_val", 1)[0])
        groups.setdefault(src, {"tokens": 0, "files": 0})
        groups[src]["tokens"] += r["tokens"]
        groups[src]["files"] += 1
    json.dump({"dir": str(d), "total_tokens": tot, "files": rows,
               "groups": groups}, sys.stdout, indent=1)
    print()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tensors", "acts", "data"])
    ap.add_argument("--ckpt", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--val", default="")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--dir", default="data_cache/pretrain_v2")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    {"tensors": cmd_tensors, "acts": cmd_acts, "data": cmd_data}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
