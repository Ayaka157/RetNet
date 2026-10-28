"""Function-preserving revival surgery for the v21_export 504M shell.

The shipped checkpoint has 67% exactly-zero parameters because the original width
growth set (a) the new input columns to zero and (b) ``gamma_new`` to zero, so the
new residual channels are a dead side branch with no gradient path.

This script applies the *fixed* growth recipe to the existing trained core:

  * new output rows      -> random, std matched to the live rows of that tensor
  * new input columns    -> stay zero (this is what keeps step-0 logits identical)
  * middle gamma_new     -> 1.0 for channels whose residual input is identically 0
  * final_norm gamma_new -> 0.0 (the output gate that makes step-0 logits identical)
  * embedding new cols   -> N(0, 0.02), the only signal source for the new channels

At step 0: final_norm kills every new channel at the logits, and every consumer's
new input column is zero, so the forward is bit-identical.  Within a few steps the
new columns get gradient (upstream x nonzero new residual), then the new rows do.

Usage:
    python scripts/repair/common_revive.py \
        --src checkpoints/retnet_500m_v21_export \
        --dst checkpoints/repair_probe/v21_revived
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def live_width(w: torch.Tensor) -> tuple[int, int]:
    """(live input columns, live output rows) of a linear weight."""
    cols = int((w.abs().sum(dim=0) != 0).sum())
    rows = int((w.abs().sum(dim=1) != 0).sum())
    return cols, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--dst", default="checkpoints/repair_probe/v21_revived")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--row-std-scale", type=float, default=1.0,
                    help="multiplier on the live-row std used for new rows")
    ap.add_argument("--embed-std", type=float, default=0.02)
    ap.add_argument("--revive-mid-gates", action="store_true", default=True,
                    help="set middle gamma_new=1 for zero-residual channels (default)")
    ap.add_argument("--keep-mid-gates-zero", dest="revive_mid_gates",
                    action="store_false")
    ap.add_argument("--revive-1024-gates", action="store_true", default=False,
                    help="also turn on layers 18/19 gamma_new[0:256] (trained 272M "
                         "channels); this does NOT preserve step-0 logits")
    ap.add_argument("--gamma", choices=["keep", "design", "capped"], default="keep")
    ap.add_argument("--gamma-cap-half-life", type=float, default=8192.0)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    n_layers = int(cfg["num_layers"])
    old_dim = int(cfg["growth_old_dim"])

    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        sd = {k: f.get_tensor(k).clone() for k in f.keys()}
    keys = list(sd.keys())

    gen = torch.Generator().manual_seed(args.seed)
    report: dict = {"src": str(src), "dst": str(dst), "layers": [], "gamma": args.gamma}

    # ---- embedding ---------------------------------------------------------
    emb = sd["embedding.weight"]
    embed_live = live_width(emb)[0]
    n_new_emb = emb.shape[1] - embed_live
    if n_new_emb > 0:
        emb[:, embed_live:] = torch.randn(emb.shape[0], n_new_emb, generator=gen) * args.embed_std
    report["embedding"] = {"live_cols": embed_live, "filled_cols": n_new_emb}

    # ---- per-layer ---------------------------------------------------------
    for i in range(n_layers):
        p = f"blocks.{i}."
        layer: dict = {"layer": i}
        # hidden live width: q_proj input columns
        q = sd[p + "msr.q_proj.weight"]
        h_in, h_out = live_width(q)
        v = sd[p + "msr.v_proj.weight"]
        v_in, v_out = live_width(v)
        assert v_in == h_in, (i, v_in, h_in)
        layer.update({"hidden_in": h_in, "hidden_out": h_out, "value_live": v_out})

        # linear tensors: (key, live_out_rows, live_in_cols)
        specs = [
            ("msr.q_proj.weight", h_out, h_in),
            ("msr.k_proj.weight", h_out, h_in),
            ("msr.v_proj.weight", v_out, h_in),
            ("msr.g_proj.weight", v_out, h_in),
            ("msr.out_proj.weight", h_out, v_out),
            ("ffn.0.weight", sd[p + "ffn.0.weight"].shape[0], h_in),
            ("ffn.2.weight", h_out, sd[p + "ffn.2.weight"].shape[1]),
        ]
        filled = 0
        for key, out_live, in_live in specs:
            w = sd[p + key]
            assert w.shape[0] >= out_live and w.shape[1] >= in_live
            # never trust a dead *input* column to be zero already: zero it explicitly
            if in_live < w.shape[1]:
                w[:, in_live:] = 0.0
            n_rows = w.shape[0] - out_live
            if n_rows > 0:
                ref = w[:out_live, :in_live]
                std = float(ref.std()) if ref.numel() else 0.02
                w[out_live:, :in_live] = (
                    torch.randn(n_rows, in_live, generator=gen) * std * args.row_std_scale)
                # dead rows x dead cols are never used; keep them zero for clarity
                if in_live < w.shape[1]:
                    w[out_live:, in_live:] = 0.0
                filled += n_rows * in_live
            sd[p + key] = w
        layer["filled_weights"] = filled

        # ---- norm gates ----------------------------------------------------
        # gamma_new covers dims [old_dim : d_model].  Channels are dead iff the
        # residual input is identically zero.  For layers 0-17 that is every dim
        # >= old_dim; for the inserted layers 18/19 the 768:1024 block already
        # carries trained residuals and must stay gated off for step-0 identity.
        for nm in ("norm1", "norm2"):
            g = sd[p + nm + ".gamma_new"]
            b = sd[p + nm + ".beta_new"]
            n = g.numel()
            dims = torch.arange(old_dim, old_dim + n)
            if args.revive_mid_gates:
                gate = (dims >= h_in).to(torch.float32)  # 1 where residual is zero
            else:
                gate = torch.zeros(n)
            if args.revive_1024_gates and h_in == 1024:
                gate[:] = 1.0
            g.copy_(gate)
            # IMPORTANT: keep beta_new exactly as found.  Layers 18/19 already
            # carry a *trained* constant bias on the 768:1024 block (the 272M
            # inserted layers); zeroing it changes the forward even when
            # gamma_new is zero.  Newly-grown channels already have beta=0.
            sd[p + nm + ".gamma_new"] = g
            sd[p + nm + ".beta_new"] = b
        layer["gamma_new_on"] = int((sd[p + "norm1.gamma_new"] != 0).sum())

        # ---- attention gamma ----------------------------------------------
        if args.gamma != "keep":
            n_heads = int(cfg["num_heads"])
            if args.gamma == "design":
                g = 1.0 - torch.pow(2.0, -5.0 - torch.arange(n_heads, dtype=torch.float32))
            else:
                hl = torch.logspace(4.0, torch.log2(torch.tensor(args.gamma_cap_half_life)).item(),
                                    n_heads)
                g = torch.exp(-torch.log(torch.tensor(2.0)) / hl)
            sd[p + "msr.gamma"] = g
        report["layers"].append(layer)

    # ---- final norm: output gate stays 0 to preserve logits ----------------
    fn = sd["final_norm.gamma_new"]
    fn.zero_()
    sd["final_norm.gamma_new"] = fn
    sd["final_norm.beta_new"].zero_()

    total = sum(t.numel() for t in sd.values())
    nz = sum(int((t != 0).sum()) for t in sd.values())
    report["params"] = {"total": total, "nonzero": nz, "ratio": nz / total}

    # ---- save --------------------------------------------------------------
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(src / "config.json", dst / "config.json")
    (dst / "revive_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("params", "embedding", "gamma")},
                     indent=2, ensure_ascii=False))
    for L in report["layers"][::6] + report["layers"][-2:]:
        print(L)


if __name__ == "__main__":
    main()
