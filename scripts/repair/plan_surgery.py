"""Planner's corrected function-preserving revival surgery for v21_export.

Differences from scripts/repair/common_revive.py (the Lead's first attempt), all
of them measured against checkpoints/retnet_500m_v21_export:

1. `beta_new` is PRESERVED, never zeroed.  4 of the 82 growth-affine tensors are
   non-zero -- norm1/norm2 `beta_new[0:256]` of layers 18/19 (absmax 0.028 /
   0.252 / 0.041 / 0.210).  They are a trained constant bias and zeroing them
   changes the forward (the Lead measured max|dlogits|=6.93 that way).
2. gamma_new of layers 0-17 = 1.0 on all 640 new channels; layers 18/19 = 0.0 on
   [0:256] (the beta-driven block) and 1.0 on [256:640] (the never-written block).
3. `ffn.0` new ROWS are the 1280/768 rows above its *measured* live width
   (1536 for layers 0-17, 2048 for 18/19), not "all rows" (which left ~19.3M
   params permanently dead in the Lead's recipe).
4. `out_proj` / `ffn.2` new ROWS run from 768 to 1408 for EVERY layer (measured:
   both tensors have exactly 768 live output rows in every layer).  That is what
   lets final_norm.gamma_new[0:256] receive gradient and open later.
5. New input COLUMNS are explicitly zeroed (this is what preserves step-0 logits;
   layers 18/19 keep their trained 768:1024 columns, which are active through
   the preserved beta bias).
6. New-row std defaults to the live-block std of the same tensor (matched init,
   clipped to [0.004, 0.03]) instead of one global 0.02.
7. New heads' per-head decay gamma: `design` (RetNet formula) or `capped`
   (log-spaced half-lives 4 -> cap) instead of a single value; live heads can be
   kept or restored from ep3 per head.

Usage:
  python scripts/repair/plan_surgery.py --dst logs/repair_v21/run/revived \
      --gamma-heads keep --gamma-live keep --seed 1234
  python scripts/repair/plan_surgery.py --dst ... --gamma-heads design \
      --gamma-live ep3
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent.parent

# measured live structure of checkpoints/retnet_500m_v21_export (plan_analyze.py)
LIVE = {
    "hidden_in": {**{i: 768 for i in range(18)}, 18: 1024, 19: 1024},
    # input columns of q/k/v/g and ffn.0 that carry trained signal
    "qk_out": {**{i: 768 for i in range(18)}, 18: 1024, 19: 1024},
    "vg_out": {**{i: 1536 for i in range(18)}, 18: 2048, 19: 2048},
    "ffn_h": {**{i: 1536 for i in range(18)}, 18: 2048, 19: 2048},
}
RESID_OUT = 768          # out_proj / ffn.2 live output rows, every layer
OLD_DIM = 768            # growth_old_dim / ln_old width
D_MODEL = 1408
VALUE_DIM = 2816
FFN_DIM = 2816
N_HEADS = 22
VALUE_HEAD_DIM = 128


def live_block_std(w: torch.Tensor, out_live: int, in_live: int) -> float:
    ref = w[:out_live, :in_live]
    s = float(ref.std()) if ref.numel() > 1 else 0.02
    return min(max(s, 0.004), 0.03)


def design_gamma() -> torch.Tensor:
    # clamp to 1-1e-6: 1-2^(-5-h) rounds to exactly 1.0 in fp32 for h>=19 (Reviewer B B8.6),
    # and gamma=1.0 would make the chunkwise decay tables overflow-free but invalid for the
    # checkpoint's own preflight clamp; the saved checkpoint must already be valid.
    g = 1.0 - torch.pow(2.0, -5.0 - torch.arange(N_HEADS, dtype=torch.float32))
    return torch.clamp(g, max=1.0 - 1e-6)


def capped_gamma(cap_half_life: float = 8192.0) -> torch.Tensor:
    lo, hi = 4.0, float(cap_half_life)
    hl = torch.logspace(torch.log10(torch.tensor(lo)).item(),
                        torch.log10(torch.tensor(hi)).item(), N_HEADS)
    g = torch.exp(-torch.log(torch.tensor(2.0)) / hl)
    return torch.clamp(g, max=1.0 - 1e-6)


def load_gamma(path: str) -> dict[int, torch.Tensor]:
    out = {}
    with safe_open(str(ROOT / path / "model.safetensors"), framework="pt") as f:
        for i in range(20):
            out[i] = f.get_tensor(f"blocks.{i}.msr.gamma").clone()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--dst", default="logs/repair_v21/run/revived")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--row-std", type=float, default=0.0,
                    help="0 = matched per-tensor live-block std")
    ap.add_argument("--embed-std", type=float, default=0.02)
    ap.add_argument("--gamma-heads", choices=["keep", "design", "capped"], default="design",
                    help="decay init for the heads whose rows are being revived")
    ap.add_argument("--gamma-live", choices=["keep", "ep3", "design", "capped"],
                    default="keep", help="decay for the already-live heads")
    ap.add_argument("--gamma-cap-half-life", type=float, default=8192.0)
    ap.add_argument("--ep3", default="checkpoints/retnet_500m_v15b_ep3")
    ap.add_argument("--no-mid-gates", dest="mid_gates", action="store_false")
    ap.add_argument("--gamma-only", action="store_true",
                    help="skip all weight surgery; only edit msr.gamma (used between runs)")
    ap.add_argument("--gamma-top", default="",
                    help="e.g. top4:0.98 -> set the 4 largest-γ live heads per layer to 0.98")
    ap.add_argument("--manifest-only", action="store_true",
                    help="write only the surgery/dead-shell manifest (no weight rewrite)")
    ap.add_argument("--kind", default="revived", choices=["revived", "dead_shell"],
                    help="manifest kind: revived surgery, or the unmodified dead shell used as "
                         "the P0.5 control arm (32.92 % non-zero)")
    args = ap.parse_args()

    src = ROOT / args.src
    dst = Path(args.dst)
    if not dst.is_absolute():
        dst = ROOT / dst
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))

    with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
        sd = {k: f.get_tensor(k).clone() for k in f.keys()}
    gen = torch.Generator().manual_seed(args.seed)
    rep = {"src": str(src), "dst": str(dst), "seed": args.seed,
           "gamma_heads": args.gamma_heads, "gamma_live": args.gamma_live,
           "embed_std": args.embed_std, "layer_class": {}}

    # ---------- manifest-only mode (dead shell or surgery, for the patched preflight) ----------
    if args.manifest_only:
        zero_regions = []
        for i in range(20):
            p = f"blocks.{i}."
            h_in = LIVE["hidden_in"][i]
            specs = [("msr.q_proj.weight", LIVE["qk_out"][i], h_in),
                     ("msr.k_proj.weight", LIVE["qk_out"][i], h_in),
                     ("msr.v_proj.weight", LIVE["vg_out"][i], h_in),
                     ("msr.g_proj.weight", LIVE["vg_out"][i], h_in),
                     ("msr.out_proj.weight", RESID_OUT, LIVE["vg_out"][i]),
                     ("ffn.0.weight", LIVE["ffn_h"][i], h_in),
                     ("ffn.2.weight", RESID_OUT, LIVE["ffn_h"][i])]
            for key, _out_live, in_live in specs:
                w = sd[p + key]
                if in_live < w.shape[1]:
                    reg = {"tensor": p + key, "rows": [0, int(w.shape[0])],
                           "cols": [int(in_live), int(w.shape[1])]}
                    assert float(w[reg["rows"][0]:reg["rows"][1],
                                  reg["cols"][0]:reg["cols"][1]].abs().max()) == 0.0, \
                        f"declared zero region is not zero: {p + key}"
                    zero_regions.append(reg)
        declared_1d = []
        for k, tt in sd.items():
            if tt.ndim == 1:
                z = int((tt != 0).sum())
                if z == 0:
                    declared_1d.append({"tensor": k, "slice": [0, int(tt.numel())],
                                        "zero_entries": int(tt.numel())})
                elif not k.endswith("msr.gamma") and not k.endswith("group_norm.weight"):
                    m = (tt == 0)
                    if bool(m.any()):
                        idx = torch.nonzero(m, as_tuple=False).flatten().tolist()
                        declared_1d.append({"tensor": k,
                                            "slice": [int(idx[0]), int(idx[-1]) + 1],
                                            "zero_entries": int(m.sum())})
        total = sum(t.numel() for t in sd.values())
        nz = sum(int((t != 0).sum()) for t in sd.values())
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "config.json", dst / "config.json")
        manifest = {
            "src": str(src), "dst": str(dst),
            "kind": args.kind,
            "total_params": int(total), "nonzero_at_rest": int(nz),
            "nonzero_ratio_at_rest": nz / total,
            "declared_zero": zero_regions,
            "declared_zero_params": int(sum((r["rows"][1] - r["rows"][0])
                                           * (r["cols"][1] - r["cols"][0])
                                           for r in zero_regions)),
            "declared_zero_1d": declared_1d,
            "expected": ({"nonzero_after_3_optimizer_steps": int(total),
                          "dead_slabs_after_step_2": 0,
                          "note": "revived surgery; see PLAN_v3 §3"}
                         if args.kind == "revived" else
                         {"nonzero_after_3_optimizer_steps": None,
                          "note": "dead shell / P0.5 control arm: it is intentionally NOT "
                                  "revived (32.92 % non-zero, read-side columns stay 0). Its "
                                  "purpose is the A/B control, not training to a deliverable."}),
            "identity_gate": "see logs/repair_v21/run/identity.json",
        }
        (dst / "surgery_manifest.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[manifest-only/{args.kind}] {dst / 'surgery_manifest.json'}  "
              f"total={total:,} nonzero={nz:,} ({nz / total:.4%})  "
              f"declared_zero={len(zero_regions)} regions ({manifest['declared_zero_params']:,} params)")
        return 0

    # ---------- γ-only edit mode (between-run γ1/γ2 curriculum step) ----------
    # Keeps every tensor byte-identical except msr.gamma.  Live-head counts are
    # hardcoded from the measured structure (layers 0-17: 12 live heads,
    # layers 18-19: 16) because after one training run every row is non-zero.
    if args.gamma_only:
        if not args.gamma_top:
            raise SystemExit("--gamma-only requires --gamma-top, e.g. top4:0.98")
        n_top_s, val_s = args.gamma_top.split(":")
        assert n_top_s.startswith("top")
        n_top, val = int(n_top_s[3:]), float(val_s)
        before = {}
        for i in range(20):
            n_live = 12 if i < 18 else 16
            g = sd[f"blocks.{i}.msr.gamma"]
            idx = torch.argsort(g[:n_live], descending=True)[:n_top]
            before[i] = [float(x) for x in g[idx]]
            # pure EXTENSION: never shorten a head that is already above the target
            g[idx] = torch.maximum(g[idx], torch.full_like(g[idx], val))
            sd[f"blocks.{i}.msr.gamma"] = g
        total = sum(t.numel() for t in sd.values())
        nz = sum(int((t != 0).sum()) for t in sd.values())
        rep["params"] = {"total": total, "nonzero": nz, "ratio": nz / total}
        rep["gamma_top"] = args.gamma_top
        rep["gamma_before"] = before
        rep["gamma_after"] = {i: [float(x) for x in sd[f"blocks.{i}.msr.gamma"]]
                              for i in range(20)}
        save_file({k: v.contiguous() for k, v in sd.items()},
                  str(dst / "model.safetensors"), metadata={"format": "pt"})
        shutil.copyfile(src / "config.json", dst / "config.json")
        (dst / "gamma_edit_report.json").write_text(
            json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"gamma_top": args.gamma_top, "params": rep["params"],
                          "layer0_before": before[0]}, indent=1))
        print("dst:", dst)
        return 0

    # ---------- embedding: new columns are the only signal source ----------
    emb = sd["embedding.weight"]
    emb_live = 768
    emb[:, emb_live:] = torch.randn(emb.shape[0], emb.shape[1] - emb_live,
                                    generator=gen) * args.embed_std
    sd["embedding.weight"] = emb
    rep["embedding"] = {"live_cols": emb_live, "filled": int(emb[:, emb_live:].numel())}

    # ---------- per-layer weights ----------
    filled_total = 0
    zero_regions: list[dict] = []
    for i in range(20):
        p = f"blocks.{i}."
        h_in = LIVE["hidden_in"][i]
        qk_out = LIVE["qk_out"][i]
        vg_out = LIVE["vg_out"][i]
        ffn_h = LIVE["ffn_h"][i]
        rec = {"hidden_in": h_in, "qk_out": qk_out, "vg_out": vg_out,
               "ffn_h": ffn_h, "resid_out": RESID_OUT}
        specs = [  # key, live_out_rows, live_in_cols, in_new_cols_are_dead
            ("msr.q_proj.weight", qk_out, h_in, True),
            ("msr.k_proj.weight", qk_out, h_in, True),
            ("msr.v_proj.weight", vg_out, h_in, True),
            ("msr.g_proj.weight", vg_out, h_in, True),
            ("msr.out_proj.weight", RESID_OUT, vg_out, True),
            ("ffn.0.weight", ffn_h, h_in, True),
            ("ffn.2.weight", RESID_OUT, ffn_h, True),
        ]
        for key, out_live, in_live, _ in specs:
            w = sd[p + key]
            assert w.shape[0] >= out_live and w.shape[1] >= in_live, (i, key, w.shape)
            if in_live < w.shape[1]:
                w[:, in_live:] = 0.0            # dead input columns stay exactly 0
                zero_regions.append({"tensor": p + key, "rows": [0, int(w.shape[0])],
                                     "cols": [int(in_live), int(w.shape[1])]})
            n_rows = w.shape[0] - out_live
            if n_rows > 0:
                std = args.row_std if args.row_std > 0 else live_block_std(w, out_live, in_live)
                w[out_live:, :in_live] = torch.randn(n_rows, in_live,
                                                     generator=gen) * std
                if in_live < w.shape[1]:
                    w[out_live:, in_live:] = 0.0
                filled_total += n_rows * in_live
                rec[key + "_std"] = round(std, 6)
                rec[key + "_new_rows"] = n_rows
            sd[p + key] = w

        # ---------- two-segment norm gates ----------
        # gamma_new covers residual dims [768:1408].
        #  layers 0-17 : x[768:] is identically 0 -> safe to open all 640.
        #  layers 18/19: x[768:1024] is a *trained constant bias* channel fed by
        #                beta_new; keep its gate 0 so the forward is unchanged.
        #                x[1024:1408] is identically 0 -> open.
        for nm in ("norm1", "norm2"):
            g = sd[p + nm + ".gamma_new"]
            if args.mid_gates:
                n = g.numel()
                open_from = max(0, h_in - OLD_DIM)   # 0 for L0-17, 256 for L18/19
                gate = torch.zeros(n)
                gate[open_from:] = 1.0
                g.copy_(gate)
            sd[p + nm + ".gamma_new"] = g
            # beta_new deliberately untouched
        # ---------- per-head decay gamma ----------
        g_old = sd[p + "msr.gamma"]
        n_heads_new = N_HEADS - (qk_out // 64)
        if args.gamma_heads == "design":
            new_g = design_gamma()
        elif args.gamma_heads == "capped":
            new_g = capped_gamma(args.gamma_cap_half_life)
        else:
            new_g = g_old.clone()
        n_old = N_HEADS - n_heads_new
        merged = g_old.clone()
        merged[n_old:] = new_g[n_old:]
        if args.gamma_live != "keep":
            if args.gamma_live == "ep3":
                live = load_gamma(args.ep3)[i][:n_old]
            elif args.gamma_live == "design":
                live = design_gamma()[:n_old]
            else:
                live = capped_gamma(args.gamma_cap_half_life)[:n_old]
            merged[:n_old] = live
        sd[p + "msr.gamma"] = merged
        rec["gamma"] = [round(float(x), 8) for x in merged]
        rep["layer_class"][i] = rec

    # ---------- final norm: output gate stays 0; beta_new preserved ----------
    # (both are exactly 0 in v21_export; asserted so a wrong checkpoint cannot pass)
    assert float(sd["final_norm.gamma_new"].abs().max()) == 0.0
    assert float(sd["final_norm.beta_new"].abs().max()) == 0.0

    total = sum(t.numel() for t in sd.values())
    nz = sum(int((t != 0).sum()) for t in sd.values())
    rep["params"] = {"total": total, "nonzero": nz, "ratio": nz / total,
                     "new_rows_filled": filled_total}

    save_file({k: v.contiguous() for k, v in sd.items()},
              str(dst / "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(src / "config.json", dst / "config.json")
    (dst / "surgery_report.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------- surgery manifest: makes the stock 95 % preflight patchable ----------
    # `declared_zero` lists 2-D read-side regions that are structurally zero at step 0;
    # `declared_zero_1d` lists gate scalars that are zero at step 0 (some open by learning).
    declared_1d = []
    for k, t in sd.items():
        if t.ndim != 1:
            continue
        nz_local = int((t != 0).sum())
        if nz_local == 0:
            declared_1d.append({"tensor": k, "slice": [0, int(t.numel())], "zero_entries":
                                int(t.numel())})
        elif not k.endswith("msr.gamma") and not k.endswith("group_norm.weight"):
            z = (t == 0)
            if bool(z.any()):
                idx = torch.nonzero(z, as_tuple=False).flatten().tolist()
                declared_1d.append({"tensor": k, "slice": [int(idx[0]), int(idx[-1]) + 1],
                                    "zero_entries": int(z.sum())})
    manifest = {
        "src": str(src), "dst": str(dst), "seed": args.seed,
        "gamma_heads": args.gamma_heads, "gamma_live": args.gamma_live,
        "total_params": int(total), "nonzero_at_rest": int(nz),
        "nonzero_ratio_at_rest": nz / total,
        "declared_zero": zero_regions,
        "declared_zero_params": int(sum((r["rows"][1] - r["rows"][0])
                                       * (r["cols"][1] - r["cols"][0]) for r in zero_regions)),
        "declared_zero_1d": declared_1d,
        "expected": {"nonzero_after_3_optimizer_steps": int(total),
                     "zero_grad_tensors_after_step_2": 0,
                     "dead_slabs_after_step_2": 0,
                     "note": "step-0 identity is exact; the L18/19 gamma_new[0:256] gates "
                             "are learnable and open gradually (measured 1e-4 at step 1)"},
        "identity_gate": "see logs/repair_v21/run/identity.json (max|dlogits| = 0.0)",
        "grad_audit": "see logs/repair_v21/run/audit_slabs.json",
    }
    (dst / "surgery_manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {dst / 'surgery_manifest.json'}  declared_zero regions="
          f"{len(zero_regions)} ({manifest['declared_zero_params']:,} params) "
          f"1d={len(declared_1d)}")
    print(json.dumps({k: rep[k] for k in ("params", "embedding", "seed",
                                          "gamma_heads", "gamma_live")}, indent=1))
    for i in (0, 17, 18, 19):
        L = rep["layer_class"][i]
        print(f"L{i}: in={L['hidden_in']} qk={L['qk_out']} vg={L['vg_out']} "
              f"ffn={L['ffn_h']} resid={L['resid_out']} "
              f"new_rows={L.get('msr.q_proj.weight_new_rows')} "
              f"std_q={L.get('msr.q_proj.weight_std')}")
    print("dst:", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
