"""Planner verification of the revival surgery (plan_surgery.py).

Subcommands
  identity  : step-0 forward-logit identity between original and revived, fp32 CPU.
  audit     : 5 optimizer steps; every parameter must get a non-zero gradient and
              become non-zero.  This is the test that fails on the shipped recipe.
  loss      : validation loss on a real held-out slice (needs --device cuda to be
              fast; CPU works for tiny slices).
  gammasweep: forward-only loss for several per-head gamma settings (measures the
              cost of changing the decays, no training).

The chunkwise path used by training is RETNET_FAST_CHUNKWISE=1 (the reference
path is bf16-broken); we set it before importing the model.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def _reconfigure():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load(model_dir: str, device: str, dtype: str = "float32"):
    import torch
    from retnet_hf import RetNetForCausalLM
    dt = getattr(torch, dtype)
    m = RetNetForCausalLM.from_pretrained(str(ROOT / model_dir), dtype=dt).to(device)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def val_windows(name: str, seq: int, n_win: int):
    """(x, y) from a pretrain_v2 held-out shard; x/y are [n_win, seq] long."""
    import numpy as np
    import torch
    path = ROOT / "data_cache" / "pretrain_v2" / f"{name}_val.npy"
    arr = np.load(path, mmap_mode="r")
    width = seq + 1
    n = min(n_win, int(arr.shape[0]) // width)
    rows = np.stack([np.asarray(arr[r * width:(r + 1) * width], dtype=np.int64)
                     for r in range(n)])
    x = torch.from_numpy(rows[:, :-1]).contiguous()
    y = torch.from_numpy(rows[:, 1:]).contiguous()
    return x, y


def cmd_identity(args):
    import torch
    x, y = val_windows(args.val, args.seq, 1)
    print(f"[data] {args.val} seq={args.seq}", flush=True)
    a = load(args.orig, args.device).eval()
    with torch.inference_mode():
        oa = a(input_ids=x, labels=y)
    la = oa.logits.float().clone()
    loss_a = float(oa.loss)
    del a, oa
    gc.collect()
    b = load(args.revived, args.device).eval()
    with torch.inference_mode():
        ob = b(input_ids=x, labels=y)
    lb = ob.logits.float().clone()
    loss_b = float(ob.loss)
    dmax = float((la - lb).abs().max())
    dmean = float((la - lb).abs().mean())
    print(f"[orig]    loss={loss_a:.8f}")
    print(f"[revived] loss={loss_b:.8f}")
    print(f"[identity] max|dlogits|={dmax:.6e}  mean|{dmean:.6e}  |dloss|={abs(loss_a - loss_b):.3e}")
    out = {"cmd": "identity", "orig": args.orig, "revived": args.revived,
           "seq": args.seq, "val": args.val, "device": args.device,
           "loss_orig": loss_a, "loss_revived": loss_b,
           "max_dlogits": dmax, "mean_dlogits": dmean,
           "abs_dloss": abs(loss_a - loss_b)}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", args.out)


def _slab_specs() -> list[tuple[str, int, int]]:
    """Per-slab (name, row0, row1) list whose gradient liveness is audited.

    Slabs: q/k rows per head (22×64), v/g rows per head (22×128),
    out_proj/ffn.2 row ranges 0:768 / 768:1024 / 1024:1408, ffn.0 0:live / live:2816.
    The 768:1024 slabs of layers 18/19 are the ones that can be gated (Reviewer A).
    """
    specs = []
    for i in range(20):
        p = f"blocks.{i}."
        for nm, hd in (("msr.q_proj.weight", 64), ("msr.k_proj.weight", 64),
                       ("msr.v_proj.weight", 128), ("msr.g_proj.weight", 128)):
            for h in range(22):
                specs.append((p + nm, h * hd, (h + 1) * hd))
        for nm in ("msr.out_proj.weight", "ffn.2.weight"):
            specs += [(p + nm, 0, 768), (p + nm, 768, 1024), (p + nm, 1024, 1408)]
        ffn_live = 1536 if i < 18 else 2048
        specs += [(p + "ffn.0.weight", 0, ffn_live),
                  (p + "ffn.0.weight", ffn_live, 2816)]
    return specs


def _slab_audit(model) -> list[dict]:
    import torch
    grads = {n: p.grad for n, p in model.named_parameters()}
    dead = []
    for name, r0, r1 in _slab_specs():
        g = grads.get(name)
        if g is None:
            dead.append({"tensor": name, "rows": [r0, r1], "params": r1 - r0,
                         "reason": "grad None"})
            continue
        sub = g[r0:r1]
        amax = float(sub.abs().max()) if sub.numel() else 0.0
        if amax == 0.0:
            dead.append({"tensor": name, "rows": [r0, r1],
                         "params": int(sub.numel())})
    return dead


def cmd_audit(args):
    import torch
    x, y = val_windows(args.val, args.seq, 1)
    m = load(args.revived, args.device)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.0)
    total = sum(p.numel() for p in m.parameters())
    hist = []
    first_dead = None
    slab_hist = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        out = m(input_ids=x, labels=y)
        out.loss.backward()
        g_none = [n for n, p in m.named_parameters() if p.grad is None]
        g_zero = [n for n, p in m.named_parameters()
                  if p.grad is not None and float(p.grad.abs().max()) == 0.0]
        nz = sum(int((p != 0).sum()) for p in m.parameters())
        gnan = [n for n, p in m.named_parameters()
                if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9))
        dead_slabs = _slab_audit(m)
        n_dead_params = sum(d["params"] for d in dead_slabs)
        slab_hist.append({"step": step + 1, "dead_slabs": len(dead_slabs),
                          "dead_params": n_dead_params,
                          "slabs": dead_slabs})
        opt.step()
        rec = {"step": step + 1, "loss": float(out.loss.detach()), "grad_none": len(g_none),
               "grad_zero": len(g_zero), "grad_nonfinite": len(gnan),
               "grad_norm": gn, "nonzero": nz, "total": total,
               "nonzero_ratio": nz / total,
               "dead_slabs": len(dead_slabs), "dead_slab_params": n_dead_params}
        hist.append(rec)
        print(f"[audit] step {step + 1}: loss={rec['loss']:.6f} grad_none={len(g_none)} "
              f"grad_zero={len(g_zero)} grad_nonfinite={len(gnan)} gnorm={gn:.4f} "
              f"nonzero={nz:,}/{total:,} ({nz / total:.6%}) "
              f"dead_slabs={len(dead_slabs)} ({n_dead_params:,} params)", flush=True)
        if dead_slabs:
            print("[audit]   dead slabs:", [(d["tensor"], d["rows"]) for d in dead_slabs],
                  flush=True)
        if step == 0:
            first_dead = g_zero[:20]
            print("[audit] step-0 zero-grad sample:", first_dead, flush=True)
    final_zero = [n for n, p in m.named_parameters()
                  if p.grad is None or float(p.grad.abs().max()) == 0.0]
    print(f"[audit] zero-grad survivors after {args.steps} steps: {len(final_zero)}")
    print("[audit] sample:", final_zero[:20])
    last_slabs = slab_hist[-1]["slabs"] if slab_hist else []
    print(f"[audit] slab audit at step {args.steps}: {len(last_slabs)} dead slabs, "
          f"{sum(d['params'] for d in last_slabs):,} params")
    for d in last_slabs:
        print("   ", d)
    if args.save_woken:
        if args.lr > 1e-5:
            raise SystemExit(
                "--save-woken refused: lr > 1e-5 is the 5-step memorisation trap (one fixed batch). "
                "Use lr <= 1e-6, >=16 distinct batches, and the gates in PLAN_v2 §8.1.1; the default "
                "path is the surgery-manifest preflight, not a woken checkpoint.")
        dst = Path(args.save_woken)
        m.save_pretrained(str(dst), safe_serialization=True)
        nz2 = sum(int((p != 0).sum()) for p in m.parameters())
        tot2 = sum(p.numel() for p in m.parameters())
        print(f"[woken] saved {dst}  nonzero={nz2:,}/{tot2:,} ({nz2 / tot2:.6%}) — "
              f"diagnostic only; see PLAN_v2 §8.1.1 before ever using it")
    out = {"cmd": "audit", "revived": args.revived, "seq": args.seq, "steps": args.steps,
           "lr": args.lr, "device": args.device, "hist": hist,
           "slab_hist": slab_hist,
           "first_step_zero_grad": first_dead or [],
           "survivor_zero_grad": final_zero[:50], "survivor_count": len(final_zero),
           "woken_dir": args.save_woken or ""}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", args.out)


def cmd_loss(args):
    import numpy as np
    import torch
    names = args.vals.split(",")
    rows = []
    m = load(args.model, args.device).eval()
    with torch.inference_mode():
        for nm in names:
            x, y = val_windows(nm, args.seq, args.n_win)
            x, y = x.to(args.device), y.to(args.device)
            tot, tok = 0.0, 0
            for i in range(0, x.shape[0], args.batch):
                out = m(input_ids=x[i:i + args.batch], labels=y[i:i + args.batch])
                n = y[i:i + args.batch].numel()
                tot += float(out.loss) * n
                tok += n
            rows.append({"file": nm, "tokens": tok, "loss": tot / tok})
            print(f"[loss] {nm:28s} {tok:>8,} tok loss={tot / tok:.4f}", flush=True)
    out = {"cmd": "loss", "model": args.model, "seq": args.seq,
           "n_win": args.n_win, "per_file": rows,
           "weighted": sum(r["loss"] * r["tokens"] for r in rows) / sum(r["tokens"] for r in rows)}
    print(f"[loss] weighted={out['weighted']:.6f}")
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", args.out)


def cmd_gammasweep(args):
    import numpy as np
    import torch
    from retnet_hf.modeling_retnet import MultiScaleRetention  # noqa: F401
    m = load(args.model, args.device).eval()
    names = args.vals.split(",")
    data = {}
    for nm in names:
        x, y = val_windows(nm, args.seq, args.n_win)
        data[nm] = (x.to(args.device), y.to(args.device))

    def set_gamma(kind: str):
        for i, blk in enumerate(m.blocks):
            g = blk.msr.gamma.data
            n = g.numel()
            if kind == "keep":
                continue
            if kind == "design":
                g.copy_(1.0 - torch.pow(2.0, -5.0 - torch.arange(n, dtype=torch.float32)))
            elif kind == "ep3":
                from safetensors import safe_open
                with safe_open(str(ROOT / args.ep3 / "model.safetensors"),
                               framework="pt") as f:
                    g.copy_(f.get_tensor(f"blocks.{i}.msr.gamma").clone())
            elif kind.startswith("capped"):
                cap = float(kind.split(":")[1])
                hl = torch.logspace(0.602, float(torch.log10(torch.tensor(cap)).item()),
                                    n)
                g.copy_(torch.exp(-torch.log(torch.tensor(2.0)) / hl))
            elif kind.startswith("scale"):
                f = float(kind.split(":")[1])
                # gamma -> 1 - (1-gamma)*f  (f<1 lengthens decay)
                g.copy_(1.0 - (1.0 - g) * f)
            else:
                raise SystemExit(f"unknown gamma kind {kind}")

    base = None
    rows = []
    with torch.inference_mode():
        for kind in args.kinds.split(","):
            set_gamma(kind if kind != "keep" else "keep")
            per = {}
            for nm, (x, y) in data.items():
                tot, tok = 0.0, 0
                for i in range(0, x.shape[0], args.batch):
                    out = m(input_ids=x[i:i + args.batch], labels=y[i:i + args.batch])
                    n = y[i:i + args.batch].numel()
                    tot += float(out.loss) * n
                    tok += n
                per[nm] = tot / tok
            w = sum(per[k] * data[k][1].numel() for k in per) / sum(
                data[k][1].numel() for k in per)
            if base is None:
                base = w
            rows.append({"gamma": kind, "per_file": per, "weighted": w, "delta": w - base})
            print(f"[gamma] {kind:18s} weighted={w:.5f} delta={w - base:+.5f}", flush=True)
    out = {"cmd": "gammasweep", "model": args.model, "seq": args.seq,
           "n_win": args.n_win, "kinds": args.kinds, "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", args.out)


def cmd_ctxprobe(args):
    """By-position loss at 2048 and the Δ_ctx probe: L(last 256 only) - L(full 2048).

    A positive Δ_ctx means the model actually uses context beyond 256 tokens.
    """
    import numpy as np
    import torch
    m = load(args.model, args.device).eval()
    names = args.vals.split(",")
    per_file = {}
    with torch.inference_mode():
        for nm in names:
            x, y = val_windows(nm, 2048, args.n_win)
            x, y = x.to(args.device), y.to(args.device)
            full = torch.zeros(2048, device=args.device)
            short = torch.zeros(256, device=args.device)
            ntok = 0
            for i in range(x.shape[0]):
                out = m(input_ids=x[i:i + 1], labels=y[i:i + 1])
                lg = out.logits[0].float()
                ce = torch.nn.functional.cross_entropy(
                    lg, y[i], reduction="none")
                full += ce
                ntok += 1
                out2 = m(input_ids=x[i:i + 1, 1792:], labels=y[i:i + 1, 1792:])
                lg2 = out2.logits[0].float()
                ce2 = torch.nn.functional.cross_entropy(lg2, y[i, 1792:], reduction="none")
                short += ce2
            full /= ntok
            short /= ntok
            buckets = [float(full[a:a + 256].mean()) for a in range(0, 2048, 256)]
            rec = {"tokens": ntok * 2048, "loss_2048": float(full.mean()),
                   "loss_last256_context256": float(short.mean()),
                   "delta_ctx": float((short - full[1792:]).mean()),
                   "by_position_256": buckets}
            per_file[nm] = rec
            print(f"[ctx] {nm:26s} L2048={rec['loss_2048']:.4f} "
                  f"L(last256|ctx256)={rec['loss_last256_context256']:.4f} "
                  f"delta_ctx={rec['delta_ctx']:+.5f}", flush=True)
            print("      by-pos:", [round(b, 3) for b in buckets], flush=True)
    out = {"cmd": "ctxprobe", "model": args.model, "n_win": args.n_win,
           "per_file": per_file}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", args.out)


def main(argv=None):
    _reconfigure()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["identity", "audit", "loss", "gammasweep", "ctxprobe"])
    ap.add_argument("--orig", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--revived", default="logs/repair_v21/run/revived")
    ap.add_argument("--model", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--ep3", default="checkpoints/retnet_500m_v15b_ep3")
    ap.add_argument("--val", default="chinese_fineweb_edu_v2")
    ap.add_argument("--vals", default="chinese_fineweb_edu_v2,wikipedia_zh,"
                                      "fineweb_edu,cosmopedia,open_web_math")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--n-win", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--kinds", default="keep,ep3,design,capped:8192")
    ap.add_argument("--save-woken", default="",
                    help="audit only: save the post-audit model here (passes the 95%% preflight)")
    ap.add_argument("--out", default="logs/repair_v21/run/verify.json")
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "audit": cmd_audit, "loss": cmd_loss,
     "gammasweep": cmd_gammasweep, "ctxprobe": cmd_ctxprobe}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
