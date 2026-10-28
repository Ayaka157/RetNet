"""Reviewer-B probe: gamma re-init effect on long-context loss and delta_ctx.

Measures, on real held-out `pretrain_v2` val shards, the loss of the v21_export
checkpoint under several per-head gamma schedules, plus a *position-resolved*
loss curve and a clean delta_ctx counterfactual:

    delta_ctx = L(last 512 tokens | NO prefix state, absolute rotary offset kept)
              - L(last 512 tokens | 1536-token prefix state)

The counterfactual keeps the same tokens and the same absolute positions; only
the recurrent state is reset at the chunk boundary 1536 (= 12 * 128).  Both runs
use mode=chunkwise, chunk=128, fp32 -- the training-time math.

CPU-only by default so it never competes with another agent for the 8 GB 3070.

    python scripts/repair/verify_b_gamma.py --windows 2 --candidates current,logspace,orig
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CHUNK = 128
D_MODEL = 1408
SEQ = 2048


def make_gamma(kind: str, H: int = 22) -> torch.Tensor:
    if kind == "current":
        return None
    if kind == "orig":
        return (1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float64))).float()
    if kind.startswith("logspace"):
        # logspace:tau_min:tau_max
        parts = kind.split(":")
        tmin = float(parts[1]) if len(parts) > 1 else 128.0
        tmax = float(parts[2]) if len(parts) > 2 else 8192.0
        frac = torch.linspace(0.0, 1.0, steps=H, dtype=torch.float64)
        tau = tmin * (tmax / tmin) ** frac
        return torch.pow(0.5, 1.0 / tau).float()
    raise ValueError(kind)


def half_life(g: float) -> float:
    return float("inf") if g >= 1.0 else math.log(0.5) / math.log(g)


def load_model(path: str):
    from retnet_hf import RetNetForCausalLM
    t0 = time.time()
    m = RetNetForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = CHUNK
    print(f"[load] {path} fp32 cpu mode=chunkwise chunk={CHUNK} ({time.time()-t0:.1f}s)", flush=True)
    return m


def windows_from(shard: str, n_windows: int):
    arr = np.load(ROOT / shard, mmap_mode="r").reshape(-1)
    width = SEQ + 1
    n_rows = arr.shape[0] // width
    take = min(n_windows, n_rows)
    out = []
    for r in range(take):
        chunk = np.asarray(arr[r * width:(r + 1) * width], dtype=np.int64)
        out.append(torch.from_numpy(chunk).unsqueeze(0))
    print(f"[data] {shard}: {arr.shape[0]:,} tok -> {n_rows} windows, using {take}", flush=True)
    return out


@torch.inference_mode()
def full_window_position_losses(model, win):
    """win: [1, 2049] int64. Returns per-position CE [2048] (loss at t predicts t+1)."""
    x, y = win[:, :-1], win[:, 1:]
    logits = model(input_ids=x).logits
    V = logits.shape[-1]
    ce = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1), reduction="none")
    return ce.reshape(1, SEQ)[0]


@torch.inference_mode()
def suffix_loss(model, win, ctx_len: int, use_prefix_state: bool):
    """Loss on tokens at positions [ctx_len, SEQ) predicting [ctx_len+1, SEQ+1).

    use_prefix_state=True : run the prefix chunks first, carry the recurrent state.
    False                 : state starts at zero; absolute rotary offset = ctx_len.
    """
    x = win[:, :SEQ]
    y = win[:, 1:]
    if use_prefix_state:
        prefix = x[:, :ctx_len]
        _, states = model._forward_hidden(prefix, mode="chunkwise",
                                          return_state=True, chunk_size=CHUNK)
        out = model._forward_hidden(x[:, ctx_len:], mode="chunkwise", states=states,
                                    offset=ctx_len, chunk_size=CHUNK)
    else:
        out = model._forward_hidden(x[:, ctx_len:], mode="chunkwise", states=None,
                                    offset=ctx_len, chunk_size=CHUNK)
    V = out.shape[-1]
    ce = F.cross_entropy(out.reshape(-1, V).float(), y[:, ctx_len:].reshape(-1),
                         reduction="none")
    return float(ce.mean())


def bucket_losses(ce):
    bounds = [(0, 128), (128, 512), (512, 1024), (1024, 1536), (1536, 2048)]
    return [(a, b, float(ce[a:b].mean())) for a, b in bounds]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--shard", default="data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--candidates", default="current,logspace:128:8192,logspace:128:2048,orig")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=1536, help="delta_ctx split point (multiple of 128)")
    ap.add_argument("--validate-split", action="store_true", default=True,
                    help="check that prefix+suffix == full-window loss (protocol sanity)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    model = load_model(args.model)
    wins = windows_from(args.shard, args.windows)
    H = model.config.num_heads

    # layer-0 old gamma values for reference
    g0 = model.blocks[0].msr.gamma.detach().float()
    print(f"[gamma] current per-head values (layer 0): "
          f"{[round(float(v), 4) for v in g0]}", flush=True)

    results = []
    for kind in args.candidates.split(","):
        g_new = make_gamma(kind, H)
        if g_new is not None:
            with torch.no_grad():
                for blk in model.blocks:
                    blk.msr.gamma.copy_(g_new.to(blk.msr.gamma.dtype))
        with torch.no_grad():
            gg = model.blocks[0].msr.gamma.float()
        hls = [half_life(float(v)) for v in gg]
        print(f"\n=== candidate {kind} ===", flush=True)
        print(f"  gamma range {float(gg.min()):.6f}..{float(gg.max()):.6f}  "
              f"half-life {min(hls):.1f}..{max(hls):.1f} tok  "
              f"distinct={len(set(round(float(v),8) for v in gg))}", flush=True)

        t0 = time.time()
        win_ces, dctxs, abl, ctxs = [], [], [], []
        for wi, win in enumerate(wins):
            ce = full_window_position_losses(model, win)
            win_ces.append(ce)
            a = suffix_loss(model, win, args.ctx_len, use_prefix_state=False)
            c = suffix_loss(model, win, args.ctx_len, use_prefix_state=True)
            if args.validate_split and wi == 0:
                full_tail = float(ce[args.ctx_len:].mean())
                print(f"  [protocol] suffix-with-state={c:.6f} vs full-window-tail="
                      f"{full_tail:.6f}  |diff|={abs(c-full_tail):.2e}", flush=True)
            abl.append(a)
            ctxs.append(c)
            dctxs.append(a - c)
            print(f"  win{wi}: mean={float(ce.mean()):.5f}  "
                  + " ".join(f"[{a_}:{b_}]={v:.5f}" for a_, b_, v in bucket_losses(ce)), flush=True)
        mean_ce = torch.stack(win_ces).mean(dim=0)
        rec = {
            "candidate": kind,
            "loss_mean": float(mean_ce.mean()),
            "buckets": bucket_losses(mean_ce),
            "delta_ctx": float(np.mean(dctxs)),
            "loss_ablated_tail": float(np.mean(abl)),
            "loss_context_tail": float(np.mean(ctxs)),
            "gamma_min": float(gg.min()), "gamma_max": float(gg.max()),
            "half_life_min": min(hls), "half_life_max": max(hls),
            "seconds": time.time() - t0,
        }
        print(f"  mean loss={rec['loss_mean']:.5f}  delta_ctx={rec['delta_ctx']:+.5f} "
              f"(ablated={rec['loss_ablated_tail']:.5f} contextual={rec['loss_context_tail']:.5f}) "
              f"[{rec['seconds']:.0f}s]", flush=True)
        results.append(rec)

    print("\n== summary ==")
    base = results[0]["loss_mean"]
    for r in results:
        print(f"{r['candidate']:<22} loss={r['loss_mean']:.5f} (d={r['loss_mean']-base:+.5f}) "
              f"delta_ctx={r['delta_ctx']:+.5f} "
              f"tail_ablated={r['loss_ablated_tail']:.5f} tail_ctx={r['loss_context_tail']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
