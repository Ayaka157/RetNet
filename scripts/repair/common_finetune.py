"""Short local fine-tune: stability of the revived model and gamma-extension response.

This is a *signal* experiment on the 3070, not a quality claim: a few hundred steps at
seq 1024 on one CFE shard, evaluated on held-out CFE windows before/after.

    python scripts/repair/common_finetune.py --model checkpoints/repair_probe/v21_revived2 \
        --steps 300 --seq 1024 --lr 5e-5 --gamma none --tag revived
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from retnet_hf import RetNetForCausalLM  # noqa: E402


def val_windows(seq: int, n: int) -> list[torch.Tensor]:
    arr = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy",
                  mmap_mode="r")
    rows = int(arr.shape[0]) // (seq + 1)
    return [torch.from_numpy(np.asarray(arr[r * (seq + 1):(r + 1) * (seq + 1)],
                                        dtype=np.int64))
            for r in range(min(n, rows))]


@torch.no_grad()
def evaluate(model, wins, dev) -> dict:
    model.eval()
    tot = n = 0
    d = []
    for win in wins:
        x = win[:-1].unsqueeze(0).to(dev)
        y = win[1:].unsqueeze(0).to(dev)
        out = model(input_ids=x, labels=y)
        ce = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]),
                             y.reshape(-1), reduction="none")
        tot += float(ce.sum())
        n += ce.numel()
        xs = win[-(256 + 1):-1].unsqueeze(0).to(dev)
        ys = win[-256:].unsqueeze(0).to(dev)
        outs = model(input_ids=xs, labels=ys)
        ce_s = F.cross_entropy(outs.logits.float().reshape(-1, outs.logits.shape[-1]),
                               ys.reshape(-1), reduction="none")
        d.append(float(ce_s.mean() - ce[-256:].mean()))
    model.train()
    return {"val_loss": tot / n, "d_ctx": float(np.mean(d))}


@torch.no_grad()
def newstats(model) -> dict:
    """Track whether the revived slabs actually grow during training."""
    out = {}
    for i in (0, 9, 17, 18, 19):
        live = 768 if i < 18 else 1024
        blk = model.blocks[i]
        q = blk.msr.q_proj.weight
        out[f"L{i}_q_newcol"] = float(q[:, live:].abs().mean())
        out[f"L{i}_q_newrow"] = float(q[live:, :].abs().mean())
        out[f"L{i}_out_newrow"] = float(blk.msr.out_proj.weight[768:, :].abs().mean())
    nz = sum(int((p != 0).sum()) for p in model.parameters())
    total = sum(p.numel() for p in model.parameters())
    out["nonzero_ratio"] = nz / total
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gamma", default="none",
                    help="none | top4:0.99 | floor:0.90 | scale:1.02")
    ap.add_argument("--out", default="logs/repair_finetune.jsonl")
    args = ap.parse_args()

    dev = torch.device("cuda")
    t0 = time.time()
    model = RetNetForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev)
    model.config.mode = "chunkwise"
    model.config.chunk_size = 128
    model.gradient_checkpointing_enable()
    model.train()
    print(f"[load] {args.model} {time.time() - t0:.1f}s", flush=True)

    bases = [b.msr.gamma.detach().clone() for b in model.blocks]
    if args.gamma.startswith("top"):
        k, fl = args.gamma.split(":")[0][3:], float(args.gamma.split(":")[1])
        for i, blk in enumerate(model.blocks):
            g = bases[i].clone()
            idx = torch.topk(g, int(k)).indices
            g[idx] = torch.maximum(g[idx], torch.tensor(fl, device=g.device))
            blk.msr.gamma.data.copy_(g)
    elif args.gamma.startswith("floor"):
        fl = float(args.gamma.split(":")[1])
        for i, blk in enumerate(model.blocks):
            blk.msr.gamma.data.copy_(torch.maximum(bases[i],
                                                   torch.full_like(bases[i], fl)))
    elif args.gamma.startswith("scale"):
        s = float(args.gamma.split(":")[1])
        for i, blk in enumerate(model.blocks):
            blk.msr.gamma.data.copy_((bases[i] * s).clamp(max=0.999999))
    elif args.gamma.startswith("newheads"):
        # only the heads that are dead in the original checkpoint: 12:22 for
        # layers 0-17, 16:22 for layers 18/19.  Free at step 0 (their out_proj
        # columns are zero), but gives the revived heads a long-memory prior.
        lo, hi = (float(x) for x in args.gamma.split(":")[1:3])
        for i, blk in enumerate(model.blocks):
            live = 12 if i < 18 else 16
            n = blk.msr.gamma.numel()
            g = bases[i].clone()
            hl = torch.logspace(float(np.log2(lo)), float(np.log2(hi)), n - live)
            g[live:] = torch.exp(-torch.log(torch.tensor(2.0)) / hl)
            blk.msr.gamma.data.copy_(g)

    wins = val_windows(args.seq, 8)
    before = evaluate(model, wins, dev)
    before_stats = newstats(model)
    print(f"[before] {before}", flush=True)

    data = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_00000.npy",
                   mmap_mode="r")
    n_tok = int(data.shape[0])
    rng = np.random.default_rng(0)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.0,
                              betas=(0.9, 0.95))
    t1 = time.time()
    losses = []
    for step in range(args.steps):
        off = int(rng.integers(0, n_tok - args.seq - 1))
        chunk = np.asarray(data[off:off + args.seq + 1], dtype=np.int64)
        w = torch.from_numpy(chunk).unsqueeze(0).to(dev)
        out = model(input_ids=w[:, :-1], labels=w[:, 1:])
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % 25 == 0 or step == 0:
            dt = time.time() - t1
            print(f"[train] step {step + 1}/{args.steps} loss={np.mean(losses[-25:]):.4f} "
                  f"{dt / (step + 1):.3f}s/step", flush=True)
    after = evaluate(model, wins, dev)
    after_stats = newstats(model)
    rec = {"tag": args.tag, "model": args.model, "gamma": args.gamma,
           "steps": args.steps, "seq": args.seq, "lr": args.lr,
           "before": before, "after": after,
           "slab_before": before_stats, "slab_after": after_stats,
           "train_loss_mean": float(np.mean(losses)),
           "train_loss_last25": float(np.mean(losses[-25:])),
           "sec_per_step": (time.time() - t1) / args.steps,
           "peak_mem_mib": torch.cuda.max_memory_allocated() // (1024 * 1024)}
    print(json.dumps(rec, indent=2), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
