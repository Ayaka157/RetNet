#!/usr/bin/env python3
"""Teacher-forced needle-retrieval probe for the retrieval pilot checkpoints.

Scores the fixed val pack (dev-slice holdout docs, same needle template as the gate evaluator):
  digit_acc = fraction of the 5 answer-digit positions whose argmax is correct
  item_acc  = fraction of rows with all 5 correct

Usage: python scripts/longctx/needle_probe.py --model <dir> --tag <tag>
       [--data data_cache/needle/val_16k] [--batch 1] [--out logs/longctx/needle_probe.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from retnet_hf import RetNetForCausalLM  # noqa: E402


def pin_gamma(model, model_dir):
    d = model_dir if os.path.isabs(model_dir) else os.path.join(ROOT, model_dir)
    sd = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(d, f)))
    params = dict(model.named_parameters())
    n = 0
    for k, v in sd.items():
        if k.endswith(".msr.gamma") and k in params:
            p = params[k]
            p.data = v.detach().float().to(p.device)
            p.requires_grad_(False)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="data_cache/needle/val_16k")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="logs/longctx/needle_probe.jsonl")
    args = ap.parse_args()
    dd = args.data if os.path.isabs(args.data) else os.path.join(ROOT, args.data)
    ids = np.load(os.path.join(dd, "val.ids.npy"), mmap_mode="r")
    model = RetNetForCausalLM.from_pretrained(
        args.model if os.path.isabs(args.model) else os.path.join(ROOT, args.model),
        dtype=torch.bfloat16).to(args.device).eval()
    model.config.mode = "chunkwise"
    model.config.chunk_size = 128
    n_g = pin_gamma(model, args.model)
    t0 = time.time()
    correct = total = items_ok = 0
    with torch.no_grad():
        for s in range(0, len(ids), args.batch):
            e = min(s + args.batch, len(ids))
            x = torch.tensor(np.asarray(ids[s:e]), dtype=torch.long, device=args.device)
            logits = model._forward_hidden(x[:, :-1], mode="chunkwise", chunk_size=128)
            pred = logits[:, -5:, :].argmax(-1)          # [B,5]
            tgt = x[:, -5:]
            ok = (pred == tgt)
            correct += int(ok.sum())
            total += int(ok.numel())
            items_ok += int(ok.all(dim=1).sum())
    rec = {"tag": args.tag, "model": args.model, "rows": int(len(ids)),
           "digit_acc": round(correct / max(total, 1), 6),
           "item_acc": round(items_ok / max(len(ids), 1), 6),
           "gamma_pinned": n_g, "seconds": round(time.time() - t0, 1)}
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
