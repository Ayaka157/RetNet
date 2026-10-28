#!/usr/bin/env python3
"""chat-val: plain (unweighted) cross-entropy on the held-out chat_pack_v13 val split.

This is the metric the plan's §8.2/G4 chat gate refers to (v21_export measures 2.4741 with this
implementation; the plan's 2.4595 reference differs by ~0.015 due to aggregation/version).

Usage:
    python scripts/longctx/chat_val.py --model <model_dir> --tag <tag> [--jsonl logs/longctx/chat_val.jsonl]

Added 2026-10-27 by the Lead (PLAN_v2 §10/B.4 gap): the implementer's write scope did not include it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from retnet_hf import RetNetForCausalLM  # noqa: E402

VAL_IDS = os.path.join(ROOT, "data_cache/chat_pack_v13/val.ids.npy")
VAL_WC = os.path.join(ROOT, "data_cache/chat_pack_v13/val.wcode.npy")
DEFAULT_OUT = os.path.join(ROOT, "logs/longctx/chat_val.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model dir (config.json + model.safetensors)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not os.path.exists(VAL_IDS):
        raise SystemExit(f"missing {VAL_IDS}")
    ids = np.load(VAL_IDS, mmap_mode="r")
    model = RetNetForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    model.config.mode = "chunkwise"
    model.config.chunk_size = 128

    tot, denom = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(ids), args.batch):
            e = min(s + args.batch, len(ids))
            xi = torch.tensor(np.asarray(ids[s:e]), dtype=torch.long, device=args.device)
            out = model(input_ids=xi[:, :-1], labels=xi[:, 1:])
            n = xi.shape[0] * (xi.shape[1] - 1)
            tot += float(out.loss) * n
            denom += n
    rec = {
        "tag": args.tag,
        "model": args.model,
        "chat_val": round(tot / max(denom, 1), 6),
        "windows": int(len(ids)),
        "tokens": int(denom),
        "seconds": round(time.time() - t0, 1),
        "metric": "plain_ce",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
