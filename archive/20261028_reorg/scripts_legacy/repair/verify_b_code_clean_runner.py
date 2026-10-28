"""Reviewer B coding audit: clean-tree reference runner (works on f378a1d and patched trees).

Builds a tiny deterministic RetNet with a fixed seed, runs a fixed forward, and dumps
weight hashes + logits.  Run once against the clean f378a1d snapshot and once against the
patched working tree; ``verify_b_code_clean_compare.py`` checks the repair path
(gla_rank=0) is bit-identical.

  PYTHONPATH=<tree>  python scripts/repair/verify_b_code_clean_runner.py \
      --out logs/repair_v21_planner/code_clean.npz [--gla-rank 0]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json

import numpy as np
import torch

from retnet_hf import RetNetForCausalLM, RetNetHFConfig


def build(gla_rank=None):
    kw = dict(vocab_size=256, d_model=64, num_layers=3, num_heads=2, value_dim=128,
              ffn_dim=128, dropout=0.0, norm_eps=1e-5, tie_weights=False, embed_scale=8.0,
              use_gla=False, use_swiglu=False, use_growth_ln=False)
    params = inspect.signature(RetNetHFConfig.__init__).parameters
    if gla_rank is not None:
        if "gla_rank" not in params:
            raise SystemExit("this tree has no gla_rank config field")
        kw.update(gla_rank=gla_rank, gla_groups=1, gla_layers=None)
    cfg = RetNetHFConfig(**kw)
    cfg.mode = "chunkwise"
    cfg.chunk_size = 8
    torch.manual_seed(1234)
    model = RetNetForCausalLM(cfg).eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gla-rank", type=int, default=None)
    ap.add_argument("--save-dir", default=None, help="also save_pretrained a tiny checkpoint")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    model = build(args.gla_rank)
    if args.save_dir:
        model.save_pretrained(args.save_dir)
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(2, 256, (args.batch, args.tokens), generator=g)
    labels = torch.roll(ids, -1, dims=1)
    with torch.inference_mode():
        out = model(input_ids=ids, labels=labels)
    logits = out.logits.float().numpy()
    loss = float(out.loss)

    hashes = {}
    shp = {}
    for k, v in model.state_dict().items():
        arr = v.detach().contiguous().float().numpy()
        hashes[k] = hashlib.sha256(arr.tobytes()).hexdigest()
        shp[k] = list(arr.shape)

    payload = {"logits": logits, "loss": np.array(loss),
               "hashes": json.dumps(hashes, sort_keys=True),
               "shapes": json.dumps(shp, sort_keys=True),
               "n_params": np.array(sum(p.numel() for p in model.parameters())),
               "n_keys": np.array(len(hashes)),
               "gate_keys": np.array(sum(1 for k in hashes if ".gate." in k))}
    np.savez(args.out, **payload)
    print(f"[runner] out={args.out} params={payload['n_params']} keys={len(hashes)} "
          f"gate_keys={int(payload['gate_keys'])} loss={loss:.8f} logits=shape{logits.shape}")


if __name__ == "__main__":
    main()
