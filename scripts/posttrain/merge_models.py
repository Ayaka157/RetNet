#!/usr/bin/env python3
"""Create a simple weight-soup checkpoint from two compatible RetNet exports.

    python scripts/merge_models.py --base <seed> --tuned <sft> --alpha 0.5 --out <dir>

new = (1-alpha) * base + alpha * tuned, for every floating-point tensor.  This is a local
post-training adjustment for the chat trade-off (behaviour versus criterion), not a replacement for
the gate; the merged model must pass the same gates before release.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--tuned', required=True)
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = Path(args.base)
    tuned = Path(args.tuned)
    out = Path(args.out)
    a = load_file(str(base / 'model.safetensors'))
    b = load_file(str(tuned / 'model.safetensors'))
    assert set(a) == set(b), (set(a) ^ set(b))
    merged = {}
    for k in a:
        x, y = a[k], b[k]
        if x.is_floating_point():
            merged[k] = ((1.0 - args.alpha) * x.float() + args.alpha * y.float()).to(x.dtype)
        else:
            merged[k] = x
    out.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out / 'model.safetensors'))
    shutil.copy2(base / 'config.json', out / 'config.json')
    meta = {'base': str(base), 'tuned': str(tuned), 'alpha': args.alpha,
            'note': 'weight soup for chat behaviour/criterion trade-off; must pass gates'}
    (out / 'merge.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(f'merged alpha={args.alpha} -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
