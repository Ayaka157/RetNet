#!/usr/bin/env python3
"""Validate the 8k safe-route data and decay prerequisites without a GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import argparse

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent.parent
W = 8193


def check(name: str, ok: bool, detail: str = '') -> bool:
    print(f"[8k-data] {'PASS' if ok else 'FAIL'} {name} {detail}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-only", action="store_true", help="skip docs/chat source packs not needed by the mix-only training run")
    args = ap.parse_args()
    fails = 0
    required = ['data_cache/8k/mix8k', 'data_cache/longctx8k/val_8k_flat']
    if not args.training_only:
        required += ['data_cache/longctx8k/longdocs_l1_8k', 'data_cache/longctx8k/chat16k_8k']
    for p in required:
        d = ROOT / p
        fails += not check(f'exists {p}', d.is_dir())
    mixes = [
        ('data_cache/8k/mix8k/train.ids.npy', (100_000, W), np.int16),
        ('data_cache/longctx8k/val_8k_flat/val.ids.npy', (100, W), np.int16),
    ]
    if not args.training_only:
        mixes += [
            ('data_cache/longctx8k/longdocs_l1_8k/train.ids.npy', (41_734, W), np.int16),
            ('data_cache/longctx8k/chat16k_8k/train.ids.npy', (65_446, W), np.int16),
        ]
    for p, shape, dt in mixes:
        a = np.load(ROOT / p, mmap_mode='r')
        fails += not check(f'shape {p}', tuple(a.shape) == shape and a.dtype == dt,
                           f'{a.shape} {a.dtype}')
    mix_codes = np.load(ROOT / 'data_cache/8k/mix8k/train.wcode.npy', mmap_mode='r')
    vals, counts = np.unique(np.asarray(mix_codes), return_counts=True)
    print('  mix code counts:', {int(v): int(c) for v, c in zip(vals, counts)})
    fails += not check('mix codes 0/1/2/3', set(int(v) for v in vals) <= {0, 1, 2, 3})
    # decay claims: seed must fail 8k, C1 must keep 20 heads
    for name, p, want in [
            ('seed 8k path fail', 'checkpoints/posttrain/chat_main_v211_replay', 0),
            ('C1_8K 20 heads', 'checkpoints/posttrain/base_8k_c1_99975', 20)]:
        d = load_file(str(ROOT / p / 'model.safetensors'))
        g = torch.cat([v.float().flatten() for k, v in d.items() if k.endswith('.msr.gamma')])
        n = int(((g ** 8192) >= 0.1).sum())
        fails += not check(name, n >= want if want else n == 0, f'{n} heads')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
