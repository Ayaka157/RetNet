#!/usr/bin/env python3
"""Append a small general-pretraining replay set to the retrieval mix.

The review flagged that 20k needle + 5k long docs has no 2k/general replay: v21.2 regressed the 2k
criterion by +0.064 with 0.86B long-doc tokens.  This builder samples a few thousand 16k windows
from the canonical pretrain_v2 flat stream and appends them to the existing retrieval_mix.

Usage: python scripts/posttrain/add_retrieval_replay.py [n_rows]
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    src = ROOT / 'data_cache/pretrain_v2'
    mix = ROOT / 'data_cache/posttrain/retrieval_mix'
    width = 16385
    need = n_rows * width
    pieces = []
    have = 0
    for p in sorted(src.glob('*.npy')):
        if 'val' in p.name.lower():
            continue
        arr = np.load(p, mmap_mode='r')
        if arr.ndim != 1:
            continue
        take = min(len(arr), need - have)
        pieces.append(np.asarray(arr[:take]))
        have += take
        if have >= need:
            break
    if not pieces:
        raise SystemExit('no pretrain shards')
    flat = np.concatenate(pieces)
    take = min(n_rows, len(flat) // width)
    new_ids = flat[: take * width].reshape(take, width).astype(np.int16)
    new_codes = np.ones((take, width), dtype=np.uint8)

    old_ids = np.load(mix / 'train.ids.npy', mmap_mode='r')
    old_codes = np.load(mix / 'train.wcode.npy', mmap_mode='r')
    assert old_ids.shape[1] == width and old_codes.shape[1] == width
    all_ids = np.concatenate([np.asarray(old_ids), new_ids], axis=0).copy()
    all_codes = np.concatenate([np.asarray(old_codes), new_codes], axis=0).copy()
    del old_ids, old_codes, pieces, flat, new_ids, new_codes
    gc.collect()

    rng = np.random.default_rng(20261111)
    order = rng.permutation(all_ids.shape[0])
    np.save(mix / 'train.ids.npy', all_ids[order])
    np.save(mix / 'train.wcode.npy', all_codes[order])
    meta = json.loads((mix / 'meta.json').read_text(encoding='utf-8'))
    meta.update({'rows': int(all_ids.shape[0]), 'pretrain_replay_rows': int(take),
                 'pretrain_replay_source': 'data_cache/pretrain_v2',
                 'build_cmd': 'python scripts/posttrain/build_retrieval_mix.py && python scripts/posttrain/add_retrieval_replay.py'})
    (mix / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'[retrieval_mix] added {take:,} pretrain replay rows; total {all_ids.shape[0]:,}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
