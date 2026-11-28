#!/usr/bin/env python3
"""Build the 8k safe-route training mix from existing packs.

Rows (8,193 wide):
  longdocs_8k   70,000 sampled with replacement from 41,734 within-document rows
  pretrain_8k   20,000 re-sliced windows from pretrain_v2 flat shards
  chat_8k       10,000 sampled from the 65,446 chat re-cuts
Total 100,000 rows.  This is the 70/20/10 mix for the 13k-step, 0.852B-token safe route.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'data_cache/8k/mix8k'
W = 8193
LONG_N, PRE_N, CHAT_N = 70_000, 20_000, 10_000
SEED = 20261112


def pretrain_rows(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    shards = []
    for p in sorted((ROOT / 'data_cache/pretrain_v2').glob('*.npy')):
        if 'val' in p.name.lower():
            continue
        a = np.load(p, mmap_mode='r')
        if a.ndim == 1 and a.size >= W:
            shards.append(a)
    out = np.empty((n, W), dtype=np.int16)
    for i in range(n):
        a = shards[rng.integers(0, len(shards))]
        off = int(rng.integers(0, a.size - W + 1))
        out[i] = np.asarray(a[off:off + W], dtype=np.int16)
    return out, np.ones((n, W), dtype=np.uint8)


def main() -> int:
    rng = np.random.default_rng(SEED)
    long = ROOT / 'data_cache/longctx8k/longdocs_l1_8k'
    chat = ROOT / 'data_cache/longctx8k/chat16k_8k'
    lid = np.load(long / 'train.ids.npy', mmap_mode='r')
    lc = np.load(long / 'train.wcode.npy', mmap_mode='r')
    cid = np.load(chat / 'train.ids.npy', mmap_mode='r')
    cc = np.load(chat / 'train.wcode.npy', mmap_mode='r')
    li = rng.integers(0, lid.shape[0], size=LONG_N)
    ci = rng.integers(0, cid.shape[0], size=CHAT_N)
    pids, pcodes = pretrain_rows(PRE_N, rng)
    ids = np.concatenate([np.asarray(lid[li]), pids, np.asarray(cid[ci])], axis=0)
    codes = np.concatenate([np.asarray(lc[li]), pcodes, np.asarray(cc[ci])], axis=0)
    order = rng.permutation(ids.shape[0])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / 'train.ids.npy', ids[order])
    np.save(OUT / 'train.wcode.npy', codes[order])
    (OUT / 'meta.json').write_text(json.dumps({
        'rows': int(ids.shape[0]), 'width': W, 'seq_len': 8192,
        'mix': {'longdocs_8k': LONG_N, 'pretrain_8k': PRE_N, 'chat_8k': CHAT_N},
        'sources': ['data_cache/longctx8k/longdocs_l1_8k',
                    'data_cache/pretrain_v2', 'data_cache/longctx8k/chat16k_8k'],
        'seed': SEED, 'note': 'safe-route 70/20/10 mix; pretrain rows are random flat windows'
    }, indent=1, ensure_ascii=False), encoding='utf-8')
    print('mix8k', ids.shape, 'long real tokens', int((codes[:LONG_N] == 1).sum()),
          'chat reply', int((codes[-CHAT_N:] == 1).sum()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
