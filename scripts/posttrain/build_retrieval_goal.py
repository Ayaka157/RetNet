#!/usr/bin/env python3
"""Build the revised retrieval data:

1. `needle_answer`: the 20k distance-stratified needle rows with **answer-only loss**.  The original
   builder gives full weight to the needle sentence and query, which leaves only 5 answer digits as
   retrieval signal; the review measured that retrieval objective at ~0.1 % of the loss mass.
2. `retrieval_replay`: 5,000 single-document long rows + 3,000 pretrain rows as a separate replay
   stage (so it does not drown the answer loss).

Both packs are 16,385 wide and are used by a two-stage plan (replay 2k then needle 14k).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def pretrain_rows(n_rows: int, width: int, seed: int = 20261111) -> tuple[np.ndarray, np.ndarray]:
    need = n_rows * width
    pieces, have = [], 0
    for p in sorted((ROOT / 'data_cache/pretrain_v2').glob('*.npy')):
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
    flat = np.concatenate(pieces)
    take = min(n_rows, len(flat) // width)
    ids = flat[:take * width].reshape(take, width).astype(np.int16)
    codes = np.ones((take, width), dtype=np.uint8)
    return ids, codes


def main() -> int:
    width = 16385
    needle = ROOT / 'data_cache/posttrain/needle20k/train_16k'
    ids = np.asarray(np.load(needle / 'train.ids.npy'))
    # answer-only: the answer digits are the final 5 positions (builder: codes[content+q:] = 1)
    codes = np.zeros_like(np.asarray(np.load(needle / 'train.wcode.npy')))
    codes[:, -5:] = 1
    out1 = ROOT / 'data_cache/posttrain/needle_answer'
    out1.mkdir(parents=True, exist_ok=True)
    np.save(out1 / 'train.ids.npy', ids)
    np.save(out1 / 'train.wcode.npy', codes)
    (out1 / 'meta.json').write_text(json.dumps({
        'seq_len': 16384, 'width': width, 'rows': int(ids.shape[0]),
        'loss': 'answer-only: last 5 tokens weight 1, all context/needle/query weight 0',
        'source': 'data_cache/posttrain/needle20k/train_16k',
    }, indent=1, ensure_ascii=False), encoding='utf-8')
    print('needle_answer rows', ids.shape[0])

    longdocs = ROOT / 'data_cache/longctx/longdocs_l1'
    l_ids = np.asarray(np.load(longdocs / 'train.ids.npy'))
    l_codes = np.asarray(np.load(longdocs / 'train.wcode.npy'))
    rng = np.random.default_rng(20261111)
    take = rng.choice(l_ids.shape[0], size=min(5000, l_ids.shape[0]), replace=False)
    p_ids, p_codes = pretrain_rows(3000, width)
    r_ids = np.concatenate([l_ids[take], p_ids], axis=0)
    r_codes = np.concatenate([l_codes[take], p_codes], axis=0)
    order = rng.permutation(r_ids.shape[0])
    out2 = ROOT / 'data_cache/posttrain/retrieval_replay'
    out2.mkdir(parents=True, exist_ok=True)
    np.save(out2 / 'train.ids.npy', r_ids[order])
    np.save(out2 / 'train.wcode.npy', r_codes[order])
    (out2 / 'meta.json').write_text(json.dumps({
        'seq_len': 16384, 'width': width, 'rows': int(r_ids.shape[0]),
        'longdoc_rows': int(len(take)), 'pretrain_rows': int(p_ids.shape[0]),
        'source': 'longdocs_l1 + pretrain_v2',
    }, indent=1, ensure_ascii=False), encoding='utf-8')
    print('retrieval_replay rows', r_ids.shape[0])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
