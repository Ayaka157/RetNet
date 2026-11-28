#!/usr/bin/env python3
"""Build the 8k fallback packs from the existing 16k token cache.

The raw literature JSONL is no longer present locally, but `data_cache/longctx/tokens/`
contains the exact per-document token streams and the split index produced by
`build_longctx_data.py`.  This script reconstructs the same within-document L1 rows at
seq_len 8192 (one EOS per document, overlapping-by-one windows, pad wcode=0), plus a
100-row monitor validation pack and a chat slice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from scripts.longctx.build_longctx_data import (  # noqa: E402
    iter_l1_rows, pack_names, width_of, PAD_ID,
)

OUT = ROOT / 'data_cache/longctx8k'
SEQ = 8192
WIDTH = width_of(SEQ)


def load_index() -> dict:
    return json.loads((ROOT / 'data_cache/longctx/tokens/index.json').read_text(encoding='utf-8'))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq-len', type=int, default=SEQ)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    seq_len = int(args.seq_len)
    out = Path(args.out)
    names = pack_names(seq_len)
    idx = load_index()
    srcs = idx['sources']
    # ---------------------------------------------------- train L1
    rows, codes, row_doc = [], [], []
    doc_id = 0
    for src, rec in srcs.items():
        ids_all = np.load(ROOT / 'data_cache/longctx/tokens' / rec['file'], mmap_mode='r')
        for d in rec['docs']:
            if d['split'] != 'train' or d['length'] < seq_len + 1:
                doc_id += 1
                continue
            ids = np.asarray(ids_all[d['start']:d['start'] + d['length']])
            for row, code in iter_l1_rows(ids, seq_len):
                rows.append(row)
                codes.append(code)
                row_doc.append(doc_id)
            doc_id += 1
    l1 = out / names['l1']
    l1.mkdir(parents=True, exist_ok=True)
    ids = np.stack(rows).astype(np.int16)
    wcode = np.stack(codes).astype(np.uint8)
    np.save(l1 / 'train.ids.npy', ids)
    np.save(l1 / 'train.wcode.npy', wcode)
    np.save(l1 / 'row_doc.npy', np.asarray(row_doc, dtype=np.int32))
    (l1 / 'meta.json').write_text(json.dumps({
        'seq_len': seq_len, 'row_width': ids.shape[1], 'rows': int(ids.shape[0]),
        'docs': int(doc_id), 'real_tokens': int((wcode == 1).sum()),
        'build_cmd': 'python scripts/longctx8k/build_8k_packs.py',
        'source': 'data_cache/longctx/tokens (within-document rebuild)',
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[8k] L1 rows={ids.shape} real={(wcode==1).sum():,} docs={doc_id} -> {l1}')

    # ---------------------------------------------------- monitor val (100 rows)
    v16 = ROOT / 'data_cache/longctx/val_16k_flat/val.ids.npy'
    if v16.exists():
        arr = np.load(v16, mmap_mode='r')
        val = np.asarray(arr[:, :seq_len + 1], dtype=np.int16)
        vcode = np.ones_like(val, dtype=np.uint8)
        vd = out / names['valflat']
        vd.mkdir(parents=True, exist_ok=True)
        np.save(vd / 'val.ids.npy', val)
        np.save(vd / 'val.wcode.npy', vcode)
        (vd / 'meta.json').write_text(json.dumps({
            'seq_len': seq_len, 'rows': int(val.shape[0]),
            'source': 'data_cache/longctx/val_16k_flat truncated to width',
        }, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'[8k] val rows={val.shape} -> {vd}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
