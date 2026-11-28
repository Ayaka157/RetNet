#!/usr/bin/env python3
"""Build the 16k retrieval SFT mix: 20k needle rows + 5k long-document replay rows.

The prior long-context round trained on long papers only and the plain-LM gradient shortened every
calibrated decay (ANALYSIS §6.2).  This mix keeps the same calibrated model, freezes gamma, and gives
the model 20k distance-stratified retrieval examples (the existing needler accepts rows16k=20000)
plus 5k single-document rows so ordinary 16k language modelling does not collapse.

Output: data_cache/posttrain/retrieval_mix/{train.ids.npy,train.wcode.npy,meta.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    needle = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data_cache/posttrain/needle20k"
    longdocs = ROOT / "data_cache/longctx/longdocs_l1"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data_cache/posttrain/retrieval_mix"
    replay_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    seed = 20261111
    rng = np.random.default_rng(seed)

    n_ids = np.load(needle / "train_16k/train.ids.npy", mmap_mode="r")
    n_codes = np.load(needle / "train_16k/train.wcode.npy", mmap_mode="r")
    l_ids = np.load(longdocs / "train.ids.npy", mmap_mode="r")
    l_codes = np.load(longdocs / "train.wcode.npy", mmap_mode="r")
    width = n_ids.shape[1]
    if l_ids.shape[1] != width:
        raise SystemExit(f"width mismatch: needle {n_ids.shape} vs longdocs {l_ids.shape}")
    k = min(replay_rows, l_ids.shape[0])
    take = rng.choice(l_ids.shape[0], size=k, replace=False)
    ids = np.concatenate([np.asarray(n_ids), np.asarray(l_ids[take])], axis=0)
    codes = np.concatenate([np.asarray(n_codes), np.asarray(l_codes[take])], axis=0)
    order = rng.permutation(ids.shape[0])
    ids = ids[order]
    codes = codes[order]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.ids.npy", ids.astype(np.int16))
    np.save(out / "train.wcode.npy", codes.astype(np.uint8))
    meta = {
        "seq_len": int(width - 1),
        "width": int(width),
        "rows": int(ids.shape[0]),
        "needle_rows": int(n_ids.shape[0]),
        "replay_rows": int(k),
        "replay_source": "data_cache/longctx/longdocs_l1",
        "seed": seed,
        "build_cmd": "python scripts/posttrain/build_retrieval_mix.py",
        "note": "80% retention-needle / 20% single-document replay; training must freeze gamma",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[retrieval_mix] wrote {out}: rows={ids.shape[0]:,} needle={n_ids.shape[0]:,} "
          f"replay={k:,} width={width}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
