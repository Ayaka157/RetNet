#!/usr/bin/env python3
"""Filter the built chat pack to the surgical, prompt-aligned samples only.

The builder deliberately mixed 20 % untouched fresh rows (long-form replay).  Reply-token mass made
that replay dominate ~70 % of supervision, which would recreate the long-reply prior.  This filter
keeps only rows that look like the re-encoded concise samples:

  * exactly one BOS (one prompt->reply sample per row),
  * at least one EOS,
  * reply codes in [4, 96] and prompt codes > 0,
  * no plain (code 3) tokens,
  * no <think>/</think> token sequence (the builder's fresh rows had none; replay rows did).

Usage: python scripts/posttrain/filter_chat_if.py [--src ...] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from retnet.tokenizer import BPETokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_cache/posttrain/chat_if")
    ap.add_argument("--out", default="data_cache/posttrain/chat_if_surgical")
    args = ap.parse_args()
    src = ROOT / args.src
    out = ROOT / args.out
    tok = BPETokenizer.load(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json")
    ids = np.load(src / "train.ids.npy", mmap_mode="r")
    codes = np.load(src / "train.wcode.npy", mmap_mode="r")
    th = np.asarray(tok.encode("<think>"), dtype=ids.dtype)
    te = np.asarray(tok.encode("</think>"), dtype=ids.dtype)

    keep = np.zeros(ids.shape[0], dtype=bool)
    stats = {"bos": 0, "eos": 0, "reply_len": 0, "plain": 0, "think": 0}
    for i in range(ids.shape[0]):
        row = np.asarray(ids[i])
        c = np.asarray(codes[i])
        if int((row == tok.bos_id).sum()) != 1:
            stats["bos"] += 1
            continue
        if int((row == tok.eos_id).sum()) < 1:
            stats["eos"] += 1
            continue
        n_reply = int((c == 1).sum())
        if not (4 <= n_reply <= 96):
            stats["reply_len"] += 1
            continue
        if int((c == 3).sum()) > 0:
            stats["plain"] += 1
            continue
        has_think = False
        for seq in (th, te):
            for p in np.flatnonzero(row == seq[0]):
                if p + len(seq) <= len(row) and np.array_equal(row[p:p + len(seq)], seq):
                    has_think = True
                    break
            if has_think:
                break
        if has_think:
            stats["think"] += 1
            continue
        keep[i] = True

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.ids.npy", np.asarray(ids[keep]))
    np.save(out / "train.wcode.npy", np.asarray(codes[keep]))
    meta = {
        "seq_len": int(ids.shape[1] - 1),
        "rows_in": int(ids.shape[0]),
        "rows_kept": int(keep.sum()),
        "dropped": {k: int(v) for k, v in stats.items()},
        "filter": "one BOS, >=1 EOS, 4<=reply<=96, no code-3 plain, no think tokens",
        "source": str(Path(args.src).as_posix()),
        "build_cmd": "python scripts/posttrain/filter_chat_if.py",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[filter_chat] kept {keep.sum():,}/{ids.shape[0]:,} -> {out} dropped={meta['dropped']}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

