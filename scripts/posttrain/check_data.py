#!/usr/bin/env python3
"""Freeze the post-training data contract before a paid GPU run.

Checks every staged pack's shape/dtype, loss-code distribution, reply lengths, think-token absence
(for the surgical chat pack), retrieval row composition, and makes the run fail loudly if a builder
silently regressed.  No GPU needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from retnet.tokenizer import BPETokenizer  # noqa: E402

W_REPLY, W_PROMPT, W_PLAIN, W_PAD = 1, 2, 3, 0
EXPECT = {"chat_if": (2049, None), "retrieval_mix": (16385, 25000)}


def load_ids_codes(d: Path):
    ids = np.load(d / "train.ids.npy", mmap_mode="r")
    codes = np.load(d / "train.wcode.npy", mmap_mode="r")
    return ids, codes


def main() -> int:
    tok = BPETokenizer.load(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json")
    chat = ROOT / "data_cache/posttrain/chat_if_surgical"
    needle_d = ROOT / "data_cache/posttrain/needle_answer"
    replay_d = ROOT / "data_cache/posttrain/retrieval_replay"
    ids, codes = load_ids_codes(chat)
    assert ids.shape == codes.shape and ids.shape[1] == 2049, ids.shape
    print(f"[data] chat_if rows={ids.shape[0]:,} width={ids.shape[1]}")
    flat = np.asarray(codes).reshape(-1)
    for code, name in [(W_REPLY, "reply"), (W_PROMPT, "prompt"), (W_PLAIN, "plain"), (W_PAD, "pad")]:
        n = int((flat == code).sum())
        print(f"  {name}: {n:,} ({n / flat.size:.2%})")
    assert (flat == W_PLAIN).sum() == 0, "chat_if should have no plain replay codes"
    assert (flat == W_REPLY).sum() > 0 and (flat == W_PROMPT).sum() > 0

    # reply-run lengths (target tokens at labels), report all and a sample
    reply_runs = []
    for r in range(min(ids.shape[0], 20000)):
        c = np.asarray(codes[r])
        in_run = False
        n = 0
        for v in c:
            if v == W_REPLY:
                n += 1
                in_run = True
            elif in_run:
                reply_runs.append(n)
                n = 0
                in_run = False
        if in_run:
            reply_runs.append(n)
    a = np.asarray(reply_runs)
    print(f"  reply runs (first 20k rows): n={a.size:,} median={np.median(a):.0f} "
          f"mean={a.mean():.1f} p90={np.percentile(a, 90):.0f} max={a.max()}")

    # token-level check: no <think> token sequence survives in the loss-coded reply positions
    think = tok.encode("<think>")
    surviving = 0
    for r in range(min(ids.shape[0], 5000)):
        row = np.asarray(ids[r])
        c = np.asarray(codes[r])
        for j in range(len(row) - len(think)):
            if c[j + 1] == W_REPLY and np.array_equal(row[j:j + len(think)],
                                                       np.asarray(think, dtype=row.dtype)):
                surviving += 1
    print(f"  reply-coded <think> starts in first 5k rows: {surviving}")
    assert surviving == 0, "surgical pack still supervises think blocks"

    nids, ncodes = load_ids_codes(needle_d)
    assert nids.shape == (20000, 16385) and nids.shape == ncodes.shape, nids.shape
    assert int((ncodes == 1).sum()) == 100000, "needle answer-only must have exactly 5 labels per row"
    assert int((ncodes == 2).sum()) == 0
    print(f"[data] needle_answer rows={nids.shape[0]:,} answer-labels={int((ncodes == 1).sum()):,}")
    rids, rcodes = load_ids_codes(replay_d)
    assert rids.shape == (8000, 16385) and rids.shape == rcodes.shape, rids.shape
    print(f"[data] retrieval_replay rows={rids.shape[0]:,} width={rids.shape[1]}")
    vals, counts = np.unique(np.asarray(rcodes).reshape(-1), return_counts=True)
    print("  replay codes:", {int(v): int(c) for v, c in zip(vals, counts)})
    assert set(int(v) for v in vals) <= {0, 1}, vals
    vals = sorted((ROOT / "data_cache/pretrain_v2").glob("*_val.npy"))
    print(f"  pretrain val shards: {len(vals)}")
    assert len(vals) >= 6, vals

    print("[data] checking meta/val packs")
    meta = json.loads((chat / "meta.json").read_text(encoding="utf-8"))
    print("  chat meta:", {k: meta.get(k) for k in
          ("rows_kept", "rows_in", "build_cmd")})
    src_meta_p = ROOT / "data_cache/posttrain/chat_if/meta.json"
    if src_meta_p.exists():
        src_meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
        print("  build meta:", {k: src_meta.get(k) for k in
              ("rows", "samples", "replay_rows", "reply_tokens_inside_think_removed")})
    else:
        print("  build meta: raw chat_if not staged (surgical filter applied before staging)")
    val = np.load(ROOT / "data_cache/val_pack/val.ids.npy", mmap_mode="r")
    val16 = np.load(ROOT / "data_cache/longctx/val_16k_flat/val.ids.npy", mmap_mode="r")
    print("  val_pack", val.shape, "val_16k_flat", val16.shape)
    assert val.shape[1] == 2049 and val16.shape[1] == 16385
    print("DATA OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
