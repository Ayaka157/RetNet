#!/usr/bin/env python3
"""Build needle-augmented 8k/16k training packs for the retrieval pilot.

Protocol matches `scripts/longctx/longctx_eval.py` exactly (same needle sentence, query and 5-digit
answer; 10-way digits; one needle per sequence at depth 0.1/0.5/0.9), so training and evaluation share
a distribution. Train rows use **train**-split documents only; the val pack uses **dev**-slice holdout
documents (the eval slice is touched only by the gate evaluator).

Sequence layout (exactly `width = seq_len + 1` tokens, no padding):
    [context with one needle inserted] [query] [5 answer-digit tokens]
wcode (aligned to the *label* token, i.e. wcodes[1:] in the dataset):
    2  context      (prompt weight 0.1 -> preserves the 2k LM behaviour)
    1  needle       (learn to read it)
    2  query        (low weight)
    1  answer       (learn to produce it)

Outputs:
    <out>/train_16k/train.ids.npy  (N, 16385) int16 ; train.wcode.npy (N,16385) uint8 ; meta.json
    <out>/train_8k/...
    <out>/val_16k/val.ids.npy ... (dev-slice holdout docs, fixed seed)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from retnet.tokenizer import BPETokenizer  # noqa: E402

NEEDLE_TEXT = {"zh": "【重要提示】保险箱密码是 4 8 3 7 1。",
               "en": "IMPORTANT: the safe passcode is 4 8 3 7 1."}
QUERY_TEXT = {"zh": "\n问题：保险箱密码是多少？\n答案：保险箱密码是",
              "en": "\nQuestion: What is the safe passcode?\nAnswer: The safe passcode is"}
SRC_LANG = {"wikisource_zh": "zh", "wikisource_en": "en", "gutenberg": "en"}
CODE_CTX, CODE_NEEDLE, CODE_QUERY, CODE_ANSWER = 2, 1, 2, 1


def load_cache(cache_dir: str):
    idx = json.load(open(os.path.join(cache_dir, "index.json")))
    arrs = {s: np.load(os.path.join(cache_dir, v["file"]), mmap_mode="r")
            for s, v in idx["sources"].items()}
    docs = []
    for src, v in idx["sources"].items():
        for d in v["docs"]:
            docs.append({"source": src, "lang": SRC_LANG[src], **d})
    return arrs, docs


def build(tok, arrs, docs, seq_len: int, n_rows: int, val: bool, seed: int, out_dir: str):
    width = seq_len + 1
    rng = random.Random(seed)
    # digit tokens must be single ids
    digit_ids = []
    for d in range(10):
        enc = tok.encode(f" {d}")
        assert len(enc) == 1, f"digit {d} is not one token: {enc}"
        digit_ids.append(enc[0])
    # needle/query templates with a placeholder digit string; we substitute our 5 digits
    def needle_ids(lang, digits):
        text = NEEDLE_TEXT[lang].replace("4 8 3 7 1", " ".join(map(str, digits)))
        return tok.encode(text)
    def query_ids(lang):
        return tok.encode(QUERY_TEXT[lang])

    cand = [d for d in docs if (d["split"] == "holdout" if val else d["split"] == "train")
            and d["length"] >= width + 128]
    if val:
        cand = [d for d in cand if d.get("holdout_slice") == "dev"]
    if not cand:
        raise SystemExit("no candidate docs")
    ids_out = np.zeros((n_rows, width), dtype=np.int16)
    codes_out = np.zeros((n_rows, width), dtype=np.uint8)
    made = 0
    tries = 0
    while made < n_rows and tries < n_rows * 20:
        tries += 1
        d = cand[rng.randrange(len(cand))]
        lang = d["lang"]
        depths = [0.1, 0.5, 0.9]
        depth = depths[rng.randrange(3)]
        digits = rng.sample(range(10), 5)
        nid = needle_ids(lang, digits)
        qid = query_ids(lang)
        aid = [digit_ids[x] for x in digits]
        content_len = width - len(qid) - len(aid)
        if content_len < len(nid) + 64:
            continue
        ctx_len = content_len - len(nid)
        arr = arrs[d["source"]]
        max_start = d["length"] - ctx_len
        if max_start <= 0:
            continue
        start = rng.randrange(0, max_start)
        ctx = np.asarray(arr[d["start"] + start: d["start"] + start + ctx_len], dtype=np.int16)
        pos = int(depth * ctx_len)
        seq = np.concatenate([ctx[:pos], np.asarray(nid, dtype=np.int16), ctx[pos:]])
        assert len(seq) == content_len
        full = np.concatenate([seq, np.asarray(qid, dtype=np.int16), np.asarray(aid, dtype=np.int16)])
        assert len(full) == width, (len(full), width)
        codes = np.full(width, CODE_CTX, dtype=np.uint8)
        codes[pos:pos + len(nid)] = CODE_NEEDLE
        codes[content_len:content_len + len(qid)] = CODE_QUERY
        codes[content_len + len(qid):] = CODE_ANSWER
        ids_out[made] = full
        codes_out[made] = codes
        made += 1
    ids_out = ids_out[:made]
    codes_out = codes_out[:made]
    os.makedirs(out_dir, exist_ok=True)
    name = "val" if val else "train"
    np.save(os.path.join(out_dir, f"{name}.ids.npy"), ids_out)
    np.save(os.path.join(out_dir, f"{name}.wcode.npy"), codes_out)
    json.dump({"seq_len": seq_len, "width": width, "rows": int(made), "val": val,
               "seed": seed, "needle_depths": [0.1, 0.5, 0.9],
               "files": [f"{name}.ids.npy", f"{name}.wcode.npy"]},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print(f"[needle] {out_dir}: rows={made} width={width} (val={val})", flush=True)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cache/needle")
    ap.add_argument("--cache", default="data_cache/longctx/tokens")
    ap.add_argument("--seq16k", type=int, default=16384)
    ap.add_argument("--seq8k", type=int, default=8192)
    ap.add_argument("--rows16k", type=int, default=2000)
    ap.add_argument("--rows8k", type=int, default=800)
    ap.add_argument("--valrows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    tok = BPETokenizer.load(str(os.path.join(ROOT, "data_cache/chat_pack_v13/bpe_tokenizer.json")))
    arrs, docs = load_cache(os.path.join(ROOT, args.cache))
    out = os.path.join(ROOT, args.out)
    build(tok, arrs, docs, args.seq16k, args.rows16k, False, args.seed, os.path.join(out, "train_16k"))
    build(tok, arrs, docs, args.seq16k, args.valrows, True, args.seed + 1, os.path.join(out, "val_16k"))
    build(tok, arrs, docs, args.seq8k, args.rows8k, False, args.seed + 2, os.path.join(out, "train_8k"))


if __name__ == "__main__":
    main()
