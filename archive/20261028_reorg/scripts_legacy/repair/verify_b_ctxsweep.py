"""Reviewer-B: a context-length sweep that isolates *marginal* context value.

Why: PLAN_v1's "2k-capable" definition (delta_ctx >= +0.20, last bucket <= first + 0.05)
is already satisfied by the unmodified v21_export (measured +0.204), so it cannot
distinguish "2k context restored" from "baseline".  This probe measures the *marginal*
value of long context on the same tail tokens:

    L(tail 256 | prefix of length P)   for P = 256, 512, 1024, 1536, 1792

with the absolute rotary offset preserved (the short run is the last P tokens ending
at 1792, run with offset = 1792-P, state=None) and the tail always at offset 1792.
marginal_ctx(1024) = L(tail | P=512) - L(tail | P=1792) is the honest "does context
beyond 512 help" number; baseline it, and target it in the plan.

    python scripts/repair/verify_b_ctxsweep.py --windows 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CHUNK = 128
SEQ = 2048
TAIL = 256
CUT = SEQ - TAIL  # 1792


def load(path):
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = CHUNK
    return m


@torch.inference_mode()
def tail_loss(model, x, y, prefix_len: int):
    """Loss on the last TAIL tokens, with a prefix of `prefix_len` tokens.

    prefix_len == SEQ means the genuine full 2048 context.
    The short variants start the model at absolute position CUT-prefix_len.
    """
    if prefix_len >= SEQ:
        full = model(input_ids=x[:, :SEQ]).logits[0]
        ytail = y[0, CUT:]
        # logits at absolute position t predict token y[t]; tail positions are CUT..SEQ-1
        return float(torch.nn.functional.cross_entropy(
            full[CUT:SEQ].float(), ytail, reduction="mean"))
    start = CUT - prefix_len
    # run the prefix to obtain the recurrent state, then the tail with that state;
    # absolute rotary offsets are preserved on both calls.
    _, states = model._forward_hidden(x[:, start:CUT], mode="chunkwise",
                                      return_state=True, offset=start,
                                      chunk_size=CHUNK)
    logits = model._forward_hidden(x[:, CUT:SEQ], mode="chunkwise", states=states,
                                   offset=CUT, chunk_size=CHUNK)
    ytail = y[0, CUT:]
    return float(torch.nn.functional.cross_entropy(
        logits[0].float(), ytail, reduction="mean"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--vals", default="chinese_fineweb_edu_v2,wikipedia_zh")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    m = load(args.model)
    prefixes = [256, 512, 1024, SEQ]
    for nm in args.vals.split(","):
        arr = np.load(ROOT / f"data_cache/pretrain_v2/{nm}_val.npy", mmap_mode="r")
        n = min(args.windows, int(arr.size) // (SEQ + 1))
        tot = {p: 0.0 for p in prefixes}
        val = 0.0
        for w in range(n):
            row = np.asarray(arr[w * (SEQ + 1):(w + 1) * (SEQ + 1)], dtype=np.int64)
            x = torch.from_numpy(row[:-1]).unsqueeze(0)
            y = torch.from_numpy(row[1:]).unsqueeze(0)
            for p in prefixes:
                tot[p] += tail_loss(m, x, y, p)
            val += tail_loss(m, x, y, CUT)   # P = 1792: must equal the full-window tail
        vals = {p: tot[p] / n for p in prefixes}
        print(f"[{nm}] n_win={n}")
        for p in prefixes:
            print(f"    L(tail256 | P={p:4d}) = {vals[p]:.5f}")
        print(f"    [validation] P=1792 state-tail={val/n:.5f} vs full-window tail="
              f"{vals[SEQ]:.5f}  (must match to ~1e-3; same tokens/offsets)")
        print(f"    marginal ctx 512->1792 = {vals[512]-vals[SEQ]:+.5f}")
        print(f"    marginal ctx 1024->1792 = {vals[1024]-vals[SEQ]:+.5f}")
        print(f"    full delta 256->1792 = {vals[256]-vals[SEQ]:+.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
