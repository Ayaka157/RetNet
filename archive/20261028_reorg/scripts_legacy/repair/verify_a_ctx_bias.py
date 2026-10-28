"""Reviewer A — quantify the truncation bias in the current Δ_ctx probe.

plan_verify.py:324 computes the short-context counterfactual as
    m(input_ids=x[..., 1792:], labels=y[..., 1792:])       # no offset -> positions 0..255
The correct counterfactual keeps absolute positions:
    m(input_ids=x[..., 1792:], labels=y[..., 1792:], offset=1792)
This script measures both for a real 2048-token CFE val window and reports the bias.

CPU fp32 (no GPU contention). One window.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",
                                          dtype=torch.float32)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.eval()

    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    arr = np.asarray(a[:2049], dtype=np.int64)
    x = torch.from_numpy(arr[:-1])[None, :]
    y = torch.from_numpy(arr[1:])[None, :]

    def token_ce(logits, labels):
        return torch.nn.functional.cross_entropy(logits[0].float(), labels[0],
                                                 reduction="none")

    with torch.inference_mode():
        full = m(input_ids=x, labels=y)
        ce_full = token_ce(full.logits, y)                    # [2048]
        print(f"full L = {float(ce_full.mean()):.5f}", flush=True)

        short_x = x[:, 1792:]
        short_y = y[:, 1792:]
        trunc = m(input_ids=short_x, labels=short_y)
        ce_trunc = token_ce(trunc.logits, short_y)
        print(f"short (no offset) L = {float(ce_trunc.mean()):.5f}", flush=True)

        off = m(input_ids=short_x, labels=short_y, offset=1792)
        ce_off = token_ce(off.logits, short_y)
        print(f"short (offset=1792) L = {float(ce_off.mean()):.5f}", flush=True)

    l_full_last = float(ce_full[1792:].mean())
    l_full_first = float(ce_full[:256].mean())
    l_trunc = float(ce_trunc.mean())
    l_off = float(ce_off.mean())
    print("\n=== Δ_ctx (mean over last 256 positions) ===")
    print(f"L(full) at positions 1792-2047          = {l_full_last:.5f}")
    print(f"L(full) at positions 0-255              = {l_full_first:.5f}  "
          f"(position effect if one truncates wrongly)")
    print(f"Δ_ctx current probe (truncate, no offset) = {l_trunc - l_full_last:+.5f}")
    print(f"Δ_ctx correct (offset=1792, zero state)   = {l_off - l_full_last:+.5f}")
    print(f"probe bias                                = {(l_trunc - l_full_last) - (l_off - l_full_last):+.5f}")
    print(f"max|logits_trunc - logits_offset| = "
          f"{float((trunc.logits - off.logits).abs().max()):.4e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
