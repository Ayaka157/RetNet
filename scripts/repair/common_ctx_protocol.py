"""Verify the state-reset Delta_ctx protocol on one 2048 window.

Full pass: chunkwise on the whole window, take per-token CE of the last 256.
Short pass: feed only win[1792:2049] with offset=1792 and zero state; take CE.
If the protocol is right, the two tails must match (same tokens, same absolute
positions). The naive truncation uses offset=0 and is biased by the position
difficulty curve.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from retnet_hf import RetNetForCausalLM  # noqa: E402


def ce(model, x, y, offset):
    out = model(input_ids=x, labels=y, offset=offset)
    return F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]),
                           y.reshape(-1), reduction="none")


def main() -> None:
    dev = torch.device("cuda")
    m = RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",
                                          dtype=torch.bfloat16).to(dev).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    arr = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy",
                  mmap_mode="r")
    for r in range(2):
        win = torch.from_numpy(np.asarray(arr[r * 2049:(r + 1) * 2049], dtype=np.int64)).to(dev)
        with torch.inference_mode():
            full = ce(m, win[:-1].unsqueeze(0), win[1:].unsqueeze(0), 0)
            short = win[-(256 + 1):]
            short_off = ce(m, short[:-1].unsqueeze(0), short[1:].unsqueeze(0), 1792)
            short_zero = ce(m, short[:-1].unsqueeze(0), short[1:].unsqueeze(0), 0)
        print(f"win{r}: full_tail={float(full[-256:].mean()):.6f} "
              f"short@off1792={float(short_off.mean()):.6f} "
              f"short@off0={float(short_zero.mean()):.6f} "
              f"delta_correct={float(short_off.mean() - full[-256:].mean()):+.6f} "
              f"delta_naive={float(short_zero.mean() - full[-256:].mean()):+.6f}",
              flush=True)


if __name__ == "__main__":
    main()
