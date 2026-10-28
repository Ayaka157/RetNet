"""Corrected marginal-context probe: state from the 256 tokens immediately before
the tail (x[cut-256:cut], offset=cut-256) vs full prefix state (x[:cut]).
The earlier version used x[:256] (window start), which is 1536 tokens stale.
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


def ce(logits, y):
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                           y.reshape(-1), reduction="none")


def main() -> None:
    dev = torch.device("cuda")
    m = RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",
                                          dtype=torch.bfloat16).to(dev).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    arr = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy",
                  mmap_mode="r")
    cut = 1792
    for r in range(3):
        win = torch.from_numpy(np.asarray(arr[r * 2049:(r + 1) * 2049],
                                          dtype=np.int64)).to(dev)
        x_all, y_all = win[:-1].unsqueeze(0), win[1:].unsqueeze(0)
        with torch.inference_mode():
            lg_full = m._forward_hidden(x_all, mode="chunkwise")
            full = ce(lg_full[:, cut:], y_all[:, cut:]).mean()
            _, st_full = m._forward_hidden(x_all[:, :cut], mode="chunkwise",
                                           return_state=True)
            lg_ctx = m._forward_hidden(x_all[:, cut:], mode="chunkwise",
                                       states=st_full, offset=cut)
            ctx = ce(lg_ctx, y_all[:, cut:]).mean()
            _, st_256 = m._forward_hidden(x_all[:, cut - 256:cut], mode="chunkwise",
                                          return_state=True, offset=cut - 256)
            lg_marg = m._forward_hidden(x_all[:, cut:], mode="chunkwise",
                                        states=st_256, offset=cut)
            marg = ce(lg_marg, y_all[:, cut:]).mean()
            lg_no = m._forward_hidden(x_all[:, cut:], mode="chunkwise", offset=cut)
            noctx = ce(lg_no, y_all[:, cut:]).mean()
        print(f"win{r}: full={float(full):.6f} ctx={float(ctx):.6f} "
              f"marg={float(marg):.6f} noctx={float(noctx):.6f} | "
              f"valid={abs(float(full - ctx)):.2e} "
              f"ablate={float(noctx - ctx):+.6f} marginal={float(marg - ctx):+.6f}",
              flush=True)


if __name__ == "__main__":
    main()
