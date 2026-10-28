"""Reviewer A — attention-kernel share of one 504M-model training step (3070, bf16, seq 2048).

No optimizer state (to fit 8 GB): times forward+backward only, which is ~the training step minus the
optimizer update. Combined with the measured per-layer kernel fwd+bwd time this gives
   step_penalty = (20 * kernel_ms / step_ms) * (kernel_ratio - 1).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"   # must precede retnet_hf import
import numpy as np                           # noqa: E402
import torch                                 # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",
                                          dtype=torch.bfloat16).to(dev)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.train()
    m.zero_grad(set_to_none=True)
    print(f"loaded, mem={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    arr = np.asarray(a[:2049], dtype=np.int64)
    x = torch.from_numpy(arr[:-1])[None, :].to(dev)
    y = torch.from_numpy(arr[1:])[None, :].to(dev)

    def step():
        out = m(input_ids=x, labels=y)
        out.loss.backward()
        m.zero_grad(set_to_none=True)

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    n = 5
    ev0.record()
    for _ in range(n):
        step()
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / n
    print(f"B=1 seq=2048 fwd+bwd = {ms:.1f} ms ; peak mem={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    per_layer_kernel = {"baseline": 2.144, "scalar-gate": 3.854, "grouped-8": 25.522}
    for k, v in per_layer_kernel.items():
        attn_ms = 20 * v
        print(f"  if kernel={k} ({v:.3f} ms/layer): 20 layers = {attn_ms:.1f} ms -> "
              f"attention share = {100*attn_ms/ms:.2f}% of the step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
