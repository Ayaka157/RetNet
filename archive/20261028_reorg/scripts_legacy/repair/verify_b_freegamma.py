"""Reviewer-B: is initialising the REVIVED heads' gamma to long half-lives free at step 0?

Claim under test: in the function-preserving revived checkpoint the 10 newly revived heads
(6 in layers 18/19) have their entire output path gated by ``out_proj`` new input columns,
which are exactly 0 at step 0, so their ``msr.gamma`` can be set to the long-context target
schedule with ZERO change to the step-0 logits.  Only the 12 damaged live heads need the
expensive transition.  If true, half of the context problem costs nothing.

    python scripts/repair/verify_b_freegamma.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(path):
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def main() -> int:
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 256))
    orig = load("checkpoints/retnet_500m_v21_export")
    with torch.inference_mode():
        ref = orig(input_ids=ids).logits.clone()
    del orig

    rev = load("checkpoints/repair_probe/v21_revived2")
    with torch.inference_mode():
        base = rev(input_ids=ids).logits
    print(f"[0] revived vs orig:            max|dlogits| = {float((base-ref).abs().max()):.3e}")

    H = rev.config.num_heads
    # target schedule for revived heads: logspace half-life 128..8192 (only 10/6 heads)
    def sched(n):
        frac = torch.linspace(0.0, 1.0, steps=n, dtype=torch.float64)
        tau = 128.0 * (8192.0 / 128.0) ** frac
        return torch.pow(0.5, 1.0 / tau).float()

    for li, blk in enumerate(rev.blocks):
        # live heads = heads whose out_proj input column block is non-zero
        nz_cols = (blk.msr.out_proj.weight != 0).any(dim=0)
        vd = blk.msr.value_head_dim
        live_heads = 0
        while live_heads < H and bool(nz_cols[live_heads * vd:(live_heads + 1) * vd].any()):
            live_heads += 1
        n_dead = H - live_heads
        g = blk.msr.gamma.data.clone()
        g[live_heads:] = sched(n_dead)
        blk.msr.gamma.data.copy_(g)
        if li in (0, 18, 19):
            print(f"    layer {li}: live heads {live_heads}, revived heads {n_dead} "
                  f"gamma {float(g[live_heads]):.6f}..{float(g[-1]):.6f}")

    with torch.inference_mode():
        y = rev(input_ids=ids).logits
    d = float((y - ref).abs().max())
    print(f"[1] revived-head gamma -> long: max|dlogits| = {d:.3e}  "
          f"{'FREE (identity preserved)' if d == 0.0 else 'NOT free'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
