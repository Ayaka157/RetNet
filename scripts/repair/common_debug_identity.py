"""Layer-by-layer identity debug for the revival surgery (CPU, tiny seq)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from retnet_hf import RetNetForCausalLM  # noqa: E402


def load(d):
    m = RetNetForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def d(x, y):
    return float((x - y).abs().max())


def main() -> None:
    a = load("checkpoints/retnet_500m_v21_export")
    b = load("checkpoints/repair_probe/v21_revived")
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 128))
    with torch.inference_mode():
        xa = a.embedding(ids) * a.embed_scale
        xb = b.embedding(ids) * b.embed_scale
        print("embed old", d(xa[..., :768], xb[..., :768]),
              "new", d(xa[..., 768:], xb[..., 768:]))
        for i, (ba, bb) in enumerate(zip(a.blocks, b.blocks)):
            na = ba.norm1(xa)
            nb = bb.norm1(xb)
            ya = ba.msr(na, mode="chunkwise", chunk_size=128)
            yb = bb.msr(nb, mode="chunkwise", chunk_size=128)
            xa2, xb2 = xa + ya, xb + yb
            fa = ba.ffn(ba.norm2(xa2))
            fb = bb.ffn(bb.norm2(xb2))
            print(f"L{i:02d} norm1 old={d(na[..., :768], nb[..., :768]):.2e} "
                  f"new={d(na[..., 768:], nb[..., 768:]):.2e} | "
                  f"msr old={d(ya[..., :768], yb[..., :768]):.2e} "
                  f"new={d(ya[..., 768:], yb[..., 768:]):.2e} | "
                  f"ffn old={d(fa[..., :768], fb[..., :768]):.2e} | "
                  f"x old={d(xa2[..., :768], xb2[..., :768]):.2e}")
            xa, xb = xa2 + fa, xb2 + fb
            if d(xa[..., :768], xb[..., :768]) > 0:
                print(f"*** first old-path divergence at layer {i}")
                break
        la = a.lm_head(a.final_norm(xa))
        lb = b.lm_head(b.final_norm(xb))
        print("final logits", d(la, lb))


if __name__ == "__main__":
    main()
