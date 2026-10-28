"""Reviewer A — trace WHICH params become non-zero step by step in the revived model."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained("checkpoints/repair_probe/v21_revived2",
                                          dtype=torch.float32)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.train()
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 128))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0)

    watch = {
        "b18.out_proj": m.blocks[18].msr.out_proj.weight,
        "b18.ffn2": m.blocks[18].ffn[2].weight,
        "b18.norm1.g_new": m.blocks[18].norm1.gamma_new,
        "b18.norm1.b_new": m.blocks[18].norm1.beta_new,
        "b0.norm1.b_new": m.blocks[0].norm1.beta_new,
        "final.g_new": m.final_norm.gamma_new,
        "final.b_new": m.final_norm.beta_new,
    }

    def report(tag):
        for k, p in watch.items():
            with torch.no_grad():
                nz = int((p != 0).sum())
                print(f"  {tag} {k:18s} nonzero={nz:8d}/{p.numel():8d} "
                      f"absmax={float(p.abs().max()):.3e} "
                      f"grad=(None)" if p.grad is None else
                      f"  {tag} {k:18s} nonzero={nz:8d}/{p.numel():8d} "
                      f"absmax={float(p.abs().max()):.3e} "
                      f"grad_absmax={float(p.grad.abs().max()):.3e}", flush=True)

    report("init")
    for step in range(1, 4):
        opt.zero_grad(set_to_none=True)
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        # inspect out_proj rows 768:1024 grads & values BEFORE step
        g = m.blocks[18].msr.out_proj.weight.grad
        p = m.blocks[18].msr.out_proj.weight
        with torch.no_grad():
            print(f"[step {step}] loss={float(out.loss):.6f} "
                  f"out_proj g[768:1024] absmax={float(g[768:1024].abs().max()):.3e} "
                  f"p[768:1024] absmax={float(p[768:1024].abs().max()):.3e}")
            print(f"          g[0:768] absmax={float(g[:768].abs().max()):.3e} "
                  f"g[1024:] absmax={float(g[1024:].abs().max()):.3e}")
        opt.step()
        report(f"step{step}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
