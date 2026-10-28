"""Reviewer A — instrument one backward on the revived checkpoint.

Questions:
  * do the layers-18/19 out_proj/ffn2 rows 768:1024 (zero at init) receive gradient at step 1?
  * which parameters are still zero after 1/2/3 Adam steps, and what do their grads look like?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    p = "checkpoints/repair_probe/v21_revived2"
    m = RetNetForCausalLM.from_pretrained(p, dtype=torch.float32)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.train()
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 128))

    # hooks: capture grad at block-18 output residual and at norm outputs
    grads = {}

    def hook18(module, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        def save_grad(g):
            grads["block18_out_grad"] = g
        t.register_hook(save_grad)

    m.blocks[18].register_forward_hook(hook18)

    out = m(input_ids=ids, labels=ids)
    out.loss.backward()

    q = m.blocks[18].msr.q_proj.weight
    op = m.blocks[18].msr.out_proj.weight
    f2 = m.blocks[18].ffn[2].weight
    n1 = m.blocks[18].norm1
    print(f"loss={float(out.loss):.6f}")
    def g(t, name):
        gg = t.grad
        print(f"{name:60s} grad_absmax={0.0 if gg is None else float(gg.abs().max()):.3e} "
              f"grad_nonzero={0 if gg is None else int((gg != 0).sum())}/{t.numel()} "
              f"p_nonzero={int((t != 0).sum())}/{t.numel()}")
    g(op, "block18.out_proj.weight")
    if op.grad is not None:
        print("   out_proj grad rows 768:1024 absmax=",
              float(op.grad[768:1024].abs().max()),
              " rows0:768 absmax=", float(op.grad[0:768].abs().max()))
    g(f2, "block18.ffn.2.weight")
    if f2.grad is not None:
        print("   ffn2 grad rows 768:1024 absmax=",
              float(f2.grad[768:1024].abs().max()),
              " rows0:768 absmax=", float(f2.grad[0:768].abs().max()))
    g(q, "block18.q_proj.weight")
    g(n1.gamma_new, "block18.norm1.gamma_new")
    g(n1.beta_new, "block18.norm1.beta_new")
    if "block18_out_grad" in grads:
        hg = grads["block18_out_grad"]
        print("block18 output hidden grad: shape", list(hg.shape))
        print("   dims 0:768 absmax=", float(hg[..., :768].abs().max()),
              " dims 768:1024 absmax=", float(hg[..., 768:1024].abs().max()),
              " dims 1024:1408 absmax=", float(hg[..., 1024:].abs().max()))
        print("   dims 768:1024 nonzero count=", int((hg[..., 768:1024] != 0).sum()), "/", hg[..., 768:1024].numel())

    # per-tensor zero census after the backward
    zeros_before = {n: int((t == 0).sum()) for n, t in m.named_parameters() if int((t == 0).sum())}
    print("tensors with zeros at init:", len(zeros_before), "total zero entries:",
          sum(zeros_before.values()))
    # which subset received non-zero grad?
    deadgrad = [(n, int((t == 0).sum())) for n, t in m.named_parameters()
                if int((t == 0).sum()) and (t.grad is None or float(t.grad.abs().max()) == 0.0)]
    print("zero-valued tensors with ALL-zero grad:", len(deadgrad), "entries:",
          sum(z for _, z in deadgrad))
    print(json.dumps(deadgrad[:20], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
