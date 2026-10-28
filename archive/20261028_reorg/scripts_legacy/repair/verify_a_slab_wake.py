"""Reviewer A — does the layers-18/19 residual slab wake by itself?

Tracks per-slab gradient of out_proj/ffn.2 rows 768:1024 in layers 18/19 across 5 AdamW steps,
and the gamma_new[0:256] values that gate them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
REV = "logs/repair_v21_planner/revived"


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(REV, dtype=torch.float32)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.train()
    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    x = np.asarray(a[:129], dtype=np.int64)
    ids = torch.from_numpy(x[:-1])[None, :]
    tgt = torch.from_numpy(x[1:])[None, :]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0)

    slab = {
        "b18.out": m.blocks[18].msr.out_proj.weight,
        "b18.ffn2": m.blocks[18].ffn[2].weight,
        "b19.out": m.blocks[19].msr.out_proj.weight,
        "b19.ffn2": m.blocks[19].ffn[2].weight,
    }
    gates = {
        "b18.n1": m.blocks[18].norm1.gamma_new,
        "b18.n2": m.blocks[18].norm2.gamma_new,
        "b19.n1": m.blocks[19].norm1.gamma_new,
        "b19.n2": m.blocks[19].norm2.gamma_new,
    }
    rec = []
    for step in range(1, 6):
        opt.zero_grad(set_to_none=True)
        out = m(input_ids=ids, labels=tgt)
        out.loss.backward()
        row = {"step": step, "loss": float(out.loss), "slab_grad": {}, "gate_absmax_0_256": {}}
        for k, p in slab.items():
            g = p.grad
            row["slab_grad"][k] = float(g[768:1024].abs().max()) if g is not None else None
            row["slab_grad"][k + "_1024_1408"] = float(g[1024:1408].abs().max()) if g is not None else None
        for k, g in gates.items():
            row["gate_absmax_0_256"][k] = float(g[:256].abs().max())
        opt.step()
        for k, g in gates.items():
            row["gate_absmax_0_256"][k + "_after_step"] = float(g[:256].abs().max())
        rec.append(row)
        print(json.dumps(row), flush=True)
    Path("docs/plans/repair_v21/REVIEW_A_slab_wake.json").write_text(
        json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
