"""Reviewer A — independent verification of the PLANNER's surgery artifact.

Target: logs/repair_v21_planner/revived (plan_surgery.py output, 296,510,377 non-zero claim).
Checks:
  1. non-zero count at rest (file);
  2. step-0 identity vs checkpoints/retnet_500m_v21_export on REAL CFE val tokens (fp32/CPU);
  3. one backward: which slices of the filled rows receive gradient?
     Specifically out_proj / ffn.2 rows 768:1024 in layers 18 and 19
     (layer 18 writes residual dims that no open gate reads -> expect zero grad forever);
  4. three AdamW steps: non-zero count (planner claims 504,179,896/504,179,896 at step 3).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ORIG = "checkpoints/retnet_500m_v21_export"
REV = "logs/repair_v21_planner/revived"


def load(mdir: str):
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(mdir, dtype=torch.float32)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def real_tokens(seq: int = 256):
    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    x = np.asarray(a[: seq + 1], dtype=np.int64)
    ids = torch.from_numpy(x[:-1])[None, :]
    tgt = torch.from_numpy(x[1:])[None, :]
    return ids, tgt


def main() -> int:
    rec: dict = {"orig": ORIG, "revived": REV}

    # 1. file non-zero count
    from safetensors import safe_open
    with safe_open(Path(REV) / "model.safetensors", framework="pt") as f:
        keys = list(f.keys())
        nz = sum(int((f.get_tensor(k) != 0).sum()) for k in keys)
        tot = sum(f.get_tensor(k).numel() for k in keys)
    rec["nonzero_at_rest"] = nz
    rec["total"] = tot
    print(f"nonzero_at_rest={nz:,}/{tot:,} ({100*nz/tot:.2f}%)", flush=True)

    ids, tgt = real_tokens()
    torch.manual_seed(0)

    orig = load(ORIG).eval()
    with torch.inference_mode():
        lo = orig(input_ids=ids, labels=tgt)
    rec["orig_loss"] = float(lo.loss)
    logits_o = lo.logits.clone()
    del orig
    import gc
    gc.collect()

    rev = load(REV).eval()
    with torch.inference_mode():
        lr = rev(input_ids=ids, labels=tgt)
    rec["revived_loss"] = float(lr.loss)
    rec["identity_max_dlogits"] = float((lr.logits - logits_o).abs().max())
    rec["identity_abs_dloss"] = abs(float(lr.loss) - float(lo.loss))
    print(f"identity max|dlogits|={rec['identity_max_dlogits']:.3e} "
          f"|dloss|={rec['identity_abs_dloss']:.3e} (orig {rec['orig_loss']:.6f} "
          f"rev {rec['revived_loss']:.6f})", flush=True)
    del lr, logits_o
    gc.collect()

    # 3. one backward on a short window (seq 128 required by chunkwise)
    ids2, tgt2 = real_tokens(128) if False else (None, None)
    a = np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    x = np.asarray(a[:129], dtype=np.int64)
    ids2 = torch.from_numpy(x[:-1])[None, :]
    tgt2 = torch.from_numpy(x[1:])[None, :]
    rev.train()
    out = rev(input_ids=ids2, labels=tgt2)
    out.loss.backward()
    probes = {
        "b18.out_proj": rev.blocks[18].msr.out_proj.weight,
        "b19.out_proj": rev.blocks[19].msr.out_proj.weight,
        "b18.ffn2": rev.blocks[18].ffn[2].weight,
        "b19.ffn2": rev.blocks[19].ffn[2].weight,
        "b0.out_proj": rev.blocks[0].msr.out_proj.weight,
        "b19.norm1.g_new": rev.blocks[19].norm1.gamma_new,
        "final.g_new": rev.final_norm.gamma_new,
    }
    rec["grad_probe"] = {}
    for k, p in probes.items():
        g = p.grad
        d = {"shape": list(p.shape),
             "p_nonzero": int((p != 0).sum()),
             "grad_absmax": None if g is None else float(g.abs().max())}
        if g is not None and p.shape[0] >= 1408 and p.shape[1] >= 2048:
            d["grad_rows768_1024_absmax"] = float(g[768:1024].abs().max())
            d["grad_rows1024_1408_absmax"] = float(g[1024:1408].abs().max())
            if p.shape[1] >= 2816 and k.endswith("ffn2"):
                d["grad_rows768_1024_absmax"] = float(g[768:1024].abs().max())
        rec["grad_probe"][k] = d
        print(k, json.dumps(d), flush=True)

    # 4. three AdamW steps
    opt = torch.optim.AdamW(rev.parameters(), lr=1e-4, weight_decay=0.0)
    steps = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        o = rev(input_ids=ids2, labels=tgt2)
        o.loss.backward()
        dead = sum(1 for n, p in rev.named_parameters()
                   if p.grad is None or float(p.grad.abs().max()) == 0.0)
        opt.step()
        n = sum(int((p != 0).sum()) for p in rev.parameters())
        steps.append({"step": step + 1, "loss": float(o.loss), "zero_grad_params": dead,
                      "nonzero": n, "zeros_left": tot - n})
        print(f"step {step+1}: loss={float(o.loss):.6f} zero_grad={dead} "
              f"nonzero={n:,} zeros_left={tot-n:,}", flush=True)
    rec["steps"] = steps

    # after 3 steps: which exact regions remain zero?
    z = {}
    for n_, p in rev.named_parameters():
        if int((p == 0).sum()):
            z[n_] = int((p == 0).sum())
    rec["zero_after_3_steps"] = z
    Path("docs/plans/repair_v21/REVIEW_A_plan_surgery_check.json").write_text(
        json.dumps(rec, indent=1, ensure_ascii=False))
    print("still-zero tensors:", json.dumps(z, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
