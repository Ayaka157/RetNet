"""bf16 criterion-loss delta of the function-preserving GLA conversion (real tokens).

The fp32 identity is exact (1.5e-5). In the *training dtype* the converted model is not
bit-identical (fp32 gate/mask vs the scalar kernel's fp32 table then bf16 cast). The
plan claims "no step-0 loss cost"; this measures the actual bf16 delta on real held-out
tokens and gates it at <= 0.005 nat.

  python scripts/repair/verify_b_gla_bf16delta.py --seq 2048 --windows 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from retnet_hf import RetNetForCausalLM  # noqa: E402
from scripts.repair.gla_bench import patch_gla  # noqa: E402

CKPT = "checkpoints/retnet_500m_v21_export"


@torch.inference_mode()
def loss_and_logits(model, x, y):
    out = model(input_ids=x, labels=y)
    return float(out.loss), out.logits.float().clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--val", default="chinese_fineweb_edu_v2")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free {free/2**30:.2f}/{total/2**30:.2f} GiB", flush=True)
    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    arr = np.load(ROOT / f"data_cache/pretrain_v2/{args.val}_val.npy", mmap_mode="r")
    width = args.seq + 1
    n = min(args.windows, int(arr.shape[0]) // width)
    rows = np.stack([np.asarray(arr[i * width:(i + 1) * width], dtype=np.int64)
                     for i in range(n)])
    x = torch.from_numpy(rows[:, :-1]).to(dev)
    y = torch.from_numpy(rows[:, 1:]).to(dev)

    m = RetNetForCausalLM.from_pretrained(str(ROOT / CKPT), dtype=dt).to(dev).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    l0, logits0 = loss_and_logits(m, x, y)
    print(f"[orig]  bf16 loss = {l0:.6f}", flush=True)

    idx = patch_gla(m, layers="all", rank=8, groups=1, device=dev, dtype=dt)
    n_gate = sum(p.numel() for nm, p in m.named_parameters() if ".gate." in nm)
    n_sd = sum(1 for k in m.state_dict() if ".gate." in k)
    print(f"[patch] {len(idx)} layers, gate params={n_gate:,} state_dict gate keys={n_sd}",
          flush=True)
    l1, logits1 = loss_and_logits(m, x, y)
    d = float((logits1 - logits0).abs().max())
    rel = d / float(logits0.abs().max().clamp_min(1e-9))
    print(f"[gla]   bf16 loss = {l1:.6f}   |Δloss| = {abs(l1-l0):.6f} nat", flush=True)
    print(f"[ident] max|Δlogits| = {d:.3e}  (relative {rel:.3e})", flush=True)
    rec = {"val": args.val, "seq": args.seq, "windows": n, "dtype": args.dtype,
           "loss_orig": l0, "loss_gla": l1, "d_loss_nat": abs(l1 - l0),
           "max_dlogits": d, "rel_dlogits": rel, "gate_params": n_gate,
           "gate_state_dict_keys": n_sd,
           "pass_0p005": abs(l1 - l0) <= 0.005}
    out = ROOT / "logs" / "repair_v21_planner" / "gla_bf16_delta_reviewerB.json"
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[gate] |Δloss| <= 0.005: {rec['pass_0p005']}")
    print("[out]", out)


if __name__ == "__main__":
    main()
