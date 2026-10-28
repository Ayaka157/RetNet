"""Verify a revived checkpoint: step-0 logit identity, then gradient coverage.

    python scripts/repair/common_verify.py \
        --orig checkpoints/retnet_500m_v21_export \
        --revived checkpoints/repair_probe/v21_revived \
        --seq 128 --steps 5

Runs on CPU in float32 by default so it does not compete for the 8 GB GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def load(model_dir: str, device: str):
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--revived", default="checkpoints/repair_probe/v21_revived")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="logs/repair_verify.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, args.seq))

    orig = load(args.orig, args.device)
    with torch.inference_mode():
        lo = orig(input_ids=ids, labels=ids)
    print(f"[orig] loss={float(lo.loss):.8f}", flush=True)
    logits_o = lo.logits.clone()
    del orig
    import gc
    gc.collect()

    rev = load(args.revived, args.device)
    with torch.inference_mode():
        lr = rev(input_ids=ids, labels=ids)
    print(f"[revived] loss={float(lr.loss):.8f}", flush=True)
    d_logits = float((lr.logits - logits_o).abs().max())
    d_loss = abs(float(lr.loss) - float(lo.loss))
    print(f"[identity] max|Δlogits|={d_logits:.3e}  |Δloss|={d_loss:.3e}", flush=True)
    del lr
    gc.collect()

    # ---- gradient audit ----------------------------------------------------
    rev.train()
    opt = torch.optim.AdamW(rev.parameters(), lr=1e-4, weight_decay=0.0)
    zero_first: list[str] = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        out = rev(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        dead = [n for n, p in rev.named_parameters()
                if p.grad is None or p.grad.abs().max().item() == 0.0]
        if step == 0:
            zero_first = dead
        print(f"[grad] step {step + 1}: loss={float(out.loss):.6f} "
              f"zero-grad params={len(dead)}", flush=True)

    still = [n for n, p in rev.named_parameters()
             if p.grad is None or p.grad.abs().max().item() == 0.0]
    nz = sum(int((p != 0).sum()) for p in rev.parameters())
    total = sum(p.numel() for p in rev.parameters())
    print(f"[grad] survivors after {args.steps} steps: {len(still)}")
    print("[grad] first-step dead sample:", zero_first[:12])
    print(f"[params] nonzero after {args.steps} steps: {nz:,}/{total:,} = {nz / total:.4%}")

    rec = {"orig": args.orig, "revived": args.revived, "seq": args.seq,
           "identity_max_dlogits": d_logits, "identity_abs_dloss": d_loss,
           "first_step_zero_grad": zero_first, "survivor_zero_grad": still,
           "nonzero_after": nz, "total": total, "steps": args.steps}
    Path(args.out).write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
