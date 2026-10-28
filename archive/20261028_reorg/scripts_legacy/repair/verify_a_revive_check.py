"""Reviewer A — independent re-run of the revival verify (identity + gradient coverage).

Does NOT import the Lead's common_verify.py; writes its own forward/backward audit so the
number can be cross-checked.

    python scripts/repair/verify_a_revive_check.py \
        --orig checkpoints/retnet_500m_v21_export \
        --revived checkpoints/repair_probe/v21_revived2 \
        --seq 128 --steps 5 --out docs/plans/repair_v21/REVIEW_A_revive_check.json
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
    m = RetNetForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--revived", default="checkpoints/repair_probe/v21_revived2")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="docs/plans/repair_v21/REVIEW_A_revive_check.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, args.seq))

    rec: dict = {"orig": args.orig, "revived": args.revived, "seq": args.seq}

    orig = load(args.orig, args.device).eval()
    with torch.inference_mode():
        lo = orig(input_ids=ids, labels=ids)
    logits_o = lo.logits.clone()
    rec["orig_loss"] = float(lo.loss)
    del orig
    import gc
    gc.collect()

    rev = load(args.revived, args.device).eval()
    with torch.inference_mode():
        lr = rev(input_ids=ids, labels=ids)
    rec["revived_loss"] = float(lr.loss)
    rec["identity_max_dlogits"] = float((lr.logits - logits_o).abs().max())
    rec["identity_abs_dloss"] = abs(float(lr.loss) - float(lo.loss))
    del lr, logits_o
    gc.collect()

    # static non-zero count of the checkpoint as loaded
    nz0 = sum(int((p != 0).sum()) for p in rev.parameters())
    tot = sum(p.numel() for p in rev.parameters())
    rec["nonzero_after_surgery"] = nz0
    rec["total"] = tot

    rev.train()
    opt = torch.optim.AdamW(rev.parameters(), lr=1e-4, weight_decay=0.0)
    per_step = []
    last_dead = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        out = rev(input_ids=ids, labels=ids)
        out.loss.backward()
        dead = [n for n, p in rev.named_parameters()
                if p.grad is None or p.grad.abs().max().item() == 0.0]
        last_dead = dead
        opt.step()
        nz = sum(int((p != 0).sum()) for p in rev.parameters())
        per_step.append({"step": step + 1, "loss": float(out.loss),
                         "zero_grad_params": len(dead), "nonzero": nz,
                         "zeros_left": tot - nz})
        print(f"step {step+1}: loss={float(out.loss):.6f} zero_grad={len(dead)} "
              f"nonzero={nz:,} zeros_left={tot-nz:,}", flush=True)

    rec["per_step"] = per_step
    rec["zero_grad_after_last_backward"] = sorted(last_dead)
    # what are the still-zero tensors and how many entries
    zero_by_tensor = {}
    for n, p in rev.named_parameters():
        z = int((p == 0).sum())
        if z:
            zero_by_tensor[n] = z
    rec["zero_by_tensor_after_steps"] = zero_by_tensor
    Path(args.out).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"[out] {args.out}")
    print("still-zero tensors:", json.dumps(zero_by_tensor, indent=1)[:2000])
    print("zero-grad tensors after last backward:", len(last_dead))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
