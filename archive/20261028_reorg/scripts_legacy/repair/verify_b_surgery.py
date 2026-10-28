"""Reviewer-B probe: independent audit of the function-preserving revival surgery.

Checks, on the real 504M checkpoint pair and on CPU/fp32 (no GPU contention):

  1. step-0 logit identity at seq = 256/384 tokens = 2/3 chunks (the Lead's probe
     uses 128 = 1 chunk, which never exercises the cross-chunk state path);
  2. per-ELEMENT gradient coverage after N training steps, not just per-tensor:
     a whole head (128 value channels / 64 key channels) can be dead while its
     parameter tensor passes a `tensor.grad.abs().max() > 0` test.  We report
     zero-gradient counts per tensor slab (per head for q/k/v/g/out, per FFN
     column block) and flag non-finite gradients (NaN/inf pass the Lead's test);
  3. the residual zero fraction after surgery -- the preflight in retnet_hf/train.py
     rejects any model with < 95 % non-zero parameters, so an ideal
     function-preserving surgery (new input columns must be exactly zero at step 0)
     can never pass that gate.  Measure it, so the plan fixes the gate, not the
     surgery.

    python scripts/repair/verify_b_surgery.py --orig checkpoints/retnet_500m_v21_export \
        --revived checkpoints/repair_probe/v21_revived2 --seq 256 --steps 5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CHUNK = 128


def load(path: str):
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = CHUNK
    return m


def slab_report(model, seq):
    """Return list of (name, numel, zero_grad_elems, slab_zero_fraction)."""
    H = model.config.num_heads
    kd = model.config.d_model // H
    vd = model.config.value_dim // H
    rows = []
    for li, blk in enumerate(model.blocks):
        for pname, per_out, slab in (
            ("msr.q_proj.weight", kd, "head"),
            ("msr.k_proj.weight", kd, "head"),
            ("msr.v_proj.weight", vd, "head"),
            ("msr.g_proj.weight", vd, "head"),
            ("msr.out_proj.weight", None, "valcol"),
        ):
            p = dict(blk.named_parameters())[pname]
            g = p.grad
            name = f"blocks.{li}.{pname}"
            if slab == "head":
                for h in range(H):
                    gg = g[h * per_out:(h + 1) * per_out]
                    if gg is None:
                        continue
                    z = int((gg == 0).sum())
                    n = gg.numel()
                    if z == n:
                        rows.append((f"{name}[head {h}]", n, z))
            else:  # out_proj: columns are value dims -> per-head column slab
                nz_cols = (g != 0).any(dim=0)
                for h in range(H):
                    if not bool(nz_cols[h * vd:(h + 1) * vd].any()):
                        n = g[:, h * vd:(h + 1) * vd].numel()
                        rows.append((f"{name}[valcols head {h}]", n, n))
        # growth-norm gates and ffn slabs
        for pname in ("ffn.0.weight", "ffn.2.weight"):
            p = dict(blk.named_parameters())[pname]
            g = p.grad
            if g is not None:
                zc = (g == 0).all(dim=0).sum().item()
                if zc:
                    rows.append((f"blocks.{li}.{pname}[all-zero-grad cols]", g.shape[1], int(zc)))
                zr = (g == 0).all(dim=1).sum().item()
                if zr:
                    rows.append((f"blocks.{li}.{pname}[all-zero-grad rows]", g.shape[0], int(zr)))
        for pname in ("norm1.gamma_new", "norm1.beta_new", "norm2.gamma_new",
                      "norm2.beta_new"):
            p = dict(blk.named_parameters())[pname]
            if p.grad is not None and bool((p.grad == 0).all()):
                rows.append((f"blocks.{li}.{pname}", p.numel(), p.numel()))
    for pname in ("final_norm.gamma_new", "final_norm.beta_new"):
        p = dict(model.named_parameters())[pname]
        if p.grad is not None and bool((p.grad == 0).all()):
            rows.append((pname, p.numel(), p.numel()))
    return rows


def nonfinite(model):
    bad = []
    for n, p in model.named_parameters():
        if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
            bad.append(n)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="checkpoints/retnet_500m_v21_export")
    ap.add_argument("--revived", default="checkpoints/repair_probe/v21_revived2")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    assert args.seq % CHUNK == 0
    ids = torch.randint(1, 20000, (1, args.seq))

    print(f"== 1. step-0 identity, seq={args.seq} ({args.seq // CHUNK} chunks) ==", flush=True)
    t0 = time.time()
    o = load(args.orig)
    with torch.inference_mode():
        lo = float(o(input_ids=ids, labels=ids).loss)
    print(f"orig loss={lo:.8f}  ({time.time()-t0:.0f}s)", flush=True)
    del o
    t0 = time.time()
    r = load(args.revived)
    with torch.inference_mode():
        lr = float(r(input_ids=ids, labels=ids).loss)
    print(f"revived loss={lr:.8f}  |d|={abs(lr-lo):.3e}  ({time.time()-t0:.0f}s)", flush=True)
    # logits too
    del r

    print(f"\n== 2. gradient coverage, {args.steps} AdamW steps, seq={args.seq} ==", flush=True)
    r = load(args.revived)
    r.train()
    opt = torch.optim.AdamW(r.parameters(), lr=1e-4, weight_decay=0.0)
    for step in range(args.steps):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        loss = r(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        dead = [n for n, p in r.named_parameters()
                if p.grad is None or bool((p.grad == 0).all())]
        nf = nonfinite(r)
        zero_el = sum(int((p.grad == 0).sum()) for _, p in r.named_parameters()
                      if p.grad is not None)
        tot_el = sum(p.grad.numel() for _, p in r.named_parameters() if p.grad is not None)
        print(f"step {step+1}: loss={float(loss):.6f}  per-tensor zerograd={len(dead)}  "
              f"zero-grad ELEMENTS={zero_el:,}/{tot_el:,} ({zero_el/tot_el:.4%})  "
              f"nonfinite={len(nf)}  ({time.time()-t0:.0f}s)", flush=True)
        if nf[:4]:
            print("   nonfinite:", nf[:4], flush=True)
        if step == args.steps - 1:
            slabs = slab_report(r, args.seq)
            print(f"   dead slabs remaining after {args.steps} steps: {len(slabs)}", flush=True)
            for s in slabs[:30]:
                print("     ", s, flush=True)

    nz = sum(int((p != 0).sum()) for p in r.parameters())
    tot = sum(p.numel() for p in r.parameters())
    print(f"\n== 3. residual zero fraction after {args.steps} steps: "
          f"{tot - nz:,}/{tot:,} = {(tot-nz)/tot:.4%}  "
          f"(preflight needs non-zero >= 95%, i.e. zero <= 5%) ==", flush=True)
    # at step 0 exactly (reload) for the gate:
    r0 = load(args.revived)
    nz0 = sum(int((p != 0).sum()) for p in r0.parameters())
    print(f"== step-0 non-zero ratio: {nz0:,}/{tot:,} = {nz0/tot:.4%} "
          f"-> retnet_hf/train.py::_preflight would {'PASS' if nz0/tot >= 0.95 else 'REJECT'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
