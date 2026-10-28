"""Reviewer-B: (a) bf16 hole in the reference chunkwise kernel + minimal fix,
(b) independent step-0 identity of the two revival attempts (negative control),
(c) the four non-zero beta_new tensors of layers 18/19.

(a) ``MultiScaleRetention._chunkwise_retention`` builds ``inner_mask`` by
    ``torch.where(causal, gamma**delta, torch.zeros_like(delta, dtype=torch.float32))``.
    With bf16/fp16 activations the two branches are bf16 and fp32, so the result is
    float32; ``matmul(inner_scores_fp32, v_bf16)`` then raises
    "expected scalar type Float but found BFloat16".  Training never hit it because
    v21 ran with RETNET_FAST_CHUNKWISE=1; every chunkwise evaluation in bf16 does.

Minimal patch (modeling_retnet.py, inside ``_chunkwise_retention``, right after
inner_mask is built):

    -        inner_mask = torch.where(causal, gamma[:, None, None] ** delta.masked_fill(~causal, 0),
    -                                 torch.zeros_like(delta, dtype=torch.float32))
    +        inner_mask = torch.where(causal, gamma[:, None, None] ** delta.masked_fill(~causal, 0),
    +                                 torch.zeros_like(delta, dtype=torch.float32)).to(q.dtype)

    python scripts/repair/verify_b_kernel.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import retnet_hf.modeling_retnet as MR  # noqa: E402
from retnet_hf.modeling_retnet import MultiScaleRetention, RetNetForCausalLM, RetNetHFConfig  # noqa: E402
from retnet_hf.retention_fast import chunkwise_batched  # noqa: E402


def fixed_chunkwise(self, q, k, v, state, chunk_size):
    """Exact copy of MultiScaleRetention._chunkwise_retention + the one-line dtype fix."""
    if MR.FAST_CHUNKWISE:
        from retnet_hf.retention_fast import chunkwise_batched as _cb
        return _cb(q, k, v, self.gamma, state, chunk_size)
    bsz, _, tgt_len, key_dim = q.shape
    if tgt_len % chunk_size != 0:
        raise ValueError("bad seq")
    if state is None:
        state = torch.zeros(bsz, self.num_heads, key_dim, v.shape[-1],
                            device=q.device, dtype=q.dtype)
    gamma = self.gamma.to(device=q.device, dtype=q.dtype)
    outputs = []
    rel = torch.arange(chunk_size, device=q.device)
    delta = rel[:, None] - rel[None, :]
    causal = delta >= 0
    inner_mask = torch.where(
        causal, gamma[:, None, None] ** delta.masked_fill(~causal, 0),
        torch.zeros_like(delta, dtype=torch.float32)).to(q.dtype)          # <-- FIX
    cross_decay = gamma[:, None] ** (rel + 1)[None, :]
    value_decay = gamma[:, None] ** (chunk_size - 1 - rel)[None, :]
    chunk_decay = gamma ** chunk_size
    for i in range(tgt_len // chunk_size):
        sl = slice(i * chunk_size, (i + 1) * chunk_size)
        qi, ki, vi = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        inner_scores = torch.matmul(qi, ki.transpose(-1, -2)) * inner_mask
        inner = torch.matmul(inner_scores, vi)
        cross = torch.matmul(qi * cross_decay[None, :, :, None], state)
        outputs.append(inner + cross)
        weighted_v = vi * value_decay[None, :, :, None]
        state = chunk_decay.view(1, -1, 1, 1) * state + \
            torch.matmul(ki.transpose(-1, -2), weighted_v)
    return torch.cat(outputs, dim=2), state


def tiny_model():
    cfg = RetNetHFConfig(vocab_size=128, d_model=64, num_layers=2, num_heads=2,
                         value_dim=128, ffn_dim=128, dropout=0.0, tie_weights=True,
                         use_gla=True, use_swiglu=False, use_growth_ln=False,
                         embed_scale=8.0)
    cfg.mode = "chunkwise"
    cfg.chunk_size = 8
    torch.manual_seed(0)
    return RetNetForCausalLM(cfg).eval()


def part_a():
    print("== (a) bf16 reference chunkwise (model weights bf16, NO autocast: "
          "the eval_holdout path) ==", flush=True)
    ids = torch.randint(1, 128, (1, 16))
    MR.FAST_CHUNKWISE = False
    shapes = {}
    for dt in (torch.bfloat16, torch.float16):
        m = tiny_model().to(dt)
        try:
            m(input_ids=ids)
            print(f"  current code, {dt}: NO ERROR (unexpected)")
            shapes[str(dt)] = True
        except RuntimeError as exc:
            print(f"  current code, {dt}: RAISES RuntimeError: {exc}")
            shapes[str(dt)] = False
    cur_ok = all(shapes.values())
    m = tiny_model()

    # apply the fix and compare against the batched path in bf16
    orig = MultiScaleRetention._chunkwise_retention
    MultiScaleRetention._chunkwise_retention = fixed_chunkwise
    try:
        mb = tiny_model().to(torch.bfloat16)
        with torch.no_grad():
            y_ref = mb(input_ids=ids).logits.float()
        MR.FAST_CHUNKWISE = True
        with torch.no_grad():
            y_fast = mb(input_ids=ids).logits.float()
        MR.FAST_CHUNKWISE = False
        with torch.no_grad():
            y32 = tiny_model()(input_ids=ids).logits.float()
        d = float((y_ref - y_fast).abs().max())
        d32 = float((y_ref - y32).abs().max())
        print(f"  patched: OK. |patched_bf16 - fast_bf16|max = {d:.3e}; "
              f"|patched_bf16 - fp32|max = {d32:.3e}")
        print("  => minimal fix works; a test asserting 'bf16 chunkwise forward does not "
              "raise' fails on current code and passes after the patch")
        fix_ok = True
    finally:
        MultiScaleRetention._chunkwise_retention = orig
        MR.FAST_CHUNKWISE = False
    return cur_ok, fix_ok


def part_b():
    print("\n== (b) step-0 identity of the two revival attempts, seq=256 (2 chunks) ==", flush=True)
    from retnet_hf import RetNetForCausalLM as M
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 256))

    def loss(path):
        m = M.from_pretrained(path, dtype=torch.float32).eval()
        m.config.mode = "chunkwise"
        m.config.chunk_size = 128
        with torch.inference_mode():
            out = m(input_ids=ids, labels=ids)
        return out

    o = loss("checkpoints/retnet_500m_v21_export")
    print(f"  orig loss = {float(o.loss):.8f}", flush=True)
    for tag, path in (("first attempt (beta zeroed)", "checkpoints/repair_probe/v21_revived"),
                      ("corrected (beta preserved)", "checkpoints/repair_probe/v21_revived2")):
        r = loss(path)
        d = float((r.logits - o.logits).abs().max())
        print(f"  {tag:<28} loss={float(r.loss):.8f}  max|dlogits|={d:.6f}", flush=True)


def part_c():
    print("\n== (c) the four non-zero beta_new tensors (layers 18/19) ==", flush=True)
    from safetensors.torch import load_file
    sd = load_file(str(ROOT / "checkpoints/retnet_500m_v21_export/model.safetensors"))
    nz = 0
    for li in range(20):
        for nm in ("norm1", "norm2"):
            b = sd[f"blocks.{li}.{nm}.beta_new"]
            g = sd[f"blocks.{li}.{nm}.gamma_new"]
            z = int((b != 0).sum())
            if z:
                nz += 1
                first = b[:256]
                print(f"  blocks.{li}.{nm}.beta_new: nonzero={z}/{b.numel()} "
                      f"absmax[0:256]={float(first.abs().max()):.6f} "
                      f"gamma_new nonzero={int((g != 0).sum())}")
    print(f"  total non-zero growth-affine tensors: {nz} (+ final_norm beta=0, gamma=0)")


if __name__ == "__main__":
    a = part_a()
    part_b()
    part_c()
    print("\nverdict: current-code bf16-chunkwise broken:", not a[0],
          "| minimal fix works:", a[1])
