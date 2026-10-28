"""Reviewer A — conversion-identity audit in fp32 AND bf16 (the gate the plan was missing).

1) fp32 CPU: converted (GLA-S gates, b=log gamma, W=0) vs original logits on real tokens.
2) bf16 GPU: criterion-style loss delta on real tokens (5 files x 2 windows) + logit deltas —
   the "no step-0 loss cost" claim must be measured in the precision actually trained.
Also checks that the delivered prototype forward is dtype-robust (bf16 model + fp32 gate).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "repair"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from retnet_hf import RetNetForCausalLM  # noqa: E402
from gla_kernel import HeadGate, gla_chunkwise  # noqa: E402

CKPT = "checkpoints/retnet_500m_v21_export"
FILES = ["chinese_fineweb_edu_v2", "cosmopedia", "fineweb_edu", "open_web_math", "wikipedia_zh"]


def patch_gate(model, device):
    for blk in model.blocks:
        msr = blk.msr
        gate = HeadGate(msr.d_model, msr.num_heads, rank=8, groups=1,
                        gamma=msr.gamma.detach()).to(device=device)   # fp32 params
        msr.add_module("gate", gate)
        orig = msr.forward

        def forward(x, mode="parallel", state=None, offset=0, return_state=False,
                    chunk_size=64, _orig=orig, _gate=gate, _msr=msr):
            if mode != "chunkwise":
                return _orig(x, mode=mode, state=state, offset=offset,
                             return_state=return_state, chunk_size=chunk_size)
            bsz, tgt_len, _ = x.shape
            q, k, v, gproj = _msr._project_and_rotate(x, offset)
            logdecay = _gate(x.float())          # dtype-robust: gate in fp32
            out, new_state = gla_chunkwise(q, k, v, logdecay, state, chunk_size)
            out = _msr._head_group_norm(out, _msr.num_heads, _msr.group_norm, bsz, tgt_len)
            out = F.silu(gproj) * out
            out = _msr.dropout(out)
            out = _msr.out_proj(out)
            return (out, new_state) if return_state else out
        msr.forward = forward
    return model


def windows(seq=2048, nwin=2, files=FILES):
    out = []
    for name in files:
        a = np.load(f"data_cache/pretrain_v2/{name}_val.npy", mmap_mode="r")
        for w in range(nwin):
            arr = np.asarray(a[w * (seq + 1):(w + 1) * (seq + 1)], dtype=np.int64)
            out.append((name, arr[:-1], arr[1:]))
    return out


def main() -> int:
    torch.manual_seed(0)
    wins = windows()

    # ---------- fp32 CPU logits identity ----------
    m = RetNetForCausalLM.from_pretrained(CKPT, dtype=torch.float32)
    m.config.mode, m.config.chunk_size = "chunkwise", 128
    m.eval()
    name0, x0, y0 = wins[0][0], torch.from_numpy(wins[0][1])[None, :], torch.from_numpy(wins[0][2])[None, :]
    with torch.inference_mode():
        base_logits = m(input_ids=x0, labels=y0).logits.clone()
        base_loss0 = float(m(input_ids=x0, labels=y0).loss)
    m = patch_gate(m, "cpu")
    with torch.inference_mode():
        conv_logits = m(input_ids=x0, labels=y0).logits
        conv_loss0 = float(m(input_ids=x0, labels=y0).loss)
    print(f"[fp32 cpu] max|dlogits|={float((base_logits-conv_logits).abs().max()):.3e} "
          f"loss {base_loss0:.6f} -> {conv_loss0:.6f} (d={conv_loss0-base_loss0:+.2e})", flush=True)
    del m
    import gc
    gc.collect()

    # ---------- bf16 GPU: criterion-style loss delta on 10 windows ----------
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = RetNetForCausalLM.from_pretrained(CKPT, dtype=torch.bfloat16).to(dev)
    m.config.mode, m.config.chunk_size = "chunkwise", 128
    m.eval()

    def eval_all(model):
        per = {}
        tot_loss, tot_tok = 0.0, 0
        with torch.inference_mode():
            for name, xi, yi in wins:
                x = torch.from_numpy(xi)[None, :].to(dev)
                y = torch.from_numpy(yi)[None, :].to(dev)
                out = model(input_ids=x, labels=y)
                n = y.numel()
                tot_loss += float(out.loss) * n
                tot_tok += n
                per.setdefault(name, [0.0, 0])
                per[name][0] += float(out.loss) * n
                per[name][1] += n
        return tot_loss / tot_tok, {k: v[0] / v[1] for k, v in per.items()}

    base_avg, base_per = eval_all(m)
    name0, x0b, y0b = wins[0][0], torch.from_numpy(wins[0][1])[None, :].to(dev), \
        torch.from_numpy(wins[0][2])[None, :].to(dev)
    with torch.inference_mode():
        lb = m(input_ids=x0b, labels=y0b).logits.clone()
    m = patch_gate(m, dev)
    conv_avg, conv_per = eval_all(m)
    with torch.inference_mode():
        lc = m(input_ids=x0b, labels=y0b).logits
    dl = float((lb - lc).abs().max())
    rel = dl / max(1e-9, float(lb.abs().max()))
    print(f"[bf16 {dev}] criterion-style loss {base_avg:.6f} -> {conv_avg:.6f} "
          f"(delta={conv_avg-base_avg:+.2e} nat) ; max|dlogits|={dl:.3e} rel={rel:.2e}", flush=True)
    for k in FILES:
        print(f"   {k:26s} {base_per[k]:.5f} -> {conv_per[k]:.5f}  d={conv_per[k]-base_per[k]:+.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
