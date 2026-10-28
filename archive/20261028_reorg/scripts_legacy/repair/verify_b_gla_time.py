"""Reviewer-B independent GLA step-time measurement (3070, seq 2048).

Runs the same protocol as gla_bench.py but with the **fp32 gate path** the real
training must use (the planner's prototype puts the gate/ log-decay / cumsum /
mask in bf16, which we measured to be a 3% mask error).

Also reports the mask/exp cost for G=1/4/8 to bound the grouped variant cost,
and (optionally) batch 2 for the G=1 arm.

  python scripts/repair/verify_b_gla_time.py --batch 1
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from retnet_hf import RetNetForCausalLM  # noqa: E402
from scripts.repair.gla_kernel import HeadGate  # noqa: E402

CKPT = "checkpoints/retnet_500m_v21_export"


def gla_chunkwise_fp32mask(q, k, v, g_t, state, chunk_size):
    """Same math as gla_kernel.gla_chunkwise, but cumsum/mask/T in fp32.

    g_t: fp32 [B,L,H] (or [B,H,L]); q,k,v may be bf16 (matmuls stay bf16).
    """
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = int(chunk_size)
    nc = L // C
    dev = q.device
    g = g_t.transpose(1, 2) if g_t.shape[:2] == (B, L) else g_t
    g = g.reshape(B, H, nc, C).float()                       # fp32
    qr = q.view(B, H, nc, C, kd)
    kr = k.view(B, H, nc, C, kd)
    vr = v.view(B, H, nc, C, vd)
    G = torch.cumsum(g, dim=-1)                              # fp32
    ar = torch.arange(C, device=dev)
    causal = ar[:, None] >= ar[None, :]
    delta = torch.where(causal, G[..., :, None] - G[..., None, :],
                        torch.zeros((), device=dev, dtype=torch.float32))
    mask = (torch.exp(delta) * causal.to(torch.float32)).to(q.dtype)
    qk = torch.matmul(qr, kr.transpose(-1, -2))
    inner = torch.matmul(qk * mask, vr)
    Glast = G[..., -1]
    val_decay = torch.exp(Glast[..., None] - G).to(q.dtype)
    U = torch.matmul(kr.transpose(-1, -2), vr * val_decay[..., None])
    Uflat = U.reshape(B, H, nc, kd * vd).float()
    P = torch.cumsum(Glast, dim=-1)
    Ce = P - Glast
    diff = torch.where(torch.tril(torch.ones(nc, nc, device=dev, dtype=torch.bool), -1),
                       Ce[..., :, None] - P[..., None, :],
                       torch.zeros((), device=dev, dtype=torch.float32))
    lower = torch.tril(torch.ones(nc, nc, device=dev, dtype=torch.bool), -1)
    T = torch.exp(diff) * lower.to(torch.float32)
    S_prev = torch.matmul(T.to(Uflat.dtype), Uflat).view(B, H, nc, kd, vd)
    if state is not None:
        S_prev = S_prev + torch.exp(Ce)[..., None, None] * state.reshape(B, H, 1, kd, vd).float()
    Ce2 = torch.cat([torch.zeros(B, H, 1, device=dev), P], dim=-1)
    valid2 = torch.arange(nc + 1, device=dev)[:, None] > torch.arange(nc, device=dev)[None, :]
    diff2 = torch.where(valid2, Ce2[..., :, None] - P[..., None, :],
                        torch.zeros((), device=dev, dtype=torch.float32))
    T2 = torch.exp(diff2) * valid2.to(torch.float32)
    S_all = torch.matmul(T2.to(Uflat.dtype), Uflat).view(B, H, nc + 1, kd, vd)
    if state is not None:
        S_all = S_all + torch.exp(Ce2)[..., None, None] * state.reshape(B, H, 1, kd, vd).float()
    cross = torch.matmul((qr * torch.exp(G)[..., None]).to(q.dtype), S_prev.to(q.dtype))
    return (inner + cross).reshape(B, H, L, vd), S_all[:, :, nc].to(q.dtype)


def make_gla_forward_fp32gate(msr, gate):
    orig = msr.forward

    def forward(x, mode="parallel", state=None, offset=0, return_state=False, chunk_size=64):
        if mode != "chunkwise":
            return orig(x, mode=mode, state=state, offset=offset,
                        return_state=return_state, chunk_size=chunk_size)
        bsz, tgt_len, _ = x.shape
        q, k, v, gproj = msr._project_and_rotate(x, offset)
        logdecay = gate(x.float())                    # fp32 [B,L,H], <=0
        out, new_state = gla_chunkwise_fp32mask(q, k, v, logdecay, state, chunk_size)
        out = msr._head_group_norm(out, msr.num_heads, msr.group_norm, bsz, tgt_len)
        out = F.silu(gproj) * out
        out = msr.dropout(out)
        out = msr.out_proj(out)
        return (out, new_state) if return_state else out

    return forward


def patch(model, layers="all", rank=8):
    idx = list(range(20)) if layers == "all" else list(range(20 - int(layers), 20))
    gates = []
    for i in idx:
        msr = model.blocks[i].msr
        gate = HeadGate(msr.d_model, msr.num_heads, rank=rank,
                        gamma=msr.gamma.detach()).to(device=next(model.parameters()).device,
                                                     dtype=torch.float32)
        model.blocks[i].msr.forward = make_gla_forward_fp32gate(msr, gate)
        gates.append(gate)
    return idx, gates


def load(dev, dt=torch.bfloat16):
    m = RetNetForCausalLM.from_pretrained(str(ROOT / CKPT), dtype=dt).to(dev)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m.train()


def timeit(model, batch, seq, reps=8, warm=3, lr=1e-4):
    dev = next(model.parameters()).device
    ids = torch.randint(1, 20000, (batch, seq), device=dev)
    labels = ids.clone()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
    def one():
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(out.loss)
    try:
        for _ in range(warm):
            one()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, "OOM"
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        loss = one()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), "SGD"


def mask_cost():
    dev = torch.device("cuda")
    out = {}
    B, H, nc, C = 1, 22, 16, 128
    for G in (1, 4, 8):
        g = -torch.rand(B, H, nc, C, G, device=dev) * 0.5
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            Gm = torch.cumsum(g, dim=-2)
            delta = Gm[..., :, None, :] - Gm[..., None, :, :]
            mask = torch.exp(delta.clamp(max=0.0))
        torch.cuda.synchronize()
        out[f"G{G}"] = (time.perf_counter() - t0) / 50 * 1000
        print(f"[mask] G={G}: {out[f'G{G}']:.3f} ms per layer", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free {free/2**30:.2f}/{total/2**30:.2f} GiB", flush=True)
    res = {"batch": args.batch, "seq": args.seq, "arms": {}}
    base = load(torch.device("cuda"))
    ms, opt = timeit(base, args.batch, args.seq)
    if ms is None:
        raise SystemExit("baseline OOM")
    res["arms"]["baseline"] = {"ms": ms * 1e3, "tok_s": args.batch * args.seq / ms, "opt": opt}
    print(f"[time] baseline            {ms*1e3:8.1f} ms/step {args.batch*args.seq/ms:8.0f} tok/s",
          flush=True)
    del base
    torch.cuda.empty_cache()
    for layers in ("all", 8, 4):
        m = load(torch.device("cuda"))
        idx, gates = patch(m, layers=layers)
        ms, opt = timeit(m, args.batch, args.seq)
        if ms is None:
            print(f"[time] gla_{layers}: OOM", flush=True)
            res["arms"][f"gla_{layers}"] = "OOM"
        else:
            pen = ms / (res["arms"]["baseline"]["ms"] / 1e3) - 1
            res["arms"][f"gla_{layers}"] = {"ms": ms * 1e3, "penalty": pen, "opt": opt}
            print(f"[time] gla_{layers:>3}({len(idx)}L,fp32gate) {ms*1e3:8.1f} ms/step "
                  f"penalty={pen*100:+.1f}%", flush=True)
        del m, gates
        torch.cuda.empty_cache()
    res["mask_per_layer_ms"] = mask_cost()
    out = ROOT / "logs" / "repair_v21_planner" / "gla_time_reviewerB.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("[out]", out)


if __name__ == "__main__":
    main()
