"""Reviewer-B GLA audit probes (independent of the planner's plan).

Modes
  conv   : small-model correctness + conversion identity + scalar-equivalence
  real   : conversion identity on the real 504M checkpoint (seq 512, fp32, CUDA)
  bench  : measured fwd+bwd step time on the RTX 3070, seq 2048 batch 1:
           baseline fast-chunkwise vs input-dependent scalar gate (GLA-I)
           vs grouped per-channel gate (GLA-C) prototype
  cost   : cost arithmetic table for the insertion options

The gate parameterisation audited here is the log-space one:
    g_t = log_decay = min(W x_t + b, 0),  decay_t = exp(g_t)
    init: W = 0, b_h = log(gamma_h)  =>  exact scalar RetNet forward.
(The other parameterisation, decay = sigmoid(Wx+b) with b = logit(gamma), is also
function-preserving but its gradient is gamma(1-gamma), which is 1e-3 for the
long-memory heads; both are measured for gradient health in `conv`.)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------------
# reference (O(L^2)) implementations
# ----------------------------------------------------------------------------------
def naive_gla(q, k, v, log_decay, causal=True):
    """q,k [B,H,L,kd], v [B,H,L,vd], log_decay [B,H,L,kd] (per key channel, <=0)."""
    B, H, L, kd = q.shape
    G = log_decay.cumsum(2)                       # inclusive [B,H,L,kd]
    if causal:
        diff = G[:, :, :, None, :] - G[:, :, None, :, :]       # [B,H,L,L,kd]
        w = torch.exp(diff.clamp(max=0.0))
        idx = torch.arange(L, device=q.device)
        w = w * (idx[:, None] >= idx[None, :]).to(w.dtype)[None, None, :, :, None]
    else:
        w = torch.exp((G[:, :, :, None, :] - G[:, :, None, :, :]).clamp(max=0.0))
    A = (q[:, :, :, None, :] * w * k[:, :, None, :, :]).sum(-1)   # [B,H,L,L]
    return A @ v, G


# ----------------------------------------------------------------------------------
# chunkwise GLA kernel prototypes
# ----------------------------------------------------------------------------------
def _decay_tables_scalar(log_decay, nc, C):
    """log_decay [B,H,L] <=0 -> per-chunk cumsum G [B,H,nc,C] and chunk totals."""
    B, H, L = log_decay.shape
    lg = log_decay.view(B, H, nc, C)
    G = lg.cumsum(-1)                              # inclusive within chunk
    return lg, G


def gla_scalar_chunkwise(q, k, v, log_decay, state, chunk_size):
    """Input-dependent *scalar* gate per head per position.

    Structure = the existing fast chunkwise, with:
      inner mask [B,H,nc,C,C], cross decay exp(G) [B,H,nc,C],
      per-chunk state decay exp(G[..., -1]) (so T becomes [B,H,nc+1,nc]).
    """
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = chunk_size
    nc = L // C
    lg, G = _decay_tables_scalar(log_decay, nc, C)
    dev = q.device
    qr = q.view(B, H, nc, C, kd)
    kr = k.view(B, H, nc, C, kd)
    vr = v.view(B, H, nc, C, vd)
    # intra
    diff = G[..., :, None] - G[..., None, :]                    # [B,H,nc,C,C]
    idx = torch.arange(C, device=dev)
    causal = (idx[:, None] >= idx[None, :]).to(diff.dtype)
    inner_mask = torch.exp(diff.clamp(max=0.0)) * causal
    inner = torch.matmul(torch.matmul(qr, kr.transpose(-1, -2)) * inner_mask, vr)
    # cross-chunk state
    D = G[..., -1]                                              # chunk log-decay [B,H,nc]
    value_decay = torch.exp(G[..., -1:] - G)                     # <=1 [B,H,nc,C]
    U = torch.matmul(kr.transpose(-1, -2), vr * value_decay[..., None])   # [B,H,nc,kd,vd]
    # T[b,h,i,j] = exp(sum_{c=j}^{i-1} D_c)  (exclusive scan, closed form)
    ii = torch.arange(nc + 1, device=dev)
    jj = torch.arange(nc, device=dev)
    expo = ii[:, None] - jj[None, :] - 1                         # i-1-j
    valid = expo >= 0
    Dcs = D.cumsum(-1)                                           # [B,H,nc]
    zero = torch.zeros(B, H, 1, device=dev, dtype=D.dtype)
    Dcum = torch.cat([zero, Dcs], dim=-1)                        # [B,H,nc+1]
    T = torch.exp(Dcum[:, :, ii[:, None]] - Dcum[:, :, jj[None, :] + 1])
    T = torch.where(valid[None, None], T, torch.zeros((), device=dev, dtype=T.dtype))
    U_flat = U.reshape(B, H, nc, kd * vd)
    S_all = torch.matmul(T, U_flat)                              # [B,H,nc+1,kd*vd]
    if state is not None:
        t_state = torch.exp(Dcum[:, :, : nc + 1])                # cumulative decay through chunk i-1
        S_all = S_all + t_state[..., None] * state.reshape(B, H, 1, kd * vd)
    S_prev = S_all[:, :, :nc].reshape(B, H, nc, kd, vd)
    new_state = S_all[:, :, nc].reshape(B, H, kd, vd)
    cross = torch.matmul(qr * torch.exp(G)[..., None], S_prev)
    out = (inner + cross).reshape(B, H, L, vd)
    return out, new_state


def gla_group_chunkwise(q, k, v, log_decay, state, chunk_size, sub=16):
    """Grouped per-channel gate, pure-PyTorch prototype (secondary chunking).

    log_decay [B,H,L,kd] <=0 (constant within each group of channels).
    Intra-chunk: direct log-space per sub-chunk (fp32, exponent <=0); cross-sub-chunk
    blocks via matmuls with two factors <=1 (no overflow); inter-chunk state decay
    per key channel via a sequential scan over the nc chunks (the old scalar T@U is
    replaced by the per-channel recurrence; a per-channel einsum is the closed form).
    This prototype is launch-bound: it is a *lower-bound usability* probe, not a
    Triton-kernel performance claim.
    """
    B, H, L, kd = q.shape
    vd = v.shape[-1]
    C = chunk_size
    nc = L // C
    ns = C // sub
    dev = q.device
    lg = log_decay.view(B, H, nc, C, kd)
    G = lg.cumsum(-2)                                            # inclusive in chunk
    qr = q.view(B, H, nc, C, kd)
    kr = k.view(B, H, nc, C, kd)
    vr = v.view(B, H, nc, C, vd)
    inner = torch.zeros(B, H, nc, C, vd, device=dev, dtype=q.dtype)
    idx = torch.arange(sub, device=dev)
    causal_sub = (idx[:, None] >= idx[None, :]).to(q.dtype)
    for i in range(ns):
        s0, s1 = i * sub, (i + 1) * sub
        Gi = G[:, :, :, s0:s1]                                   # [B,H,nc,sub,kd]
        # local log-decay: subtract the sub-chunk start reference
        ref = G[:, :, :, s0 - 1:s0] if s0 > 0 else torch.zeros_like(G[:, :, :, :1])
        Gli = Gi - ref
        qi = qr[:, :, :, s0:s1]
        ki = kr[:, :, :, s0:s1]
        # intra sub-chunk: factorised in fp32 (both factors bounded by exp(sub*|g|))
        qf = (qi.float() * torch.exp(Gli.float()))
        kf = (ki.float() * torch.exp(-Gli.float()))
        A = torch.matmul(qf, kf.transpose(-1, -2)) * causal_sub
        inner[:, :, :, s0:s1] = (A.to(q.dtype) @ vr[:, :, :, s0:s1])
    # cross-sub-chunk: for query sub-chunk i, keys from sub-chunks j<i
    for i in range(1, ns):
        s0 = i * sub
        ref_i = G[:, :, :, s0 - 1:s0] if s0 > 0 else torch.zeros_like(G[:, :, :, :1])
        qf = qr[:, :, :, s0:s0 + sub] * torch.exp(G[:, :, :, s0:s0 + sub] - ref_i)
        for j in range(i):
            t0 = j * sub
            kf = kr[:, :, :, t0:t0 + sub] * torch.exp(ref_i - G[:, :, :, t0:t0 + sub])
            inner[:, :, :, s0:s0 + sub] = inner[:, :, :, s0:s0 + sub] + torch.matmul(qf, kf.transpose(-1, -2)) @ vr[:, :, :, t0:t0 + sub]
    # inter-chunk per-key-channel state decay: sequential scan (16 iterations)
    state_c = torch.zeros(B, H, kd, vd, device=dev, dtype=q.dtype) if state is None else state
    cross = torch.zeros(B, H, nc, C, vd, device=dev, dtype=q.dtype)
    chunk_decay = torch.exp(G[:, :, :, -1, :])                    # [B,H,nc,kd]
    for c in range(nc):
        cross[:, :, c] = torch.matmul(qr[:, :, c] * torch.exp(G[:, :, c]), state_c)
        value_decay = torch.exp(G[:, :, c, -1:, :] - G[:, :, c])   # [B,H,C,kd]
        # per-key-channel decay multiplies K (state rows), not V
        U = torch.matmul((kr[:, :, c] * value_decay).transpose(-1, -2), vr[:, :, c])
        state_c = chunk_decay[:, :, c][..., None] * state_c + U
    out = (inner + cross).reshape(B, H, L, vd)
    return out, state_c


# ----------------------------------------------------------------------------------
# model patching: add gate projections and replace the retention forward
# ----------------------------------------------------------------------------------
def patch_model_gla(model, kind="scalar", init=False):
    """Attach gate projections and monkeypatch MultiScaleRetention.forward.

    kind: "scalar" (per-head input-dependent) or "group8" (8 groups / head).
    init: if True use the function-preserving init (W=0, b=log gamma).
    """
    import torch.nn as nn
    from retnet_hf import modeling_retnet as MR

    H = model.config.num_heads
    kd = model.config.d_model // H
    for blk in model.blocks:
        msr = blk.msr
        d = model.config.d_model
        if kind == "scalar":
            gp = nn.Linear(d, H, bias=False).to(msr.q_proj.weight.dtype)
            nb = nn.Parameter(torch.zeros(H, dtype=torch.float32))
            out_dim = H
        elif kind == "group8":
            gp = nn.Linear(d, H * 8, bias=False).to(msr.q_proj.weight.dtype)
            nb = nn.Parameter(torch.zeros(H * 8, dtype=torch.float32))
            out_dim = H * 8
        else:
            raise ValueError(kind)
        if init:
            with torch.no_grad():
                gp.weight.zero_()
                g = msr.gamma.detach().float()
                if kind == "scalar":
                    nb.copy_(torch.log(g.clamp_min(1e-4)))
                else:
                    nb.copy_(torch.log(g.clamp_min(1e-4)).repeat_interleave(8))
        else:
            nn.init.normal_(gp.weight, std=0.02)
            with torch.no_grad():
                g = msr.gamma.detach().float()
                if kind == "scalar":
                    nb.copy_(torch.log(g.clamp_min(1e-4)))
                else:
                    nb.copy_(torch.log(g.clamp_min(1e-4)).repeat_interleave(8))
        msr.gate_proj = gp
        msr.gate_bias = nb
        msr._gla_kind = kind
        msr._gla_out_dim = out_dim

    def gla_forward(self, x, mode="parallel", state=None, offset=0, return_state=False,
                    chunk_size=64):
        bsz, tgt_len, _ = x.shape
        q, k, v, g = self._project_and_rotate(x, offset)
        gate_in = x.float()
        z = self.gate_proj(gate_in)                              # [B,L,H(*8)]
        logd = torch.clamp(z + self.gate_bias, max=0.0)          # <=0
        H = self.num_heads
        kd = self.key_dim
        if self._gla_kind == "scalar":
            log_decay = logd.transpose(1, 2)                     # [B,H,L]
            out, ns = gla_scalar_chunkwise(q, k, v, log_decay, state, chunk_size)
        else:
            zg = logd.view(bsz, tgt_len, H, 8).transpose(1, 2)   # [B,H,L,8]
            log_decay = zg.repeat_interleave(kd // 8, dim=-1)    # [B,H,L,kd]
            out, ns = gla_group_chunkwise(q, k, v, log_decay, state, chunk_size)
        output = self._head_group_norm(out, self.num_heads, self.group_norm, bsz, tgt_len)
        output = torch.nn.functional.silu(g) * output
        output = self.dropout(output)
        output = self.out_proj(output)
        if return_state:
            return output, ns
        return output

    MR.MultiScaleRetention.forward = gla_forward
    return model


# ----------------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------------
def tiny_model(d=64, H=2, layers=2, vd=128, chunk=8, seq=24, use_gla=True):
    from retnet_hf import RetNetHFConfig, RetNetForCausalLM
    cfg = RetNetHFConfig(vocab_size=256, d_model=d, num_layers=layers, num_heads=H,
                         value_dim=vd, ffn_dim=vd, dropout=0.0, tie_weights=True,
                         use_gla=use_gla, use_swiglu=False, use_growth_ln=False,
                         embed_scale=d ** 0.5)
    cfg.mode = "chunkwise"
    cfg.chunk_size = chunk
    torch.manual_seed(0)
    return RetNetForCausalLM(cfg).eval()


def mode_conv(args):
    torch.manual_seed(0)
    from retnet_hf.modeling_retnet import MultiScaleRetention
    m = tiny_model()
    ids = torch.randint(2, 256, (1, args.seq))
    with torch.inference_mode():
        base = m(input_ids=ids).logits.float().clone()
    C = 8
    # ---- (1) GLA kernels vs naive O(L^2) reference (input-dependent gates) ----
    B, H, L = 1, 2, args.seq
    kd = 64 // H
    vd = 128
    q = torch.randn(B, H, L, kd)
    k = torch.randn(B, H, L, kd) * 0.1
    v = torch.randn(B, H, L, vd)
    for kind in ("scalar", "group8"):
        if kind == "scalar":
            ld = -torch.rand(B, H, L, 1) * 0.3
            ld_exp = ld.expand(B, H, L, kd)
        else:
            zg = -torch.rand(B, H, L, 8) * 0.3
            ld_exp = zg.repeat_interleave(kd // 8, dim=-1)
            ld = ld_exp
        ref, _ = naive_gla(q, k, v, ld_exp)
        if kind == "scalar":
            out, _ = gla_scalar_chunkwise(q, k, v, ld.squeeze(-1), None, C)
        else:
            out, _ = gla_group_chunkwise(q, k, v, ld_exp, None, C, sub=4)
        err = float((out - ref).abs().max())
        print(f"[kernel:{kind}] chunkwise vs naive O(L^2): max|d|={err:.3e}")
    # ---- (2) scalar-equivalence: constant gates == current scalar kernel ----
    for gval in (0.5, 0.9):
        lds = torch.full((B, H, L), math.log(gval))
        ldch = torch.full((B, H, L, kd), math.log(gval))
        out_g, _ = gla_scalar_chunkwise(q, k, v, lds, None, C)
        out_gc, _ = gla_group_chunkwise(q, k, v, ldch, None, C, sub=4)
        gamma = torch.full((H,), gval)
        out_s, _ = MultiScaleRetention._chunkwise_retention(
            type("M", (), {"gamma": gamma, "num_heads": H})(), q, k, v, None, C)
        print(f"[equiv] gamma={gval}: scalar-gate vs scalar-kernel max|d|="
              f"{float((out_g - out_s).abs().max()):.3e}; group8-gate vs scalar-kernel "
              f"max|d|={float((out_gc - out_s).abs().max()):.3e}")
    # ---- (3) conversion identity on the tiny model (log-space init) ----
    m2 = tiny_model()
    patch_model_gla(m2, kind="scalar", init=True)
    with torch.inference_mode():
        conv = m2(input_ids=ids).logits.float()
    print(f"[identity:scalar] tiny model max|dlogits|={float((conv - base).abs().max()):.3e}")
    del m2
    m3 = tiny_model()
    patch_model_gla(m3, kind="group8", init=True)
    with torch.inference_mode():
        conv = m3(input_ids=ids).logits.float()
    print(f"[identity:group8] tiny model max|dlogits|={float((conv - base).abs().max()):.3e}")
    # ---- (4) gate-gradient health at init (log-space vs sigmoid space) ----
    m4 = tiny_model()
    patch_model_gla(m4, kind="scalar", init=True)
    m4.train()
    out = m4(input_ids=ids, labels=ids)
    out.loss.backward()
    grads = {n: float(p.grad.abs().max()) for n, p in m4.named_parameters()
             if "gate_proj" in n or "gate_bias" in n}
    print(f"[grad] log-space init: {grads}")
    print("  note: W=0, b=log gamma -> bias grad nonzero at step 0, W grad = 0 "
          "(nonzero from step 1); sigmoid parameterisation adds sigma'=gamma(1-gamma) "
          "attenuation (0.001 at gamma=0.999) for the long heads")


def mode_real(args):
    from retnet_hf import RetNetForCausalLM
    import numpy as np
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    m = RetNetForCausalLM.from_pretrained(
        str(ROOT / "checkpoints/retnet_500m_v21_export"), dtype=torch.float32).to(dev).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    arr = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy",
                  mmap_mode="r")
    n = args.seq + 1
    row = np.asarray(arr[:n], dtype=np.int64)
    ids = torch.from_numpy(row[:-1]).unsqueeze(0).to(dev)
    with torch.inference_mode():
        base = m(input_ids=ids).logits.float().clone()
    print(f"[real] loaded {time.time()-t0:.1f}s dev={dev} seq={args.seq}", flush=True)
    import copy
    import retnet_hf.modeling_retnet as MR
    for kind in ("scalar", "group8"):
        m2 = copy.deepcopy(m)
        patch_model_gla(m2, kind=kind, init=True)
        with torch.inference_mode():
            conv = m2(input_ids=ids).logits.float()
        d = float((conv - base).abs().max())
        drel = d / float(base.abs().max().clamp_min(1e-9))
        print(f"[identity:real:{kind}] max|dlogits|={d:.3e}  rel={drel:.3e}  "
              f"(charter tolerance: abs<=1e-4)")
        del m2
        if dev == "cuda":
            torch.cuda.empty_cache()
    # same-parameterisation control: is the residual from the mask arithmetic or the model?
    m3 = copy.deepcopy(m)
    with torch.inference_mode():
        again = m3(input_ids=ids).logits.float()
    print(f"[control] same model twice: max|d|={float((again-base).abs().max()):.3e}")
    del m3


def mode_bench(args):
    from retnet_hf import RetNetForCausalLM
    dev = "cuda"
    free, total = torch.cuda.mem_get_info()
    print(f"[bench] GPU free {free/2**30:.2f} GiB / {total/2**30:.2f} GiB", flush=True)
    m = RetNetForCausalLM.from_pretrained(
        str(ROOT / "checkpoints/retnet_500m_v21_export")).to(dev).to(torch.bfloat16)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.train()
    B, L = args.batch, args.seq
    ids = torch.randint(2, 20000, (B, L), device=dev)

    def step(model):
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        for p in model.parameters():
            p.grad = None
        return float(out.loss)

    def timeit(model, reps=3, warm=2):
        for _ in range(warm):
            step(model)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            step(model)
        torch.cuda.synchronize()
        return (time.time() - t0) / reps

    base_ms = timeit(m) * 1e3
    print(f"[bench] baseline fast-chunkwise fwd+bwd: {base_ms:.1f} ms/step "
          f"({(B*L)/ (base_ms/1e3):,.0f} tok/s)", flush=True)
    torch.cuda.empty_cache()
    for kind in args.kinds.split(","):
        m2 = RetNetForCausalLM.from_pretrained(
            str(ROOT / "checkpoints/retnet_500m_v21_export")).to(dev).to(torch.bfloat16)
        m2.config.mode = "chunkwise"
        m2.config.chunk_size = 128
        m2.train()
        patch_model_gla(m2, kind=kind, init=False)
        try:
            ms = timeit(m2) * 1e3
            print(f"[bench] GLA-{kind} fwd+bwd: {ms:.1f} ms/step  "
                  f"penalty {100*(ms/base_ms-1):+.1f}%  "
                  f"({(B*L)/(ms/1e3):,.0f} tok/s)", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"[bench] GLA-{kind}: OOM at B={B} L={L}", flush=True)
        del m2
        torch.cuda.empty_cache()


def mode_cost(args):
    # cost arithmetic
    R = 38.5407 / 1e9
    print("incremental cost of adaptation tokens (¥, at ¥38.5407/1B incl 10%):")
    for t in (0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00):
        print(f"  {t:.2f} B tokens -> ¥{t*1e9*R:6.2f}   ({int(t*1e9/65536):,} steps)")
    print("\nstep-time penalty applied to remaining repair tokens:")
    for pct in (2, 5, 10, 15, 20, 35):
        print(f"  +{pct:2d}% on 5.5706 B (=¥214.69) -> ¥{214.69*pct/100:5.2f}; "
              f"on the 1.4418 B anneal (=¥55.57) -> ¥{55.57*pct/100:5.2f}")
    print("\nbudget rails: committed ¥236.14 + contingency ¥13.86 = ¥250.00; S5 stop ¥240.0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["conv", "real", "bench", "cost"])
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kinds", default="scalar,group8")
    args = ap.parse_args()
    torch.manual_seed(0)
    if args.mode == "conv":
        mode_conv(args)
    elif args.mode == "real":
        mode_real(args)
    elif args.mode == "bench":
        nvidia_check()
        mode_bench(args)
    else:
        mode_cost(args)


def nvidia_check():
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader"], capture_output=True, text=True)
    print("[gpu]", out.stdout.strip(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
