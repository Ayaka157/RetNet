"""Measured GLA prototype: identity, equivalence, and light 3070 step timing.

Commands
    python scripts/repair/gla_bench.py identity   # CPU fp32: converted (all layers, G=1) vs original logits
    python scripts/repair/gla_bench.py equiv      # constant-gate GLA equals scalar fast kernel (G=1 and G=8)
    python scripts/repair/gla_bench.py time       # 3070, bf16, seq 2048 batch 1: 5 steps after 2 warm-ups
    python scripts/repair/gla_bench.py layer      # per-layer kernel microbenchmark (G=1 / G=8 / scalar)

Timing notes (Lead r1 review): gates/log-decay/cumsum/mask are fp32; only the mask product and the
output are cast to bf16. The gate is registered as `msr.gate` (a real submodule) so it appears in
`model.parameters()`, DDP and `state_dict()`; the optimizer gives it a separate parameter group with
wd=0. Timing uses AdamW-8bit when available (falls back to SGD) and batch 1 because the 3070 has 8 GB;
the real training uses batch 16/GPU, so the kernel share of step time is smaller there — the plan
reports the measured batch-1 penalty as an upper bound and states the extrapolation.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from retnet_hf import RetNetForCausalLM  # noqa: E402
from retnet_hf import retention_fast  # noqa: E402
from scripts.repair.gla_kernel import HeadGate, gla_chunkwise  # noqa: E402

CKPT = "checkpoints/retnet_500m_v21_export"


def load(model_dir: str = CKPT, device="cpu", dtype=torch.float32):
    m = RetNetForCausalLM.from_pretrained(str(ROOT / model_dir), dtype=dtype).to(device)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def make_gla_forward(msr, gate):
    orig_forward = msr.forward

    def forward(x, mode="parallel", state=None, offset=0, return_state=False, chunk_size=64):
        if mode != "chunkwise":
            # declared scope: the prototype measures the training/eval path; §P8 of the plan patches
            # the recurrent/parallel paths. Until then decode falls back to scalar γ explicitly.
            return orig_forward(x, mode=mode, state=state, offset=offset,
                                return_state=return_state, chunk_size=chunk_size)
        bsz, tgt_len, _ = x.shape
        q, k, v, gproj = msr._project_and_rotate(x, offset)
        logdecay = gate(x)                                   # fp32 [B,L,H,G]
        out, new_state = gla_chunkwise(q, k, v, logdecay, state, chunk_size)
        out = msr._head_group_norm(out, msr.num_heads, msr.group_norm, bsz, tgt_len)
        out = F.silu(gproj) * out
        out = msr.dropout(out)
        out = msr.out_proj(out)
        return (out, new_state) if return_state else out

    return forward


def patch_gla(model, layers="all", rank=8, groups=1, device="cpu", dtype=torch.float32):
    """Register a HeadGate per selected layer as `msr.gate` and route chunkwise through GLA."""
    n = len(model.blocks)
    idx = list(range(n)) if layers == "all" else list(range(n - int(layers), n))
    for i in idx:
        msr = model.blocks[i].msr
        gate = HeadGate(msr.d_model, msr.num_heads, rank=rank, groups=groups,
                        gamma=msr.gamma.detach()).to(device=device)
        msr.add_module("gate", gate)                 # registered: params/state_dict/DDP see it
        msr.forward = make_gla_forward(msr, gate)
    model.config.gla_layers = idx
    model.config.gla_rank = rank
    model.config.gla_groups = groups
    return idx


def gla_param_groups(model, gate_lr=5e-4, core_lr=1e-4):
    gate_ids = set()
    for blk in model.blocks:
        g = getattr(blk.msr, "gate", None)
        if g is not None:
            gate_ids |= {id(p) for p in g.parameters()}
    core = [p for p in model.parameters() if id(p) not in gate_ids]
    gates = [p for p in model.parameters() if id(p) in gate_ids]
    groups = [{"params": core, "lr": core_lr, "weight_decay": 0.1}]
    if gates:
        groups.append({"params": gates, "lr": gate_lr, "weight_decay": 0.0})   # gates: wd=0
    return groups


def _optimizer(model, gate_lr=5e-4, core_lr=1e-4):
    groups = gla_param_groups(model, gate_lr, core_lr)
    try:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups), "AdamW8bit"
    except Exception:
        return torch.optim.AdamW(groups), "AdamW"


def _timed_step(model, opt, ids, labels):
    out = model(input_ids=ids, labels=labels)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(out.loss.detach())


def _time_arm(model, steps=5, warmup=2, seq=2048, batch=1):
    dev = next(model.parameters()).device
    ids = torch.randint(1, 20000, (batch, seq), device=dev)
    labels = ids.clone()
    opt, opt_name = _optimizer(model)
    for _ in range(warmup):
        _timed_step(model, opt, ids, labels)
    torch.cuda.synchronize()
    ts, loss = [], 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        loss = _timed_step(model, opt, ids, labels)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), opt_name, loss


def cmd_identity():
    torch.manual_seed(0)
    ids = torch.randint(1, 20000, (1, 256))
    m = load(device="cpu", dtype=torch.float32).eval()
    with torch.inference_mode():
        base = m(input_ids=ids, labels=ids).logits.clone()
    idx = patch_gla(m, layers="all", groups=1)
    n = sum(g.extra_params() for blk in m.blocks for g in ([getattr(blk.msr, "gate", None)]
                                                          if getattr(blk.msr, "gate", None) else []))
    with torch.inference_mode():
        conv = m(input_ids=ids, labels=ids).logits
    d = float((base - conv).abs().max())
    res = {"test": "identity", "layers": len(idx), "groups": 1, "gate_params": n,
           "max_dlogits": d, "pass": d <= 1e-4, "device": "cpu", "dtype": "float32"}
    print(f"[identity] layers={len(idx)} gate_params={n:,}  max|Δlogits|={d:.3e}  pass={res['pass']}")
    return res


def cmd_equiv():
    """Constant gates must reproduce the scalar fast kernel (G=1 and grouped G=8)."""
    torch.manual_seed(0)
    B, H, L, kd, vd, C = 1, 22, 1024, 64, 128, 128
    q = torch.randn(B, H, L, kd, dtype=torch.float32)
    k = torch.randn(B, H, L, kd, dtype=torch.float32)
    v = torch.randn(B, H, L, vd, dtype=torch.float32)
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32))
    base, _ = retention_fast.chunkwise_batched(q, k, v, gamma, None, C)
    out = {"test": "equiv", "seq": L}
    logdec = torch.log(gamma).view(1, 1, H).expand(B, L, H).contiguous()
    g1, _ = gla_chunkwise(q, k, v, logdec, None, C)
    d1 = float((base - g1).abs().max())
    out["g1"] = {"max_abs_diff": d1, "pass": d1 <= 1e-3}
    for G in (2, 4, 8):
        lg = torch.log(gamma).view(1, 1, H, 1).expand(B, L, H, G).contiguous()
        gk, _ = gla_chunkwise(q, k, v, lg, None, C)
        dg = float((base - gk).abs().max())
        out[f"g{G}"] = {"max_abs_diff": dg, "pass": dg <= 1e-3}
    scale = float(base.abs().max())
    print(f"[equiv] scale={scale:.1f}  " + "  ".join(
        f"G={k[1:]}:{v['max_abs_diff']:.2e}" for k, v in out.items() if k.startswith("g")))
    return out


def cmd_time():
    if not torch.cuda.is_available():
        raise SystemExit("time needs CUDA")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    res = {"test": "time", "seq": 2048, "batch": 1, "dtype": "bfloat16",
           "device": torch.cuda.get_device_name(0), "arms": {}}
    arms = [("baseline", None), ("gla_g1_all", dict(layers="all", groups=1)),
            ("gla_g1_last8", dict(layers=8, groups=1)),
            ("gla_g1_last4", dict(layers=4, groups=1)),
            ("gla_g8_last4", dict(layers=4, groups=8))]
    base = None
    for name, cfg in arms:
        m = load(device=dev, dtype=torch.bfloat16).train()
        if cfg:
            patch_gla(m, device=dev, dtype=torch.bfloat16, **cfg)
        med, opt_name, loss = _time_arm(m)
        tok_s = 2048 / med
        pen = None if base is None else med / base - 1.0
        if base is None:
            base = med
        res["arms"][name] = {"median_s": med, "tok_s": tok_s, "opt": opt_name,
                             "loss": loss, "penalty_vs_baseline": pen,
                             "gate_params": sum(p.numel() for n, p in m.named_parameters()
                                                if ".gate." in n)}
        print(f"[time] {name:14s} {med*1000:8.1f} ms/step  {tok_s:7.0f} tok/s  "
              f"pen={'' if pen is None else f'{pen*100:+.1f}%'}  opt={opt_name}  loss={loss:.3f}")
        del m
        torch.cuda.empty_cache()
    return res


def cmd_layer():
    """Per-layer kernel microbenchmark: scalar fast kernel vs GLA G=1 / G=8 (fwd+bwd, seq 2048)."""
    if not torch.cuda.is_available():
        raise SystemExit("layer needs CUDA")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    B, H, L, kd, vd, C = 1, 22, 2048, 64, 128, 128
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32, device=dev))
    res = {"test": "layer", "B": B, "H": H, "L": L, "per_layer_ms": {}}

    def bench(fn, n=8):
        for _ in range(3):
            q = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, L, vd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            out = fn(q, k, v)
            out[0].float().sum().backward()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            q = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, L, vd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            t0 = time.perf_counter()
            out = fn(q, k, v)
            out[0].float().sum().backward()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts) * 1000

    scalar = bench(lambda q, k, v: retention_fast.chunkwise_batched(q, k, v, gamma, None, C))
    res["per_layer_ms"]["scalar"] = scalar
    for G in (1, 8):
        lg = torch.log(gamma).view(1, 1, H, 1).expand(B, L, H, G).contiguous()
        ms = bench(lambda q, k, v: gla_chunkwise(q, k, v, lg, None, C))
        res["per_layer_ms"][f"gla_g{G}"] = ms
        res.setdefault("delta_vs_scalar", {})[f"gla_g{G}"] = ms - scalar
    print(f"[layer] scalar={scalar:.3f} ms  gla_g1={res['per_layer_ms']['gla_g1']:.3f}  "
          f"gla_g8={res['per_layer_ms']['gla_g8']:.3f}  "
          f"(deltas {res['delta_vs_scalar']})")
    return res


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    cmd = sys.argv[1] if len(sys.argv) > 1 else "identity"
    res = {"identity": cmd_identity, "equiv": cmd_equiv, "time": cmd_time,
           "layer": cmd_layer}[cmd]()
    out = ROOT / "logs" / "repair_v21_planner" / f"gla_{cmd}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("[out]", out)


if __name__ == "__main__":
    main()
