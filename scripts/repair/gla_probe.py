"""Diagnostic probes for the GLA-S plan (3070): per-layer kernel, bf16 conversion delta, SGD step smoke.

Why: the first exact-config smoke (gla_smoke.py, bnb AdamW8bit) reported +577 % for GLA-S all layers,
while Reviewer A/B measured +14.7 % end-to-end. This script separates the three causes:
  1. per-layer kernel cost of OUR kernel vs the scalar kernel (fwd+bwd, real shapes);
  2. bf16 conversion loss delta on real tokens (the "no step-0 cost" claim must be measured in bf16);
  3. end-to-end step time with plain SGD (no optimizer state -> no 8 GB memory pressure paging).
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
from safetensors import safe_open  # noqa: E402

from retnet_hf import RetNetForCausalLM, retention_fast  # noqa: E402
from scripts.repair.gla_bench import load, patch_gla  # noqa: E402
from scripts.repair.gla_kernel import gla_chunkwise  # noqa: E402


def per_layer(dev, iters=8):
    B, H, L, kd, vd, C = 1, 22, 2048, 64, 128, 128
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32, device=dev))
    logdec = torch.log(gamma).view(1, 1, H, 1).expand(B, L, H, 1).contiguous()

    def bench(fn):
        for _ in range(3):
            q = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, L, vd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            fn(q, k, v)[0].float().sum().backward()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            q = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, L, kd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, L, vd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            t0 = time.perf_counter()
            fn(q, k, v)[0].float().sum().backward()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts) * 1000

    out = {"scalar_ms": bench(lambda q, k, v: retention_fast.chunkwise_batched(q, k, v, gamma, None, C)),
           "gla_g1_ms": bench(lambda q, k, v: gla_chunkwise(q, k, v, logdec, None, C))}
    out["gla_penalty"] = out["gla_g1_ms"] / out["scalar_ms"] - 1.0
    return out


def bf16_delta(dev, seq=512, nwin=8):
    """Criterion-style loss on real CFE val windows before/after function-preserving conversion."""
    import numpy as np
    arr = np.load(ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
    width = seq + 1
    n = int(arr.shape[0]) // width
    rows = [np.asarray(arr[i * width:(i + 1) * width], dtype=np.int64) for i in range(min(nwin, n))]
    x = torch.from_numpy(np.stack(rows)[:, :-1]).to(dev)
    y = torch.from_numpy(np.stack(rows)[:, 1:]).to(dev)
    m = load(device=dev, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        base = float(m(input_ids=x, labels=y).loss)
    patch_gla(m, layers="all", groups=1, device=dev)
    with torch.inference_mode():
        conv = float(m(input_ids=x, labels=y).loss)
    return {"seq": seq, "windows": len(rows), "loss_before": base, "loss_after": conv,
            "abs_delta": abs(conv - base), "rel_delta": abs(conv - base) / abs(base)}


def sgd_smoke(dev, steps=20, warmup=2, seq=2048):
    res = {}
    base = None
    for name, cfg in (("baseline", None), ("gla_g1_all", dict(layers="all", groups=1)),
                      ("gla_g1_last4", dict(layers=4, groups=1))):
        torch.manual_seed(0)
        m = load(device=dev, dtype=torch.bfloat16).train()
        if cfg:
            patch_gla(m, device=dev, dtype=torch.bfloat16, **cfg)
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        ids = torch.randint(1, 20000, (1, seq), device=dev)
        labels = ids.clone()
        for _ in range(warmup):
            out = m(input_ids=ids, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(steps):
            t0 = time.perf_counter()
            out = m(input_ids=ids, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        med = statistics.median(ts)
        rec = {"median_s": med, "tok_s": seq / med, "loss": float(out.loss.detach()),
               "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        if base is None:
            base = med
        else:
            rec["penalty_vs_baseline"] = med / base - 1.0
        res[name] = rec
        print(f"[sgd] {name:14s} {med*1000:7.1f} ms  peak={rec['peak_gb']:.2f} GB  "
              f"pen={rec.get('penalty_vs_baseline', 0)*100:+.1f}%", flush=True)
        del m, opt
        torch.cuda.empty_cache()
    return res


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    dev = torch.device("cuda")
    out = {"device": torch.cuda.get_device_name(0), "seq": 2048, "batch": 1}
    out["per_layer"] = per_layer(dev)
    print("[layer]", out["per_layer"], flush=True)
    out["bf16_conversion_delta"] = bf16_delta(dev)
    print("[bf16 delta]", out["bf16_conversion_delta"], flush=True)
    out["sgd_smoke"] = sgd_smoke(dev)
    p = ROOT / "logs/repair_v21/run/gla_probe.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", p)


if __name__ == "__main__":
    main()
