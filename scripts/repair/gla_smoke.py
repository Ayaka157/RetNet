"""Exact-config GLA smoke timing (100 steps, 3070): baseline / G=1 all / G=1 last-4.

Matches the repair plan's config as closely as an 8 GB card allows: bf16, seq 2048, chunk 128,
batch 1 (the plan uses 16/card; batch-1 is the memory limit here and gives an upper bound on the
kernel share), bnb AdamW8bit with parameter groups (gates fp32, lr 5e-4, wd=0; core wd=0.1),
fast chunkwise baseline, gates registered as `msr.gate` submodules (so they are in model.parameters(),
state_dict, DDP and save_pretrained), gates/log-decay/cumsum/mask in fp32.

    python scripts/repair/gla_smoke.py            # writes logs/repair_v21/run/gla_time.json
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

from retnet_hf import RetNetForCausalLM  # noqa: E402
from scripts.repair.gla_bench import load, patch_gla  # noqa: E402


def optimizer_for(model, gate_lr=5e-4, core_lr=1e-4):
    gate_ids = {id(p) for n, p in model.named_parameters() if ".gate." in n}
    core = [p for p in model.parameters() if id(p) not in gate_ids]
    gates = [p for p in model.parameters() if id(p) in gate_ids]
    groups = [{"params": core, "lr": core_lr, "weight_decay": 0.1}]
    if gates:
        groups.append({"params": gates, "lr": gate_lr, "weight_decay": 0.0})
    try:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups), "AdamW8bit"
    except Exception:
        return torch.optim.AdamW(groups), "AdamW"


def run_arm(name, cfg, steps=100, warmup=3, batch=1, seq=2048):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = load(device=dev, dtype=torch.bfloat16).train()
    if cfg:
        idx = patch_gla(model, device=dev, dtype=torch.bfloat16, **cfg)
    else:
        idx = []
    n_gate = sum(p.numel() for n, p in model.named_parameters() if ".gate." in n)
    n_sd_gate = sum(1 for k in model.state_dict() if ".gate." in k)
    ids = torch.randint(1, 20000, (batch, seq), device=dev)
    labels = ids.clone()
    opt, opt_name = optimizer_for(model)
    for _ in range(warmup):
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ts = []
    loss = float("nan")
    for _ in range(steps):
        t0 = time.perf_counter()
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t1 = time.perf_counter()
        ts.append(t1 - t0)
        loss = float(out.loss.detach())
    med = statistics.median(ts)
    rec = {"arm": name, "gla_layers": idx, "gate_params": n_gate,
           "gate_state_dict_keys": n_sd_gate, "steps": steps, "median_s": med,
           "mean_s": statistics.mean(ts), "min_s": min(ts), "tok_s": batch * seq / med,
           "opt": opt_name, "loss_last": loss, "batch": batch, "seq": seq,
           "dtype": "bfloat16", "chunk": 128}
    print(f"[smoke] {name:14s} {med*1000:7.1f} ms/step ({statistics.mean(ts)*1000:7.1f} mean)  "
          f"{batch*seq/med:7.0f} tok/s  gates={n_gate:,} sd_keys={n_sd_gate}  "
          f"loss={loss:.4f}  opt={opt_name}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return rec


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    out = {"config": {"seq": 2048, "batch": 1, "dtype": "bfloat16", "chunk": 128,
                      "steps": 100, "warmup": 3, "device": torch.cuda.get_device_name(0)},
           "arms": {}}
    base = run_arm("baseline", None)
    out["arms"]["baseline"] = base
    for name, cfg in (("gla_g1_all", dict(layers="all", groups=1)),
                      ("gla_g1_last4", dict(layers=4, groups=1))):
        rec = run_arm(name, cfg)
        rec["penalty_vs_baseline"] = rec["median_s"] / base["median_s"] - 1.0
        out["arms"][name] = rec
    p = Path(ROOT / "logs/repair_v21/run/gla_time.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[out]", p)
    print(f"[penalty] all={out['arms']['gla_g1_all']['penalty_vs_baseline']*100:+.1f}%  "
          f"last4={out['arms']['gla_g1_last4']['penalty_vs_baseline']*100:+.1f}%")


if __name__ == "__main__":
    main()
