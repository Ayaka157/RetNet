"""Reviewer A coding audit — GLA-S applied code on the real 504 M model (GPU if free, else CPU).

Checks the applied P8 code on the real checkpoint:
  * config fields exist; gla_rank=8 builds 20 gates, 229,240 fp32 params, 425 state_dict keys;
  * gate init exact (W2=0, b=log gamma) per layer;
  * mode="chunkwise" (the GLA training path) at init is function-preserving vs gla_rank=0:
    fp32 max|dlogits| <= 1e-4 on real tokens (seq 512); bf16 criterion loss |delta| <= 0.005 nat
    (2 windows x 2 files, seq 512; CPU at 2048 would be needlessly slow);
  * gla_train_patch: build_param_groups (gate wd=0, absolute lr_abs), apply_lr_abs, pre_spend_lr_check,
    pin_gates_fp32 after a bf16 core cast;
  * plan.py._set_lr honours lr_abs (functional, tiny groups).
"""
from __future__ import annotations

import json
import os
import sys

os.environ["RETNET_FAST_CHUNKWISE"] = "1"

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
CKPT = ROOT / "checkpoints" / "retnet_500m_v21_export"
VAL = ROOT / "data_cache" / "pretrain_v2"
SEQ = 512
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(("[PASS] " if cond else "[FAIL] ") + name + (f"  {detail}" if detail and not cond else ""), flush=True)
    if not cond:
        FAILS.append(name + (f": {detail}" if detail else ""))
    return cond


def main() -> int:
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[gla-audit] device={dev}", flush=True)
    raw_cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    check("RetNetHFConfig exposes gla_rank/gla_groups/gla_layers",
          all(k in RetNetHFConfig().to_dict() for k in ("gla_rank", "gla_groups", "gla_layers")),
          str([k for k in RetNetHFConfig().to_dict() if "gla" in k]))
    sd = load_file(str(CKPT / "model.safetensors"))

    def build(rank: int):
        cfg = RetNetHFConfig(**raw_cfg)
        cfg.gla_rank, cfg.gla_groups, cfg.gla_layers = rank, 1, "all"
        cfg.mode, cfg.chunk_size = "chunkwise", 128
        m = RetNetForCausalLM(cfg)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        return m.to(dev), [k for k in missing if ".gate." not in k], [k for k in unexpected if ".gate." not in k]

    ids = torch.from_numpy(np.asarray(np.load(VAL / "chinese_fineweb_edu_v2_val.npy",
                                              mmap_mode="r")[:SEQ], dtype=np.int64))[None, :]

    m0, miss0, unexp0 = build(0)
    check("gla_rank=0 loads all base weights", not miss0 and not unexp0, f"{miss0[:3]} {unexp0[:3]}")
    m0.eval()
    with torch.inference_mode():
        base = m0(input_ids=ids.to(dev)).logits.float().cpu()
    del m0
    torch.cuda.empty_cache() if dev == "cuda" else None
    print("[gla-audit] baseline logits done", flush=True)

    m8, miss8, unexp8 = build(8)
    n_gate = sum(p.numel() for n, p in m8.named_parameters() if ".gate." in n)
    gates = [m for m in m8.modules() if type(m).__name__ == "HeadGate"]
    check("gla_rank=8 builds 20 gates", len(gates) == 20, str(len(gates)))
    check("gate params = 229,240", n_gate == 229_240, str(n_gate))
    check("gate params all fp32", all(p.dtype == torch.float32 for n, p in m8.named_parameters()
                                      if ".gate." in n))
    check("state_dict: 60 gate keys, 425 total",
          sum(1 for k in m8.state_dict() if ".gate." in k) == 60 and len(m8.state_dict()) == 425,
          f"{sum(1 for k in m8.state_dict() if '.gate.' in k)} / {len(m8.state_dict())}")
    bad_init = []
    for i, blk in enumerate(m8.blocks):
        g = blk.msr.gate
        want = torch.log(blk.msr.gamma.detach().float().clamp_min(1e-6))
        if float(g.w2.weight.abs().max()) != 0.0 or not torch.allclose(g.w2.bias.detach().float(), want,
                                                                      atol=1e-6, rtol=0):
            bad_init.append(i)
    check("gate init W2=0, b=log gamma exactly", not bad_init, str(bad_init[:5]))
    m8.eval()
    with torch.inference_mode():
        conv = m8(input_ids=ids.to(dev)).logits.float().cpu()
    dmax = float((base - conv).abs().max())
    check("fp32 chunkwise init identity max|dlogits| <= 1e-4 (seq 512)", dmax <= 1e-4, f"{dmax:.3e}")
    del m8, base, conv
    torch.cuda.empty_cache() if dev == "cuda" else None
    print("[gla-audit] identity done", flush=True)

    # ---------- bf16 criterion loss delta (GLA training path) ----------
    def cast_core_bf16(m):
        for name, p in m.named_parameters():
            if ".gate." not in name:
                p.data = p.data.to(torch.bfloat16)
        return m

    wins = []
    for f in ("chinese_fineweb_edu_v2", "wikipedia_zh"):
        a = np.load(VAL / f"{f}_val.npy", mmap_mode="r")
        arr = np.asarray(a[:SEQ + 1], dtype=np.int64)
        wins.append((torch.from_numpy(arr[:-1])[None, :].to(dev),
                     torch.from_numpy(arr[1:])[None, :].to(dev)))

    def loss_of(m):
        m.eval()
        tot, n = 0.0, 0
        with torch.inference_mode():
            for x, y in wins:
                l = float(m(input_ids=x, labels=y).loss)
                tot += l * y.numel()
                n += y.numel()
        return tot / n

    m8b = cast_core_bf16(build(8)[0])
    lb = loss_of(m8b)
    del m8b
    torch.cuda.empty_cache() if dev == "cuda" else None
    m0b = RetNetForCausalLM.from_pretrained(str(CKPT), dtype=torch.bfloat16).to(dev)
    m0b.config.mode, m0b.config.chunk_size = "chunkwise", 128
    lg = loss_of(m0b)
    check("bf16 chunkwise criterion |dloss| <= 0.005 (2 files x seq512)", abs(lg - lb) <= 0.005,
          f"gla={lb:.6f} base={lg:.6f} d={lb - lg:+.2e}")
    print("[gla-audit] bf16 loss done", flush=True)
    del m0b
    torch.cuda.empty_cache() if dev == "cuda" else None

    # ---------- gla_train_patch: groups / lr_abs / pre-spend / pin ----------
    try:
        from retnet_hf import gla_train_patch as gtp
        mg, _, _ = build(8)
        os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = "0", "2e-4"
        groups = gtp.build_param_groups(mg, 0.1)
        gate_ids = {id(p) for n, p in mg.named_parameters() if ".gate." in n}
        gate_g = [g for g in groups if id(g["params"][0]) in gate_ids]
        core_g = [g for g in groups if id(g["params"][0]) not in gate_ids]
        check("two groups: core + gate", len(groups) == 2 and len(gate_g) == 1 and len(core_g) == 1)
        check("gate group wd=0, lr_abs=2e-4",
              gate_g[0]["weight_decay"] == 0.0 and abs(gate_g[0]["lr_abs"] - 2e-4) < 1e-15,
              str(gate_g[0].get("lr_abs")))
        check("core group lr_abs=0 (R1) and wd=0.1",
              abs(core_g[0]["lr_abs"] - 0.0) < 1e-15 and abs(core_g[0]["weight_decay"] - 0.1) < 1e-15,
              str(core_g[0].get("lr_abs")))
        opt = torch.optim.SGD(groups, lr=0.0)
        eff = gtp.apply_lr_abs(opt, 5e-6)
        check("apply_lr_abs: gate 2e-4, core 0 despite plan LR 5e-6", eff == [0.0, 2e-4], str(eff))
        rep = gtp.pre_spend_lr_check(opt, 5e-6, 0.0, 2e-4, gates_only=True)
        check("pre_spend_lr_check passes with env LRs", rep["gate_lr"] == 2e-4 and rep["core_lr"] == 0.0, str(rep))
        os.environ["GLA_CORE_LR"] = "5e-6"
        try:
            gtp.pre_spend_lr_check(opt, 5e-6, 0.0, 2e-4, gates_only=True)
            check("pre_spend_lr_check rejects wrong env", False, "did not raise")
        except AssertionError:
            check("pre_spend_lr_check rejects wrong env", True)
        finally:
            os.environ.pop("GLA_CORE_LR", None)
            os.environ.pop("GLA_GATE_LR", None)
        del mg
        torch.cuda.empty_cache() if dev == "cuda" else None
        mb = RetNetForCausalLM(RetNetHFConfig(**raw_cfg)).to(torch.bfloat16)
        n = gtp.pin_gates_fp32(mb)
        check("pin_gates_fp32: gates fp32, core bf16, count 229,240",
              all(p.dtype == torch.float32 for p in mb.blocks[0].msr.gate.parameters()) and
              next(mb.parameters()).dtype == torch.bfloat16 and n == 229_240, str(n))
        del mb
    except BaseException as exc:  # noqa: BLE001
        check("gla_train_patch integration", False, repr(exc)[:300])

    # ---------- plan.py._set_lr honours lr_abs ----------
    try:
        from retnet_hf import plan as plan_mod
        from types import SimpleNamespace
        plan = plan_mod.parse_plan({"seq_len": 128, "min_free_gb": 0,
                                    "stages": [{"name": "s", "data_dir": "data_cache/repair_main",
                                                "steps": 100, "mode": "flat"}],
                                    "lr": {"peak": 1e-4, "min": 1e-5, "warmup": 10},
                                    "save_steps": 50, "eval_steps": 50})
        cb = plan_mod.make_plan_callback(None, verbose=False)
        cb.plan = plan
        g = [torch.nn.Parameter(torch.zeros(2))]
        c = [torch.nn.Parameter(torch.zeros(2))]
        p = [torch.nn.Parameter(torch.zeros(2))]
        opt = torch.optim.SGD([{"params": c, "lr": 0.0, "lr_abs": 0.0, "weight_decay": 0.1},
                               {"params": g, "lr": 0.0, "lr_abs": 2e-4, "weight_decay": 0.0},
                               {"params": p, "lr": 0.0}], lr=0.0)
        trainer = SimpleNamespace(optimizer=opt)
        cb.bind(trainer)
        cb._set_lr(trainer, SimpleNamespace(global_step=0))
        lrs = [round(x["lr"], 12) for x in opt.param_groups]
        check("plan._set_lr: core 0, gate 2e-4, plain plan LR",
              lrs[0] == 0.0 and lrs[1] == 2e-4 and abs(lrs[2] - plan.lr_at(0)) < 1e-15, str(lrs))
    except BaseException as exc:  # noqa: BLE001
        check("plan._set_lr functional", False, repr(exc)[:300])

    print("GLA_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS, "device": dev}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
