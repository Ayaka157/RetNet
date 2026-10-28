"""Reviewer A coding audit — GLA-S on the real 504 M checkpoint via the REAL applied path:
convert -> from_pretrained(converted) -> (bf16: reload_gates_fp32) -> identity / loss / groups.

Also re-runs the fixed `gla_convert.check()` (scalar reference, true delta) on the real converted dir.
GPU used if free (fast); CPU fallback. No cloud.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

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
    from retnet_hf.modeling_retnet import RetNetForCausalLM

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[gla-real] device={dev}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="a_code_gla_real_"))
    converted = tmp / "gla"

    # ---------- 1) real conversion via the delivered script ----------
    from scripts.repair.gla_convert import convert, check as run_check
    convert(str(CKPT), str(converted), rank=8, groups=1, layers="all")
    print("[gla-real] converted", flush=True)

    # ---------- 2) fixed GC0a check: scalar reference, true delta ----------
    res = run_check(str(converted))
    check("GC0a clean real converted: pass", res["pass"], str(res))
    check("GC0a real true delta <= 1e-4 (not vacuous 0.0)",
          0.0 < res["max_dlogits_fp32"] <= 1e-4, f"{res['max_dlogits_fp32']:.3e}")

    # ---------- 3) fp32 identity on real tokens (seq 512, chunkwise) ----------
    ids = torch.from_numpy(np.asarray(np.load(VAL / "chinese_fineweb_edu_v2_val.npy",
                                              mmap_mode="r")[:SEQ], dtype=np.int64))[None, :].to(dev)
    ref = RetNetForCausalLM.from_pretrained(str(CKPT), dtype=torch.float32).to(dev).eval()
    ref.config.mode, ref.config.chunk_size = "chunkwise", 128
    with torch.inference_mode():
        lb = ref(input_ids=ids).logits.float().cpu()
    del ref
    torch.cuda.empty_cache() if dev == "cuda" else None

    gla = RetNetForCausalLM.from_pretrained(str(converted), dtype=torch.float32).to(dev).eval()
    gla.config.mode, gla.config.chunk_size = "chunkwise", 128
    gates = [m for m in gla.modules() if type(m).__name__ == "HeadGate"]
    n_gate = sum(p.numel() for n, p in gla.named_parameters() if ".gate." in n)
    check("converted real model builds 20 gates", len(gates) == 20, str(len(gates)))
    check("converted real gate params = 229,240 fp32", n_gate == 229_240 and
          all(p.dtype == torch.float32 for n, p in gla.named_parameters() if ".gate." in n), str(n_gate))
    from safetensors import safe_open
    with safe_open(str(converted / "model.safetensors"), framework="pt") as f:
        file_keys = list(f.keys())
    check("converted real model.safetensors = 425 keys (60 gate)",
          len(file_keys) == 425 and sum(1 for k in file_keys if ".gate." in k) == 60,
          f"{len(file_keys)} keys, {sum(1 for k in file_keys if '.gate.' in k)} gate")
    bad_init = []
    for i, blk in enumerate(gla.blocks):
        g = blk.msr.gate
        want = torch.log(blk.msr.gamma.detach().float().clamp_min(1e-6))
        if float(g.w2.weight.abs().max()) != 0.0 or not torch.allclose(
                g.w2.bias.detach().float(), want, atol=1e-5, rtol=0):
            bad_init.append(i)
    check("converted real gate init b=log loaded gamma, W2=0", not bad_init, str(bad_init[:5]))
    with torch.inference_mode():
        lg = gla(input_ids=ids).logits.float().cpu()
    dmax = float((lb - lg).abs().max())
    check("fp32 real conversion identity max|dlogits| <= 1e-4", dmax <= 1e-4, f"{dmax:.3e}")
    del gla, lb, lg
    torch.cuda.empty_cache() if dev == "cuda" else None
    print("[gla-real] fp32 identity done", flush=True)

    # ---------- 4) bf16 training path: reload_gates_fp32 + criterion loss delta ----------
    from retnet_hf import gla_train_patch as gtp
    mb = RetNetForCausalLM.from_pretrained(str(converted), dtype=torch.bfloat16)
    gtp.reload_gates_fp32(mb, str(converted))
    mb = mb.to(dev).eval()
    mb.config.mode, mb.config.chunk_size = "chunkwise", 128
    check("bf16 training path: core bf16, gates fp32, count 229,240",
          next(mb.parameters()).dtype == torch.bfloat16 and
          all(p.dtype == torch.float32 for m in gtp.gates_of(mb) for p in m.parameters()) and
          gtp.assert_gates_fp32(mb) == 229_240, str(gtp.assert_gates_fp32(mb)))

    wins = []
    for f in ("chinese_fineweb_edu_v2", "wikipedia_zh"):
        a = np.load(VAL / f"{f}_val.npy", mmap_mode="r")
        arr = np.asarray(a[:SEQ + 1], dtype=np.int64)
        wins.append((torch.from_numpy(arr[:-1])[None, :].to(dev), torch.from_numpy(arr[1:])[None, :].to(dev)))

    def loss_of(m):
        m.eval()
        tot, n = 0.0, 0
        with torch.inference_mode():
            for x, y in wins:
                l = float(m(input_ids=x, labels=y).loss)
                tot += l * y.numel()
                n += y.numel()
        return tot / n

    lgla = loss_of(mb)
    del mb
    torch.cuda.empty_cache() if dev == "cuda" else None
    mref = RetNetForCausalLM.from_pretrained(str(CKPT), dtype=torch.bfloat16).to(dev)
    mref.config.mode, mref.config.chunk_size = "chunkwise", 128
    lref = loss_of(mref)
    check("bf16 criterion |dloss| <= 0.005 (2 files, seq 512)", abs(lgla - lref) <= 0.005,
          f"gla={lgla:.6f} base={lref:.6f} d={lgla - lref:+.2e}")
    del mref
    torch.cuda.empty_cache() if dev == "cuda" else None
    print("[gla-real] bf16 loss done", flush=True)

    # ---------- 5) CG1: corrupted-gate copy must FAIL the real check ----------
    bad = tmp / "gla_bad"
    bad.mkdir()
    from safetensors.torch import load_file, save_file
    for f in converted.iterdir():
        if f.name != "model.safetensors":
            bad.joinpath(f.name).write_bytes(f.read_bytes())
    sd = load_file(str(converted / "model.safetensors"))
    k0 = sorted(k for k in sd if k.endswith("w2.bias"))[0]
    sd[k0] = sd[k0].clone()
    sd[k0].view(-1)[0] += 0.3
    save_file(sd, str(bad / "model.safetensors"))
    badres = run_check(str(bad))
    check("GC0a corrupted real gate copy FAILS", not badres["pass"] and badres["max_dlogits_fp32"] > 1e-3,
          f"delta={badres['max_dlogits_fp32']:.3e}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "repair" / "gla_convert.py"),
                        "--check", str(bad)], capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    check("CLI --check corrupted real copy exits non-zero", r.returncode != 0, f"rc={r.returncode}")
    print("[gla-real] corrupted check done", flush=True)

    # ---------- 6) param groups / lr_abs / pre-spend on the real converted model ----------
    try:
        mg = RetNetForCausalLM.from_pretrained(str(converted), dtype=torch.float32)
        os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = "0", "2e-4"
        groups = gtp.build_param_groups(mg, 0.1)
        roles = {g.get("gla_role"): g for g in groups}
        check("groups: core_decay(wd .1)/core_no_decay(wd 0)/gate(wd 0)",
              len(groups) == 3 and roles["core_decay"]["weight_decay"] == 0.1 and
              roles["core_no_decay"]["weight_decay"] == 0.0 and roles["gate"]["weight_decay"] == 0.0,
              str([(g.get("gla_role"), g["weight_decay"]) for g in groups]))
        check("gate absolute lr_abs=2e-4, core lr_abs=0",
              abs(roles["gate"]["lr_abs"] - 2e-4) < 1e-15 and
              abs(roles["core_decay"]["lr_abs"]) < 1e-15 and abs(roles["core_no_decay"]["lr_abs"]) < 1e-15)
        opt = torch.optim.SGD(groups, lr=0.0)
        eff = gtp.apply_lr_abs(opt, 5e-6)
        check("apply_lr_abs: cores 0, gate 2e-4 despite plan LR 5e-6",
              eff == [0.0, 0.0, 2e-4], str(eff))
        rep = gtp.pre_spend_lr_check(opt, 5e-6, 0.0, 2e-4, gates_only=True)
        check("pre_spend_lr_check passes (core list [0,0], gate 2e-4)",
              rep["gate_lr"] == 2e-4 and all(x == 0.0 for x in rep["core_lr"]), str(rep))
        groups2 = gtp.build_param_groups(mg, 0.1, core_lr=5e-6)
        opt2 = torch.optim.SGD(groups2, lr=0.0)
        try:
            gtp.pre_spend_lr_check(opt2, 5e-6, 0.0, 2e-4, gates_only=True)
            check("pre_spend rejects core!=0 in R1", False, "did not raise")
        except AssertionError:
            check("pre_spend rejects core!=0 in R1", True)
        del mg, opt, opt2
        os.environ.pop("GLA_CORE_LR", None)
        os.environ.pop("GLA_GATE_LR", None)
    except BaseException as exc:  # noqa: BLE001
        check("param-groups integration", False, repr(exc)[:300])

    # ---------- 7) plan.py._set_lr honours lr_abs ----------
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

    print("GLA_REAL_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS, "device": dev}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
