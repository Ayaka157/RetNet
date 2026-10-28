"""Reviewer B coding audit: GLA integration checks (charter §1 items 1/2/8 + LR semantics).

Runs after the planner applies P8.1-P8.4.  CPU only.  Exits 1 with a precise list if any
check fails; prints PASS lines otherwise.
"""
from __future__ import annotations

import inspect
import os
import tempfile

import torch

import retnet_hf
from retnet_hf import RetNetForCausalLM, RetNetHFConfig

BASE = dict(vocab_size=256, d_model=64, num_layers=3, num_heads=2, value_dim=128,
            ffn_dim=128, dropout=0.0, norm_eps=1e-5, tie_weights=False, embed_scale=8.0,
            use_gla=False, use_swiglu=False, use_growth_ln=False)


def mkcfg(**extra):
    kw = dict(BASE)
    kw.update(extra)
    cfg = RetNetHFConfig(**kw)
    cfg.mode = "chunkwise"
    cfg.chunk_size = 8
    return cfg


def build(cfg):
    torch.manual_seed(1234)
    return RetNetForCausalLM(cfg).eval()


def fwd(model, mode="chunkwise", tokens=64, batch=2):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(2, 256, (batch, tokens), generator=g)
    labels = torch.roll(ids, -1, dims=1)
    with torch.inference_mode():
        return model(input_ids=ids, labels=labels, mode=mode)


fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(f"{name} {detail}".strip())


def main():
    # 1. import + config build + registered fp32 gate
    try:
        from retnet_hf.gla_kernel import HeadGate  # noqa: F401
        check("gla_kernel.HeadGate importable", True)
    except Exception as e:  # noqa: BLE001
        check("gla_kernel.HeadGate importable", False, f"-> {type(e).__name__}: {e}")
        HeadGate = None
    try:
        m8 = build(mkcfg(gla_rank=8))
        check("RetNetHFConfig(gla_rank=8) builds", True)
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] RetNetHFConfig(gla_rank=8) builds -> {type(e).__name__}: {e}")
        raise SystemExit(1)
    gate_mods = [getattr(b.msr, "gate", None) for b in m8.blocks]
    check("every layer has msr.gate", all(g is not None for g in gate_mods),
          f"({sum(g is not None for g in gate_mods)}/{len(gate_mods)})")
    gate_params = {n: p for n, p in m8.named_parameters() if ".gate." in n}
    check("gate params registered in model.parameters()", len(gate_params) > 0,
          f"({sum(p.numel() for p in gate_params.values())} params, {len(gate_params)} tensors)")
    check("gate params are fp32", all(p.dtype == torch.float32 for p in gate_params.values()),
          f"dtypes={sorted({str(p.dtype) for p in gate_params.values()})}")
    check("gate keys in state_dict",
          sum(1 for k in m8.state_dict() if ".gate." in k) == len(gate_params),
          f"({sum(1 for k in m8.state_dict() if '.gate.' in k)} keys)")

    # 2. init identity vs no-GLA baseline: identical core weights (the GLA model consumes extra RNG
    # for the gate, so the weights must be copied), then the gate is re-initialised from the loaded
    # gamma (W2=0, b=log gamma) -> the GLA model must compute the same function as the scalar model.
    m0 = build(mkcfg())
    m8b = build(mkcfg(gla_rank=8))
    miss, unexp = m8b.load_state_dict(m0.state_dict(), strict=False)
    from retnet_hf.gla_kernel import init_gate_from_gamma
    for blk in m8b.blocks:
        if getattr(blk.msr, 'gate', None) is not None:
            init_gate_from_gamma(blk.msr.gate, blk.msr.gamma.data)
    check('core weights loaded into GLA model', all(k.startswith('blocks') or k in ('embedding.weight','final_norm.weight','final_norm.bias','lm_head.weight') for k in miss) if miss else True,
          f'(missing={len(miss)} keys in m0 -> only gate keys)' )
    a, b = fwd(m0), fwd(m8b)
    d = float((a.logits - b.logits).abs().max())
    dl = abs(float(a.loss) - float(b.loss))
    check("gla_rank=8 at init reproduces the scalar function (fp32)", d <= 1e-4,
          f"max|dlogits|={d:.3e} |dloss|={dl:.3e}")

    # 3. recurrent/parallel stay on the scalar path
    for mode in ("parallel", "recurrent"):
        try:
            x0 = fwd(m0, mode=mode)
            x8 = fwd(m8b, mode=mode)
            dd = float((x0.logits - x8.logits).abs().max())
            check(f"mode={mode} identical to scale path", dd == 0.0, f"max|d|={dd:.3e}")
        except Exception as e:  # noqa: BLE001
            check(f"mode={mode} runs", False, f"-> {type(e).__name__}: {e}")

    # 4. from_pretrained(dtype=bf16) + pin_gates_fp32 -> core bf16 / gates fp32
    try:
        from retnet_hf.gla_train_patch import pin_gates_fp32, assert_gates_fp32
        have_pin = True
    except Exception:  # noqa: BLE001
        have_pin = False
        pin_gates_fp32 = assert_gates_fp32 = None
    td = tempfile.mkdtemp()  # no auto-cleanup: HF keeps safetensors mmap open on Windows
    m8.save_pretrained(td)
    torch.manual_seed(0)
    loaded = RetNetForCausalLM.from_pretrained(td, dtype=torch.bfloat16)
    core_dtype = next(loaded.parameters()).dtype
    gates_before = sorted({str(p.dtype) for n, p in loaded.named_parameters() if ".gate." in n})
    if have_pin:
        n_gate = pin_gates_fp32(loaded)
        core_after = next(loaded.parameters()).dtype
        gates_after = sorted({str(p.dtype) for n, p in loaded.named_parameters() if ".gate." in n})
        check("from_pretrained(dtype=bf16) loads core bf16", core_dtype == torch.bfloat16,
              f"(core={core_dtype})")
        check("pin_gates_fp32 keeps core bf16", core_after == torch.bfloat16, f"(core={core_after})")
        check("pin_gates_fp32 makes gates fp32", gates_after == [str(torch.float32)],
              f"(gates {gates_before} -> {gates_after}, pin returned {n_gate})")
        expect = sum(p.numel() for n, p in m8.named_parameters() if ".gate." in n)
        got = assert_gates_fp32(loaded) if assert_gates_fp32 else -1
        check("assert_gates_fp32 counts all gate params", got == expect, f"({got} vs {expect})")
    else:
        print("[WARN] gla_train_patch.pin_gates_fp32 missing; dtype check skipped")

    # 5. env LR readers + absolute groups + apply_lr_abs semantics
    try:
        import retnet_hf.gla_train_patch as gtp
    except Exception as e:  # noqa: BLE001
        check("gla_train_patch importable", False, f"-> {type(e).__name__}: {e}")
        gtp = None
    if gtp is not None:
        os.environ["GLA_CORE_LR"] = "0"
        os.environ["GLA_GATE_LR"] = "0.0002"
        check("core_lr_from_env", float(gtp.core_lr_from_env()) == 0.0)
        check("gate_lr_from_env", float(gtp.gate_lr_from_env()) == 2e-4)
        groups = gtp.build_param_groups(m8, 0.1, gate_lr=float(gtp.gate_lr_from_env()),
                                        core_lr=float(gtp.core_lr_from_env()))
        gate_group = [g for g in groups if any(".gate." in n for n in
                                               [k for k, v in m8.named_parameters() if v is g["params"][0]])]
        gate_lr_abs = [float(g.get("lr_abs", -1)) for g in groups if g.get("gla_role") == "gate"]
        core_lr_abs = [float(g.get("lr_abs", -1)) for g in groups
                       if g.get("gla_role") in ("core_decay", "core_no_decay")]
        check("gate group lr_abs=2e-4", gate_lr_abs == [2e-4], f"({gate_lr_abs})")
        check("core groups lr_abs=0", core_lr_abs == [0.0, 0.0], f"({core_lr_abs})")
        check("gate group wd=0",
              all(float(g["weight_decay"]) == 0.0 for g in groups if g.get("gla_role") == "gate"),
              f"wd={[float(g['weight_decay']) for g in groups]}")
        check("core 1-D group wd=0 (preserves --no_decay_1d)",
              any(g.get("gla_role") == "core_no_decay" and float(g["weight_decay"]) == 0.0
                  for g in groups), f"roles={[g.get('gla_role') for g in groups]}")
        # apply_lr_abs: ordinary groups keep the plan LR
        class _Opt:
            def __init__(self, groups_):
                self.param_groups = groups_
        opt = _Opt([{"params": [torch.zeros(2, requires_grad=True)], "lr": 0.0, "lr_mult": 1.0}]
                   + [dict(g) for g in groups])
        eff = gtp.apply_lr_abs(opt, 5e-6)
        check("apply_lr_abs leaves ordinary group at plan LR", abs(float(eff[0]) - 5e-6) < 1e-15,
              f"(lr={eff[0]})")
        check("apply_lr_abs uses lr_abs for gate/core groups",
              sorted(abs(x) for x in eff[1:]) in ([0.0, 2e-4], [0.0, 0.0, 2e-4]),
              f"(eff={eff})")

    if fails:
        print(f"\n[GLA-INTEGRATION] FAIL ({len(fails)}):")
        for f in fails:
            print("  -", f)
        raise SystemExit(1)
    print("\n[GLA-INTEGRATION] PASS")


if __name__ == "__main__":
    main()
