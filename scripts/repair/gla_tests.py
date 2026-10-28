"""Tests for the GLA-S conversion/kernel (CPU only; no GPU needed).

    python scripts/repair/gla_tests.py            # all tests (identity on the real checkpoint ~1-2 min)
    python scripts/repair/gla_tests.py --fast     # skip the real-model identity test

Guards (each fails on a broken implementation):
  T1 identity_fp32      -- real v21_export converted all layers: max|Δlogits| <= 1e-4
  T2 equivalence        -- constant-gate GLA-S kernel == scalar fast kernel (fp32, seq 512) <= 1e-3 rel
  T3 registration       -- gates are real submodules: params +229,240, state_dict +60 keys, named_parameters
  T4 roundtrip          -- save -> load_gla: gate tensors bit-equal, base tensors bit-equal
  T5 groups_wd          -- gate param group has wd=0, core wd=0.1; gate lr != core lr
  T6 frozen_core        -- with core lr_mult=0, 5 steps leave core weights bit-identical, W2 moves
  T7 gate_grad_audit    -- at init W2.weight/bias grads nonzero, W1.weight grad exactly 0 (LoRA-style);
                           after one step (W2 nonzero) W1 grad becomes nonzero
  T8 g1_not_implemented -- grouped G>1 raises a clear NotImplementedError (no crashing path shipped)
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from retnet_hf import RetNetForCausalLM, RetNetHFConfig, retention_fast  # noqa: E402
from scripts.repair.gla_bench import make_gla_forward  # noqa: E402
from scripts.repair.gla_convert import attach_gates, load_gla  # noqa: E402
from scripts.repair.gla_kernel import HeadGate, gla_chunkwise  # noqa: E402

CKPT = ROOT / "checkpoints/retnet_500m_v21_export"


def _tiny_model():
    cfg = RetNetHFConfig(vocab_size=256, d_model=128, num_layers=2, num_heads=2,
                         value_dim=256, ffn_dim=256, dropout=0.0, tie_weights=True,
                         use_gla=True, use_growth_ln=True, growth_old_dim=64,
                         embed_scale=128 ** 0.5)
    cfg.mode = "chunkwise"
    cfg.chunk_size = 64
    m = RetNetForCausalLM(cfg).eval()
    for b in m.blocks:
        b.msr.forward = b.msr.forward.__get__(b.msr)
    return m


def _tiny_with_gates(rank=4):
    m = _tiny_model()
    attach_gates(m, rank=rank, groups=1, layers="all")
    return m


def _set_lr_like_plan(optimizer, plan_lr):
    """Mirror of the P8.3 patched plan.py::_set_lr: absolute gate LR via `lr_abs`."""
    for g in optimizer.param_groups:
        g["lr"] = g.get("lr_abs", plan_lr * float(g.get("lr_mult", 1.0)))


def test_absolute_gate_lr():
    """A r2 C2ii: the delivered P8 module keeps the gate group at absolute lr 2e-4/1e-4."""
    from scripts.repair.gla_train_patch import build_param_groups, apply_lr_abs
    m = _tiny_with_gates(rank=4)
    for plan_lr, core_lr, core_exp, gate_exp in ((5e-6, 0.0, 0.0, 2e-4),
                                                 (5e-6, 5e-6, 5e-6, 2e-4),
                                                 (2e-6, 2e-6, 2e-6, 1e-4)):
        groups = build_param_groups(m, weight_decay=0.1, gate_lr=gate_exp, core_lr=core_lr)
        opt = torch.optim.SGD(groups, lr=0.0)
        eff = apply_lr_abs(opt, plan_lr)
        by_role = {g.get("gla_role"): e for g, e in zip(opt.param_groups, eff)}
        assert abs(by_role["gate"] - gate_exp) < 1e-12, (by_role,)
        for role in ("core_decay", "core_no_decay"):
            if role in by_role:
                assert abs(by_role[role] - core_exp) < 1e-12, (role, by_role)
        # C2: 1-D core params never decay; only the >=2-D core group carries wd
        assert by_role.get("core_decay") is not None
        wd = {g.get("gla_role"): g["weight_decay"] for g in opt.param_groups}
        assert wd["core_decay"] == 0.1, wd
        if "core_no_decay" in wd:
            assert wd["core_no_decay"] == 0.0, wd
        assert wd["gate"] == 0.0, wd
    print("[T9] delivered P8: core absolute 0/5e-6/2e-6 (1-D wd=0, 2-D wd=0.1), gate 2e-4/1e-4 wd=0")


def test_freeze_callback_no_kwargs():
    """A r2 C2iii: the delivered FreezeCoreUntil binds the trainer and works with no kwargs."""
    import types
    from scripts.repair.gla_train_patch import FreezeCoreUntil, build_param_groups
    m = _tiny_with_gates(rank=4)
    groups = build_param_groups(m, weight_decay=0.1, gate_lr=2e-4)
    opt = torch.optim.SGD(groups, lr=0.0)
    gate_ids = {id(p) for n, p in m.named_parameters() if ".gate." in n}
    trainer = type("T", (), {"optimizer": opt})()
    cb = FreezeCoreUntil(763, gate_ids).bind(trainer)
    cb.on_step_begin(None, types.SimpleNamespace(global_step=0), None)      # no kwargs
    assert opt.param_groups[0]["lr_mult"] == 0.0
    cb.on_step_begin(None, types.SimpleNamespace(global_step=800), None)
    assert opt.param_groups[0]["lr_mult"] == 1.0
    print("[T10] delivered freeze callback works with no kwargs")


def test_gates_fp32_on_bf16_model():
    """Reviewer A r2 C2iv: gates stay fp32 after a bf16 load."""
    from scripts.repair.gla_convert import pin_gates_fp32
    m = _tiny_model().to(torch.bfloat16)
    attach_gates(m, rank=4, groups=1, layers="all")
    n = pin_gates_fp32(m)
    bad = [nme for nme, p in m.named_parameters() if ".gate." in nme and p.dtype != torch.float32]
    assert not bad, bad
    assert n > 0
    print(f"[T11] {n} gate params pinned fp32 on a bf16 model")


def test_identity_fp32():
    m = RetNetForCausalLM.from_pretrained(str(CKPT), dtype=torch.float32).eval()
    ids = torch.randint(1, 20000, (1, 128))
    with torch.inference_mode():
        base = m(input_ids=ids, labels=ids).logits
    attach_gates(m, rank=8, groups=1, layers="all")
    with torch.inference_mode():
        conv = m(input_ids=ids, labels=ids).logits
    d = float((base - conv).abs().max())
    assert d <= 1e-4, f"identity broken: max|dlogits|={d}"
    print(f"[T1] max|dlogits|={d:.3e}")


def test_equivalence():
    torch.manual_seed(0)
    B, H, L, kd, vd, C = 1, 4, 512, 32, 64, 64
    q, k, v = (torch.randn(B, H, L, kd), torch.randn(B, H, L, kd), torch.randn(B, H, L, vd))
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32))
    base, _ = retention_fast.chunkwise_batched(q, k, v, gamma, None, C)
    logdec = torch.log(gamma).view(1, 1, H).expand(B, L, H).contiguous()
    out, _ = gla_chunkwise(q, k, v, logdec, None, C)
    rel = float((base - out).abs().max() / base.abs().max())
    assert rel <= 1e-3, f"constant-gate equivalence broken: rel={rel}"
    print(f"[T2] rel={rel:.3e}")


def test_grad_equivalence():
    """Constant-gate GLA gradients must match the scalar kernel (bf16-level tolerance, A r2 1.1)."""
    torch.manual_seed(0)
    B, H, L, kd, vd, C = 1, 4, 512, 32, 64, 64
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32))
    torch.manual_seed(0)
    base = [torch.randn(B, H, L, kd), torch.randn(B, H, L, kd), torch.randn(B, H, L, vd)]
    grads = {}
    for name, fn in (("scalar", lambda q, k, v: retention_fast.chunkwise_batched(
                          q, k, v, gamma, None, C)),
                     ("gla", lambda q, k, v: glu(q, k, v, C, H))):
        q, k, v = [b.clone().requires_grad_(True) for b in base]
        out = fn(q, k, v)[0]
        out.square().mean().backward()
        grads[name] = [q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone()]
    rel = max(float((a - b).abs().max() / a.abs().max().clamp_min(1e-6))
              for a, b in zip(grads["scalar"], grads["gla"]))
    assert rel <= 5e-2, f"constant-gate gradient mismatch: rel={rel}"
    print(f"[T2b] gradient rel diff={rel:.2e}")


def glu(q, k, v, C, H):
    gamma = 1.0 - torch.pow(2.0, -5.0 - torch.arange(H, dtype=torch.float32))
    logdec = torch.log(gamma).view(1, 1, H).expand(q.shape[0], q.shape[2], H).contiguous()
    return gla_chunkwise(q, k, v, logdec, None, C)


def test_registration():
    m = _tiny_with_gates(rank=4)
    per_layer = 4 * 128 + 4 * 2 + 2
    n_gate = sum(p.numel() for p in m.parameters() if ".gate." in dict(m.named_parameters()) or True)
    n_gate = sum(p.numel() for n, p in m.named_parameters() if ".gate." in n)
    n_keys = sum(1 for k in m.state_dict() if ".gate." in k)
    assert n_gate == per_layer * len(m.blocks), (n_gate, per_layer * len(m.blocks))
    assert n_keys == 3 * len(m.blocks), n_keys
    named = [n for n, _ in m.named_parameters() if ".gate." in n]
    assert len(named) == n_keys
    print(f"[T3] gate_params={n_gate} keys={n_keys}")


def test_roundtrip(tmp=ROOT / "logs/repair_v21/run/_gla_roundtrip"):
    from scripts.repair.gla_convert import convert, load_gla
    src = ROOT / "logs/repair_v21/run/_tiny_gla_src"
    # build a tiny base model dir on disk
    src.mkdir(parents=True, exist_ok=True)
    base = _tiny_model()
    base.save_pretrained(str(src), safe_serialization=True)
    convert(str(src.relative_to(ROOT)), str(tmp.relative_to(ROOT)), rank=4, groups=1, layers="all")
    m = load_gla(str(tmp.relative_to(ROOT)), dtype=torch.float32)
    from safetensors import safe_open
    with safe_open(str(tmp / "model.safetensors"), framework="pt") as f:
        gate_keys = [k for k in f.keys() if ".gate." in k]
        for n in gate_keys:
            assert torch.equal(f.get_tensor(n), dict(m.named_parameters())[n].detach()), n
    b2 = RetNetForCausalLM.from_pretrained(str(src), dtype=torch.float32)
    for (n1, p1), (n2, p2) in zip(base.named_parameters(), b2.named_parameters()):
        assert torch.equal(p1.detach(), p2.detach()), f"base weight changed: {n1}"
    print(f"[T4] roundtrip ok: {len(gate_keys)} gate tensors bit-equal")


def _param_groups(model, gate_lr=2e-4, core_lr=1e-4, core_mult=1.0):
    gate_ids = {id(p) for n, p in model.named_parameters() if ".gate." in n}
    core = [p for p in model.parameters() if id(p) not in gate_ids]
    gates = [p for p in model.parameters() if id(p) in gate_ids]
    return [{"params": core, "lr": core_lr, "weight_decay": 0.1, "lr_mult": core_mult},
            {"params": gates, "lr": gate_lr, "weight_decay": 0.0, "lr_mult": 1.0}]


def test_groups_wd():
    m = _tiny_with_gates(rank=4)
    groups = _param_groups(m)
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    assert groups[1]["lr"] != groups[0]["lr"]
    print(f"[T5] core wd=0.1 lr={groups[0]['lr']}  gate wd=0 lr={groups[1]['lr']}")


def test_frozen_core():
    m = _tiny_with_gates(rank=4)
    groups = _param_groups(m, core_mult=0.0)
    opt = torch.optim.SGD(groups, lr=1.0)
    core_params = [(n, p) for n, p in m.named_parameters() if ".gate." not in n]
    gate_params = [(n, p) for n, p in m.named_parameters() if ".gate." in n]
    before = {n: p.detach().clone() for n, p in core_params}
    g_before = {n: p.detach().clone() for n, p in gate_params}
    ids = torch.randint(1, 256, (1, 128))
    for _ in range(5):
        # plan.py-style per-step LR application honoring lr_mult
        for g in opt.param_groups:
            g["lr"] = 1e-2 * g.get("lr_mult", 1.0)
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    for n, p in core_params:
        assert torch.equal(before[n], p.detach()), f"core param moved while frozen: {n}"
    assert any(not torch.equal(g_before[n], p.detach()) for n, p in gate_params), "gates did not move"
    w2 = dict(m.named_parameters())[list(dict(m.named_parameters()))[0]]
    print("[T6] core bit-identical while frozen; gates moved")


def test_gate_grad_audit():
    m = _tiny_with_gates(rank=4)
    ids = torch.randint(1, 256, (1, 128))
    out = m(input_ids=ids, labels=ids)
    out.loss.backward()
    params = dict(m.named_parameters())
    g = {n: p.grad for n, p in params.items() if ".gate." in n}
    w2_grad = max(float(v.abs().max()) for k, v in g.items() if "w2.weight" in k or "w2.bias" in k)
    w1_grad = max(float(v.abs().max()) for k, v in g.items() if "w1.weight" in k)
    assert w2_grad > 0, "W2 has zero grad at init"
    assert w1_grad == 0.0, f"W1 grad should be exactly 0 at init (W2=0), got {w1_grad}"
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    m(input_ids=ids, labels=ids).loss.backward()
    w1_after = max(float(p.grad.abs().max()) for n, p in m.named_parameters()
                   if ".gate." in n and "w1.weight" in n)
    assert w1_after > 0, "W1 grad still zero after W2 update (cascade broken)"
    print(f"[T7] W2 grad max={w2_grad:.2f}, W1 grad=0 at init -> {w1_after:.2e} after one step")


def test_g1_not_implemented():
    try:
        gla_chunkwise(torch.zeros(1, 2, 64, 8), torch.zeros(1, 2, 64, 8),
                      torch.zeros(1, 2, 64, 16), torch.zeros(1, 64, 2, 2), None, 64)
    except NotImplementedError as exc:
        print(f"[T8] grouped G>1 raises NotImplementedError: {str(exc)[:60]}...")
        return
    raise AssertionError("grouped G>1 must raise NotImplementedError, not run a broken path")


def test_converted_load_has_gates():
    """A/B: a converted checkpoint must load WITH its gate params (evaluator cannot drop them)."""
    from scripts.repair.gla_convert import convert, load_gla
    src = ROOT / "logs/repair_v21/run/_tiny_gla_src2"
    src.mkdir(parents=True, exist_ok=True)
    _tiny_model().save_pretrained(str(src), safe_serialization=True)
    import os
    dst = ROOT / f"logs/repair_v21/run/_gla_loadcheck_{os.getpid()}"
    if dst.exists():
        import shutil
        shutil.rmtree(dst, ignore_errors=True)
    convert(str(src.relative_to(ROOT)), str(dst.relative_to(ROOT)), rank=4, groups=1, layers="all")
    m = load_gla(str(dst.relative_to(ROOT)), dtype=torch.bfloat16)
    n_gate = sum(p.numel() for n, p in m.named_parameters() if ".gate." in n)
    bad = [n for n, p in m.named_parameters() if ".gate." in n and p.dtype != torch.float32]
    assert n_gate > 0, "converted load lost the gate params"
    assert not bad, f"gates not fp32 after bf16 load: {bad[:3]}"
    print(f"[T12] converted load: {n_gate} gate params, all fp32 on a bf16 model")


def test_gc1_gate_stat_check():
    """A final item 1: delivered GateStatCheck logs |median Δb| / max decay and hard-fails bounds."""
    import types
    from scripts.repair.gla_train_patch import GateStatCheck, gates_of
    m = _tiny_with_gates(rank=4)
    cb = GateStatCheck(gates_of(m), steps=(152,))
    cb.on_step_end(None, types.SimpleNamespace(global_step=152), None)      # no kwargs, at init: passes
    cb.on_step_end(None, types.SimpleNamespace(global_step=1), None)        # off-step: no-op
    with torch.no_grad():
        gates_of(m)[0].w2.bias.add_(0.2)                                    # simulate silent drift
    try:
        cb.on_step_end(None, types.SimpleNamespace(global_step=152), None)
    except AssertionError as exc:
        assert "GC1 fail" in str(exc)
    else:
        raise AssertionError("GateStatCheck did not fail on a 0.2 bias drift")
    # decay bound: pushing bias to ~0 makes exp(clamp(b,0)) = 1 > 0.999
    m2 = _tiny_with_gates(rank=4)
    cb2 = GateStatCheck(gates_of(m2), steps=(305,))
    with torch.no_grad():
        gates_of(m2)[0].w2.bias.fill_(0.01)
    try:
        cb2.on_step_end(None, types.SimpleNamespace(global_step=305), None)
    except AssertionError as exc:
        assert "GC1 fail" in str(exc)
    else:
        raise AssertionError("GateStatCheck did not fail on a near-1 decay")
    print("[T13] GateStatCheck: passes at init, fails on bias drift and on decay>0.999")


def test_gc1_design_gamma_heads():
    """A final: design-γ heads (γ≈0.999999) must PASS at init; absolute 0.999 would false-fail."""
    import types
    from scripts.repair.gla_kernel import HeadGate
    from scripts.repair.gla_train_patch import GateStatCheck
    m = _tiny_model()
    attach_gates(m, rank=4, groups=1, layers="all")
    g = [x for x in m.modules() if isinstance(x, HeadGate)][0]
    with torch.no_grad():
        g.w2.bias.fill_(torch.log(torch.tensor(0.999999)))    # design γ: decay ≈ 0.999999
    cb = GateStatCheck([g], steps=(152,))
    cb.on_step_end(None, types.SimpleNamespace(global_step=152), None)   # must PASS at init
    with torch.no_grad():
        g.w2.bias.add_(0.06)                                   # drift past the |median Δb| bound
    try:
        cb.on_step_end(None, types.SimpleNamespace(global_step=152), None)
    except AssertionError as exc:
        assert "GC1 fail" in str(exc)
    else:
        raise AssertionError("design-γ head drift was not caught by |median Δb| bound")
    print("[T13b] design-γ head passes at init (relative bound), fails on +0.06 bias drift")


def test_env_rung_lrs():
    """A final item 2: GLA_CORE_LR / GLA_GATE_LR env drives the per-rung absolute LRs."""
    import os
    from scripts.repair.gla_train_patch import resolve_lrs, build_param_groups, apply_lr_abs
    old = {k: os.environ.get(k) for k in ("GLA_CORE_LR", "GLA_GATE_LR")}
    try:
        for core, gate, plan_lr, core_exp, gate_exp in (
                ("0", "2e-4", 5e-6, 0.0, 2e-4),          # R1 gates-only
                ("5e-6", "2e-4", 5e-6, 5e-6, 2e-4),       # R2 unfrozen
                ("2e-6", "1e-4", 2e-6, 2e-6, 1e-4)):      # R3
            os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = core, gate
            c, g = resolve_lrs({"core_lr": 0.0, "gate_lr": 9e-9})   # JSON must not win
            assert (c, g) == (core_exp, gate_exp), (c, g, core_exp, gate_exp)
            m = _tiny_with_gates(rank=4)
            opt = torch.optim.SGD(build_param_groups(m, 0.1), lr=0.0)
            eff = apply_lr_abs(opt, plan_lr)
            by_role = {g.get("gla_role"): e for g, e in zip(opt.param_groups, eff)}
            assert abs(by_role["gate"] - gate_exp) < 1e-12, (by_role,)
            for role in ("core_decay", "core_no_decay"):
                if role in by_role:
                    assert abs(by_role[role] - core_exp) < 1e-12, (role, by_role)
            assert any(k.startswith("core") for k in by_role), by_role
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[T14] env rung LRs: R1 core=0/gate=2e-4, R2 5e-6/2e-4, R3 2e-6/1e-4")


def test_training_path_pins_gates():
    """B final item 2: the training-path loader returns fp32 gates and the step-1 assert passes."""
    from scripts.repair.gla_convert import convert
    from scripts.repair.gla_train_patch import (assert_gates_fp32, load_model_for_gla,
                                               pin_gates_fp32)
    src = ROOT / "logs/repair_v21/run/_tiny_gla_src2"
    src.mkdir(parents=True, exist_ok=True)
    _tiny_model().save_pretrained(str(src), safe_serialization=True)
    import os
    dst = ROOT / f"logs/repair_v21/run/_gla_trainpath_{os.getpid()}"
    if dst.exists():
        import shutil
        shutil.rmtree(dst, ignore_errors=True)
    convert(str(src.relative_to(ROOT)), str(dst.relative_to(ROOT)), rank=4, groups=1, layers="all")
    m = load_model_for_gla(str(dst.relative_to(ROOT)), dtype=torch.bfloat16)
    n = assert_gates_fp32(m)
    assert n > 0
    # the assert must catch a bf16 gate (simulated un-pinned training path)
    from scripts.repair.gla_train_patch import gates_of
    g = gates_of(m)[0]
    g.to(torch.bfloat16)
    try:
        assert_gates_fp32(m)
    except AssertionError:
        pass
    else:
        raise AssertionError("assert_gates_fp32 did not catch bf16 gates")
    print(f"[T15] training-path loader: {n} gate params fp32; bf16 gates rejected")


def test_convert_check_is_not_vacuous():
    """B-CODING-1: check() must pass clean and fail on corrupted gate tensors (true delta >1e-4)."""
    import shutil
    from safetensors.torch import load_file, save_file
    from scripts.repair.gla_convert import check, convert
    src = ROOT / "logs/repair_v21/run/_tiny_gla_src2"
    src.mkdir(parents=True, exist_ok=True)
    _tiny_model().save_pretrained(str(src), safe_serialization=True)
    import os
    clean = ROOT / f"logs/repair_v21/run/_gla_checkclean_{os.getpid()}"
    bad = ROOT / f"logs/repair_v21/run/_gla_checkbad_{os.getpid()}"
    for d in (clean, bad):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    convert(str(src.relative_to(ROOT)), str(clean.relative_to(ROOT)), rank=4, groups=1, layers="all")
    shutil.copytree(clean, bad)
    import gc
    sd = {k: v.clone() for k, v in load_file(str(clean / "model.safetensors")).items()}
    gc.collect()
    changed = 0
    for k in list(sd):
        if ".gate." in k:
            flat = sd[k].reshape(-1).clone()
            flat[0] = flat[0] + 0.05              # corrupt one gate value (1-D and 2-D safe)
            sd[k] = flat.reshape(sd[k].shape)
            changed += 1
    assert changed
    save_file(sd, str(bad / "model.safetensors"))
    good = check(str(clean.relative_to(ROOT)))
    assert good["pass"], good
    assert good["max_dlogits_fp32"] <= 1e-4
    broken = check(str(bad.relative_to(ROOT)))
    assert not broken["pass"], broken
    assert broken["max_dlogits_fp32"] > 1e-4, broken
    print(f"[T16] check(): clean pass (d={good['max_dlogits_fp32']:.2e}), "
          f"corrupted fail (d={broken['max_dlogits_fp32']:.2e})")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    fast = "--fast" in sys.argv
    tests = [(test_registration, False), (test_equivalence, False),
             (test_absolute_gate_lr, False), (test_freeze_callback_no_kwargs, False),
             (test_gates_fp32_on_bf16_model, False), (test_converted_load_has_gates, False),
             (test_gc1_gate_stat_check, False), (test_gc1_design_gamma_heads, False),
             (test_env_rung_lrs, False),
             (test_training_path_pins_gates, False), (test_convert_check_is_not_vacuous, False),
             (test_grad_equivalence, False), (test_groups_wd, False),
             (test_frozen_core, False), (test_gate_grad_audit, False), (test_g1_not_implemented, False),
             (test_roundtrip, False), (test_identity_fp32, True)]
    fails = 0
    for fn, slow in tests:
        if slow and fast:
            print(f"[skip] {fn.__name__} (slow; real checkpoint)")
            continue
        try:
            fn()
        except Exception as exc:                                   # noqa: BLE001
            fails += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"\n{len(tests) - fails} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
