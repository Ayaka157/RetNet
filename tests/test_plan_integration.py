"""Integration tests for the applied P0/P2/P3/P8 code (CODING_CHARTER §1, checks 1-8)."""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")  # training path uses the fast kernel
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig  # noqa: E402


def tiny_config(**kw):
    cfg = RetNetHFConfig(vocab_size=256, d_model=128, num_layers=2, num_heads=2,
                         value_dim=256, ffn_dim=256, dropout=0.0, tie_weights=False,
                         use_growth_ln=True, growth_old_dim=64, **kw)
    cfg.mode, cfg.chunk_size = "chunkwise", 64
    return cfg


def tiny_model(**kw):
    torch.manual_seed(0)
    m = RetNetForCausalLM(tiny_config(**kw)).eval()
    return m


# ---------------------------------------------------------------- 1
def test_gla_config_builds_and_registers():
    from retnet_hf.gla_kernel import HeadGate
    m = tiny_model(gla_rank=8, gla_groups=1, gla_layers="all")
    gates = [x for x in m.modules() if isinstance(x, HeadGate)]
    assert len(gates) == 2
    n = sum(p.numel() for g in gates for p in g.parameters())
    assert n == 2 * (8 * 128 + 8 * 2 + 2)
    assert sum(1 for k in m.state_dict() if ".gate." in k) == 6
    assert all(p.dtype == torch.float32 for g in gates for p in g.parameters())


# ---------------------------------------------------------------- 2
def test_gla_rank0_is_unchanged():
    m0 = tiny_model()                                   # gla_rank=0
    assert not any(".gate." in k for k in m0.state_dict())
    ids = torch.randint(1, 256, (1, 128))
    with torch.inference_mode():
        a = m0(input_ids=ids).logits
    m1 = tiny_model()
    m1.load_state_dict(m0.state_dict(), strict=True)
    with torch.inference_mode():
        b = m1(input_ids=ids).logits
    assert torch.equal(a, b), "gla_rank=0 forward not deterministic/unchanged"
    assert not any(".gate." in n for n, _ in m0.named_parameters())
    # the GLA branch must not be taken: monkeypatch the kernel to explode if called
    import retnet_hf.gla_kernel as gk
    orig = gk.gla_chunkwise

    def _boom(*a, **k):
        raise AssertionError("gla_chunkwise called for gla_rank=0")

    gk.gla_chunkwise = _boom
    try:
        with torch.inference_mode():
            c = m0(input_ids=ids).logits
    finally:
        gk.gla_chunkwise = orig
    assert torch.equal(a, c)
    assert not any(".gate." in k for k in m0.state_dict())


# ---------------------------------------------------------------- 3
def test_gla_init_is_function_preserving():
    base = tiny_model()
    ids = torch.randint(1, 256, (1, 128))
    with torch.inference_mode():
        ref = base(input_ids=ids, labels=ids).logits.clone()
        ref_loss = float(base(input_ids=ids, labels=ids).loss)
    import retnet_hf.modeling_retnet as _mr
    _mr.FAST_CHUNKWISE = True        # the reference loop has a pre-existing bf16 dtype limit
    m = tiny_model(gla_rank=8, gla_groups=1, gla_layers="all")
    missing, unexpected = m.load_state_dict(
        {k: v for k, v in base.state_dict().items()}, strict=False)
    assert not [k for k in missing if ".gate." not in k], missing
    with torch.inference_mode():
        got = m(input_ids=ids, labels=ids)
    d = float((ref - got.logits).abs().max())
    assert d <= 1e-4, f"GLA init identity broken: max|dlogits|={d}"
    # bf16 criterion-loss delta
    b16 = {k: v.to(torch.bfloat16) for k, v in base.state_dict().items()}
    base16 = tiny_model()
    base16.load_state_dict(b16); base16 = base16.to(torch.bfloat16)
    m16 = tiny_model(gla_rank=8, gla_groups=1, gla_layers="all")
    m16.load_state_dict(b16, strict=False); m16 = m16.to(torch.bfloat16)
    for g in m16.modules():
        if type(g).__name__ == "HeadGate":
            g.float()
    with torch.inference_mode():
        lb = float(base16(input_ids=ids, labels=ids).loss)
        lg = float(m16(input_ids=ids, labels=ids).loss)
    assert abs(lb - lg) <= 0.005, (lb, lg)


# ---------------------------------------------------------------- 4
def test_preflight_manifest_paths(tmp_path):
    from retnet_hf.train import _preflight, live_param_ratio
    m = tiny_model()
    live, total, _ = live_param_ratio(m)
    args = SimpleNamespace(model_dir=str(tmp_path))
    # a) normal checkpoint with all-live params: accepted, no manifest
    _preflight(m, args)
    # b) bad normal checkpoint (no manifest, ratio < 0.95): rejected
    with torch.no_grad():
        for p in list(m.parameters())[:2]:
            p.zero_()
    with pytest.raises(SystemExit) as ei:
        _preflight(m, args)
    assert "有效参数只有" in str(ei.value)
    # c) revived manifest: accepted with the planned message
    live, total, _ = live_param_ratio(m)
    (tmp_path / "surgery_manifest.json").write_text(json.dumps({
        "kind": "revived", "total_params": total, "nonzero_at_rest": live,
        "declared_zero": [], "declared_zero_1d": []}), encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    _preflight(m, args)
    # d) dead-shell manifest without env: rejected with planned message
    live, total, _ = live_param_ratio(m)
    (tmp_path / "surgery_manifest.json").write_text(json.dumps({
        "kind": "dead_shell", "total_params": total, "nonzero_at_rest": live,
        "declared_zero": [], "declared_zero_1d": []}), encoding="utf-8")
    os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)
    with pytest.raises(SystemExit) as ei:
        _preflight(m, args)
    assert "RETNET_ALLOW_DEAD_SHELL" in str(ei.value)
    # e) with env: accepted
    os.environ["RETNET_ALLOW_DEAD_SHELL"] = "1"
    try:
        _preflight(m, args)
    finally:
        os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)


# ---------------------------------------------------------------- 5
def test_plan_set_lr_honors_lr_abs():
    from retnet_hf.plan import make_plan_callback, parse_plan
    plan = parse_plan({"seq_len": 128, "min_free_gb": 0,
                       "stages": [{"name": "s", "data_dir": "data_cache/repair_main",
                                   "steps": 100, "mode": "flat"}],
                       "lr": {"peak": 1e-4, "min": 1e-5, "warmup": 10},
                       "save_steps": 50, "eval_steps": 50})
    cb = make_plan_callback(None, verbose=False)
    cb.plan = plan
    core = [torch.nn.Parameter(torch.zeros(2))]
    gate = [torch.nn.Parameter(torch.zeros(2))]
    plain = [torch.nn.Parameter(torch.zeros(2))]
    opt = torch.optim.SGD([
        {"params": core, "lr": 0.0, "lr_abs": 0.0, "weight_decay": 0.1},
        {"params": gate, "lr": 0.0, "lr_abs": 2e-4, "weight_decay": 0.0},
        {"params": plain, "lr": 0.0},
    ], lr=0.0)
    trainer = SimpleNamespace(optimizer=opt)
    cb.bind(trainer)
    state = SimpleNamespace(global_step=0)
    cb._set_lr(trainer, state)
    assert opt.param_groups[0]["lr"] == 0.0
    assert opt.param_groups[1]["lr"] == 2e-4
    assert abs(opt.param_groups[2]["lr"] - plan.lr_at(0)) < 1e-15
    # P8.2 per-step pre-spend check: steps 1/3/764 with the R1 env values
    from retnet_hf.train import PreSpendLRCheck
    old_env = {k: os.environ.get(k) for k in ("GLA_CORE_LR", "GLA_GATE_LR")}
    os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = "0", "2e-4"
    try:
        # The pre-spend guard consumes real GLA-role groups; the synthetic
        # three-group optimizer above separately tests generic LR scheduling.
        from retnet_hf.gla_train_patch import build_param_groups
        gla_model = tiny_model(gla_rank=8, gla_groups=1, gla_layers="all")
        gla_optimizer = torch.optim.SGD(
            build_param_groups(gla_model, weight_decay=0.1, core_lr=0.0, gate_lr=2e-4),
            lr=0.0)
        gla_trainer = SimpleNamespace(optimizer=gla_optimizer)
        chk = PreSpendLRCheck(plan.lr_at).bind(gla_trainer)
        for st in (1, 3, 764):
            chk.on_step_begin(None, SimpleNamespace(global_step=st), None)  # no kwargs
        # a wrong gate env must hard-fail at step 1
        os.environ["GLA_GATE_LR"] = "1e-4"
        try:
            chk.on_step_begin(None, SimpleNamespace(global_step=1), None)
        except AssertionError:
            pass
        else:
            raise AssertionError("PreSpendLRCheck did not catch a wrong gate LR")
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- 6
def test_slab_audit_binds_and_runs():
    from retnet_hf.train import SlabAudit, _slab_specs
    assert len(_slab_specs()) == 20 * (4 * 22 + 2 * 3 + 2)   # 20*(88+6+2)=1920
    m = tiny_model()
    ids = torch.randint(1, 256, (1, 128))
    out = m(input_ids=ids, labels=ids)          # C1: real backward so grads exist
    out.loss.backward()
    cb = SlabAudit(m)
    cb._check(SimpleNamespace(), SimpleNamespace(global_step=1,
                                                 is_world_process_zero=True), m)
    assert cb._sync(3) == 3
    dead = cb._dead(m)                          # must not raise on shorter/empty row slices
    assert isinstance(dead, list)


# ---------------------------------------------------------------- 7
def test_tasks_and_plans_parse():
    import run_task
    from retnet_hf.plan import parse_plan
    tasks = ["repair_v21_r1", "repair_v21_r2", "repair_p05_rev", "repair_p05_ctl",
             "gla_probe", "gla_r1", "gla_r2", "gla_r3"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        for name in tasks:
            cfg = run_task.load_config(str(Path("tasks") / f"{name}.json"))
            assert cfg["plan"] and Path(cfg["plan"]).exists(), name
        plans = {}
        for f in sorted(Path("tasks").glob("plan_*.json")):
            plans[f.name] = json.loads(f.read_text(encoding="utf-8"))
            p = parse_plan(plans[f.name], source=f)
            assert p.total_steps == sum(s["steps"] for s in plans[f.name]["stages"])
        assert plans["plan_repair_r1.json"] and (
            sum(s["steps"] for s in plans["plan_repair_r1.json"]["stages"]) == 54000)
        assert sum(s["steps"] for s in plans["plan_repair_r2.json"]["stages"]) == 27000
        assert sum(s["steps"] for s in plans["plan_p05.json"]["stages"]) == 2000
        assert 54000 + 27000 == 81000
        assert 81000 + 2 * 2000 == 85000
        for i in (1, 2, 3):
            assert sum(s["steps"] for s in plans[f"plan_gla_r{i}.json"]["stages"]) == 763
        assert sum(763 for _ in range(3)) == 2289
    finally:
        os.chdir(cwd)


# ---------------------------------------------------------------- 8
def test_ctx_marginal_arm_geometry():
    """B-A1: P=512 arm = 512-token pass with 256 tokens of context before the tail."""
    from scripts.repair.plan_eval import ctx512_arm_start
    seq, cut = 2048, 2048 - 256
    start = ctx512_arm_start(cut)
    assert start == 1536                        # forward(x[1536:], offset=1536)
    assert seq - start == 512                   # 512-token pass
    assert cut - start == 256                   # 256 tokens of context before the tail


def test_plan_eval_load_pins_gates(tmp_path):
    """Lead eval gap: plan_eval._load must reload/pin fp32 gates on a converted GLA dir."""
    from scripts.repair.gla_convert import convert
    from scripts.repair.plan_eval import _load
    from retnet_hf import gla_train_patch as gtp
    src = tmp_path / "src_eval"
    src.mkdir()
    tiny_model().save_pretrained(str(src), safe_serialization=True)
    dst = tmp_path / "gla_eval"
    convert(str(src), str(dst), rank=8, groups=1, layers="all")
    m = _load(str(dst), device="cpu", dtype="bf16")   # absolute path accepted by ROOT/Path
    assert next(m.parameters()).dtype == torch.bfloat16
    gates = gtp.gates_of(m)
    assert gates, "plan_eval._load silently dropped the GLA gates"
    assert all(p.dtype == torch.float32 for g in gates for p in g.parameters())
    assert gtp.assert_gates_fp32(m) > 0


def test_pin_gates_fp32_after_bf16_load(tmp_path):
    from scripts.repair.gla_convert import convert
    from retnet_hf import gla_train_patch as gtp
    src = tmp_path / "src"
    src.mkdir()
    tiny_model().save_pretrained(str(src), safe_serialization=True)
    dst = tmp_path / "gla"
    convert(str(src), str(dst), rank=8, groups=1, layers="all")
    assert hasattr(gtp, "reload_gates_fp32")
    m = gtp.load_model_for_gla(str(dst), dtype=torch.bfloat16)   # same path P8.2 uses
    assert next(m.parameters()).dtype == torch.bfloat16
    gates = gtp.gates_of(m)
    assert gates and all(p.dtype == torch.float32 for g in gates for p in g.parameters())
    assert gtp.assert_gates_fp32(m) > 0
