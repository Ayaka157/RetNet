"""Delivered P8 patch module: GLA-S optimizer/LR plumbing, fp32 gate pinning, pre-spend checks.

This file is the **actual code** the runbook copies into `retnet_hf/gla_train_patch.py` (step 0p).
It closes Reviewer A r2 C2 ii/iii/iv and Reviewer B r2 (LR plumbing, callback kwargs, fp32 gates):

* `build_param_groups(model, weight_decay, gate_lr)` — core group (plan LR, wd from args) and a
  **gate group with absolute LR** `lr_abs=gate_lr` (2e-4 R1/R2, 1e-4 R3) and **wd=0**, because the
  gates are 2-D and `--no_decay_1d` does not protect them; the gate data are tiny and must not decay
  back to scalar γ.
* `apply_lr_abs(optimizer, plan_lr)` — the exact body for the patched `plan.py::_set_lr`:
  `g["lr"] = g.get("lr_abs", plan_lr * g.get("lr_mult", 1.0))`. The old `_set_lr` overwrote every
  group with the plan LR (5e-6) which would have trained the gates 40x too slowly.
* `FreezeCoreUntil` — optional single-run alternative; binds the trainer by reference (`bind`) because
  transformers 4.57 calls `on_step_begin(args, state, control)` with **no kwargs**. The rung-by-rung
  plan does not need it (R1's core group has `lr_abs=0`); it is kept for the single-run variant.
* `pin_gates_fp32(model)` — re-exported from `gla_convert`; must be called after any bf16
  `from_pretrained` because that cast would otherwise put the gates in bf16 (3 % mask error).
* `pre_spend_lr_check(optimizer, plan_lr, core_lr, gate_lr)` — asserts the effective LRs at the
  pre-spend checkpoints (steps 1/3/764): gates = gate_lr, core = 0 in R1 and core_lr after unfreeze.

CLI: `python scripts/repair/gla_train_patch.py --selftest` (CPU, no model needed).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

def _is_gate_name(n: str) -> bool:
    """Works for both `blocks.i.msr.gate.w1` and a bare `gate.w1` (unit-test models)."""
    return ".gate." in n or n.startswith("gate.")


DEFAULT_GATE_LR = 2e-4                  # R1/R2; R3 uses 1e-4
RUNG_LRS = {1: {"core": 0.0, "gate": 2e-4}, 2: {"core": 5e-6, "gate": 2e-4},
            3: {"core": 2e-6, "gate": 1e-4}}


def gate_lr_from_env(default: float = DEFAULT_GATE_LR) -> float:
    """Rung gate LR via env `GLA_GATE_LR` (2e-4 R1/R2, 1e-4 R3)."""
    return float(os.environ.get("GLA_GATE_LR", default))


def core_lr_from_env(default: float | None = None) -> float | None:
    """Rung core LR via env `GLA_CORE_LR` (0 R1 gates-only, 5e-6 R2, 2e-6 R3).

    Unset -> None = follow the plan LR (never used by the rung-by-rung runbook; every rung exports
    the variable explicitly so a missing env cannot silently put the core on the plan LR in R1).
    """
    v = os.environ.get("GLA_CORE_LR")
    return float(v) if v is not None and v != "" else default


def resolve_lrs(cfg: dict | None = None) -> tuple[float | None, float]:
    """Effective (core_lr, gate_lr) for a rung: JSON keys first, environment overrides.

    Task JSONs carry `core_lr`/`gate_lr` for documentation; the runbook forwards them by exporting
    `GLA_CORE_LR`/`GLA_GATE_LR` before each run (no run_task.py change needed).
    """
    cfg = cfg or {}
    core = cfg.get("core_lr", core_lr_from_env())
    gate = cfg.get("gate_lr", gate_lr_from_env())
    if os.environ.get("GLA_CORE_LR"):
        core = float(os.environ["GLA_CORE_LR"])
    if os.environ.get("GLA_GATE_LR"):
        gate = float(os.environ["GLA_GATE_LR"])
    return (None if core is None else float(core)), float(gate)


def print_group_lrs(optimizer, tag: str = "lrs") -> list[dict]:
    """Log/return the effective LR of every optimizer group (pre-spend check covers both groups)."""
    out = []
    for i, g in enumerate(optimizer.param_groups):
        out.append({"group": i, "lr": float(g["lr"]),
                    "lr_abs": g.get("lr_abs"), "lr_mult": g.get("lr_mult", 1.0),
                    "wd": float(g.get("weight_decay", 0.0)),
                    "n_params": sum(p.numel() for p in g["params"])})
        print(f"[{tag}] group{i}: lr={out[-1]['lr']:.2e} wd={out[-1]['wd']} "
              f"lr_abs={out[-1]['lr_abs']} params={out[-1]['n_params']:,}")
    return out


def build_param_groups(model, weight_decay: float, gate_lr: float | None = None,
                       core_lr: float | None = None):
    """Core group + gate group.

    core_lr=None  -> follow the plan LR (`lr_mult=1`); used only if a rung wants the plan schedule.
    core_lr=0.0   -> R1 gates-only: absolute zero LR for the core (DDP-safe freeze).
    core_lr=5e-6  -> R2 unfrozen core (absolute); 2e-6 -> R3.
    gate_lr absolute: 2e-4 R1/R2, 1e-4 R3; gates always wd=0.
    """
    if core_lr is None:
        core_lr = core_lr_from_env()          # R1/R2/R3 must export GLA_CORE_LR; unset = plan LR
    gate_lr = gate_lr if gate_lr is not None else gate_lr_from_env()
    gate_ids = {id(p) for n, p in model.named_parameters() if _is_gate_name(n)}
    core = [p for p in model.parameters() if id(p) not in gate_ids]
    gates = [p for p in model.parameters() if id(p) in gate_ids]
    # C2: preserve the repair run's `--no_decay_1d` default on the GLA ladder. 1-D core params
    # (msr.gamma, norm scales, growth gammas) get wd=0; only >=2-D core params decay. Roles make the
    # groups identifiable regardless of weight_decay (pre_spend_lr_check / freeze use `gla_role`).
    core_2d = [p for p in core if p.ndim > 1]
    core_1d = [p for p in core if p.ndim <= 1]
    groups = [{"params": core_2d, "weight_decay": float(weight_decay), "lr_mult": 1.0,
               "gla_role": "core_decay"}]
    if core_1d:
        groups.append({"params": core_1d, "weight_decay": 0.0, "lr_mult": 1.0,
                       "gla_role": "core_no_decay"})
    if core_lr is not None:
        for grp in groups:
            grp["lr_abs"] = float(core_lr)
    if gates:
        groups.append({"params": gates, "weight_decay": 0.0, "lr_abs": float(gate_lr),
                       "gla_role": "gate"})
    return groups


def apply_lr_abs(optimizer, plan_lr: float) -> list[float]:
    """Exact patched `plan.py::_set_lr` body; returns the effective LRs (for logging/asserts)."""
    eff = []
    for g in optimizer.param_groups:
        g["lr"] = g.get("lr_abs", plan_lr * float(g.get("lr_mult", 1.0)))
        eff.append(g["lr"])
    return eff


def freeze_core(optimizer, gate_ids, frozen: bool) -> None:
    """DDP-safe freeze: core groups get lr_mult=0 and lr_abs=0 (restored on unfreeze).

    Needed because `apply_lr_abs` prefers an explicit `lr_abs` over `lr_mult`.
    """
    for g in optimizer.param_groups:
        is_gate = bool(g["params"]) and id(g["params"][0]) in set(gate_ids)
        if is_gate:
            continue
        if frozen:
            g["lr_mult"] = 0.0
            if "lr_abs" in g:
                g["_lr_abs_saved"] = g["lr_abs"]
                g["lr_abs"] = 0.0
        else:
            g["lr_mult"] = 1.0
            if "_lr_abs_saved" in g:
                g["lr_abs"] = g.pop("_lr_abs_saved")


class FreezeCoreUntil(TrainerCallback):
    """Optional single-run callback. Bind the trainer: 4.57's on_step_begin has no kwargs."""

    def __init__(self, step: int, gate_ids, trainer=None):
        self.step, self.gate_ids, self.trainer = int(step), set(gate_ids), trainer

    def bind(self, trainer):
        self.trainer = trainer
        return self

    def on_step_begin(self, args, state, control, **kw):
        assert self.trainer is not None, "FreezeCoreUntil must be bound to the trainer"
        freeze_core(self.trainer.optimizer, self.gate_ids, state.global_step < self.step)


def pre_spend_lr_check(optimizer, plan_lr: float, core_lr: float, gate_lr: float,
                       gates_only: bool, steps=(1, 3, 764)) -> dict:
    """Assert effective group LRs; call immediately after the optimizer is built (step 0)."""
    apply_lr_abs(optimizer, plan_lr)
    print_group_lrs(optimizer, tag=f"pre-spend step{steps}")
    core_groups = [g for g in optimizer.param_groups
                   if str(g.get("gla_role", "")).startswith("core")]
    gate = [g for g in optimizer.param_groups if g.get("gla_role") == "gate"]
    assert core_groups and gate, "GLA param groups missing gla_role markers"
    if not gates_only:
        for g in core_groups:
            assert abs(g["lr"] - core_lr) < 1e-12, (g["lr"], core_lr)
    else:
        for g in core_groups:
            assert abs(g["lr"]) < 1e-12, g["lr"]
    assert abs(gate[0]["lr"] - gate_lr) < 1e-12, (gate[0]["lr"], gate_lr)
    for g in core_groups + gate:
        assert g["weight_decay"] == 0.0 or str(g.get("gla_role")) == "core_decay"
    return {"plan_lr": plan_lr,
            "core_lr": [g["lr"] for g in core_groups],
            "gate_lr": gate[0]["lr"], "gate_wd": gate[0]["weight_decay"]}


def _kernel_cls():
    """HeadGate import that works both as `scripts.repair.gla_kernel` and as `retnet_hf.gla_kernel`."""
    try:
        from retnet_hf.gla_kernel import HeadGate  # canonical class used by modeling_retnet
    except Exception:                                             # noqa: BLE001
        try:
            from .gla_kernel import HeadGate  # type: ignore
        except Exception:                                         # noqa: BLE001
            from scripts.repair.gla_kernel import HeadGate
    return HeadGate


def _gate_classes() -> tuple:
    """Both copies of HeadGate (scripts/repair and retnet_hf) are valid identities for isinstance."""
    classes = []
    for getter in (lambda: __import__("retnet_hf.gla_kernel", fromlist=["HeadGate"]).HeadGate,
                   _kernel_cls,
                   lambda: __import__("scripts.repair.gla_kernel",
                                      fromlist=["HeadGate"]).HeadGate):
        try:
            c = getter()
        except Exception:                                         # noqa: BLE001
            continue
        if c not in classes:
            classes.append(c)
    return tuple(classes)


def pin_gates_fp32(model):
    """Re-export of the conversion helper: keep HeadGate params fp32 after a bf16 model load.

    Call this **immediately after** `from_pretrained(model_dir)` in train.py (P8.2): the converted
    checkpoint's gate tensors are fp32 on disk, but `from_pretrained(dtype=torch.bfloat16)` casts every
    parameter to bf16, which would give the 3 % mask error (B2) and break the function-preserving start.
    """
    classes = _gate_classes()
    for m in model.modules():
        if isinstance(m, classes):
            m.float()
    return sum(p.numel() for m in model.modules() if isinstance(m, classes)
               for p in m.parameters())


def assert_gates_fp32(model) -> int:
    """Step-1 pre-spend assert: every gate parameter is fp32; returns the gate param count (229,240)."""
    classes = _gate_classes()
    gates = [m for m in model.modules() if isinstance(m, classes)]
    assert gates, ("no HeadGate submodules on the model - P8.1 config/gla_rank or attach_gates "
                   "missing; the evaluator/trainer would silently run the scalar model")
    bad = [(n, p.dtype) for g in gates for n, p in g.named_parameters() if p.dtype != torch.float32]
    assert not bad, f"gates not fp32 on the training path: {bad[:3]}"
    return sum(p.numel() for g in gates for p in g.parameters())


def reload_gates_fp32(model, model_dir: str):
    """Reload the fp32 gate tensors from the checkpoint file after a bf16 `from_pretrained`.

    `from_pretrained(dtype=torch.bfloat16)` builds the core bf16 but also round-trips the gate tensors
    through bf16 (7 mantissa bits) — that would break the function-preserving `b=log gamma` start by
    ~1e-2 relative. The saved gates are fp32, so we load them back **before** pinning (load-before-pin)
    and assert. This is exact on transformers 4.57.6 (the version pinned for the instance); on other
    versions the same load-order rule applies as long as `from_pretrained` accepts `dtype=`.
    """
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    d = Path(model_dir)
    files = [d / "model.safetensors"]
    if not files[0].exists():
        files = sorted(d.glob("*.safetensors"))
    sd = {}
    for f in files:
        sd.update(load_file(str(f)))
    gate_sd = {k: v.float() for k, v in sd.items() if ".gate." in k}
    if gate_sd:
        model.load_state_dict(gate_sd, strict=False)
    pin_gates_fp32(model)
    assert_gates_fp32(model)
    from pathlib import Path as _P
    idx = _P(model_dir) / "gla_index.json"
    if idx.exists():
        meta = json.loads(idx.read_text(encoding="utf-8"))
        print(f"[gla] reloaded fp32 gates from {model_dir}: "
              f"{meta.get('gate_params')} params, layers={meta.get('layers')}", flush=True)
    return model


def load_model_for_gla(model_dir: str, dtype=torch.bfloat16, device: str = "cpu"):
    """Training-path loader: native P8.1 build + exact fp32 gate reload + pin/assert."""
    from retnet_hf import RetNetForCausalLM
    m = RetNetForCausalLM.from_pretrained(str(model_dir), dtype=dtype)
    reload_gates_fp32(m, model_dir)
    return m.to(device) if device != "cpu" else m


def gates_of(model):
    """All HeadGate submodules (for callbacks/tests)."""
    classes = _gate_classes()
    return [m for m in model.modules() if isinstance(m, classes)]


class GateStatCheck(TrainerCallback):
    """GC1 callback: at steps 152/305 (10/20 M) log |median Δb| and max bias-level decay, hard-fail
    outside the GC1 bounds (`|median Δb| <= 0.05`, decay bound **relative to init**:
    `dec_max <= max(0.999, init_dec_max + 0.002)`). The relative bound exists because the repaired
    C-end checkpoint uses `--gamma-heads design`: revived heads have γ≈0.999992…0.999999, so their
    init decay is already >0.999 and an absolute bound would false-fail at step 152 with zero drift. Bind the trainer (4.57 passes
    no kwargs to callbacks) or construct with `trainer=`."""

    def __init__(self, gates, steps=(152, 305), max_delta_b=0.05, max_decay=0.999, trainer=None):
        self.gates = list(gates)
        assert self.gates, "GateStatCheck: no gates supplied"
        self.steps = set(int(s) for s in steps)
        self.max_delta_b, self.max_decay = float(max_delta_b), float(max_decay)
        self.trainer = trainer
        self.init_b = [g.w2.bias.detach().float().clone() for g in self.gates]
        # design-γ heads start near 1: the decay bound is relative to each gate's init
        self.init_dec = [float(torch.exp(b.clamp(max=0)).max()) for b in self.init_b]

    def bind(self, trainer):
        self.trainer = trainer
        return self

    def on_step_end(self, args, state, control, **kw):
        step = int(getattr(state, "global_step", -1))
        if step not in self.steps:
            return
        meds, decs = [], []
        for g, b0, d0 in zip(self.gates, self.init_b, self.init_dec):
            b = g.w2.bias.detach().float()
            med = float((b - b0).abs().median())
            dec = float(torch.exp(b.clamp(max=0)).max())
            meds.append(med)
            decs.append(dec)
            allowed = max(self.max_decay, d0 + 0.002)   # design-γ heads exempt from absolute 0.999
            assert dec <= allowed, (
                f"GC1 fail at step {step}: decay={dec:.6f} > allowed {allowed:.6f} "
                f"(init decay {d0:.6f}); a head's decay drifted upward")
        med_max, dec_max = max(meds), max(decs)
        print(f"[GC1] step {step}: max|medianΔb|={med_max:.5f} "
              f"max bias-decay={dec_max:.5f} ({len(self.gates)} gates)")
        assert med_max <= self.max_delta_b, (
            f"GC1 fail at step {step}: |median Δb|={med_max:.4f} > {self.max_delta_b} (silent γ-reset)")
        # absolute decay assertion handled per gate above (relative to init)


def selftest() -> int:
    m = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False))
    # fake gate params on the model (temporary attribute is enough for id-based grouping)
    from scripts.repair.gla_kernel import HeadGate
    gate = HeadGate(8, 2, rank=4)
    m.add_module("gate", gate)
    for step, plan_lr, core_lr, core_exp, gate_exp in (
            (1, 5e-6, 0.0, 0.0, 2e-4), (3, 5e-6, 0.0, 0.0, 2e-4),
            (764, 5e-6, 5e-6, 5e-6, 2e-4), (1526, 2e-6, 2e-6, 2e-6, 1e-4)):
        groups = build_param_groups(m, weight_decay=0.1, gate_lr=gate_exp, core_lr=core_lr)
        opt = torch.optim.SGD(groups, lr=0.0)
        eff = apply_lr_abs(opt, plan_lr)
        by_role = {g.get("gla_role"): e for g, e in zip(opt.param_groups, eff)}
        assert abs(by_role["gate"] - gate_exp) < 1e-12, (step, eff)
        for role in ("core_decay", "core_no_decay"):
            if role in by_role:
                assert abs(by_role[role] - core_exp) < 1e-12, (step, role, eff)
    # freeze callback without kwargs, bound trainer
    gate_ids = {id(p) for n, p in m.named_parameters() if _is_gate_name(n)}
    trainer = type("T", (), {"optimizer": opt})()
    cb = FreezeCoreUntil(763, gate_ids).bind(trainer)
    import types
    cb.on_step_begin(None, types.SimpleNamespace(global_step=0), None)
    assert opt.param_groups[0]["lr_mult"] == 0.0
    cb.on_step_begin(None, types.SimpleNamespace(global_step=800), None)
    assert opt.param_groups[0]["lr_mult"] == 1.0
    # GateStatCheck: pass at init, fail on a simulated γ-reset
    cb = GateStatCheck(gates_of(m), steps=(2,))
    cb.on_step_end(None, types.SimpleNamespace(global_step=2), None)          # no kwargs, pass
    with torch.no_grad():
        gates_of(m)[0].w2.bias.add_(0.2)                                      # silent drift
    try:
        cb.on_step_end(None, types.SimpleNamespace(global_step=2), None)
        raise SystemExit("GateStatCheck did not fail on a 0.2 bias drift")
    except AssertionError:
        pass
    # env-based per-rung LRs
    os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = "0", "2e-4"
    assert resolve_lrs({"core_lr": 5e-6, "gate_lr": 1e-4}) == (0.0, 2e-4)
    os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"] = "2e-6", "1e-4"
    assert resolve_lrs({"core_lr": 0, "gate_lr": 2e-4}) == (2e-6, 1e-4)
    del os.environ["GLA_CORE_LR"], os.environ["GLA_GATE_LR"]
    print("[selftest] absolute gate LR + freeze-callback-no-kwargs + GateStatCheck + rung env LRs OK")
    return 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    print(__doc__)
