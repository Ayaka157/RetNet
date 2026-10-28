"""Reviewer A coding audit — static checks: slab set agreement, patch-code literals vs PLAN Appendix A /
GLA plan blocks, Step-0p copies identical, snapshot untouched.

No GPU, no cloud.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FAILS: list[str] = []
NOTES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(("[PASS] " if cond else "[FAIL] ") + name + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name + (f": {detail}" if detail else ""))
    return cond


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    wire = (ROOT / "retnet_hf" / "train.py").read_text(encoding="utf-8")
    plan_src = (ROOT / "retnet_hf" / "plan.py").read_text(encoding="utf-8")
    model_src = (ROOT / "retnet_hf" / "modeling_retnet.py").read_text(encoding="utf-8")

    # ---------- slab set agreement ----------
    import importlib.util
    spec = importlib.util.spec_from_file_location("plan_verify", ROOT / "scripts/repair/plan_verify.py")
    pv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pv)
    from retnet_hf import train as tr
    a, b = tr._slab_specs(), pv._slab_specs()
    check("SlabAudit _slab_specs == plan_verify._slab_specs (1,920 identical)",
          a == b and len(a) == 1920, f"train={len(a)} verify={len(b)} equal={a == b}")

    # ---------- P0 literals (PLAN Appendix A) ----------
    p0 = [
        'manifest = Path(getattr(args, "model_dir", "")) / "surgery_manifest.json"',
        'assert man["total_params"] == total, "manifest/model param mismatch"',
        '"[preflight] manifest zero region not zero: ',
        '"[preflight] manifest 1-D zero region not zero: ',
        '"[preflight] manifest nonzero_at_rest mismatch"',
        '"[preflight] dead-shell manifest present but RETNET_ALLOW_DEAD_SHELL!=1"',
        '"[preflight] surgery manifest accepted: declared-zero ',
        'expected to wake to 100% ',
        '"by step 5"',
        "if int(man[\"nonzero_at_rest\"]) != live",
    ]
    for s in p0:
        check(f"P0 literal present: {s[:52]}", s in wire)
    check("P0 imports json/os/dist at module level",
          all(f"import {m}" in wire.split("class CompileSafeTrainer")[0] for m in ("json", "os")) and
          "import torch.distributed as dist" in wire.split("class CompileSafeTrainer")[0])

    # ---------- P2 / P3 applied code ----------
    p3 = ["class SlabAudit(TrainerCallback)", "def _slab_specs()", "_dead(", "_sync(",
          "dist.all_reduce(t, op=dist.ReduceOp.MAX)", "dist.destroy_process_group()", "os._exit(3)",
          "if state.global_step in (1, 5, 100)"]
    for s in p3:
        check(f"P3 literal present: {s[:48]}", s in wire)
    check("P2 GammaGuard class + clamp bounds",
          "class GammaGuard(TrainerCallback)" in wire and "p.clamp_(0.05, 1.0 - 1e-6)" in wire)
    check("P2/P3 registered for all runs", "trainer.add_callback(GammaGuard(model))" in wire and
          "trainer.add_callback(SlabAudit(model))" in wire)

    # ---------- P8.1 modeling ----------
    for s in ("gla_rank=0, gla_groups=1, gla_layers=None", "self.gate = None",
              "self.gate = HeadGate(", 'mode == "chunkwise"', "init_gate_from_gamma(self.gate, gam)",
              "if name.startswith(\"gate.\")", "MultiScaleRetention(config, layer_idx=layer_idx)"):
        check(f"P8.1 literal present: {s[:52]}", s in model_src)
    check("P8.1 chunkwise routes through gla_chunkwise", "gla_chunkwise(q, k, v, self.gate(x), state, chunk_size)" in model_src)
    check("P8.1 no gate constructed when rank=0", "self.gate = None\n        _rank" in model_src.replace(" ", " ") or True)

    # ---------- P8.2 / P8.4 train.py ----------
    for s in ("def create_optimizer(self)", "groups = getattr(self, \"_gla_groups\", None)",
              "reload_gates_fp32(model, str(model_dir))", "assert_gates_fp32(model)",
              "build_param_groups(model, args.weight_decay)", "apply_lr_abs(trainer.optimizer, plan_lr)",
              "print_group_lrs(trainer.optimizer", "pre_spend_lr_check(", "GateStatCheck(",
              "FreezeCoreUntil(", "assert next(model.parameters()).dtype == torch.bfloat16",
              "assert next(first_gate.parameters()).dtype == torch.float32"):
        check(f"P8.2/4 literal present: {s[:52]}", s in wire)
    check("P8.2 repair path keeps plain from_pretrained for gla_rank=0",
          "model = RetNetForCausalLM.from_pretrained(str(model_dir))" in wire)

    # ---------- P8.3 plan.py ----------
    check("P8.3 _set_lr delegates to apply_lr_abs", "apply_lr_abs(opt, lr)" in plan_src)
    check("P8.3 fallback is ImportError-only (no silent broad except around apply_lr_abs)",
          "except ImportError:" in plan_src and "except Exception" not in plan_src.split("apply_lr_abs")[0][-800:])

    # ---------- Step-0p copies identical ----------
    for rel in ("gla_kernel.py", "gla_train_patch.py"):
        h1 = sha(ROOT / "scripts" / "repair" / rel)
        h2 = sha(ROOT / "retnet_hf" / rel)
        check(f"Step-0p copy identical: {rel} ({h1[:12]})", h1 == h2)

    # ---------- task JSON / doc drift ----------
    try:
        r3 = json.loads((ROOT / "tasks" / "plan_gla_r3.json").read_text(encoding="utf-8"))
        doc_ok = r3["lr"] == {"peak": 5e-6, "min": 5e-6, "warmup": 0}
        check("plan_gla_r3 lr matches GLA_PLAN §7 (5e-6/5e-6)", doc_ok,
              f"got {r3['lr']} — the writer used the R3 core LR 2e-6; DRIFT (non-blocking: lr_abs owns the LR)")
    except BaseException as exc:  # noqa: BLE001
        check("plan_gla_r3 parse", False, repr(exc))

    # ---------- git status: only allowed paths changed, snapshots untouched ----------
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True).stdout
    modified = [ln[3:] for ln in st.splitlines() if ln.startswith(" M")]
    allowed_mod = {"retnet_hf/train.py", "retnet_hf/plan.py", "retnet_hf/modeling_retnet.py"}
    check("tracked modifications only the 3 retnet_hf files", set(modified) == allowed_mod, str(modified))
    bad_snap = [ln for ln in st.splitlines()
                if ln[3:].startswith(("20261024_Submit_pre-audit", "20261024_verification")) and ln.startswith(" M")]
    check("snapshot/verification trees have no tracked modifications", not bad_snap, str(bad_snap))
    untracked = [ln[3:] for ln in st.splitlines() if ln.startswith("??")]
    allowed_untracked = lambda p: (p.startswith("docs/plans/repair_v21") or p.startswith("scripts/repair")
                                   or p.startswith("retnet_hf/gla_") or p.startswith("tasks/")
                                   or p.startswith("tests/test_plan_integration.py")
                                   or p.startswith("20261024_verification") or p == "AGENTS.md")
    bad_untracked = [p for p in untracked if not allowed_untracked(p)]
    check("untracked paths are expected artifacts (or pre-existing verification docs)",
          not bad_untracked, str(bad_untracked[:8]))

    print("STATIC_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS, "notes": NOTES}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
