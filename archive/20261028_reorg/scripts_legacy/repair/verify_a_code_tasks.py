"""Reviewer A coding audit — task/plan JSONs: parse with the real loaders, check exact content and
step sums against the approved plans (85,000 / 4,000 / 3x763).

Docs of record: PLAN.md §6.4/§8.8, GLA_PLAN.md §4/§7. No GPU, no cloud.
"""
from __future__ import annotations

import json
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


def eq_subset(name: str, got: dict, want: dict) -> None:
    bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    check(name, not bad, f"mismatch {list(bad.items())[:6]}")
    extra = [k for k in got if k not in want and k not in DEFAULTS_ALLOWED]
    if extra:
        NOTES.append(f"{name}: extra keys {extra}")


DEFAULTS_ALLOWED = {"train_script", "data_dir", "max_steps", "notes"}

TASK_COMMON = {
    "nproc": 2, "master_port": 29500, "precision": "bf16", "mode": "chunkwise",
    "chunk_size": 128, "batch_size": 16, "grad_accum": 1, "dataloader_workers": 0,
    "optim": "adamw_bnb_8bit", "grad_checkpoint": False, "compile": True,
    "compile_mode": "max-autotune-no-cudagraphs", "fast_chunkwise": True,
    "eval_batch_mult": 2, "seed": 1234, "resume": False, "auto_restart_max": 0,
    "restart_wait_min": 3,
}

EXPECT = {
    "tasks/repair_v21_r1.json": {
        **TASK_COMMON, "name": "repair_v21_r1",
        "model_dir": "checkpoints/repair_v21/revived_g1",
        "output_dir": "checkpoints/repair_v21/run1", "plan": "tasks/plan_repair_r1.json",
        "save_total_limit": 4,
    },
    "tasks/repair_v21_r2.json": {
        **TASK_COMMON, "name": "repair_v21_r2",
        "model_dir": "checkpoints/repair_v21/run2_start",
        "output_dir": "checkpoints/repair_v21/run2", "plan": "tasks/plan_repair_r2.json",
        "save_total_limit": 4,
    },
    "tasks/repair_p05_rev.json": {
        **TASK_COMMON, "name": "repair_p05_rev",
        "model_dir": "checkpoints/repair_v21/revived_g1",
        "output_dir": "checkpoints/repair_v21/p05_rev", "plan": "tasks/plan_p05.json",
        "save_total_limit": 1,
    },
    "tasks/repair_p05_ctl.json": {
        **TASK_COMMON, "name": "repair_p05_ctl",
        "model_dir": "checkpoints/retnet_500m_v21_export",
        "output_dir": "checkpoints/repair_v21/p05_ctl", "plan": "tasks/plan_p05.json",
        "save_total_limit": 1,
    },
}

PLANS = {
    "tasks/plan_repair_r1.json": {
        "plan_version": 1, "seq_len": 2048, "min_free_gb": 30,
        "stages": [
            {"name": "heal", "data_dir": "data_cache/repair_main", "mode": "flat",
             "steps": 14000, "gc": False, "min_shards": 46},
            {"name": "main", "data_dir": "data_cache/repair_main", "mode": "flat",
             "steps": 40000, "gc": False, "min_shards": 46},
        ],
        "lr": {"peak": 1e-4, "min": 3.5e-5, "warmup": 300},
        "save_steps": 2000, "eval_steps": 2000, "val_dir": "data_cache/val_pack",
    },
    "tasks/plan_repair_r2.json": {
        "plan_version": 1, "seq_len": 2048, "min_free_gb": 30,
        "stages": [
            {"name": "anneal", "data_dir": "data_cache/repair_anneal", "mode": "flat",
             "steps": 22000, "gc": False, "min_shards": 30},
            {"name": "chat_sft", "data_dir": "data_cache/chat_pack_v13", "mode": "packed",
             "steps": 5000, "gc": False},
        ],
        "lr": {"peak": 3.5e-5, "min": 1e-5, "warmup": 100},
        "save_steps": 2000, "eval_steps": 2000, "val_dir": "data_cache/val_pack",
    },
    "tasks/plan_p05.json": {
        "plan_version": 1, "seq_len": 2048, "min_free_gb": 30,
        "stages": [
            {"name": None, "data_dir": "data_cache/repair_main", "mode": "flat",
             "steps": 2000, "gc": False, "min_shards": 46},
        ],
        "lr": {"peak": 9.9e-5, "min": 9.9e-5, "warmup": 300},
        "save_steps": 2000, "eval_steps": 2000, "val_dir": "data_cache/val_pack",
    },
}

GLA_TASK_BASE = {
    **TASK_COMMON, "nproc": 2, "precision": "bf16", "mode": "chunkwise",
    "optim": "adamw_bnb_8bit", "save_total_limit": 3,
}
GLA_EXPECT = {
    "tasks/gla_r1.json": {**GLA_TASK_BASE, "name": "gla_r1",
        "model_dir": "checkpoints/retnet_500m_repair_heldout_gla",
        "output_dir": "checkpoints/repair_v21/gla_r1", "plan": "tasks/plan_gla_r1.json",
        "core_lr": 0.0, "gate_lr": 2e-4},
    "tasks/gla_r2.json": {**GLA_TASK_BASE, "name": "gla_r2",
        "model_dir": "checkpoints/repair_v21/gla_r1",
        "output_dir": "checkpoints/repair_v21/gla_r2", "plan": "tasks/plan_gla_r2.json",
        "core_lr": 5e-6, "gate_lr": 2e-4},
    "tasks/gla_r3.json": {**GLA_TASK_BASE, "name": "gla_r3",
        "model_dir": "checkpoints/repair_v21/gla_r2",
        "output_dir": "checkpoints/repair_v21/gla_r3", "plan": "tasks/plan_gla_r3.json",
        "core_lr": 2e-6, "gate_lr": 1e-4},
}
GLA_PLAN_BASE = {
    "plan_version": 1, "seq_len": 2048, "min_free_gb": 30,
    "save_steps": 763, "eval_steps": 763, "val_dir": "data_cache/val_pack",
    "lr": {"peak": 5e-6, "min": 5e-6, "warmup": 0},
}


def main() -> int:
    from run_task import load_config
    from retnet_hf.plan import parse_plan

    for rel, want in {**EXPECT, **GLA_EXPECT}.items():
        p = ROOT / rel
        if not check(f"{rel} exists", p.exists()):
            continue
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            check(f"{rel} parses", False, repr(exc))
            continue
        check(f"{rel} parses", True)
        try:
            merged = load_config(str(p))
            check(f"{rel} run_task.load_config", True)
        except Exception as exc:  # noqa: BLE001
            merged = {}
            check(f"{rel} run_task.load_config", False, repr(exc))
        eq_subset(f"{rel} exact content", {k: cfg.get(k, merged.get(k)) for k in want}, want)
        planp = ROOT / str(cfg.get("plan", ""))
        check(f"{rel} plan path exists", planp.exists(), str(planp))

    for rel, want in {**PLANS, "gla_probe": None}.items():
        if want is None:
            continue
        p = ROOT / rel
        if not check(f"{rel} exists", p.exists()):
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            plan = parse_plan(raw, p)
            check(f"{rel} plan.parse_plan", True)
        except Exception as exc:  # noqa: BLE001
            check(f"{rel} plan.parse_plan", False, repr(exc))
            continue
        eq_subset(f"{rel} exact content", {k: raw.get(k) for k in want if k != "stages"}, {k: v for k, v in want.items() if k != "stages"})
        want_stages = want["stages"]
        got_stages = raw.get("stages", [])
        check(f"{rel} stage count", len(got_stages) == len(want_stages), f"{len(got_stages)} vs {len(want_stages)}")
        for i, wst in enumerate(want_stages):
            if i >= len(got_stages):
                break
            gst = got_stages[i]
            for k, v in wst.items():
                if k == "name" and v is None:
                    check(f"{rel} stage[{i}].name present", bool(gst.get("name")))
                else:
                    check(f"{rel} stage[{i}].{k}", gst.get(k) == v, f"{gst.get(k)!r} != {v!r}")
        check(f"{rel} total_steps", plan.total_steps == sum(s["steps"] for s in want_stages),
              f"{plan.total_steps}")

    # GLA rung plans (each its own 763-step JSON) + probe plan (100-step)
    for rel in ("tasks/plan_gla_r1.json", "tasks/plan_gla_r2.json", "tasks/plan_gla_r3.json"):
        p = ROOT / rel
        if not check(f"{rel} exists", p.exists()):
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            plan = parse_plan(raw, p)
        except Exception as exc:  # noqa: BLE001
            check(f"{rel} plan.parse_plan", False, repr(exc))
            continue
        check(f"{rel} parse", True)
        eq_subset(f"{rel} exact content", {k: raw.get(k) for k in GLA_PLAN_BASE}, GLA_PLAN_BASE)
        st = raw.get("stages", [])
        check(f"{rel} one stage", len(st) == 1, str(len(st)))
        if st:
            check(f"{rel} stage name", st[0].get("name") in ("gla_r1", "gla_r2", "gla_r3"), str(st[0].get("name")))
            check(f"{rel} data_dir", st[0].get("data_dir") == "data_cache/repair_anneal", str(st[0].get("data_dir")))
            check(f"{rel} 763 steps", st[0].get("steps") == 763, str(st[0].get("steps")))
            check(f"{rel} min_shards", st[0].get("min_shards") == 30, str(st[0].get("min_shards")))
        check(f"{rel} total_steps 763", plan.total_steps == 763, str(plan.total_steps))

    # probe task/plan (no exact doc content: verify it parses and is a 100-step plan)
    probe = ROOT / "tasks/gla_probe.json"
    if check("tasks/gla_probe.json exists", probe.exists()):
        try:
            cfg = json.loads(probe.read_text(encoding="utf-8"))
            load_config(str(probe))
            planp = ROOT / str(cfg.get("plan", "tasks/plan_gla_probe.json"))
            raw = json.loads(planp.read_text(encoding="utf-8"))
            plan = parse_plan(raw, planp)
            check("gla_probe plan is 100 steps", plan.total_steps == 100, str(plan.total_steps))
            check("gla_probe stage 100 steps", [s.steps for s in plan.stages] == [100], str([s.steps for s in plan.stages]))
        except Exception as exc:  # noqa: BLE001
            check("gla_probe parses", False, repr(exc))

    # budget arithmetic: 54,000 + 27,000 + 2 x 2,000 = 85,000; 3 x 763 = 2,289
    sums = {}
    for rel in ("tasks/plan_repair_r1.json", "tasks/plan_repair_r2.json", "tasks/plan_p05.json"):
        p = ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            sums[rel] = sum(int(s.get("steps", 0)) for s in raw.get("stages", []))
    r1, r2, p05 = sums.get("tasks/plan_repair_r1.json"), sums.get("tasks/plan_repair_r2.json"), sums.get("tasks/plan_p05.json")
    check("plan_repair_r1 = 54,000", r1 == 54000, str(r1))
    check("plan_repair_r2 = 27,000", r2 == 27000, str(r2))
    check("plan_p05 = 2,000 per arm (x2 = 4,000)", p05 == 2000, str(p05))
    if r1 and r2 and p05:
        check("repair + P0.5 budget = 85,000 steps", r1 + r2 + 2 * p05 == 85000, f"{r1 + r2 + 2 * p05}")
    print("TASK_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS, "notes": NOTES}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
