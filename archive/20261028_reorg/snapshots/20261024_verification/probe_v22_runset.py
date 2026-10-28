"""Validate the shipped v22 run set: plan schema, step totals, dry-run flags, chaining."""
import json
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))
sys.path.insert(0, str(SNAP / "code" / "scripts"))

from retnet_hf.plan import parse_plan
import run_task

TASKS = ["v22_a1", "v22_a2", "v22_b", "v22_p6"]
PLANS = {
    "v22_a1": [7629],
    "v22_a2": [3815],
    "v22_b": [30518, 19836, 7629],
    "v22_p6": [1526],
}
total = 0
for name in TASKS:
    task_p = SNAP / "configs" / "tasks" / f"{name}.json"
    cfg = json.loads(task_p.read_text(encoding="utf-8"))
    plan_p = (SNAP / "code" / cfg["plan"]).resolve()
    assert plan_p.is_file(), f"{name}: plan not found from code cwd: {cfg['plan']}"
    plan = parse_plan(json.loads(plan_p.read_text(encoding="utf-8")), plan_p)
    assert [s.steps for s in plan.stages] == PLANS[name], (name, plan.stages)
    total += plan.total_steps
    merged = {**run_task.DEFAULTS, **cfg}
    merged["plan"] = str(plan_p)
    cmd = run_task.build_cmd_full(merged)
    flags = [x for x in cmd if x.startswith("--")]
    assert "--allow_dead_params" in flags, name
    assert "--decay_1d" not in flags, name
    assert cmd[cmd.index("--save_total_limit") + 1] == "4", name
    assert cmd[cmd.index("--eval_batch_mult") + 1] == "2", name
    assert "--optim" not in flags, name
    print(f"{name}: plan={plan_p.name} stages={[s.name for s in plan.stages]} "
          f"steps={plan.total_steps} lr={plan.lr_peak:.1e}->{plan.lr_min:.1e} "
          f"warmup={plan.warmup} model_dir={cfg['model_dir']} -> {cfg['output_dir']}")
print("run-set total:", total)
assert total == 70953, total
print("RUN SET OK")
