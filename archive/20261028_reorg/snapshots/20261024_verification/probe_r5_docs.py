"""Round-5 acceptance: docs/02 JSON blocks equal the shipped configs; paths/LRs/hardware facts."""
import json
import re
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))
from retnet_hf.plan import parse_plan

doc = (SNAP / "docs" / "02_resume_plan_220cny.md").read_text(encoding="utf-8")
blocks = re.findall(r"```json\n(.*?)\n```", doc, re.S)
print("json blocks:", len(blocks))
objs = [json.loads(b) for b in blocks]
plan_obj = next(o for o in objs if o.get("plan_version") == 3 and len(o.get("stages", [])) == 3)
task_obj = next(o for o in objs if o.get("name") == "v22_a1")
shipped_plan = json.loads((SNAP / "configs/tasks/plan_v22_b.json").read_text(encoding="utf-8"))
shipped_task = json.loads((SNAP / "configs/tasks/v22_a1.json").read_text(encoding="utf-8"))
assert plan_obj == shipped_plan, (plan_obj, shipped_plan)
assert task_obj == shipped_task, (task_obj, shipped_task)
plan = parse_plan(shipped_plan)
assert plan.total_steps == 57983
assert abs(plan.lr_at(30518) - 1.4897270149448015e-05) < 1e-15
assert abs(plan.lr_at(50354) - 3.1851054676272455e-06) < 1e-15
assert "1.4897e-5" in doc and "3.1851e-6" in doc
assert "3.19e-6" in doc and "3.17e-6" not in doc

assert "2× RTX Pro6000" in doc and "¥13.97/h" in doc and "No-GPU startup" in doc
assert "used by this plan" in doc

old = (SNAP / "configs/tasks/v21_resume.json").read_text(encoding="utf-8")
assert '"plan": "../configs/tasks/plan_ddp2.json"' in old
assert '"model_dir": "checkpoints/' in old  # historical, comparison-only (stated in docs/README)

readme = (SNAP / "README.md").read_text(encoding="utf-8")
assert "comparison only" in readme
assert "Working directory for `docs/02`" in readme
assert "2× RTX Pro6000" in readme and "¥13.97/h" in readme
print("ROUND-5 DOC/CONFIG CHECKS PASS")
