"""Round-4 doc/code consistency checks: every finding F-01..F-09 plus the conditions."""
import json
import re
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))
from retnet_hf.plan import parse_plan

DOCS = {p.name: p.read_text(encoding="utf-8") for p in (SNAP / "docs").glob("*.md")}
README = (SNAP / "README.md").read_text(encoding="utf-8")
TASKS = SNAP / "configs" / "tasks"

# F-01: exactly one current test count, and it is 120/4.
for name in ("00_error_table.md", "00F1_fix_matrix.md", "02_resume_plan_220cny.md"):
    assert "120 passed" in DOCS[name], (name, "missing 120 passed")
assert "120 passed" in README
for name, text in list(DOCS.items()) + [("README", README)]:
    for m in re.finditer(r"(\d+)\s+passed", text):
        assert int(m.group(1)) == 120, (name, m.group(0))

# F-02: four gates, no five.
assert "four gates" in README and "five gates" not in README
assert "four gates" in DOCS["02_resume_plan_220cny.md"]
assert not re.search(r"\bG3\b", DOCS["02_resume_plan_220cny.md"])

# F-03: measured dead-parameter count everywhere except historical logs.
for name in ("00_error_table.md", "00F1_fix_matrix.md", "02_resume_plan_220cny.md",
             "03_architecture_changes.md", "04_math_and_loss.md"):
    text = DOCS[name]
    assert "338,120,704" not in text and "67.06%" not in text, (name, "stale dead count")
    assert "338,196,736" in text, (name, "missing measured dead count")

# F-04: implemented xPos exponent in both docs.
assert "10000^{-i/(K/2-1)}" in DOCS["04_math_and_loss.md"]
assert "i/(key_dim/2 - 1)" in DOCS["03_architecture_changes.md"]
assert "linspace" in DOCS["04_math_and_loss.md"] and "linspace" in DOCS["03_architecture_changes.md"]

# F-05: shipped configs, no bare tasks/ paths, plan paths resolve from code cwd.
for name in ("v22_a1", "v22_a2", "v22_b", "v22_p6"):
    cfg = json.loads((TASKS / f"{name}.json").read_text(encoding="utf-8"))
    assert (SNAP / "code" / cfg["plan"]).resolve().is_file(), (name, cfg["plan"])
for name, text in list(DOCS.items()) + [("README", README)]:
    assert not re.search(r"(?<!configs/)\btasks/", text.replace("../configs/tasks/", "")), (name, "bare tasks/ path")

# F-06/F-09: run-set totals and plan version.
totals = {}
for name in ("v22_a1", "v22_a2", "v22_b", "v22_p6"):
    plan = parse_plan(json.loads((TASKS / f"plan_{name}.json").read_text(encoding="utf-8")))
    assert plan.plan_version == 3, (name, plan.plan_version)
    totals[name] = plan.total_steps
assert totals == {"v22_a1": 7629, "v22_a2": 3815, "v22_b": 57983, "v22_p6": 1526}, totals
assert sum(totals.values()) == 70953
assert "70,953" in DOCS["02_resume_plan_220cny.md"]
assert "57,983" in DOCS["02_resume_plan_220cny.md"]
assert "plan_version\": 3" in DOCS["02_resume_plan_220cny.md"]

# F-07: ctx renumbering is stated.
assert "renumbered from position 0" in DOCS["02_resume_plan_220cny.md"]

# F-08: optimizer qualification.
assert "adamw_torch" in DOCS["04_math_and_loss.md"]
assert "configs/tasks/v21_resume.json" in DOCS["04_math_and_loss.md"]

# Conditions: historical numbers marked.
assert "first-draft records" in DOCS["03_architecture_changes.md"]
assert "first-draft training-log records" in DOCS["03_architecture_changes.md"]

print("ALL ROUND-4 DOC CHECKS PASS")
print("plan totals:", totals, "total:", sum(totals.values()))
