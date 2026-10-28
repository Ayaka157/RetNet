"""F-10 + P4 acceptance in the audited tree: one cwd, every run-set path prefixed."""
import json
import re
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))
from retnet_hf.plan import parse_plan

TASKS = ("v22_a1", "v22_a2", "v22_b", "v22_p6")
for t in TASKS:
    cfg = json.loads((SNAP / "configs" / "tasks" / f"{t}.json").read_text(encoding="utf-8"))
    assert cfg["model_dir"].startswith("../checkpoints/"), (t, "model_dir", cfg["model_dir"])
    assert cfg["output_dir"].startswith("../checkpoints/"), (t, "output_dir", cfg["output_dir"])
    assert cfg["plan"].startswith("../configs/tasks/"), (t, "plan", cfg["plan"])
    plan = json.loads((SNAP / "configs" / "tasks" / f"plan_{t}.json").read_text(encoding="utf-8"))
    for s in plan["stages"]:
        assert s["data_dir"].startswith("../data_cache/"), (t, s["name"], s["data_dir"])
    assert plan["val_dir"].startswith("../data_cache/"), (t, "val_dir", plan["val_dir"])
    parse_plan(plan)

hist = json.loads((SNAP / "configs" / "tasks" / "v21_resume.json").read_text(encoding="utf-8"))
assert hist["plan"] == "../configs/tasks/plan_ddp2.json", hist["plan"]

doc = (SNAP / "docs" / "02_resume_plan_220cny.md").read_text(encoding="utf-8")
assert doc.count("cd code") == 1 and "from the repository root, `cd code` once" in doc, doc.count("cd code")
bare = []
for i, ln in enumerate(doc.splitlines(), 1):
    if ln.lstrip().startswith(">"):
        continue
    if re.search(r"(?<!\.\./)\b(data_cache|checkpoints|logs)/", ln):
        bare.append((i, ln.strip()))
assert not bare, bare

assert "3.19e-6" in doc and "3.1851e-6" in doc and "3.17e-6" not in doc
assert "../checkpoints/retnet_500m_v21_export" in doc
assert "../data_cache/val_pack" in doc
assert "python scripts/eval_holdout.py --model ..\\checkpoints\\retnet_500m_v22_a1" in doc
assert '--val-glob "../data_cache/val_pack/*.npy"' in doc
assert "--out ..\\logs\\holdout_eval.jsonl" in doc

architecture = (SNAP / "docs" / "03_architecture_changes.md").read_text(encoding="utf-8")
assert "At `key_dim=2` the `linspace` has a single step" in architecture

readme = (SNAP / "README.md").read_text(encoding="utf-8")
for fact in ("2× RTX Pro6000", "¥13.97/h", "1× RTX 3090", "¥1.48/h",
             "RTX 4090 (Laptop)", "No-GPU startup", "¥0.10/h"):
    assert fact in readme, fact
assert "comparison only" in readme

print("F-10 / P4 DOC+CONFIG CHECKS PASS")
