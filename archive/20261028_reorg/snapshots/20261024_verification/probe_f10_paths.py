"""F-10 acceptance: every printed path resolves from `code/` in a deployment-shaped root.

Layout simulated here:
    <root>/code          (a real copy, so Path(__file__).resolve() stays inside the root)
    <root>/configs       (copy)
    <root>/checkpoints   (junction to the real checkpoints)
    <root>/data_cache    (real dir; pretrain_v2 junction; rescue_* and val_pack dirs)
    <root>/logs          (real dir)

The snapshot itself keeps data at the repository root, so `../` is the deployment convention.
"""
import glob
import json
import os
import shutil
import sys
from pathlib import Path

VER = Path(r"E:\Workspaces\RetNet\20261024_verification")
SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
ROOT = Path(r"E:\Workspaces\RetNet")
DEPLOY = VER / "_deploy"

if DEPLOY.exists():
    shutil.rmtree(DEPLOY)
(DEPLOY / "data_cache").mkdir(parents=True)
(DEPLOY / "logs").mkdir()
shutil.copytree(SNAP / "code", DEPLOY / "code",
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
shutil.copytree(SNAP / "configs", DEPLOY / "configs",
                ignore=shutil.ignore_patterns("__pycache__"))

os.system(f'cmd /c mklink /J "{DEPLOY / "checkpoints"}" "{ROOT / "checkpoints"}" >nul')
os.system(f'cmd /c mklink /J "{DEPLOY / "data_cache" / "pretrain_v2"}" '
          f'"{ROOT / "data_cache" / "pretrain_v2"}" >nul')
for name in ("rescue_m1", "rescue_m2", "rescue_m3", "val_pack", "chat_pack_v13"):
    (DEPLOY / "data_cache" / name).mkdir()
import numpy as np
np.save(DEPLOY / "data_cache" / "val_pack" / "val_00000.npy",
        np.zeros(64, dtype=np.int16))

os.chdir(DEPLOY / "code")
sys.path.insert(0, ".")
import run_task                      # noqa: E402
from retnet_hf.plan import parse_plan  # noqa: E402

eval_root = Path("scripts/eval_holdout.py").resolve().parent.parent
print("cwd:", Path.cwd())
print("eval ROOT:", eval_root)

for task in ("v22_a1", "v22_a2", "v22_b", "v22_p6"):
    cfg = run_task.load_config(f"../configs/tasks/{task}.json")
    model = Path(cfg["model_dir"])
    out = Path(cfg["output_dir"])
    plan_p = Path(cfg["plan"])
    # A1's input exists; A2/B/P6 consume the previous run's output directory, which
    # does not exist until that run has trained. The parent must exist either way.
    model_is_input = model.is_dir()
    model_is_chained = model.parent.is_dir() and model.name.startswith("retnet_500m_v22_")
    assert model_is_input or model_is_chained, (task, "model", model.resolve())
    assert out.parent.is_dir(), (task, "output parent", out.resolve())
    assert plan_p.is_file(), (task, "plan", plan_p.resolve())
    plan = parse_plan(json.loads(plan_p.read_text(encoding="utf-8")), plan_p)
    dirs = [s.resolved_dir() for s in plan.stages]
    val = plan.resolved_val_dir()
    for d in dirs + [val]:
        assert d.is_dir(), (task, "plan dir", d)
    assert eval_root.joinpath("../data_cache/val_pack").resolve().is_dir()
    assert glob.glob(str(eval_root / "../data_cache/val_pack/*.npy"))
    assert eval_root.joinpath("../logs").resolve().is_dir()
    print(f"{task}: model={model} ({'input' if model_is_input else 'chained output'}) "
          f"out_parent={out.parent} plan={plan_p} "
          f"data={[str(d) for d in dirs]} val={val}")

# The P1 baseline command (appendix step 5) uses these two paths.
assert Path("../checkpoints/retnet_500m_v21_export").is_dir()
assert glob.glob(str(eval_root / "../data_cache/val_pack/*.npy"))
print("P1 paths OK")
print("F-10 DEPLOYMENT-LAYOUT CHECK PASS")
