"""Round-6 F-10 deployment-layout check: every documented path resolves from code/."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\r6_root")
CODE = ROOT / "code"


def run_dry(task):
    p = subprocess.run([sys.executable, "run_task.py", "--config",
                        f"..\\configs\\tasks\\{task}.json", "--dry"],
                       cwd=CODE, capture_output=True, text=True, encoding="utf-8")
    cmd = ""
    for line in p.stdout.splitlines():
        if line.startswith("C:") or "train.py" in line:
            cmd = line
    return p.returncode, cmd


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ok = True
    print("ROOT", ROOT)
    for task in ("v22_a1", "v22_a2", "v22_b", "v22_p6"):
        rc, cmd = run_dry(task)
        print(f"\n== {task}: rc={rc}")
        if rc != 0:
            ok = False
            continue
        for flag in ("--model_dir", "--output_dir", "--plan"):
            m = re.search(re.escape(flag) + r" (\S+)", cmd)
            if not m:
                print("  MISSING", flag)
                ok = False
                continue
            val = m.group(1)
            path = Path(val).resolve() if Path(val).is_absolute() else (CODE / val).resolve()
            exists = path.exists()
            print(f"  {flag:14} {val:50} exists={exists}")
            ok = ok and exists
        # plan-resolved data/val dirs
        sys.path.insert(0, str(CODE))
        for mod in [m for m in list(sys.modules) if m.startswith("retnet_hf")]:
            del sys.modules[mod]
        from retnet_hf.plan import parse_plan  # noqa: E402
        cfg = json.loads((ROOT / "configs" / "tasks" / f"{task}.json").read_text(encoding="utf-8"))
        plan_path = (CODE / cfg["plan"]).resolve()
        plan = parse_plan(json.loads(plan_path.read_text(encoding="utf-8")))
        for st in plan.stages:
            d = st.resolved_dir()
            print(f"  data_dir       {st.data_dir:50} resolved={d.exists()}")
            ok = ok and d.exists()
        v = plan.resolved_val_dir()
        print(f"  val_dir        {plan.val_dir:50} resolved={v.exists()}")
        ok = ok and v.exists()

    # eval_holdout path conventions (model raw, val/out under ROOT)
    sys.path.insert(0, str(CODE / "scripts"))
    import eval_holdout as e
    print("\n== eval_holdout")
    print("  ROOT", e.ROOT, "== code:", e.ROOT == CODE)
    model = (CODE / r"..\checkpoints\retnet_500m_v21_export").resolve()
    valdir = (e.ROOT / "../data_cache/val_pack").resolve()
    outdir = (e.ROOT / "../logs").resolve()
    print("  model", model, "exists", model.exists())
    print("  val parent", valdir, "exists", valdir.exists())
    print("  out parent", outdir, "exists", outdir.exists())
    ok = ok and model.exists() and valdir.exists() and outdir.exists()
    print("\nF-10 DEPLOYMENT-LAYOUT CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
