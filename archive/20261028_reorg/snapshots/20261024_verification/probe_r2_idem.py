"""Why is add_00 not byte-idempotent after the R2 fix?"""
import difflib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
PY = r"C:\tools\miniconda3\envs\AI\python.exe"
tmp = Path(tempfile.mkdtemp(prefix="cite_idem_"))
(tmp / "docs").mkdir()
for n in ("00_error_table.md", "02_resume_plan_220cny.md"):
    shutil.copy2(SNAP / "docs" / n, tmp / "docs" / n)
env = dict(os.environ, RETNET_DOC_ROOT=str(tmp))
runs = []
for i in range(2):
    subprocess.run([PY, str(SNAP / "code" / "scripts" / "_add_citations.py")],
                   env=env, check=True, capture_output=True)
    runs.append((tmp / "docs" / "00_error_table.md").read_text(encoding="utf-8"))
a, b = runs[0].splitlines(keepends=True), runs[1].splitlines(keepends=True)
diff = list(difflib.unified_diff(a, b, "run1", "run2", n=2))
print(f"00 diff lines: {len(diff)}")
for ln in diff[:40]:
    print(repr(ln))
print("--- equality:", runs[0] == runs[1], "lengths:", len(runs[0]), len(runs[1]))
shutil.rmtree(tmp, ignore_errors=True)
