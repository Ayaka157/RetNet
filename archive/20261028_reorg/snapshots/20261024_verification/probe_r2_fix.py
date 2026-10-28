"""Post-fix R2 probe: placement, fence parity, idempotency on a temp copy."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code" / "scripts"))
import _add_citations as AC

PY = r"C:\tools\miniconda3\envs\AI\python.exe"
tmp = Path(tempfile.mkdtemp(prefix="cite_fix_"))
(tmp / "docs").mkdir()
for n in ("00_error_table.md", "02_resume_plan_220cny.md"):
    shutil.copy2(SNAP / "docs" / n, tmp / "docs" / n)
env = dict(os.environ, RETNET_DOC_ROOT=str(tmp))


def fence_parity_before(text, pos):
    return sum(1 for ln in text[:pos].splitlines()
               if ln.lstrip().startswith("```")) % 2


def cite_positions(text):
    return [(m.start(), text[:m.start()].count("\n") + 1)
            for m in re.finditer(r"^（参 ", text, re.M)]


texts = {}
order = []
for run in (1, 2):
    r = subprocess.run([PY, str(SNAP / "code" / "scripts" / "_add_citations.py")],
                       env=env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    for n in ("00_error_table.md", "02_resume_plan_220cny.md"):
        t = (tmp / "docs" / n).read_text(encoding="utf-8")
        pos = cite_positions(t)
        bad = [p for p, _ln in pos if fence_parity_before(t, p)]
        print(f"[run{run}] {n}: citations={len(pos)} inside_fence={len(bad)} "
              f"lines={[ln for _p, ln in pos]}")
        if run == 1:
            texts[n] = t
            order.append((n, len(pos)))
    if run == 1:
        first_texts = dict(texts)
    else:
        for n in texts:
            assert (tmp / "docs" / n).read_text(encoding="utf-8") == first_texts[n], \
                f"{n} is not idempotent"

# every MAP02 citation sits between its anchor and the next heading
t = texts["02_resume_plan_220cny.md"]
starts = [t.index(a) for a, _r in AC.MAP02]
for i, (anchor, refs) in enumerate(AC.MAP02):
    line = AC._line(refs)
    pos = t.index(line, starts[i])
    upper = starts[i + 1] if i + 1 < len(starts) else len(t)
    assert starts[i] < pos < upper, (anchor, pos, upper)
    print(f"[02] {anchor!r:10} citation L{t[:pos].count(chr(10)) + 1} in section")

# the real bug: section 6 must still be closed by the fence at the end; the
# citation goes after the table, not before the code block
s6 = t.index("## 6.")
pos6 = t.index(AC._line(AC.MAP02[-1][1]), s6)
tail = t[s6:pos6]
assert "| S8 plan |" in tail, "citation still lands before the code block / table"
assert len([ln for ln in t.splitlines() if ln.lstrip().startswith("```")]) == 12
print("[02] section 6 citation is after the S8 table row and after the code block")
print("[02] context:")
for ln in t[s6:pos6].splitlines()[-6:]:
    print("   ", ln)
print("ALL R2 POST-FIX PROBES PASS")
shutil.rmtree(tmp, ignore_errors=True)
