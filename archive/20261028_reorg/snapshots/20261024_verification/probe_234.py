"""Read-only probes for R2 (citation fence glue), R3 (vacuous eos test), R4 (LRU test)."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
PY = r"C:\tools\miniconda3\envs\AI\python.exe"

# ---------------- R2 ----------------
tmp = Path(tempfile.mkdtemp(prefix="cite_"))
(tmp / "docs").mkdir()
for n in ("00_error_table.md", "02_resume_plan_220cny.md"):
    shutil.copy2(SNAP / "docs" / n, tmp / "docs" / n)
env = dict(__import__("os").environ, RETNET_DOC_ROOT=str(tmp))
for run in (1, 2):
    r = subprocess.run([PY, str(SNAP / "code" / "scripts" / "_add_citations.py")],
                       env=env, capture_output=True, text=True, encoding="utf-8")
    print(f"[R2] run{run} rc={r.returncode} out={r.stdout.strip()!r} err={r.stderr.strip()[:200]!r}")
text = (tmp / "docs" / "02_resume_plan_220cny.md").read_text(encoding="utf-8")
fences = [ln for ln in text.splitlines() if ln.lstrip().startswith("```")]
glued = [ln for ln in text.splitlines() if re.search(r"（参 .*```", ln)]
print(f"[R2] docs/02 fence lines={len(fences)} parity={'odd' if len(fences) % 2 else 'even'} glued={glued}")
orig = (SNAP / "docs" / "02_resume_plan_220cny.md").read_text(encoding="utf-8")
print(f"[R2] original fence lines={sum(1 for ln in orig.splitlines() if ln.lstrip().startswith('```'))}")
shutil.rmtree(tmp, ignore_errors=True)

# ---------------- R3 ----------------
sys.path.insert(0, str(SNAP / "code"))
import numpy as np

tmp = Path(tempfile.mkdtemp(prefix="eos_"))
p = tmp / "late_00000.npy"
rng = np.random.default_rng(1)
arr = rng.integers(3, 20000, size=(8 + 1) * 5000, dtype=np.int16)
arr[-1] = 2
np.save(p, arr)
# simulate the old prefix-only rule: per shard take sample/len(shards) prefix tokens
sample = 2_000_000
per = max(1, sample // 1)
old_seen = int((np.asarray(arr[:per]) == 2).sum())
print(f"[R3] current one-shard fixture: shard_len={arr.shape[0]} per={per} old_prefix_eos={old_seen} "
      f"(old logic would {'FIND' if old_seen else 'MISS'} the eos)")
shutil.rmtree(tmp, ignore_errors=True)

# ---------------- R4 ----------------
from retnet_hf import retention_fast as rf
import torch
rf._INDEX_CACHE.clear()
for c in range(1, rf._INDEX_CACHE_MAX + 1):
    rf._index_tables(c, "cpu")
print(f"[R4] after {rf._INDEX_CACHE_MAX} keys: len={len(rf._INDEX_CACHE)}")
rf._index_tables(999, "cpu")
print(f"[R4] after one more: len={len(rf._INDEX_CACHE)} evicted_first={(1, 'cpu') not in rf._INDEX_CACHE}")
rf._INDEX_CACHE.clear()
