"""Prove the new F13 test is revert-red: simulate the old prefix-only scan."""
import sys
import tempfile
from pathlib import Path

import numpy as np

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))
from retnet_hf.data import _FlatStage

SEQ = 8
per_shard = 1_500_000
tmp = Path(tempfile.mkdtemp(prefix="eos_revert_"))
for i, with_eos in ((0, True), (1, False)):
    arr = np.random.default_rng(10 + i).integers(3, 20000, size=per_shard, dtype=np.int16)
    if with_eos:
        arr[-1] = 2
    np.save(tmp / f"late_{i:05d}.npy", arr)


def old_check_boundaries(self, sample: int = 2_000_000) -> None:
    """The pre-F13 implementation: prefix slice only, no equal-spaced windows."""
    if not self.shards:
        return
    per = max(1, sample // len(self.shards))
    seen = 0
    for _p, arr, _n in self.shards:
        seg = np.asarray(arr[:per])
        seen += int(seg.shape[0])
        if int((seg == 2).sum()) > 0:
            return
        if seen >= sample:
            break
    raise ValueError(f"old prefix scan saw {seen:,} tokens and no eos")


_orig = _FlatStage._check_boundaries
_FlatStage._check_boundaries = old_check_boundaries
try:
    _FlatStage("late", tmp, SEQ, require_eos=True)
except ValueError as exc:
    print("OLD LOGIC -> ValueError (test would fail):", exc)
else:
    raise SystemExit("old logic unexpectedly accepted the shards")
finally:
    _FlatStage._check_boundaries = _orig
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

# and the real implementation must accept the same fixture
tmp = Path(tempfile.mkdtemp(prefix="eos_new_"))
for i, with_eos in ((0, True), (1, False)):
    arr = np.random.default_rng(10 + i).integers(3, 20000, size=per_shard, dtype=np.int16)
    if with_eos:
        arr[-1] = 2
    np.save(tmp / f"late_{i:05d}.npy", arr)
st = _FlatStage("late", tmp, SEQ, require_eos=True)
print("NEW LOGIC -> accepted, rows =", len(st))
st.close()
import shutil
shutil.rmtree(tmp, ignore_errors=True)
