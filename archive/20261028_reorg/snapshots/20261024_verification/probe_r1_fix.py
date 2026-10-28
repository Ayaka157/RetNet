"""Post-fix probe for R1: partial GC, zero-attributable refusal, real-layout run."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
REAL = Path(r"E:\Workspaces\RetNet\data_cache\pretrain_v2")
sys.path.insert(0, str(SNAP / "code"))

from retnet_hf.data import (StagePackedDataset, _manifest_shard_partition,
                            _proves_rebuildable)

SEQ = 8
MANIFEST = {
    "chinese_fineweb_edu_v2": {"runs": [{"tokens": 1013826215, "docs": 842388,
                                         "skip_docs": 0}], "next_skip_docs": 842388},
    "skypile": {"runs": [{"tokens": 504097083, "docs": 710028, "skip_docs": 0}],
                "next_skip_docs": 710028},
    "fineweb_edu": {"runs": [{"tokens": 504765133, "docs": 548937, "skip_docs": 0}],
                    "next_skip_docs": 548937},
    "cosmopedia": {"runs": [{"tokens": 403355751, "docs": 435046, "skip_docs": 0}],
                   "next_skip_docs": 435046},
    "wikipedia_zh": {"runs": [{"tokens": 202958320, "docs": 119022, "skip_docs": 0}],
                     "next_skip_docs": 119022},
    "open_web_math": {"runs": [{"tokens": 151922835, "docs": 120048, "skip_docs": 0}],
                      "next_skip_docs": 120048},
}


def save(d, name, rows):
    arr = np.random.default_rng(0).integers(3, 20000, size=(SEQ + 1) * rows,
                                            dtype=np.int16)
    arr[::16] = 2
    np.save(d / name, arr)


# ---- 1) real names, real manifest, no exclude -----------------------------
d = Path(tempfile.mkdtemp(prefix="r1a_"))
(d / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
for name in ("chinese_fineweb_edu_v2_00000.npy", "skypile_00000.npy",
             "poetry_zh.npy"):
    save(d, name, 8)
arr = np.random.default_rng(0).integers(3, 20000, size=(SEQ + 1) * 4, dtype=np.int16)
np.save(d / "fineweb_edu_val.npy", arr)

ds = StagePackedDataset([{"name": "p", "data_dir": str(d), "mode": "flat"}], SEQ)
ds.set_stage(0)
print("[1] partition:", _manifest_shard_partition(MANIFEST, [p.name for p in ds.files()]))
print("[1] strict(all):", _proves_rebuildable(MANIFEST, [p.name for p in ds.files()]))
freed = ds.gc_stage(0)
print(f"[1] freed={freed} remaining={sorted(p.name for p in d.glob('*'))}")
assert freed > 0
assert not (d / "chinese_fineweb_edu_v2_00000.npy").exists()
assert not (d / "skypile_00000.npy").exists()
assert (d / "poetry_zh.npy").exists()
assert (d / "fineweb_edu_val.npy").exists()
assert (d / "manifest.json").exists()
shutil.rmtree(d)

# ---- 2) only unattributable shards -> refuse ------------------------------
d = Path(tempfile.mkdtemp(prefix="r1b_"))
(d / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
save(d, "poetry_zh.npy", 8)
ds = StagePackedDataset([{"name": "p", "data_dir": str(d), "mode": "flat"}], SEQ)
ds.set_stage(0)
freed = ds.gc_stage(0)
print(f"[2] freed={freed} remaining={sorted(p.name for p in d.glob('*'))}")
assert freed == 0 and (d / "poetry_zh.npy").exists()
ds._stage(0).close()          # refused GC keeps the stage open, as it should
shutil.rmtree(d)

# ---- 3) real layout via hardlinks (original never touched) ----------------
TMPROOT = Path(r"E:\Workspaces\RetNet\20261024_verification\_tmp")
TMPROOT.mkdir(exist_ok=True)
d = Path(tempfile.mkdtemp(prefix="r1c_", dir=TMPROOT))
shutil.copy2(REAL / "manifest.json", d / "manifest.json")
linked = 0
for p in REAL.glob("*.npy"):
    try:
        os.link(p, d / p.name)
        linked += 1
    except OSError as exc:
        print("hardlink failed:", p.name, exc)
ds = StagePackedDataset([{"name": "pretrain", "data_dir": str(d), "mode": "flat",
                          "exclude": ["skypile_"]}], 2048, )
ds.set_stage(0)
names = [p.name for p in ds.files()]
attr, unattr = _manifest_shard_partition(json.loads(
    (d / "manifest.json").read_text(encoding="utf-8")), names)
print(f"[3] linked={linked} stage_files={len(names)} attributable={len(attr)} "
      f"unattributable={unattr}")
print("[3] strict:", _proves_rebuildable(json.loads(
    (d / "manifest.json").read_text(encoding="utf-8")), names))
freed = ds.gc_stage(0)
left = sorted(p.name for p in d.glob("*.npy"))
print(f"[3] freed={freed / 1e9:.2f} GB remaining={len(left)} "
      f"poetry_kept={'poetry_zh.npy' in left} skypile_kept="
      f"{'skypile_00000.npy' in left} manifest_kept={(d / 'manifest.json').exists()}")
assert freed > 0
assert "poetry_zh.npy" in left and "skypile_00000.npy" in left
assert (d / "manifest.json").exists()
assert (REAL / "poetry_zh.npy").exists(), "REAL DATA WAS TOUCHED"
shutil.rmtree(d)
print("ALL R1 POST-FIX PROBES PASS")
