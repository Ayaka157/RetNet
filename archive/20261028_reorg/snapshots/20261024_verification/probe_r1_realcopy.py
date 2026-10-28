"""R1 acceptance on a true full copy of the real pretrain_v2 (deletes only the copy)."""
import json
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
D = Path(r"E:\Workspaces\RetNet\20261024_verification\_tmp\pretrain_v2_copy")
sys.path.insert(0, str(SNAP / "code"))
from retnet_hf.data import StagePackedDataset, _manifest_shard_partition

manifest = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
ds = StagePackedDataset([{"name": "pretrain_v2_noskypile", "data_dir": str(D),
                          "mode": "flat", "exclude": ["skypile_"]}], 2048)
ds.set_stage(0)
names = [p.name for p in ds.files()]
attr, unattr = _manifest_shard_partition(manifest, names)
print(f"stage files={len(names)} attributable={len(attr)} unattributable={unattr}")
before = sum(p.stat().st_size for p in D.glob("*.npy"))
freed = ds.gc_stage(0)
remaining = sorted(p.name for p in D.glob("*.npy"))
print(f"freed={freed / 1e9:.2f} GB; remaining={len(remaining)} files")
print(f"poetry_zh kept={'poetry_zh.npy' in remaining}; "
      f"skypile kept={any(n.startswith('skypile_') for n in remaining)}; "
      f"val kept={sum(1 for n in remaining if 'val' in n.lower())}; "
      f"manifest kept={(D / 'manifest.json').exists()}")
print("remaining:", remaining)
assert freed > 0
assert "poetry_zh.npy" in remaining
assert sum(1 for n in remaining if "val" in n.lower()) == 6
assert (D / "manifest.json").exists()
assert not any(n.startswith(("chinese_fineweb_edu_v2_", "cosmopedia_", "fineweb_edu_",
                             "open_web_math_", "wikipedia_zh_"))
               and "val" not in n.lower() for n in remaining)
assert all(n.startswith("skypile_") or n == "poetry_zh.npy" or "val" in n.lower()
           for n in remaining)
print("TRUE-FULL-COPY ACCEPTANCE PASS")
