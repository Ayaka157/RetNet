"""Round-3 independent probe for R1 (P0-6 attributable partial GC).

Usage: python probe_r3_gc.py <code_root> <data_dir>

<code_root> is either the fixed tree (20261024_Submit_pre-audit/code) or the
pre-fix tree extracted from 454f39c. <data_dir> is a throwaway copy of a
pretrain_v2-shaped directory; this probe deletes files there.
"""
import json
import sys
from pathlib import Path

code_root, data_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, code_root)
from retnet_hf.data import StagePackedDataset, _proves_rebuildable  # noqa: E402

try:
    from retnet_hf.data import _manifest_shard_partition  # noqa: E402
    has_partition = True
except ImportError:
    has_partition = False

d = Path(data_dir).resolve()
obj = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
npy = sorted(p.name for p in d.glob("*.npy"))
stage_ish = [n for n in npy if "val" not in n.lower() and not n.startswith("skypile_")]
print("TREE", d)
print("npy", len(npy), "stage-ish", len(stage_ish))
print("partition_helper", has_partition)
print("proves_rebuildable(all_stage_shards)", _proves_rebuildable(obj, stage_ish))
if has_partition:
    attrib, unattrib = _manifest_shard_partition(obj, stage_ish)
    print("attributable", len(attrib), "unattributable", unattrib)

ds = StagePackedDataset([{"name": "pretrain_v2_noskypile", "data_dir": str(d),
                          "mode": "flat", "exclude": ["skypile_"]}], 2048)
ds.set_stage(0)
files = ds.files()
print("gc_targets", len(files))
freed = ds.gc_stage(0)
print("RESULT freed=%d (%.2f GB)" % (freed, freed / 1e9))
left = sorted(p.name for p in d.iterdir() if p.is_file())
print("remaining_files", len(left))
print("poetry_zh_kept", "poetry_zh.npy" in left)
print("manifest_kept", "manifest.json" in left)
print("val_kept", [n for n in left if "val" in n.lower() and n.endswith(".npy")])
print("skypile_kept", len([n for n in left if n.startswith("skypile_") and n.endswith(".npy")]))
print("remaining_npy", len([n for n in left if n.endswith(".npy")]))
freed_from_deleted = sum(p.stat().st_size for p in d.iterdir() if p.is_file())
print("residual_bytes", freed_from_deleted)
