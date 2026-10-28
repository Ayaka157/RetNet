"""Read-only probe for R1 (P0-6): is the real pretrain_v2 GC-able under the manifest?"""
import json
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code"))

from retnet_hf.data import (_FlatStage, _legacy_manifest_sources,
                            _proves_rebuildable)

real = Path(r"E:\Workspaces\RetNet\data_cache\pretrain_v2")
manifest = json.loads((real / "manifest.json").read_text(encoding="utf-8"))
sources = _legacy_manifest_sources(manifest)
print("sources:", sorted(sources))
alln = sorted(p.name for p in real.glob("*.npy") if "val" not in p.name.lower())
st = _FlatStage("pretrain", real, 2048, exclude=["skypile_"], require_eos=False)
names = [p.name for p in st.files()]
attr = [n for n in names if any(n.startswith(s + "_") for s in sources)]
unattr = [n for n in names if n not in attr]
print(f"npy non-val={len(alln)} stage files={len(names)} attributable={len(attr)} unattributable={unattr}")
print("all-files strict predicate:", _proves_rebuildable(manifest, alln))
print("stage-files strict predicate:", _proves_rebuildable(manifest, names))
sizes = {n: (real / n).stat().st_size for n in names}
print("attributable bytes:", sum(sizes[n] for n in attr))
print("unattributable bytes:", {n: sizes[n] for n in unattr})
