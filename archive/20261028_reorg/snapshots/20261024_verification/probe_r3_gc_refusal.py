"""Round-3 independent probe for R1: refusal and partition predicates on stubs."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
from retnet_hf.data import StagePackedDataset  # noqa: E402

SEQ = 8
REAL = json.loads(Path(r"E:\Workspaces\RetNet\data_cache\pretrain_v2\manifest.json")
                  .read_text(encoding="utf-8"))


def shard(d, name, rows=8, seed=0):
    arr = np.random.default_rng(seed).integers(3, 20000, size=(SEQ + 1) * rows,
                                               dtype=np.int16)
    np.save(d / name, arr)


def run(d, name="p", exclude=(), require_eos=False):
    ds = StagePackedDataset([{"name": name, "data_dir": str(d), "mode": "flat",
                              "exclude": list(exclude),
                              "require_eos": require_eos}], SEQ)
    ds.set_stage(0)
    return ds


cases = {}
with tempfile.TemporaryDirectory() as td:
    td = Path(td)

    # A: only an unregistered shard + a valid manifest -> refuse
    a = td / "A"; a.mkdir()
    shard(a, "poetry_zh.npy"); (a / "manifest.json").write_text(json.dumps(REAL), encoding="utf-8")
    ds = run(a); cases["A_only_unattributable"] = (ds.gc_stage(0), sorted(p.name for p in a.iterdir()))

    # B: attributable + attribute + unregistered -> delete only attributable
    b = td / "B"; b.mkdir()
    shard(b, "fineweb_edu_00000.npy"); shard(b, "cosmopedia_00000.npy", seed=1)
    shard(b, "poetry_zh.npy", seed=2)
    (b / "manifest.json").write_text(json.dumps(REAL), encoding="utf-8")
    ds = run(b); freed = ds.gc_stage(0)
    cases["B_mixed"] = (freed, sorted(p.name for p in b.iterdir()))

    # C: valid meta.json -> directory-level proof, deletes every stage file
    c = td / "C"; c.mkdir()
    shard(c, "shard_00000.npy"); shard(c, "stray.npy", seed=4)
    (c / "meta.json").write_text(json.dumps({"rebuild_cmd": "python x.py",
                                             "source_ids": ["a"]}), encoding="utf-8")
    ds = run(c); freed = ds.gc_stage(0)
    cases["C_meta_json"] = (freed, sorted(p.name for p in c.iterdir()))

    # D: malformed manifest -> refuse (not a proof)
    d = td / "D"; d.mkdir()
    shard(d, "fineweb_edu_00000.npy")
    (d / "manifest.json").write_text(json.dumps({"fineweb_edu": {"runs": []}}), encoding="utf-8")
    ds = run(d); cases["D_malformed_manifest"] = (ds.gc_stage(0), sorted(p.name for p in d.iterdir()))

    # E: every file excluded by the stage -> the stage has no shards at all, so
    # set_stage itself raises; gc_stage(0) then returns 0 (no stage object).
    e = td / "E"; e.mkdir()
    shard(e, "skypile_00000.npy")
    (e / "manifest.json").write_text(json.dumps(REAL), encoding="utf-8")
    ds = StagePackedDataset([{"name": "p", "data_dir": str(e), "mode": "flat",
                              "exclude": ["skypile_"], "require_eos": False}], SEQ)
    try:
        ds.set_stage(0)
        cases["E_all_excluded"] = (ds.gc_stage(0), sorted(p.name for p in e.iterdir()))
    except FileNotFoundError as exc:
        cases["E_all_excluded"] = ("set_stage refused: %s" % exc,
                                   sorted(p.name for p in e.iterdir()))

for k, v in cases.items():
    print(k, "freed=%s" % (v[0],), "files=%s" % (v[1],))
