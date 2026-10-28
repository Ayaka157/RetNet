"""Build the repair mixes + criterion val_pack + run the data audit (CPU only).

  python scripts/repair/plan_build_data.py --mode mixes    [--root .]
  python scripts/repair/plan_build_data.py --mode valpack
  python scripts/repair/plan_build_data.py --mode audit

Mixes are hardlink farms of `data_cache/pretrain_v2` shards (no copy, no retokenisation):

  repair_main   = all 46 non-skypile train shards                2,307,246,540 tok, 54.06 % zh
  repair_anneal = 25 zh shards + fineweb 0-1 + cosmo 0-1 + math 0 1,499,835,100 tok, 83.16 % zh

val_pack reproduces the criterion evaluator's window arithmetic exactly: per file, rows of 2049
from the flat stream (stride 2049, seq 2048), concatenated in the evaluator's sorted-file order,
skypile excluded -> 2,175 rows = 4,454,400 evaluated tokens.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "data_cache" / "pretrain_v2"

ZH_PREFIXES = ("chinese_fineweb_edu_v2_", "wikipedia_zh_", "poetry_zh")
ZH_EXTRA_LOCAL = ("poetry_zh.npy",)
EN_ANNEAL = {
    "fineweb_edu": {"00000", "00001"},
    "cosmopedia": {"00000", "00001"},
    "open_web_math": {"00000"},
}


def _is_val(name: str) -> bool:
    return "val" in name


def _is_sky(name: str) -> bool:
    return name.startswith("skypile")


def _all_train_files() -> list[Path]:
    files = sorted(p for p in SRC.glob("*.npy") if not _is_val(p.name))
    return [p for p in files if not _is_sky(p.name)]


def _is_zh(name: str) -> bool:
    return any(name.startswith(p) for p in ZH_PREFIXES) or name in ZH_EXTRA_LOCAL


def _anneal_files() -> list[Path]:
    out = []
    for p in _all_train_files():
        if _is_zh(p.name):
            out.append(p)
            continue
        for pref, shards in EN_ANNEAL.items():
            if p.name.startswith(pref + "_") and p.stem.split("_")[-1] in shards:
                out.append(p)
                break
    return out


def _link(src: Path, dst: Path) -> str:
    if dst.exists() or dst.is_symlink():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        import shutil
        shutil.copy2(src, dst)
        return "copy"


def _dir_files(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*.npy") if not _is_val(p.name))


def mode_mixes(args) -> int:
    for name, files in (("repair_main", _all_train_files()),
                        ("repair_anneal", _anneal_files())):
        d = ROOT / "data_cache" / name
        d.mkdir(parents=True, exist_ok=True)
        kinds = {}
        for p in files:
            k = _link(p, d / p.name)
            kinds[k] = kinds.get(k, 0) + 1
        tot = sum(int(__import__("numpy").load(p, mmap_mode="r").size) for p in files)
        zh = sum(int(__import__("numpy").load(p, mmap_mode="r").size)
                 for p in files if _is_zh(p.name))
        print(f"[mixes] {name}: {len(files)} shards, {tot:,} tok, "
              f"zh {zh:,} ({zh / tot:.4%}), links={kinds}")
    return 0


def mode_valpack(args) -> int:
    import numpy as np
    names = ["chinese_fineweb_edu_v2", "cosmopedia", "fineweb_edu",
             "open_web_math", "wikipedia_zh"]
    rows = []
    for nm in names:
        p = SRC / f"{nm}_val.npy"
        arr = np.load(p, mmap_mode="r")
        n = int(arr.shape[0]) // 2049
        rows.append(np.asarray(arr[: n * 2049], dtype=np.int16).reshape(n, 2049))
        print(f"[valpack] {p.name}: {n} rows")
    ids = np.concatenate(rows, axis=0)
    dst = ROOT / "data_cache" / "val_pack"
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "val.ids.npy", ids)
    np.save(dst / "val.wcode.npy", np.ones(ids.shape, dtype=np.uint8))
    print(f"[valpack] {ids.shape} int16 -> {dst}  tokens={ids.shape[0] * ids.shape[1]}")
    assert ids.shape == (2175, 2049), ids.shape
    return 0


def _eos_rate(d: Path, rows: int = 1000) -> float:
    """Fraction of eos tokens (id **2**, not 1 — 0=pad, 1=bos, 2=eos, the same
    id `retnet_hf/data.py::_FlatStage._check_boundaries` hard-requires)."""
    import numpy as np
    files = _dir_files(d)
    if not files:
        return -1.0
    per = max(1, rows // len(files))
    tok = 0
    eos = 0
    for p in files:
        arr = np.load(p, mmap_mode="r")
        take = min(per * 2049, int(arr.size))
        chunk = np.asarray(arr[:take])
        tok += chunk.size
        eos += int((chunk == 2).sum())
    return eos / max(1, tok)


def mode_audit(args) -> int:
    import numpy as np
    ok = True
    for name, want in (("repair_main", 46), ("repair_anneal", 30)):
        d = ROOT / "data_cache" / name
        files = _dir_files(d)
        toks = sum(int(np.load(p, mmap_mode="r").size) for p in files)
        rate = _eos_rate(d)
        good = len(files) == want and 0.0003 <= rate <= 0.0015
        ok &= good
        print(f"[audit] {name}: {len(files)}/{want} shards, {toks:,} tok, "
              f"eos={rate:.5%}  {'PASS' if good else 'FAIL'}")
    vp = ROOT / "data_cache" / "val_pack"
    for fn, shape, dt in (("val.ids.npy", (2175, 2049), "int16"),
                          ("val.wcode.npy", (2175, 2049), "uint8")):
        p = vp / fn
        if not p.exists():
            print(f"[audit] val_pack/{fn} MISSING")
            ok = False
            continue
        a = np.load(p, mmap_mode="r")
        good = tuple(a.shape) == shape
        ok &= good
        print(f"[audit] val_pack/{fn}: shape={a.shape} dtype={a.dtype} "
              f"{'PASS' if good else 'FAIL'}")
    chat = ROOT / "data_cache" / "chat_pack_v13"
    for fn in ("train.ids.npy", "val.ids.npy", "train.wcode.npy", "val.wcode.npy"):
        print(f"[audit] chat_pack_v13/{fn}: {'present' if (chat / fn).exists() else 'MISSING'}")
    print(f"[audit] {'ALL PASS' if ok else 'FAILURES PRESENT'} —— 训练前必须 ALL PASS")
    return 0 if ok else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mixes", "valpack", "audit"])
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    return {"mixes": mode_mixes, "valpack": mode_valpack, "audit": mode_audit}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
