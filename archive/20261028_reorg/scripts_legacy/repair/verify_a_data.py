"""Reviewer A — independent data inventory: sum .npy headers, no manifest trust.

Usage:
    python scripts/repair/verify_a_data.py [--dump docs/plans/repair_v21/REVIEW_A_data.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("data_cache/pretrain_v2")


def shard_info(p: Path) -> dict:
    a = np.load(p, mmap_mode="r")
    n = int(np.prod(a.shape))
    return {"file": p.name, "shape": list(a.shape), "dtype": str(a.dtype),
            "tokens": n, "bytes": p.stat().st_size}


def group_key(name: str) -> str:
    stem = name[:-4]  # strip .npy
    if stem.endswith("_val"):
        return stem[:-4] + "::val"
    # strip trailing _NNNNN shard index
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1].isdigit() and len(parts[-1]) == 5:
        return "_".join(parts[:-1])
    return stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT))
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    d = Path(args.dir)

    files = sorted(d.glob("*.npy"))
    rows = [shard_info(p) for p in files]
    groups: dict[str, dict] = {}
    for r in rows:
        g = group_key(r["file"])
        e = groups.setdefault(g, {"tokens": 0, "files": 0, "dtypes": set(), "shards": []})
        e["tokens"] += r["tokens"]
        e["files"] += 1
        e["dtypes"].add(r["dtype"])
        e["shards"].append({"file": r["file"], "shape": r["shape"],
                            "tokens": r["tokens"]})

    clean = {k: {"tokens": v["tokens"], "files": v["files"],
                 "dtype": sorted(v["dtypes"]), "shards": v["shards"]}
             for k, v in sorted(groups.items())}

    train = {k: v for k, v in clean.items() if not k.endswith("::val")}
    val = {k: v for k, v in clean.items() if k.endswith("::val")}

    chinese = ("chinese_fineweb_edu_v2", "wikipedia_zh", "poetry_zh")
    ch = {k: v for k, v in train.items() if k in chinese}
    skypile = train.get("skypile", {"tokens": 0})
    non_sky = {k: v for k, v in train.items() if k != "skypile"}
    tot_all = sum(v["tokens"] for v in train.values())
    tot_non_sky = sum(v["tokens"] for v in non_sky.values())
    tot_ch = sum(v["tokens"] for v in ch.values())
    tot_val = sum(v["tokens"] for v in val.values())
    non_sky_val = {k: v for k, v in val.items() if not k.startswith("skypile")}
    tot_non_sky_val = sum(v["tokens"] for v in non_sky_val.values())

    # chat pack
    chat = {}
    cdir = Path("data_cache/chat_pack_v13")
    for f in ("train.ids.npy", "val.ids.npy"):
        p = cdir / f
        if p.exists():
            a = np.load(p, mmap_mode="r")
            chat[f] = {"shape": list(a.shape), "dtype": str(a.dtype),
                       "tokens": int(np.prod(a.shape))}

    out = {
        "pretrain_v2_dir": str(d),
        "n_files": len(files),
        "total_bytes": sum(r["bytes"] for r in rows),
        "total_tokens_all_groups": tot_all,
        "train_groups": clean,
        "val_groups": val,
        "chinese_train_tokens": tot_ch,
        "chinese_share_of_non_skypile": round(100 * tot_ch / tot_non_sky, 4),
        "non_skypile_train_tokens": tot_non_sky,
        "skypile_train_tokens": skypile["tokens"],
        "val_tokens_all": tot_val,
        "val_tokens_non_skypile": tot_non_sky_val,
        "chat_pack_v13": chat,
    }

    # repetition scenarios for 5-6B mixes
    scenario = []
    for budget in (5.0e9, 5.5e9, 6.0e9, 6.44e9):
        for zh_share in (0.50, 0.54, 0.60):
            zh_tok = budget * zh_share
            en_tok = budget - zh_tok
            scenario.append({
                "budget_B": budget / 1e9,
                "zh_share": zh_share,
                "zh_tokens_B": round(zh_tok / 1e9, 3),
                "zh_passes_over_1.247B": round(zh_tok / tot_ch, 3),
                "en_tokens_B": round(en_tok / 1e9, 3),
                "en_unique_B": round(
                    (train.get("fineweb_edu", {}).get("tokens", 0)
                     + train.get("cosmopedia", {}).get("tokens", 0)
                     + train.get("open_web_math", {}).get("tokens", 0)) / 1e9, 3),
            })
    out["mix_scenarios"] = scenario
    out["zh_unique_B"] = round(tot_ch / 1e9, 4)
    out["en_unique_B"] = round(
        (train.get("fineweb_edu", {}).get("tokens", 0)
         + train.get("cosmopedia", {}).get("tokens", 0)
         + train.get("open_web_math", {}).get("tokens", 0)) / 1e9, 4)

    js = json.dumps(out, indent=1, ensure_ascii=False)
    if args.dump:
        Path(args.dump).write_text(js, encoding="utf-8")
        print(f"wrote {args.dump}")
        print(json.dumps({k: v for k, v in out.items() if k not in
                          ("train_groups", "val_groups")}, indent=1, ensure_ascii=False))
    else:
        print(js)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
