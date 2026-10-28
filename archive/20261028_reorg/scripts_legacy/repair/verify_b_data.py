"""Reviewer-B: independent token inventory of data_cache/pretrain_v2 (protocol X7)."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data_cache/pretrain_v2/*.npy"))):
        a = np.load(f, mmap_mode="r")
        n = int(a.size) if a.ndim == 1 else int(a.shape[0] * a.shape[1])
        rows.append((Path(f).name, n))
    tot = sum(c for _, c in rows)
    for name, c in sorted(rows, key=lambda x: -x[1]):
        print(f"{name:<36} {c:>14,}")
    print(f"{'TOTAL':<36} {tot:>14,}")

    def s(match):
        return sum(c for n, c in rows if any(k in n for k in match))

    chinese = s(("chinese_fineweb", "wikipedia_zh", "poetry"))
    en = s(("fineweb_edu_", "cosmopedia", "open_web_math"))
    sky = s(("skypile",))
    val = s(("val",))
    val_nosky = s(("val",)) - [c for n, c in rows if "skypile" in n and "val" in n][0]
    train = s(()) - val - sky
    print(f"chinese(all)={chinese:,}  en_math(all)={en:,}  skypile={sky:,}")
    print(f"val(all)={val:,}  val(non-sky)={val_nosky:,}  train(non-val,non-sky)={train:,}")
    print(f"non-sky total={tot - sky:,}  non-sky non-val={tot - sky - val:,}")


if __name__ == "__main__":
    main()
