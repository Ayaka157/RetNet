"""Reviewer-B: independent read of the v21 held-out evaluation history (X13 target audit)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    rows = []
    for ln in (ROOT / "logs/holdout_eval.jsonl").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            pass
    print(f"entries: {len(rows)}")
    for r in rows:
        pf = r.get("per_file", [])
        print("%-20s %-38s loss=%.4f tokens=%-10s files=%d"
              % (str(r.get("time", "?"))[:19], str(r.get("tag", "?"))[:38],
                 float(r.get("loss", float("nan"))),
                 f"{int(r.get('tokens', 0)):,}", len(pf)))
    print()
    # best entry overall and best with the 5-shard criterion (exclude skypile)
    def five(r):
        pf = [x for x in r.get("per_file", []) if "skypile" not in x["file"]]
        if not pf:
            return None
        num = sum(x["tokens"] * x["loss"] for x in pf)
        den = sum(x["tokens"] for x in pf)
        return num / den
    ranked = [(five(r), r) for r in rows if five(r) is not None]
    ranked.sort(key=lambda x: x[0])
    print("best 5-shard entries:")
    for v, r in ranked[:8]:
        print("  %-38s 5shard=%.4f all=%.4f  %s"
              % (r.get("tag"), v, float(r.get("loss")), str(r.get("model"))[:60]))


if __name__ == "__main__":
    main()
