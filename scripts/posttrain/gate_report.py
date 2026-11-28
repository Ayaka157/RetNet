#!/usr/bin/env python3
"""Read post-training gate outputs and decide pass/fail without eyeballing logs.

    python scripts/posttrain/gate_report.py --label chat_main \
      --behaviour logs/posttrain/chat_main_behaviour_summary.json \
      --seed-behaviour logs/posttrain/seed_v211_behaviour_summary.json \
      --criterion logs/posttrain/chat_main_criterion.jsonl \
      --seed-criterion logs/posttrain/seed_v211_criterion.jsonl

The gate is evaluated on the **concise** system condition (what the play page sends by default).
Absolute thresholds plus a not-worse-than-seed cap comparison are reported.  The 18-prompt suite is
directional, not a psychometric instrument.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def last_record(path: Path) -> dict:
    rec = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
    if rec is None:
        raise SystemExit(f"no records in {path}")
    return rec


def rates(summary: dict, cond: str) -> dict:
    if cond not in summary:
        raise SystemExit(f"condition {cond!r} missing; have {list(summary)}")
    s = summary[cond]
    n = int(s["n"])
    return {"condition": cond, "n": n, "cap_hit_rate": s["cap_hit"] / n,
            "unclosed_rate": s["think_unclosed"] / n,
            "turn_stop_rate": s["turn_stop"] / n,
            "median_tokens": s["median_tokens"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--behaviour", default="")
    ap.add_argument("--seed-behaviour", default="")
    ap.add_argument("--criterion", default="")
    ap.add_argument("--seed-criterion", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {"label": args.label, "checks": {}, "pass": True}
    r = None
    if args.behaviour:
        summary = json.loads(Path(args.behaviour).read_text(encoding="utf-8"))
        for cond in ("concise", "none"):
            if cond in summary:
                report[cond] = rates(summary, cond)
        r = report["concise"]
        report["checks"].update({
            "cap_hit<=10%": r["cap_hit_rate"] <= 0.10,
            "unclosed<=2%": r["unclosed_rate"] <= 0.02,
            "median_tokens 20-150": 20 <= r["median_tokens"] <= 150,
        })
        print(f"[behaviour {args.label}] concise n={r['n']} cap={r['cap_hit_rate']:.1%} "
              f"unclosed={r['unclosed_rate']:.1%} median={r['median_tokens']}")
    if args.seed_behaviour and r is not None:
        seed = rates(json.loads(Path(args.seed_behaviour).read_text(encoding="utf-8")), "concise")
        report["seed"] = seed
        report["cap_delta_vs_seed"] = r["cap_hit_rate"] - seed["cap_hit_rate"]
        report["median_delta_vs_seed"] = r["median_tokens"] - seed["median_tokens"]
        report["checks"]["cap_not_worse_than_seed"] = report["cap_delta_vs_seed"] <= 0
        print(f"[behaviour {args.label}] seed cap={seed['cap_hit_rate']:.1%} "
              f"median={seed['median_tokens']}  delta cap={report['cap_delta_vs_seed']:+.1%} "
              f"median={report['median_delta_vs_seed']:+d}")
    if args.criterion:
        rec = last_record(Path(args.criterion))
        report["criterion"] = {"loss": rec["loss"], "tokens": rec["tokens"], "tag": rec.get("tag")}
        print(f"[criterion {args.label}] loss={rec['loss']:.4f} tokens={rec['tokens']:,}")
        if args.seed_criterion:
            seed = last_record(Path(args.seed_criterion))
            delta = rec["loss"] - seed["loss"]
            report["criterion"].update({"seed_loss": seed["loss"], "delta": delta})
            report["checks"]["criterion_delta<=+0.02"] = delta <= 0.02
            print(f"[criterion {args.label}] seed={seed['loss']:.4f} delta={delta:+.4f}")

    report["pass"] = all(report["checks"].values())
    for k, v in report["checks"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"[gate {args.label}] {'PASS' if report['pass'] else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
