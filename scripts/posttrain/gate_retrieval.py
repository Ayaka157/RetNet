#!/usr/bin/env python3
"""Read a longctx_eval JSONL and decide the registered retrieval gate.

The thresholds are the registered **T2** gate in docs/EVAL.md:80:
  2k criterion <= C-end + 0.10 (C-end = 2.4885 -> 2.5885)
  needle@16k absolute >= 0.18 AND Delta vs the C-end baseline >= +0.10
  two-arm Delta_marginal_long@16k >= +0.03 (when two_arm is present)
plus the null-arm comparison (digit accuracy must beat the no-needle arm by >= +0.02).
`item_acc` (all five digits) is secondary; the pilot was 0, so the minimal gate is >=0.001.

Usage:
  python scripts/posttrain/gate_retrieval.py --eval logs/posttrain/retrieval_eval_16k.jsonl \
      --baseline eval logs/posttrain/baseline_cend_eval.jsonl \
      --label post_retrieval_16k --out logs/posttrain/retrieval_gate_16k.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CEND_CRITERION = 2.4885


def last_with_needle(path: Path) -> dict:
    rec = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cur = json.loads(line)
            if cur.get("needle", {}).get("16384", {}).get("endpoint"):
                rec = cur
    if rec is None:
        raise SystemExit(f"no needle-16384 record in {path}")
    return rec


def endpoint(rec: dict) -> dict:
    return rec["needle"]["16384"]["endpoint"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--baseline", default="", help="C-end longctx_eval JSONL for the needle Delta")
    ap.add_argument("--label", default="retrieval")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rec = last_with_needle(Path(args.eval))
    ep = endpoint(rec)
    crit = rec.get("criterion", {}).get("loss")
    bypos = rec.get("bypos", {}).get("16384", {})
    two_arm = rec.get("two_arm", {})
    if isinstance(two_arm, dict) and "16384" in two_arm:
        two_arm = two_arm["16384"]
    marginal = (two_arm or {}).get("delta_marginal_long") if isinstance(two_arm, dict) else None

    baseline_needle = None
    if args.baseline:
        baseline_needle = endpoint(last_with_needle(Path(args.baseline)))["digit_acc_pooled"]
    delta_vs_base = None if baseline_needle is None else ep["digit_acc_pooled"] - baseline_needle
    null_delta = ep["digit_acc_pooled"] - ep["null_digit_acc_pooled"]

    checks = {
        "needle@16k>=0.18": ep["digit_acc_pooled"] >= 0.18,
        "null-arm delta>=+0.02": null_delta >= 0.02,
        "item_acc>=0.001": ep["item_acc"] >= 0.001,
        f"2k<={CEND_CRITERION + 0.10:.4f}": (crit is not None and crit <= CEND_CRITERION + 0.10),
    }
    if delta_vs_base is not None:
        checks["needle delta vs C-end>=+0.10"] = delta_vs_base >= 0.10
    if marginal is not None:
        checks["two-arm marginal>=+0.03"] = marginal >= 0.03

    report = {
        "label": args.label, "model": rec.get("model"), "criterion_2k": crit,
        "needle_16k": ep["digit_acc_pooled"], "null_arm_16k": ep["null_digit_acc_pooled"],
        "null_delta": null_delta, "baseline_needle_16k": baseline_needle,
        "delta_vs_baseline": delta_vs_base, "item_acc": ep["item_acc"],
        "two_arm_marginal": marginal, "bypos_16k_long_tail": bypos.get("long_tail"),
        "bypos_16k_slope": bypos.get("slope"), "checks": checks, "pass": all(checks.values()),
    }
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"[retrieval {args.label}] needle={ep['digit_acc_pooled']:.4f} "
          f"baseline={baseline_needle} delta={delta_vs_base} null_delta={null_delta:+.4f} "
          f"item_acc={ep['item_acc']:.3f} 2k={crit} marginal={marginal} "
          f"-> {'PASS' if report['pass'] else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
