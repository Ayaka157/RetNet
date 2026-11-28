#!/usr/bin/env python3
"""8k seed-relative gate for the safe route.

Inputs are JSONL records from:
  longctx_eval.py --bypos --seqs 8192 --eval-slice    (current and seed)
  plan_eval.py (current and seed; 2k criterion, optional --ctx-ablation)
  gate_report.py output for chat (optional; checked separately)

Checks (T2):
  2k criterion Δ <= +0.03
  8k within-doc long_tail Δ <= -0.15
  8k two-arm delta_marginal_long gain >= +0.02
The 8k needle metric is diagnostic only and is not a gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

T2 = {'2k_delta': 0.03, 'long_tail_delta': -0.15, 'two_arm_gain': 0.02}
T1 = {'2k_delta': 0.02, 'long_tail_delta': -0.25, 'two_arm_gain': 0.04}


def last(path: Path, has: str = '') -> dict:
    rec = None
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        cur = json.loads(line)
        if not has or has in line:
            rec = cur
    if rec is None:
        raise SystemExit(f'no matching record in {path}')
    return rec


def two_arm(rec: dict, s: int = 8192) -> float:
    r = rec.get('two_arm', {}).get(str(s), {})
    v = r.get('delta_marginal_long')
    if v is None:
        raise SystemExit(f'no two_arm delta_marginal_long at {s} in {rec.get("tag")}')
    return float(v)


def bypos(rec: dict, s: int = 8192) -> float:
    r = rec.get('bypos', {}).get(str(s), {})
    v = r.get('long_tail')
    if v is None:
        raise SystemExit(f'no bypos long_tail at {s} in {rec.get("tag")}')
    return float(v)


def criterion(path: Path) -> float:
    return float(last(path, '"loss"')['loss'])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', required=True, help='current longctx_eval JSONL')
    ap.add_argument('--seed-eval', required=True, help='seed longctx_eval JSONL')
    ap.add_argument('--criterion', required=True)
    ap.add_argument('--seed-criterion', required=True)
    ap.add_argument('--label', default='8k_safe')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    cur, seed = last(Path(args.eval)), last(Path(args.seed_eval))
    crit, sc = criterion(Path(args.criterion)), criterion(Path(args.seed_criterion))
    long_delta = bypos(cur) - bypos(seed)
    arm_gain = two_arm(cur) - two_arm(seed)
    crit_delta = crit - sc
    checks = {
        '2k_delta<=+0.03': crit_delta <= T2['2k_delta'],
        '8k_long_tail_delta<=-0.15': long_delta <= T2['long_tail_delta'],
        '8k_two_arm_gain>=+0.02': arm_gain >= T2['two_arm_gain'],
    }
    t1 = {
        '2k_delta<=+0.02': crit_delta <= T1['2k_delta'],
        '8k_long_tail_delta<=-0.25': long_delta <= T1['long_tail_delta'],
        '8k_two_arm_gain>=+0.04': arm_gain >= T1['two_arm_gain'],
    }
    report = {
        'label': args.label,
        'seed_criterion': sc, 'criterion': crit, 'criterion_delta': crit_delta,
        'seed_long_tail_8k': bypos(seed), 'long_tail_8k': bypos(cur),
        'long_tail_delta': long_delta,
        'seed_two_arm_8k': two_arm(seed), 'two_arm_8k': two_arm(cur),
        'two_arm_gain': arm_gain,
        'checks_T2': checks, 'checks_T1': t1,
        'pass_T2': all(checks.values()), 'pass_T1': all(t1.values()),
    }
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  T2 {k}")
    for k, v in t1.items():
        print(f"  {'PASS' if v else 'FAIL'}  T1 {k}")
    print(f"[8k {args.label}] 2k {crit:.4f} (Δ{crit_delta:+.4f}) "
          f"long-tail {bypos(cur):.4f} (Δ{long_delta:+.4f}) "
          f"two-arm {two_arm(cur):+.4f} (gain {arm_gain:+.4f}) -> "
          f"{'PASS-T2' if report['pass_T2'] else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    return 0 if report['pass_T2'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
