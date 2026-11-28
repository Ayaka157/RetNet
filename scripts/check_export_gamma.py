"""Check a RetNet export's decay (γ) before believing a context claim (CPU only, ~2 s).

RetNet has no attention over positions: a token Δ positions back is reachable only through γ^Δ. An
export advertised as "16k" must therefore have at least one head with a non-negligible weight at Δ=16k
(γ ≥ 0.99986 for w ≥ 0.1). The 2026-10-28 long-context export passed its LM gate while every calibrated
head decayed back to a ≈1.6k horizon (`docs/ANALYSIS.md` §4); this script is the cheap post-run guard.

    python scripts/check_export_gamma.py --model checkpoints/longctx_16k --claim-context 16384
    python scripts/check_export_gamma.py --model checkpoints/retnet_500m_repair_chat --claim-context 2048

Exit code 1 if an 8k/16k/32k claim has fewer than `--min-heads` heads with w(16k) >= `--min-w`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [256, 512, 1024, 2048, 4096, 8192, 16384]


def load_gammas(model_dir: Path):
    p = model_dir / "model.safetensors"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    with safe_open(str(p), "pt") as f:
        keys = [k for k in f.keys() if k.endswith(".msr.gamma")]
        if not keys:
            raise SystemExit("no blocks.*.msr.gamma tensors (not a RetNet export?)")
        return {k: f.get_tensor(k).float() for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--claim-context", type=int, default=16384,
                    help="context length the export is claimed to support")
    ap.add_argument("--min-w", type=float, default=0.1,
                    help="minimum γ^Δ weight for a head to count as retaining that distance")
    ap.add_argument("--min-heads", type=int, default=1)
    ap.add_argument("--json", default="", help="write the audit JSON here")
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    gammas = load_gammas(model_dir)
    g = torch.cat([v.flatten() for v in gammas.values()])
    half_life = torch.log(torch.tensor(0.5)) / torch.log(g)
    weights = g ** args.claim_context
    n_heads = g.numel()
    report = {
        "model": str(model_dir),
        "claim_context": args.claim_context,
        "heads": int(n_heads),
        "gamma_min": float(g.min()),
        "gamma_p50": float(g.median()),
        "gamma_max": float(g.max()),
        "half_life_max": float(half_life.max()),
        "heads_half_life_ge": {str(t): int((half_life >= t).sum()) for t in THRESHOLDS},
        "heads_weight_ge": {
            "0.4": int((weights >= 0.4).sum()),
            "0.1": int((weights >= 0.1).sum()),
            "0.01": int((weights >= 0.01).sum()),
        },
        "max_weight_at_claim_context": float(weights.max()),
        "min_w": args.min_w,
        "min_heads": args.min_heads,
    }
    ok = True
    if args.claim_context >= 8192:
        kept = int((weights >= args.min_w).sum())
        ok = kept >= args.min_heads
        report["retained_heads"] = kept
        report["verdict"] = "PASS" if ok else "FAIL"
    else:
        report["verdict"] = "INFO"
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if not ok:
        print(f"\n[fail] {model_dir.name}: claimed {args.claim_context}-token context but only "
              f"{report.get('retained_heads', 0)} head(s) keep w >= {args.min_w} at that distance "
              f"(max w = {report['max_weight_at_claim_context']:.4f}). Do not ship it as a long-context model.",
              file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
