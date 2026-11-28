#!/usr/bin/env python3
"""Compare the per-head gamma tensors of a frozen-gamma export with its base.

Under freeze_gamma the decays are copied verbatim from base_C1; check_export_gamma then passes by
construction.  This script verifies that equality (the real plumbing check) so the gate is not
misread as evidence of learned decay.
"""
from __future__ import annotations

import argparse
import sys

import torch

from retnet_hf.modeling_retnet import RetNetForCausalLM


def gammas(path: str) -> dict[str, torch.Tensor]:
    m = RetNetForCausalLM.from_pretrained(path)
    out = {n: p.detach().float().cpu() for n, p in m.named_parameters() if n.endswith('msr.gamma')}
    del m
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--model', required=True)
    args = ap.parse_args()
    a, b = gammas(args.base), gammas(args.model)
    assert set(a) == set(b), (set(a) ^ set(b))
    diffs = [(b[n] - a[n]).abs().max().item() for n in sorted(a)]
    print(f'[gamma-eq] tensors={len(diffs)} max_abs_diff={max(diffs):.3e}')
    if max(diffs) > 1e-6:
        print('[gamma-eq] FAIL: gamma changed despite freeze_gamma')
        return 1
    print('[gamma-eq] OK: decays identical to base_C1')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
