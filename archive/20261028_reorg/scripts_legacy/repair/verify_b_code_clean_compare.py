"""Reviewer B coding audit: compare two runs of verify_b_code_clean_runner.py.

The non-negotiable is that the repair path (no GLA / gla_rank=0) is byte-identical to clean
f378a1d: identical state_dict keys, shapes and tensor hashes, and identical forward logits.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load(p):
    d = np.load(p, allow_pickle=False)
    return {"logits": d["logits"], "loss": float(d["loss"]),
            "hashes": json.loads(str(d["hashes"])), "shapes": json.loads(str(d["shapes"])),
            "n_params": int(d["n_params"]), "gate_keys": int(d["gate_keys"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--patched", required=True)
    ap.add_argument("--label", default="patched")
    ap.add_argument("--expect-gate-keys", type=int, default=0,
                    help="0 for the gla_rank=0 identity check")
    args = ap.parse_args()
    a, b = load(args.clean), load(args.patched)
    fails = []

    if a["shapes"] != b["shapes"]:
        only_a = sorted(set(a["shapes"]) - set(b["shapes"]))
        only_b = sorted(set(b["shapes"]) - set(a["shapes"]))
        diff = [k for k in a["shapes"] if k in b["shapes"] and a["shapes"][k] != b["shapes"][k]]
        fails.append(f"state_dict shapes differ: only_clean={only_a[:6]} only_{args.label}={only_b[:6]} "
                     f"shape_diff={diff[:6]}")
    hash_diff = [k for k in a["hashes"] if k in b["hashes"] and a["hashes"][k] != b["hashes"][k]]
    if hash_diff:
        fails.append(f"{len(hash_diff)} weight tensors differ (e.g. {hash_diff[:6]})")
    else:
        n = len(a["hashes"])
        print(f"[compare] all {n} state_dict tensor hashes identical")
    if a["n_params"] != b["n_params"]:
        fails.append(f"param count differs: clean={a['n_params']} {args.label}={b['n_params']}")
    if b["gate_keys"] != args.expect_gate_keys:
        fails.append(f"gate state_dict keys = {b['gate_keys']}, expected {args.expect_gate_keys}")
    d = float(np.abs(a["logits"] - b["logits"]).max())
    print(f"[compare] logits max|d| = {d:.3e}  (clean loss {a['loss']:.8f} vs "
          f"{args.label} {b['loss']:.8f}, |d|={abs(a['loss']-b['loss']):.3e})")
    if d != 0.0:
        fails.append(f"forward logits not bit-identical: max|d|={d:.3e}")
    if abs(a["loss"] - b["loss"]) != 0.0:
        fails.append(f"loss not bit-identical: {a['loss']} vs {b['loss']}")
    if fails:
        print("[compare] FAIL")
        for f in fails:
            print("  -", f)
        raise SystemExit(1)
    print(f"[compare] PASS: {args.label} repair path is bit-identical to clean f378a1d")



if __name__ == "__main__":
    main()
