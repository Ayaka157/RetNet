"""Tests for the repair-plan surgery / evaluator. These are the files PLAN_v2 §3.5 promised.

Run (CPU, no cloud spend):
    python scripts/repair/plan_tests.py            # fast tests only
    python scripts/repair/plan_tests.py --slow     # + identity and gradient-coverage (minutes)
    python -m pytest scripts/repair/plan_tests.py -q

Each test is written to FAIL on the broken recipe it guards:
  test_beta_bytes_preserved          -> fails if a surgery zeroes/rewrites beta_new (Lead's first
                                        attempt: max|dlogits|=6.93)
  test_new_rows_filled               -> fails on a recipe that leaves ffn.0/out_proj new rows at
                                        zero (the Lead prototype left 19.3M/2.1M dead)
  test_read_side_columns_zero        -> fails if new input columns are random (identity break)
  test_manifest_matches              -> fails if the declared structurally-zero set is not exact
  test_identity_exact                -> fails on any forward-changing surgery
  test_grad_coverage_and_slabs       -> fails if a slab is still zero-grad at step 5
  test_gamma_edit_only_touches_gamma -> fails if a gamma-only edit changes any other tensor
  test_eval_default_is_five_files    -> fails if the evaluator includes skypile (wrong criterion)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

SRC = ROOT / "checkpoints/retnet_500m_v21_export"
REV = ROOT / "logs/repair_v21/run/revived"
REV_G1 = ROOT / "logs/repair_v21/run/revived_g1chk"
AUDIT_JSON = ROOT / "logs/repair_v21/run/audit_slabs.json"

LIVE = {"in": {**{i: 768 for i in range(18)}, 18: 1024, 19: 1024},
        "qk": {**{i: 768 for i in range(18)}, 18: 1024, 19: 1024},
        "vg": {**{i: 1536 for i in range(18)}, 18: 2048, 19: 2048},
        "ffn": {**{i: 1536 for i in range(18)}, 18: 2048, 19: 2048}}


def _sd(d: Path):
    from safetensors import safe_open
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def test_eval_default_is_five_files():
    import importlib.util
    spec = importlib.util.spec_from_file_location("plan_eval", ROOT / "scripts/repair/plan_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.CRITERION) == 5 and "skypile" not in mod.CRITERION
    assert mod.CRITERION == ["chinese_fineweb_edu_v2", "cosmopedia", "fineweb_edu",
                             "open_web_math", "wikipedia_zh"]


def test_beta_bytes_preserved():
    a, b = _sd(SRC), _sd(REV)
    for k in a:
        if k.endswith("beta_new"):
            assert (a[k] == b[k]).all(), f"beta_new changed by surgery: {k}"


def test_read_side_columns_zero():
    b = _sd(REV)
    for i in range(20):
        h_in = LIVE["in"][i]
        for key in ("msr.q_proj.weight", "msr.k_proj.weight", "msr.v_proj.weight",
                    "msr.g_proj.weight", "ffn.0.weight"):
            w = b[f"blocks.{i}.{key}"]
            assert float(w[:, h_in:].abs().max()) == 0.0, f"read side nonzero {i} {key}"
        for key in ("msr.out_proj.weight", "ffn.2.weight"):
            w = b[f"blocks.{i}.{key}"]
            in_live = LIVE["vg"][i] if key.startswith("msr") else LIVE["ffn"][i]
            assert float(w[:, in_live:].abs().max()) == 0.0, f"read side nonzero {i} {key}"


def test_new_rows_filled():
    b = _sd(REV)
    for i in range(20):
        q = b[f"blocks.{i}.msr.q_proj.weight"]
        assert int((q[LIVE["qk"][i]:, :LIVE["in"][i]] != 0).sum()) > 0, f"q rows dead {i}"
        f0 = b[f"blocks.{i}.ffn.0.weight"]
        assert int((f0[LIVE["ffn"][i]:, :LIVE["in"][i]] != 0).sum()) > 0, f"ffn.0 rows dead {i}"
        for key in ("msr.out_proj.weight", "ffn.2.weight"):
            w = b[f"blocks.{i}.{key}"]
            assert int((w[768:1408] != 0).sum()) > 0, f"{key} 768:1408 rows dead {i}"


def test_manifest_matches():
    mp = REV / "surgery_manifest.json"
    if not mp.exists():
        raise AssertionError("surgery_manifest.json missing — preflight patch P0 cannot validate")
    man = json.loads(mp.read_text())
    b = _sd(REV)
    nz = sum(int((t != 0).sum()) for t in b.values())
    assert man["total_params"] == sum(t.numel() for t in b.values())
    assert man["nonzero_at_rest"] == nz, (man["nonzero_at_rest"], nz)
    for region in man["declared_zero"]:
        t = b[region["tensor"]]
        r0, r1 = region["rows"]
        c0, c1 = region["cols"]
        assert float(t[r0:r1, c0:c1].abs().max()) == 0.0, f"manifest zero not zero: {region}"
    for region in man["declared_zero_1d"]:
        t = b[region["tensor"]]
        a, z = region["slice"]
        assert int((t[a:z] != 0).sum()) == 0, f"manifest 1d zero not zero: {region}"


def _slow_identity():
    import torch
    from retnet_hf import RetNetForCausalLM
    os.environ["RETNET_FAST_CHUNKWISE"] = "1"
    ids = torch.randint(1, 20000, (1, 128))
    a = RetNetForCausalLM.from_pretrained(str(SRC), dtype=torch.float32).eval()
    b = RetNetForCausalLM.from_pretrained(str(REV), dtype=torch.float32).eval()
    with torch.inference_mode():
        la = a(input_ids=ids, labels=ids).logits
        lb = b(input_ids=ids, labels=ids).logits
    return float((la - lb).abs().max())


def test_identity_exact():
    if os.environ.get("PLAN_SKIP_SLOW") == "1":
        return
    d = _slow_identity()
    assert d == 0.0, f"identity broken: max|dlogits|={d}"


def test_grad_coverage_and_slabs():
    if os.environ.get("PLAN_SKIP_SLOW") == "1":
        return
    if not AUDIT_JSON.exists():
        raise AssertionError("run plan_verify.py audit first (5 steps); missing audit_slabs.json")
    rec = json.loads(AUDIT_JSON.read_text())
    slab_hist = rec.get("slab_hist", [])
    assert slab_hist, "audit JSON has no per-slab history — rerun plan_verify.py audit"
    after = [h for h in slab_hist if h["step"] >= 2]
    assert after and all(h["dead_slabs"] == 0 for h in after), \
        f"dead slabs after step 2: {[h['dead_slabs'] for h in after]}"
    assert rec["survivor_count"] == 0, rec["survivor_zero_grad"]


def test_gamma_edit_only_touches_gamma():
    if not REV_G1.exists():
        raise AssertionError("run plan_surgery.py --gamma-only to build revived_g1chk")
    a, b = _sd(SRC), _sd(REV_G1)
    assert set(a) == set(b)
    for k in a:
        if k.endswith("msr.gamma"):
            continue
        assert torch_equal(a[k], b[k]), f"gamma-only edit changed {k}"


def torch_equal(x, y):
    try:
        return bool((x == y).all())
    except Exception:
        return False


def test_gated_gate_stays_zero():
    """Freeze fallback (P6b): the L18/19 + final_norm 768:1024 gates stay exactly 0 for 5 steps."""
    if os.environ.get("PLAN_SKIP_SLOW") == "1":
        return
    import torch
    from retnet_hf import RetNetForCausalLM
    from retnet_hf import retention_fast
    from scripts.repair.plan_freeze import freeze_l1819_gates, assert_gates_zero
    os.environ["RETNET_FAST_CHUNKWISE"] = "1"
    # an earlier eval test may have populated the module-level decay-table cache with tensors
    # created under torch.inference_mode(); autograd cannot save those, so clear it here.
    retention_fast._INDEX_CACHE.clear()
    m = RetNetForCausalLM.from_pretrained(str(REV), dtype=torch.float32)
    m.train()
    freeze_l1819_gates(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    ids = torch.randint(1, 20000, (1, 128))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
    assert_gates_zero(m)


def test_ctx_metrics_match_published_baseline():
    """Reviewer A r3: the evaluator must reproduce the published context baselines."""
    if os.environ.get("PLAN_SKIP_SLOW") == "1":
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("plan_eval", ROOT / "scripts/repair/plan_eval.py")
    pe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = pe._load("checkpoints/retnet_500m_v21_export", dev, "bf16" if dev == "cuda" else "float32")
    rec = pe.eval_file(m, "chinese_fineweb_edu_v2", 2048, 1, 2, "all", False, True, dev)
    ab, mg = rec["delta_ablate"], rec["delta_marginal"]
    assert 0.18 <= ab <= 0.28, f"delta_ablate {ab:.4f} outside published [0.18,0.28]"
    # B-A1: published CFE delta_marginal = -0.0127; tolerance +-0.006 (arm must be 512-token
    # pass / 256 context, not the old 768/512 arm which gave ~-0.001).
    assert -0.020 <= mg <= -0.006, f"delta_marginal CFE {mg:.4f} outside [-0.020,-0.006]"
    assert rec["ablation_valid_max"] <= 5e-3, f"validation {rec['ablation_valid_max']} > 5e-3"
    rec_w = pe.eval_file(m, "wikipedia_zh", 2048, 1, 2, "all", False, True, dev)
    mg_w = rec_w["delta_marginal"]
    assert 0.011 <= mg_w <= 0.026, f"delta_marginal wiki {mg_w:.4f} outside [+0.011,+0.026]"


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    SLOW = {"test_identity_exact", "test_grad_coverage_and_slabs",
            "test_gated_gate_stays_zero", "test_ctx_metrics_match_published_baseline"}
    slow = "--slow" in sys.argv and "PLAN_SKIP_SLOW" not in os.environ
    if not slow:
        os.environ["PLAN_SKIP_SLOW"] = "1"
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for t in tests:
        name = t.__name__
        if not slow and name in SLOW:
            print(f"[skip] {name} (slow; pass --slow)")
            continue
        try:
            t()
            print(f"[PASS] {name}")
        except Exception as exc:                                   # noqa: BLE001
            fails += 1
            print(f"[FAIL] {name}: {exc}")
    print(f"\n{len(tests) - fails - (0 if slow else 2)} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
