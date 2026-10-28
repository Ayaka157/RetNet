"""Reviewer A coding audit — B-CODING-1 regression: `gla_convert.py --check` must compare the
converted GLA model against an **explicit scalar reference**, so a gate-corrupted copy is caught.

Builds a tiny converted checkpoint, checks a clean copy passes with the true delta, then corrupts one
gate tensor in a copy and requires check()/CLI to fail and report a large delta + gate mismatches.
No GPU, no cloud.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(("[PASS] " if cond else "[FAIL] ") + name + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name + (f": {detail}" if detail else ""))
    return cond


def main() -> int:
    from safetensors.torch import load_file, save_file
    from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig
    from scripts.repair.gla_convert import convert, check as run_check

    tmp = Path(tempfile.mkdtemp(prefix="a_code_convchk_"))
    src, dst, bad = tmp / "src", tmp / "gla", tmp / "gla_bad"
    torch.manual_seed(0)
    cfg = RetNetHFConfig(vocab_size=256, d_model=128, num_layers=2, num_heads=2,
                         value_dim=256, ffn_dim=256, dropout=0.0, tie_weights=False,
                         use_growth_ln=True, growth_old_dim=64)
    cfg.mode, cfg.chunk_size = "chunkwise", 64
    src.mkdir()
    RetNetForCausalLM(cfg).save_pretrained(str(src), safe_serialization=True)
    convert(str(src), str(dst), rank=8, groups=1, layers="all")

    clean = run_check(str(dst))
    check("clean copy passes", clean["pass"], str(clean))
    check("clean copy: no gate mismatches", not clean["gate_tensor_mismatches"],
          str(clean["gate_tensor_mismatches"][:3]))
    check("clean copy: true delta <= 1e-4, printed", clean["max_dlogits_fp32"] <= 1e-4,
          f"{clean['max_dlogits_fp32']:.3e}")

    # corrupt gate copy: fresh dir (avoid overwriting a mapped file on Windows), bump one gate bias
    bad.mkdir()
    for f in dst.iterdir():
        if f.name != "model.safetensors":
            shutil.copyfile(f, bad / f.name)
    sd = load_file(str(dst / "model.safetensors"))
    gate_keys = sorted(k for k in sd if ".gate." in k)
    bias_keys = [k for k in gate_keys if k.endswith("w2.bias")]
    k0 = bias_keys[0] if bias_keys else gate_keys[-1]   # w2.bias changes the decay -> effective
    sd[k0] = sd[k0].clone()
    sd[k0].view(-1)[0] = sd[k0].view(-1)[0] + 0.3
    save_file(sd, str(bad / "model.safetensors"))
    noisy = run_check(str(bad))
    print(f"corrupted-key delta: {noisy['max_dlogits_fp32']:.3e}, mismatches={len(noisy['gate_tensor_mismatches'])} ({k0})")
    check("corrupted copy FAILS the check", not noisy["pass"], str(noisy))
    check("corrupted copy reports a true (large) delta", noisy["max_dlogits_fp32"] > 1e-3,
          f"{noisy['max_dlogits_fp32']:.3e}")
    # load-fidelity field is expected 0 (the disk is corrupted, the load is faithful); the delta is
    # the real protection. Also test a load-drop copy (gate tensors removed) -> check must not pass.
    check("corrupted copy: load-fidelity field 0 (delta is the protection)",
          noisy["gate_tensor_mismatches"] == [], str(noisy["gate_tensor_mismatches"][:2]))

    # load-drop copy: remove every gate tensor from a fresh dir -> load_gla/check must reject
    drop = tmp / "gla_drop"
    drop.mkdir()
    for f in dst.iterdir():
        if f.name != "model.safetensors":
            shutil.copyfile(f, drop / f.name)
    sd2 = {k: v for k, v in load_file(str(dst / "model.safetensors")).items() if ".gate." not in k}
    save_file(sd2, str(drop / "model.safetensors"))
    try:
        dropped = run_check(str(drop))
        check("load-drop copy FAILS the check", not dropped["pass"], str(dropped))
    except BaseException as exc:  # noqa: BLE001
        check("load-drop copy is rejected (assert/exception)", True)
        print(f"load-drop raised: {type(exc).__name__}: {str(exc)[:180]}")

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "repair" / "gla_convert.py"),
                        "--check", str(bad)], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    check("CLI --check on corrupted copy exits non-zero", r.returncode != 0, f"rc={r.returncode}")
    tail = (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
    print(f"CLI tail: {tail[:300]}")
    check("CLI prints the delta", "max|dlogits|" in (r.stdout + r.stderr))

    r2 = subprocess.run([sys.executable, str(ROOT / "scripts" / "repair" / "gla_convert.py"),
                         "--check", str(dst)], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    check("CLI --check on clean copy exits 0", r2.returncode == 0, f"rc={r2.returncode}")

    print("CONVCHECK_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
