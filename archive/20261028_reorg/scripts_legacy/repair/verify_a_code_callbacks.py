"""Reviewer A coding audit — applied P0/P2/P3 callbacks on the real code path.

Checks:
  * P0 `_preflight`: imports at module level; real revived manifest accepted on the real revived
    checkpoint; real dead-shell manifest rejected without env / accepted with `RETNET_ALLOW_DEAD_SHELL=1`
    on `v21_export`; a normal bad checkpoint (no manifest, 32.92 % live) rejected; manifest mismatch
    rejected. Uses the real manifests in `logs/repair_v21_planner/{revived,dead_shell}`.
  * P3 `SlabAudit`: `_slab_specs()` length, `_sync` single-rank, `_dead` no KeyError, and the
    `os._exit(3)` path exercised in a subprocess (so the audit process survives).
  * P2 `GammaGuard`: clamps gamma into [0.05, 1-1e-6], logs on evaluate, model bound at construction.
No GPU, no cloud.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(("[PASS] " if cond else "[FAIL] ") + name + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name + (f": {detail}" if detail else ""))
    return cond


def expect_exit(fn, contains: str, name: str) -> None:
    try:
        fn()
    except SystemExit as exc:
        check(name, contains in str(exc), f"SystemExit text={str(exc)[:160]}")
    except AssertionError as exc:
        check(name, contains in str(exc), f"AssertionError text={str(exc)[:160]}")
    else:
        check(name, False, "did not raise")


def main() -> int:
    import numpy as np
    import torch
    from retnet_hf import train as tr
    from retnet_hf.modeling_retnet import RetNetForCausalLM

    src = (ROOT / "retnet_hf" / "train.py").read_text(encoding="utf-8")
    top = "\n".join(src.splitlines()[:30])
    for name in ("import json", "import os", "import torch.distributed as dist"):
        check(f"train.py module-level {name!r}", name in top)
    check("SlabAudit and GammaGuard classes present", "class SlabAudit" in src and "class GammaGuard" in src)
    check("no kw[\"trainer\"] in train.py", 'kw["trainer"]' not in src and "kw['trainer']" not in src)
    check("callbacks registered: GammaGuard(model), SlabAudit(model)",
          "GammaGuard(model)" in src and "SlabAudit(model)" in src)
    specs = tr._slab_specs()
    check("_slab_specs() has 1,920 slabs", len(specs) == 1920, str(len(specs)))

    # ---------------- P0 preflight on real checkpoints/manifests ----------------
    v21 = RetNetForCausalLM.from_pretrained(str(ROOT / "checkpoints" / "retnet_500m_v21_export"),
                                            dtype=torch.float32)
    v21.eval()
    args_bad = SimpleNamespace(model_dir=str(ROOT / "checkpoints" / "retnet_500m_v21_export"))
    expect_exit(lambda: tr._preflight(v21, args_bad), "有效参数只有", "P0 bad normal checkpoint rejected")

    shell_dir = ROOT / "logs" / "repair_v21_planner" / "dead_shell"
    args_shell = SimpleNamespace(model_dir=str(shell_dir))
    os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)
    expect_exit(lambda: tr._preflight(v21, args_shell), "RETNET_ALLOW_DEAD_SHELL",
                "P0 dead-shell manifest rejected without env")
    os.environ["RETNET_ALLOW_DEAD_SHELL"] = "1"
    try:
        tr._preflight(v21, args_shell)
        check("P0 dead-shell manifest accepted with env", True)
    except BaseException as exc:  # noqa: BLE001
        check("P0 dead-shell manifest accepted with env", False, repr(exc))
    finally:
        os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)

    # manifest mismatch: revived manifest checked against v21_export (nonzero_at_rest differs)
    args_rev_against_v21 = SimpleNamespace(model_dir=str(ROOT / "logs" / "repair_v21_planner" / "revived"))
    expect_exit(lambda: tr._preflight(v21, args_rev_against_v21), "nonzero_at_rest mismatch",
                "P0 manifest/model mismatch rejected")
    del v21

    revived = RetNetForCausalLM.from_pretrained(str(ROOT / "logs" / "repair_v21_planner" / "revived"),
                                                dtype=torch.float32)
    revived.eval()
    tr._preflight(revived, args_rev_against_v21)
    check("P0 revived manifest accepted on the real revived checkpoint", True)

    # ---------------- P3 SlabAudit ----------------
    cb = tr.SlabAudit(revived)
    check("SlabAudit binds model at construction", cb.model is revived)
    check("SlabAudit._sync single rank returns v", cb._sync(7) == 7)
    dead = cb._dead(revived)          # no grads yet -> all slabs "dead", must not KeyError
    check("SlabAudit._dead no KeyError", len(dead) == len(specs), str(len(dead)))
    cb._check(SimpleNamespace(), SimpleNamespace(global_step=1, is_world_process_zero=True), revived)
    check("SlabAudit step<5 with dead slabs does not exit", True)

    # exit(3) path in a subprocess
    code = (
        "import sys, os; sys.path.insert(0, r'%s');"
        "from types import SimpleNamespace;"
        "from retnet_hf.train import SlabAudit;"
        "a = SlabAudit(None); a._dead = lambda m: [('x', 0, 1)];"
        "a._check(None, SimpleNamespace(global_step=5, is_world_process_zero=True), None)"
    ) % str(ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                       cwd=str(ROOT))
    check("SlabAudit os._exit(3) on dead slabs at step>=5", r.returncode == 3,
          f"rc={r.returncode} stderr={r.stderr[-300:]}")

    # ---------------- P2 GammaGuard ----------------
    tiny_ok = False
    try:
        from retnet_hf.modeling_retnet import RetNetHFConfig
        cfg = RetNetHFConfig(vocab_size=256, d_model=128, num_layers=2, num_heads=2,
                             value_dim=256, ffn_dim=256, dropout=0.0, tie_weights=False,
                             use_gla=True, use_growth_ln=True, growth_old_dim=64)
        cfg.mode, cfg.chunk_size = "chunkwise", 64
        m = RetNetForCausalLM(cfg)
        g = tr.GammaGuard(m)
        gammas = [p for n, p in m.named_parameters() if n.endswith("msr.gamma")]
        check("tiny model has gamma parameters", bool(gammas), str(len(gammas)))
        with torch.no_grad():
            gammas[0][0] = 1.5
            gammas[0][1] = 0.001
        g.on_step_end(None, None, None)
        check("GammaGuard clamps max to 1-1e-6", float(gammas[0].max()) <= 1.0 - 1e-6 + 1e-12,
              str(float(gammas[0].max())))
        check("GammaGuard clamps min to 0.05", float(gammas[0].min()) >= 0.05 - 1e-12,
              str(float(gammas[0].min())))
        g.on_evaluate(None, None, None)
        check("GammaGuard.on_evaluate logs without error", True)
        tiny_ok = True
    except BaseException as exc:  # noqa: BLE001
        check("GammaGuard functional test", False, repr(exc)[:300])

    print("CALLBACK_RESULT", json.dumps({"pass": not FAILS, "fails": FAILS, "tiny": tiny_ok}))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
