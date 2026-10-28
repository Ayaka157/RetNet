"""Freeze fallback for the layers-18/19 768:1024 residual block (PLAN_v3 Appendix A P6b).

Default plan position is to **accept** the gradual self-opening of that block (the gates are
`nn.Parameter`s and grow ~1e-4/step). This module is the documented contingency if the P0.5 A/B says the
opening is net-negative, or if the result must report gated capacity honestly:

  frozen count = 504,179,896 non-zero / 502,081,720 gradient-covered (99.584 %) / 2,098,176 gated (0.416 %)

Two mechanisms:
* `freeze_l1819_gates(model)` — `requires_grad=False` on the **full** 768:1024 gate set:
  `blocks.{18,19}.norm1.gamma_new[0:256]`, `norm2.gamma_new[0:256]` **and**
  `final_norm.gamma_new[0:256]` (freezing only the norms would let final_norm reopen the block).
  The parameters are then excluded from the optimizer (the Trainer builds param groups after this call).
* `FreezeReadSide` callback — gradient-mask hook keeping the new read-side columns at exactly zero for
  the first N steps (write-side-only warm-up), then unfrozen.

Usage (inside the patched train.py, before the Trainer is built):
    from plan_freeze import freeze_l1819_gates
    freeze_l1819_gates(model)
    # and/or
    from plan_freeze import FreezeReadSide
    trainer.add_callback(FreezeReadSide(n_steps=750))   # 0.1 B tokens at 65,536 tok/step ≈ 1,526 steps

CLI check:
    python scripts/repair/plan_freeze.py --model checkpoints/repair_v21/revived_g1 --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:  # TrainerCallback gives all no-op hooks; HF's CallbackHandler requires the full API.
    from transformers import TrainerCallback
except Exception:  # pragma: no cover - only needed when instantiated
    class TrainerCallback:  # type: ignore
        pass

GATE_KEYS = ["norm1.gamma_new", "norm2.gamma_new"]          # blocks 18/19, slice [0:256]
FINAL_KEY = "final_norm.gamma_new"


def freeze_l1819_gates(model) -> int:
    """Set requires_grad=False on the L18/19 768:1024 gates and final_norm[0:256]."""
    import torch
    n = 0
    params = dict(model.named_parameters())
    for i in (18, 19):
        for nm in GATE_KEYS:
            k = f"blocks.{i}.{nm}"
            p = params[k]
            p.requires_grad_(False)
            with torch.no_grad():
                p[:256] = 0.0
            n += 256
    p = params[FINAL_KEY]
    p.requires_grad_(False)
    with torch.no_grad():
        p[:256] = 0.0
    n += 256
    print(f"[freeze] L18/19 768:1024 gates frozen: {n} params (requires_grad=False, zeroed); "
          f"honest liveness = 502,081,720 gradient-covered / 2,098,176 gated (0.416 %)")
    return n


def assert_gates_zero(model) -> None:
    import torch
    params = dict(model.named_parameters())
    for i in (18, 19):
        for nm in GATE_KEYS:
            t = params[f"blocks.{i}.{nm}"].detach()
            assert float(t[:256].abs().max()) == 0.0, f"gate not zero: blocks.{i}.{nm}[:256]"
    t = params[FINAL_KEY].detach()
    assert float(t[:256].abs().max()) == 0.0, "final_norm.gamma_new[:256] not zero"


def _read_side_slices(layer: int):
    """Column ranges of the read-side (new input) columns per tensor family."""
    live = {i: 768 for i in range(18)}
    live.update({18: 1024, 19: 1024})
    vg = {i: 1536 for i in range(18)}
    vg.update({18: 2048, 19: 2048})
    ffn = dict(vg)
    h_in = live[layer]
    return {
        "msr.q_proj.weight": (0, h_in),
        "msr.k_proj.weight": (0, h_in),
        "msr.v_proj.weight": (0, h_in),
        "msr.g_proj.weight": (0, h_in),
        "ffn.0.weight": (0, h_in),
        "msr.out_proj.weight": (0, vg[layer]),
        "ffn.2.weight": (0, ffn[layer]),
    }


class FreezeReadSide(TrainerCallback):
    """Minimal TrainerCallback: zero the read-side column grads for the first N steps.

    NOTE(2026-10-27, execution hotfix): the first implementation zeroed ``p.grad`` in
    ``on_step_end``. That is useless — HF calls ``zero_grad()`` *before* the callbacks (the same
    bug that broke ``SlabAudit``; the audited snapshot's FIX_LOG.md says it verbatim: "reading
    p.grad in on_step_end is useless"). It now uses **backward hooks** that clear the read-side
    columns of the gradient while armed, and releases them after ``n_steps``.
    """

    def __init__(self, n_steps: int = 1_500, verbose: bool = True):
        self.n_steps = int(n_steps)
        self.verbose = verbose
        self._active = [True]
        self._handles = []

    def bind(self, model):
        self.model = model
        return self

    def _make_hook(self, c1: int):
        active = self._active

        def hook(grad):
            if grad is None or not active[0]:
                return grad
            grad[:, c1:] = 0.0
            return grad

        return hook

    def on_train_begin(self, args, state, control, **kw):
        params = dict(self.model.named_parameters())
        for i in range(20):
            for key, (_c0, c1) in _read_side_slices(i).items():
                p = params.get(f"blocks.{i}.{key}")
                if p is not None and p.requires_grad:
                    self._handles.append(p.register_hook(self._make_hook(c1)))
        if self.verbose:
            print(f"[freeze] read-side gradient hooks armed for {self.n_steps} steps "
                  f"({len(self._handles)} tensors)", flush=True)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step > self.n_steps and self._active[0]:
            self._active[0] = False
            for h in self._handles:
                h.remove()
            self._handles = []
            if self.verbose:
                print(f"[freeze] read-side hooks released at step {state.global_step}", flush=True)
        return control


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/repair_v21/revived_g1")
    ap.add_argument("--check", action="store_true", help="load and assert the gate slice is zero")
    args = ap.parse_args(argv)
    if args.check:
        from retnet_hf import RetNetForCausalLM
        m = RetNetForCausalLM.from_pretrained(str(ROOT / args.model))
        assert_gates_zero(m)
        print(f"[check] {args.model}: L18/19 + final_norm 768:1024 gates are exactly 0")
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
