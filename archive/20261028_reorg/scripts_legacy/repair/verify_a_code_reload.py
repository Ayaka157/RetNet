"""Reviewer A coding audit — P8.2 `reload_gates_fp32` must restore the **exact** fp32 gate tensors
after a bf16 `from_pretrained` (the function-preserving start depends on it).

Hypothesis under test: `reload_gates_fp32` calls `model.load_state_dict(gate_sd)` while the gate
parameters are still bf16 (from the bf16 load), so `copy_` casts the fp32 tensors down to bf16 and the
subsequent `pin_gates_fp32().float()` only upcasts already-rounded values — i.e. the reload is not
bit-exact. Tiny model, CPU only (same code path as the 504 M model).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


def tiny_cfg():
    from retnet_hf.modeling_retnet import RetNetHFConfig
    cfg = RetNetHFConfig(vocab_size=256, d_model=128, num_layers=2, num_heads=2,
                         value_dim=256, ffn_dim=256, dropout=0.0, tie_weights=False,
                         use_growth_ln=True, growth_old_dim=64)
    cfg.mode, cfg.chunk_size = "chunkwise", 64
    return cfg


def main() -> int:
    from safetensors.torch import load_file
    from retnet_hf.modeling_retnet import RetNetForCausalLM
    from scripts.repair.gla_convert import convert
    from retnet_hf import gla_train_patch as gtp

    tmp = Path(tempfile.mkdtemp(prefix="a_code_reload_"))
    src, dst = tmp / "src", tmp / "gla"
    torch.manual_seed(0)
    m0 = RetNetForCausalLM(tiny_cfg()).eval()
    src.mkdir()
    m0.save_pretrained(str(src), safe_serialization=True)
    convert(str(src), str(dst), rank=8, groups=1, layers="all")
    disk = load_file(str(dst / "model.safetensors"))
    disk_gates = {k: v for k, v in disk.items() if ".gate." in k}
    print(f"disk gate tensors: {len(disk_gates)}, dtypes={set(str(v.dtype) for v in disk_gates.values())}")

    m = RetNetForCausalLM.from_pretrained(str(dst), dtype=torch.bfloat16)
    gates = gtp.gates_of(m)
    print("after bf16 from_pretrained: gate dtype =",
          {str(p.dtype) for g in gates for p in g.parameters()},
          "| core dtype =", next(m.parameters()).dtype)

    gtp.reload_gates_fp32(m, str(dst))
    gates = gtp.gates_of(m)
    bad_dtype = [(n, str(p.dtype)) for g in gates for n, p in g.named_parameters() if p.dtype != torch.float32]
    print("after reload: gate dtype =", {str(p.dtype) for g in gates for p in g.parameters()},
          "| non-fp32:", bad_dtype[:3])

    mism = {}
    for g in gates:
        for n, p in g.named_parameters():
            key = [k for k in disk_gates if k.endswith(n) and f".{g is not None}" and True]
            # map by suffix within the same layer: rebuild key from module path
            pass
    # explicit key comparison by walking named_parameters of the model
    mism = {}
    for n, p in m.named_parameters():
        if ".gate." not in n:
            continue
        ref = disk_gates.get(n)
        if ref is None:
            mism[n] = "missing-on-disk"
            continue
        if not torch.equal(p.detach().float().cpu(), ref.float().cpu()):
            mism[n] = float((p.detach().float().cpu() - ref.float().cpu()).abs().max())
    print(f"bit-exact after reload: {len(mism) == 0} ; mismatches={len(mism)}")
    for k, v in list(mism.items())[:4]:
        print(f"   {k}: {v}")

    # --- control: correct order (pin to fp32 first, then load) is bit-exact ---
    m2 = RetNetForCausalLM.from_pretrained(str(dst), dtype=torch.bfloat16)
    gtp.pin_gates_fp32(m2)
    m2.load_state_dict({k: v.float() for k, v in disk_gates.items()}, strict=False)
    mism2 = 0
    for n, p in m2.named_parameters():
        if ".gate." not in n:
            continue
        if not torch.equal(p.detach().float().cpu(), disk_gates[n].float().cpu()):
            mism2 += 1
    print(f"control pin-then-load bit-exact: {mism2 == 0} ; mismatches={mism2}")

    ok = len(mism) == 0
    print("RELOAD_RESULT", {"pass": ok, "mismatches": len(mism)})
    return 0 if ok else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
