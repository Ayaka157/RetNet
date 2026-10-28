"""Reviewer B: (a) is `gla_convert.py --check` a real function-preservation test on the patched tree?
(b) does `plan_eval._load` (from_pretrained(dtype=bf16), no pin/reload) evaluate the fp32-gate model?

With P8.1 applied, `RetNetForCausalLM.from_pretrained(<gla dir>)` builds the gate submodules and loads
the gate tensors.  If they are cast to bf16, both GC0a (`gla_convert --check`, base also GLA) and the
GLA evaluations (GC0b/GC2/GC3) would be affected.  This script tests both by corrupting a copy of a
converted checkpoint (a function change a real identity gate must catch).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from retnet_hf import RetNetForCausalLM, RetNetHFConfig
from scripts.repair.gla_convert import check, convert, load_gla
from scripts.repair import plan_eval

VOCAB = 20000  # matches check()'s hardcoded ids; keeps forwards tiny


def build_src(dst):
    cfg = RetNetHFConfig(vocab_size=VOCAB, d_model=32, num_layers=2, num_heads=2, value_dim=64,
                         ffn_dim=64, dropout=0.0, tie_weights=False, use_gla=True,
                         use_swiglu=False, use_growth_ln=False)
    cfg.mode = "chunkwise"      # so the saved config makes forward() default to the GLA path
    cfg.chunk_size = 64
    torch.manual_seed(3)
    m = RetNetForCausalLM(cfg).eval()
    m.config.mode = cfg.mode
    m.config.chunk_size = cfg.chunk_size
    m.save_pretrained(str(dst))
    return m


def corrupt_gates(src_gla, dst_gla, factor=1.5):
    """Corrupt gate tensors: read from src, write to a fresh dst (avoids the Windows mmap clash)."""
    sd = load_file(str(Path(src_gla) / "model.safetensors"))
    n = 0
    for k in list(sd):
        if ".gate." in k:
            sd[k] = (sd[k].float() * factor if "w2" in k else sd[k].float() + 0.1)
            n += 1
    save_file(sd, str(Path(dst_gla) / "model.safetensors"))
    return n


def scalar_from(gla_dir):
    cfg0 = RetNetHFConfig.from_pretrained(str(gla_dir))
    cfg0.gla_rank, cfg0.gla_groups, cfg0.gla_layers = 0, 1, None
    return RetNetForCausalLM.from_pretrained(str(gla_dir), config=cfg0, dtype=torch.float32,
                                             ignore_mismatched_sizes=True).eval()


def main():
    td = Path(tempfile.mkdtemp())
    src, gla = td / "src", td / "gla"
    build_src(src)
    convert(str(src), str(gla), rank=8, groups=1, layers="all")

    r1 = check(str(gla))
    print(f"[check clean]   pass={r1['pass']} max|dlogits|={r1['max_dlogits_fp32']:.3e} "
          f"mismatches={len(r1['gate_tensor_mismatches'])}")

    scalar = scalar_from(gla)
    scalar.config.mode = "chunkwise"
    g = load_gla(str(gla), dtype=torch.float32).eval()
    g.config.mode = "chunkwise"
    ids = torch.randint(1, VOCAB, (1, 128))
    with torch.inference_mode():
        d_clean = float((scalar(input_ids=ids).logits - g(input_ids=ids).logits).abs().max())
    print(f"[proper clean identity scalar-vs-GLA] max|dlogits| = {d_clean:.3e} (must be <=1e-4)")

    # (a) corrupt a COPY, then run the delivered check on it
    gla_bad = td / "gla_bad"
    shutil.copytree(gla, gla_bad)
    n = corrupt_gates(gla, gla_bad, factor=1.5)
    print(f"[corrupt] scaled {n} gate tensors in a copy; the GLA function is now wrong")
    r2 = check(str(gla_bad))
    print(f"[check corrupt] pass={r2['pass']} max|dlogits|={r2['max_dlogits_fp32']:.3e}")
    g2 = load_gla(str(gla_bad), dtype=torch.float32).eval()
    g2.config.mode = "chunkwise"
    with torch.inference_mode():
        d_proper = float((scalar(input_ids=ids).logits - g2(input_ids=ids).logits).abs().max())
    print(f"[proper corrupt identity scalar-vs-GLA] max|dlogits| = {d_proper:.3e} (should be >>1e-4)")
    vacuous = bool(r2["pass"]) and r2["max_dlogits_fp32"] < 1e-3 and d_proper > 1e-2
    print(f"[a] gla_convert --check is "
          f"{'VACUOUS on the patched tree (base is also GLA)' if vacuous else 'non-vacuous'}")

    # (b) plan_eval._load on the clean converted dir: gate dtype + exact fp32 values?
    m_pe = plan_eval._load(str(gla), "cpu", dtype="bf16")
    gd = sorted({str(p.dtype) for n, p in m_pe.named_parameters() if ".gate." in n})
    saved = load_file(str(gla / "model.safetensors"))
    bit = all(torch.equal(saved[n], p.detach().float())
              for n, p in m_pe.named_parameters() if ".gate." in n)
    core = next(m_pe.parameters()).dtype
    print(f"[b] plan_eval._load: core={core} gate_dtypes={gd} gate_values_bit_exact_fp32={bit}")
    plan_eval_ok = core == torch.bfloat16 and gd == ["torch.float32"] and bit
    print(f"[b] plan_eval currently evaluates the fp32-gate model: {plan_eval_ok}")

    raise SystemExit(0 if (not vacuous and plan_eval_ok and d_clean <= 1e-4) else 1)


if __name__ == "__main__":
    main()
