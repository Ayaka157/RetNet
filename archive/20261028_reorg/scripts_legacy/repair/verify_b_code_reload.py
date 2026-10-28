"""Reviewer B: does the P8.2 training path preserve the fp32 gate tensors exactly?

`reload_gates_fp32` loads the fp32 gate tensors from the safetensors file after a bf16
`from_pretrained`.  This checks bit-exactness of the training-path loader (CPU).
"""
from __future__ import annotations

import tempfile

import torch

from retnet_hf import RetNetForCausalLM, RetNetHFConfig
from retnet_hf.gla_train_patch import load_model_for_gla

cfg = RetNetHFConfig(vocab_size=64, d_model=32, num_layers=2, num_heads=2, value_dim=64,
                     ffn_dim=64, dropout=0.0, tie_weights=False, use_gla=False, use_swiglu=False,
                     use_growth_ln=False, gla_rank=8, gla_groups=1, gla_layers=None)
cfg.mode = "chunkwise"
cfg.chunk_size = 8
torch.manual_seed(1234)
m = RetNetForCausalLM(cfg).eval()
td = tempfile.mkdtemp()  # no auto-cleanup: HF keeps the safetensors mmap open on Windows
m.save_pretrained(td)
orig = {n: p.detach().clone() for n, p in m.named_parameters() if ".gate." in n}
back = load_model_for_gla(td, dtype=torch.bfloat16)
got = {n: p.detach() for n, p in back.named_parameters() if ".gate." in n}
core_dtype = next(back.parameters()).dtype
print(f"core dtype after load_model_for_gla: {core_dtype}")
bad = []
for n, p0 in orig.items():
    p1 = got[n]
    if p0.dtype != p1.dtype:
        bad.append(f"{n}: dtype {p0.dtype} -> {p1.dtype}")
        continue
    if not torch.equal(p0, p1):
        d = float((p0 - p1).abs().max())
        bad.append(f"{n}: values differ (max|d|={d:.3e})")
if bad:
    print("FAIL: gate tensors are not bit-exact after the training-path reload:")
    for b in bad[:8]:
        print("  -", b)
    raise SystemExit(1)
assert core_dtype == torch.bfloat16, core_dtype
print("PASS: all gate tensors bit-exact fp32 after load_model_for_gla")
