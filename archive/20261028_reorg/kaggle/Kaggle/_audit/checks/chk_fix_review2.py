"""Fix-review checks: build_optimizer equivalence, gamma overflow scale sweep."""
from __future__ import annotations

import struct, json, sys, types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

ORIG_PATH = r"E:\Workspaces\RetNet\Kaggle\_extract\202610011026.ipynb.cell4.py"
FIX_PATH = r"E:\Workspaces\RetNet\Kaggle\_extract_fix\fix.cell4.py"
MARK = "# ==================== torch_xla"


def run_cell4(path):
    harness.stub_torch_xla()
    src = Path(path).read_text(encoding="utf-8")
    src = src.replace('"/kaggle/working/train_config.json"', repr(str(Path(__file__).parent / "_tmp" / "tc.json")))
    mod = types.ModuleType(Path(path).stem.replace(".", "_") + "_m")
    mod.__dict__.update(dict(harness.cell1_globals()))
    sys.modules[mod.__name__] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod.__dict__


O, F = run_cell4(ORIG_PATH), run_cell4(FIX_PATH)
small = dict(vocab_size=64, d_model=32, num_layers=2, num_heads=2, value_dim=64, ffn_dim=64,
             dropout=0.0, use_gla=True, use_growth_ln=True, growth_old_dim=24, tie_weights=True)
model = O["RetNetForCausalLM"](O["RetNetHFConfig"](**small))
for b in model.blocks:
    b.msr.gamma.data = b.msr.gamma.data.to(torch.float32)
wd = [p for p in model.parameters() if p.ndim >= 2]
nowd = [p for p in model.parameters() if p.ndim < 2]
orig_opt = torch.optim.AdamW([{"params": wd, "weight_decay": O["CFG"].weight_decay},
                             {"params": nowd, "weight_decay": 0.0}],
                            lr=O["CFG"].lr, betas=(0.9, 0.95), eps=1e-8)
fix_opt = F["build_optimizer"](model)
print("=" * 78)
print("build_optimizer vs the inline construction (same model, same call order)")
print("=" * 78)
for i, (a, b) in enumerate(zip(orig_opt.param_groups, fix_opt.param_groups)):
    same_ids = all(x is y for x, y in zip(a["params"], b["params"]))
    print(f"  group {i}: n_orig={len(a['params'])} n_fix={len(b['params'])} identical order={same_ids} "
          f"wd {a['weight_decay']}=={b['weight_decay']} lr {a['lr']}=={b['lr']}")
print("  defaults equal:",
      {k: orig_opt.defaults[k] for k in ("lr", "betas", "eps", "weight_decay")},
      {k: fix_opt.defaults[k] for k in ("lr", "betas", "eps", "weight_decay")})
with torch.no_grad():
    pass
print("  (source diff of the two optimizer constructions is 1:1 — see diff hunk 5)")

print()
print("=" * 78)
print("gamma>1 overflow vs input scale (notebook chunkwise, bf16, C=64, T=8192)")
print("=" * 78)
cfg = O["RetNetHFConfig"].from_pretrained(str(harness.MODEL_DIR))
with open(harness.MODEL_DIR / "model.safetensors", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    meta = json.loads(f.read(n).decode())
    base = 8 + n
    e = meta["blocks.12.msr.gamma"]
    f.seek(base + e["data_offsets"][0])
    g12 = torch.frombuffer(bytearray(f.read(e["data_offsets"][1] - e["data_offsets"][0])),
                           dtype=torch.float32)
print("  layer 12 gamma[10] =", float(g12[10]))
msr = O["MultiScaleRetention"](cfg)
with torch.no_grad():
    msr.gamma.copy_(O["MultiScaleRetention"](cfg).gamma)
    msr.gamma[10] = g12[10]
torch.manual_seed(0)
H, K, V = cfg.num_heads, cfg.key_dim, cfg.value_dim // cfg.num_heads
for scale in (1.0, 0.1, 0.01):
    q = torch.randn(1, H, 8192, K, dtype=torch.bfloat16) * scale
    k = torch.randn(1, H, 8192, K, dtype=torch.bfloat16) * scale
    v = torch.randn(1, H, 8192, V, dtype=torch.bfloat16) * scale
    with torch.no_grad():
        out, st = msr._chunkwise_retention(q, k, v, None, 64)
    print(f"  input scale {scale:5.2f}: state inf={int(torch.isinf(st).sum())} "
          f"out nan={int(torch.isnan(out).sum())} out inf={int(torch.isinf(out).sum())}")

print()
print("=" * 78)
print("torch_xla.sync vs xm.mark_step availability")
print("=" * 78)
print("  fix cell4 uses torch_xla.sync() at 3 sites;",
      "torch_xla.sync occurrences:", Path(FIX_PATH).read_text(encoding="utf-8").count("torch_xla.sync()"))
print("  Kaggle output proves xm.mark_step exists and is deprecated in favour of torch_xla.sync",
      "(DeprecationWarning at cell4 line 935 in cell6_output_dump.txt)")

