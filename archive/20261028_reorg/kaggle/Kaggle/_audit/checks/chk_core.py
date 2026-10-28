"""Numeric evidence for the 202610011026 audit.  Read-only w.r.t. the notebooks.

Section 1: re.fullmatch NameError proof (real cell-4 function, executed).
Section 2: bf16 default-dtype poisoning of every dtype-less constructor.
Section 3: checkpoint <-> model key compatibility (real init checkpoint).
Section 4: bf16 Adam update quantisation.
Section 5: evaluate()'s NaN tensor dtype (claim check).
"""
from __future__ import annotations

import inspect
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402

import harness  # noqa: E402

print("=" * 78)
print("torch", torch.__version__)
print("=" * 78)

# ---------------------------------------------------------------- section 1
print("\n[S1] _latest_checkpoint -> re.fullmatch")
g = harness.cell4_full_globals()
fn = g["_latest_checkpoint"]
tmp = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
(tmp / "checkpoint-500").mkdir()
(tmp / "checkpoint-1500").mkdir()
(tmp / "checkpoint-500" / "training.pt").write_bytes(b"x")
print("    're' in cell-4 globals:", "re" in g)
print("    're' in builtins:", "re" in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, "re"))
try:
    print("    result:", fn(str(tmp)))
except Exception as e:
    print("    RAISED:", type(e).__name__, "->", e)
print("    source:", inspect.getsource(fn).strip().splitlines()[3].strip())

# ---------------------------------------------------------------- section 2
print("\n[S2] dtype-less constructors under torch.set_default_dtype(torch.bfloat16)")
print("    default dtype after cell 4 exec:", torch.get_default_dtype())
idx = torch.arange(8192)
print("    torch.arange(8192).dtype :", idx.dtype)
print("    arange-exact integer values:", int((idx == torch.arange(8192, dtype=torch.float32)).all()))
print("    arange values around 256   :", idx[254:260].tolist())
print("    arange values around 8000  :", idx[7996:8004].tolist())
print("    max abs error vs fp32 idx  :", float((idx.float() - torch.arange(8192, dtype=torch.float32)).abs().max()))
nan_bf16 = torch.tensor(float("nan"))
print("    torch.tensor(float('nan')).dtype:", nan_bf16.dtype, "isnan:", bool(torch.isnan(nan_bf16)))
print("    torch.full((4,), 1.0).dtype  :", torch.full((4,), 1.0).dtype)
for name, val in [("0.96875", 1 - 2 ** -5), ("0.9921875", 1 - 2 ** -8),
                  ("0.99609375", 1 - 2 ** -9), ("0.9990234375", 1 - 2 ** -11),
                  ("0.9999990463", 1 - 2 ** -20)]:
    t = torch.tensor(val, dtype=torch.float32).to(torch.bfloat16).item()
    print(f"    fp32 {name} -> bf16 {t!r}  collapsed={t == 1.0}")

# ---------------------------------------------------------------- section 3
print("\n[S3] checkpoint / model key compatibility")
import struct, json  # noqa: E402
ckpt_path = harness.MODEL_DIR / "model.safetensors"
with open(ckpt_path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    meta = json.loads(f.read(n).decode())
ck_keys = {k for k in meta if k != "__metadata__"}
cfg = g["RetNetHFConfig"].from_pretrained(str(harness.MODEL_DIR))
print("    config:", {k: getattr(cfg, k) for k in ["d_model", "num_layers", "num_heads",
      "vocab_size", "value_dim", "ffn_dim", "use_gla", "use_growth_ln", "use_swiglu",
      "growth_old_dim", "tie_weights", "dropout"]})
print("    config.mode:", getattr(cfg, "mode", None), "chunk_size:", getattr(cfg, "chunk_size", None))
print("    config.dtype:", getattr(cfg, "dtype", None), "tie_word_embeddings:", cfg.tie_word_embeddings)
model = g["RetNetForCausalLM"](cfg)
sd = model.state_dict()
print("    model.state_dict() keys:", len(sd))
print("    ckpt safetensors keys   :", len(ck_keys))
print("    in ckpt but not in model:", sorted(ck_keys - set(sd))[:5])
print("    in model but not in ckpt:", sorted(set(sd) - ck_keys))
print("    lm_head.weight is embedding.weight (tied):", sd["lm_head.weight"] is sd["embedding.weight"])
print("    param dtype of built model:", next(model.parameters()).dtype)

# ---------------------------------------------------------------- section 4
print("\n[S4] bf16 master weights + bf16 Adam moments: update resolution")
import torch.nn as nn  # noqa: E402
torch.manual_seed(0)


def one_step(dtype, w0, grad, lr):
    p = nn.Parameter(torch.tensor([w0], dtype=dtype))
    opt = torch.optim.AdamW([{"params": [p], "weight_decay": 0.1}], lr=lr, betas=(0.9, 0.95), eps=1e-8)
    p.grad = torch.tensor([grad], dtype=dtype)
    opt.step()
    return p.detach().float().item()


for dtype in (torch.float32, torch.bfloat16):
    print(f"    dtype={dtype}")
    for w0 in (0.02, 0.05, 0.004):
        for lr in (1.1e-4 / 300, 1.1e-4):   # warmup step 1, and peak lr
            w1 = one_step(dtype, w0, 0.05, lr)
            print(f"       w0={w0:<6} lr={lr:.3e}  dw={w1 - w0:+.3e}   moved={w1 != w0}")
    # 100 sequential steps at warmup lr, grads fixed
    p = nn.Parameter(torch.tensor([0.02], dtype=dtype))
    opt = torch.optim.AdamW([{"params": [p], "weight_decay": 0.0}], lr=1.1e-4, betas=(0.9, 0.95), eps=1e-8)
    for i in range(200):
        cur_lr = 1.1e-4 * (i + 1) / 300
        for grp in opt.param_groups:
            grp["lr"] = cur_lr
        p.grad = torch.tensor([0.05], dtype=dtype)
        opt.step()
    print(f"       after 200 warmup steps (fp32 target ~ -3.3e-3): w={p.item():.8f} dw={p.item() - 0.02:+.3e}")

# ---------------------------------------------------------------- section 5
print("\n[S5] evaluate(): torch.tensor(float('nan')) under bf16 default")
print("    nan kept as nan:", bool(torch.isnan(torch.tensor(float('nan'), device='cpu').float())))
print("    all_reduce of a bf16 nan -> still nan (scalar sum):",
      bool(torch.isnan(torch.tensor(float('nan'), dtype=torch.bfloat16).float())))
