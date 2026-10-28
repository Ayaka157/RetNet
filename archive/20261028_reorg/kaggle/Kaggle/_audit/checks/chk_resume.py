"""Checkpoint save/load/resume evidence (real cell-4 functions, CPU, fake xm)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

g = harness.cell4_full_globals()
CFG = g["CFG"]
Config = g["RetNetHFConfig"]
Model = g["RetNetForCausalLM"]
_save = g["_save_checkpoint"]
_load = g["_load_checkpoint"]
_latest = g["_latest_checkpoint"]


class FakeXM:
    def is_master_ordinal(self, local=True):
        return True

    def save(self, data, path, master_only=True):
        torch.save(data, path)

    def rendezvous(self, tag, *a, **kw):
        return [b""]


xm = FakeXM()
tmp = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
out = tmp / "out"
out.mkdir()

cfg = Config(vocab_size=64, d_model=32, num_layers=1, num_heads=2, value_dim=64,
             ffn_dim=64, dropout=0.0, use_gla=True, use_growth_ln=True, growth_old_dim=24,
             tie_weights=True)
model = Model(cfg)
# replicate the cell-4 optimizer construction verbatim (L853-869)
wd = [p for p in model.parameters() if p.ndim >= 2]
nowd = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": wd, "weight_decay": CFG.weight_decay},
                         {"params": nowd, "weight_decay": 0.0}],
                        lr=CFG.lr, betas=(0.9, 0.95), eps=1e-8)
sched = g["CosineWithMinLRScheduler"](opt, warmup_steps=CFG.warmup_steps,
                                      total_steps=CFG.max_steps, min_lr=CFG.min_lr)
print("=" * 78)
print("A. optimizer group structure (same construction every run)")
print("=" * 78)
sd_opt = opt.state_dict()
print("  groups:", len(sd_opt["param_groups"]),
      "sizes:", [len(pg["params"]) for pg in sd_opt["param_groups"]],
      "wds:", [pg["weight_decay"] for pg in sd_opt["param_groups"]])
print("  ndim>=2 params:", len(wd), " ndim<2 params:", len(nowd),
      " total:", sum(1 for _ in model.parameters()))
print("  gamma ndim:", model.blocks[0].msr.gamma.ndim)

print()
print("=" * 78)
print("B. save/load round trip using the real cell-4 helpers")
print("=" * 78)
# two real training steps so the optimizer has state
x = torch.randint(0, 64, (2, 16))
for _ in range(2):
    out_ = model(input_ids=x, labels=x, wcodes=torch.ones_like(x))
    out_.loss.backward()
    opt.step()
    opt.zero_grad()
    sched.step()
for step in (2, 4):
    _save(model, opt, sched, step, 1.5, str(out), 3, xm, None)
print("  saved dirs:", sorted(p.name for p in out.glob("checkpoint-*")))
step, best = _load(model, opt, sched, out / "checkpoint-4")
print("  reload ->", "step=", step, "best_eval_loss=", best)
with torch.no_grad():
    model.blocks[0].msr.gamma.add_(0.0)
print("  gamma dtype after reload:", model.blocks[0].msr.gamma.dtype,
      " model param dtype:", model.embedding.weight.dtype)

print()
print("=" * 78)
print("C. pruning (keep=3) with the real _save_checkpoint")
print("=" * 78)
for step in (6, 8, 10):
    _save(model, opt, sched, step, 1.5, str(out), 3, xm, None)
print("  dirs now:", sorted(p.name for p in out.glob("checkpoint-*")))

print()
print("=" * 78)
print("D. resume with a differently-grouped optimizer (cross-version ckpt)")
print("=" * 78)
opt2 = torch.optim.AdamW(model.parameters(), lr=CFG.lr, betas=(0.9, 0.95), eps=1e-8)
try:
    _load(model, opt2, sched, out / "checkpoint-4")
    print("  1-group load: ok")
except Exception as e:
    print("  1-group load RAISED:", type(e).__name__, "->", str(e)[:120])

print()
print("=" * 78)
print("E. stray non-numeric checkpoint dir (pruning sort)")
print("=" * 78)
(out / "checkpoint-foo").mkdir()
try:
    _save(model, opt, sched, 12, 1.5, str(out), 3, xm, None)
    print("  save with stray dir: ok, dirs:",
          sorted(p.name for p in out.glob("checkpoint-*")))
except Exception as e:
    print("  save with stray dir RAISED:", type(e).__name__, "->", str(e)[:140])
(out / "checkpoint-foo").rmdir()
print()
print("=" * 78)
print("F. _latest_checkpoint with a checkpoint dir present")
print("=" * 78)
try:
    print("  latest:", _latest(str(out)))
except Exception as e:
    print("  RAISED:", type(e).__name__, "->", e)
