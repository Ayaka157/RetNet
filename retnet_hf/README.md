# retnet_hf/ — HF training stack (hf v2, live)

The HuggingFace-format training stack: model wrapper, trainer, hot-loadable stage plan, data readers and
the liveness/guard hooks added by the 2026-10 repair round. Source package (tracked in git); only
`__pycache__/` is generated.

| File | Role |
| --- | --- |
| `modeling_retnet.py` | `RetNetHFConfig`, `MultiScaleRetention`, `GrowthLayerNorm`, GLA routing, fused-CE interlock |
| `train.py` | Trainer entry: preflight (surgery manifest), `SlabAudit`, `GammaGuard`, freeze hooks, LR groups |
| `plan.py` | stage plan (data dirs, steps, LR, save cadence) — reloadable at stage boundaries |
| `control.py` | external control flags: continue / stop / stop-after-checkpoint / save-now |
| `data.py` | `PackedChatDataset` (int16 + wcode) and flat-stage readers |
| `retention_fast.py`, `fused_ce.py` | closed-form chunkwise kernel; fused cross-entropy (interlocked off by default) |
| `gla_kernel.py`, `gla_train_patch.py` | optional GLA-S gate probe — not used by any released checkpoint |

Canonical status: **live**, part 2 of 10. Version: hf v2. **Training runs on rented AutoDL GPU
instances**, launched from the repo root with `run_task.py`; the local machine does not train the model.
See [`../docs/TRAINING.md`](../docs/TRAINING.md) and [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).
