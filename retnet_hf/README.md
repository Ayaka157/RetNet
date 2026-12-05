# retnet_hf/ — HF modeling & training stack (hf v2 + v2-SWA)

HuggingFace-compatible model implementations and training utilities for both the current **SWA-RetNet-v2 (513M)** mainline and the legacy **v21 (504M)** scalar RetNet line.

| File | Role |
| --- | --- |
| `modeling_retnet_v2.py` | **Current mainline:** 513M `RetNetV2Config` / `RetNetV2ForCausalLM` (19 Multi-Scale Gated Delta-Retention + 5 Local SWA `W=512` layers, FLA/FlexAttention/Liger + pure-PyTorch fallback) |
| `delta_kernel.py` | Pure-PyTorch chunkwise WY and step-by-step recurrent Delta-Retention reference kernels + L2-norm |
| `objective_loss.py` | Weighted multi-objective cross-entropy helpers |
| `modeling_retnet.py` | Legacy v21 `RetNetHFConfig` / `RetNetForCausalLM` (504M scalar RetNet, `GrowthLayerNorm`, GLA routing, fused-CE interlock) |
| `train.py` | Legacy v21 Trainer entry: preflight (surgery manifest), `SlabAudit`, `GammaGuard`, freeze hooks, LR groups |
| `plan.py` | Legacy v21 hot-loadable stage plan (data dirs, steps, LR, save cadence) |
| `control.py` | Legacy v21 external control flags: continue / stop / stop-after-checkpoint / save-now |
| `data.py` | Legacy v21 `PackedChatDataset` (`int16` + `wcode`) and flat-stage readers |
| `retention_fast.py`, `fused_ce.py` | Legacy v21 closed-form chunkwise kernel (`RETNET_FAST_CHUNKWISE`) and interlocked fused CE (off by default) |
| `gla_kernel.py`, `gla_train_patch.py` | Legacy experimental GLA-S gate kernel and patch (not used by any released checkpoint) |

Mainline training launches from the repo root via `scripts/retnet_v2/`; legacy v21 training launches via `run_task.py`.
See [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md), [`../docs/RETNET_V2_DESIGN.md`](../docs/RETNET_V2_DESIGN.md), and [`../docs/TRAINING.md`](../docs/TRAINING.md).
