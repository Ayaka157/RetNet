# retnet_hf/

HuggingFace-compatible model definitions and training utilities for SWA-RetNet-v2 (`513M`) and the legacy v21 (`504M`) scalar RetNet line.

- `modeling_retnet_v2.py` — 513M `RetNetV2Config` / `RetNetV2ForCausalLM` (19 gated Delta-Retention + 5 local SWA `W=512`, FLA/FlexAttention/Liger + pure-PyTorch fallback).
- `delta_kernel.py` — pure-PyTorch chunkwise WY and step-by-step recurrent Delta-Retention kernels + L2-norm.
- `objective_loss.py` — weighted multi-objective cross-entropy helpers.
- `modeling_retnet.py` — legacy v21 `RetNetHFConfig` / `RetNetForCausalLM` (504M scalar RetNet, `GrowthLayerNorm`, GLA routing, fused-CE interlock).
- `train.py`, `plan.py`, `control.py`, `data.py` — legacy v21 Trainer stack (hot-loadable stage plans, stop/save flags, `SlabAudit`, `GammaGuard`, packed/flat readers).
- `retention_fast.py`, `fused_ce.py`, `gla_kernel.py`, `gla_train_patch.py` — legacy v21 closed-form chunkwise kernel, interlocked fused CE (off by default), and experimental GLA-S gate code.

See [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) and [`../docs/TRAINING.md`](../docs/TRAINING.md).
