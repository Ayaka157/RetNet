# tests/ — verification suite (v3)

Flat pytest suite covering both the current **SWA-RetNet-v2 / Tide** mainline and the legacy **v21** stack. Run from the repository root:

```powershell
python -m pytest tests -q
```

Run **without** `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE` exported (`test_growth_trainable` exercises the legacy fast-kernel path built under `torch.inference_mode()` if `RETNET_FAST_CHUNKWISE` is set).

| Group | Files |
| --- | --- |
| **SWA-RetNet-v2 & Tide** | `test_retnet_v2.py` (513M architecture, Delta-Retention chunkwise/recurrent equivalence, O(1) cache), `test_sft_v3_tide.py` (SFT v3 `code=2` filler masking, balanced `<|think|>`, dataset/trainer invariants) |
| **Dual-model serving (`serve v4`)** | `test_serve_dual_model.py` (v2/v21 slots, 5-mode thinking guardrails, premature-EOS `<|/think|>` close, 64-turn budget), `test_play_accounts.py`, `test_play_titles.py`, `test_play_v2_prompt.py` |
| **Legacy v21 model math** | `test_model.py`, `test_fast_chunkwise.py`, `test_parallel_chunkwise_equiv.py`, `test_head_group_norm.py` |
| **Legacy v21 training stack** | `test_plan_pipeline.py`, `test_plan_integration.py`, `test_plan_gc.py`, `test_plan_reschedule.py`, `test_control.py`, `test_live_params.py`, `test_no_decay_1d.py`, `test_train_config_guards.py`, `test_runner_lockstep.py`, `test_longdialog_*.py` |
| **Data & bench** | `test_build_scripts.py`, `test_eos_present.py`, `test_val_disjoint.py`, `test_longctx.py`, `test_checkers.py` (44 predicates), `test_bench_equivalence.py` |
| **Regressions** | `test_regressions_extra.py`, `test_growth_trainable.py`, `test_gamma_reinit.py`, `test_gla_gamma_init.py` |

See [`../docs/EVAL.md`](../docs/EVAL.md) §2 and [`../docs/TRAINING.md`](../docs/TRAINING.md) §2.
