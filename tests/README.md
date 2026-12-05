# tests/

Flat pytest suite covering SWA-RetNet-v2, Tide SFT v3, dual-model serving, and the legacy v21 stack. Run from the repo root with `RETNET_FAST_CHUNKWISE` and `RETNET_FUSED_CE` unset:

```powershell
python -m pytest tests -q
```

(`RETNET_FAST_CHUNKWISE=1` triggers a legacy PyTorch 2.8 cache conflict inside `test_growth_trainable`.)

Test groups:
- SWA-RetNet-v2 & Tide: `test_retnet_v2.py`, `test_sft_v3_tide.py`
- Serving (`serve v4`): `test_serve_dual_model.py`, `test_play_accounts.py`, `test_play_titles.py`, `test_play_v2_prompt.py`
- Legacy v21 math & training: `test_model.py`, `test_fast_chunkwise.py`, `test_parallel_chunkwise_equiv.py`, `test_head_group_norm.py`, `test_plan_*.py`, `test_control.py`, `test_live_params.py`, `test_no_decay_1d.py`, `test_train_config_guards.py`, `test_runner_lockstep.py`, `test_longdialog_*.py`
- Data, bench & regressions: `test_build_scripts.py`, `test_eos_present.py`, `test_val_disjoint.py`, `test_longctx.py`, `test_checkers.py`, `test_bench_equivalence.py`, `test_regressions_extra.py`, `test_growth_trainable.py`, `test_gamma_reinit.py`, `test_gla_gamma_init.py`

See [`../docs/EVAL.md`](../docs/EVAL.md) for details.
