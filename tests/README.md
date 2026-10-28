# tests/ — verification suite (v2, live)

Flat pytest suite for the mainline. Run from the repo root:

```powershell
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q
```

Run it **without** `RETNET_FAST_CHUNKWISE` exported: with the flag set, `test_growth_trainable` exercises
the legacy fast-kernel cache built under `torch.inference_mode()` and fails on torch 2.8 (pre-existing,
unrelated to training correctness).

| Group | Files |
| --- | --- |
| model math | `test_model`, `test_fast_chunkwise`, `test_parallel_chunkwise_equiv`, `test_head_group_norm` |
| training stack | `test_plan_pipeline`, `test_plan_integration`, `test_plan_gc`, `test_plan_reschedule`, `test_control`, `test_live_params`, `test_no_decay_1d`, `test_train_config_guards`, `test_runner_lockstep` |
| data | `test_build_scripts`, `test_eos_present`, `test_val_disjoint`, `test_longctx` |
| serving | `test_play_v2_prompt` |
| bench | `test_checkers` (44 predicates), `test_bench_equivalence` (bit-exact decoders) |
| regressions | `test_regressions_extra`, `test_growth_trainable`, `test_gamma_reinit`, `test_gla_gamma_init` |

Canonical status: **live**, part 7 of 10, version v2. This suite is the code-level gate before any paid
run; what it protects and why: [`../docs/EVAL.md`](../docs/EVAL.md) §7, [`../docs/TRAINING.md`](../docs/TRAINING.md) §4.
