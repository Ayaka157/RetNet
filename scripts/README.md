# scripts/ — data + evaluation tooling (tools v2, live)

The curated active tooling set. Exactly two sub-pipelines are allowed: [`repair/`](repair/README.md) and
[`longctx/`](longctx/README.md). Everything else that used to live here (the old `scripts/linux/` remote
launch/watchdog helpers, one-off probes, superseded builders/launchers) is archived under
`../archive/20261028_reorg/scripts_legacy/`. The one remote-instance helper kept live is
`setup_autodl_clone_ssh.ps1` (flat, per the no-new-nesting rule).

| Entry point | Role |
| --- | --- |
| `setup_autodl_clone_ssh.ps1` | configure the SSH alias for a rented AutoDL training instance |
| `build_flat_corpus.py`, `prepare_pretrain_v2.py`, `merge_shards.py` | external corpora → int16 flat token shards |
| `build_chat_mix_v13.py` (imports `build_chat_mix_v10.py`), `build_sft_mix.py`, `build_ctx_mix.py` | chat / SFT / context-mix packs |
| `bench_v3.py`, `compile_bench.py`, `bench_report.py` | benchmark build/run/report drivers |
| `repair/` | repair_v21 pipeline: data build, surgery, verify/audit, freeze, criterion evaluator, GLA probes |
| `longctx/` | long-context pipeline: within-doc pack builder, γ calibration, gate evaluator, chat-val, needle packs |
| `export_figures.py`, `plot_training_status.py` | regenerate `../figures/` from real logs |

Canonical status: **live**, part 4 of 10. Version: tools v2. Commands: [`../RUNBOOK.md`](../RUNBOOK.md);
data shapes: [`../docs/DATA.md`](../docs/DATA.md). These scripts do not train: training is launched via
`run_task.py` on rented AutoDL instances.
