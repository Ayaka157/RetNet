# tasks/ — run configs (v2, live)

Flat directory: one JSON per training run plus one stage plan per run. Read by `run_task.py`
(run config) and `retnet_hf/plan.py` (stage plan). Obsolete 272M-era configs and `start_*.bat`/`.ps1`
launchers are archived under `../archive/20261028_reorg/code_legacy/tasks_legacy/`.

| Config | Role |
| --- | --- |
| `repair_v21_r1.json` + `plan_repair_r1.json` | canonical repair R1: heal 14k + main 40k steps |
| `repair_v21_r2.json` + `plan_repair_r2.json` | canonical repair R2: anneal 22k + chat 5k steps |
| `longctx_run.json` + `plan_longctx.json` | canonical long-context Tier 0: 13k steps @ seq 16,384 |
| `longctx_run8k.json` + `plan_longctx_8k.json` | prepared 8k fallback (not used) |
| `needle_run.json` + `plan_needle.json` | retrieval pilot: 1.5k steps @16k (negative result, kept as record) |
| `repair_p05_rev.json`, `repair_p05_ctl.json`, `plan_p05.json` | P0.5 A/B arms from the repair round |
| `gla_*.json`, `plan_gla_*.json` | GLA-S probe ladder — not run (unfunded, optional) |
| `longctx_probe*.json`, `plan_longctx_probe*.json` | 16k staging/rate probes |

Canonical status: **live**, part 3 of 10, version v2. Stages/gates: [`../docs/TRAINING.md`](../docs/TRAINING.md);
training runs on rented AutoDL instances, not locally — see [`../RUNBOOK.md`](../RUNBOOK.md) §3.
