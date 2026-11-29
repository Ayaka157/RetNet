# tasks/ — legacy v21 run configs

Flat directory: one JSON per legacy `v21` training run plus its stage config, read by `run_task.py` and `retnet_hf/plan.py`.

| Config | Role |
| --- | --- |
| `repair_v21_r1.json` + `plan_repair_r1.json` | repair R1: heal 14k + main 40k steps |
| `repair_v21_r2.json` + `plan_repair_r2.json` | repair R2: anneal 22k + chat 5k steps |
| `longctx_run.json` + `plan_longctx.json` | long-context Tier 0: 13k steps @ seq 16,384 |
| `longctx_run8k.json` + `plan_longctx_8k.json` | prepared 8k configuration |
| `needle_run.json` + `plan_needle.json` | retrieval pilot: 1.5k steps @ 16k |
| `repair_p05_rev.json`, `repair_p05_ctl.json`, `plan_p05.json` | P0.5 A/B arms from the repair round |
| `gla_*.json`, `plan_gla_*.json` | experimental GLA-S probe configs |
| `longctx_probe*.json`, `plan_longctx_probe*.json` | 16k staging/rate probes |

Current SWA-RetNet-v2 / Tide training uses `scripts/retnet_v2/` directly; see [`../RUNBOOK.md`](../RUNBOOK.md).
