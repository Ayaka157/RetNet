# logs/ — canonical run evidence (live artefacts, gitignored)

Only current-run evidence is kept here; every other per-run log tree was moved to
`../archive/20261028_reorg/logs_legacy/` in the 2026-10-28 reorganisation.

| Path | Content |
| --- | --- |
| `longctx/` | long-context gate evidence: `gates_baseline.json`, `gates_final.json`, `longctx_eval.jsonl`, γ audit, pull/build scripts+logs |
| `needle/` | retrieval-pilot evidence (`needle_probe.jsonl` etc.) |
| `repair_v21/` | small summary set copied out of the 5.7 GB planner tree: `audit*.json`, `identity.json`, `tensors.json`, `data.json`, `gammasweep.json`, GLA probes, `_post_r2.sh` |
| `serve.out`, `serve.err`, `tunnel-llm.out`, `tunnel-llm.err` | play-service runtime logs |
| `behaviour/` | free chat-behaviour suite runs (`scripts/chat_behaviour_suite.py`): per-prompt JSONL + summary; `logs/analysis/` holds the 2026-10-29 analysis evidence (gitignored scratch) |
| `play_state.json` | written by `serve/start_play.ps1` while the launcher-managed service runs (pids for `-Status`/`-Stop`) |

Durable results are written up in [`../docs/RESULTS.md`](../docs/RESULTS.md); this directory is the raw
evidence, not the authoritative record. Do not delete a log tree without moving it to the archive bucket
and reporting it ([`../RUNBOOK.md`](../RUNBOOK.md) §6).
