# logs/ — local runtime logs & offline evaluation outputs (gitignored)

Runtime and evaluation artefacts live on disk only (gitignored).

- **Play service (`serve/`):** `play_state.json` (active PIDs managed by `serve/start_play.ps1`), `play_accounts.db` (SQLite account & conversation store), `serve.out` / `serve.err`, and optional tunnel logs.
- **Offline evaluations:** JSON/JSONL outputs from `scripts/retnet_v2/eval_context_v2.py`, `eval_full_comparison.py`, and legacy `scripts/repair/`, `scripts/longctx/`, and `scripts/chat_behaviour_suite.py` runs.

Durable measured results are published in [`../docs/RESULTS.md`](../docs/RESULTS.md) and the bilingual technical reports under [`../docs/papers/`](../docs/papers/).
