# serve/

Local/tunnel FastAPI + SSE chat service (`serve v4`). Serves **SWA-RetNet-v2 Tide (513M, 4k, 5-mode thinking)** by default and lets you switch to legacy **v21.3-chat (504M, 2k)** from the top bar.

- `v2_runtime.py` — SWA-RetNet-v2 Tide loader (BF16, O(1) recurrent decode), 5-mode `<|think|>` guardrails, 64-turn token-budget packing, cross-turn anti-copy check, and title generator (`generate_v2_title`).
- `retnet_play_server.py` — FastAPI + SSE server, single-worker FIFO queue, auth and conversation endpoints, `/play/api/health`.
- `index.html` — standalone browser UI (reloaded on each request): model switcher, thinking-mode picker, Markdown + KaTeX, collapsible `<think>`, cancellation, accounts sidebar, JSON/TXT export and import.
- `play_store.py` — SQLite WAL store for users (PBKDF2), hashed cookie sessions, conversations, and messages (no torch/FastAPI dependency).
- `play_titles.py` — same-model title generator for the legacy `v21` slot.
- `start_play.ps1`, `_play_supervisor.ps1` — Windows launcher (`-NoTunnel`, `-PublicHost`, `-Status`, `-Stop`, `-Clean`, `-Foreground`, optional gitignored `serve/local.env.ps1`) and process watchdog.
- `DEPLOY.md` — quick launcher and process-safety notes.

Full setup and API details live in [`../docs/DEPLOY.md`](../docs/DEPLOY.md) and [`../RUNBOOK.md`](../RUNBOOK.md).
