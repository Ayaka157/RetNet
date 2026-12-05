# serve/ — dual-model play service (serve v4)

Single-worker FastAPI + SSE local/tunnel chat service serving **SWA-RetNet-v2 Tide (`513M`, 4k, 5-mode `<|think|>`)** by default, with live top-bar switching to legacy **v21.3-chat (`504M`, 2k)** for side-by-side comparison. Includes optional accounts, SQLite-persisted conversation history, model-generated titles, and JSON/TXT export & import.

| File | Role |
| --- | --- |
| `v2_runtime.py` | **Current mainline runtime:** loads `SWA-RetNet-v2-0.5B-Tide` (BF16, O(1) recurrent decode), enforces 5-mode `<|think|>` guardrails (`off/auto/low/medium/high`, premature-EOS `<|/think|>` auto-close), packs up to 64 prior turns within the 4k token budget, applies cross-turn anti-copy guard, and generates titles (`generate_v2_title`) |
| `retnet_play_server.py` | FastAPI + SSE dual-model server (`v2` Tide + legacy `v21`), single-worker FIFO queue, account/conversation endpoints, chat persistence, `/play/api/health` |
| `index.html` | Standalone browser UI (read per request): model switcher, 5-mode thinking selector, Markdown + KaTeX rendering, collapsible `<think>`, cancellation, accounts & sidebar, JSON/TXT export & import |
| `play_store.py` | SQLite WAL store (no torch/FastAPI dependency): PBKDF2 users, hashed HttpOnly cookie sessions, conversations, messages (`reply_ids`, per-turn `meta`), import/restore |
| `play_titles.py` | Same-model conversation title generation for the legacy `v21` slot |
| `start_play.ps1` | Windows launcher: `-NoTunnel`, `-PublicHost`, `-TunnelTokenFile`, `-V2Model`, `-V2Tokenizer`, `-Status`, `-Stop`, `-Clean`, `-Foreground`, `-AccountsDb`; optionally loads gitignored `serve/local.env.ps1` |
| `_play_supervisor.ps1` | Watchdog polling PIDs every 3 s to clean up orphaned service processes |
| `DEPLOY.md` | Quick launcher & process-safety notes |

Full serving architecture, API reference, and tunnel configuration: [`../docs/DEPLOY.md`](../docs/DEPLOY.md) and [`../RUNBOOK.md`](../RUNBOOK.md) §4.
