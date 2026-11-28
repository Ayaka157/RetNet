# serve/ — play service (serve v3, live)

The FastAPI + SSE chat service with optional accounts, saved history, model-generated conversation
titles and conversation export/import. **Canonical deployment:** local `http://127.0.0.1:8077/play/`,
public `https://retnet.ayaka157.icu/play/` via a cloudflared tunnel; served model
`checkpoints/posttrain/chat_main_v211_replay` (v21.3-chat), bf16, context 2048, one worker.

| File | Role |
| --- | --- |
| `retnet_play_server.py` | server: FIFO single worker, SSE streaming, recurrent decoding, accounts/conversation endpoints, chat persistence, `/play/api/health` |
| `index.html` | browser UI: streaming chat, login/registration, conversation sidebar, export/import, Markdown + KaTeX replies, stats, mobile layout, default 384 new tokens, AES preset |
| `play_store.py` | SQLite store: users (PBKDF2), cookie sessions (hashed tokens), conversations, messages (`reply_ids`, per-turn `meta`), import/restore — no torch/FastAPI dependency |
| `play_titles.py` | model-generated conversation titles: prompt building, sanitize/fallback, `generate_title` (same served weights, ≤24 tokens) |
| `start_play.ps1` | start / `-Status` / `-Stop` / `-Clean` / `-Foreground` / `-NoTunnel` for backend + connector + supervisor; `-AccountsDb` moves the store |
| `_play_supervisor.ps1` | watchdog: stops orphaned service processes if the launcher/backend dies |
| `DEPLOY.md` | original deployment mechanics (host names redacted, older model); current facts in `../docs/DEPLOY.md` |

Anonymous visitors are temporary-chat only (v2 behaviour: client-held history, nothing stored). Accounts
persist conversations in `logs/play_accounts.db` by default; a registered account's first exchange queues
a small title job on the same worker, so titles come from the served RetNet model itself. Data-format
export files include all conversation parameters and can be restored (logged-in → server import;
anonymous → local temporary chat); plain-text export is dialogue-only and not importable. Details:
[`../docs/DEPLOY.md`](../docs/DEPLOY.md) §6.

Canonical status: **live**, part 5 of 10, version serve v3. Start here:
[`../docs/DEPLOY.md`](../docs/DEPLOY.md) and [`../RUNBOOK.md`](../RUNBOOK.md) §5. Running processes are
tracked in `logs/play_state.json` while the launcher-managed service is up.
