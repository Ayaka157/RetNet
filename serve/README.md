# serve/ — play service (serve v2, live)

The FastAPI + SSE chat service. **Canonical deployment:** local `http://127.0.0.1:8077/play/`, public
`https://retnet.ayaka157.icu/play/` via a cloudflared tunnel; served model
`checkpoints/retnet_500m_repair_chat` (v21.1-chat, chat-val 2.2573), bf16, context 2048, one worker.

| File | Role |
| --- | --- |
| `retnet_play_server.py` | server: FIFO single worker, SSE streaming, recurrent decoding, `/play/api/health` |
| `index.html` | browser UI: streaming chat, stats under the reply, mobile layout, default 384 new tokens, AES preset |
| `start_play.ps1` | start / `-Status` / `-Stop` / `-Clean` / `-Foreground` / `-NoTunnel` for backend + connector + supervisor |
| `_play_supervisor.ps1` | watchdog: stops orphaned service processes if the launcher/backend dies |
| `DEPLOY.md` | original deployment mechanics (host names redacted, older model); current facts in `../docs/DEPLOY.md` |

Canonical status: **live**, part 5 of 10, version serve v2. Start here:
[`../docs/DEPLOY.md`](../docs/DEPLOY.md) and [`../RUNBOOK.md`](../RUNBOOK.md) §5. Running processes are
tracked in `logs/play_state.json` while the launcher-managed service is up.
