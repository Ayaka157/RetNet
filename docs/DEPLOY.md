# DEPLOY — play service, tunnel, accounts and UI

Current deployment (**serve v4**). Single-worker local/tunnel demo serving **SWA-RetNet-v2 Tide (513M, 4k, 5-mode thinking)** by default, with live hot-switching to legacy **v21.3-chat (504M, 2k)** for comparison. Anonymous visitors get temporary chats; registered accounts get SQLite-persisted history, model-generated titles, and JSON/TXT export/import. Operational commands are in [`../RUNBOOK.md`](../RUNBOOK.md) §4.

## 1. Service overview

| Item | Value |
| --- | --- |
| Local endpoint | `http://127.0.0.1:8077/play/` (binds `127.0.0.1` only) |
| Public endpoint | Optional `cloudflared` tunnel (`-PublicHost <your-domain>`) |
| Health check | `GET /play/api/health` — active `models`, `default_model`, `supports_thinking`, device/dtype, queue, tok/s, `context_max`, `accounts` |
| Default model (`v2`) | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` (`汐 / Tide`, 513,081,852 params, bf16, 4k context, 5-mode `<|think|>`) |
| Comparison model (`v21`) | `Ayaka157/RetNet-0.5B-v21.3-chat` (legacy `v21.3-chat`, 504,179,896 params, bf16, 2k context) |
| Runtime & backend | `serve/v2_runtime.py` + `serve/retnet_play_server.py`, FastAPI + SSE, single worker thread, FIFO queue |
| Store & titles | `serve/play_store.py` (SQLite `logs/play_accounts.db`), `serve/play_titles.py` / `generate_v2_title` |
| Launcher & watchdog | `serve/start_play.ps1`, `serve/_play_supervisor.ps1`, state file `logs/play_state.json` |
| Thinking controls (`v2`) | `off` (0 tok, token 8 masked), `auto` (≤384 tok), `low` (≤160 tok), `medium` (≤420 tok), `high` (≤1024 tok); auto-closes `<|/think|>` on cap or premature EOS |
| Limits (`v2`) | `context ≤ 4096`, `max_new_tokens ≤ 2048` (default 1024), up to 64 history turns trimmed dynamically by token budget |

Verified health payload on a single RTX 3070 (8 GB): `"ok": true`, `"default_model": "v2"`, `"context_max": 4096`, `v2` (`汐 / Tide`, `supports_thinking: true`, ~18–20 tok/s) + `v21` (`v21.3-chat`, `supports_thinking: false`).

## 2. Model slots

- **`v2` (`SWA-RetNet-v2-0.5B-Tide`, default):** 513M hybrid linear model (19 gated Delta-Retention + 5 local SWA `W=512`), 4k context, strict O(1) inference state (14.79 MiB cache), 5-mode thinking control, and cross-turn anti-copy guard.
- **`v21` (`v21.3-chat`, legacy comparison):** retained so behavior and long-context differences can be checked directly in the same UI.

## 3. Start / stop / status

```powershell
.\serve\start_play.ps1 -NoTunnel -V2Model <path-to-tide> -V2Tokenizer <path-to-tokenizer_32k.json>
.\serve\start_play.ps1 -PublicHost <your-domain> -TunnelTokenFile <path-to-token-file>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean               # stale state file recovery
.\serve\start_play.ps1 -Foreground          # debug backend in foreground
```

You can also place local default overrides in a gitignored `serve/local.env.ps1` file (loaded automatically by `start_play.ps1` when present) or pass them via environment variables (`RETNET_V2_MODEL`, `RETNET_V2_TOKENIZER`, `CF_TUNNEL_TOKEN_FILE`).

Server flags: `--v2_model_dir`, `--v2_tokenizer`, `--v2_context 4096`, `--default_model auto|v2|v21`, `--model_dir`, `--tokenizer`, `--host 127.0.0.1`, `--port 8077`, `--root_path /play`, `--dtype bf16`, `--device auto`, `--workers 1`, `--max_waiting 8`, `--min_interval 1.0`, `--token`, `--accounts_db`.

## 4. Tunnel notes

- The connector runs `cloudflared tunnel --no-autoupdate run`, with the token supplied via the `TUNNEL_TOKEN` environment variable from `-TunnelTokenFile`; the token never appears on the command line or in logs.
- Configure the Cloudflare public hostname to route **HTTP** to `127.0.0.1:8077` with **Path empty**.
- No inbound port or firewall rule is needed — `cloudflared` is outbound-only, and the backend binds `127.0.0.1` exclusively.
- Unrelated `cloudflared` processes on the host are never stopped; the launcher only matches processes belonging to this service.

## 5. UI features

`serve/index.html` is the standalone frontend (read per request, so UI edits apply on browser refresh without restarting the backend):

- **Model & thinking controls:** top-bar switcher between `v2` (Tide 4k) and `v21` (legacy 2k), plus 5-mode thinking selector (`关闭 / 自动 / 轻 / 中 / 深`) when `v2` is active.
- **Markdown & LaTeX:** Assistant replies render Markdown (fenced code blocks with copy buttons, tables, lists, links) and KaTeX math (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`). `<think>` blocks render in a collapsible dimmed section.
- **Cancellation:** `/api/chat` SSE emits `{"type":"job","id":...}`; clicking 停止 calls `POST /play/api/cancel` and aborts the stream so the worker halts at the next token.
- **Token-budget multi-turn history:** Dynamically packs up to 64 prior turns within the 4,096-token budget while always keeping the system prompt (`v2` slot).

## 6. Accounts, saved history, auto titles, export/import

Anonymous visitors keep stateless temporary chats; registered accounts persist conversations in SQLite (`logs/play_accounts.db` by default):

| Item | Implementation |
| --- | --- |
| Storage | SQLite WAL (`users`, `sessions`, `conversations`, `messages`); override path via `--accounts_db` / `-AccountsDb` |
| Passwords | PBKDF2-HMAC-SHA256, 200,000 iterations, 16-byte random salt per user |
| Sessions | `retnet_sid` cookie (HttpOnly, SameSite=Lax, 30-day sliding expiry, SHA-256 stored in DB) |
| Accounts API | `GET /play/api/auth/me`, `POST /play/api/auth/{register,login,logout}` (rate-limited per IP) |
| Conversations API | `GET/POST /play/api/conversations`, `GET/PATCH/DELETE /play/api/conversations/{id}`, `POST /play/api/conversations/import` |
| Auto titles | Generates a ≤40-char title on the first exchange using the served model (`serve/play_titles.py` / `generate_v2_title`) |
| Export / Import | JSON (`format: "retnet-play-conversation"`, restorable) or plain text `.txt` |
