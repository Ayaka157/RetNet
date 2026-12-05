# Serving and Deployment

The play service (`serve/`, serve v4) is a single-worker FastAPI + SSE demo running on a single 8 GB GPU. It serves **SWA-RetNet-v2 Tide (513M, 4k, 5-mode thinking)** by default and lets you switch to legacy **v21.3-chat (504M, 2k)** in the top bar for side-by-side comparison. Anonymous visitors get temporary chats; registered accounts get SQLite-persisted history, model-generated titles, and JSON/TXT export and import.

## 1. Service setup

| Setting | Value |
| --- | --- |
| Local URL | `http://127.0.0.1:8077/play/` (binds `127.0.0.1` only) |
| Public URL | Optional outbound `cloudflared` tunnel (`-PublicHost <your-domain>`) |
| Health endpoint | `GET /play/api/health` (active models, default slot, thinking support, queue, tok/s, `context_max`, `accounts`) |
| Default model (`v2`) | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` (BF16, 4k context, 5-mode thinking, ~18–20 tok/s on RTX 3070) |
| Comparison model (`v21`) | `Ayaka157/RetNet-0.5B-v21.3-chat` (legacy BF16, 2k context) |
| Backend files | `serve/v2_runtime.py`, `serve/retnet_play_server.py`, `serve/play_store.py`, `serve/play_titles.py` |
| Launcher & watchdog | `serve/start_play.ps1`, `serve/_play_supervisor.ps1` (tracks PIDs in `logs/play_state.json`) |
| Thinking caps (`v2`) | `off` (token 8 masked), `auto` (≤384), `low` (≤160), `medium` (≤420), `high` (≤1024); auto-closes `<\|/think\|>` on cap or premature EOS |
| Generation limits (`v2`) | `context ≤ 4096`, `max_new_tokens ≤ 2048` (default 1024), up to 64 prior turns trimmed by token budget |

## 2. Starting and stopping

```powershell
.\serve\start_play.ps1 -NoTunnel -V2Model <path-to-tide> -V2Tokenizer <path-to-tokenizer_32k.json>
.\serve\start_play.ps1 -PublicHost <your-domain> -TunnelTokenFile <path-to-token-file>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean        # clean up stale state file
.\serve\start_play.ps1 -Foreground   # run backend in foreground for debugging
```

To avoid repeating paths every time, put your local defaults in a gitignored `serve/local.env.ps1` (auto-loaded by `start_play.ps1` when present) or set `RETNET_V2_MODEL`, `RETNET_V2_TOKENIZER`, and `CF_TUNNEL_TOKEN_FILE` in the environment.

Common server flags: `--v2_model_dir`, `--v2_tokenizer`, `--v2_context 4096`, `--default_model auto|v2|v21`, `--model_dir`, `--tokenizer`, `--host 127.0.0.1`, `--port 8077`, `--root_path /play`, `--dtype bf16`, `--device auto`, `--workers 1`, `--max_waiting 8`, `--min_interval 1.0`, `--token`, `--accounts_db`.

## 3. Cloudflare Tunnel

The backend never binds a public interface. When `-PublicHost` and `-TunnelTokenFile` are provided, `start_play.ps1` launches `cloudflared tunnel --no-autoupdate run` with the token passed through the `TUNNEL_TOKEN` environment variable (so it never shows up in process lists or logs). Point the Cloudflare public hostname to **HTTP** `127.0.0.1:8077` with an empty path. The stop script only matches processes belonging to this service and leaves unrelated `cloudflared` processes alone.

## 4. Web UI (`serve/index.html`)

`serve/index.html` is loaded from disk on every request, so frontend edits take effect on refresh without restarting the server. It includes the top-bar `v2` / `v21` switcher, the 5-mode thinking selector (`关闭 / 自动 / 轻 / 中 / 深`), Markdown + KaTeX rendering, collapsible `<think>` panels, mid-stream cancellation (`POST /play/api/cancel`), and dynamic 64-turn history packing within the 4k context budget.

## 5. Accounts, history, titles, and export/import

Anonymous visitors stay stateless (history lives in the browser). Registered users are stored in SQLite WAL (`logs/play_accounts.db` by default; override with `--accounts_db` / `-AccountsDb`):

| Piece | Details |
| --- | --- |
| Password hashing | PBKDF2-HMAC-SHA256, 200,000 iterations, 16-byte random salt per user |
| Sessions | `retnet_sid` HttpOnly cookie (`SameSite=Lax`, 30-day sliding expiry, SHA-256 hash stored in DB) |
| Auth endpoints | `GET /play/api/auth/me`, `POST /play/api/auth/{register,login,logout}` (rate-limited per IP) |
| Conversation endpoints | `GET/POST /play/api/conversations`, `GET/PATCH/DELETE /play/api/conversations/{id}`, `POST /play/api/conversations/import` |
| Auto titles | First exchange queues a short title job (≤40 chars) on the active model (`generate_v2_title` / `play_titles.py`) |
| Export / Import | Restorable JSON (`format: "retnet-play-conversation"`) or plain-text `.txt` |
