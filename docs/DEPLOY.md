# DEPLOY — play service, tunnel, accounts and UI

Current deployment (2026-11-29, **serve v4**). Single-worker local/tunnel demo serving **SWA-RetNet-v2 Tide (513M, 4k, 5-mode thinking)** by default, with live hot-switching to legacy **v21.3-chat (504M, 2k)** for comparison. Anonymous visitors get temporary chats; registered accounts get SQLite-persisted history, model-generated titles, and JSON/TXT export/import. Operational commands are in [`../RUNBOOK.md`](../RUNBOOK.md) §5.

## 1. What is running

| Item | Value |
| --- | --- |
| Local endpoint | `http://127.0.0.1:8077/play/` (binds `127.0.0.1` only) |
| Public endpoint | `https://retnet.ayaka157.icu/play/` (optional cloudflared tunnel) |
| Health check | `GET /play/api/health` — active `models`, `default_model`, `supports_thinking`, device/dtype, queue, tok/s, `context_max`, `accounts` |
| Default model (`v2`) | `D:\RetNet-backups\retnet_v2\milestone_sft_v3_tide` (`汐 / Tide`, 513,081,852 params, bf16, 4k context, 5-mode `<|think|>`) |
| Comparison model (`v21`) | `checkpoints/posttrain/chat_main_v211_replay` (legacy `v21.3-chat`, 504,179,896 params, bf16, 2k context) |
| Runtime & backend | `serve/v2_runtime.py` + `serve/retnet_play_server.py`, FastAPI + SSE, single worker thread, FIFO queue |
| Store & titles | `serve/play_store.py` (SQLite `logs/play_accounts.db`), `serve/play_titles.py` / `generate_v2_title` |
| Launcher & watchdog | `serve/start_play.ps1`, `serve/_play_supervisor.ps1`, state file `logs/play_state.json` |
| Thinking controls (`v2`) | `off` (0 tok, token 8 masked), `auto` (≤384 tok), `low` (≤160 tok), `medium` (≤420 tok), `high` (≤1024 tok); auto-closes `<|/think|>` on cap or premature EOS |
| Limits (`v2`) | `context ≤ 4096`, `max_new_tokens ≤ 2048` (default 1024), up to 64 history turns trimmed dynamically by token budget |

Last verified health payload on local RTX 3070: `"ok": true`, `"default_model": "v2"`, `"context_max": 4096`, `v2` (`汐 / Tide`, `supports_thinking: true`, ~17–20 tok/s) + `v21` (`v21.3-chat`, `supports_thinking: false`).

## 2. Model slots

- **`v2` (`SWA-RetNet-v2-0.5B-Tide`, default):** 513M hybrid linear model (19 gated Delta-Retention + 5 local SWA `W=512`), 4k context, strict O(1) inference state, 5-mode thinking control, and cross-turn anti-copy guard.
- **`v21` (`v21.3-chat`, legacy comparison):** retained so behavior and long-context differences can be checked directly in the same UI.

## 3. Start / stop / status

```powershell
.\serve\start_play.ps1 -NoTunnel            # local backend only (loads Tide v2 + legacy v21)
.\serve\start_play.ps1                      # backend + cloudflared tunnel
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean               # stale state file recovery
.\serve\start_play.ps1 -Foreground          # debug backend in foreground
.\serve\start_play.ps1 -V2Model D:\RetNet-backups\retnet_v2\milestone_sft_4k\stage2_final  # override v2 slot
```

Server flags: `--v2_model_dir`, `--v2_tokenizer`, `--v2_context 4096`, `--default_model auto|v2|v21`, `--model_dir`, `--tokenizer`, `--host 127.0.0.1`, `--port 8077`, `--root_path /play`, `--dtype bf16`, `--device auto`, `--workers 1`, `--max_waiting 8`, `--min_interval 1.0`, `--token`, `--accounts_db`.

## 4. Tunnel notes

- The connector is a normal process: `cloudflared tunnel --no-autoupdate run`, token supplied through
  an environment variable from the token file passed to `-TunnelTokenFile`; the token never appears on
  the command line or in logs.
- The Cloudflare public hostname must route **HTTP** to `127.0.0.1:8077` with **Path empty**. Filling a
  path such as `^/play` makes the root redirect unreachable (404); choosing HTTPS gives 502/522.
- No inbound port, no firewall rule, no router mapping is needed — cloudflared is outbound-only. The
  backend deliberately does not listen on `0.0.0.0`.
- Other cloudflared tunnels on this machine are not touched: the launcher only stops processes whose
  command line belongs to this service (`retnet_play_server.py`, `--no-autoupdate`, the quick-tunnel
  `--url http://127.0.0.1:8077`).
- Do not start a second copy of the service: one worker / one port. Check `-Status` first.

## 5. UI behaviour (what changed during the 2026-10 serving work)

`serve/index.html` is the whole front end; the fixes below are what makes it usable on a phone and with a
slow 0.5B model:

| Behaviour | Current implementation |
| --- | --- |
| Default system prompt (2026-10-29) | first load applies the **"简洁：直接回答" preset** (concise, ≤2 sentences, no reasoning); the user's edits are remembered in `localStorage` and "清空" restores no-instruction. Measured reason: with no instruction 17/18 prompts hit the 200-token cap and 16/18 leave an unclosed `<think>`; with the preset 3–6/18 and 1–2/18 across two runs (`docs/ANALYSIS.md` §3.4). The page is read per request, so a normal refresh picks up UI changes without restarting the service. |
| Stats placement | tokens/s, token count and timing are rendered **under the reply**, not mixed into the text |
| Mobile layout | responsive layout (full-width composer, safe-area padding, no horizontal scroll, readable long replies) |
| Default new tokens | 384 (was 160-era default); capped at 512 server-side |
| Sampling preset | "AES" preset in the UI (temperature/top-p/repetition settings tuned for chat) |
| Context overflow | when the conversation exceeds 2048, the trim keeps the BOS/system prompt and drops oldest turns — the conversation does not collapse to raw text |
| Multiturn context | the client sends reply **token ids**, not text (decode→encode is not identity in this vocabulary) |
| Think blocks | `<think>` content is dimmed; an unclosed block is flagged and auto-expanded in the UI |
| Markdown replies (2026-10-29) | assistant replies render as Markdown: fenced code blocks (including inline `文字：```python … ``` ` forms and still-streaming unclosed fences) with a language label and a 复制 button, inline code, bold/italic, headings, lists, quotes, and http(s)/mailto links. All model text is HTML-escaped before controlled tags are generated; user messages stay plain text. |
| LaTeX / math (2026-10-29) | inline `$…$` / `\(…\)` and display `$$…$$` / `\[…\]` are protected from Markdown and rendered with **KaTeX** (jsDelivr CDN, unpkg fallback). Code fences are never touched; if the CDN is unreachable the raw TeX stays visible. Per-message rendering is idempotent and re-renders during streaming. |
| Stop / cancel (2026-10-29) | the SSE stream starts with `{"type":"job","id":…}`; clicking 停止 calls `POST /api/cancel {id}` **and then** aborts the local stream. The worker checks the cancel flag on every token and stops within one token — `generating` turns false within ~0.1 s and queued users start immediately (previously the worker ran to `max_new_tokens`, health stayed "正在生成" and other users kept seeing 排队中). Closing the page (`pagehide`) also cancels. API clients can call the same endpoint with the id from the `job` event. |
| Settings panel (2026-10-29) | the context-length note is now a full-width row beside its select (it used to be crushed into a narrow grid column with a large empty area); the numeric sampling fields flow in one compact row; `…/play/#settings` opens the panel directly |
| Queue | when busy, the client receives `{"type":"queue","position":N}` and shows "N−1 waiting" |
| Safety rails | per-IP minimum interval, queue cap (`--max_waiting 8`, 503 when full), `max_new_tokens ≤ 512` |
| Accounts / login (2026-11-12) | header `登录 / 注册` opens an overlay dialog (登录/注册 tabs, Chinese errors, Enter submits); on load the page calls `GET api/auth/me`; logged-in header shows the username + `退出`. Anonymous visitors are temporary-chat only and see a hint that logging in saves history. |
| Saved conversations (2026-11-12) | logged-in users get a sidebar: `新对话`, conversation list (title or first-message fallback, `生成标题中…` while pending, updated time, delete with confirm, double-click to rename). Desktop = fixed left column, mobile = off-canvas drawer with a header toggle. Opening a conversation restores its messages through the same Markdown/KaTeX/think renderer; sending uses `conversation_id` and the server rebuilds multi-turn context. After `done.title_pending` the page polls the list until the auto title appears. |
| Export / import (2026-11-12) | a small toolbar/menu exports the open conversation (temporary or saved) as **data version** `.json` (all conversation parameters + per-message `meta`, restorable) or **plain text** `.txt` (dialogue lines only). `导入数据版` restores a `.json` file: logged-in → server-side import as a new owned conversation; anonymous → restored locally as a temporary chat. Export/import are disabled while a reply is streaming. |

## 6. Accounts, saved history, model-generated titles, export/import (serve v3, 2026-11-12)

Anonymous visitors keep the v2 behaviour — stateless, temporary chats only (client-held history,
nothing stored). A registered account gets persisted conversations and auto titles.

| Item | Implementation |
| --- | --- |
| Storage | SQLite, default `logs/play_accounts.db` (`--accounts_db PATH` / launcher `-AccountsDb PATH`); WAL; schema auto-created. Tables: `users`, `sessions`, `conversations`, `messages` |
| Passwords | PBKDF2-HMAC-SHA256, 200,000 iterations, 16-byte random salt per user; login errors are generic (no user enumeration) |
| Sessions | `retnet_sid` cookie: the browser holds a random token, the DB stores only its SHA-256; HttpOnly, SameSite=Lax, Path=/, Max-Age 30 d, `Secure` on https; 30-day sliding expiry; logout deletes the row |
| Accounts API | `GET /play/api/auth/me`, `POST /play/api/auth/{register,login,logout}`; attempts limited per IP (20 / 5 min; `--auth_max_attempts`, `--auth_window`) |
| Conversations API | `GET/POST /play/api/conversations`, `GET/PATCH/DELETE /play/api/conversations/{id}`, `POST /play/api/conversations/import` — cookie required; ownership enforced (cross-user ids → 404) |
| Chat with history | `POST /play/api/chat` + `conversation_id`: the server rebuilds the multi-turn context from the DB (8 turns) and the worker thread saves the exchange even if the client disconnects. SSE `done` gains `conversation_id`, `saved`, `title_pending`, `meta` |
| Token-id history | assistant rows store `reply_ids` (raw token ids) — this vocabulary has `<`/`>`/`/` as separate special tokens, so decode→encode is not identity; ids keep multi-turn prompts training-aligned |
| Auto titles | the first exchange of a conversation queues a tiny job on the same FIFO worker; the **same served model** (`serve/play_titles.py`, ≤24 new tokens, temp 0.4) generates a ≤40-char title stored with `title_status` `done`/`fallback`/`failed`; unusable model output falls back to the first 20 chars of the user's first message (`fallback`). No second model, no external API |
| Export | client-side download: **data version** `.json` (`format: "retnet-play-conversation"`, `version: 1`) with title/system/timestamps, top-level `params` (last sampling settings) and per-message `meta` (model, context, system, sampling params, token/timing stats), contents and `reply_ids`; **plain text** `.txt` with only the dialogue lines. Works for temporary and saved conversations |
| Restore | data-version file: logged-in → `POST /play/api/conversations/import` (new owned conversation; message order/`reply_ids`/`meta`/timestamps preserved); anonymous → restored client-side as a temporary chat. Plain text is not importable |

Limits: chat prompt ≤2,000 chars, system ≤1,200 chars, `max_new_tokens` ≤512, ≤8 history turns; import
≤1,000 messages, message ≤8,000 chars; title ≤40 chars. Auth endpoints are rate-limited per IP.

Operational: the DB is the only durable user data. Back it up by copying while the service is stopped
(or `sqlite3 logs/play_accounts.db ".backup logs/play_accounts.backup.db"` while running); deleting the
file resets all accounts and history. Changes to `retnet_play_server.py`, `play_store.py` or
`play_titles.py` need a service restart; `index.html` changes are live on refresh.

## 7. Operational facts

- **`index.html` changes are live on refresh** (the page is read per request). **Backend changes
  (`retnet_play_server.py`, `play_store.py`, `play_titles.py`) need a controlled restart:**
  `.\serve\start_play.ps1 -Stop` then
  `.\serve\start_play.ps1 -Model checkpoints/posttrain/chat_main_v211_replay` (the launcher also
  re-registers the connector; uptime resets). Do this when nobody is mid-generation; the 2026-10-29
  cancel fix was deployed this way, and so was serve v3.
- Sleep kills the service: the machine's power settings are AC/DC standby timeout 0 (verified). After a
  reboot the service and connector do **not** auto-start; run `start_play.ps1` again.
- `logs/serve.out`, `logs/serve.err`, `logs/tunnel-llm.*`, `logs/supervisor.out` are the runtime logs.
- Do not stop/restart the service while a training run or reorganisation is touching `serve/` or the
  served checkpoint; the current state must stay observable at `/play/api/health`.
- The model is a 0.5B role-play/chat model: it will confidently fabricate facts. The page says so.

`serve/DEPLOY.md` remains the original deployment-mechanics document (host names redacted, older model).
This page is the canonical current description; when they disagree, this page wins.
