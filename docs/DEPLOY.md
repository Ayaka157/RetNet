# DEPLOY — play service, tunnel and UI

Current deployment (2026-10-28). The service is a demo: one generation at a time, no accounts, no
billing. Operational commands are in [`../RUNBOOK.md`](../RUNBOOK.md) §5.

## 1. What is running

| Item | Value |
| --- | --- |
| Local endpoint | `http://127.0.0.1:8077/play/` (backend binds `127.0.0.1` only) |
| Public endpoint | `https://retnet.ayaka157.icu/play/` (cloudflared tunnel) |
| Health check | `GET /play/api/health` — reports model, device, dtype, params, workers, queue, tok/s, context |
| Served model | `checkpoints/retnet_500m_repair_chat` (v21.1-chat), 504,179,896 params, bf16, context 2048 |
| Backend | `serve/retnet_play_server.py`, FastAPI + SSE, single worker thread, FIFO queue |
| Launcher | `serve/start_play.ps1` (backend + connector + supervisor as one lifecycle) |
| Watchdog | `serve/_play_supervisor.ps1`, polls every 3 s, cleans up orphaned pids |
| State file | `logs/play_state.json` (pids of backend / connector / quick tunnel / supervisor / launcher) |
| Tunnel | Cloudflare tunnel in token mode; public hostname → **HTTP** → `127.0.0.1:8077`, path empty |

Last verified health payload (excerpt): `"ok":true, "model":"checkpoints/retnet_500m_repair_chat",
"device":"cuda", "dtype":"bf16", "params":504179896, "workers":1, "queue":0, "context_max":2048`,
`last_tok_per_s` ≈ 25.5 on the local RTX 3070.

## 2. Why this model

`retnet_500m_repair_chat` is the **product chat model**: chat-val 2.2573 (both T1 ≤2.46 and stretch
≤2.30 met). Alternatives:

- `retnet_500m_repair_heldout` (headline v21.1) has the best held-out criterion (2.4885) but was not
  chat-tuned after the C-end; chat-val on it is 3.1064 — noticeably worse in conversation.
- `longctx_16k` (v21.2) restores some chat ability (2.6193) but is still worse than v21.1-chat, and its
  16k prefill is not suitable for the 3070 demo. It is not the serving default.

## 3. Start / stop / status

```powershell
.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat   # start (background, prints URL)
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean        # stale state file / hard kill recovery
.\serve\start_play.ps1 -Foreground   # debug backend in the foreground (no tunnel)
.\serve\start_play.ps1 -NoTunnel     # backend only
.\serve\start_play.ps1 -Token "pw"   # share link becomes …/play/?t=pw
```

Server flags (direct invocation): `--model_dir`, `--tokenizer`, `--host` (default `127.0.0.1`),
`--port 8077`, `--root_path /play`, `--dtype bf16`, `--device auto`, `--context 2048`, `--workers 1`,
`--max_waiting 8`, `--min_interval 1.0`, `--token`, `--warmup`.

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

## 6. Operational facts

- **`index.html` changes are live on refresh** (the page is read per request). **Backend changes
  (`retnet_play_server.py`) need a controlled restart:** `.\serve\start_play.ps1 -Stop` then
  `.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat` (the launcher also re-registers the
  connector; uptime resets). Do this when nobody is mid-generation; the 2026-10-29 cancel fix was
  deployed this way.
- Sleep kills the service: the machine's power settings are AC/DC standby timeout 0 (verified). After a
  reboot the service and connector do **not** auto-start; run `start_play.ps1` again.
- `logs/serve.out`, `logs/serve.err`, `logs/tunnel-llm.*`, `logs/supervisor.out` are the runtime logs.
- Do not stop/restart the service while a training run or reorganisation is touching `serve/` or the
  served checkpoint; the current state must stay observable at `/play/api/health`.
- The model is a 0.5B role-play/chat model: it will confidently fabricate facts. The page says so.

`serve/DEPLOY.md` remains the original deployment-mechanics document (host names redacted, older model).
This page is the canonical current description; when they disagree, this page wins.
