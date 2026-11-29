# `serve/` Deployment Notes

For the current serving overview, dual-model slots (`SWA-RetNet-v2 Tide` + legacy `v21.3-chat`), 5-mode thinking controls, and accounts/history API, see [`../docs/DEPLOY.md`](../docs/DEPLOY.md).

## 1. Quick commands

```powershell
.\serve\start_play.ps1 -NoTunnel -V2Model <path-to-tide> -V2Tokenizer <path-to-tokenizer_32k.json>
.\serve\start_play.ps1 -PublicHost <your-domain> -TunnelTokenFile <path-to-token-file>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean
.\serve\start_play.ps1 -Foreground
```

Local defaults may optionally be placed in a gitignored `serve/local.env.ps1` script (loaded automatically by `start_play.ps1` when present).

## 2. Process management & safety

- **State file** (`logs/play_state.json`): records PIDs for `backend`, `connector`, `quickTunnel`, `supervisor`, and `launcher` for exact `-Status` / `-Stop` / `-Clean` control.
- **Supervisor** (`serve/_play_supervisor.ps1`): polls PIDs every 3 s and cleans up orphaned processes if the backend or connector exits unexpectedly.
- **Scoped stop rules:** only stops processes whose command lines match this service (`retnet_play_server.py`, `cloudflared ... --no-autoupdate`, or quick-tunnel `--url http://127.0.0.1:<port>`). Unrelated `cloudflared` processes are untouched.
- **Local binding:** the backend listens exclusively on `127.0.0.1:8077`. Optional public exposure goes through an outbound Cloudflare Tunnel (HTTP → `http://127.0.0.1:8077`, empty Path), requiring no open inbound ports or router port forwarding.
- **Credential handling:** tunnel tokens are read only from the explicitly configured `-TunnelTokenFile` and passed via the `TUNNEL_TOKEN` environment variable so they never appear on the command line or in logs.
