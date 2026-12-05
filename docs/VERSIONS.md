# Versions Summary

The full version table is in root [`../VERSIONS.md`](../VERSIONS.md).

As of 2026-12-05:
- **Active model line:** SWA-RetNet-v2 (`513M`, 19 gated Delta-Retention + 5 local SWA `W=512`, 32k bilingual BPE, 4k context):
  - `Ayaka157/SWA-RetNet-v2-0.5B-Base` (clean 4k base, `5.45B` tokens, 4k val CE `2.6035`)
  - `Ayaka157/SWA-RetNet-v2-0.5B-Tide` (SFT v3, 5,600 steps, 5-mode thinking, default served model)
- **Serving (`serve/`):** `serve v4` — dual-model FastAPI + SSE (`v2` Tide 4k + legacy `v21.3-chat` 2k), 5-mode thinking controls, 64-turn token-budget history, SQLite accounts and auto-titles.
- **Legacy v21 line (`504M` scalar RetNet):** `v21.0`, `v21.1`, `v21.1-chat`, `v21.3-chat`, `v21.2`, kept for comparison and reproducibility.
