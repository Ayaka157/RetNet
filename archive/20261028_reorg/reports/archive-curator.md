# archive-curator — reorg report (task-5)

Status: **DONE**. Scope: historical material → `archive/20261028_reorg/`; canonical `checkpoints/`,
`data_cache/`, `logs/` kept per `archive/20261028_reorg/PLAN.md` (+ ADDENDUM). The detailed move ledger is
`archive/20261028_reorg/INDEX.md` (bucket → original path → destination, counts, sizes, model MD5s).

- Member: `archive-curator`; shared task `task-5`.
- Date: 2026-10-28, ~22:10 Asia/Shanghai.
- Constraints honoured: no destructive git commands (none at all; nothing staged); play service on
  `127.0.0.1:8077` never stopped/restarted; `checkpoints/retnet_500m_repair_chat` stayed in place;
  no writes outside the assigned write scope; no new top-level dirs; no `README.md` created/deleted.
- Move mechanism: `Move-Item` (same volume, 0 extra bytes) for everything except the two canonical model
  dirs, which were **copied** from `archive/20261028_longctx_pull/models/` (sources kept).

## What moved (summary; full detail in INDEX.md)

| Bucket | Files | Size |
|---|---:|---:|
| `snapshots/` (`20261024_Submit_pre-audit`, `20261024_verification`) | 118 | 1.51 MiB |
| `legacy_dir/legacy` | 60 | 0.65 MiB |
| `kaggle/Kaggle` | 134 | 1.28 MiB |
| `research/research` | 73 | 147.83 MiB |
| `papers/Papers` | 17 | 24.07 MiB |
| `hf_cache/hf_cache` | 310 | 1.01 MiB |
| `checkpoints_legacy/` (7 pre-repair dirs) | 36 | 18,253.28 MiB |
| `data_legacy/` (18 superseded packs) | 120 | 32,022.15 MiB |
| `logs_legacy/` (34 run dirs + 114 loose log files) | 782 | 5,896.07 MiB |
| **Total archived** | **1,650** | **59,085,002,324 B = 59.09 GB / 55.03 GiB** |

Copied **into** live `checkpoints/`: `retnet_500m_repair_heldout` + `longctx_16k` (4,033,512,580 B total,
MD5-verified; source copies kept under `archive/20261028_longctx_pull/models/`).

New slim canonical evidence dir: `logs/repair_v21/` — 16 top-level result summaries + `_post_r2.sh` copied from
`logs/repair_v21_planner/` **before** that dir was moved to `logs_legacy/` (1.90 MiB).

Deleted (regenerable caches only): root `__pycache__/`, root `.pytest_cache/`, and 8 `__pycache__/` dirs inside
the archive buckets (72 `.pyc`). Nothing tracked/evidence-like was deleted.

## Verification (post-move)

### Canonical checkpoints — all present, sizes identical, MD5 verified

| Dir | `model.safetensors` bytes | `config.json` | MD5 | Check |
|---|---:|---|---|---|
| `checkpoints/retnet_500m_v21_export` | 2,016,755,680 | yes (552 B) | `53889BE5F8A203A05CBB808BB08D8516` | exists |
| `checkpoints/retnet_500m_repair_heldout` | 2,016,755,680 | yes (610 B) | `8CE42EBAC3720A7AC5C4918862797A30` | **dest MD5 == archive source MD5** |
| `checkpoints/retnet_500m_repair_chat` | 2,016,755,680 | yes (610 B) | `9C352388635A12FE80543D753DBE7799` | exists, untouched (served) |
| `checkpoints/longctx_16k` | 2,016,755,680 | yes (610 B) | `18B9B986BA546B776D5EA9BFDE5895AD` | **dest MD5 == archive source MD5** |

`checkpoints/` contains exactly these 4 dirs (8 files, 8,067,025,102 B). Archive sources still present with
2 files each (2,016,756,290 B per dir).

### Canonical data — all present

`data_cache/` contains exactly: `chat_pack_v13` (6 files / 1,586.52 MiB), `pretrain_v2` (63 / 5,372.66),
`repair_main` (46 / 4,400.73), `repair_anneal` (30 / 2,860.71), `longctx` (13 / 1,312.41), `needle` (9 / 121.88),
`val_pack` (2 / 12.75), `wikitext103_v16k` (3 / 951.59), `wikitext2` (3 / 23.65), `nonhf` (2,318 / 467.66),
plus the 3 metadata files read by live scripts (`index.json`, `INDEX.md`, `dataset_survey.json`).
No other dirs. Live `tests/` references (`data_cache/{chat_pack_v13,pretrain_v2,longctx,repair_main}`) all resolve.

### Canonical logs — all present

`logs/` contains exactly: `longctx/` (23 files), `needle/` (empty dir), `repair_v21/` (16 files, 1.90 MiB),
`serve.out`, `serve.err`, `tunnel-llm.out`, `tunnel-llm.err` (last two locked by the live tunnel process).
No other entries.

### Live serve

`http://127.0.0.1:8077/play/api/health` after all moves:

```json
{"ok":true,"model":"checkpoints/retnet_500m_repair_chat","device":"cuda","dtype":"bf16",
 "params":504179896,"workers":1,"queue":0,"generating":false,"served":55,
 "uptime_s":50782.1,"context_max":2048}
```

`ok:true`, model path unchanged, uptime continuous (service never restarted).

### Disk

E: before used 473.59 GiB / free 170.13 GiB → after used 477.36 GiB / free 166.38 GiB
(∆ +3.77 GiB = the two canonical model copies; all moves were same-volume renames).

### Git

No git commands run (no `add`/`checkout`/`reset`/`clean`/`commit`). Tracked trees under this scope
(`20261024_*`, `legacy/`, `Kaggle/`, `research/`, `Papers/`) now show as deletions + untracked additions in the
working tree for the Lead's final commit; `checkpoints/`, `data_cache/`, `logs/`, `hf_cache/` are gitignored.
`git status` output also contains other members' concurrent changes.

## Deviations from PLAN

1. `logs/needle/` existed as an **empty** dir at survey (0 bytes), disappeared during concurrent reorg activity
   before this member touched it, and was recreated empty to keep the canonical path. No file was lost (it was
   empty); needle/long-context evidence lives in `logs/longctx/` and
   `archive/20261028_longctx_pull/logs/longctx/`.
2. `g4_summary.json`, `_gates_final.py`, `_lc_gates.py` were **not** in `logs/repair_v21_planner/` (verified
   recursively). `_gates_final.py` / `_lc_gates.py` already live in canonical `logs/longctx/` and stayed there.
   Everything the planner had at top level (`*.json`, `*.md` (none), `_post_r2.sh`) was copied to `logs/repair_v21/`.
3. `logs/tunnel-llm.{out,err}` could not be moved (Windows file lock of the running SSH tunnel); kept live. All
   other 114 loose log files moved to `logs_legacy/`.
4. `data_cache` metadata files kept (not packs): live scripts read them; `index.json`/`INDEX.md` are now stale
   w.r.t. archived packs (regenerate with `scripts/build_data_index.py` if desired).

## Blockers

None. Two locked live files (§3) are expected and documented. No check failed; no lead action needed beyond the
final commit/merge and per-bucket READMEs (`docs-rewriter`).

## Post-move housekeeping (for Lead's final commit)

- `docs-rewriter` added `README.md` files to live dirs (`checkpoints/`, `data_cache/`, `logs/`) and to archive
  buckets after this member's moves — expected, not part of this ledger.
- Root `__pycache__/` + `.pytest_cache/` were deleted twice (they reappear when `pytest` runs; `code-mainline`
  runs the suite). `.pytest_cache/` is not covered by `.gitignore` (only `__pycache__/` is) — consider adding it
  or deleting before the commit.
- Final re-check after all neighbours' writes: canonical model files present (4 × 2,016,755,680 B), canonical
  data/log dirs present, serve `ok:true` with continuous uptime, E: free 166.38 GiB. No git commands were run.

