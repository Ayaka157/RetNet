# Workspace archive index — reorg 2026-10-28

Status: reorg of the archive-curator scope is complete (shared task `task-5`).
Ledger owner: `archive-curator`. Measured: 2026-10-28 ~22:10 Asia/Shanghai.
Rule: the working tree at the repo root is the **mainline**; everything under `archive/` is **read-only evidence**.
Nothing tracked was deleted — evidence was **moved**, never removed. The only deletions are regenerable caches (§5).

Unit convention: `MiB` = 2^20 bytes (as reported by the measurement pass); disk figures in `GiB`.

- **Live** = current AutoDL-GPU mainline workflow artefacts (data build → `run_task.py` → pull → `serve/`).
- **Archived** = early attempts and superseded versions (local 3070/3090 runs, Kaggle TPU, 2026-08 generations,
  `research/` notes, `legacy/` code, audited 2026-10-24 snapshots, pre-repair packs/checkpoints/logs).

---

## 1. Live tree — current AutoDL mainline artefacts (authoritative)

Canonical copies/list per `PLAN.md`. These directories are the single live version of each part.
Per-directory `README.md` files are authored by `docs-rewriter` (one per functional part/bucket); they are not
part of this move ledger and are excluded from the counts below.

### 1.1 `checkpoints/` — canonical models (exactly 4 dirs, 8 files, 8,067,025,102 B = 7.51 GiB)

| Model dir | Role | Files | `model.safetensors` bytes | MD5 (`model.safetensors`) | Provenance |
|---|---|---:|---:|---|---|
| `retnet_500m_v21_export` | baseline v21.0 (criterion 3.5027) | 2 | 2,016,755,680 | `53889BE5F8A203A05CBB808BB08D8516` | pre-existing |
| `retnet_500m_repair_heldout` | headline repaired **v21.1** (criterion 2.4885) | 2 | 2,016,755,680 | `8CE42EBAC3720A7AC5C4918862797A30` | **copied** from `archive/20261028_longctx_pull/models/`; source kept; MD5 verified equal to source |
| `retnet_500m_repair_chat` | chat product **v21.1-chat** (chat-val 2.2573); served by `serve/` | 2 | 2,016,755,680 | `9C352388635A12FE80543D753DBE7799` | pre-existing, untouched (live serve) |
| `longctx_16k` | long-context **v21.2** (2k 2.5524; 16k long-tail 2.5942) | 2 | 2,016,755,680 | `18B9B986BA546B776D5EA9BFDE5895AD` | **copied** from `archive/20261028_longctx_pull/models/`; source kept; MD5 verified equal to source |

Copied-in bytes: 4,033,512,580 B (2 dirs × model + `config.json`). The archive sources
`archive/20261028_longctx_pull/models/{retnet_500m_repair_heldout,longctx_16k,retnet_500m_repair_chat}` remain in place.

### 1.2 `data_cache/` — canonical data packs (10 dirs + 3 metadata files, 2,496 files, 17,942,315,537 B = 16.71 GiB)

| Pack | Files | Size (MiB) |
|---|---:|---:|
| `chat_pack_v13` | 6 | 1,586.52 |
| `pretrain_v2` | 63 | 5,372.66 |
| `repair_main` | 46 | 4,400.73 |
| `repair_anneal` | 30 | 2,860.71 |
| `longctx` | 13 | 1,312.41 |
| `needle` | 9 | 121.88 |
| `val_pack` | 2 | 12.75 |
| `wikitext103_v16k` | 3 | 951.59 |
| `wikitext2` | 3 | 23.65 |
| `nonhf` | 2,318 | 467.66 |

Metadata files kept at `data_cache/` top level because live tooling reads them
(`scripts/build_data_index.py`, `scripts/build_dataset_table.py`, `scripts/hf_dataset_survey.py`):
`index.json` (0.20 MiB), `INDEX.md` (generated), `dataset_survey.json` (0.30 MiB).
Note: `index.json`/`INDEX.md` still list now-archived packs; regenerate with
`python scripts/build_data_index.py` if a canonical-only index is wanted.

### 1.3 `logs/` — canonical logs (43 files, 2,049,607 B = 1.95 MiB)

| Entry | Type | Files | Notes |
|---|---|---:|---|
| `logs/longctx/` | dir | 23 | current long-context pipeline evidence (`gates_final.json`, `longctx_eval.jsonl`, gamma audits, launcher scripts) |
| `logs/needle/` | dir | 0 | canonical path kept (see §7 deviation: it was empty) |
| `logs/repair_v21/` | dir | 16 | **new slim evidence dir**: top-level result summaries copied out of `logs/repair_v21_planner/` before archiving it (all top-level `*.json` + `_post_r2.sh`; 1.90 MiB) |
| `logs/serve.out`, `logs/serve.err` | file | 2 | live serve stdout/stderr (kept per `serve*` rule) |
| `logs/tunnel-llm.out`, `logs/tunnel-llm.err` | file | 2 | live SSH tunnel for the public play URL; **locked by the running tunnel process**, kept in place |

`logs/repair_v21/` contents: `audit.json`, `audit_slabs.json`, `audit_woken.json`, `coding_verify_extra.json`,
`ctxprobe.json`, `data.json`, `gammasweep.json`, `gla_bf16_delta_reviewerB.json`, `gla_equiv.json`,
`gla_identity.json`, `gla_time_CONTAMINATED_DO_NOT_USE.json`, `gla_time_reviewerB.json`, `identity.json`,
`loss_revived.json`, `tensors.json`, `_post_r2.sh`.

### 1.4 Serve (live, not moved)

`serve/` untouched. `http://127.0.0.1:8077/play/api/health` re-checked after all moves:

```json
{"ok":true,"model":"checkpoints/retnet_500m_repair_chat","device":"cuda","dtype":"bf16",
 "params":504179896,"workers":1,"queue":0,"generating":false,"served":55,
 "uptime_s":50749.2,"context_max":2048}
```

---

## 2. Archived buckets — early attempts / superseded artefacts (moved this round)

All destinations are under `archive/20261028_reorg/`. Relative structure is preserved
(original directory name kept inside the bucket).

| Bucket | Original path | Destination | Files | Size (MiB) |
|---|---|---|---:|---:|
| `snapshots/` | root `20261024_Submit_pre-audit/`, `20261024_verification/` | `snapshots/<name>/` | 118 | 1.51 |
| `legacy_dir/` | root `legacy/` | `legacy_dir/legacy/` | 60 | 0.65 |
| `kaggle/` | root `Kaggle/` | `kaggle/Kaggle/` | 134 | 1.28 |
| `research/` | root `research/` | `research/research/` | 73 | 147.83 |
| `papers/` | root `Papers/` | `papers/Papers/` | 17 | 24.07 |
| `hf_cache/` | root `hf_cache/` | `hf_cache/hf_cache/` | 310 | 1.01 |
| `checkpoints_legacy/` | `checkpoints/<7 dirs>` | `checkpoints_legacy/<name>/` | 36 | 18,253.28 |
| `data_legacy/` | `data_cache/<18 packs>` | `data_legacy/<name>/` | 120 | 32,022.15 |
| `logs_legacy/` | `logs/<34 run dirs>` + 114 loose top-level log files | `logs_legacy/<name>/`, files flat in `logs_legacy/` | 782 | 5,896.07 |
| **Total** | | | **1,650** | **59,085,002,324 B = 59.09 GB / 55.03 GiB** |

### 2.1 `snapshots/` — audited 2026-10-24 snapshots (1.51 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `20261024_Submit_pre-audit` | root `20261024_Submit_pre-audit/` | 88 | 1.31 |
| `20261024_verification` | root `20261024_verification/` | 30 | 0.20 |

### 2.2 `legacy_dir/` — old `legacy/` code tree (0.65 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `legacy` | root `legacy/` | 60 | 0.65 |

### 2.3 `kaggle/` — Kaggle TPU attempt (1.28 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `Kaggle` | root `Kaggle/` | 134 | 1.28 |

### 2.4 `research/` — early research notes + tokenizer experiments (147.83 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `research` | root `research/` | 73 | 147.83 |

### 2.5 `papers/` — paper sources/references (24.07 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `Papers` | root `Papers/` | 17 | 24.07 |

### 2.6 `hf_cache/` — HF download cache (1.01 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `hf_cache` | root `hf_cache/` | 310 | 1.01 |

### 2.7 `checkpoints_legacy/` — pre-repair / superseded checkpoints (18,253.28 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `_codecheck_gla` | `checkpoints/_codecheck_gla/` | 3 | 1,924.21 |
| `probe_500m` | `checkpoints/probe_500m/` | 2 | 1,923.33 |
| `repair_probe` | `checkpoints/repair_probe/` | 6 | 3,846.66 |
| `retnet_500m` | `checkpoints/retnet_500m/` | 2 | 1,923.33 |
| `retnet_500m_v15b` | `checkpoints/retnet_500m_v15b/` | 17 | 4,788.81 |
| `retnet_500m_v15b_ep2` | `checkpoints/retnet_500m_v15b_ep2/` | 3 | 1,923.47 |
| `retnet_500m_v15b_ep3` | `checkpoints/retnet_500m_v15b_ep3/` | 3 | 1,923.47 |

### 2.8 `data_legacy/` — superseded / early-attempt data packs (32,022.15 MiB)

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `_resume_probe` | `data_cache/_resume_probe/` | 4 | 0.02 |
| `a_grade` | `data_cache/a_grade/` | 13 | 5,178.13 |
| `chat_corpus` | `data_cache/chat_corpus/` | 9 | 1,947.62 |
| `chat_pack_v10` | `data_cache/chat_pack_v10/` | 6 | 1,385.59 |
| `chat_pack_v3` | `data_cache/chat_pack_v3/` | 6 | 933.51 |
| `chat_pack_v4` | `data_cache/chat_pack_v4/` | 6 | 624.58 |
| `chat_pack_v5` | `data_cache/chat_pack_v5/` | 6 | 672.61 |
| `chat_pack_v6` | `data_cache/chat_pack_v6/` | 6 | 603.64 |
| `chat_pack_v7` | `data_cache/chat_pack_v7/` | 6 | 642.09 |
| `chat_pack_v8` | `data_cache/chat_pack_v8/` | 6 | 647.05 |
| `chat_pack_v9` | `data_cache/chat_pack_v9/` | 6 | 806.46 |
| `chat_recovery_mix` | `data_cache/chat_recovery_mix/` | 3 | 636.82 |
| `chat_sft_mix` | `data_cache/chat_sft_mix/` | 3 | 285.75 |
| `extra_sft` | `data_cache/extra_sft/` | 11 | 764.73 |
| `extra_sft2` | `data_cache/extra_sft2/` | 2 | 606.96 |
| `literature` | `data_cache/literature/` | 10 | 1,437.54 |
| `pretrain_merged` | `data_cache/pretrain_merged/` | 3 | 10,052.15 |
| `roleplay` | `data_cache/roleplay/` | 14 | 4,796.89 |

### 2.9 `logs_legacy/` — superseded run logs (5,896.07 MiB)

Directories:

| Item | Original | Files | Size (MiB) |
|---|---|---:|---:|
| `_hf_cards` | `logs/_hf_cards/` | 4 | 0.01 |
| `_scp_test` | `logs/_scp_test/` | 1 | 0.00 |
| `_space` | `logs/_space/` | 2 | 0.00 |
| `acl-repair` | `logs/acl-repair/` | 1 | 0.01 |
| `archive` | `logs/archive/` | 8 | 0.07 |
| `autodl_20261012` | `logs/autodl_20261012/` | 72 | 12.46 |
| `autodl_20261013` | `logs/autodl_20261013/` | 20 | 3.76 |
| `bench` | `logs/bench/` | 5 | 0.07 |
| `bench_leakonset` | `logs/bench_leakonset/` | 0 | 0.00 |
| `bench_s2` | `logs/bench_s2/` | 3 | 0.08 |
| `bench_v2` | `logs/bench_v2/` | 4 | 1.04 |
| `bench_v3` | `logs/bench_v3/` | 26 | 4.10 |
| `bench_v3_full` | `logs/bench_v3_full/` | 10 | 5.07 |
| `bench_v3_smoke` | `logs/bench_v3_smoke/` | 19 | 0.23 |
| `capability_eval` | `logs/capability_eval/` | 9 | 0.07 |
| `chat_eval` | `logs/chat_eval/` | 4 | 0.03 |
| `chat_sft` | `logs/chat_sft/` | 2 | 0.08 |
| `chat_v2` | `logs/chat_v2/` | 3 | 0.15 |
| `chat_v3` | `logs/chat_v3/` | 2 | 0.09 |
| `crash` | `logs/crash/` | 2 | 0.03 |
| `curves` | `logs/curves/` | 4 | 1.37 |
| `linux` | `logs/linux/` | 12 | 0.02 |
| `opt500m` | `logs/opt500m/` | 16 | 0.03 |
| `precision_test_meta` | `logs/precision_test_meta/` | 35 | 0.10 |
| `pretrain_v3` | `logs/pretrain_v3/` | 3 | 0.35 |
| `pretrain_v4` | `logs/pretrain_v4/` | 13 | 2.58 |
| `remote_2026-08-25` | `logs/remote_2026-08-25/` | 11 | 7.06 |
| `repair_v21_planner` | `logs/repair_v21_planner/` | 345 | 5,848.60 |
| `rp` | `logs/rp/` | 1 | 0.12 |
| `rp_v2` | `logs/rp_v2/` | 1 | 0.17 |
| `rp_v3` | `logs/rp_v3/` | 1 | 0.01 |
| `scale_probe` | `logs/scale_probe/` | 4 | 0.01 |
| `scale_probe2` | `logs/scale_probe2/` | 14 | 0.03 |
| `train_loop` | `logs/train_loop/` | 11 | 1.03 |

Loose top-level files from `logs/` (114 files, 7.21 MiB) were moved flat into `logs_legacy/`:
`_commitmsg_*.md`/`.txt`, download/build logs, probe results (`holdout_eval.jsonl`, `repair_verify*.json`,
`repair_gamma_sweep.json`, `dataset_probe*`, `ep4_trainer_state.json`, `val_ppl.xlsx`, …), `rp_*.log`,
`_dl_manifest.tsv`, `_hf_upload.out`, `play_state.json`, etc. The small canonical summaries were **copied** to
`logs/repair_v21/` first (§1.3).

---

## 3. Other buckets in this archive round (owned by `code-mainline`, listed for completeness)

| Bucket | Original | Files | Size (MiB) | Ledger |
|---|---|---:|---:|---|
| `code_legacy/` | `retnet_hf/` superseded files, `tasks/` obsolete configs → `code_legacy/{retnet_hf,tasks_legacy}` | 35 | 0.06 | `reports/code-mainline.md` |
| `scripts_legacy/` | stale one-offs from `scripts/` (plus `scripts/linux/`, `scripts/repair/` superseded) | 257 | 1.24 | `reports/code-mainline.md` |
| `legacy_root/` | root `train.py`, `play.py` (superseded entry points) | 2 | 0.03 | `reports/code-mainline.md` |

---

## 4. Before / after totals

| Artifact dir | Before (files / size) | After (files / size) | Change |
|---|---|---|---|
| `checkpoints/` | 40 / 23,173,468,628 B (21.58 GiB) | 8 / 8,067,025,102 B (7.51 GiB) | 32 files moved to `checkpoints_legacy/`; 4 files copied in (+3.76 GiB) |
| `data_cache/` | 2,616 / 51,519,976,317 B (47.98 GiB) | 2,496 / 17,942,315,537 B (16.71 GiB) | 18 packs moved to `data_legacy/`; metadata kept |
| `logs/` | 812 / 6,182,614,730 B (5.76 GiB) | 43 / 2,049,607 B (1.95 MiB) | 34 dirs + 114 loose files moved to `logs_legacy/`; 16 summaries copied to `logs/repair_v21/` |
| root early-attempt dirs (`20261024_*`, `legacy/`, `Kaggle/`, `research/`, `Papers/`, `hf_cache/`) | 781 / 186,118,893 B (177.50 MiB) | 712 / 184,908,487 B (176.34 MiB) in buckets | 69 `.pyc` files deleted as regenerable caches |

Disk (E:): before used 473.59 GiB / free 170.13 GiB → after used 477.36 GiB / free 166.38 GiB
(∆ +3.77 GiB = the two model-dir copies; archive moves are same-volume renames, 0 extra bytes).

---

## 5. Deleted (regenerable caches only — no evidence)

- root `__pycache__/`, root `.pytest_cache/`
- 8 × `__pycache__/` inside the archive buckets (67 pyc files in `snapshots/20261024_Submit_pre-audit/code/…`,
  2 in `research/research/tokenizer/`, 3 in `logs_legacy/…`)

No tracked file, no evidence file, and no artifact was deleted. `.pytest_cache/` and `__pycache__/` may reappear
when tests run — they are regenerable and untracked.

---

## 6. Bucket list (for one README per bucket — owned by `docs-rewriter`)

`archive/20261028_reorg/` contains exactly these bucket dirs (12):

`checkpoints_legacy/`, `code_legacy/`, `data_legacy/`, `hf_cache/`, `kaggle/`, `legacy_dir/`,
`legacy_root/`, `logs_legacy/`, `papers/`, `research/`, `scripts_legacy/`, `snapshots/`

Plus the non-bucket dir `reports/` (ledgers: this index + `reports/archive-curator.md` + other members' reports).
`docs-rewriter` adds one `README.md` per bucket/functional dir (visible as `README.md` entries inside buckets).

Housekeeping note for the Lead: `.pytest_cache/` is **not** covered by `.gitignore` (only `__pycache__/` is on
line 39); it is a regenerable cache, deleted by this pass, but reappears whenever `pytest` runs — add it to
`.gitignore` or delete before the final commit.

---

## 7. Deviations / notes vs `PLAN.md`

1. **`logs/needle/` was empty and briefly vanished.** At survey (2026-10-28 21:30) it existed as an empty dir
   (0 bytes of regular files); during the concurrent reorg it disappeared before this member touched it.
   It was recreated as an empty canonical dir so the canonical path exists. No needle artefact file was lost
   (there were none in it); long-context/needle evidence lives in `logs/longctx/` and
   `archive/20261028_longctx_pull/logs/longctx/`.
2. **`g4_summary.json`, `_gates_final.py`, `_lc_gates.py` were not in `logs/repair_v21_planner/`.** The latter two
   live in the canonical `logs/longctx/` and were left there; `g4_summary.json` does not exist anywhere in the
   planner tree (verified recursively). All planner top-level `*.json` (incl. `tensors.json`) and `_post_r2.sh`
   were copied to `logs/repair_v21/`.
3. **`logs/tunnel-llm.{out,err}` could not be moved** — locked by the running SSH tunnel process for the public
   play URL. They are serve-related, kept live; all other loose log files moved.
4. **`data_cache/{index.json,INDEX.md,dataset_survey.json}` kept** although not data packs: live scripts read them
   (§1.2). `index.json`/`INDEX.md` are now stale regarding archived packs; regenerate if needed.
5. **Any concurrent-writer artefacts are not ours:** `logs/` is gitignored; `git status` may also show changes from
   the other reorg members. This member ran no git commands and staged nothing.
