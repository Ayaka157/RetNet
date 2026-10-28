# docs-rewriter report — documentation rewrite + per-directory READMEs

Owner: docs-rewriter · Date: 2026-10-28 · Task: task-6 (rev 3 + user addenda: per-directory READMEs,
functional-part framing, AutoDL training-platform emphasis, single figures directory).

## Status

DONE. Mainline docs rewritten, old docs moved into `docs/archive/`, `docs/figures/` merged into
`figures/` and removed, directory READMEs written for every functional part / archive bucket / dated
archive directory. Link check green (244 local links); no new doc points at a moved directory except
through `archive/`. Doc-side only: no code/data/log/archive-index files were edited, no git commands run,
the play service was not touched.

## 1. New / rewritten root documents

| File | Words | Content |
| --- | --- | --- |
| `README.md` | 1,389 | project intro, current results table (v21.0/v21.1/v21.1-chat/v21.2/pilot), AutoDL training workflow, quickstart, 10 functional parts, links, hardware/cost, archived evidence pointers |
| `README.zh-CN.md` | 697 | Chinese equivalent, same facts (fully rewritten — the old file was frozen at the 272M stage) |
| `ROADMAP.md` | 1,187 | done (v15b/v21/repair/longctx/pilot/serve), AutoDL mainline + hardware table, next (concise SFT/DPO ≈¥40–80; retrieval objective ≈¥150–250; 16k serving ¥0; optional GLA-S ≈¥5–15), explicit non-goals |
| `CANONICAL.md` | 759 | single-mainline rule, canonical path table, canonical models/data/logs, root-file set, "changes go to mainline, history to archive" |
| `FEATURES.md` | 541 | feature → directory/version/state/evidence matrix; scope/negatives |
| `RUNBOOK.md` | 1,623 | env + AutoDL workflow/cost table, tests, data builds, training stages/env/hard rules, eval, serve, archiving rules, verification checklist, troubleshooting |
| `VERSIONS.md` | 1,558 | one version per part, model v21.0/v21.1/v21.1-chat/v21.2 with criteria + canonical dirs, artefact versions, v15b/v20-v21/repair/longctx/pilot lineage explanations, archived-attempts note |
| `AGENTS.md` | 310 | env/hardware rules kept, docs pointer → `docs/INDEX.md`, one-mainline/archive rule, training-env rules |

## 2. New `docs/` current set (flat)

`docs/INDEX.md` (528), `ARCHITECTURE.md` (1,199), `DIRECTORY_MAP.md` (1,452), `VERSIONS.md` (418),
`RESULTS.md` (1,350), `REPRODUCTION.md` (1,183), `DEPLOY.md` (804), `DATA.md` (987), `TRAINING.md`
(1,231), `EVAL.md` (1,242), plus `docs/archive/README.md` (216). All present; `docs/` top level now
contains exactly those 10 docs + `archive/`, `latex/`, `paper/`. Also updated `figures/README.md` (233)
and `docs/latex/README.md` (906, links/paths fixed to archived sources, note that the latex builders still
reference pre-reorg `SRC` paths).

## 3. Old-doc moves (`Move-Item`, no deletion)

| From | To |
| --- | --- |
| `docs/00_错误总表.md`, `docs/00F1_修复对照.md`, `docs/01_训练代码逐函数解释.md`, `docs/02_续训恢复计划_220元.md`, `docs/03_模型结构变更.md`, `docs/04_模型数学与损失.md`, `docs/07_数据集总表_v2.csv`, `docs/07_数据集总表_v2.xlsx`, `docs/21b_数据集盘点_20261017.md` | `docs/archive/notes-2026-10/` (9 files) |
| `docs/plans/` (FINAL_REPORT, reorg plan+execution log, `repair_v21/` 65 files, `long_context/` 8 files) | `docs/archive/plans-2026-10/` (same subpaths) |
| `docs/_report_0p5b/` (6 files) | `docs/archive/report-src-2026-10/` |
| `docs/figures/v21_training_status.png` | `figures/` (merged; `docs/figures/` removed) |
| `docs/archive/restored-2026-10-24/` and loose `docs/archive/` files | untouched (stay in place) |

## 4. Directory READMEs (34 in scope: 33 newly written + `figures/README.md` updated)

Functional parts (14): `retnet/`, `retnet_hf/`, `scripts/`, `scripts/repair/`, `scripts/longctx/`,
`serve/`, `bench/`, `tasks/`, `tests/`, `figures/` (updated), `checkpoints/`, `data_cache/`, `logs/`,
`docs/archive/`.

Archive (20): `archive/`, `archive/20261028_reorg/`, and its buckets `snapshots/`, `legacy_dir/`,
`kaggle/`, `research/`, `papers/`, `hf_cache/`, `checkpoints_legacy/`, `data_legacy/`, `logs_legacy/`,
`code_legacy/`, `scripts_legacy/`, `legacy_root/`, `reports/`; plus dated dirs `20261019_3090_recover/`,
`20261019_instance_pull/`, `20261020_Submit/`, `20261028_longctx_pull/`, `20261028_recover/`.

Each is 5–22 lines: purpose, canonical/archive status, one version label (where applicable), key files,
related-doc link, generated-vs-source note. All 34 requested dirs verified to have a README (programmatic
check: 0 missing). No README was created inside data packs, model dirs or storage-only subdirectories.
`checkpoints/`, `data_cache/`, `logs/` READMEs are gitignored (on disk only; Lead handles tracking).

## 5. Link check (ad-hoc Python, not committed)

Script: `%TEMP%\linkcheck.py` (scans 53 new/updated markdown files — root docs, all new docs/, all new
directory READMEs, updated figures/latex READMEs). Result: **244 local relative links checked, all
resolve**; a separate scan of link targets found **0** references to moved dirs (`20261024_*`, `legacy/`,
`Kaggle/`, `research/`, `Papers/`, `docs/plans/`, `hf_cache/`) outside `archive/`. The two initial broken
links (`docs/latex/README.md` → `../_report_0p5b/build.md`) were fixed by pointing at
`../archive/report-src-2026-10/build.md`.

## 6. Verification evidence collected

- `python -m pytest tests -q` (run without `RETNET_FAST_CHUNKWISE`) → **84 passed in 23.83 s** — the
  mainline code gate is green after the reorg. (Lead's `lead-verification.md` is the authoritative run.)
- Canonical dirs verified on disk while READMEs were written: `checkpoints/` = exactly the four canonical
  models; `data_cache/` = the ten canonical packs (10.33 GB unique bytes, 2,421 files); `logs/` =
  longctx/needle/repair_v21 + serve logs; `docs/` top level = the new docs set + archive/latex/paper;
  `figures/` = single figures dir.
- Live service untouched and healthy during the whole task:
  `{"ok":true,"model":"checkpoints/retnet_500m_repair_chat",...}`.
- Post-rewrite corrections from code-mainline's final report: the SSH setup helper is live at
  `scripts/setup_autodl_clone_ssh.ps1` (not `scripts/linux/`); `retnet_hf/train_accelerate.py` was archived
  (removed from the docs file lists); `retnet_hf/` is 10 py, `scripts/` 32 py + 1 ps1, `scripts/repair/` 24,
  `scripts/longctx/` 6, `tasks/` 25 JSON (13 configs + 12 plans), `tests/` 25 py, `bench/`/`serve/` unchanged.

## 7. Open questions / notes for the Lead

1. `logs/play_state.json` is **absent** from `logs/` although the service is up (`/play/api/health` OK).
   The launcher writes it there; it may have been swept into `logs_legacy/` by the curator's
   "all other run log dirs" rule. Current docs describe it as the launcher state file; either restore it
   from `archive/20261028_reorg/logs_legacy/` or update the docs statement if the location is intended to
   change. (Not fixed by me: the service must not be restarted.)
2. `HF Access Token.txt` remains at the repository root; it is outside the documented root file set and
   outside my write scope. Lead should decide whether it moves (probably out of the repo entirely).
3. `docs/latex/` builders (`mktex.py` `SRC`/`SRC_05B`, `makefigs.py` paths) still reference pre-reorg
   paths: `docs/19_...` (272M source no longer exists anywhere in the repo) and `docs/26_...` (now
   `docs/archive/restored-2026-10-24/`), plus old `checkpoints/`/`logs/` locations. Rebuilding the PDFs
   requires a small code-path update; I documented this in `docs/latex/README.md` but did not edit the
   scripts (publication-source code, and the existing PDFs are the deliverables).
4. `docs/DATA.md` says the long-context A1/A2/A3 mixes and `val_16k_flat` were instance-side and are
   rebuilt with `build_longctx_data.py mixes` (only the durable packs were pulled). If a canonical copy
   exists in `archive/20261028_reorg/logs_legacy/` or elsewhere, the wording can be simplified.
5. Bench v3 has not been re-scored on v21.1/v21.1-chat/v21.2; all docs label the 0.1037 number as legacy.
   If the Lead wants a current benchmark number, that is a separate (unfunded) run.
6. The five dated-archive READMEs and the bucket READMEs link to `INDEX.md` / `MANIFEST.md` files that the
   archive curator owns; at write time `archive/20261028_reorg/INDEX.md` exists and all links resolve.
