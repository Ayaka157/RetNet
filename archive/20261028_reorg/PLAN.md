# Workspace reorg 2026-10-28 — single mainline

Owner: Lead. All teammates read this before touching files.
Status: in progress. Live play service is running on 127.0.0.1:8077 — do **not** stop/restart it, do not move
`serve/` or `checkpoints/retnet_500m_repair_chat` while the reorg runs.

## Goal

One mainline, one live version per part; everything historical moves under `archive/`.
The working tree at repo root is the mainline. The audited snapshots stop being "the reference" and become
archived evidence.

## Target tree (mainline)

```
RetNet/
├── README.md  README.zh-CN.md  ROADMAP.md  CANONICAL.md  FEATURES.md  RUNBOOK.md
├── VERSIONS.md            # NEW: version/directory map ("which dir serves which feature/version")
├── AGENTS.md  LICENSE  requirements.txt  .gitignore  .gitattributes
├── run_task.py  play_v2.py          # canonical entry points (training launcher; chat prompt encoder used by serve)
├── retnet/                          # runtime package (tokenizer, chat encode, packing, data, model math)
├── retnet_hf/                       # HF-format training stack (modeling + plan/train/eval)
├── scripts/                         # active tooling only (data build, eval, repair, longctx)
│   ├── repair/                      # repair_v21 pipeline (plan_build_data/plan_eval/plan_freeze/…)
│   └── longctx/                     # long-context build/calibrate/eval tools
├── serve/                           # play service (FastAPI + UI), canonical deploy
├── bench/                           # benchmark harness
├── tasks/                           # run configs (JSON)
├── tests/                           # pytest suite for the mainline
├── docs/                            # rewritten current docs
│   ├── INDEX.md  ARCHITECTURE.md  DIRECTORY_MAP.md  VERSIONS.md  RESULTS.md
│   ├── REPRODUCTION.md  DEPLOY.md  DATA.md  TRAINING.md  EVAL.md
│   └── archive/                     # historical docs (moved from docs/plans, docs/restored, root notes)
├── figures/                         # current report figures (keep)
├── checkpoints/                     # canonical model versions only (see below)
├── data_cache/                      # canonical data packs only (see below)
├── logs/                            # canonical run logs only (see below)
└── archive/
    ├── <existing dated archives — keep as they are>
    └── 20261028_reorg/              # NEW: everything moved out this round
        ├── PLAN.md  INDEX.md  reports/
        ├── snapshots/  legacy_root/  legacy_dir/  kaggle/  research/  papers/  hf_cache/
        ├── code_legacy/  scripts_legacy/  checkpoints_legacy/  data_legacy/  logs_legacy/
```

## Canonical versions (single version per part)

| Part | Canonical path | Version label | Notes |
|---|---|---|---|
| Runtime package | `retnet/` | retnet-runtime v2 | tokenizer/chat/packing/model math; shared by serve+scripts |
| Training stack | `retnet_hf/` | retnet-hf v2 | current working-tree code: fused-CE interlock, slab audit, freeze gates, plan runner |
| Training launcher | `run_task.py` | v2 | `python run_task.py --config tasks/<run>.json` |
| Chat encoder | `play_v2.py` | v2 | `encode_prompt_ids`, reused by `serve/` |
| Serve | `serve/` | serve v2 | FastAPI play service, port 8077, `/play/`, tunnel `retnet.ayaka157.icu` |
| Bench harness | `bench/` | bench v1 | |
| Data pipeline | `scripts/` (curated) | data v2 | build_flat_corpus / build_chat_mix_v13 / build_sft_mix / build_ctx_mix / eval_* / repair / longctx |
| Configs | `tasks/` | v2 | |
| Tests | `tests/` | v2 | |
| Docs | root md + `docs/` | docs v2 | rewritten this round |

### Canonical models in `checkpoints/` (move all other checkpoints to archive)
| Model dir | Role | Numbers |
|---|---|---|
| `retnet_500m_v21_export` | baseline v21.0 | criterion 3.5027 |
| `retnet_500m_repair_heldout` | headline repaired **v21.1** | criterion 2.4885, 100 % live params |
| `retnet_500m_repair_chat` | chat product **v21.1-chat** | chat-val 2.2573; served by `serve/` |
| `longctx_16k` | long-context **v21.2** | 2k 2.5524; 16k long-tail 2.5942; needle ≈ chance |

`retnet_500m_repair_heldout` and `longctx_16k` currently live under
`archive/20261028_longctx_pull/models/` — copy them into `checkpoints/` (keep the archive copy).

### Canonical data in `data_cache/` (move other packs to archive)
Keep: `chat_pack_v13`, `pretrain_v2`, `repair_main`, `repair_anneal`, `longctx`, `needle`, `val_pack`,
`wikitext103_v16k`, `wikitext2`, `nonhf`.
Archive: `a_grade`, `chat_corpus`, `chat_pack_v3..v10`, `chat_recovery_mix`, `chat_sft_mix`, `extra_sft`,
`extra_sft2`, `literature`, `pretrain_merged`, `roleplay`, `_resume_probe`.

### Canonical logs in `logs/` (move other log dirs to archive)
Keep: `logs/longctx`, `logs/needle`, `logs/serve*`.
Archive (gitignored run products): `logs/repair_v21_planner` (5.7 GB, mostly revived checkpoints), plus all
other per-run dirs (`bench*`, `chat_v2/v3`, `probe*`, `linux`, `archive`, `curves`, `autodl_*`, `rp*`, …).
Before moving `repair_v21_planner`, copy its top-level result summaries (`*.json`, `*.md`, `_post_r2.sh` if present,
`g4_summary.json`) into `logs/repair_v21/` so the canonical evidence stays small and reachable.

## Archive rule

Never delete tracked evidence; **move** it to `archive/20261028_reorg/<bucket>/` (or the existing
`archive/<dated>/` dirs), keeping relative paths visible in the archive index.
Big gitignored artefacts (checkpoints/data/logs) move directly; do not duplicate GBs.
Canonical paths (`checkpoints/`, `data_cache/`, `logs/`) must still exist with the canonical contents.

## Ownership / write scopes

| Member | Scope (may write) | Must not touch |
|---|---|---|
| code-mainline | `retnet/`, `retnet_hf/`, root `run_task.py`, `play_v2.py`, `train.py`, `play.py`, `scripts/`, `tasks/`, `tests/`, `bench/`, `serve/` code, `archive/20261028_reorg/code_legacy/`, `archive/20261028_reorg/scripts_legacy/` | docs/, checkpoints/, data_cache/, logs/, snapshots |
| archive-curator | `20261024_Submit_pre-audit/`, `20261024_verification/`, `legacy/`, `Kaggle/`, `research/`, `Papers/`, `hf_cache/`, `checkpoints/`, `data_cache/`, `logs/`, `archive/20261028_reorg/{snapshots,legacy_dir,kaggle,research,papers,hf_cache,checkpoints_legacy,data_legacy,logs_legacy,INDEX.md}` | code dirs, docs/ |
| docs-rewriter | root `README*.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`, `docs/` | code dirs, checkpoints/data/logs, archive moves |
| Lead | everything, final git commit, verification, `archive/20261028_reorg/INDEX.md` merge check | — |

## Constraints

- **Do not run destructive git commands** (`checkout`, `reset --hard`, `clean`, `commit`, `branch -D`). Lead commits.
- Do not stop the play service (port 8077) or move its files/checkpoint.
- Do not run `pip install`; env is `C:\Tools\Miniconda3\envs\AI\python.exe`.
- Prefer `Move-Item`/`mv` for big moves (same volume) over copy+delete.
- Report each workspace change in `archive/20261028_reorg/reports/<member>.md`, then message Lead.
- Verify before claiming done: code: `pytest tests -q` + import smoke; archive: canonical paths exist, sizes sane,
  `archive/20261028_reorg/INDEX.md` complete; docs: links to existing paths, no references to moved dirs.

## Facts to use in docs (current, as of 2026-10-28)

- Repaired model: C-end criterion **2.4885** (baseline 3.5027), 100 % live params, chat-val **2.2573**;
  headline = `retnet_500m_repair_heldout`, product chat = `retnet_500m_repair_chat` (labelled variant,
  post-D held-out +0.1013 vs bound +0.10).
- Long-context Tier 0 (13,000 steps @16k): 2k criterion **2.5524** (+0.0639 vs C-end, T2 pass),
  16k long-tail **2.5942** (−0.690 vs 3.2841, T1 pass), needle@16k **0.0978 ≈ chance** (T2 fail),
  γ-calibration falsified (revert ≈0.01 nat), 32k zero-shot degraded (3.0214).
- Retrieval pilot (1,500 steps, 16k needle packs): natural loss stable; official needle 0.1402 vs
  null 0.1343 → apparent gain is digit bias, **not retrieval**; item_acc 0.
- Serve: local `http://127.0.0.1:8077/play/`, public `https://retnet.ayaka157.icu/play/`, model
  `checkpoints/retnet_500m_repair_chat`, context 2048; UI fixes (stats under reply, mobile, default 384 tok,
  AES preset, context-overflow keeps BOS/system).
- Evidence archives: `archive/20261028_recover/MANIFEST.md` (three old machines), `RECIPES.md` (skipped
  dataset rebuild recipes), `archive/20261028_longctx_pull/`.
- Training stages: R1 heal 14k + main 40k; R2 anneal 22k + chat 5k (81k total); longctx 13k @16k.
- Hardware/cost: RTX PRO 6000 ×2 ¥13.97/h; ×1 ¥6.98/h; 3090 ¥1.48/h; local 3070 free; no-GPU ¥0.1/h.

## ADDENDUM (2026-10-28, user clarification): functional parts, not distributed pieces

The finished workspace must read as **separated functional parts of one project**, not as many tiny
scattered folders. Therefore:

**Rule:** every top-level directory = exactly one function/part of the project; no extra top-level
directories, no new nesting for its own sake. Subdirectories are allowed only where they separate
genuinely different pipelines or large artifact groups.

### Final functional parts (only these top-level dirs)

| # | Part | Directory | Single version |
|---|---|---|---|
| 1 | Core runtime (tokenizer, chat encoding, data/packing, model math) | `retnet/` | runtime v2 |
| 2 | HF training stack (HF-format modeling, plan runner, train/eval hooks) | `retnet_hf/` | hf v2 |
| 3 | Training launcher + run configs | `run_task.py` (root) + `tasks/` | v2 |
| 4 | Data + evaluation tooling (incl. `repair/`, `longctx/` sub-pipelines) | `scripts/` | tools v2 |
| 5 | Serving / deployment | `serve/` | serve v2 |
| 6 | Benchmark harness | `bench/` | bench v1 |
| 7 | Verification | `tests/` | v2 |
| 8 | Documentation (+ the single figures dir) | root md files + `docs/` + `figures/` | docs v2 |
| 9 | Artefacts (models / data / logs) | `checkpoints/`, `data_cache/`, `logs/` | live artefacts |
| 10 | History | `archive/` | immutable evidence |

Root plain files: `README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`,
`RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`,
`run_task.py`, `play_v2.py`. Nothing else at root.

**Consolidation constraints**
- Keep `retnet/` and `retnet_hf/` as the two code parts (runtime vs HF training) — do not split further
  and do not duplicate a module in both. If a trivial merge is safe, merge; otherwise clearly document
  the boundary and remove stale duplicates only.
- `scripts/`: curated flat active set + **only** `scripts/repair/` and `scripts/longctx/` subdirs.
  Do not create new nesting (no `data/`, `eval/`, `tools/` trees). Archive the rest.
- `figures/`: ONE figures directory at root; merge unique content of `docs/figures/` into it and remove
  `docs/figures/`; update doc links. (`docs/latex/`, `docs/paper/` stay — they are publication sources.)
- `docs/`: one flat current docs set at top level (INDEX/ARCHITECTURE/DIRECTORY_MAP/VERSIONS/RESULTS/
  REPRODUCTION/DEPLOY/DATA/TRAINING/EVAL) + `archive/` for old notes; no other subdirectories.
- `tests/` and `bench/` stay flat (no new subpackages); `tasks/` stays flat JSON configs.
- Per-directory READMEs: one per **functional part** and per meaningful sub-pipeline
  (`scripts/repair/`, `scripts/longctx/`, archive buckets, docs sections). Keep each 5–15 lines.
  Do not create README stubs inside data packs, checkpoints, or other storage-only directories.
