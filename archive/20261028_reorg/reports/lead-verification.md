# Lead final verification — reorg 2026-10-28

Status: **PASS** — one command-line suite, `archive/20261028_reorg/reports/_lead_verify.py`, all checks green
before the commit. Workspace committed to `main` as one reorg commit + tag `reorg-20261028`.

## Final tree (15 top entries: 13 functional parts + `.git` + ignored files)

```
RetNet/
├── README.md  README.zh-CN.md  ROADMAP.md  CANONICAL.md  FEATURES.md  RUNBOOK.md  VERSIONS.md  AGENTS.md
├── LICENSE  requirements.txt  .gitignore  .gitattributes  run_task.py  play_v2.py
├── retnet/        core runtime (tokenizer, chat, packing, data, model math)      runtime v2
├── retnet_hf/     HF training stack (modeling, plan, train, fused-CE, GLA)       hf v2
├── scripts/       data/eval/repair/longctx tooling (+ setup_autodl_clone_ssh.ps1) tools v2
├── serve/         play service (FastAPI + UI)                                    serve v2
├── bench/         benchmark harness                                              bench v1
├── tasks/         25 canonical run configs (13 configs + 12 plans)               v2
├── tests/         84-test suite                                                  v2
├── docs/          flat docs v2 (INDEX/ARCHITECTURE/DIRECTORY_MAP/VERSIONS/RESULTS/
│                  REPRODUCTION/DEPLOY/DATA/TRAINING/EVAL) + archive/ + latex/ + paper/
├── figures/       single figures dir (docs/figures merged, 37 files)
├── checkpoints/   4 canonical models only                                        live
├── data_cache/    10 canonical packs + metadata                                  live
├── logs/          longctx/, needle/, repair_v21/, serve/tunnel files             live
└── archive/       history: existing dated archives + 20261028_reorg/ (14 buckets, INDEX.md)
```

## Verification (all PASS)

- **Tree/root exact**: no extra top-level dirs or root files; `__pycache__`/`.pytest_cache` removed before commit.
- **Models**: `checkpoints/` exactly 4 dirs, each `model.safetensors` = 2,016,755,680 B, MD5:
  v21_export `53889BE5…`, repair_heldout `8CE42EBA…`, repair_chat `9C352388…`, longctx_16k `18B9B986…`.
- **Data**: `data_cache/` exactly the 10 canonical packs (`chat_pack_v13`, `pretrain_v2`, `repair_main`,
  `repair_anneal`, `longctx`, `needle`, `val_pack`, `wikitext103_v16k`, `wikitext2`, `nonhf`).
- **Logs**: only `longctx/`, `needle/`, slim `repair_v21/` + serve/tunnel files; `logs/play_state.json`
  restored from the archive bucket so `serve/start_play.ps1 -Status` works.
- **Archive**: `archive/20261028_reorg/INDEX.md` present; 14 buckets (59.09 GB moved; bulk buckets
  logs_legacy/data_legacy/checkpoints_legacy git-ignored); old top-level dirs gone.
- **Docs**: 36 markdown files, all local links resolve (244 links per docs-rewriter's checker);
  no stale references to moved dirs except explicit archive/evidence notes; per-directory READMEs
  34/34 present (incl. all functional parts + archive buckets).
- **Code**: `pytest tests -q` → **84 passed**; imports (`retnet, retnet_hf, bench, play_v2, run_task,
  serve.retnet_play_server`) OK; `run_task.py --config tasks/repair_v21_r1.json --dry` OK.
- **Serve**: `http://127.0.0.1:8077/play/api/health` → `ok:true`, model `checkpoints/retnet_500m_repair_chat`,
  continuous uptime (never restarted during reorg).

## Pre-commit fixes applied by Lead

- `data_cache/INDEX.md` regenerated with `scripts/build_data_index.py` (now only canonical packs); generator
  strings updated from the moved `docs/plans/` to `docs/archive/plans-2026-10/`.
- Dev scripts repointed from archived run paths: `scripts/repair/*` (`logs/repair_v21_planner` →
  `logs/repair_v21/run`, `docs/plans/repair_v21` → `logs/repair_v21/run`); `scripts/export_full_curves.py`
  example → `archive/20261028_reorg/logs_legacy/...`; AutoDL clone helper example now stages `tasks/*.json`.
- `retnet_hf/train.py` `--precision` help no longer mentions Kaggle/Colab (legacy cloud GPUs).
- `.gitignore`: per-directory READMEs in `checkpoints/`, `data_cache/`, `logs/` are trackable; bulk archive
  buckets and `archive/20261028_recover/downloaded/` excluded; `.pytest_cache/` added.
- Root `HF Access Token.txt` moved out of the repo root to git-ignored
  `archive/20261028_reorg/private/` (never committed).

## Git

- Branch `fix/20261024-verification-round2` was already fully merged into `main` (0 divergent commits) →
  deleted after the commit; tag `reorg-20261028` points at the reorg commit.

## Open items (documented, not blockers)

1. `docs/latex/` builders still reference pre-reorg source paths; PDFs are the deliverables, note is in
   `docs/latex/README.md`.
2. `bench` v3 score `0.1037` is a legacy v15b-era number; docs label it as legacy (not re-scored on v21.1/v21.2).
3. Long-context A1/A2/A3 mixes + `val_16k_flat` were instance-side; `docs/DATA.md` says they are rebuilt with
   `scripts/longctx/build_longctx_data.py`; durable packs, if any, live in `archive/20261028_longctx_pull/`.
4. Bulk archive buckets are on disk but git-ignored by design (GB-scale runtime artefacts; indexed in
   `archive/20261028_reorg/INDEX.md`).
