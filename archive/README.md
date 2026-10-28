# archive/ — history, evidence only

Every directory and file here is **archived history**: it was moved out of the active workspace and is
read-only evidence. Nothing in `archive/` is a runtime path, and no current command reads it. The 2026-10
single-mainline reorganisation moved the historical trees into dated buckets; each dated bucket has its
own `README.md`, and `20261028_reorg/INDEX.md` is the move ledger (bucket -> original path -> destination).

| Entry | What it is |
| --- | --- |
| `20261028_reorg/` | this reorganisation: audited snapshots, legacy code/scripts/checkpoints/data/logs, archive index + reports |
| `20261028_recover/` | rescue of three old AutoDL machines — `MANIFEST.md`, dataset rebuild `RECIPES.md`, downloaded bundles |
| `20261028_longctx_pull/` | pulled long-context artefacts, logs and model copies (canonical models live in `../checkpoints/`) |
| `20261019_3090_recover/`, `20261019_instance_pull/` | earlier instance recoveries (0.5B / 272M era) |
| `20261020_Submit/` | the 2026-10-20 submission snapshot (`MANIFEST.sha256`, `verify.py`, code/docs) |
| `kaggle/`, `data/`, `crash/`, `logs_scratch/`, `retnet_hf_fp16/` | earlier TPU notebooks, relocated data packs, a crash dump, scratch scripts, the archived fp16 fork |
| `_undo/`, `INDEX.md`, `MANIFEST.baseline.sha256`, `logs_bundle.tgz` | undo scripts for earlier moves, relocation ledger, pre-move hash baseline, old log bundle |

Current state of the project: [`../README.md`](../README.md), [`../docs/INDEX.md`](../docs/INDEX.md).
