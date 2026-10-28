# archive/20261028_reorg/ — the 2026-10-28 single-mainline reorganisation

Everything moved out of the active workspace on 2026-10-28 is under this directory. It is **evidence
only**; the mainline is the working tree at the repository root. Buckets:

| Bucket | Content |
| --- | --- |
| `snapshots/` | the two audited 2026-10-24 trees (`20261024_Submit_pre-audit/`, `20261024_verification/`) — evidence, never a runtime path |
| `legacy_root/` | old root entry points (`train.py`, `play.py`) removed from the mainline root |
| `legacy_dir/` | the old `legacy/` tree (superseded scripts + first handwritten implementation snapshot) |
| `kaggle/`, `research/`, `papers/`, `hf_cache/` | Kaggle TPU notebooks, research notes, paper files, old HF cache |
| `code_legacy/` | stale/duplicate code trees (e.g. old `retnet_hf` copies, old task configs) |
| `scripts_legacy/` | retired scripts and helpers (`scripts/linux/`, one-off probes, old builders) |
| `checkpoints_legacy/` | all non-canonical model directories (v15b legs, 272M/100M era, probes) |
| `data_legacy/` | all non-canonical data packs (old chat lineages, corpora, `pretrain_merged`, …) |
| `logs_legacy/` | all non-canonical per-run log trees (incl. the 5.7 GB planner tree) |
| `reports/` | per-member reorganisation reports (`docs-rewriter.md`, `code-mainline.md`, `archive-curator.md`, …) |
| `PLAN.md` | the reorganisation plan the team executed |
| `INDEX.md` | the move ledger (owned by the archive curator) |

Rules for this directory: never delete tracked evidence; never move canonical paths; never make this a
runtime path. Current project docs: [`../../docs/INDEX.md`](../../docs/INDEX.md).
