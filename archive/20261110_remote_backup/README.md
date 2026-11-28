# AutoDL instance rescue backup — 2026-11-10

The AutoDL instance `autodl2` (`connect.westd.seetacloud.com:27469`, workspace
`/root/autodl-tmp/RetNet`) is scheduled for release on **2026-11-12** (the console showed
“1 day 09 h 40 m” on 2026-11-10 ~21:40 +08). This directory is the local rescue copy, made before
release because several evidence artefacts existed only on that instance.

## What was copied

| Bucket | Contents | Notes |
|---|---|---|
| `logs/` | the complete remote `logs/` tree except the live `revived_g1chk` checkpoint | 354 files, 181.6 MB after compression; includes `repair_v21_planner/run1.out`, `run2.out`, gate/eval outputs, ALARM files, `longctx/run1.out`, `longctx_eval.jsonl`, `needle/run.out`, `linux/` and `archive/` history |
| `_meta_backup.tgz` / extracted metadata | every checkpoint's `config.json`, `training_args.bin`, `trainer_state.json`, `gamma_manifest.json`, `gamma_edit_report.json`, plus the remote `tasks/`, `docs/`, `bench/`, `scripts/`, `retnet/`, `retnet_hf/`, `serve/`, `tests/` and `data_cache` inventory files | excludes `*.safetensors`, `optimizer.pt` and `*.pth`; 5.2 MB |
| `checkpoints/` | unique model weights not otherwise present locally (see manifest below) | downloaded one at a time/limited parallel streams over SSH |
| `_remote_manifest.tsv` | full remote inventory (`find` type/size/path) for `checkpoints/`, `logs/`, `data_cache/` | 770 entries; source of truth for what existed |
| `_incoming/`, `_extras_backup.tgz` | remote `_incoming/` snapshot (Oct 18 RetNet code), top-level `train.py`/`play_v2.py`/`run_task.py` | 44 KB; code snapshot from the instance |

The remote log tree was also merged into the canonical local `logs/` directory (gitignored), so
evidence paths such as `logs/repair_v21_planner/run1.out`, `logs/longctx/longctx_eval.jsonl` and
`logs/needle/run.out` now exist at their documented locations as well as in this archive.

Backup totals: **20.88 GiB**, 1,165 files (11 weight files = 20.66 GiB, 354 log files = 181.6 MB,
plus the metadata tree, `_incoming`, and the three tarballs).

The canonical local models (`checkpoints/retnet_500m_v21_export`, `retnet_500m_repair_heldout`,
`retnet_500m_repair_chat`, `longctx_16k`) were already present locally and on Hugging Face, so
duplicate remote copies were not downloaded:

## Downloaded weights (SHA256 verified)

All weights are fp32, 504,179,896 parameters; `2,016,755,680` bytes except the two
`longctx/base_*` files (`2,016,755,648` bytes). 11 files, 20.66 GiB.

| Local path | SHA256 (first 12) | Source / note |
|---|---|---|
| `checkpoints/longctx/base_C1/model.safetensors` | `077c495e4d60` | remote `longctx/base_C1`; C1 calibration base |
| `checkpoints/longctx/base_g16k/model.safetensors` | `077c495e4d60` | byte copy of `base_C1` (same remote SHA256); keeps the `base_g16k` metadata dir complete |
| `checkpoints/needle_run/model.safetensors` | `9da73631a850` | remote `needle_run` (pilot; root export == checkpoint-1500) |
| `checkpoints/repair_v21/run2_start/model.safetensors` | `8e82a60fa0d5` | remote `repair_v21/run2_start` |
| `checkpoints/repair_v21/gates/g2_54000/model.safetensors` | `e02b8a6bd4d0` | remote `repair_v21/gates/g2_54000` |
| `checkpoints/repair_v21/_lr0_bnb.json/model.safetensors` | `a76da7163b2f` | remote `_lr0_bnb.json`; identical to the v21 baseline, copied from local `retnet_500m_v21_export` |
| `checkpoints/repair_v21/_lr1e5_bnb.json/model.safetensors` | `23436583e471` | remote arm |
| `checkpoints/repair_v21/_lr1e6_bnb.json/model.safetensors` | `d643d72341c5` | remote arm |
| `checkpoints/repair_v21/_lr1e7_bnb.json/model.safetensors` | `d643d72341c5` | byte copy of `_lr1e6` (remote SHA256 identical) |
| `checkpoints/repair_v21/_lr1e5_torch.json/model.safetensors` | `ff311e5c3224` | remote arm |
| `checkpoints/repair_v21/revived_g1chk/model.safetensors` | `9afbdce29667` | remote `logs/repair_v21_planner/revived_g1chk` |

The earlier duplicate notes still apply to files **not** downloaded:

- `retnet_500m_v21` and `retnet_500m_v21_export`: same SHA256 as local `retnet_500m_v21_export`
  (`a76da716…`).
- `repair_v21/run2`: same SHA256 as the local/HF chat export (`339a25e0…`).
- `longctx/run1`: same SHA256 as the local/HF `longctx_16k` (`cace5697…`).
- `longctx/base_g16k`: same weight SHA256 as `base_C1` (`077c495e…`); the local copy under
  `base_g16k/` is a byte copy, while its own `gamma_manifest.json` came from the remote metadata tar.

## What was intentionally not copied

- **Optimizer/rng states** (`optimizer.pt`, `*.pth`) and duplicate per-step checkpoints under
  `checkpoints/repair_v21` and `checkpoints/needle_run`: these are resumable training state, not
  release artefacts. The model weights, configs and trainer states are present.
- **Raw data packs** under `data_cache/`: the local canonical `data_cache/` already contains the
  complete set (`chat_pack_v13`, `pretrain_v2`, `repair_main`, `repair_anneal`, `longctx`, `needle`,
  `val_pack`, `wikitext103_v16k`, `wikitext2`, `nonhf`); the remote tree was a subset.
- **Duplicate model weights** listed above.
- **`logs/repair_v21_planner/revived_g1chk/model.safetensors`** is not in the compressed log archive
  (excluded to keep it small) but is downloaded as `checkpoints/repair_v21/revived_g1chk/`; its
  `config.json` and `gamma_edit_report.json` are there too.
- The `logs/repair_v21_planner/revived` symlink pointed at a path that no longer existed remotely;
  tar reported it as a dangling entry. The actual `revived_g1chk` directory is backed up.

## Restore / use

- Original remote paths are preserved under this directory (e.g.
  `logs/longctx/run1.out`, `checkpoints/repair_v21/run2_start/model.safetensors`).
- Large files are ignored by Git (`.gitignore`); only this README, `_remote_manifest.tsv` and
  `manifest.sha256` are tracked.
- To inspect a model: `checkpoints/<name>/model.safetensors` plus the metadata from the extracted
  `checkpoints/<name>/` tree. Weights are fp32 (504,179,896 parameters), 2,016,755,680 bytes each
  (1,923.3 MiB); the long-context base weights are 2,016,755,648 bytes.
- `manifest.sha256` lists SHA256 for every downloaded `model.safetensors` and the key log files.

## Provenance

- Instance: `autodl2` / `connect.westd.seetacloud.com:27469`, container
  `autodl-container-3f8d4293f0-9f168d20`, `/root/autodl-tmp` mounted on `/dev/md0`.
- Snapshot time: 2026-11-10 21:45–23:xx +08 (downloads continued after the initial inventory).
- Remote release date shown by the provider: 2026-11-12 ~07:25 +08.
