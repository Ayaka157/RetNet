# Old-machine rescue — 2026-10-28

Two old AutoDL instances were pulled and can be **released** once the user confirms.

| Machine | SSH | Hostname | Era | Disk after cleanup |
|---|---|---|---|---|
| A | `westd` :10769 | `autodl-container-d51940be48-2a9f55f9` | Oct 12–17 (v15b training) | 14 G used / 37 G free |
| B | `westb` :21071 | `autodl-container-225ybmv48d-333da933` | Oct 12–19 (v21 training) | 35 G used / 16 G free |

Both were in no-GPU mode (cgroup `cpu.max = 50000 100000`, 0.5 core).

## Downloaded and MD5-verified (`archive/20261028_recover/downloaded/`, 6.34 GB, 26 files)

### Machine A
| File | Size | MD5 |
|---|---|---|
| `A/checkpoints/retnet_500m_v15b_ep4/model.safetensors` | 2,016,755,680 | `ac38b2d2943db2151dc7c58ebf53a23d` |
| `A/checkpoints/retnet_500m_v15b_ep4/config.json` | 552 | `07037392f31bb7f6c3b6d83859187f40` |
| `A/bundles/A_bundle.tgz` | 3,827,226 | `a946f49ab5f8a984a9ceebf04a1e3f69` |
| `A/bundles/root_extras_A.tgz` (`retnet_code.tgz`, `_gemm_probe.py`) | 2,528,824 | `1031c37604f43aa047cd3c1fc4bd2df0` |
| `_synth_extract/data_cache/_synth/*` (4 files) | 25,384,960 total | matches A and B (identical) |

`A_bundle.tgz` contains: `docs/` (68 files), `scripts/` (173), `tasks/` (29), `retnet_hf/` (9),
`tests/`, `_incoming/`, `logs/` (61 files: `logs/linux`, `trainer_state_archive`, backups, control
files, `_dl_manifest.tsv`), all checkpoint `config.json`/`training_args.bin` (incl. ep4),
`data_cache/**/meta.json` + `pretrain_v2/manifest.json`, root `*.py` (`play_v2.py`, `run_task.py`,
`check_task_config.py`).

### Machine B
| File | Size | MD5 |
|---|---|---|
| `B/checkpoints/retnet_500m_v22_init/model.safetensors` | 2,016,755,648 | `ed925769bfff1c00a96cbd5bf9830cf7` |
| `B/checkpoints/retnet_500m_v22_init/config.json` | 552 | `07037392f31bb7f6c3b6d83859187f40` |
| `B/checkpoints/retnet_500m_v22_init/gamma_reinit.json` | 249 | `20f02b7bf65188bec4f3e5f3e9a68e5f` |
| `B/checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors` | 2,016,755,680 | `2c2803b31e4f468a9a19927ec698da77` |
| `B/checkpoints/retnet_500m_v21/checkpoint-159857/config.json` | 552 | `07037392f31bb7f6c3b6d83859187f40` |
| `B/checkpoints/retnet_500m_v21/checkpoint-159857/trainer_state.json` | 1,424,191 | `2922733729de1138d206ae0d4a5c3bfa` |
| `B/checkpoints/retnet_500m_v21/checkpoint-159857/training_args.bin` | 5,841 | downloaded (manifest) |
| `B/data_cache/ctx16k_val/val.ids.npy` | 6,554,128 | `c6af53f3bed876b28a504a7c49659420` |
| `B/data_cache/ctx16k_val/val.wcode.npy` | 3,277,128 | `c0080d743868105d77610c6ed4cf4cab` |
| `B/bundles/B_bundle.tgz` | 704,056,738 | `c913b649606ffdbf760b74708e7f5d56` |
| `B/bundles/root_extras_B.tgz` | 2,528,824 | `1031c37604f43aa047cd3c1fc4bd2df0` |
| `B/manifests/B_payload_files.txt` | 2,273 | `1583ea39d0fb0e4bfd6028b048904401` |

`B_bundle.tgz` contains: **all 129 log files** (`logs/archive` = 30 v21_ddp snapshot logs incl.
9.9 MB `v21_ddp_1019_1712.out`, `logs/linux` `v21_ddp.out`, `logs/curves` CSV/LR logs, `holdout_eval_*
.jsonl`, `trainer_state_archive`, 5 code-backup snapshots), `docs/` (68), `scripts/` (204),
`tasks/` (36), `retnet_hf/` (9), `tests/`, `_incoming/`, all checkpoint configs incl. v21/v22 dirs,
`data_cache/**/meta.json` for every pack, root `train.py`/`run_task.py`/`play_v2.py`.

## Cross-check against local copies (skipped as duplicates — verified identical)

| Item | Machine | Verification |
|---|---|---|
| `checkpoints/retnet_500m_v21/model.safetensors` | B | md5 `53889be5…` == local `retnet_500m_v21_export` |
| `checkpoints/retnet_500m_v15b_ep3/model.safetensors` | A/B | md5 `76e913a4…` == local copy |
| `data_cache/chat_pack_v13/*` (6 files) | A/B | byte sizes == local copy |
| `data_cache/pretrain_v2/*` (62 npy + manifest) | A | manifest md5 `ba2d3ec8…` and file list == local copy |
| `data/hf/ling_coder` parquet cache (2.5 GB) | A | raw HF download cache, re-downloadable |
| `checkpoints/retnet_500m_v15b_ep3/ep4` (B sparse copies) | B | ep4 pulled from A (md5-identical source) |

## Deliberately not pulled (user chose "models only" on 2026-10-28)

- `data_cache/hf_pack_code2` shards (~10.0 GB) — derived token pack; rebuildable from Ling-Coder raw data.
- `data_cache/hf_pack_sft` train/val (~1.8 GB) — derived SFT token pack; `meta.json` kept in bundle.
- `data_cache/hf_pack_ctx16k` shards (~0.95 GB) — derived 16k pack; `meta.json` kept in bundle;
  `ctx16k_val` val split **was** kept (9.8 MB).
- v21 intermediate checkpoints `157200/158400/159600` model weights (~6 GB) + all `optimizer.pt`,
  `scheduler.pt`, `rng_state*.pth` (training states; final export + last checkpoint 159857 preserved).
- v21 HF-upload `parts/` & `ap_parts/` (byte-split copies of the final v21 model — reconstructable).

## Transfer notes (why it was slow)

- No-GPU mode cgroup quota is **0.5 CPU core per container**; SSH/SFTP crypto + disk I/O share it.
  Host was also heavily loaded (`/proc/loadavg` 14–25, host-wide).
- Measured: single scp 2.55 MB/s on an idle host → 0.28–0.75 MB/s when loaded.
  2 parallel streams helped only while CPU was free (~4 MB/s), 5 streams collapsed (~0–0.6 MB/s)
  because they contend for the same 0.5-core quota; killing stale sessions and forcing
  `aes128-gcm@openssh.com` restored ~1.6–2.0 MB/s per stream.
- B's direct egress to this machine was throttled to ~0.03 MB/s, while **B→A datacenter-internal
  relay ran at ~12 MB/s**; B's payload was relayed to A and everything was pulled from A.

## Local layout

- `archive/20261028_recover/downloaded/` — models, bundles, ctx16k_val, `_synth_extract/` (6.33 GB).
- `archive/20261028_recover/extracted/{A,B}/` — unpacked log/code/doc bundles (0.18 GB, 926 files).
- `archive/20261028_recover/{survey,inventory}.json`, `remote_A_md5.txt`, `remote_B_md5.txt`,
  `models_manifest.json`, `plan_check.json` — audit trail.

## Log completeness (verified 2026-10-28 21:xx)

Byte-for-byte diff of `find logs -type f -printf '%s %P'` on each machine vs the unpacked local bundle:

| Machine | Remote | Local | Missing | Extra | Size mismatches |
|---|---|---|---|---|---|
| A | 61 files / 6.54 MB | 61 files / 6.54 MB | 0 | 0 | 0 |
| B | 129 files / 169.07 MB | 129 files / 169.07 MB | 0 | 0 | 0 |

- No TensorBoard event files (`events.out.tfevents*`) or other log-like files exist outside `logs/`
  (searched both machines; the only `*.log` outside are LaTeX build logs in `docs/`, included in the docs bundle).
- Recovered additionally as training records: `trainer_state.json` + `training_args.bin` for
  v21 checkpoints 157200 / 158400 / 159600 (6/6 MD5 verified) and 159857 (already downloaded earlier),
  laid out under `downloaded/B/checkpoints/retnet_500m_v21/`.
- Still intentionally not pulled (not logs, per "models only" choice): the intermediate checkpoint
  model weights and optimizer/scheduler/rng states.

## Dataset reconstruction recipes

`archive/20261028_recover/RECIPES.md` — exact rebuild steps, source URLs/manifests, expected
`meta.json` token counts and MD5s for every skipped pack (`hf_pack_code2`, `hf_pack_sft`,
`hf_pack_ctx16k`) and their chain dependencies (`hf_pack_math`, `hf_pack_textbook`, `hf_pack_prog`,
plus `hf_pack_code` / `hf_pack_chinese_web`).


## Machine C (third rescue, 2026-10-28 evening)

| Field | Value |
|---|---|
| SSH | `westd` :24808, `root@connect.westd.seetacloud.com` |
| Hostname | `autodl-container-yecje9wfdg-298e62fc` |
| Machine state | Oct 26 08:03 snapshot — **the repair phase-1 clone** (v21 export + repair planning), no-GPU (0.5 core), disk 8.7 G / 62 G used |
| Saved | `downloaded/C/bundles/C_bundle.tgz` 24,213,435 B (`70a89e2e497c09e60ee56c32a2503d3e`); `downloaded/C/val_pack_C.tar` 13,373,440 B (`adbee876cf5a3518b20d42b77c7eee1e`); unpacked in `extracted/C/` |

**C_bundle.tgz contents** (file counts verified against the remote tree, all equal):
docs 119 · scripts 346 · tasks 51 · retnet_hf 28 · tests 75 · `_incoming` 6 · retnet (old package) 16 ·
serve (old copy) 6 · bench (harness) 28 · logs 132 · checkpoint configs 8 · data_cache meta 3 ·
root `check_task_config.py` / `play_v2.py` / `run_task.py` / `train.py`. The old `serve/`, `bench/`,
`retnet/` snapshots are unique to this machine (not in the A/B bundles); local repo `play_v2.py` and
`run_task.py` are byte-identical to C's versions.

**Logs: complete and exact.** Remote vs unpacked diff: **132/132 files, 169.07 MB, 0 missing,
0 extra, 0 size mismatches**. C's logs are A∪B plus three unique files:
`logs/repair_v21_planner/instance_phase1_evidence.log`, `remote_sha256_pretrain_v2.txt`,
`surgery.log` (only `ctrl.txt`, already saved from A/B, is absent here).
Those three files are the **Oct-26 repair phase-1 provenance**: build audits for `repair_main`
(46 shards, 2.307 B tok) / `repair_anneal` (30 shards, 1.500 B tok) / `val_pack` (2175×2049), the
pre-training load, and code hashes. Cross-check: the evidence's `v21_export/model.safetensors`
sha256 = `a76da716…` **equals the local headline `checkpoints/retnet_500m_v21_export` model sha256**.

**Also captured with C (logs):** `_dl_manifest_full.tsv` (62 rows — complete URL+size manifest for
all four raw corpora; supersedes the 31-row copy), `_plan_smoke_ddp.json`,
`linux/_run_config_20261013_032429.json`, `linux/build_ctx_mix.out`, `linux/chain_v22.out`,
`linux/v22_ctx16k.out`, `eval_curve.csv`, `holdout_eval.jsonl`, `samples_*.txt`, `train_curve.csv`,
`curves/*` (incl. `full_history*.csv`), and the full doc/bench/serve snapshots.

**Verified duplicates → not re-downloaded:** `checkpoints/retnet_500m_v21` and
`…/v21_export` model files (md5 `53889be5…` = local); `data_cache/chat_pack_v13` (train ids/wcode
md5 = local); `data_cache/pretrain_v2` (manifest md5 `ba2d3ec8…`, 62 npy = local); `data_cache/val_pack`
both files md5-identical to local (tar kept in archive anyway). `data/` is empty;
`data_cache/repair_main` / `repair_anneal` are symlink mixes whose target shards (pretrain_v2) are
already local; `checkpoints/repair_v21/revived` is empty.

**Release-ready** once the user confirms; temp tars and the temporary SSH key were removed from it.
