# DIRECTORY_MAP — one project, ten functional parts

The repository is a single project split into **ten functional parts** (plus the chat encoder). Each
part has exactly one canonical directory and one version; anything not on this map is history under
`archive/` or `docs/archive/`. Authority rules: [`../CANONICAL.md`](../CANONICAL.md); versions:
[`../VERSIONS.md`](../VERSIONS.md); feature ownership: [`../FEATURES.md`](../FEATURES.md).

| # | Functional part | Canonical path | Version | Status |
| --- | --- | --- | --- | --- |
| 1 | Core runtime | `retnet/` | runtime v2 | live |
| 2 | HF training stack | `retnet_hf/` | hf v2 | live |
| 3 | Training launcher + run configs | `run_task.py` + `tasks/` | v2 | live |
| 4 | Data + evaluation tooling | `scripts/` (`repair/`, `longctx/`) | tools v2 | live |
| 5 | Serving / deployment | `serve/` | serve v3 | live |
| 6 | Benchmark harness | `bench/` | bench v1 | live (legacy scoring basis) |
| 7 | Verification | `tests/` | v2 | live |
| 8 | Documentation + figures | root `*.md` + `docs/` + `figures/` | docs v2 | live |
| 9 | Artefacts | `checkpoints/`, `data_cache/`, `logs/` | live artefacts | on disk, gitignored |
| 10 | History | `archive/` | immutable | evidence only |
| — | Chat prompt encoder | `play_v2.py` (root) | v2 | live, used by `serve/` |

**Where training runs.** Parts 2–4 form the training path, and that path executes on **rented AutoDL GPU
instances** (2 × RTX PRO 6000 ¥13.97/h, 1 × 3090 ¥1.48/h, no-GPU ¥0.10/h for upload/transfer). The
canonical workflow is: CPU/local data build (`scripts/`) → stage packs/code/model to the instance →
`run_task.py --config tasks/<run>.json` → gate evaluation + export on the instance → pull checkpoints and
the small log/summary set → stop the instance → serve the chat model locally (`serve/` on the local
RTX 3070). The local machine is dev + inference only; it is not where the 0.5B model is trained.

## 1. Code parts

### `retnet/` — runtime v2 (live)

The format and model-math layer shared by serving and scripts. Owner: code-mainline.

| File | Function |
| --- | --- |
| `model.py` | handwritten RetNet: retention, multi-scale decay γ, parallel/chunkwise/recurrent forms, `generate` |
| `tokenizer.py` | ByteLevel BPE wrapper (vocab 20,000) |
| `chat.py` | the single dialogue encoder shared by training and inference (persona block, turn format) |
| `packing.py` | text cleaning / SFT parsing / packing helpers |
| `data.py`, `flatdata.py` | dataset helpers and int16 flat-shard mmap dataset |
| `__init__.py` | package exports |

### `retnet_hf/` — hf v2 (live)

HuggingFace-format training stack. Owner: code-mainline.

| File | Function |
| --- | --- |
| `modeling_retnet.py` | HF-format model: `RetNetHFConfig`, `MultiScaleRetention`, `GrowthLayerNorm`, GLA gate routing, fused-CE interlock |
| `train.py` | Trainer entry: preflight (surgery manifest), `SlabAudit` liveness, `GammaGuard`, freeze hooks, LR absolute groups |
| `plan.py` | hot-loadable stage plan (data dirs, steps, LR, save cadence) |
| `control.py` | external control flags: continue / stop-now / stop-after-checkpoint / save-now |
| `data.py` | `PackedChatDataset` (packed int16 + wcode) and flat-stage readers |
| `retention_fast.py` | closed-form chunkwise kernel (`RETNET_FAST_CHUNKWISE`) |
| `fused_ce.py` | fused linear cross-entropy (interlocked off by default) |
| `gla_kernel.py`, `gla_train_patch.py` | GLA-S gate kernel and training patch (optional architecture probe; not in the current releases) |

### `scripts/` — tools v2 (live)

Curated flat set plus exactly two sub-pipelines. Owner: code-mainline.

| Entry | Function |
| --- | --- |
| `build_flat_corpus.py` | external parquet/jsonl → int16 flat token shards |
| `build_chat_mix_v13.py` | rebuild `chat_pack_v13` from v9 token stream (R1 CoW re-encoded) |
| `build_sft_mix.py`, `build_ctx_mix.py` | mixed SFT / 16k context-mix builders (legacy support) |
| `prepare_pretrain_v2.py`, `merge_shards.py` | pretraining corpus builders/reducers |
| `bench_v3.py`, `compile_bench.py`, `bench_report.py` | benchmark build/run/report drivers |
| `chat_behaviour_suite.py` | free chat-behaviour regression: cap-hits, unclosed `<think>`, stop reasons, length, tok/s (local GPU) |
| `check_export_gamma.py` | free CPU audit of a RetNet export's decay: fails a claimed 16k model with no retained γ path |
| `eval_holdout.py`, `eval_chat_hf.py`, `capability_eval.py` | older evaluators (superseded by `scripts/repair/plan_eval.py` for the criterion) |
| `export_figures.py`, `plot_training_status.py` | regenerate `figures/` from logs |
| `scripts/repair/` | repair pipeline: `plan_build_data.py`, `plan_surgery.py`, `plan_verify.py`, `plan_freeze.py`, `plan_eval.py`, `plan_analyze.py`, `gla_*`, `common_*`, `verify_*` |
| `scripts/longctx/` | long-context pipeline: `build_longctx_data.py`, `calibrate_gamma.py`, `longctx_eval.py`, `chat_val.py`, `build_needle_data.py`, `needle_probe.py` |
| `setup_autodl_clone_ssh.ps1` | remote-instance SSH alias setup (the only `scripts/linux/` survivor, kept flat) |

The rest of the old `scripts/linux/` set (remote launch/watchdog/chain helpers) and the `_*.py` one-off
probes are archived under `archive/20261028_reorg/scripts_legacy/` (linux helpers under
`scripts_legacy/linux/`). `build_chat_mix_v10.py` is kept because `build_chat_mix_v13.py` imports it;
`scripts/repair/gla_kernel.py` + `gla_train_patch.py` are the conversion-tool copies that stay live
alongside the training-side `retnet_hf/` versions.

### `serve/` — serve v3 (live)

| File | Function |
| --- | --- |
| `retnet_play_server.py` | FastAPI + SSE play server: single-worker FIFO, recurrent decoding, `--root_path /play`, `--context 2048`; account/conversation endpoints, chat persistence, title jobs, `--accounts_db` |
| `play_store.py` | SQLite store (no torch/FastAPI): users (PBKDF2), hashed cookie sessions, conversations, messages with `reply_ids` + per-turn `meta`, import/restore |
| `play_titles.py` | model-generated conversation titles from the same served weights (prompt, sanitize/fallback, `generate_title`) |
| `index.html` | browser UI (streaming chat, Markdown + KaTeX LaTeX rendering with code blocks/copy, stats under the reply, mobile layout, default 384 new tokens, AES preset, **default concise system prompt** since 2026-10-29, cancellable generation, `#settings` opens the panel; accounts dialog, conversation sidebar, data-format/plain-text export, data-format import) |
| `start_play.ps1` | one-command start/stop/status/clean for backend + cloudflared connector + supervisor; `-AccountsDb` moves the store |
| `_play_supervisor.ps1` | watchdog: polls pids every 3 s and cleans up orphaned service processes |
| `DEPLOY.md` | original deployment mechanics (host names redacted); current facts in [`../docs/DEPLOY.md`](../docs/DEPLOY.md) |

### `bench/` — bench v1 (live, legacy scoring basis)

Frozen benchmark harness. Owner: code-mainline. `CONTRACT.md` (authoring contract), `checkers.py`
(44-predicate DSL), `registry.py` (validation/weights), `runner.py`, `fastgen.py` (bit-exact decoder),
`analysis.py` (McNemar + discrimination), `render.py`, `gen_basics.py`, `items/` (human items),
`pools/` (content pools), `data/` (frozen `bench_v3.jsonl` + SHA256 manifest). Last full scoring run was
on the v15b-era model; the current models have not been re-scored on it.

### `tasks/` — run configs v2 (live)

Flat directory, one JSON per run/plan: `repair_v21_r1/r2.json` (canonical runs), `plan_repair_r1/r2.json`
(stage plans), `longctx_run.json` + `plan_longctx.json`, `longctx_run8k.json` (unused fallback),
`needle_run.json` + `plan_needle.json`, `repair_p05_*.json`, `gla_*` (unfunded GLA-S ladder),
`plan_longctx*`/`longctx_probe*` (probes). Obsolete 272M-era configs and `start_*.bat/.ps1` launch
scripts are archived under `archive/20261028_reorg/scripts_legacy/tasks/` unless still referenced.

### `tests/` — v2 (live)

Flat pytest suite. Groups: model math/equivalence
(`test_model`, `test_fast_chunkwise`, `test_parallel_chunkwise_equiv`), training stack
(`test_plan_*`, `test_control`, `test_live_params`, `test_no_decay_1d`, `test_train_config_guards`),
data (`test_build_scripts`, `test_eos_present`, `test_val_disjoint`, `test_longctx`), serving
(`test_play_v2_prompt`), bench (`test_checkers`, `test_bench_equivalence`, `test_runner_lockstep`), and
regressions (`test_regressions_extra`, `test_growth_trainable`, `test_head_group_norm`, `test_gamma_reinit`).

## 2. Documentation part

### `docs/` — docs v2 (live, flat)

| Path | Function |
| --- | --- |
| `docs/*.md` | the current docs set: this map, INDEX, ARCHITECTURE, VERSIONS, RESULTS, REPRODUCTION, DEPLOY, DATA, TRAINING, EVAL |
| `docs/archive/` | historical docs: `plans-2026-10/` (2026-10 plan set), `notes-2026-10/` (numbered engineering notes), `report-src-2026-10/` (report sources), `restored-2026-10-24/` (26 restored notes + index), plus loose old dataset tables |
| `docs/latex/` | LaTeX sources/builders for the bilingual technical reports (272M, 0.5B) — publication source, not historical |
| `docs/paper/` | the RetNet reference paper (arXiv 2307.08621) |

`figures/` — the single figures directory: `fig-*.pdf` + `fig-*.png` (every training/benchmark figure),
`data/` (raw CSVs behind the 0.5B curves), `raw/` (untitled PDFs as used by the technical report),
`shots/` (UI screenshots), `README.md` (provenance + regeneration). `docs/figures/` was merged into it
and removed on 2026-10-28.

## 3. Artefact part (gitignored, on disk only)

| Path | Function |
| --- | --- |
| `checkpoints/` | canonical model versions only: `retnet_500m_v21_export` (v21.0), `retnet_500m_repair_heldout` (v21.1), `retnet_500m_repair_chat` (v21.1-chat), `longctx_16k` (v21.2), plus `longctx/` run dirs and `needle_run` if present. Old models → `archive/20261028_reorg/checkpoints_legacy/` |
| `data_cache/` | canonical packs only: `chat_pack_v13`, `pretrain_v2`, `repair_main`, `repair_anneal`, `longctx`, `needle`, `val_pack`, `wikitext103_v16k`, `wikitext2`, `nonhf`, plus `index.json`/`dataset_survey.json`/`INDEX.md`. Other packs → `archive/20261028_reorg/data_legacy/`. Shapes/purpose: [`DATA.md`](DATA.md) |
| `logs/` | canonical evidence: `logs/longctx`, `logs/needle`, `logs/serve*`, `logs/play_state.json`, `logs/repair_v21/` (small summary set). Other run dirs → `archive/20261028_reorg/logs_legacy/` |

Each of these directories has its own `README.md` on disk describing the canonical contents; they are
gitignored, so those READMEs are not tracked.

## 4. History part

`archive/` — immutable evidence. Never a runtime path.

| Path | Content |
| --- | --- |
| `archive/20261028_reorg/` | this reorganisation: `PLAN.md`, `INDEX.md` (ledger), `reports/`, and buckets `snapshots/` (the two 2026-10-24 trees), `legacy_root/`, `legacy_dir/`, `kaggle/`, `research/`, `papers/`, `hf_cache/`, `code_legacy/`, `scripts_legacy/`, `checkpoints_legacy/`, `data_legacy/`, `logs_legacy/` |
| `archive/20261028_recover/` | rescue of three old AutoDL machines: `MANIFEST.md`, `RECIPES.md`, downloaded bundles/extracted trees |
| `archive/20261028_longctx_pull/` | pulled long-context artefacts, `models/` copies of `retnet_500m_repair_heldout` and `longctx_16k` |
| `archive/20261019_3090_recover/`, `archive/20261019_instance_pull/` | earlier instance recoveries (272M/0.5B era) |
| `archive/20261020_Submit/`, `archive/kaggle/`, `archive/data/`, `archive/crash/`, `archive/logs_scratch/`, `archive/retnet_hf_fp16/` | earlier snapshots/submissions, TPU notebooks, relocated data, crash dumps, fp16 fork |
| `archive/20261028_reorg/{research,papers,kaggle,legacy_dir,legacy_root,hf_cache}/` | the early-era trees swept out this round: `research/` (research notes), `Papers/`, `Kaggle/` (TPU runs), `legacy/` (superseded code + first handwritten snapshot), old root `train.py`/`play.py`, `hf_cache/` |
| `archive/20261028_reorg/snapshots/` | the two audited 2026-10-24 trees (`20261024_Submit_pre-audit/`, `20261024_verification/`) — evidence only, never a runtime path |
| `archive/_undo/`, `archive/INDEX.md`, `archive/MANIFEST.baseline.sha256`, `archive/logs_bundle.tgz` | undo scripts, relocation ledger, pre-move hash baseline, old log bundle |

## 5. Root files

`README.md`, `README.zh-CN.md` (same facts, two languages); `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`,
`RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`; `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`;
entry points `run_task.py` (training launcher) and `play_v2.py` (chat encoder used by serve). Nothing
else belongs at the root — `train.py`/`play.py` are archived under
`archive/20261028_reorg/legacy_root/`.

Regenerable caches (`__pycache__/`, `.pytest_cache/`, `.git/`) are not parts; delete caches freely, never
tracked evidence.
