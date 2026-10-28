# code-mainline — mainline consolidation report (2026-10-28)

**Owner:** `code-mainline` (task-4). **Status:** complete, tree green.
**Mainline definition (per Lead/user direction):** the project's mainline is the **AutoDL remote training
workflow** — build tokens/data → rent an AutoDL GPU instance → `run_task.py --config tasks/<run>.json`
(`retnet_hf/` + `scripts/`) → pull checkpoints/logs → serve locally (`serve/` + `play_v2.py`).
Everything that is not part of that workflow is history and was moved to `archive/20261028_reorg/`.

- Base commit state: working tree on `main` (modifications present before this task were not reverted).
- No destructive git commands were run. Live play service on `127.0.0.1:8077` was never stopped or touched.

---

## 1. Final canonical code tree (only functional parts)

| Part | Directory / path | Files | Single version |
|---|---|---|---|
| Core runtime | `retnet/` | 7 `.py` (`__init__, chat, data, flatdata, model, packing, tokenizer`) | runtime v2 |
| HF training stack | `retnet_hf/` | 10 `.py` (`__init__, control, data, fused_ce, gla_kernel, gla_train_patch, modeling_retnet, plan, retention_fast, train`) | hf v2 |
| Training launcher | `run_task.py` (root) | 1 | v2 |
| Chat encoder | `play_v2.py` (root) | 1 | v2 |
| Configs | `tasks/` (flat) | 25 JSON (13 task configs + 12 plans) | v2 |
| Data/eval/repair tooling | `scripts/` (flat) + `scripts/repair/` + `scripts/longctx/` | 33 top-level (32 `.py` + `setup_autodl_clone_ssh.ps1`), 24 repair, 6 longctx = 63 | tools v2 |
| Serving | `serve/` | 5 (`retnet_play_server.py`, `index.html`, `DEPLOY.md`, 2 ps1) | serve v2 |
| Benchmark harness | `bench/` | 17 (keep as-is, flat; only docstrings updated) | bench v1 |
| Verification | `tests/` | 25 `.py` (23 tracked + 2 new: `test_longctx.py`, `test_plan_integration.py`) | v2 |
| Artefacts | `checkpoints/`, `data_cache/`, `logs/` | untouched (other owners) | live |
| History | `archive/` | + `archive/20261028_reorg/{legacy_root, code_legacy, scripts_legacy}/` this round | immutable |

No new top-level directory was created. `scripts/` has **only** `repair/` and `longctx/` subdirectories.

**Final directory list (for docs-rewriter directory READMEs):**
- Code parts: `retnet/`, `retnet_hf/`, `scripts/` (+ `scripts/repair/`, `scripts/longctx/`), `serve/`,
  `bench/`, `tasks/`, `tests/`. (docs-rewriter has already added one `README.md` per code dir; those are not
  counted as code files above.)
- Empty/removed dirs this round: `scripts/linux/` (archived — only `scripts/setup_autodl_clone_ssh.ps1`
  remains, flat under `scripts/`); root `train.py`/`play.py` removed from root (archived).
- Archive buckets created/receiving files this round:
  `archive/20261028_reorg/legacy_root/`, `archive/20261028_reorg/code_legacy/tasks_legacy/`,
  `archive/20261028_reorg/code_legacy/retnet_hf/`, `archive/20261028_reorg/scripts_legacy/` (+
  `scripts_legacy/linux/`, `scripts_legacy/repair/`).

### retnet/ vs retnet_hf/ boundary (no duplicate modules)

- `retnet/` = **reference/runtime package without transformers**: tokenizer (`BPETokenizer`), canonical chat
  encoding (`chat.py`, shared by data builders, `play_v2.py`, serve and `bench/render.py`), reference
  `RetNetLM` math (`model.py`, used by `tests/test_model.py` + `tests/test_bench_equivalence.py` and by the
  eval tools for handwritten checkpoints), flat/mmap data loaders (`data.py`, `flatdata.py`), packing helpers
  (`packing.py`).
- `retnet_hf/` = **HF-format training/inference stack**: `modeling_retnet.py` (PreTrainedModel, fast chunkwise,
  GLA kernel hooks, fused-CE interlock), `retention_fast.py` (Triton fast chunkwise), `fused_ce.py`,
  `data.py` (packed datasets/collator/stage GC), `plan.py` (plan runner/watcher), `control.py` (external
  run/stop channel), `train.py` (Trainer entry), `gla_kernel.py` + `gla_train_patch.py` (GLA runtime).
- `serve/`, `play_v2.py` and `bench/` import `retnet_hf.modeling_retnet`; data builders / longctx / repair
  tools import `retnet.tokenizer|chat|packing`. No module is duplicated across the two packages.
- **Known intentional tooling copies (not stale duplicates, kept):** `scripts/repair/gla_kernel.py` and
  `scripts/repair/gla_train_patch.py` are the conversion-tool copies used by `gla_convert.py`/`plan_eval.py`;
  `retnet_hf/gla_kernel.py` / `retnet_hf/gla_train_patch.py` are the training-side copies imported by
  `modeling_retnet.py` / `train.py`. Both sides are live, so both stay; the training side is the runtime one.
- Removed as truly unused: `retnet_hf/train_accelerate.py` (Aug-24 accelerate bare-loop micro-benchmark; no
  importer anywhere in code/tests/tasks; not in the Lead's live-module list) → archived.

## 2. Canonical entry points

```text
python run_task.py --config tasks/repair_v21_r1.json [--status|--dry|--monitor]
python play_v2.py ...                 # terminal chat / prompt encoder
serve/retnet_play_server.py           # FastAPI play service (port 8077), imports play_v2.encode_prompt_ids
python -m pytest tests -q             # verification
```

`run_task.py --help` works; all **13** canonical task configs pass `--dry` (exact `[cmd] ... --plan` printed,
see §6). `run_task.py` docstring examples were updated from the archived `v10_272m` config to
`tasks/repair_v21_r1.json`.

## 3. Active scripts (`scripts/`, curated)

Top level (32 `.py` + 1 `.ps1`):
`bench_batch_scaling.py`, `bench_decode_profile.py`, `bench_engine.py`, `bench_report.py`, `bench_v3.py`,
`build_chat_mix_v10.py` (imported by v13), `build_chat_mix_v13.py`, `build_ctx_mix.py`, `build_data_index.py`,
`build_dataset_table.py`, `build_flat_corpus.py`, `build_sft_mix.py`, `check_checkpoints.py`,
`check_task_config.py`, `compile_bench.py`, `dataset_notes.py` (imported by build_dataset_table),
`eval_cap_hf.py`, `eval_chat.py`, `eval_chat_hf.py`, `eval_holdout.py`, `export_figures.py`,
`export_full_curves.py`, `fix_recall_checks.py`, `gen_samples.py`, `grow_500m.py` (test loads it),
`monitor_training.py`, `plot_training_status.py`, `prepare_pretrain_v2.py`, `reinit_gamma.py` (test loads it),
`setup_autodl_clone_ssh.ps1`, `strip_compile_prefix.py`, `test_fast_chunkwise.py`, `verify_checkpoint_loads.py`.

`scripts/repair/` (24 — repair_v21 pipeline + GLA conversion tooling):
`analyze_weights.py`, `common_ctx_marginal.py`, `common_ctx_protocol.py`, `common_debug_identity.py`,
`common_finetune.py`, `common_gamma_sweep.py`, `common_probe.py`, `common_revive.py`, `common_verify.py`,
`gla_bench.py`, `gla_convert.py`, `gla_kernel.py`, `gla_probe.py`, `gla_smoke.py`, `gla_tests.py`,
`gla_train_patch.py`, `plan_analyze.py`, `plan_build_data.py`, `plan_eval.py`, `plan_freeze.py`,
`plan_probe_junk.py`, `plan_surgery.py`, `plan_tests.py`, `plan_verify.py`.

`scripts/longctx/` (6): `build_longctx_data.py`, `build_needle_data.py`, `calibrate_gamma.py`, `chat_val.py`,
`longctx_eval.py`, `needle_probe.py`.

Hard dependency notes for the kept set: `build_chat_mix_v13.py` imports `build_chat_mix_v10.py`;
`build_dataset_table.py` imports `dataset_notes.py`; `build_longctx_data.py`/`calibrate_gamma.py`/
`longctx_eval.py` are loaded by `tests/test_longctx.py` (read-only via importlib); `grow_500m.py`,
`reinit_gamma.py` are loaded by tests; `scripts/repair/plan_eval.py`, `gla_convert.py`, `gla_kernel.py`,
`gla_train_patch.py`, `plan_freeze.py` are imported by tests / `retnet_hf/train.py` (dynamic load);
`strip_compile_prefix.py` is named by a `retnet_hf/train.py` runtime error message.

## 4. Active `tasks/` (25 = 13 task configs + 12 plans)

Task configs: `repair_v21_r1.json`, `repair_v21_r2.json` (R1 heal/main, R2 anneal/chat), `repair_p05_rev.json`,
`repair_p05_ctl.json`, `gla_probe.json`, `gla_r1.json`, `gla_r2.json`, `gla_r3.json`, `longctx_run.json` (16k),
`longctx_run8k.json` (8k), `longctx_probe_eager.json`, `longctx_probe_comp.json`, `needle_run.json`.
Plans: `plan_repair_r1.json`, `plan_repair_r2.json`, `plan_p05.json`, `plan_gla_probe.json`, `plan_gla_r1.json`,
`plan_gla_r2.json`, `plan_gla_r3.json`, `plan_longctx.json`, `plan_longctx_8k.json`,
`plan_longctx_probe.json`, `plan_longctx_probe60.json`, `plan_needle.json`.
All are required by `tests/test_plan_integration.py` / `tests/test_longctx.py` or are a canonical run/plan.

## 5. Moved to archive (`archive/20261028_reorg/`) — 292 files moved, 1 restored

Bucket totals: `legacy_root/` 2, `code_legacy/` 35 (34 `tasks_legacy/` + 1 `retnet_hf/`), `scripts_legacy/`
255 (150 top-level + 46 `linux/` + 59 `repair/`). A few stale `__pycache__/*.pyc` travelled with
`scripts/linux/`; they are generated artefacts, not tracked evidence.

### 5.1 `legacy_root/` (2) — early local-era implementations, not imported by mainline
`train.py` (2026-08-20 handwritten local trainer), `play.py` (2026-08-21 handwritten-model terminal chat;
superseded by `play_v2.py`, which serve imports). Nothing in code/tests/tasks imports them.

### 5.2 `code_legacy/retnet_hf/` (1)
`train_accelerate.py` — unused accelerate micro-benchmark (no importer; superseded by `retnet_hf/train.py`).

### 5.3 `code_legacy/tasks_legacy/` (34) — obsolete epoch/stage configs + old start scripts
`_smoke_opt.json`, `_smoke_ref.json`, `_speed_b4a1.json`, `_synth_1_4b_arch.json`, `plan_ctx16k.json`,
`plan_ddp2.json`, `plan.json`, `start_v11_bf16_4k.bat`, `start_v11_fp16.bat`, `start_v12_detached.ps1`,
`start_v12.bat`, `start_v13_detached.ps1`, `start_v13.bat`, `start_v14_resume.bat`, `start_v14.bat`,
`v10_272m.json`, `v11_bf16_4k.json`, `v11_fp16.json`, `v12_272m.json`, `v13_272m_2k.json`,
`v14_272m_2k_cont.json`, `v14_272m_2k_opt.json`, `v14_272m_2k_resume.json`, `v15_500m.json`,
`v15b_500m_24g.json`, `v15c_500m_pro6000.json`, `v16_ep2_500m_pro6000.json`, `v17_ep3_500m_pro6000.json`,
`v18_ep4_500m_pro6000.json`, `v19_ep5_500m_pro6000.json`, `v20_fineweb_plan.json`, `v21_plan_ddp2.json`,
`v21_resume.json`, `v22_ctx16k.json`.

### 5.4 `scripts_legacy/` top level (150) — one-off diagnostics, superseded builders, old download/upload helpers
`README.md` (old scripts README; docs-rewriter writes the new one), `_add_citations.py`, `_audit_corpus_tokens.py`,
`_build_plan.py`, `_check_grow_output.py`, `_cleanup_C.py`, `_cost_model_cards.py`, `_cpu_footprint.py`,
`_cpu_threads.py`, `_cpu_timing.py`, `_crosscheck2.py`, `_crossdiff.py`, `_data_supervisor.py`,
`_diag_groupnorm_init.py`, `_diag_probe_loss.py`, `_diag_probe_nan.py`, `_diag_probe_nan2.py`,
`_diag_probe_seq.py`, `_download_final.py`, `_download_one.py`, `_fetch_corpora.py`, `_final_C_check.py`,
`_gen_code_doc.py`, `_gen_fix_doc.py`, `_hf_login_from_file.py`, `_hf_stage.py`, `_hf_upload.py`,
`_inventory_remote.py`, `_mem_C.py`, `_mem_drop_C.py`, `_mem_final_C.py`, `_mk_speed_cfg_b4a1.py`,
`_pack_C.py`, `_pagecheck.py`, `_pdf_probe.py`, `_prep_ext.py`, `_probe_bench_cats.py`, `_pull_old_machines.py`,
`_pull_parallel.ps1`, `_push_parallel.ps1`, `_refs.py`, `_resume_models.py`, `_run_bench_50k.ps1`,
`_run_bench_full.ps1`, `_run_opt500m.ps1`, `_run_scale_probe.ps1`, `_run_scale_probe2.ps1`,
`_run_zero_analysis.ps1`, `_scrub_context.py`, `_scrub_scan.py`, `_survey_C.py`, `_survey_C2.py`,
`_survey_C3.py`, `_survey_remote.py`, `_test_config_guard.py`, `_test_probe_driver.ps1`, `_test_rc_prop.py`,
`_verify_C_counts.py`, `_verify_fix_doc.py`, `_verify_pdf.py`, `activation_model.py`, `analyze_kernel_dump.py`,
`analyze_minidump.py`, `analyze_zero_categories.py`, `audit_items.py`, `audit_leak_truncation.py`,
`audit_mem.py`, `audit_r1_think.py`, `audit_sweep.py`, `bench_auto.py`, `bench_decode_opt.py`,
`bench_decode_speed.py`, `bench_peak.py`, `bench_step.py`, `bench_trainer.py`, `bench_v2.py`,
`build_chat_mix_v11.py`, `build_chat_mix_v4.py`, `build_chat_mix_v9.py`, `build_kaggle_notebook_tpu.py`,
`build_kaggle_notebook.py`, `build_recovery_mix.py`, `build_sft_samples.py`, `build_style_rp.py`,
`capability_eval.py`, `ce_precision.py`, `check_doc_invariants.py`, `collect_crash_dumps.ps1`,
`design_500m.py`, `diag_compile_numerics.py`, `diag_compile.py`, `diag_gpu_busy.py`, `diag_grad_accum.py`,
`diag_hard_categories.py`, `download_a_grade.py`, `download_extra_data.py`, `download_literature.py`,
`download_nonhf.py`, `download_r1_110k.py`, `download_roleplay_data.py`, `download_v10_aux.py`,
`fix_item_chk.py`, `fix_item_regex.py`, `fix_leaked_recall.py`, `flops_model.py`, `fp16_chunk_state.py`,
`fp16_diag.py`, `fp16_grad_diag.py`, `fp16_grad_first.py`, `fp16_keep_fp32.py`, `fp16_loc_8k.py`,
`fp16_locator.py`, `fp16_seq_scan.py`, `gemm_ceiling.py`, `grow_143m.py`, `grow_150m.py`, `grow_272m.py`,
`hf_dataset_survey.py`, `long_chain.ps1`, `make_kaggle_zips.py`, `make_probe_ckpt.py`, `mem_profile.py`,
`merge_shards.py`, `migrate_to_hf.py`, `mine_gutenberg.py`, `mine_literature.py`, `night_chain.ps1`,
`parse_remote_log.py`, `parse_segments.py`, `poetry_to_shard.py`, `precision_test.py`,
`prepare_pretrain_shards.py`, `prepare_sft_chat.py`, `probe_datasets.py`, `profile_kernels.py`,
`profile_step.py`, `real_train_loop.py`, `scale_speed.py`, `scan_gamma.py`, `show_curve.py`, `spot_check.py`,
`spot_text.py`, `test_fused_ce.py`, `train_loop.py`, `upload_hf.py`, `validate_fp16_fork.py`,
`validate_pretrain_data.py`, `verify_scale_probe.py`, `vram_budget.py`, `watch_272m_training.py`,
`windbg_mcp.py`.

### 5.5 `scripts_legacy/linux/` (46) — pre-`run_task.py` remote launch/watchdog shell helpers
`_archive_logs.sh`, `_arm_ep5.sh`, `_cancel_ep5.sh`, `_chain_ep3.sh`, `_chain_ep5.sh`, `_chain_v22.sh`,
`_curl_download.sh`, `_deploy_plan.sh`, `_deploy_watchdog_fix.sh`, `_disk_guard.py`, `_dl_parallel.py`,
`_fake_python.sh`, `_fetch_corpora.py`, `_finalize_v21.sh`, `_finalize.sh`, `_gemm_probe.py`,
`_graceful_stop.sh`, `_guard.sh`, `_health_check.py`, `_launch_ep4.sh`, `_launch_real.sh`,
`_launch_v20_plan.sh`, `_launch_v21.sh`, `_peak_watch.sh`, `_probe_instance.sh`, `_restart_tripwire.sh`,
`_resume_test.sh`, `_resume_v21.sh`, `_smoke_ddp.sh`, `_status.sh`, `_stop_now.sh`, `_supervise_fetch.sh`,
`_tail_training.sh`, `_test_maxhours.sh`, `_test_parse.sh`, `_test_run_train.sh`, `_verify_dl.py`,
`_watchdog.sh`, `env_check.py`, `extract_curves.py`, `make_synth_ckpt.py`, `make_synth_data.py`,
`run_train.sh`, `setup_autodl_ssh.ps1`, `speed_probe.sh`, `upload_manifest.txt`
(+ 2 stale `__pycache__` `.pyc`).

### 5.6 `scripts_legacy/repair/` (59) — one-off review-round verification probes
`_tmp_a_spec.py`, `verify_a_budget.py`, `verify_a_code_callbacks.py`, `verify_a_code_convertcheck.py`,
`verify_a_code_gla_real.py`, `verify_a_code_gla.py`, `verify_a_code_identity.py`, `verify_a_code_reload.py`,
`verify_a_code_static.py`, `verify_a_code_tasks.py`, `verify_a_ctx_bias.py`, `verify_a_ctx_bias2.py`,
`verify_a_data.py`, `verify_a_eos.py`, `verify_a_extra.py`, `verify_a_gla_cost.py`, `verify_a_gla_cost2.py`,
`verify_a_gla_dtype.py`, `verify_a_gla_grad_equiv.py`, `verify_a_gla_grad.py`, `verify_a_gla_identity.py`,
`verify_a_gla_identity2.py`, `verify_a_gla_kernel.py`, `verify_a_gla_planner_bench.py`,
`verify_a_gla_planner_bench2.py`, `verify_a_gla_share.py`, `verify_a_gla_smoke.py`, `verify_a_grad_probe.py`,
`verify_a_lineage.py`, `verify_a_marginal.py`, `verify_a_marginal2.py`, `verify_a_mix.py`,
`verify_a_params.py`, `verify_a_plan_surgery.py`, `verify_a_revive_check.py`, `verify_a_revived.py`,
`verify_a_slab_wake.py`, `verify_a_trace.py`, `verify_b_audit.py`, `verify_b_code_clean_compare.py`,
`verify_b_code_clean_runner.py`, `verify_b_code_convert_check.py`, `verify_b_code_gla.py`,
`verify_b_code_reload.py`, `verify_b_code_train.py`, `verify_b_ctxsweep.py`, `verify_b_data.py`,
`verify_b_evalhistory.py`, `verify_b_freegamma.py`, `verify_b_gamma.py`, `verify_b_gla_bf16delta.py`,
`verify_b_gla_dbg.py`, `verify_b_gla_static.py`, `verify_b_gla_time.py`, `verify_b_gla_timecheck.py`,
`verify_b_gla_v2kernel.py`, `verify_b_gla.py`, `verify_b_kernel.py`, `verify_b_surgery.py`.
**Restored to mainline:** `setup_autodl_clone_ssh.ps1` was moved out with `scripts/linux/` but is the live
AutoDL instance setup/health-check helper referenced by `RUNBOOK.md`; it was moved back **flat** to
`scripts/setup_autodl_clone_ssh.ps1` and its three self-path references updated.

## 6. Verification (exact commands / results, on the final tree)

```text
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q
  -> 84 passed in 23.25s            (baseline before any move: 84 passed in 30.99s)

C:\Tools\Miniconda3\envs\AI\python.exe -c "import retnet, retnet_hf, bench, play_v2, run_task"
  -> OK: import retnet, retnet_hf, bench, play_v2, run_task

C:\Tools\Miniconda3\envs\AI\python.exe -c "import serve.retnet_play_server"
  -> OK: FastAPI app imported, no server started

C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --help
  -> OK, argparse usage printed

run_task.py --config tasks/<each of 13 task configs> --dry
  -> 13/13 OK, each prints "[cmd] ... --plan ..."

python -m py_compile on all 62 kept .py under scripts/
  -> 62 compiled, 0 failures

http://127.0.0.1:8077/play/
  -> HTTP 200 (len 20160); live service untouched
```

No test was edited, deleted or moved: `tests/` still tests only canonical code and stayed green. Two tests are
new/untracked canonical files created before this task (`test_longctx.py`, `test_plan_integration.py`).

## 7. Uncertainties / actions for the Lead (not done — outside my scope)

1. **`RUNBOOK.md:32` path needs updating** (docs-rewriter): it says
   `scripts/linux/setup_autodl_clone_ssh.ps1`, but the file is now `scripts/setup_autodl_clone_ssh.ps1`
   (flat, per the "no new scripts/ nesting" rule; it is kept live because RUNBOOK treats it as the AutoDL
   setup step). `docs/DIRECTORY_MAP.md:76` + `docs/VERSIONS.md:42` say the whole `scripts/linux/` is archived —
   still true for the other 46 helpers, but they may want to add "(the SSH setup helper is now
   `scripts/setup_autodl_clone_ssh.ps1`)".
2. **`HF Access Token.txt` at the repo root** is a credential file and is outside my write scope; the target
   root file list has no such file. Recommend the Lead removes/archives it (do not commit it).
3. `retnet_hf/train_accelerate.py` archived: genuinely unused, not in the AutoDL live path. Flagged in case
   someone wanted it as a benchmark entry.
4. `scripts/repair/common_*.py` (8 files) are standalone repair-helper CLIs not imported by the `plan_*`
   pipeline. Kept under the conservative rule; they are candidates for archiving if a leaner `repair/` is
   wanted.
5. `scripts/build_dataset_table.py` + `dataset_notes.py` are unreferenced by code/tests but were named in the
   task brief as "keep if referenced"; kept. Note `build_dataset_table.py` writes `docs/07_数据集总表.csv`
   and cites `docs/05` — docs-rewriter may want to reconcile that with the new `docs/`.
6. Kept only because code/docstrings/tests name them: `grow_500m.py`, `reinit_gamma.py`,
   `test_fast_chunkwise.py` (tests / `modeling_retnet.py`), `strip_compile_prefix.py` (runtime error message),
   `fix_recall_checks.py` (bench registry docstrings), `bench_*` helpers used by `bench/`.
7. Historical (non-path) mentions of archived names remain in a few comments for provenance — e.g.
   `bench/checkers.py` "the old scripts/bench_v2.py (archived)", `bench/runner.py` "as bench_v2 did",
   `scripts/bench_v3.py` "(archived)". They are labelled archived; no live import resolves to them.
8. `retnet/data.py` and `retnet/flatdata.py` currently have no mainline importer (they are the reference
   loaders for the handwritten-model format). They are part of the defined `retnet/` runtime role
   (tokenizer/chat/packing/data/model math), so they were kept, not archived.
9. Untracked-but-canonical files the Lead must `git add` (they predate this task, created by earlier work):
   `retnet_hf/gla_kernel.py`, `retnet_hf/gla_train_patch.py`, whole `scripts/repair/` and `scripts/longctx/`,
   `scripts/setup_autodl_clone_ssh.ps1`, 12 longctx/gla `tasks/*.json`, `tests/test_longctx.py`,
   `tests/test_plan_integration.py`.
10. `scripts/__pycache__/`, `scripts/repair/__pycache__/`, `scripts/longctx/__pycache__/` contain stale
    `.pyc` files from before the curation (gitignored). Harmless; left for the Lead's final `git clean`
    decision (not run here).
11. Pre-existing working-tree modifications were left untouched: `retnet_hf/{modeling_retnet,plan,train}.py`,
    `serve/{index.html,retnet_play_server.py}`.
