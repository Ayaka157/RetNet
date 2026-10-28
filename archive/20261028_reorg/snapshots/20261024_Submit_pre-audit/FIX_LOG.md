# FIX LOG — 20261024_Submit_pre-audit

> **Round 2 appended at the end (2026-10-24).** It answers `20261024_verification/`
> (`VERIFICATION_REPORT.md` + `MATH_AND_THEORETICAL_CONSISTENCY_AUDIT.md`) and supersedes the
> earlier test counts and the two baseline / gradient-coverage descriptions. The body below is
> the round-1 record, kept as written.

Scope: every implementation defect in `_audit_fixed/AUDIT_REPORT.md` (6 × P0, 9 × P1, 11 × P2).
Method: read the report, then read the code before changing it; for each item re-check the
report's claim against the actual source, fix the **shared** root cause, and add a test that
fails if the fix is reverted. Documentation claims that were false were regenerated from the
code or rewritten against it. All checks below were re-run at the end from this directory.

Environment: Python 3.13.7, torch 2.10.0+cu128, transformers 4.57.6 (`C:\tools\miniconda3\envs\AI`),
CPU-only for the numeric/structure checks. No data/checkpoint claims are asserted here — those
are marked UNSURE where they depend on files not present in the snapshot.

Final state: `python verify.py` → 9/9 checks pass; `cd code && python -m pytest tests -q` →
**82 passed, 4 skipped**; both script-style tests print `all pass`.

---

## P0 findings

### P0-1 — E22 “chunked CE” did not chunk at the documented shape
- **Verdict**: CONFIRMED, exactly as stated.
- **Root cause**: `chunk_tokens` was a fixed *token count* (262 144). It is independent of
  `V` (the factor that makes the fp32 copy big) and larger than the production token count
  (`B·L = 32 768`), so the loop ran once and the 2.6 GB `[N,V]` fp32 copy remained.
- **Fix**: derive the chunk from a byte budget —
  `ce_chunk_tokens(V, chunk_bytes) = chunk_bytes // (4V)`; default 64 MB ⇒ 838 tokens/chunk
  at `V=20000`, 40 chunks at the production shape. Exposed as
  `RetNetHFConfig.ce_chunk_bytes` (persisted in `config.json`) and as an explicit
  `chunk_tokens` override for tests. Docstring contradiction removed.
- **Files**: `code/retnet_hf/modeling_retnet.py`.
- **Verification**: `tests/test_regressions_extra.py::test_ce_chunk_size_is_derived_from_a_byte_budget`
  (838 tokens/chunk at V=20000) and `::test_chunked_ce_splits_at_production_token_count`
  (spies on `F.cross_entropy` at `n=32768`, asserts ≥2 chunks, each ≤ budget, all tokens covered).
  The old test (`chunk_tokens=7`) still passes but is no longer the only guard.
- **Residual risk**: the budget bounds the fp32 logits slice only; CE internals
  (`log_softmax`) need roughly another copy. Peak is O(budget), not exactly 64 MB.

### P0-2 — `_preflight` made the documented rescue plan unstartable
- **Verdict**: CONFIRMED. `ratio < 0.95 → SystemExit` with no bypass; the plan starts from a
  33%-live checkpoint.
- **Root cause**: the guard conflated “fresh model with broken growth/init” (must refuse) with
  “deliberately pruned/grown checkpoint” (known state). It also had no baseline, so it could
  not tell whether *this* run made things worse.
- **Fix**: pure decision function `check_live_ratio(ratio, threshold, allow_dead, baseline)`:
  pass if above threshold, or explicit `--allow_dead_params`, or within 2% of a recorded
  baseline; otherwise refuse with both remedies in the message. `_preflight` writes
  `live_params.json` after `trainer.train()` returns (so an interrupted run records no
  baseline; docs/01 states this timing correctly) and reads it from `model_dir`/`output_dir`;
  the file stores `ratio_min` (historical minimum) so repeated sub-threshold erosion cannot
  re-base the baseline forever. `docs/02_resume_plan_220cny.md` §2 now tells the operator to pass the flag.
- **Files**: `code/retnet_hf/train.py`, `docs/02_resume_plan_220cny.md`, `docs/00F1_fix_matrix.md`.
- **Verification**: `tests/test_preflight_live.py` — four boundary cases of the pure function;
  `test_preflight_refuses_broken_fresh_model`; `test_preflight_allows_documented_pruned_start`
  (33% + flag); `test_preflight_uses_recorded_baseline`; `test_baseline_tracks_the_historical_minimum`.
- **Residual risk**: a checkpoint whose live ratio is already below the baseline but within 2%
  per run will still be allowed; the minimum is monotone now, so the erosion cannot continue
  indefinitely without tripping the 2% window eventually — but a one-off 1.9% loss is accepted.

### P0-3 — `require_eos` escape hatch was inert
- **Verdict**: CONFIRMED (mechanism). The data content is UNSURE (packs absent).
- **Root cause**: the key existed in `_FlatStage` and in the error message but was dropped by
  `Stage` (no field), `parse_plan` (not parsed), and `train.py`'s stage-dict builder.
- **Fix**: `Stage.require_eos: bool = True`; parsed in `parse_plan`; carried by
  `train.py::plan_stage_specs` into `StagePackedDataset`; included in hot-reload
  (`Stage.signature`, `update_stages`).
- **Files**: `code/retnet_hf/plan.py`, `code/retnet_hf/train.py`, `code/retnet_hf/data.py`.
- **Verification**: `tests/test_plan_eos.py` goes JSON → `parse_plan` → `plan_stage_specs` →
  `stage_ready` on an eos-free shard: `require_eos:false` opens, absent key refuses with the
  correct remedy text, hot reload keeps the value.
- **Residual risk**: whether the v22 mixtures actually contain eos is still UNSURE; the code
  path is now correct but the data fact needs a data-machine check.

### P0-4 — E07 comment asserted a gradient audit that did not exist
- **Verdict**: CONFIRMED. `grep grad.abs` found it only in `scripts/grow_500m.py`.
- **Root cause**: a comment was used in place of a check; the previous “fix” replaced one
  rationalising comment with a claim of a check that did not exist.
- **Fix**: implemented `GradCoverageCallback`: registers a backward hook on every
  `requires_grad` parameter (reading `p.grad` in `on_step_end` is useless — HF calls
  `zero_grad()` before callbacks), records `max|grad|`, and at step 1 aborts when the
  element fraction of dead parameters exceeds `--dead_grad_tol` (default 2%). Stale comment
  deleted; `live_param_ratio` no longer doubles as the only “liveness” evidence.
- **Files**: `code/retnet_hf/train.py`, `code/scripts/_gen_code_doc.py`, `docs/00F1_fix_matrix.md`.
- **Verification**: `tests/test_grad_coverage.py` — healthy model has no dead params; freezing
  `blocks.1.msr.q_proj.weight` makes it dead; `on_step_end` raises `SystemExit`; hooks are
  removed afterwards; the check waits for the configured step.
- **Residual risk**: with `find_unused_parameters=False` under DDP, a parameter that is unused
  on some ranks may be reported dead; that is the intended meaning (it receives no gradient on
  this rank). Hook overhead is one Python call per parameter per backward until step 1 only.

### P0-5 — status table contradicted README, verifier certified it
- **Verdict**: CONFIRMED (doc 01 claimed not-fixed for E10/E11/E12/E15/E18/E19/E21/E22/E23).
- **Root cause**: three hand-maintained status locations and a verifier that never read them.
- **Fix**: `code/scripts/fix_status.py` is the single source (`FIX_STATUS`, `FIX_NOTE`);
  `_gen_code_doc.py` and `_gen_fix_doc.py` consume it; `verify.py` G-check compares
  `fix_status` vs docs/01_function_reference.md table vs docs/00F1_fix_matrix.md `**Status**` vs README table. All docs regenerated.
- **Files**: `code/scripts/fix_status.py` (new), `_gen_code_doc.py`, `_gen_fix_doc.py`,
  `verify.py`, `README.md`, `docs/01_function_reference.md`, `docs/00F1_fix_matrix.md`.
- **Verification**: `verify.py` prints
  `[G] status tables: fix_status 27, 01 27, README 27, 00F1 27`
- **Residual risk**: the README table is still *written* by hand (verify enforces equality,
  it does not generate the file). A README generator would remove the last manual step.

### P0-6 — E13 GC guard could never be satisfied by the producer
- **Verdict**: CONFIRMED by inspection and by running the producer.
- **Root cause**: the guard demanded `rebuild_cmd`/`source_ids`; `build_flat_corpus.py` wrote
  neither. The only passing test hand-wrote a fixture no shipped tool creates.
- **Fix**: producer now writes `argv`, `rebuild_cmd`, and `source_ids` into `meta.json`;
  `gc_stage` accepts `rebuild_cmd`, `source_ids`, or legacy `sources + text_fields`
  (`_proves_rebuildable`); added the missing “do not delete the validation set” check via
  `protect()` + `norm_key` (the old docstring claimed it, the body did not implement it).
  `tests/test_producer_gc.py` trains a tiny tokenizer, runs the real producer, then GCs the
  produced directory.
- **Files**: `code/scripts/build_flat_corpus.py`, `code/retnet_hf/data.py`,
  `code/retnet_hf/train.py` (protect call).
- **Verification**: producer test — `freed > 0` and shards gone; legacy meta accepted; meta
  without proof refused; protected dir refused.
- **Residual risk**: `_rebuild_cmd` records the argv, not the input data’s continued
  existence; the proof means “reproducible if inputs still exist”, which is what the metadata
  can witness. Source existence is not checked.

---

## P1 findings

### P1-1 — documented test command / “56 passed” did not reproduce
- **Verdict**: CONFIRMED (exit 4 from the root; 5 collection errors from `code/`).
- **Fix**: README command is `cd code`; true counts measured (**82 passed, 4 skipped**);
  `tests/conftest.py` excludes five files that import modules outside this snapshot
  (`retnet/`, `bench/`, `play_v2`), with a per-file reason table; the 4 skips (missing
  tokenizer, gitignored) are documented. `00F1_fix_matrix.md` no longer claims “41”.
- **Files**: `README.md`, `code/tests/conftest.py`, `docs/00_error_table.md`, `docs/00F1_fix_matrix.md`.
- **Verification**: `pytest tests -q` → 82 passed, 4 skipped; both script tests pass.
- **Residual risk**: the five excluded files are still shipped; if the reviewer expects them
  to run, they must be vendored with their dependencies (out of scope for this snapshot).

### P1-2 — E17 half-fixed; launcher default still won
- **Verdict**: CONFIRMED (`DEFAULTS["save_total_limit"] = 3`).
- **Root cause**: the same field had two independent defaults, and the test only regexed `train.py`.
- **Fix**: `retnet_hf/defaults.py` defines `DEFAULT_SAVE_TOTAL_LIMIT = 4` and
  `DEFAULT_NO_DECAY_1D = True`; `train.py` and `run_task.py` import them; both launcher
  branches pass the merged value explicitly.
- **Verification**: `tests/test_train_config_guards.py::test_save_total_limit_is_one_shared_constant`
  and `::test_run_task_passes_save_total_limit_in_both_branches` (plan and non-plan, values
  4 and 6).
- **Residual risk**: none known for this field; other launcher/train defaults still differ by
  design (documented in docs/01_function_reference.md) and would need the same treatment if they ever must agree.

### P1-3 — E06 wiring untested, `--decay_1d` unreachable, gamma check dead for `use_gla=False`
- **Verdict**: CONFIRMED, all four sub-claims.
- **Fix**: extracted `build_parser()` (pure) and test `--decay_1d → no_decay_1d=False`;
  `run_task` emits exactly one of `--no_decay_1d`/`--decay_1d`; `_preflight` reads gamma from
  `named_parameters()` **and** `named_buffers()`; removed the false “step 100/1000 ratio”
  promise and replaced it with `DecayGuardCallback`, which inspects the real optimizer groups
  at `on_train_begin` and aborts if any 1-D parameter sits in a `weight_decay>0` group.
- **Verification**: `test_decay_1d_flag_parses_to_false`, `test_run_task_emits_both_directions`,
  `test_trainer_receives_parsed_flag`, `test_preflight_checks_gamma_even_when_it_is_a_buffer`,
  plus `tests/test_no_decay_1d.py`.
- **Residual risk**: the decay-group assertion runs only when the optimizer exists at
  `on_train_begin`; if a future HF version builds it later, the callback logs a warning and
  skips (by design, no silent pass — it prints).

### P1-4 — E15 had three mutually exclusive specs
- **Verdict**: CONFIRMED (code off / 00F1 fixed / docs 02 “keep it”).
- **Fix**: chose the code’s policy (no in-training best-model selection) and rewrote
  `docs/02_resume_plan_220cny.md` §2/§5.4: train saves by step, selection is offline over checkpoints with
  `eval_holdout.py`. `docs/00_error_table.md`, `00F1_fix_matrix.md`, `01` aligned; `FIX_STATUS` marks E15 Fixed.
- **Files**: `docs/02_resume_plan_220cny.md`, `docs/00_error_table.md`, `docs/00F1_fix_matrix.md`, `docs/01_function_reference.md`, generator text.
- **Verification**: `test_best_model_selection_is_disabled` still pins the code; docs/02_resume_plan_220cny.md now
  describes the exact offline commands. No code change was needed.
- **Residual risk**: there is no one-command selection script; it is a documented `foreach`
  loop. Noted in docs/02_resume_plan_220cny.md §9 and here.

### P1-5 — E14 guard was path-equality only; test vacuous
- **Verdict**: CONFIRMED (the “alternative spelling” test used the identical absolute path).
- **Root cause**: the guard guarded a property (path equality) different from the failure mode
  (data equality); content-level contamination was invisible.
- **Fix**: new `retnet_hf/provenance.py`: (1) `norm_key = normcase(resolve)` catches relative
  paths, trailing separators and case variants; (2) declared sources from `meta.json`
  (`source_ids`, legacy `sources+text_fields`); (3) row-level 64-bit FNV hashes, val side reads
  `val.ids.npy` (the old code skipped every file containing “val”, so the val set was always
  empty). Content scan is capped (200k rows ≈ 0.8 GB) and prints when truncated.
  The validation set is also registered with `StagePackedDataset.protect`.
- **Verification**: `tests/test_val_disjoint.py` — relpath, trailing separator, case variation;
  shared `source_ids`; two rows copied from val into train; assertion that val hashes come from
  `val.ids.npy`.
- **Residual risk**: content detection beyond 200k rows is sampling; declared-source detection
  requires producer metadata. Whether the current v22 packs overlap is UNSURE (packs absent).

### P1-6 — `eval_holdout.py` lacked both probes
- **Verdict**: CONFIRMED (`--by-position`, `--ctx-ablation` absent).
- **Fix**: implemented both per docs/02_resume_plan_220cny.md §5.3: 8 position buckets with per-bucket loss, and
  `Δ_ctx = mean L(256) − L(2048)` over the last 256 positions; `--ctx` and `--pos-buckets`
  exposed; `ctx`/`seq_len` must be multiples of `chunk_size` (chunkwise kernel constraint) and
  are validated before the run. Also fixed `_token_ce` to chunk the fp32 conversion.
- **Verification**: `tests/test_eval_probes.py` — end-to-end on a tiny model: 8 buckets with
  the expected ranges, Δ_ctx identity and token count, misaligned ctx refused up front.
- **Residual risk**: the short-window probe restarts xPos positions at 0 by definition of the
  documented probe; it measures “context usefulness”, not equivalent inference.

### P1-7 — `reinit_gamma.py` silently truncated sharded checkpoints
- **Verdict**: CONFIRMED by inspection; whether the v21 export is sharded is UNSURE.
- **Fix**: `load_checkpoint_state()` merges shards via `model.safetensors.index.json`, rejects
  duplicate keys, asserts every `weight_map` key was read, refuses multi-file input without an
  index (instead of reading `files[0]`), writes a single file, removes a stale index, and
  asserts the written key set and gamma values.
- **Verification**: `tests/test_reinit_gamma_shards.py` — two shards + index → merged output
  with all keys, both gammas replaced, index not copied; multi-file/no-index raises.
- **Residual risk**: output is always single-file; very large checkpoints will produce one big
  safetensors instead of preserving sharding (fine for this size, noted).

### P1-8 — `grow_500m.py` header contradicted its `grow_norm`
- **Verdict**: CONFIRMED. Implementation wrote `full(n_new, gate)`; the header claimed “source
  prefix copied, new dims zero”.
- **Root cause**: the header described an intended mapping that was never implemented.
- **Fix**: header rewritten to the implemented mapping (second segment **as a whole** set to
  `BLOCK_GATE=1.0` in blocks / `FINAL_GATE=0.0` at final), with the reason the source’s
  learned second-segment gates are *not* copied (v21 block gates are 0 → copying keeps new
  dims dead; a non-zero final gate lets the re-randomised embedding columns leak into logits —
  measured max|Δ|=0.529). Added `_check_norm_layout` before the trainability probe, asserting
  lengths, uniform gate and zero beta. Fixed `TARGET_PARAMS=0` making success return 1.
- **Verification**: `tests/test_growth_trainable.py` — success now `rc == 0`; two-stage growth
  (48→72→96) passes function preservation (2.6e-3 < 1e-2) and asserts the gate layout; an
  out-of-recipe source (block 1.3 / final 0.4) is **refused** with `rc == 2` instead of silently
  producing an incomparable model.
- **Residual risk / correction to the report**: the report said function preservation holds
  “only because final_norm’s gate is 0”. That is incomplete: it also requires the source’s
  block second-segment gates to be 1.0 (the recipe’s invariant). A source trained away from
  that cannot be re-grown function-preservingly while also reviving dead dims; the script now
  fails loudly rather than pretending. This is documented in the header as a precondition.

### P1-9 — seven false technical claims in docs/01_function_reference.md
- **Verdict**: CONFIRMED for all seven.
- **Fix** (prose in `_gen_code_doc.py`, then regenerated):
  1. 9.2% direction corrected (“9.2% slower”, self-contradiction removed).
  2. checkpoint-layer semantics corrected (“disabled at layer index >= threshold”, i.e. layers below threshold
     are checkpointed).
  3. `_sync_resume_state` now described as comparing exactly four fields
     (`train_batch_size/logging_steps/eval_steps/save_steps`).
  4. “bitwise equal” → “equal up to floating-point rounding, not bitwise”, with the measured deltas and the test’s explicit
     non-bitwise assertion.
  5. `gc_stage` now actually protects the validation dir (`protect()`), and the text says how.
  6. `DEFAULTS` claim rewritten: it centralises **launcher** defaults; `train.py` keeps its own
     for direct use; the seven differing fields are listed and explained; only the two fields
     that must agree (`save_total_limit`, `no_decay_1d`) are shared constants.
  7. `gc_stage` “rebuild within two hours” replaced with the actual proof semantics (no time
     bound; `rebuild_cmd`/`source_ids`/legacy fields).
- **Verification**: `verify.py` A/C re-check code blocks and text length; `H` checks the key
  literals; the claims are now consistent with the cited lines.
- **Residual risk**: prose not covered by a machine check can drift again; only the greppable
  invariants are covered by `verify.py` H.

---

## P2 findings

| Report | Verdict | Fix | Verification / residual risk |
|---|---|---|---|
| P2-1 `--eval_batches` dead | CONFIRMED | `cap_eval_rows` caps eval rows; default **0 = unlimited** to keep historical `eval_loss` comparable; `run_task` passes `eval_batches` (default 0) | `test_eval_batches_defaults_to_unlimited_and_is_passed_through`; residual: setting N changes the metric basis, documented |
| P2-2 flat `weight` dropped / hot reload drops keys | CONFIRMED | `_FlatStage` receives `weight`; `Stage.signature()` covers name/dir/steps/mode/gc/min_shards/exclude/weight/require_eos; hot reload passes weight+require_eos | `test_plan_eos.py::test_flat_stage_weight_reaches_wcodes` and `::test_hot_reload_does_not_drop_require_eos`; residual: none known |
| P2-3 `retention_fast` claims/path | CONFIRMED | 5 batched matmuls documented; path → `tests/test_fast_chunkwise.py`; “bitwise” → “fp-rounding equivalent” | doc-only; code unchanged |
| P2-4 citation inside code fence | CONFIRMED | `_add_citations._safe_insert` counts fence state and moves the marker before the fence; docs/02_resume_plan_220cny.md rewritten without the broken fence | `tests/test_doc_tools.py` (3 cases); residual: only this inserter is fixed, other generators use anchors |
| P2-5 docs/04 dropout placement | CONFIRMED | equation now shows `Dropout` inside MSR before `out_proj`, residual add has none; FFN dropout before the add; explicit note | doc-only; code unchanged |
| P2-6 docs/00_error_table.md header arithmetic | CONFIRMED | docs/00_error_table.md fully rewritten; no per-file line total is claimed | doc-only |
| P2-7 docs/03 “fixed chunkwise” | CONFIRMED | text now says chunkwise holds on the launcher path (`run_task`), direct `train.py` defaults to parallel; mode is visible in the log | doc-only |
| P2-8 tests that cannot fail | CONFIRMED | `rc in (0,1)` → `rc == 0` (script no longer returns 1 when `TARGET_PARAMS=0`); E21 asserts the fast path is taken (`torch.stack` poisoned); E22 asserts chunk *structure* at n=32768; E14 uses real alternate spellings; E12 goes through the plan chain | listed tests; residual: `test_eos_present` still tests `_FlatStage` directly, but the chain is covered by `test_plan_eos` |
| P2-9 verify.py blind spots | CONFIRMED | added G (status table ×4), H (15 literal contracts, positive and negative), I (MANIFEST hashes/missing/unlisted); scope statement in docstring + README; did **not** add `plan.py`/`control.py` to the per-function FILES (documented scope instead, as the report allowed) | `verify.py` run; residual: prose claims beyond H remain unverified |
| P2-10 `_INDEX_CACHE` unbounded | CONFIRMED | `OrderedDict` with `maxsize=8`, LRU eviction; still not thread-safe (GIL-atomic get/set/move) | `test_fast_chunkwise` exercises the cache; no dedicated test (minor) |
| P2-11 fused CE extra work | CONFIRMED | `_forward_hidden(need_state=False)` skips `_parallel_final_state`; head fp32 conversion hoisted once per forward and once per backward | fused path exercised indirectly; residual: no dedicated fused-CE unit test in the snapshot |

---

## Where I believe the report is inaccurate or incomplete

1. **P1-8’s causal explanation is incomplete.** The report says preservation holds “only
   because `final_norm`’s gate is 0”. It also depends on the source’s block second-segment
   gates being exactly 1.0. With block gate 1.3 / final 0.4 the two-stage growth changes
   logits by ~0.5. I documented this as a precondition and made `--verify` refuse
   out-of-recipe sources; the header now states both conditions.
2. **P0-2’s proposed framing “fresh vs resume”** does not actually separate the cases: the
   rescue plan is a *fresh* run from a pruned checkpoint (no `--resume`). The operative
   distinction is “expected dead mass” (explicit flag or recorded baseline), not
   resume-vs-fresh. I implemented the latter.
3. **P1-3’s suggestion to implement a “step-100/1000 gamma ratio” assertion** is a weak
   guard: gamma legitimately changes with learning, so a ratio cannot distinguish weight
   decay from optimisation. I replaced it with a structural check on the optimizer groups,
   which is the actual property E06 is about.
4. **P2-1’s “wire it into an eval-batch cap or delete it”** — I wired it, but chose
   default `0 = unlimited` rather than keeping the previously hard-coded 40, because making
   40 suddenly effective would silently shrink the eval set (and change `eval_loss` for
   every historical comparison). The launcher still passes the configured value explicitly.
5. **P0-5’s “derive the table from a single source”** is implemented for docs/01_function_reference.md and 00F1;
   README is still hand-written but `verify.py` G makes divergence impossible to land
   silently. A full README generator is a reasonable follow-up, not a correctness gap.

## UNSURE

- Whether `retnet_500m_v21_export` is sharded (P1-7’s impact) — the checkpoint is not in the
  snapshot; the code now handles both cases and fails loudly on ambiguity.
- Whether the v22 mixtures / `val_pack` contain eos and overlap — packs are not in the
  snapshot. The guards are correct; the data facts need a data-machine run.
- All checkpoint-dependent numbers quoted in docs (67% zeros, gamma medians, live counts).
  They are labelled as historical measurements in docs/02_resume_plan_220cny.md §8, not re-asserted here.
- GPU performance claims (throughput, memory peaks, compile mode) — not reproduced on CPU.

## Verification run (from this directory)

```
python verify.py
  [A] parsed 103 function sections in 01
  [B] 103 functions in code, 103 documented
  [D] 00 has 27 ids, 01 cites 19, 0 dangling
  [E] 00F1 parsed 27 entries, 44 code blocks
  [F] 00F1 covers 27/27 ids
  [G] status tables: fix_status 27, 01 27, README 27, 00F1 27
  [H] literal contracts: 15
  [I] MANIFEST 69 entries, 0 missing, 0 hash mismatches, 0 unlisted; 69 files in tree
  PASS

cd code && python -m pytest tests -q   → 82 passed, 4 skipped
python tests/test_plan_gc.py           → all pass
python tests/test_plan_pipeline.py     → all pass
```

## Still open

1. Data/checkpoint facts listed under UNSURE need a data-machine run with the current code
   (`_preflight` + `eval_holdout.py`).
2. Validation provenance is exact only where `meta.json` declares sources; content comparison
   is capped at 200k rows.
3. Offline model selection is a documented loop, not a script.
4. `verify.py` covers 7 files at function level; `plan.py`, `control.py`, `provenance.py`,
   `defaults.py`, `scripts/`, `tests/` rely on docstrings and tests (scope stated in README).
5. GPU performance numbers were not reproduced; no performance claim in this log is new.

---

# Round 2 — response to `20261024_verification/` (2026-10-24)

Method: for every report item, re-check the stated mechanism against the source, fix the shared
root cause, add a test that goes red when the fix is reverted, then regenerate `docs/01` /
`docs/00F1` from the code and refresh `MANIFEST.sha256`. The report's "PASS" items were not
re-touched except where a shared-root-cause review found the same defect on a sibling path.
Final state in this tree: `verify.py` PASS (108 functions, 27 status rows, 23 literal contracts,
manifest complete); `cd code && python -m pytest tests -q` → **110 passed, 4 skipped**; both
script-style tests pass.

| Report item | What the report claimed | Root cause | Fix | Verification |
|---|---|---|---|---|
| P0-2 (cond.) | `ratio_min = min(previous, ratio)` lets 12 × −1.9 % erode 0.330 → 0.102 while admitting every step | one number served both as "trend" and as the comparison reference, and it was updated by the run it admitted | `ratio_ref` is a separate, monotone non-decreasing reference (`max(previous, ratio, file_ref)`); `ratio_min` kept for display only; `read_live_baseline` prefers `ratio_ref`; `output_dir` baseline trusted only under `--resume` (`live_baseline_dirs`) | `tests/test_preflight_live.py`: 12-run replay (first drop admitted, second refused, ref stays 0.330), revival raises the ref, legacy-file fallback, resume-only rule |
| P0-3 / P2-2 (FAIL) | an already-open stage keeps `weight=1` / `require_eos=False` after the plan changes them | `update_stages` reused cached objects keyed only by `(name, data_dir)` | reuse keyed by `_stage_open_key` (mode/weight/exclude/require_eos); the active stage is reopened immediately; the update is transactional and an invalid edit is rejected by the plan callback | `tests/test_plan_eos.py`: open first, then change weight (wcodes 1→5), exclude (row set), `require_eos` (invalid flip raises, old stage intact), unchanged spec still reuses |
| P0-4 (cond.) | per-parameter `grad.abs().max()` hides zeroed rows/columns | the statistic was "any element alive ⇒ tensor alive" | per-element non-zero counting; dead elements minus each parameter's own zero-weight count = "unexplained"; sparse embedding judged at parameter level | `tests/test_grad_coverage.py`: partial zeroed gradient detected; known zero-weight mass accepted at tol=0; it cannot mask another frozen tensor |
| P0-6 (cond.) | real `pretrain_v2` has no `meta.json`, so the historical `gc:true` stage frees 0 | the guard only looked for `meta.json`; the legacy pipeline writes `manifest.json` | `_legacy_manifest_sources` accepts the `prepare_pretrain_v2` schema; every deleted shard must match a declared source prefix | `tests/test_producer_gc.py` (manifest dir, unregistered shard refused, malformed manifest); manual probe on a copy of 3 real `pretrain_v2` shards freed 0.30 GB and kept `manifest.json` + `*_val.npy` |
| P2-4 (cond.) | `_add_citations.py` points at pre-rename filenames; `add_00/add_02` exit "找不到小节" | both the document paths **and** the section anchors were from the old tree; the script also resolved `docs/` against `<snapshot>/code` | paths resolve to the current 00/02, anchors follow the current headings, `RETNET_DOC_ROOT` override, `_missing` guard | `tests/test_doc_tools.py`: entry points exist, every anchor exists in the real docs, both inserters run on a temp copy |
| P2-5 (FAIL) | docs/04 still drew `Dropout` after `W_O` | hand-written equation was not regenerated (docs/04 is outside the A/E scope) | §1 and §4.6 now both put dropout inside MSR, before `out_proj`; the "older version drew this wrongly" wording removed | `verify.py` A/E covers docs/01/00F1, not 04; grep-checked both equations against `MultiScaleRetention.forward` |
| P2-6 (cond.) | "thirteen P0s" (18 rows), "six rewrites" (7 listed), "6 new test files" (7) | hand-written counts | counts corrected in docs/00 (P0 count removed, P1-9 seven, E23 seven) | `verify.py` does not prove prose; re-read against the tables |
| P2-7 (cond.) | docs/01 L1470 said "Training uses chunkwise" unconditionally | generated from an explanation that ignored the launcher caveat | `expl_en.json` now states: chunkwise on the `run_task.py` path, direct `train.py` defaults to parallel; docs/04 says the same next to the formula | regenerated `docs/01`; `verify.py` A/B |
| P2-11 / F1 (cond.) | fused backward overwrites the target with −1 instead of subtracting one; gradient differs while loss matches | one-line `scatter_` misuse, no test ever set `RETNET_FUSED_CE=1` | `p[rows, target] -= 1.0`; docstring records the failure | `tests/test_fused_ce.py`: element-wise loss + both gradients vs `F.cross_entropy`, multi-chunk case, real model forward/backward with and without the switch (probe: gradient max diff was 4.4e-2, now < 1e-5) |
| F2 | §4.5 cross-chunk exponent missing `C` | doc error | `S_prev[i] = γ^{iC}S0 + Σ (γ^C)^{i-1-j} U_j`, `T = (γ^C)^{i-1-j}`, with the end-of-chunk derivation | matches `retention_fast.py::chunkwise_batched` line by line |
| F4 / F9 | §9 conflated weight counts with functional width; zero count stale | doc error **plus a report error**: the audit's "4,194,304 unused non-zero weights / functional-active ≈161.8 M" is wrong | §9 rewritten as a measured table: total 504,179,896, zero 338,196,736 (67.0786 %), residual 768, q/k 12/16 heads, value 1536/2048; `beta_new` is non-zero for 256 channels in `blocks.18/19.norm1/norm2`, so the input columns 768–1023 in those layers are **used**, not unused; the measured unexplained dead-gradient mass is 24,768 elements (0.0049 %) | re-measured on the real `checkpoints/retnet_500m_v21_export` (not copied from the report): 1,024 non-zero `beta_new`; 163,840 of 262,144 non-zero `blocks.18.q_proj[:,768:1024]` weights have non-zero gradient; a real step-1 guard run gives 325,421,504 dead elements (325,396,736 known zeros + 24,768 unexplained) |
| F5 / F6 / F16 | `use_gla` is not GLA; γ domain unchecked; γ is per-layer | misnomer + missing guard | docs/04 says "learnable global decay, not GLA" and keeps the flag for compatibility; `_preflight` rejects γ∉(0,1] (both `>1` and `<=0`); 440 per-layer gammas documented | `tests/test_preflight_live.py` (γ=1.5 refused, γ=1.0 accepted) |
| F7 | `mode="parallel"` ignored a non-zero state | missing cross term in `_parallel_retention` | added `(q·γ^{t+1})·S_{-1}`; `forward` passes `state` | `tests/test_regressions_extra.py::test_parallel_with_a_past_state_matches_chunkwise` (and the zero-state path is unchanged) |
| F8 / F13 / F10 / F11 / F12 / F15 / F17 | flat `wcodes` not always 1; eos sampling was prefix-only; xPos/normalisation/growth wording; embed_scale consequence; byte-budget version note | doc/implementation drift | docs/04 and docs/03 corrected; `_check_boundaries` samples 8 evenly spaced windows per shard | `tests/test_eos_present.py::test_eos_in_the_tail_of_a_shard_is_found` |
| F14 | odd `key_dim` fails only at first forward | missing constructor guard | `key_dim % 2` check in `MultiScaleRetention.__init__` | `tests/test_regressions_extra.py::test_odd_key_dim_is_rejected_at_construction` |
| P0-1 residual | `ce_chunk_bytes<=0` documented as whole segment, implementation fell back to 64 MB | `or DEFAULT` at the call site + `max(1, …)` in the function | `chunk_bytes<=0` → one segment; call site passes the raw config value | `tests/test_regressions_extra.py`: `chunk_bytes=0` yields one `F.cross_entropy` call, end-to-end through `forward` |
| E23 (overstated) | "every fix has a test" | doc-only fixes cannot have a runtime test | wording narrowed to "every **code** fix"; doc-only fixes are guarded by `verify.py` A/E | docs/00, README, `fix_status.py` note |

## Where this round believes the report is wrong

1. **F4's "4,194,304 unused non-zero weights" and "functional-active ≈161.8 M" are not what the
   checkpoint says.** The audit claims the q/k/v/g/ffn0 input columns 768–1023 in layers 18–19
   "multiply zero activations". They do not: `beta_new` is non-zero for 256 channels in
   `blocks.18/19.norm1` and `norm2` (1,024 entries total), so `Norm1` emits a learned non-zero
   constant on those 256 channels (measured max 0.0287 on a real batch), and those columns are
   used. On the same batch, 163,840 of the 262,144 non-zero weights in
   `blocks.18.msr.q_proj[:,768:1024]` received a non-zero gradient. The rest of F4 (residual 768,
   q/k 12/16 heads, value 1536/2048, the non-zero count) is confirmed. The doc now states the
   measured facts; the "functional-active" estimate is withdrawn rather than replaced with
   another derived number.
2. **F4's count of the dead mass is replaced by a measurement, not an estimate.** A real step-1
   run of the new guard on v21 gives 325,421,504 zero-gradient elements: 325,396,736 known
   zero-weight mass plus **24,768** unexplained non-zero dead elements (0.0049 %), all of them
   per-head `msr.gamma` and `group_norm.weight` channels of value heads outside the live width
   (10 dead heads in layers 0–17, 6 in 18–19). That is a better number than any subtraction of
   counts, and it is the first time the guard sees this class at all.
3. **P0-4's probe number ("0.14 %, only gamma_new/beta_new") does not transfer to the real
   checkpoint.** The mechanism it identified (per-parameter statistics hide partial dead mass)
   is exactly right and is what this round fixes; but on v21 the newly visible non-zero dead mass
   is the gamma/GroupNorm entries above, not `gamma_new`/`beta_new` (those are also dead, but
   they are zero weights, so they belong to E08's known mass).

## Round-2 residual risk / what was not changed

1. The **main repository** (`E:\Workspaces\RetNet\retnet_hf`, `docs/04_模型数学与损失.md`) is a
   different, older revision. This round fixes the audited submission tree only; porting the
   changes back to the main repo is a separate merge (the submission README says the repo is the
   authoritative source, but the audited artifact is this snapshot).
2. **GradCoverage element accounting**: the "known dead" allowance is subtracted **per parameter
   by count**, not by element-wise intersection. A deliberately constructed tensor whose dead
   half is disjoint from its zero-weight half would still be under-reported. On the real v21
   checkpoint an exact element-wise mask probe (alive-mask union + `(p != 0)`) gave **the same
   24,768** as the count method, so nothing is masked there; the residual is the contrived case.
   An exact version in the callback needs a per-element liveness mask (≈0.5 GB for this model)
   and was rejected for the 8 GiB target.
3. **Fused CE** is now gradient-correct in fp32 tests; the bf16/autocast path was not re-benchmarked.
4. `retention_fast`/fused-CE **performance** claims remain historical; no GPU benchmark was run.
5. The documentation outside `docs/01`/`docs/00F1` is still hand-written; only the counts and the
   specific equations listed above are machine-adjacent. `verify.py` H is 23 literals, not prose.

## Round-2 verification log (from this directory)

```
python verify.py
  [A] parsed 108 function sections in 01
  [B] 108 functions in code, 108 documented
  [D] 00 has 27 ids, 01 cites 19, 0 dangling
  [E] 00F1 parsed 27 entries, 44 code blocks
  [F] 00F1 covers 27/27 ids
  [G] status tables: fix_status 27, 01 27, README 27, 00F1 27
  [H] literal contracts: 23
  [I] MANIFEST 70 entries, 0 missing, 0 hash mismatches, 0 unlisted; 70 files in tree
  PASS

cd code && python -m pytest tests -q   → 110 passed, 4 skipped
python tests/test_plan_gc.py           → all pass
python tests/test_plan_pipeline.py     → all pass
```

---

# Round 3 — response to `20261024_verification/ROUND2_AUDIT_REPORT.md`

**Baseline:** `454f39c48b622b672e54e8cca163bf8a911a12c3`, branch `fix/20261024-verification-round2`.
**Report verdict:** HOLD — 2 FAIL (P0-6, P2-4) and 2 CONDITIONAL (F13, E23/P2-10).
**Scope of this round:** fix those four items at the root, plus the three minor observations. The
15 PASS rows were not re-audited; their round-2 evidence still stands. The only runtime files
touched are `code/retnet_hf/data.py` (GC) and `code/scripts/_add_citations.py` (doc tool); both are
covered by the regression suite.

## R1 — P0-6: attributable partial GC (blocking) — FIXED

- **Report reference:** §3.4 / R1. The report says `gc_stage` treats any unregistered shard as a
  failure of the whole directory, so the real `pretrain_v2` frees 0 because `poetry_zh.npy` has no
  manifest source.
- **Confirmed, exactly.** Read-only probe on `data_cache/pretrain_v2`: 62 `.npy`, 56 non-val, 46
  shards for the plan's `exclude=["skypile_"]`; 45 are attributable to the six manifest sources,
  one (`poetry_zh.npy`, 60,836,700 bytes) is not; `_proves_rebuildable(manifest, files()) → False`.
  The attributable bytes are **4,553,662,268 = 4.55 GB**, i.e. the plan's `gc:true` promise.
- **Root cause:** the legacy manifest proves *sources*, not the directory, but `gc_stage` fed the
  whole file list into the strict all-shards predicate. One stray file therefore disabled the only
  useful deletion mode. The strict predicate is still the right contract; the mistake was using it
  as the deletion decision instead of as a proof check.
- **Fix:** added `_manifest_shard_partition(manifest, shard_names)` (returns
  `(attributable, unattributable)` or `None` for a malformed manifest). `gc_stage` now: accepts
  `meta.json` as a directory-level proof (delete the registered set, as before); for
  `manifest.json`, deletes only the attributable shards, prints the kept names and why, and refuses
  when not a single shard is attributable. `_proves_rebuildable` keeps its strict all-shards
  semantics and now delegates the prefix matching to the new helper, so the two cannot drift.
- **Files:** `code/retnet_hf/data.py`; tests `code/tests/test_producer_gc.py`;
  generated docs `docs/01_function_reference.md`, `docs/00F1_fix_matrix.md`;
  `docs/00_error_table.md`; `code/scripts/_gen_code_doc.py`, `_gen_fix_doc.py`,
  `doc_i18n/expl_en.json`, `doc_i18n/fix_en.json`, `fix_status.py`.
- **Verification:**
  - Stub with the real names (`chinese_fineweb_edu_v2_00000.npy`, `skypile_00000.npy`,
    `poetry_zh.npy`, `*_val.npy`) and the real 6-source manifest: `freed > 0`; the two registered
    shards are gone; `poetry_zh.npy`, the val shard and `manifest.json` remain.
  - Same directory with only unregistered shards: `gc_stage(0) == 0`, files remain.
  - **Full real layout, twice:** (a) 62 hardlinks on the same volume (originals asserted
    untouched) and (b) a true full 5.25 GB copy of `data_cache/pretrain_v2`. Both runs:
    `freed = 4.55 GB`, deleted 45/46 stage files, kept `poetry_zh.npy`, all 10 `skypile_*`
    (excluded from the stage), all 6 `*_val.npy`, and `manifest.json`.
  - `_proves_rebuildable` is still `False` for a list containing `poetry_zh.npy`; the new tests
    assert this so a future “fix” cannot relax the strict predicate.
  - `tests/test_producer_gc.py`: 11 passed (was 8; the old all-or-nothing test was replaced, so +3 net),
    including a production-shaped test that fails with `freed == 0` on the old code.
- **Residual risk:** attribution is a filename-prefix test, so a file literally named
  `<source>_something.npy` is treated as attributable even if it was not produced by that source —
  the proof is only as strong as the manifest. Shards of a source whose name does not carry the
  prefix are kept (safe, but that source's disk is not reclaimed). A `meta.json` proof remains
  directory-scoped: a stray file inside a `build_flat_corpus` output directory is still deleted
  with the registered set, because that producer writes directory-level provenance, not a shard
  manifest.

## R2 — P2-4: citation entry points (blocking) — FIXED

- **Report reference:** §3.5 / R2. `_safe_insert` returns the fence line start, the callers insert
  `"\n\n" + line` with no trailing newline, so `docs/02` becomes 11 fences and
  `（参 [03]）```python`.
- **Confirmed, and the reported diagnosis is incomplete.** The glue is real (pre-fix probe: 12 → 11
  fence lines, glued line present). But the insertion point only became a fence start because
  `add_02`'s inline section-end regex `^#{1,2} ` matched **`# S1 gamma ...` inside the fenced
  Python block** at `docs/02` L264. §6 was therefore considered to end at the fence opening line,
  not at its true end (the S8 table / `## 7.`). Fixing only the newline would satisfy the report's
  acceptance predicate while leaving the citation before the code block and the section-end bug
  live for any future document with `#` comments in a fence.
- **Second sibling defect found in the same tool:** both callers guarded the reference table with
  `if "## 参考文献" not in text`, while `_refs.refs_md()` writes `## References`. Every invocation
  appended another reference table; the module's “repeated execution is idempotent” claim was
  false. (`docs/02` already had `## References`.)
- **Fix:** (1) `_section_end` is now a single line-scanning, fence-aware function shared by both
  callers (`level` + optional `---` separator), and raises if an anchor itself is inside a fence;
  (2) `_insert_citation` adds the trailing newline only when the insertion point is not already a
  line start; (3) `_safe_insert` takes the section start (`floor`) and scans only that section, so
  an earlier unclosed fence cannot move a later section's citation; (4) `_needs_references` accepts
  both `## References` and `## 参考文献`.
- **Files:** `code/scripts/_add_citations.py`; tests `code/tests/test_doc_tools.py`.
- **Verification:** 12 doc-tool tests pass. The acceptance test copies the shipped `docs/02`, runs
  `add_02()` twice, and asserts: 12 fence lines before and after; no line matching
  `（参 .*``` `; no citation at odd fence parity; exactly 6 citations; the §6 citation is after the
  `| S8 plan |` row (i.e. after the whole section, not before its code block); and the second run is
  byte-identical. A separate test injects `# ...` / `## ...` inside a fence and asserts the
  citation lands after the post-fence tail, not at the fence. Pre-fix probe evidence:
  11 fences + glued line.
- **Residual risk:** fence recognition is line-prefix based, so a line beginning with ``` inside a
  fence (e.g. a nested four-backtick example) would toggle the state; that is the same limitation
  as before and is not reachable in the shipped docs. A document whose anchor head appears inside a
  fenced block now fails loudly with `SystemExit` instead of silently corrupting the block.

## R3 — F13: make the tail-eos test real — FIXED

- **Report reference:** §3.14 / R3. The one-shard 45,000-token fixture made the old prefix scan
  read the whole shard, so the test passed under the unfixed code.
- **Fix:** two shards of 1.5 M tokens each (both > `2,000,000 / 2`), eos only at the last token of
  the first shard. The test also asserts `per_shard > 2_000_000 // 2` so the reason it is
  revert-red is written into the test.
- **Verification:** direct simulation of the old `_check_boundaries` (`arr[:take]`, take =
  `sample // n_shards`) on this fixture raises `ValueError: old prefix scan saw 2,000,000 tokens
  and no eos`; the current implementation opens it (`rows = 333,332`). `test_eos_present.py`:
  5 passed.
- **Residual risk:** the test reads 2 × 1.5 M tokens (≈2 s), and samples the same 2 M-token budget
  as production; it does not exercise `refresh()` interplay with boundary checks.

## R4 — E23 claim / P2-10 `_INDEX_CACHE` — FIXED

- **Report reference:** §3.17 / R4. P2-10 had no revert-red test; E23's universal “every code fix”
  claim relied on it.
- **Fix:** added `test_index_cache_is_bounded_and_evicts_the_least_recently_used` to
  `code/tests/test_regressions_extra.py` (touches `_INDEX_CACHE_MAX + 1` distinct keys, asserts the
  length returns to MAX, the LRU key is evicted and a just-reused key survives; restores the global
  cache). Updated the E23 prose in `docs/00`, `docs/00F1` (generator + `fix_en.json`), README and
  `fix_status.py` to name the F13 and P2-10 cases.
- **Verification:** current implementation passes. A scratch copy with the eviction loop removed
  (unbounded dict) fails at `len == _INDEX_CACHE_MAX`; a FIFO variant (no `move_to_end`) fails the
  “recently used key survives” assertion. Both were executed, not reasoned about.
- **Residual risk:** the cache bound (8) is a heuristic, unchanged in this round; the test mutates a
  module-global and restores it, so it is order-independent but not parallel-safe (the suite is not
  parallel).

## Minor observations from the report

1. `FIX_LOG` L52 now says `live_params.json` is written after `trainer.train()` returns (an
   interrupted run records no baseline), matching `docs/01`; the code was not changed.
2. `docs/01`'s `dead_stats` explanation now states the within-parameter count-subtraction
   limitation (count, not element-wise intersection; the v21 mask probe agrees, a contrived tensor
   can still under-report; an exact mask is ≈0.5 GB and was rejected).
3. `README.md`'s test block names the interpreter and the measured count; `docs/00` P1-1 does the
   same. The bare `python` here is 3.13.6 without torch and fails collection, as the report says.

## What the report got wrong or did not see

- **P2-4 was under-diagnosed.** The newline glue is real, but the trigger is the fence-unaware
  section-end regex. The report's acceptance predicate would pass with a newline-only patch, which
  would leave the citation in the wrong place and the section-end bug reachable with any `#`
  comment inside a fence. Fixed at the section-boundary layer instead.
- **The reference-table guard was a separate idempotency defect** in the same tool, not mentioned
  in the report. It is fixed and tested.
- Nothing else in the report was found to misread the code. The 15 PASS rows and the report's
  unverifiable list (GPU numbers, absent data packs, full-step gradient rows) were not re-run here;
  they remain exactly as the report left them, which is why they are not claimed as re-verified in
  this log.

## Round-3 verification log (from this directory)

```
python verify.py
  [A] parsed 109 function sections in 01
  [B] 109 functions in code, 109 documented
  [D] 00 has 27 ids, 01 cites 19, 0 dangling
  [E] 00F1 parsed 27 entries, 45 code blocks
  [F] 00F1 covers 27/27 ids
  [G] status tables: fix_status 27, 01 27, README 27, 00F1 27
  [H] literal contracts: 23
  [I] MANIFEST 70 entries, 0 missing, 0 hash mismatches, 0 unlisted; 70 files in tree
  PASS

cd code
C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q  → 120 passed, 4 skipped
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_gc.py        → all pass
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_pipeline.py  → all pass
```

Revert-red evidence for the four items (executed against reverted implementations, not inferred):

| Item | Reverted behaviour | Observed result |
|---|---|---|
| R1 | strict all-shards predicate used as the delete decision | `gc_stage(0) == 0` on the real 45+1 layout (old `test_producer_gc` case) |
| R2 | old section-end regex + newline-less concatenation | `docs/02`: 12 → 11 fences, line `（参 [03]）```python` |
| R3 | prefix-only `_check_boundaries` | new 2 × 1.5 M fixture raises `ValueError` |
| R4 | unbounded dict / FIFO cache | length becomes MAX+1 / recently used key is dropped |

## Commit chain

- pre-fix: `454f39c48b622b672e54e8cca163bf8a911a12c3`
- post-fix: `31dc3221652604505d95155bba78a5833e5f68a7`

---

# Round 4 — hand-written document consistency (`DOC_CODE_CONSISTENCY_REPORT.md`)

**Baseline:** `31dc3221652604505d95155bba78a5833e5f68a7`, the revision the report verified.
**Report verdict:** HOLD only on the hand-written documents; `docs/01`, `docs/00F1`, `docs/00` and
the code are PASS. This round fixes all nine findings (F-01…F-09), both document conditions
(`docs/03`, `docs/04`), and the requested language pass. No model / training / plan-scheduling
runtime behavior changed; the only runtime-file edits are English docstrings/comments, and the new
files are the v22 task/plan JSONs the document already described.

## F-01 — docs/02 test count (P2) — FIXED

- **Claim:** docs/02 advertises 110 passed / 4 skipped; the tree measures 120 / 4.
- **Fix:** both occurrences (§0 "what changed", Appendix A step 3) now say 120 passed / 4 skipped.
- **Files:** `docs/02_resume_plan_220cny.md`.
- **Verification:** the count is the measured `pytest tests -q` result; `probe_doc_refs.py` reports
  `claims={(120, 4): [...]}` for the four documents that state a count.

## F-02 — README "five gates" (P3) — FIXED

- **Claim:** the contents map says docs/02 has five gates; docs/02 §5.2 defines G1a/G1b/G1c/G2.
- **Fix:** "five gates" → "four gates". No fifth gate exists and none was invented.
- **Files:** `README.md`.

## F-03 — docs/02 dead-parameter number (P2) — FIXED

- **Claim:** docs/02 still says 338,120,704 (67.06 %) while the measured table says
  338,196,736 (67.0786 %).
- **Fix:** §0 and §8 now use the measured 338,196,736 (67.0786 %), with the basis pointing at the
  measured tables in `docs/03` §9 / `docs/04` §9.
- **Extra, same claim:** the generated `docs/00F1` E01 evidence still carried 338,120,704 / 67.06 %.
  I fixed `_gen_fix_doc.py` and `doc_i18n/fix_en.json` and regenerated the file. The round-3b
  report did not list this occurrence, but it is the same stale baseline.
- **Files:** `docs/02_resume_plan_220cny.md`, `code/scripts/_gen_fix_doc.py`,
  `code/scripts/doc_i18n/fix_en.json`, `docs/00F1_fix_matrix.md`.
- **Verification:** `docs/00F1` now contains only 338,196,736 / 67.0786 %; the numbers are the
  independently measured totals in the report's §1 table.

## F-04 — xPos frequency formula (P1, docs/03 + docs/04) — FIXED

- **Claim:** the documents state `10000^{-i/(K/2)}`; the code uses
  `inv_freq = 1/(10000 ** linspace(0,1,K//2))`, i.e. `i/(K/2-1)`.
- **Decision:** fix the documents, not the code. The checkpoint was trained with the `linspace`
  form; changing `inv_freq` would change the model function and require re-checking the checkpoint
  and both equivalence tests. The report allows either direction.
- **Fix:** `docs/03` §5 and `docs/04` §4.2 now give
  `theta_{t,i} = t * 10000^{-i/(K/2-1)}`, quote the implemented `linspace` line, state that the
  exponent is not `i/(K/2)`, and note the `K=2` single-step edge (`linspace(0,1,1) -> 0`, frequency
  `1`).
- **Files:** `docs/03_architecture_changes.md`, `docs/04_math_and_loss.md`.
- **Verification:** the quoted expression is the literal assignment at
  `modeling_retnet.py` L132–L133; for `K=64` the last frequency is `1e-4`, matching
  `docs/03`/`docs/04`. No code was changed, so the checkpoint behavior is untouched.

## F-05 — missing v22 configs and mixed `tasks/` paths (P1) — FIXED

- **Claim:** the documented `--dry` command fails with `FileNotFoundError` for
  `configs/tasks/v22_a1.json`; the task JSON points at `tasks/plan_v22_rescue.json`, which also
  does not exist; the document mixes `configs/tasks/…` with `tasks/…`.
- **Fix:** shipped the whole run set under `configs/tasks/`:
  `v22_a1.json`, `v22_a2.json`, `v22_b.json`, `v22_p6.json` and
  `plan_v22_a1.json`, `plan_v22_a2.json`, `plan_v22_b.json`, `plan_v22_p6.json`.
  Each task's `plan` field is `../configs/tasks/plan_v22_*.json`, because `run_task.py` resolves
  that path from the process working directory; docs/02 now states that every command runs from
  `code/`. All `tasks/…` references in docs/02 §8/Appendix and docs/03 §4 were unified to
  `configs/tasks/…`.
- **Files:** `configs/tasks/{v22_a1,v22_a2,v22_b,v22_p6}.json`,
  `configs/tasks/plan_v22_{a1,a2,b,p6}.json`, `docs/02_resume_plan_220cny.md`,
  `docs/03_architecture_changes.md`, `README.md`.
- **Verification (executed):**
  `cd code && python run_task.py --config ..\configs\tasks\v22_a1.json --dry` succeeds and prints
  `--allow_dead_params`, `--save_total_limit 4`, `--eval_batch_mult 2`, no `--decay_1d`, and no
  `--optim`. `probe_v22_runset.py` loads all four configs and parses all four plans. The missing
  files and the mixed path are gone.

## F-06 — plan stage arithmetic (P2) — FIXED

- **Claim:** the single plan file totals 57,983 steps (B only), while the staged table totals
  70,953; A1+A2+B1 = 41,962 exceeds `rescue_m1` 30,518; the document does not say where A1/A2/P6
  get their stages.
- **Fix:** docs/02 §4 now has a **run-set table**: A1 7,629 + A2 3,815 + B 57,983
  (B1 30,518 + B2 19,836 + B3 7,629) + P6 1,526 = **70,953**. It states that B is the only
  multi-stage plan, that A1/A2/P6 are separate one-stage runs with their own LR schedules, and that
  "global step 41,962" is the cumulative budget step, not a single Trainer `global_step`. The
  shipped plan files implement exactly those stage sets; the B plan body in the document is
  `plan_version: 3` and totals 57,983.
- **Extra, same arithmetic:** the B stage rows' LR cells claimed per-stage restarts
  (3e-5→cosine, →1.2e-5, 1.2e-5→2e-6), but the shipped B plan is one cosine. The table now shows
  the actual `Plan.lr_at` boundary values (3e-5→1.49e-5, 1.49e-5→3.17e-6, 3.17e-6→2e-6) with a note
  that this is one global schedule, not three restarts. The checkpoint/training intent is
  unchanged; only the document stopped claiming restarts that the plan does not perform.
- **Files:** `docs/02_resume_plan_220cny.md`, `configs/tasks/plan_v22_b.json` (and the three
  one-stage plans).
- **Verification:** `probe_v22_runset.py` → `run-set total: 70953`; each plan parses through
  `parse_plan`; B stages are `[30518, 19836, 7629]`; A1/A2/P6 are `[7629]`, `[3815]`, `[1526]`.

## F-07 — Δ_ctx short-window renumbering (P2) — FIXED

- **Claim:** the probe renumbers the short window from position 0, while §5.3 does not say so; the
  code comment cites §5.3 as the definition.
- **Fix:** §5.3 now states that `_token_ce(model, x[:, -ctx:], ...)` uses offset 0, so `L(256)`
  measures the last 256 tokens as if they were the start of a sequence; `Δ_ctx` isolates the effect
  of the preceding 1,792 tokens on the same targets, not an absolute-position comparison.
- **Files:** `docs/02_resume_plan_220cny.md`.
- **Verification:** matches `eval_holdout.py` L159–L167 (`x[:, -c:]`, offset 0); the code comment
  that cites §5.3 is now true.

## F-08 — 8-bit AdamW claim (P3) — FIXED

- **Claim:** docs/04 §10 says the optimizer is 8-bit AdamW; that is a task-JSON setting, not the
  code default.
- **Fix:** §10 now says the shipped v21 config (`configs/tasks/v21_resume.json`) sets
  `optim: adamw_bnb_8bit`; the code default is HF `adamw_torch` (`run_task.DEFAULTS["optim"] = None`,
  and `--optim` is forwarded only when the task JSON sets it); the v22 task configs omit `optim`,
  so they use `adamw_torch`.
- **Files:** `docs/04_math_and_loss.md`; the shipped v22 configs also omit `optim`, so the
  statement is checkable.
- **Verification:** `build_cmd_full` for `v22_a1.json` contains no `--optim`; the v21 config
  contains `"optim": "adamw_bnb_8bit"`.

## F-09 — plan_version (P4) — FIXED

- **Claim:** the document's plan uses `"plan_version": 1`, while `plan.py`'s schema example uses 3;
  the field is stored but not validated.
- **Fix:** the documented plan (and all four shipped plans) now use `plan_version: 3`.
- **Files:** `docs/02_resume_plan_220cny.md`, `configs/tasks/plan_v22_*.json`.
- **Verification:** `parse_plan` accepts them; the field is `Plan.plan_version == 3`.

## Document conditions — FIXED

- **docs/03 historical numbers.** The 100M/143M/272M generation rows and the 10.23B/9.81B token
  counts are now explicitly marked as **first-draft records** that cannot be re-derived from this
  snapshot; the 0.5B row, parameter counts and the 59 tokens/non-zero-parameter ratio are the
  re-measured values (§9). This is the "mark them or cite the logs" condition; the logs are not in
  the snapshot, so they are marked.
- **docs/04 xPos + optimizer.** Covered by F-04 and F-08 above.

## Language pass — round-3 content now English

Translated every round-3-added or round-3-rewritten docstring/comment in:

- `code/retnet_hf/data.py` (`_manifest_shard_partition`, `_proves_rebuildable`, `gc_stage`);
- `code/scripts/_add_citations.py` (`_REF_HEADINGS`, `_needs_references`, `_inside_fence`,
  `_safe_insert`, `_insert_citation`, `_section_end`);
- `code/tests/test_doc_tools.py` (whole file), `test_producer_gc.py` (round-3 additions),
  `test_eos_present.py` (F13 case), `test_regressions_extra.py` (P2-10 case).

The round-3-modified generator prose was translated as well: `_gen_code_doc.py`'s `gc_stage`,
`_proves_rebuildable`, `_manifest_shard_partition` and `dead_stats` EXPL entries, and
`_gen_fix_doc.py`'s E13/E23 entry + evidence. Regenerating after those edits produced
byte-identical `docs/01` / `docs/00F1`, proving the English `doc_i18n/*.json` overrides are what
ship.

The runtime log/error strings added in round 3 remain Chinese to match the file's existing
operator-facing logs; they are strings, not comments. The shipped round-3 documents
(`FIX_LOG` Round 3, `docs/00` E13/E23, README) were already English, and the regenerated
`docs/01`/`docs/00F1` excerpts for these functions are now English too.

## Extra findings fixed while checking the report

- `docs/00F1` E01 evidence still carried the superseded 338,120,704 / 67.06 % (F-03's number, not
  listed by the round-3b report). Fixed at the generator and regenerated.
- `docs/02` §2 E13 still described the pre-round-3 all-or-nothing manifest rule. It now describes
  attributable-only deletion and the kept `poetry_zh.npy`.
- `README` described `configs/tasks/` as "previous round, comparison only"; it now names the
  executable v22 run set.
- `FIX_LOG` Round 3 said `test_producer_gc.py` went "7 → 11"; the pre-fix file had 8 test functions
  (one replaced), so the net is +3 (8 → 11). The round-3 verification report flagged this count.
- The `v22_a1/a2/b/p6.json` shorthand in README looked like an unresolved path to
  `probe_doc_refs.py`; it is now written as explicit filenames.

## Round-4 verification log (from this directory)

```
python verify.py
  [A] parsed 109 function sections in 01
  [B] 109 functions in code, 109 documented
  [D] 00 has 27 ids, 01 cites 19, 0 dangling
  [E] 00F1 parsed 27 entries, 45 code blocks
  [F] 00F1 covers 27/27 ids
  [G] status tables: fix_status 27, 01 27, README 27, 00F1 27
  [H] literal contracts: 23
  [I] MANIFEST 78 entries, 0 missing, 0 hash mismatches, 0 unlisted; 78 files in tree
  PASS

cd code
C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q  → 120 passed, 4 skipped
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_gc.py        → all pass
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_pipeline.py  → all pass
C:\tools\miniconda3\envs\AI\python.exe run_task.py --config ..\configs\tasks\v22_a1.json --dry
  → prints --allow_dead_params, --save_total_limit 4, --eval_batch_mult 2; no --decay_1d, no --optim
C:\tools\miniconda3\envs\AI\python.exe ..\..\20261024_verification\probe_v22_runset.py
  → all four plans parse; B = [30518, 19836, 7629]; run-set total = 70953
C:\tools\miniconda3\envs\AI\python.exe 20261024_verification\probe_doc_refs.py
  → flags: only the known --sweep false positive
  → paths: only the three report-acknowledged runtime/future paths
  → tests: only the measured (120, 4) claim
  → docs: none missing
```

## Round-4 residual risk / what remains open

1. **`run_task.py` resolves `plan` from the process cwd**, not from the task file's directory. The
   shipped configs therefore use `../configs/tasks/…` and the docs require `code/` as cwd. A
   config-dir-relative resolver would be a small code improvement, but this round was scoped to
   documents (the report explicitly says "none of these changes the code or the tests").
2. **B is one global cosine.** The table's B boundary LRs now match `Plan.lr_at`; the original
   per-stage LR restarts are not implemented. If that trajectory is required, split B into three
   runs; the shipped plan does not.
3. **Historical data facts** in docs/03 (100M/143M/272M generations, 10.23B/9.81B tokens) remain
   first-draft and are now marked as such; the snapshot does not contain the logs or the data to
   re-derive them.
4. **Operational paths** in docs/02 (`data_cache/rescue_m*`, `checkpoints/…`, `val_pack`) are not
   in the snapshot; the checkable part here is the schema and the `--dry` command, not a real run.
5. **Runtime strings** added in round 3 (GC refusal/keep messages, the anchor-inside-fence error)
   remain Chinese, consistent with the existing operator logs; all comments/docstrings/tests added
   in round 3 are English.

## Commit chain

- pre-fix: `31dc3221652604505d95155bba78a5833e5f68a7`
- post-fix: `86c442b9ac7883ec5fcea9092fa97368160421c7`

---

# Round 5 — one working directory for the run set (`DOC_CODE_CONSISTENCY_RECHECK.md`)

**Baseline:** `86c442b9ac7883ec5fcea9092fa97368160421c7`. The recheck found one P1 documentation
defect (F-10) and three P4 nits; no code or test defect.

## F-10 — every path resolves from `code/` (P1) — FIXED

- **Claim in the document:** commands “can be copied and run directly from `code/`”.
- **What the code does:** `run_task.py` forwards `model_dir`/`output_dir` unchanged; `train.py`
  resolves them from the process cwd; `plan.py` resolves plan `data_dir`/`val_dir` against
  `ROOT = code/`; `eval_holdout.py` passes `--model` raw and rebases `--val-glob`/`--out` against
  `ROOT = code/`. The old run set mixed `../configs/tasks/...` (cwd-relative) with
  `checkpoints/...`, `data_cache/...`, `logs/...` (written as if root-relative), so from `code/`
  the model/data paths resolved under `code/` and the commands failed.
- **Decision:** keep `code/` as the single working directory and prefix every repository-root path
  with `../`. This matches the code's `ROOT = code/` rebasing; choosing the repository root instead
  would break `run_task.py`'s `train_script = retnet_hf/train.py` and still need `../` for the
  plan-resolved data paths.
- **Fix:**
  - shipped v22 task configs: `model_dir`/`output_dir` → `../checkpoints/...`;
  - shipped v22 plans: `data_dir`/`val_dir` → `../data_cache/...`;
  - docs/02: every command uses `../checkpoints`, `../data_cache`, `../logs`; the redundant
    `cd code` lines inside §2/§5.3/§5.4 are gone; the working-directory convention is stated once
    at the top, together with the fact that the snapshot contains no `checkpoints/`/`data_cache/`/
    `logs/` and those directories live in the deployment root.
- **Files:** `configs/tasks/{v22_a1,v22_a2,v22_b,v22_p6}.json`,
  `configs/tasks/plan_v22_{a1,a2,b,p6}.json`,
  `docs/02_resume_plan_220cny.md`, `README.md`.
- **Verification (executed in a deployment-shaped root):** copied `code/` (real directory, so
  `Path(__file__).resolve()` stays inside the root), copied `configs/`, junctioned the real
  `checkpoints/` and `data_cache/pretrain_v2`, created `data_cache/{rescue_m1,rescue_m2,rescue_m3,val_pack,chat_pack_v13}`
  and `logs/`. From `code/`:
  - all four `run_task.py --dry` runs exit 0 and print `../checkpoints/...`, `../configs/tasks/...`;
  - path sweep: A1's input checkpoint exists; A2/B/P6 inputs are chained outputs with an existing
    `../checkpoints/` parent; every output parent, plan file, plan `data_dir`, `val_dir`, eval
    `--val-glob` target and `--out` parent exists; the P1 baseline model/val paths exist.
  - `probe_f10_paths.py` → `F-10 DEPLOYMENT-LAYOUT CHECK PASS`;
    `probe_f10_docs.py` → `F-10 / P4 DOC+CONFIG CHECKS PASS`.

## P4-1 — B boundary LR precision — FIXED

`Plan.lr_at(50,354)` on the shipped B plan is `3.185105…e-6`. docs/02's table now says `3.19e-6`
and the note says `3.1851e-6`; `3.17e-6` is gone. The first boundary is `1.489727…e-5`, rounded in
the table to `1.49e-5` and stated exactly in the note as `1.4897e-5`.

## P4-2 — docs/03 K=2 edge — FIXED

docs/03 §5 now states that `key_dim=2` gives a single `linspace` step (`0`), so the frequency is
`1`, and the `i/(key_dim/2-1)` form applies for `key_dim>2`. docs/04 already had the same note.

## P4-3 — historical v21 config plan path — FIXED + SCOPED

`configs/tasks/v21_resume.json` now points at `../configs/tasks/plan_ddp2.json`, and its comment
uses the same path. Its model/data paths and `plan_ddp2.json` remain the historical v21 layout;
docs/02 and README state that the v21/plan_ddp2 pair is **comparison only** and not part of the
executable run set (only the v22_* pairs are wired to the `../` convention).

## Hardware and cost (current) — DOCUMENTED

README and docs/02 §4 now carry the current hardware/cost table: 2× RTX Pro6000 ¥13.97/h (used by
the plan), 1× RTX Pro6000 ¥6.98/h, 1× RTX 3090 ¥1.48/h, local RTX 3070/RTX 4090 Laptop free, and
the ¥0.10/h no-GPU startup option. docs/02's unit price is explicitly tied to 2× RTX Pro6000.

## Round-5 verification log

```
python verify.py
  [A] 109   [B] 109/109   [D] 27/19/0   [E] 27/45   [F] 27/27
  [G] 4 tables agree      [H] 23        [I] 78/78 files
  PASS

cd code
AI-python -m pytest tests -q               → 120 passed, 4 skipped
AI-python tests/test_plan_gc.py            → all pass
AI-python tests/test_plan_pipeline.py      → all pass
deployment-root --dry runs (a1/a2/b/p6)    → all rc=0; model/plan/out paths resolve
probe_f10_paths.py                         → F-10 DEPLOYMENT-LAYOUT CHECK PASS
probe_f10_docs.py                          → F-10 / P4 DOC+CONFIG CHECKS PASS
probe_doc_consistency_r4.py                → ALL ROUND-4 DOC CHECKS PASS
probe_doc_refs.py                          → only the known false positives
```

## Round-5 residual risk / open

1. **The snapshot itself has no `checkpoints/`, `data_cache/` or `logs/`.** F-10 was verified in a
   deployment-shaped root using the real checkpoint/data through junctions; it was not a real
   training run.
2. **The historical v21/plan_ddp2 pair is comparison-only.** Its plan field resolves, but its
   model/data paths are not rewired to the current convention; this is stated in docs/02 and README.
3. **`run_task.py` still resolves `plan` from the process cwd**, not from the config file's
   directory. The `../configs/tasks/...` fields and the single-cwd rule are correct for the shipped
   run set; a config-dir-relative resolver remains a possible future code improvement.
4. **Hardware prices are current facts**, not historical measurements; the plan's ¥187 arithmetic
   uses the ¥13.97/h rate for 2× RTX Pro6000.
5. No runtime behavior, model code or test assertion changed in this round.

## Commit chain

- pre-fix: `86c442b9ac7883ec5fcea9092fa97368160421c7`
- post-fix: this commit (see `git log -1` on `fix/20261024-verification-round2`).



