# Round-2 audit / verification report — `20261024_Submit_pre-audit`

**Audit date:** 2026-10-24 (Asia/Shanghai)
**Audited tree:** `E:\Workspaces\RetNet\20261024_Submit_pre-audit`
**Revision:** `454f39c48b622b672e54e8cca163bf8a911a12c3` — branch `fix/20261024-verification-round2`
**Baseline answered:** `20261024_verification/VERIFICATION_REPORT.md` (round-1 gate) and
`20261024_verification/MATH_AND_THEORETICAL_CONSISTENCY_AUDIT.md`; the fixer's reply is the
"Round 2" section of `20261024_Submit_pre-audit/FIX_LOG.md` (starts at L341).
**Method:** for every claimed fix, reconstruct the claim → read the runtime mechanism at its
boundaries → reproduce or falsify the evidence, including sibling call paths. The audited tree
was treated as **read-only**; this report is the only artifact produced.
**Environment:** `C:\tools\miniconda3\envs\AI\python.exe` — Python 3.13.7, torch 2.10.0+cu128,
transformers 4.57.6; GPU not used. The `python` on PATH is 3.13.6 **without torch** (see §6).
All paths below are relative to `E:\Workspaces\RetNet`.

---

## 1. Gate results

| Command | Result |
|---|---|
| `python verify.py` (default interpreter) | **PASS** — A 108 sections, B 108/108, D 27 ids / 19 refs / 0 dangling, E 27 entries / 44 blocks, F 27/27, G 27/27/27/27, H 23 contracts, I 70 entries / 0 missing / 0 bad hash / 0 unlisted / 70 files |
| `C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q` | **110 passed, 4 skipped** (10.3 s); same interpreter the fixer used |
| `python tests/test_plan_gc.py` | all pass, exit 0 |
| `python tests/test_plan_pipeline.py` | all pass, exit 0 |

The 4 skips are the four tokenizer-dependent cases in `tests/test_build_scripts.py` (missing
`data_cache/chat_pack_v13/bpe_tokenizer.json`), unchanged from the documented state.

**Environment caveat:** the literal PS command `python -m pytest tests -q` fails on this host with
19 collection errors (`ModuleNotFoundError: No module named 'torch'`) because `python` resolves to
3.13.6. The counts above are with the AI env; `verify.py` passes under both.

---

## 2. Verdict summary

| # | Claimed fix (FIX_LOG round-2 row) | Verdict | Decisive evidence |
|---|---|---|---|
| 1 | P0-2 (cond.) — monotone `ratio_ref` | **PASS** | 12 × −1.9 % replay: first drop admitted, second refused, ref stays 0.330 |
| 2 | P0-3 / P2-2 (FAIL) — hot reload of an open stage | **PASS** | active stage reopened; invalid edit is transactional (callback probe) |
| 3 | P0-4 (cond.) — per-element gradient coverage | **PASS** | partial-zero rows counted; zero-weight mass not double-counted; frozen tensor still caught |
| 4 | P0-6 (cond.) — legacy `manifest.json` GC proof | **FAIL** | real `pretrain_v2` has unregistered `poetry_zh.npy` → `gc_stage` frees 0 |
| 5 | P2-4 (cond.) — citation entry points | **FAIL** | `add_02` glues the citation onto the opening fence; 12 → 11 fences |
| 6 | P2-5 (FAIL) — docs/04 dropout | **PASS** | `W_O(Dropout(...))` in §1 and §4.6; matches code order |
| 7 | P2-6 (cond.) — doc counts | **PASS** | 7 test files / 7 rewrites / no “thirteen P0s” |
| 8 | P2-7 (cond.) — docs/01 chunkwise caveat | **PASS** | launcher caveat present (docs/01 L1618) |
| 9 | P2-11 / F1 (cond.) — fused CE gradient | **PASS** | gradient matches `F.cross_entropy` ≤ 1e-5, multi-chunk, end-to-end |
| 10 | F2 — cross-chunk scan exponent | **PASS** | `(γ^C)^{i−1−j}` in §4.5; matches `retention_fast` |
| 11 | F4 / F9 — §9 measured state | **PASS** | total/zero/`gamma_new`/`beta_new` independently reproduced |
| 12 | F5 / F6 / F16 — name, γ domain, per-layer γ | **PASS** | “not GLA” prose; `(0,1]` guard + tests; 440 gammas documented |
| 13 | F7 — parallel with past state | **PASS** | exact analytic match; old code fails the shipped test |
| 14 | F8 / F13 / F10–F12 / F15 / F17 | **CONDITIONAL** | docs correct; F13 regression test is vacuous |
| 15 | F14 — odd `key_dim` | **PASS** | `ValueError` at construction + test |
| 16 | P0-1 residual — `ce_chunk_bytes <= 0` | **PASS** | 0 → one CE segment, function and model-forward tests |
| 17 | E23 (overstated) — test claim | **CONDITIONAL** | still false: P2-10 has no revert-red test, F13's is vacuous |

**Overall: HOLD** (2 FAIL, 2 CONDITIONAL).

---

## 3. Detailed verdicts

### 3.1 P0-2 — monotone live-parameter baseline — **PASS**

**Claim.** `ratio_ref` is a separate, monotone non-decreasing comparison baseline; `ratio_min`
is display-only; `read_live_baseline` prefers `ratio_ref`; `output_dir` is trusted only under
`--resume`; a 12-run −1.9 % erosion must eventually be refused.

**Mechanism.** `code/retnet_hf/train.py`:
`write_live_baseline` (L250–L299) computes `ref = max(previous, ratio, file_ref)` and never
lowers it; `read_live_baseline` (L220–L246) returns the max over dirs and prefers `ratio_ref`
(legacy files fall back to `ratio`, never `ratio_min`); `live_baseline_dirs` (L205–L217) adds
`output_dir` only when `resume`; `check_live_ratio` (L302–L341) admits
`ratio >= baseline − 0.02`.

**Evidence.** `tests/test_preflight_live.py::test_baseline_never_ratchets_down_by_the_drop_it_admits`
(L84–L105): `accepted[0] is True`, `accepted[1] is False`, `accepted[2:]` all false, ref stays
0.330. Under the previous `ratio_min` logic the second drop would be admitted
(0.292 >= 0.311 − 0.02), so the test goes red on revert. `run_task.py` passes
`--allow_dead_params` (L207–L208) and `docs/02_resume_plan_220cny.md` L186 sets it, so the
33 %-live rescue start is reachable.

**Residual.** `write_live_baseline` is called after `trainer.train()` returns
(`train.py` L1017–L1031), not “after a successful start” as `FIX_LOG.md` L52 says; an
interrupted run records no baseline. `docs/01_function_reference.md` states the timing
correctly. The single 1.9 % drop admitted by the 2 % tolerance is by design.

**Verdict: PASS.**

---

### 3.2 P0-3 / P2-2 — hot reload of an already-open stage — **PASS**

**Claim.** Reuse keyed by the full opened spec; the active stage is reopened immediately; the
update is transactional; an invalid edit is rejected by the plan callback (not deferred to the
next batch).

**Mechanism.** `code/retnet_hf/data.py`: `_stage_open_key` (L314–L324) covers
`name, data_dir, mode, weight, exclude, require_eos`; `update_stages` (L357–L400) reuses only on
an equal key, reopens the active stage in place, and commits `_specs`/`_cache` only after the
loop. `code/retnet_hf/plan.py::_apply_plan_change` (L500–L557) catches, prints and returns before
committing `self.plan` / `state.max_steps`.

**Evidence.** `tests/test_plan_eos.py` opens first, then changes weight (wcodes 1→5), `exclude`
(row set), an invalid `require_eos` flip (raises, old object intact), and asserts an unchanged
spec still reuses. The callback path has **no shipped test**, so it was probed directly:
an invalid edit left `cb.plan is old`, `require_eos=False`, `max_steps` unchanged; a valid
weight-5 edit applied `wcodes == {5}`.

**Residual.** A non-active stage still opens lazily, so a bad non-active `data_dir` surfaces
later; duplicate `(name, data_dir)` stages share one cache slot (pre-existing).

**Verdict: PASS.**

---

### 3.3 P0-4 — per-element gradient coverage — **PASS**

**Claim.** Count elements with non-zero gradient, subtract each parameter's own zero-weight
count, and fail only on the “non-zero weight, no signal” remainder; sparse embedding judged at
parameter level.

**Mechanism.** `code/retnet_hf/train.py`: the backward hook stores `(grad != 0).sum()` (max over
micro-batches); `dead_stats` (L449–L464) computes `unexplained = max(0, dead − zero_numel)` per
parameter; `on_step_end` (L466–L500) stops when `unexplained/total > tol`. Zero-weight counts are
snapshotted per parameter in `__init__`.

**Evidence.** `tests/test_grad_coverage.py::test_partial_zero_gradient_rows_are_counted`
(L100–L121) zeroes half the gradient rows and asserts `unexplained == dead` — impossible with the
old `grad.abs().max()` statistic; `::test_known_zero_weight_mass_is_not_counted_as_unexplained`
(L124–L139) proves no double count; `::test_known_zero_mass_cannot_mask_another_frozen_tensor`
(L142–L152) proves the per-parameter subtraction is not global.

**Residual.** The subtraction is per parameter **by count**, not an element-wise intersection: a
tensor whose live zero-weight elements outnumber its frozen non-zero elements can still hide the
latter. `FIX_LOG.md` L395–L406 admits this; `docs/01` explains the cross-parameter argument but
not the within-tensor case. The v21 “exact mask gives the same 24,768” claim was not
re-measured (requires a full step).

**Verdict: PASS.**

---

### 3.4 P0-6 — legacy `manifest.json` GC proof — **FAIL**

**Claim.** Accept the `prepare_pretrain_v2` manifest as a rebuild proof, require each deleted
shard to match a declared source prefix, and finally let the historical `gc:true` stage reclaim
disk on the real `pretrain_v2`.

**Mechanism.** `code/retnet_hf/data.py`: `_legacy_manifest_sources` (L251–L281) validates the
manifest shape; `_proves_rebuildable` (L284–L311) with `shard_names` requires **all** targets to
start with `<source>_`; `gc_stage` (L484–L555) tries `meta.json` then `manifest.json` and deletes
only if the proof passes.

**Evidence (the real directory fails the proof).**
`data_cache/pretrain_v2` has 62 `.npy` files; after dropping `*val*` and the stage's
`exclude: ["skypile_"]`, `_FlatStage.files()` yields **56 shards**. One of them —
`poetry_zh.npy`, 60,836,700 bytes, 30,418,286 int16 tokens = **14,845 rows** at seq_len 2048,
not “val”, not excluded — is **not** covered by the 6 manifest sources
(`chinese_fineweb_edu_v2, skypile, fineweb_edu, cosmopedia, wikipedia_zh, open_web_math`).
Direct call: `_proves_rebuildable(manifest, files()) → False`. End-to-end with a stub directory
using the real names (`chinese_fineweb_edu_v2_00000.npy`, `skypile_00000.npy`, `poetry_zh.npy`,
plus a `*_val.npy`): `gc_stage(0) → FREED = 0`, and every shard remains.

**Why the shipped evidence did not catch it.** `FIX_LOG.md` L356 reports a probe “on a copy of
3 real `pretrain_v2` shards” that freed 0.30 GB — those three were all manifest-registered. The
real directory includes a fourth, unregistered shard, so the original failure is merely
untriggered. `configs/tasks/plan_ddp2.json` still sets `gc: true` with the note “跑完自动回收约
4.3 GB”, so the operator-facing defect persists (same 0 bytes, different refusal reason).

**Note.** Refusing to delete unattributable data is the *safe* behaviour; the defect is that the
guard has no attributable-partial-delete mode, so one stray file blocks reclamation of 55
provable shards. See R1 for the required change.

**Verdict: FAIL.**

---

### 3.5 P2-4 — citation entry points — **FAIL**

**Claim.** `DOC00`/`DOC02` resolve to the current files, anchors follow the current headings,
`RETNET_DOC_ROOT` overrides, `_missing` guards; both inserters run on a temp copy.

**Mechanism.** The entry points do run, but
`code/scripts/_add_citations.py::_safe_insert` (L71–L93) returns the offset of the **fence line
start**, while the callers (L123, L146) insert `"\n\n" + _line(refs)` with **no trailing
newline**. When the insertion point is moved before an open fence, the citation is concatenated
with the fence delimiter.

**Evidence.** Running the real entry points on a byte copy of the shipped docs with
`RETNET_DOC_ROOT` (both exit 0):
`docs/02_resume_plan_220cny.md` changes from **12 fence lines to 11** (odd parity) and the
merged line is literally `（参 [03]）```python`; the code block below it no longer renders.
`tests/test_doc_tools.py::test_open_fence_moves_insert_point_before_the_fence` (L25–L33) only
asserts the marker precedes the fence and that the text ends with `pass`; it never asserts the
fence still starts its own line, so it passes on the corrupted output. The shipped docs/02 itself
is clean (12 fences), so no released document is damaged — the tool is.

**Why this is a regression in effect.** Before this round the entry point aborted on the pre-rename
`DOC02` path, so it could not modify anything. The round-2 fix makes it reachable, and using it
now corrupts the document. The fence-glue code predates round 2, but the fix's own evidence
(“both inserters run on a temp copy”) is misleading without checking the output.

**Verdict: FAIL.**

---

### 3.6 P2-5 — docs/04 dropout placement — **PASS**

`docs/04_math_and_loss.md` L72 and L381 both write `W_O(Dropout(...))`; the note at L85–L92 is
consistent. Code confirms the order: `self.dropout(output)` then `self.out_proj(output)`
(`modeling_retnet.py` L318–L319), residual `y = x + y` (L389) with no dropout, FFN dropout before
the add (L395). Doc-only; `verify.py` A/E does not cover docs/04.

**Verdict: PASS.**

---

### 3.7 P2-6 — count arithmetic in docs/00 — **PASS**

`docs/00_error_table.md` L43 says 7 new test files; L186 lists exactly seven (preflight,
gradient coverage, plan eos, producer GC, shard re-initialization, evaluation probes, fused CE);
L234 says “seven rewrites” and lists seven; no “thirteen P0s” / “2,240” remains. Counts are
hand-maintained and not machine-checked.

**Verdict: PASS.**

---

### 3.8 P2-7 — docs/01 chunkwise caveat — **PASS**

`docs/01_function_reference.md` L1618 now says training uses chunkwise **on the launcher path**
(`run_task.py` passes `mode=chunkwise`; running `train.py` directly still defaults to parallel),
matching `docs/03_architecture_changes.md`.

**Verdict: PASS.**

---

### 3.9 P2-11 / F1 — fused CE gradient — **PASS**

`code/retnet_hf/fused_ce.py` L69–L74 now does `p[rows, target[s:e]] -= 1.0` (subtract, not
overwrite). `tests/test_fused_ce.py` compares loss and both gradients element-wise against
`F.cross_entropy` at `atol=1e-5`, across multiple `LOGIT_CHUNK`s, plus a real model
forward/backward with and without `RETNET_FUSED_CE=1`. The old code produced a ~1.45e-3 gradient
error, so these tests go red on revert. Residual: the bf16/autocast path was not re-benchmarked.

**Verdict: PASS.**

---

### 3.10 F2 — cross-chunk scan exponent — **PASS**

`docs/04_math_and_loss.md` L357 now states
`S_prev[i] = γ^{iC}S0 + Σ (γ^C)^{i−1−j}U_j`, with `U_j` defined as the end-of-chunk state; this
matches `retention_fast.py`'s `T = exp(log γ · C · (i−1−j))`. No unit test compares the `T`
formula to the loop (the audit called this optional).

**Verdict: PASS.**

---

### 3.11 F4 / F9 — §9 actual state — **PASS**

Independently reproduced from `checkpoints/retnet_500m_v21_export/model.safetensors` (365
tensors):

| Quantity | Measured | Document |
|---|---|---|
| total parameters | 504,179,896 | 504,179,896 |
| exactly zero | 338,196,736 (67.078584 %) | 338,196,736 (67.0786 %) |
| non-zero | 165,983,160 | 165,983,160 |
| `gamma_new` | 41 tensors × 640, all zero | 41 × 640, all 0 |
| `beta_new` non-zero | 1,024 of 26,240 | 1,024, only `blocks.18/19.norm1/norm2` |

This supports the §9 correction: the “4,194,304 q/k/v/g/ffn0 input columns are unused” claim is
withdrawn because `beta_new` emits a learned constant on 256 channels in layers 18–19; the exact
zero count replaces the stale 338,120,704. Residual: the gradient-dependent rows
(325,421,504 dead, 24,768 unexplained, 163,840 of 262,144 q_proj columns with gradient) were not
re-measured (needs a full step); the width/head rows are weight statistics, not activation probes.

**Verdict: PASS.**

---

### 3.12 F5 / F6 / F16 — GLA naming, γ domain, per-layer γ — **PASS**

`docs/04_math_and_loss.md` L262–L270 says the flag is a misnomer and the implementation is
“RetNet with a learnable global decay”; L254 documents `20 × 22 = 440`; L259 states the domain
`(0,1]`. `train.py::_preflight` L623–L643 rejects `min <= 0` or `max > 1`, and
`tests/test_preflight_live.py` L177–L192 covers 1.5 (refused), 1.0 (accepted), 0 (refused).
Residual: the guard lives only in `train.py::main`; `retnet_hf/train_accelerate.py` is a
bare-loop benchmark with no preflight and is not on the launcher path. γ = 1 is accepted by
design and is numerically safe.

**Verdict: PASS.**

---

### 3.13 F7 — parallel with a past state — **PASS**

`modeling_retnet.py::_parallel_retention` (L211–L228) adds the cross term
`(q · γ^{t+1}) @ S_{-1}`; `forward` passes `state`. Independent probe: max
|parallel − analytic| = **0.0**, max |parallel − chunkwise| = **7.63e-6** (fp32), zero-state
difference 0.0. Simulating the old behaviour (state ignored) against the shipped test's own
fixture gives **0.514** versus the test tolerance 0.05, so the shipped test goes red on revert.
The 5 %-of-max tolerance is loose in general but decisive here.

**Verdict: PASS.**

---

### 3.14 F8 / F13 / F10 / F11 / F12 / F15 / F17 — docs + boundary sampling — **CONDITIONAL**

**Docs hold.** `docs/04`: L525 (flat weight), L231 (scalar-decay xPos), L334 (omitted
normalizations are a no-op after GroupNorm), L154/L169 (modified FPI / Network Morphism hybrid),
L106–L109 (new-dim `sqrt(768)`), L458 (byte budget), L530–L531 (“8 windows per shard”).
**Code holds.** `data.py::_check_boundaries` (L127–L162) samples 8 evenly spaced windows. Probe
with 2 × 1.5 M-token shards and eos only at the end of shard 0: new code opens; the old prefix
slice (1,000,000 of 1,500,000) misses the eos.

**Coverage gap — the shipped test is vacuous.** `tests/test_eos_present.py` L48–L56 uses **one**
45,000-token shard. With one shard, `per = 2_000_000`, so the old `arr[:take]` reads the *whole*
shard and finds the tail eos — verified: old logic returns True on this fixture. The test
therefore passes under the unfixed implementation and does not go red on revert.

**Condition (checkable).** Rewrite the test with ≥ 2 shards, each larger than
`2_000_000 / n_shards` (e.g. 2 × 1.5 M tokens, eos only at the end of the first). Acceptance:
with `_check_boundaries` reverted to `arr[:take]`, the test must fail.

**Verdict: CONDITIONAL.**

---

### 3.15 F14 — odd `key_dim` — **PASS**

`modeling_retnet.py::MultiScaleRetention.__init__` (L112–L122) raises `ValueError` when
`d_model / num_heads` is odd; `tests/test_regressions_extra.py` L270–L275 builds
`d_model=36, num_heads=4` (key_dim 9) and asserts the error. An odd `value_head_dim` is not
guarded, which is legal (rotation applies only to q/k).

**Verdict: PASS.**

---

### 3.16 P0-1 residual — `ce_chunk_bytes <= 0` — **PASS**

`modeling_retnet.py::_chunked_weighted_ce` (L431–L445) uses
`chunk_tokens = n if int(chunk_bytes) <= 0 else ce_chunk_tokens(V, chunk_bytes)`; the forward
passes the raw `config.ce_chunk_bytes` (no `or DEFAULT`). Function-level spy
(`chunk_bytes=0 → seen == [n]`) and a model forward with `ce_chunk_bytes=0` (`seen == [8]`) both
pass; the 838-token / 32,768-token chunk tests are unchanged. Residual: the budget bounds the
fp32 logits slice only; CE internals need roughly another copy.

**Verdict: PASS.**

---

### 3.17 E23 — “every code fix has a revert-red test” — **CONDITIONAL**

The wording was narrowed from “every fix” to “every **code** fix” (`docs/00_error_table.md`
L43/L186, `README.md` L62, `fix_status.py` L79) and doc-only fixes are correctly excluded. But
the universal claim is still false:

- **F13**’s regression test passes under the old prefix-only code (§3.14).
- **P2-10** (`_INDEX_CACHE` LRU, `retention_fast.py` L37–L59) has **no** revert-red test; the
  fixer's own round-1 log says “no dedicated test (minor)” (`FIX_LOG.md` L271).

**Condition (checkable).** Either add a revert-red eviction test for `_INDEX_CACHE` and fix the
F13 test, or scope the claim to the 27-item status table with an explicit exception list.
Acceptance for the test: reverting the LRU to an unbounded dict must fail it.

**Verdict: CONDITIONAL.**

---

## 4. Required changes to clear HOLD

### R1 — P0-6: attributable partial GC (blocking)

**Defect.** `gc_stage` treats any unregistered shard as a failure of the whole directory, so the
real `pretrain_v2` still frees 0 and the plan's `gc: true` promise stays false.

**Required change.** In `code/retnet_hf/data.py::gc_stage` (L484–L555):

1. For a `manifest.json` proof, parse the sources with `_legacy_manifest_sources`.
2. Partition `targets = st.files()` into *attributable* (name starts with `<source>_`) and
   *unattributable*.
3. Delete only the attributable shards; print the kept names and why.
4. If **no** shard is attributable, refuse as today (`freed = 0`).
5. Keep `_proves_rebuildable` strict (all shards) for the pure-function contract, or expose the
   partition as a small helper; do not silently weaken the “all shards attributable” predicate
   used elsewhere.
6. Update the docstring and the generated docs (`docs/01` `gc_stage`, `docs/00F1` E13 span via
   `_gen_fix_doc.py`), then regenerate and refresh `MANIFEST.sha256`.

**Acceptance predicates.**
- Stub dir with `chinese_fineweb_edu_v2_00000.npy`, `skypile_00000.npy`, `poetry_zh.npy`,
  `*_val.npy`, real `manifest.json`: `gc_stage(0) > 0`; registered shards gone; `poetry_zh.npy`
  and `*_val.npy` remain; `manifest.json` remains.
- Same dir with only unregistered shards: `gc_stage(0) == 0`.
- On a full copy of the real `data_cache/pretrain_v2` with the plan's `exclude=["skypile_"]`:
  `freed > 0` and `poetry_zh.npy` is kept.
- `python verify.py` still PASS after regenerating docs/manifest.

**Alternative (weaker, allowed by the round-1 condition):** register `poetry_zh` in the manifest
(with a real token count and provenance) **or** change `configs/tasks/plan_ddp2.json` to
`gc:false` and correct the note. The latter documents that only producer outputs are GC-able but
does not reclaim disk.

### R2 — P2-4: newline-safe fence insertion (blocking)

**Defect.** `_safe_insert` returns a fence line start; the caller inserts a line without a
trailing newline, producing `（参 [03]）```python` and an odd fence count.

**Required change.** In `code/scripts/_add_citations.py`:

1. At the insertion site (both `add_00` L123 and `add_02` L146), add a newline after the citation
   when the character at `insert_at` is not `"\n"` (i.e. when the point was moved to a fence
   start). A helper such as
   `text = text[:pos] + "\n\n" + line + ("" if pos >= len(text) or text[pos] == "\n" else "\n") + text[pos:]`
   is sufficient.
2. Add a regression test that runs `add_02` on a document whose section ends with an open fence,
   asserts the fence count is unchanged, and asserts `"\n```python"` still starts a line.
3. Re-run the entry points on a temp copy of `docs/02`; the result must still have 12 fence lines
   and no line matching `（参 .*``` `.

**Acceptance predicates.**
- `add_02()` on a copy of the shipped `docs/02`: fence count stays 12; no glued line; the code
  block still renders.
- The new test fails if the trailing-newline fix is reverted.

### R3 — F13 test: make the tail-eos guard real (non-blocking coverage)

Rewrite `tests/test_eos_present.py::test_eos_in_the_tail_of_a_shard_is_found` with ≥ 2 shards,
each larger than `2_000_000 / n_shards`, eos only at the end of the first (e.g. 2 × 1.5 M
tokens). Acceptance: with `_check_boundaries` reverted to `arr[:take]`, the test must fail;
the current one-shard fixture passes under the old code.

### R4 — E23 wording/test (non-blocking claim accuracy)

Add a revert-red test for the `_INDEX_CACHE` bound (e.g. touch `_INDEX_CACHE_MAX + 1` distinct
`(chunk_size, device)` keys via `_index_tables`; assert `len(_INDEX_CACHE) == _INDEX_CACHE_MAX`
and the first key was evicted). Then either keep “every code fix has a revert-red test” (after
R3) or scope it. If a new test file is added, update the “7 new test files” count in
`docs/00_error_table.md` L43/L186 and the list, then regenerate the manifest.

### Minor observations (not counted in the verdicts)

- `FIX_LOG.md` L52 says `_preflight` writes `live_params.json` “after a successful start”; the
  write is at `train.py` L1028, after `trainer.train()` returns. Align the log with `docs/01`
  (“after training succeeds”), or move the write to after the preflight if early recording is
  intended (an interrupted run currently records no baseline).
- `docs/01`'s `dead_stats` explanation should state the within-parameter count-subtraction
  limitation that `FIX_LOG.md` L395–L406 already admits.
- `README.md`'s test block should name the interpreter/environment; on this host plain
  `python -m pytest tests -q` fails with 19 collection errors (no torch).

---

## 5. Unverifiable / not attempted

- GPU throughput, memory-peak, TFLOPs and compile-mode claims — CPU-only host; none re-measured.
- Whether the v22 mixtures / `val_pack` actually contain eos and do not overlap — the packs are
  absent; the guards are correct, the data facts are not.
- The v21 dead-gradient numbers (325,421,504 dead, 24,768 unexplained, 163,840 of 262,144
  q_proj columns with gradient) — require a full forward/backward; the weight statistics were
  measured and match.
- Prose in `docs/00`, `docs/03`, `docs/04` beyond `verify.py` H's 23 literal contracts.
- Whether `retnet_500m_v21_export` is sharded — it is a single 2.0 GB `model.safetensors`;
  irrelevant to N01's code path, which now handles both.
- `retnet_hf/train_accelerate.py` is shipped and has none of the E06/E07/E08/F6 guards; it is a
  bare-loop benchmark, not a training entry point, so it was not treated as a regression.

---

## 6. Reproduction appendix

```powershell
# 1. static document/manifest gate
cd E:\Workspaces\RetNet\20261024_Submit_pre-audit
python verify.py

# 2. test suite (default python lacks torch on this host)
cd code
C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_gc.py
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_pipeline.py
```

**P0-6 probe (real data, read-only):**

```powershell
cd E:\Workspaces\RetNet\20261024_Submit_pre-audit\code
C:\tools\miniconda3\envs\AI\python.exe -c @"
import sys, json, pathlib
sys.path.insert(0, '.')
from retnet_hf.data import _proves_rebuildable, _legacy_manifest_sources
d = pathlib.Path(r'E:\Workspaces\RetNet\data_cache\pretrain_v2')
obj = json.loads((d/'manifest.json').read_text(encoding='utf-8'))
names = sorted(p.name for p in d.glob('*.npy') if 'val' not in p.name.lower())
print(len(names), _proves_rebuildable(obj, names), _legacy_manifest_sources(obj))
print([n for n in names if not any(n.startswith(s+'_') for s in _legacy_manifest_sources(obj))])
"@
# expected: 56 False {...six sources...} ['poetry_zh.npy']
```

**P2-4 probe (copy the docs first):**

```powershell
$tmp = Join-Path $env:TEMP ("cite_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path (Join-Path $tmp "docs") -Force | Out-Null
Copy-Item docs\00_error_table.md, docs\02_resume_plan_220cny.md (Join-Path $tmp "docs")
$env:RETNET_DOC_ROOT = $tmp
C:\tools\miniconda3\envs\AI\python.exe code\scripts\_add_citations.py
# then count fence lines in $tmp\docs\02...  (current: 11, odd) and grep for "（参 .*```"
```

**F7 probe:** build the `tests/test_regressions_extra.py` fixture, monkeypatch
`_parallel_retention` to ignore `state`, and compare with `_chunkwise_retention`:
old diff 0.514 > 0.05; fixed diff 2.1e-7; analytic check 0.0.

---

## 7. Release decision

**HOLD.**

Two claimed fixes do not hold: P0-6 leaves the real `pretrain_v2` at `freed = 0` because
`poetry_zh.npy` is unregistered, and P2-4's newly reachable entry point corrupts the docs/02 code
fence. Both are narrow, have a concrete change and a checkable acceptance predicate (R1/R2); the
remaining 15 rows hold, with two coverage/claim gaps (R3/R4). Re-run the four gate commands after
R1–R2 and re-issue this report.

---

*Report produced without modifying the audited tree. No code, test, document or manifest in
`20261024_Submit_pre-audit` was changed.*
