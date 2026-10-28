# Round-3 verification report — `20261024_Submit_pre-audit`

**Verified tree:** `E:\Workspaces\RetNet\20261024_Submit_pre-audit` (read-only for this audit)
**Branch:** `fix/20261024-verification-round2`
**Pre-fix commit:** `454f39c48b622b672e54e8cca163bf8a911a12c3`
**Post-fix commit:** `31dc3221652604505d95155bba78a5833e5f68a7` (HEAD)
**Baseline answered:** `20261024_verification/ROUND2_AUDIT_REPORT.md` §4 (R1–R4) and the fixer's
"Round 3" section in `FIX_LOG.md` L444–L610.
**Environment:** `C:\tools\miniconda3\envs\AI\python.exe` — Python 3.13.7, torch 2.10.0+cu128; CPU only.
**Method:** for each claimed fix, reconstruct claim → runtime mechanism → executed evidence, using
probes written for this round against **throwaway copies outside the audited tree**. The pre-fix
behaviour was obtained from a `git archive` of `454f39c`, and from single-defect reverts applied to
a scratch copy of the post-fix tree. The audited tree is unchanged (`git status -- 20261024_Submit_pre-audit`
is empty; the real `data_cache/pretrain_v2` is byte-identical: 63 files, `poetry_zh.npy` SHA-256
`0EAC30DF…F2FA4` before and after).

---

## 1. Gate results (re-run independently)

| Command | Result | Matches fixer's claim |
|---|---|---|
| `python verify.py` | **PASS** — A 109 functions, B 109/109, D 27 ids / 19 refs / 0 dangling, E 27 entries / **45** blocks, F 27/27, G 27/27/27/27, H 23 contracts, I **70** entries / 0 missing / 0 bad hash / 0 unlisted / 70 files | yes (109 / 45 / 70) |
| `AI-py -m pytest tests -q` | **120 passed, 4 skipped** (10.36 s) | yes |
| `AI-py tests\test_plan_gc.py` | all pass, exit 0 | yes |
| `AI-py tests\test_plan_pipeline.py` | all pass, exit 0 | yes |

Focused counts: `test_producer_gc.py` 11 passed (8 pre-fix; one test was replaced),
`test_eos_present.py` 5, `test_doc_tools.py` 12 (6 pre-fix), `test_regressions_extra.py` 14.

The round-2 report's environment caveat still applies: bare `python` on this host is 3.13.6 without
torch, so `python -m pytest tests -q` fails collection; the README now names the AI interpreter.

---

## 2. Verdict summary

| # | Round-2 item | Verdict | Decisive executed evidence |
|---|---|---|---|
| R1 | P0-6 GC attribution (was FAIL) | **PASS** | real 5.25 GB copy: pre-fix `freed=0`, post-fix `freed=4,553,662,268 B`, 45/46 deleted, `poetry_zh.npy` + 6 val + 10 skypile + `manifest.json` kept |
| R2 | P2-4 citation entry points (was FAIL) | **PASS** | shipped `docs/02` copy: pre-fix 12 → **11** fences with the citation glued onto the fence opener; post-fix **12** fences, 0 glued lines, 6 citations, §6 after the S8 plan row, second run byte-identical |
| R3 | F13 tail-eos test (was CONDITIONAL) | **PASS** | 2 × 1.5 M fixture passes on fixed code; reverting `_check_boundaries` to the 454f39c/round-1 prefix scan makes exactly that test fail with `ValueError` |
| R4 | E23 / P2-10 LRU (was CONDITIONAL) | **PASS** | fixed test passes; unbounded revert fails `assert 9 == 8`; FIFO revert fails “淘汰掉了刚用过的条目（不是 LRU）” |

**Overall: SHIP.**

---

## 3. Detailed verdicts

### 3.1 R1 — attributable partial GC (`code/retnet_hf/data.py`) — PASS

**Claim.** `gc_stage` should delete only the shards a `manifest.json` can attribute to one of its
declared sources, keep and print the rest, refuse when none is attributable, and leave
`_proves_rebuildable` strict. On the real `pretrain_v2` (46 stage files under the plan's
`exclude=["skypile_"]`) this must reclaim the promised ~4.55 GB and keep `poetry_zh.npy`.

**Mechanism.**
- `_manifest_shard_partition` (`data.py` L284–L310) validates the manifest through
  `_legacy_manifest_sources`, then splits `shard_names` on the `<source>_` basename prefix;
  `None` for a malformed manifest.
- `_proves_rebuildable` (L313–L339) keeps its strict contract: with `shard_names` it returns
  `parts is not None and not parts[1]`; with no names it accepts a manifest-shaped proof.
- `gc_stage` (L512–L606) accepts `meta.json` as a directory-level proof and keeps deleting all
  stage files in that case; for `manifest.json` it computes `delete`/`kept` from the partition,
  returns 0 when `delete` is empty, closes the mmap, deletes only `delete`, and pops the cache.

**Evidence (executed).**
1. **Real layout, pre-fix vs post-fix on the same 5.25 GB copy** of `data_cache/pretrain_v2`
   (62 `.npy`; 46 stage files after dropping `*val*` and `skypile_`):
   - pre-fix tree (`git archive 454f39c`): `_proves_rebuildable(manifest, 46 names) → False`;
     `gc_targets 46`; `RESULT freed=0`; all 63 files remain. This reproduces round-2 §3.4 exactly.
   - post-fix tree: `attributable 45`, `unattributable ['poetry_zh.npy']`;
     `RESULT freed=4553662268 (4.55 GB)`; `删除 45/46 个文件`; remaining 18 files =
     `poetry_zh.npy`, 6 `*_val.npy`, 10 `skypile_*`, `manifest.json`.
2. **Refusal predicates** (independent stubs):
   - only an unregistered shard + valid manifest → `freed=0`, both files kept;
   - one attributable + one unregistered → freed > 0, only the attributable shard gone;
   - malformed manifest (`{"fineweb_edu": {"runs": []}}`) → `freed=0`, shard kept;
   - valid `meta.json` → still deletes every stage file (directory-scoped, unchanged).
3. **Strict predicate preserved**: `_proves_rebuildable(manifest, 46 names)` is `False` on both
   trees; `test_proves_rebuildable_stays_strict_for_unattributable_shards` pins it.
4. **Docs/manifest**: `docs/01` documents `_manifest_shard_partition` (the “keep and print, strict
   predicate not relaxed” contract) and the E13 block in `docs/00F1` quotes the new `gc_stage`;
   `verify.py` A/E/F pass, `MANIFEST.sha256` refreshed (70/70).
5. **Sibling paths**: `gc_stage` is called only from `plan.py` L410 (stage exit); no other caller
   passes `shard_names` to `_proves_rebuildable`. No second GC decision point exists.

**Residual risk (named, not blocking).**
- Attribution is a filename prefix: a file literally named `<source>_…` is treated as attributable
  even if a different producer wrote it. The proof is only as strong as the manifest.
- A `meta.json` proof remains directory-scoped, so a stray file in a `build_flat_corpus` output
  directory is still deleted with the registered set (unchanged behaviour, documented).
- After a partial GC the directory still contains the kept shards. A run that re-enters that
  already-GC'd stage (resume from an older checkpoint, or a plan edit that moves a boundary
  backwards) would now open the remnant shards instead of failing loudly on an empty directory.
  The GC contract is “已消费完才调”, so this is an operational edge, not a training-path defect;
  no test covers it.

**Verdict: PASS.**

---

### 3.2 R2 — citation entry points (`code/scripts/_add_citations.py`) — PASS

**Claim.** Inserting citations must not corrupt a document whose section ends at a fence; the
entry points must be safe on the current docs and idempotent.

**Mechanism.** The fix addresses three layers, not just the newline:
- `_section_end` (L129–L161) is one shared, line-scanning, fence-aware section boundary for both
  callers (`level`, optional `---` separators); it rejects an anchor that is itself inside a fence.
- `_safe_insert` (L88–L113) scans only from the section start (`floor`), so an earlier unclosed
  fence cannot move a later section's citation.
- `_insert_citation` (L116–L126) appends a newline only when the insertion point is not already a
  line start, so a citation moved to a fence line start cannot glue to the fence opener.
- `_needs_references` (L78–L79) accepts both `## References` (what `refs_md()` writes) and
  `## 参考文献`, closing the “append a second reference table on every run” defect.

**Evidence (executed).**
1. **Shipped `docs/02` baseline:** 12 fences (even), 0 citations, 1 `## References`.
2. **Pre-fix tool (`git archive 454f39c`) on a copy:** 12 → **11** fence lines (odd), the
   citation and the `python` fence opener on one line, **2** `## References` sections after one
   run, and the §6 citation placed **before** the S8 plan row (the section-end bug). All three
   round-2 symptoms reproduce.
3. **Post-fix tool on a copy, run twice:**
   - 12 fences before and after, no citation glued to a fence opener, no citation at odd fence
     parity;
   - exactly 6 citations, one per `MAP02` anchor;
   - §6 citation is after the `| S8 plan |` row and before `## 7.`;
   - one `## References`; the second run is **byte-identical** (same SHA-256 `9d54699f…`);
   - `docs/00` copy: 7 citations for 7 anchors, no fences, one reference table.
4. **Revert-red (single-defect reverts on a scratch copy):**
   - `_insert_citation` back to `"\n\n" + line` → `test_open_fence_moves_insert_point_before_the_fence`
     and `test_insert_citation_never_glues_to_a_fence` fail (2 failed / 10 passed);
   - `_section_end` back to the old fence-unaware regex scan → 6 of 12 doc-tool tests fail,
     including `test_add_02_on_the_shipped_plan_keeps_every_fence`;
   - restored file: 12 passed.
5. **Sweep for the same pattern elsewhere:** `_add_citations.py` is the only script inserting into
   hand-written docs; `_gen_code_doc.py` / `_gen_fix_doc.py` generate line-level content and are
   regenerated byte-identically (verify.py A/E), so there is no sibling newline-glue site.

**Residual risk (named, not blocking).**
- Fence recognition is line-prefix based; a nested four-backtick example would toggle state. Not
  reachable in the shipped docs and the same limitation as before.
- `_section_end` now raises `SystemExit` when an anchor sits inside a fence — fails loudly instead
  of corrupting, but a library-level hard exit.
- `_needs_references` is a substring check on either heading; a document that merely mentions
  `## References` in prose would suppress the table.
- The “section ends at an open fence” case is covered at helper level (`test_open_fence…`,
  `test_insert_citation…`) and through the shipped `docs/02` table section, not by a dedicated
  `add_02` document ending in an open fence. Coverage is equivalent for the shipped documents.

**Verdict: PASS.**

---

### 3.3 R3 — F13 tail-eos test (`code/tests/test_eos_present.py`) — PASS

**Claim.** The F13 regression test must fail under the old per-shard prefix scan, not pass
vacuously as the one-shard 45 k fixture did.

**Mechanism.** The test now writes two 1.5 M-token shards with the only eos as the last token of
shard 0, and asserts `per_shard > 2_000_000 // 2`. With `sample=2,000,000`, the old scan reads
`arr[:1,000,000]` per shard and misses index 1,499,999; the shipped 8-window sampling reads
`arr[1,375,000:1,500,000]` and finds it. The test also pins the reason.

**Evidence (executed).**
- Fixed code: `test_eos_present.py` → **5 passed** (2.2 s).
- Revert to the round-1 prefix scan (extracted from `310c1ae`, patched into a scratch copy):
  `test_eos_in_the_tail_of_a_shard_is_found` **fails** with
  `ValueError: … 抽查 2,000,000 个 token 没有任何 <eos>`; 1 failed / 4 passed.
- The fixture is 2 × 1.5 M int16 ≈ 6 MB; acceptable.

**Residual risk.** Same 2 M-token budget as production; does not exercise `refresh()` interplay
with boundary checks (unchanged scope).

**Verdict: PASS.**

---

### 3.4 R4 — E23 claim / P2-10 `_INDEX_CACHE` — PASS

**Claim.** P2-10 must have a test that goes red if the bound or the LRU order is reverted, and the
E23 prose must name the F13 and P2-10 cases.

**Mechanism.** `retention_fast._INDEX_CACHE` is an `OrderedDict` (max 8) that calls
`move_to_end` on a hit and `popitem(last=False)` on overflow. The new test
(`test_regressions_extra.py` L279) touches keys 1…8, re-uses key 1, adds key 9, and asserts
length `== _INDEX_CACHE_MAX`, key 1 survives and key 2 is evicted; the global is restored in a
`finally`.

**Evidence (executed).**
- Fixed code: `test_regressions_extra.py` → **14 passed**; the LRU case explicitly passes.
- Revert to an unbounded dict → the test fails at `assert 9 == 8`.
- Revert to FIFO (remove `move_to_end`) → the test fails at
  “淘汰掉了刚用过的条目（不是 LRU）”.
- E23 wording updated consistently in `docs/00_error_table.md` (status row + E23 section),
  `docs/00F1_fix_matrix.md`, `README.md` and `code/scripts/fix_status.py`, naming both cases;
  `verify.py` G confirms the four status tables agree. The “7 new test files” count is unchanged
  and still correct (both new tests went into existing files).

**Residual risk.** The test mutates a module-global (restored in `finally`, suite is not parallel);
`_INDEX_CACHE_MAX = 8` is still a heuristic; the universal “every code fix has a revert-red test”
remains hand-maintained — this round closes the only two exceptions the round-2 audit named
(F13 and P2-10), and the round-3 code fixes R1/R2 are themselves revert-red by construction
(pre-fix runs fail).

**Verdict: PASS.**

---

## 4. Cross-cutting checks (no regression found)

- **Full suite**: 120 passed / 4 skipped vs 110 / 4 at round 2; the +10 are exactly the new cases
  (producer GC +3, doc tools +6, regressions +1). No test was deleted or skipped.
- **Generated docs**: `verify.py` A/E/F pass — every documented function exists, code blocks are
  byte-identical to the tree, 27/27 ids covered; `MANIFEST.sha256` matches all 70 files.
- **Runtime changes are confined**: `data.py` changes only `gc_stage` plus the two manifest
  helpers (data opening, staging and hot reload untouched); the only other runtime file is the doc
  tool `_add_citations.py`. No training, model or plan-scheduling code changed in round 3.
- **The only `gc_stage` caller** is `plan.py::_sync_stage` on stage exit; no parallel GC path.
- **Workspace integrity**: audited tree `git status` clean; the real `data_cache/pretrain_v2` is
  untouched (63 files, hashes unchanged). All probes ran on copies that were deleted afterwards.
- **Historical artifact**: `_audit_fixed/AUDIT_REPORT.md` is a manifest-listed audit of the earlier
  `20261020_Submit`; it is unchanged and does not contradict this round.

## 5. Observations not counted in the verdicts

- The summary image/table truncates the “Fix (file)” column (horizontal scroll); cosmetic, not a
  repository defect.
- `gc_stage` formats small test deletions as “已回收 0.00 GB” while returning the exact byte count;
  cosmetic only.
- `FIX_LOG`'s residual-risk paragraphs for R1–R4 match what the code does; the minor observations
  from round 2 (baseline write timing, `dead_stats` count-vs-mask limitation, interpreter in
  README) are addressed in the logs/docs.
- **Minor log inaccuracy:** `FIX_LOG` R1 says `test_producer_gc.py` was “11 passed (was 7)”. The
  pre-fix file had **8** test functions: `test_gc_refuses_a_shard_the_manifest_does_not_cover` was
  replaced by `test_gc_deletes_only_the_shards_the_manifest_covers`, so the net delta is +3, and
  the suite delta (110 → 120) is +3 producer +6 doc tools +1 regressions. This is a counting slip
  in the log, not a code or coverage problem.
- The round-2 “15 PASS rows not re-audited” scope is respected: those rows were not re-audited
  here either.

## 6. Unverifiable / not attempted

- GPU throughput, memory peak, TFLOPs and compile-mode claims — CPU-only host.
- Whether the v22 mixtures / `val_pack` actually contain eos and do not overlap — the packs are
  absent; the guards are correct, the data facts are not checked.
- The v21 dead-gradient numbers that need a full forward/backward step.
- Prose in `docs/00/03/04` beyond `verify.py` H's 23 literal contracts.
- A real plan run across the stage boundary (it would delete the real data): the stage-exit
  behaviour was exercised through the dataset API on the full copy instead.
- Whether `poetry_zh` ought to be registered in the manifest with provenance — that provenance is
  not available; the fix takes the “keep and report” route R1 explicitly allows.

## 7. Release decision

**SHIP.** All four round-2 blockers/coverage items hold under independently executed evidence:
the real GC layout now reclaims 4.55 GB while keeping the unattributable shard, the citation tool
preserves all 12 fences and is idempotent on the shipped docs, and both former coverage gaps are
revert-red. The four gates reproduce the fixer's numbers exactly, and no regression or unaddressed
sibling path was found. Residual risks are documented above and none of them is on a shipped
training path.

---

## 8. Reproduction appendix

```powershell
# gates (from 20261024_Submit_pre-audit)
python verify.py
cd code
C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_gc.py
C:\tools\miniconda3\envs\AI\python.exe tests\test_plan_pipeline.py
```

Probe artifacts written for this round (in `20261024_verification/`):

| File | Purpose |
|---|---|
| `probe_r3_gc.py` | runs `gc_stage` on a copy of a real-layout directory; used on both the pre-fix tree and the fixed tree |
| `probe_r3_gc_refusal.py` | refusal/partition predicates on stubs (only-unattributable, mixed, meta.json, malformed) |
| `probe_r3_docstats.py` | fence count, glued lines, citation parity, §6 placement, idempotence hash |
| `patch_reverts.py` | single-defect reverts: `eos_prefix`, `lru_unbounded`, `lru_fifo`, `citation_newline`, `citation_regex_section_end` |

Pre-fix tree used for the R1/R2 baselines: `git archive 454f39c 20261024_Submit_pre-audit/code
20261024_Submit_pre-audit/docs | tar -xf - -C <temp>`.

*The audited tree was not modified by this verification; the temporary 5.25 GB copy and the
scratch reverts were removed after measurement.*
