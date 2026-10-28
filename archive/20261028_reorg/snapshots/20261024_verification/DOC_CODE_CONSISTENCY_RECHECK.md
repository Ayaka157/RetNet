# Doc–code consistency re-verification (round 5)

**Re-verified revision:** `86c442b` ("docs(audit): fix all DOC_CODE_CONSISTENCY findings …")
**Baseline:** `31dc322`, the revision of `DOC_CODE_CONSISTENCY_REPORT.md` (F-01…F-09 + two document
conditions).
**Tree:** `E:\Workspaces\RetNet\20261024_Submit_pre-audit`; audited tree unchanged after the checks.
**Method:** every claimed fix was re-executed, not inferred. The generated documents were rebuilt
from source in a throwaway copy and diffed by SHA-256; the new run set was loaded, parsed and
`--dry`-run; the runtime-file edits were compared as ASTs with docstrings stripped; the claimed
"run from `code/`" convention was tested against the code's path resolution.

---

## 1. Gates and regression surface

| Check | Result |
|---|---|
| `python verify.py` | **PASS** — A 109, B 109/109, D 27/19/0, E 27/45, F 27/27, G 27 in four tables, H 23, I **78/78** files |
| `pytest tests -q` | **120 passed, 4 skipped** |
| `tests/test_plan_gc.py` / `test_plan_pipeline.py` | both `全部通过` |
| Regenerate `docs/01` + `docs/00F1` in a copy | **byte-identical** (SHA-256 `F8F9…2DD5` and `F4D3…0200`) |
| Runtime-file edits (`data.py`, `_add_citations.py`) | AST identical to `31dc322` after stripping docstrings → comment/docstring-only |
| Test edits (`test_doc_tools`, `test_producer_gc`, `test_regressions_extra`) | diffs are translated fixtures/messages/docstrings; assertions unchanged |
| MANIFEST | 78 entries = 70 previous + the eight new configs; 0 missing/hash/unlisted |
| Language | 0 Chinese lines in `docs/01`/`00F1` explanations and in the prose of `00/02/03/04/README`; Chinese remains only in verbatim code excerpts and operator-facing runtime strings, as the README states |

---

## 2. The nine findings from the round-4 report

| ID | Claimed fix | Independent result |
|---|---|---|
| F-01 | docs/02 110 → 120 | **Fixed** — L18 and L418 both say 120 / 4; `probe_doc_refs.py` reports only `(120, 4)` in all four documents |
| F-02 | README “five gates” → four | **Fixed** — README L23 says four; docs/02 §5.2 defines exactly G1a/G1b/G1c/G2 |
| F-03 | dead-parameter number | **Fixed** — docs/02 §0/§8 use 338,196,736 (67.0786 %); `docs/00F1` now contains only that value (the old 338,120,704 remains solely in the historical FIX_LOG) |
| F-04 | xPos frequency formula | **Fixed in docs, code untouched** — docs/03 L83–85 and docs/04 L214–221 state `10000^{−i/(K/2−1)}` and quote `linspace`; the code still uses `linspace`, so checkpoint behaviour is unchanged |
| F-05 | missing v22 configs / mixed paths | **Fixed for the files** — `configs/tasks/{v22_a1,v22_a2,v22_b,v22_p6}.json` and `plan_v22_{a1,a2,b,p6}.json` exist; all four `--dry` commands exit 0 from `code/`; no non-`configs/` `tasks/…` reference remains; the doc’s B plan and A1 task JSON blocks equal the shipped files |
| F-06 | plan arithmetic | **Fixed** — A1 7,629 + A2 3,815 + B 57,983 (30,518/19,836/7,629) + P6 1,526 = **70,953**; four one/three-stage plans; docs table and B JSON agree; B boundary LRs are 1.4897e-5 and 3.1851e-6 |
| F-07 | Δ_ctx renumbering | **Fixed** — docs/02 §5.3 now states `_token_ce(model, x[:, -ctx:], …)` uses offset 0 and what Δ_ctx isolates |
| F-08 | 8-bit AdamW claim | **Fixed** — docs/04 §10 distinguishes the v21 task setting from the code default (`optim=None` → `adamw_torch`); v22 configs omit `optim`, and the dry-run cmd has no `--optim` |
| F-09 | plan_version | **Fixed** — docs and all four plans use `plan_version: 3` |

**Document conditions.**
- **docs/03 historical numbers** — the 100M/143M/272M rows and 10.23B/9.81B token counts are now
  explicitly marked first-draft records that cannot be re-derived from the snapshot; the 0.5B row,
  parameter counts and 59 tokens/non-zero parameter ratio are the re-measured values.
- **docs/04 xPos + optimizer** — both addressed (F-04, F-08).

**Minor numeric imprecision (P4).** The B table’s second boundary is written `≈3.17e-6`; the
executed `Plan.lr_at(50,354)` is **3.1851e-6** (3.19e-6 to two significant figures). The `≈`
qualifier makes this a rounding slip, not a functional claim.

**Minor (P4).** `FIX_LOG` §F-04 says both docs note the `K=2` single-step edge; `docs/04` does,
`docs/03` does not, and its `i/(key_dim/2 − 1)` formula divides by zero at `K=2`. The current model
has `K=64`, so this is an edge-case documentation gap, not a model claim.

---

## 3. New/remaining finding: docs/02 executable-path claim (F-10, P1)

**Claim in the document.** “the commands can be copied and run directly **from `code/`**” (L5) and
“All commands in this document run from `code/`” (L78).

**What the code does.** `run_task.py` forwards `cfg["model_dir"]`/`output_dir` unchanged;
`train.py` does `Path(args.model_dir)`; `eval_holdout.py` passes `args.model` raw to
`from_pretrained` and rebases only `--val-glob`/`--out` against `ROOT = code/`. All are
working-directory-relative.

**Executed result from `code/`.**

```
Path('checkpoints/retnet_500m_v21_export').exists()  -> False
Path('data_cache/val_pack').exists()                -> False
eval_holdout.ROOT                                   -> ...\20261024_Submit_pre-audit\code
python scripts/eval_holdout.py --model checkpoints/retnet_500m_v21_export \
    --val-glob "data_cache/val_pack/*.npy" --device cpu --max-tokens 32
    -> OSError: checkpoints/retnet_500m_v21_export is not a local folder …
```

The training command has the same defect: from `code/`, `run_task.py` prints
`--model_dir checkpoints/retnet_500m_v21_export`, which `train.py` resolves under `code/`.
There is **no single working directory** that makes both path families resolve: the `plan` fields
need `../configs/tasks/` (i.e. cwd `code/`), while `checkpoints/`, `data_cache/` and `logs/` are
repository-root-relative. The `cd code` lines in §2/§5.3/§5.4 also contradict the new
“all commands run from `code/`” note: run literally from `code/`, `cd code` fails.

**Why the `--dry` check did not catch it.** `--dry` validates the config schema and prints argv; it
does not resolve the model/data paths. F-05’s acceptance (the command exits 0) is therefore met
while the actual A1/eval commands still cannot start.

**Fix predicate.** Pick one working directory and make every path resolve from it: either use the
repository root and drop the `../configs/tasks` prefix (configs under `configs/tasks`, commands
`python code/run_task.py --config configs/tasks/v22_a1.json`), or keep `code/` and change every
`model_dir`/`output_dir`/`data_dir`/`val_dir`/`--model`/`--val-glob`/`--out` to `../checkpoints`,
`../data_cache`, `../logs`; then show a path-existence check for every path in the printed command.
Remove the redundant `cd code` lines.

**Minor (P4).** `configs/tasks/v21_resume.json` still has `"plan": "tasks/plan_ddp2.json"`, while
docs/02 L81 calls `configs/tasks` the single location for the historical configs too. It is labelled
“comparison”, and `configs/tasks/plan_ddp2.json` exists; fix the field or state that the historical
configs are not runnable.

---

## 4. Verdicts by document

| Document | Verdict | Basis |
|---|---|---|
| `docs/01_function_reference.md` | **PASS** | regenerated byte-identical; 109/109; explanations English and consistent |
| `docs/00F1_fix_matrix.md` | **PASS** | regenerated byte-identical; 27/27; 45 blocks; only the measured dead-parameter number |
| `docs/00_error_table.md` | **PASS** | 27 items; four-way status consistency; measured numbers |
| `docs/03_architecture_changes.md` | **PASS** | formula corrected; historical numbers marked; live widths/heads match the checkpoint |
| `docs/04_math_and_loss.md` | **PASS** | formula corrected; optimizer qualified; §9 table reproduced exactly |
| `README.md` | **PASS** | four gates, 120 tests, configs map, exclusions/skips all correct |
| `docs/02_resume_plan_220cny.md` | **FAIL** | F-10: “run directly from `code/`” is false; the documented eval/training commands cannot resolve their model/data paths |

**Overall release decision: HOLD (documentation-only).** All nine findings and both document
conditions from the previous report are genuinely fixed, the code and generated references are
consistent, and no regression was introduced. One issue remains: the plan’s central executability
claim still fails because the run set mixes a `code/`-relative plan path with repository-root-relative
model/data paths. One mechanical path/cwd alignment (above) clears it; after that, `verify.py`, the
120-test suite and a `Path.exists()` sweep over the printed command are the re-check.

---

## 5. Reproduction

```powershell
cd 20261024_Submit_pre-audit
python verify.py
cd code
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q
C:\Tools\Miniconda3\envs\AI\python.exe tests\test_plan_gc.py
C:\Tools\Miniconda3\envs\AI\python.exe tests\test_plan_pipeline.py

# run set
foreach ($t in 'v22_a1','v22_a2','v22_b','v22_p6') {
  C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config "..\configs\tasks\$t.json" --dry
}
# documented eval command (fails on the path, not on flags)
C:\Tools\Miniconda3\envs\AI\python.exe scripts\eval_holdout.py `
  --model checkpoints/retnet_500m_v21_export --val-glob "data_cache/val_pack/*.npy" --device cpu --max-tokens 32

# regenerated-doc equality
$env:RETNET_GEN_ROOT = (Resolve-Path code).Path
$env:RETNET_GEN_OUT  = (Resolve-Path docs).Path
C:\Tools\Miniconda3\envs\AI\python.exe code\scripts\_gen_code_doc.py
C:\Tools\Miniconda3\envs\AI\python.exe code\scripts\_gen_fix_doc.py
```

*The audited tree is unchanged; the temporary generator copy was removed after the hash comparison.*
