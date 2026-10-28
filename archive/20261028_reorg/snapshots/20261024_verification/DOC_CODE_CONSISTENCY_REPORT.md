# Doc–code consistency verification — `20261024_Submit_pre-audit`

**Verified tree:** `E:\Workspaces\RetNet\20261024_Submit_pre-audit`
**Branch / revision:** `fix/20261024-verification-round2` @ `31dc322`
**Scope:** the six documents (`docs/00`, `00F1`, `01`, `02`, `03`, `04`), `README.md`, and the
machine-checkable claims they make about `code/`, `configs/` and the shipped checkpoint.
**Method:** every check below was executed; no claim is accepted from `verify.py` alone.
Machine-generated documents were regenerated from source in a throwaway copy and diffed; config
commands were executed exactly as written; equations were read against the implementing lines;
the checkpoint statistics were re-measured from `model.safetensors`.
**Environment:** `C:\tools\miniconda3\envs\AI\python.exe` — Python 3.13.7, torch 2.10.0+cu128.
The audited tree was not modified (`git status -- 20261024_Submit_pre-audit` is empty).

---

## 1. Gates and structural checks

| Check | Result |
|---|---|
| `python verify.py` | **PASS** — A 109 sections, B 109/109, D 27 ids/19 refs/0 dangling, E 27 entries/45 blocks, F 27/27, G 4 tables, H 23 contracts, I 70/70 files |
| `pytest tests -q` | **120 passed, 4 skipped** |
| Regenerate `docs/01` and `docs/00F1` in a copy (`_gen_code_doc.py`, `_gen_fix_doc.py`) | **byte-identical** to the shipped files (SHA-256 equal), so the generated references are not stale |
| All 61 documented `--flags` vs code | 60 defined; `--sweep` is a false positive (it appears only inside a quoted code comment in `docs/01`) |
| 163 documented code/doc paths | 2 runtime/library paths (`output_dir/live_params.json`, `transformers/trainer.py`), 1 explicitly-future script (`scripts/build_val_pack.py`, §9 known gap), 2 absent docs/02 config files (F-05); no other stale code path |
| Documented function names (`docs/02/03/04`) | every qualified name exists in the AST (`_head_group_norm`, `_decay_mask`, `chunkwise_batched`, `cap_eval_rows`, …) |
| 17 `Papers/*.pdf` references | all present in the repository |
| Language claim (“all documents English”) | explanations and prose are English; Chinese occurs only in verbatim code excerpts, as the README states |

**Checkpoint re-measurement** (for `docs/03` §8–§9 and `docs/04` §9):

| Quantity | Measured | Document |
|---|---|---|
| total / zero / non-zero parameters | 504,179,896 / 338,196,736 (67.078584 %) / 165,983,160 | exact match |
| `gamma_new` | 41 tensors × 640, all zero | exact match |
| `beta_new` non-zero | 1,024 entries, only `blocks.18/19.norm1/norm2` (256 each) | exact match |
| `msr.gamma` | 440 values, min 0.1057 / median 0.5656 / max 0.9989 | exact match |
| live width | embedding 768 cols; `out_proj` 768 rows; q/k 768 (L0–17) / 1024 (L18–19), rows and cols; v/g/ffn0 1536/2048; out_proj/ffn2 cols 1536/2048 | exact match |
| residual stream | 768 live channels in every layer | exact match |

Gradient-dependent rows (325,421,504 dead; 24,768 unexplained; 163,840 q_proj columns) were not
re-measured — they need a real forward/backward step. Their arithmetic is internally consistent
(24,768 = 325,421,504 − 325,396,736; 12,800,000 = 338,196,736 − 325,396,736).

---

## 2. Findings

| # | Sev | Where | Claim in the docs | What the code / tree does | Evidence |
|---|---|---|---|---|---|
| F-01 | P2 | `docs/02` L17, L376 | “Test counts follow what this snapshot measured: `pytest tests -q` → **110 passed / 4 skipped**” | current tree measures **120 passed / 4 skipped**; README, docs/00 and docs/00F1 say 120 | round 3 added 10 tests (producer GC +3, doc tools +6, regressions +1); docs/02 was not updated |
| F-02 | P3 | `README.md` L23 | docs/02 contains “**five** gates” | docs/02 §5.2 says “The **four** gates” and lists G1a/G1b/G1c/G2; no fifth gate exists in the file | grep: no “G3”/fifth gate anywhere |
| F-03 | P2 | `docs/02` L348 | dead parameters **338,120,704 (67.06 %)** (labeled “first-draft spot check”) | measured **338,196,736 (67.0786 %)**; docs/00, docs/03 and docs/04 all use the measured value | contradiction with the same submission’s measured table |
| F-04 | P1 | `docs/03` L79; `docs/04` L214 | xPos frequency $\theta_{t,i}=t\cdot 10000^{-i/(K/2)}$ | code uses `torch.linspace(0,1,steps=K//2)`, i.e. exponent $i/(K/2-1)$ | K=64: last inv_freq 1.0e-4 (code) vs 1.3335e-4 (doc), max relative difference 25 % |
| F-05 | P1 | `docs/02` L5, L68, L152, L175 | “commands can be copied and run directly”; task/plan JSONs given | `configs/tasks/v22_a1.json` and `tasks/plan_v22_rescue.json` do not exist in the snapshot **or** the main repository | running the documented command: `FileNotFoundError: ..\configs\tasks\v22_a1.json`; with the JSON bodies materialized, `--dry` succeeds and prints exactly the documented switches |
| F-06 | P2 | `docs/02` §4, L152–L189 | one plan file for the staged budget (70,953 steps) | plan JSON totals **57,983** steps (= B1+B2+B3 only); A1+A2+B1 = 41,962 > `rescue_m1` 30,518 | `parse_plan` on the doc’s own JSON → 57,983; staged table → 70,953 (incl. A1 7,629, A2 3,815, P6 1,526) |
| F-07 | P2 | `docs/02` §5.3 L225–233 | Δ_ctx probe “feeds only the last 256 tokens” | code renumbers the short window from position 0 (`_token_ce(model, x[:, -c:], …)`, offset 0); the code comment cites §5.3 as defining this, but the doc never says it | `eval_holdout.py` L161–168 |
| F-08 | P3 | `docs/04` §10 L621 | “Optimizer: AdamW (8-bit, `adamw_bnb_8bit`)” | it is set by `configs/tasks/v21_resume.json`; the code default is `optim=None` → HF `adamw_torch`, and the docs/02 v22 task JSON omits `optim` | `run_task.DEFAULTS["optim"] = None`; dry-run cmd for the doc’s own task JSON has no `--optim` |
| F-09 | P4 | `docs/02` L156 | `"plan_version": 1` | `plan.py`’s own example uses `3`; the field is stored but not validated, so this is cosmetic | `plan.py` L188 |

### Notes that are **not** findings

- `--sweep` is inside a quoted docstring in `docs/01` (historical `bench_step.py` reference), not a
  documented entry-point flag.
- `scripts/build_val_pack.py` is explicitly listed as a future addition in §9; the reference is not
  a claim that the file exists.
- `logs/holdout_eval.jsonl` (docs/02 §8 source) exists in the repository.
- `docs/04` §0 `C = 128` is the checkpoint config; the v22 plan uses `chunk_size: 64` — both are
  current in their own context, and docs/03 already explains that the task JSON controls the
  runtime chunk size.
- docs/02 §0 (“not re-verified in this snapshot”) and docs/04 §9 (“re-measured on 2026-10-24”) are
  compatible: the measurement was made in the main workspace, the snapshot has no checkpoint.

---

## 3. Verdicts by document

### 3.1 `docs/01_function_reference.md` — PASS

**Claim.** One section per function/method of the 7 training-path files, code verbatim, English
explanation; 109 functions.

**Mechanism / evidence.** Regenerating from `_gen_code_doc.py` + `code/` + `doc_i18n/expl_en.json`
reproduces the shipped file byte for byte (same SHA-256); every heading’s `Lx–Ly` span matches the
source (verify.py A); AST coverage is 109/109 (B). Spot-checked explanations (`_sync_resume_state`,
`live_param_ratio`, `cap_eval_rows`, `_preflight`, `MultiScaleRetention.__init__`,
`_chunked_weighted_ce`, `_index_tables`, `_check_boundaries`) all match the code on the points
they make (4-field resume alignment; nonzero-fraction definition; eval row cap; γ domain;
`linspace` quoted verbatim; 838-token CE chunks; LRU cache; 8-window eos sampling).

**Residual risk.** A/B cover only the 7 files; `plan.py`, `control.py`, `provenance.py`,
`defaults.py`, `scripts/` and `tests/` are documented by docstrings/tests only — this scope is
written in `verify.py`’s docstring and the README, so it is a declared boundary, not a defect.

**Verdict: PASS.**

### 3.2 `docs/00F1_fix_matrix.md` — PASS

**Claim.** 27 entries, one per `docs/00` id, each with a fixed-code excerpt and ≥200-char
explanation; code blocks extracted by AST.

**Mechanism / evidence.** Regeneration (`_gen_fix_doc.py`) is byte-identical; 27/27 ids covered;
27 entries / 45 code blocks match source spans (verify.py E/F); explanations are English
(the top-of-file note and the README’s generation section are accurate).

**Verdict: PASS.**

### 3.3 `docs/00_error_table.md` + status tables — PASS

**Claim.** 27 items with status, root cause, disposition; status table identical in
`fix_status.py` / docs/01 / docs/00F1 / README; counts (7 new test files, 120 passed).

**Mechanism / evidence.** verify.py G passes in all four places; the seven named test files exist;
spot-checked statuses against code: E09 (`--add-eos` default True), E11 (refuses `add_eos=false`),
E13 (partial GC), E15 (`load_best_model_at_end=False`), E17 (`DEFAULT_SAVE_TOTAL_LIMIT=4`),
E18 (`allow_reschedule` + 1.02 LR guard), E19 (scan-time signature), E21 (`tgt_len==1` fast path),
E22 (byte-budgeted CE), N04 (eval pinned to chunkwise). `docs/00` uses the measured
338,196,736, and its “7 new test files” list matches the tree.

**Residual risk.** The table’s statuses are claims about fixes; they were audited in rounds 2–3,
not exhaustively re-audited here. verify.py G checks consistency, not truth.

**Verdict: PASS.**

### 3.4 `docs/04_math_and_loss.md` — CONDITIONAL

**Claim.** Complete mathematical model and loss: notation, forward pass, normalization, retention
(all three paths and the closed-form scan), gate/GroupNorm, FFN, CE, data layout, measured state,
training objective.

**Mechanism / evidence.** Checked line by line against the implementation:
§4.1 projections/scaling, §4.3 γ init `1−2^(−5−h)` + 440 values + `(0,1]` guard, §4.4 parallel/
recurrent/chunked formulas, §4.5 `T[h,i,j]=(γ^C)^{i−1−j}` and `diag(γ^{iC})S0`, §4.6
`GroupNorm(H,V)` + `SiLU(g)` + dropout before `out_proj`, §5 GELU MLP + optional SwiGLU, §6 tied
embedding, §7.1 wcode weights / `Σw` denominator / fp32 CE, §7.2 838 tokens and 40 chunks,
§7.3 subtract-one fused backward, §8.1/§8.2 row semantics — **all match**. §9’s weight statistics
were re-measured and match exactly (table in §1 above).

**Residual risk / condition.** **F-04**: §4.2’s frequency formula does not match the code
(`linspace(0,1,K/2)` ⇒ `i/(K/2−1)`); **F-08**: §10’s 8-bit optimizer is a task-JSON setting, not a
code default. The gradient rows in §9 were not re-measured (needs one real step).

**Condition (checkable).** Either change the §4.2 formula to `10000^{−i/(K/2−1)}` or change
`inv_freq` to the documented `arange(n)/n` form and re-check `tests/test_fast_chunkwise.py` /
`test_parallel_chunkwise_equiv.py`; and qualify §10’s optimizer sentence with “the shipped task
JSON sets `optim: adamw_bnb_8bit`; the code default is HF’s `adamw_torch`”.

**Verdict: CONDITIONAL.**

### 3.5 `docs/03_architecture_changes.md` — CONDITIONAL

**Claim.** Architecture changes vs the original RetNet, the growth generations, the chunkwise
path, xPos, GroupNorm/gating, FFN, parameter/token budget, and the measured post-growth state.

**Mechanism / evidence.** §1 `use_gla` learnable γ, §2 GrowthLayerNorm two-segment semantics,
§3 current row (20 layers / 1408 / 22 heads / 2816 FFN) against `config.json`, §4 chunkwise default
vs launcher path / `RETNET_FAST_CHUNKWISE` / `chunkwise_batched`, §6 `GroupNorm(22, 2816)` +
`F.silu`, §7 `ffn_dim=2·d_model` + SwiGLU off, §8 504,179,896 / 165,983,160 / 59 tokens-per-nonzero
(arithmetic), §9 live widths / `gamma_new` / `beta_new` / 24,768 — all match. The 15 paper
references exist.

**Residual risk / condition.** **F-04** is repeated here at L79 (same formula). The historical
generation table (100M/143M/272M rows) and the token counts (10.23B / 9.81B) are not derivable
from the shipped tree or checkpoint; they carry over from the first draft, as the README warns.

**Condition (checkable).** Fix the L79 formula together with docs/04 §4.2 (same edit); mark the
historical generation/token numbers as first-draft data facts, or cite the logs that produced them.

**Verdict: CONDITIONAL.**

### 3.6 `docs/02_resume_plan_220cny.md` — FAIL

**Claim.** “Currently executable resume plan”: the budget/steps, the four gates and two probes,
the exact plan and task JSONs, and commands that “can be copied and run directly”.

**Mechanism / evidence.** The JSON bodies are **schema-correct**: materializing them and running
`--dry` produces the documented flags (`--allow_dead_params`, `--save_total_limit 4`,
`--eval_batch_mult 2`, no `--decay_1d`); every task key is consumed by `run_task.py`; every
`eval_holdout` flag and JSONL field matches (`by_position`, `ctx_ablation.delta_ctx`, …); the
`--ctrl next-checkpoint` command exists; `tasks/v21_resume.json` exists and its `2 × 16 × 2048`
step arithmetic is right.

**But the document is not consistent with the tree:**
- **F-01** — it advertises 110 passed / 4 skipped where the snapshot measures 120 (two places);
  its own sentence says the count follows what the snapshot measured.
- **F-03** — the dead-parameter number is the superseded 338,120,704 (67.06 %) while the rest of
  the submission now carries the measured 338,196,736 (67.0786 %).
- **F-05** — the “copy and run” `--dry` command fails with `FileNotFoundError`: neither
  `configs/tasks/v22_a1.json` nor `tasks/plan_v22_rescue.json` is shipped (nor present in the main
  repository), and the doc mixes the `configs/tasks/…` path with the task JSON’s
  `"plan": "tasks/…"` path. The JSON bodies are valid but the doc never says “create these files”.
- **F-06** — the single plan file totals 57,983 steps (B only), while the staged table totals
  70,953 and A1+A2+B1 = 41,962 exceeds `rescue_m1`’s 30,518; the doc does not say the plan covers
  only B or where A1/A2/P6 get their stages.
- **F-07** — the Δ_ctx probe renumbers the short window from position 0; §5.3 does not say so,
  although the code comment cites §5.3 as the definition.

**Residual risk.** These are documentation/packaging defects; the JSON schema and code path behind
them are consistent, so the fixes are local edits (plus shipping two files).

**Verdict: FAIL.**

### 3.7 `README.md` — CONDITIONAL

**Claim.** Contents map, 27-item status, nine verify checks, 120 passed, five excluded files, four
skips, operational notes.

**Mechanism / evidence.** Everything checks out except **F-02**: the contents map says docs/02 has
“five gates”, while docs/02 has four (and only four are defined). Test count, exclusions, skips,
interpreter note, `verify.py` scope note and document-generation commands are accurate.

**Condition (checkable).** Change “five gates” to “four gates” (or add the missing fifth gate to
docs/02, but there is none).

**Verdict: CONDITIONAL.**

---

## 4. Release decision

**HOLD** — the code and the machine-generated references are consistent (verify.py A–I, byte-
identical regeneration, 120 passed), but the hand-written document set is not:

1. **docs/02** must be brought back in line (110→120; dead-param number; ship or document the
   two JSON files and unify `configs/tasks` vs `tasks`; reconcile the plan’s stage arithmetic;
   document the Δ_ctx renumbering).
2. **docs/04 §4.2 / docs/03 §5** must state the implemented xPos frequency, or the code must be
   changed to the documented form and the checkpoint behaviour re-checked.
3. **README** “five gates” → “four gates”.
4. **docs/04 §10** should qualify the 8-bit AdamW sentence as a task-JSON setting.

None of these changes the code or the tests; they are precise documentation fixes. Once they land,
`verify.py` + the 120-test suite + this report’s §1 table are the re-check.

---

## 5. Reproduction appendix

```powershell
# gates
cd 20261024_Submit_pre-audit
python verify.py
cd code && C:\tools\miniconda3\envs\AI\python.exe -m pytest tests -q

# generated-doc freshness (in a copy)
$env:RETNET_GEN_ROOT = (Resolve-Path code).Path
$env:RETNET_GEN_OUT  = (Resolve-Path docs).Path
C:\tools\miniconda3\envs\AI\python.exe code\scripts\_gen_code_doc.py
C:\tools\miniconda3\envs\AI\python.exe code\scripts\_gen_fix_doc.py
# → docs/01 and docs/00F1 SHA-256 equal to the shipped files

# docs/02 commands as written
cd code
C:\tools\miniconda3\envs\AI\python.exe run_task.py --config ..\configs\tasks\v22_a1.json --dry
# → FileNotFoundError

# docs/02 JSON bodies (schema check)
# extract the two ```json blocks from docs/02, write them to tasks/plan_v22_rescue.json
# and v22_a1.json, then:
C:\tools\miniconda3\envs\AI\python.exe code\run_task.py --config v22_a1.json --dry
# → prints the documented switches; no --optim

# checkpoint re-measurement
C:\tools\miniconda3\envs\AI\python.exe 20261024_verification\probe_doc_numerics.py
```

Probe artifacts: `20261024_verification/probe_doc_refs.py` (flags/paths/spans/counts/symbols),
`20261024_verification/probe_doc_numerics.py` (checkpoint statistics). The temporary generator copy
(`E:\r3b_gen`) and the temp config dir (`E:\r3b_doc`) were removed after measurement; the audited
tree is unchanged.
