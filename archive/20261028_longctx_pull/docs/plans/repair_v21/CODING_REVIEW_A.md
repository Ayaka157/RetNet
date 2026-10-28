# CODING_REVIEW_A — independent audit of the applied repair + GLA-S code

Reviewer A, 2026-10-25. Scope: `CODING_CHARTER.md` §0/§1 against the working tree (clean `f378a1d` +
applied `retnet_hf/*` patches, `retnet_hf/gla_*.py` copies, 15 `tasks/*.json`,
`tests/test_plan_integration.py`). No cloud spend; GPU/CPU local only. Independence kept: I have not
read `CODING_REVIEW_B.md`.

**VERDICT: A FINAL: APPROVE (coding).** The single blocking finding B-A1 (a context-arm
off-by-256 in `plan_eval.py`) is fixed, re-measured and regression-tested by me; the earlier
non-blocking items N1/N2/N3/N4 are closed or acknowledged. All charter §1 checks pass on the final
hashes. No cloud spend; GPU/CPU local only. Independence kept: I have not read `CODING_REVIEW_B.md`.

## 1. Charter §1 acceptance — run by me on the final hashes (`train.py efd8b5e8`, `plan.py ba4100c3`,
`modeling_retnet.py 6df46ea4`, `gla_kernel ffea43ee`, `gla_train_patch d160d8ea`, `gla_convert
5124faec`, `plan_eval 27543b3a`, `test_plan_integration 49cf65da`)

| check | result |
|---|---|
| `python -m pytest tests -q` | **65 passed, 0 failed** (10.2 s) — 56 existing + 9 integration incl. `test_plan_eval_load_pins_gates` |
| `plan_tests.py -q` / `--slow -q` | **8 passed / 10 passed**, 0 failed |
| `gla_tests.py` | **18 passed**, 0 failed |
| `gla_train_patch.py --selftest` | **OK** (absolute LR groups, no-kwargs freeze callback, GateStatCheck relative bound, rung env LRs) |
| `gla_rank=0` repair path | **bit-identical to clean `f378a1d`** — both `parallel` and `chunkwise`, real `v21_export` 504M, same ids: `max|Δlogits| = 0.000e+00`, state-dict SHA-256 equal, clean vs patched packages from separate processes (my script `verify_a_code_identity.py`) |
| GLA conversion at init | **function-preserving** on the real 504M converted checkpoint: fp32 `max|Δlogits|` ≤1e-4 (real `gla_convert --check`: **1.526e-05**); bf16 training path (from_pretrained bf16 + `reload_gates_fp32`) criterion |Δloss| ≤0.005 on 2 real files |
| gate registered/fp32/wd=0 | 20 gates, **229,240** params, all fp32; 60 gate keys in `model.safetensors` (425 file keys); 3 optimizer groups: `core_decay` wd 0.1 / `core_no_decay` wd 0 / `gate` wd 0 with `lr_abs` 0/0/2e-4 (`gla_train_patch.build_param_groups`) |
| `plan.py::_set_lr` honours `lr_abs` | `apply_lr_abs`: core 0, gate 2e-4, plain group = `plan.lr_at(step)`; fallback is `except ImportError` only |
| `_preflight` | real **revived** manifest accepted (58.81 % live, declared-zero 41.18 %, planned "wake to 100 % by step 5" line); real **dead-shell** manifest rejected without `RETNET_ALLOW_DEAD_SHELL`, accepted with it (control-arm line); normal bad checkpoint rejected (32.92 % live, planned message); manifest/model mismatch rejected; 1-D zero slices and 2-D zero regions checked bit-exactly |
| `SlabAudit` | binds model at construction; `_dead` no KeyError on the real model; `_sync` single-rank no-op; `os._exit(3)` fires at step≥5 with a dead slab (subprocess rc=3); **`_slab_specs()` = 1,920 == `plan_verify.py::_slab_specs`** (list-identical) |
| task/plan JSONs | all 15 parse through `run_task.load_config` + `plan.py::parse_plan`; sums **54,000 + 27,000 + 2×2,000 = 85,000**, **3×763 = 2,289**, probe plan = 100; exact-content check vs PLAN §6.4/§8.8 and GLA_PLAN §4/§7 except N1 |
| corrupted-gate / load-drop GC0a regression | real converted copy with one `w2.bias` corrupted → `--check` prints **max|dlogits| = 6.813e-02**, `pass=False`, CLI exit ≠0; gate tensors removed → load/check rejected (assert); clean copy passes with the true 1.526e-05 (the old GLA-vs-GLA vacuity is gone) |
| Step-0p copies / snapshots | `retnet_hf/gla_kernel.py` and `retnet_hf/gla_train_patch.py` are byte-identical to `scripts/repair/` (sha256); tracked modifications are exactly the 3 `retnet_hf` files; no tracked changes under `20261024_Submit_pre-audit/**` or `20261024_verification/**`; untracked paths are expected artifacts or pre-existing verification docs |

Additional static checks (all pass): P0/P2/P3/P8.1/P8.2/P8.3 literals from PLAN Appendix A and the
GLA plan are present; callbacks registered for all runs; `create_optimizer` uses `_gla_groups`;
`plan_eval._load` pins GLA gates fp32 (Lead-found gap, verified by reading the code and by the new
integration test). Evidence scripts: `scripts/repair/verify_a_code_{identity,tasks,callbacks,gla_real,
convertcheck,static,reload}.py` (all outputs reproduced in this review).

## 2. B-A1 — FIXED and verified by me (was blocking)

**B-A1 (resolved) — `plan_eval.py` ctx-ablation P=512 arm.** The old code used
`xb[:, cut - 512:]` / `offset=cut - 512` (768-token pass = 512 tokens of context), which gave
`delta_marginal` CFE −0.00106 / wiki +0.00395 and did not reproduce the published baseline.
**Fix landed** (`scripts/repair/plan_eval.py` sha256 `51f15b2664395cf3…`, 14,138 B): the arm start is
now the unit-testable helper `ctx512_arm_start(cut) = cut − 256` → `forward(x[1536:], offset=1536)`
on seq 2048 = **512-token pass with 256 tokens of context**, exactly PLAN.md §4.4.
My independent re-measurement with the fixed evaluator (`v21_export` bf16, 2 windows/file, `eval_file`):

| file | delta_ablate | delta_marginal (fixed) | published | old (broken) arm |
|---|---:|---:|---:|---:|
| chinese_fineweb_edu_v2 | +0.25432 | **−0.0153** | +0.255 / −0.0127 | −0.00106 |
| wikipedia_zh | +0.19840 | **+0.0181** | +0.199 / +0.0182 | +0.00395 |

Validation `|T_ctx−T_full|` 1.9e-3/2.1e-3 bf16 (≤5e-3). `ctx512_arm_start(1792) = 1536` ✓.
**Tests tightened:** `plan_tests.py::test_ctx_metrics_match_published_baseline` now requires CFE
`delta_marginal ∈ [−0.020, −0.006]` **and** wiki `∈ [+0.011, +0.026]`; the old arm's −0.001 would
fail. New pytest `tests/test_plan_integration.py::test_ctx_marginal_arm_geometry` (line 244) asserts
cut=1792 → start=1536, pass 512, context 256. Re-ran: `plan_tests --slow -q` **10/10**, full
`pytest tests -q` **66 passed**. B-A1 is closed; the C-T1/GC3 marginal gate is back on the approved
metric.

## 3. Non-blocking findings / drift (all fixed or acknowledged; no gate impact)

- **N1 — CLOSED.** `tasks/plan_gla_r3.json` plan `lr` aligned to {peak: 5e-6, min: 5e-6} (matches
  GLA_PLAN §7 wording; `lr_abs` still owns the effective group LR).
- **N2 — CLOSED.** PLAN Appendix A P2 now shows the applied `GammaGuard(model)` constructor (4.57
  callbacks receive no model kwarg; model bound explicitly).
- **N3 — CLOSED (Lead-owned docs).** The stale "1,280 slabs" wording is fixed to **1,920** in
  FULL_TRAINING_PLAN/PLAN/CONSENSUS; applied audit and `plan_verify.py` agree at 1,920.
- **N4 — CLOSED.** `plan_eval` docstring/comment now state the arm explicitly ("512-token pass,
  256-token context") and the arm start is a tested helper.
- **N5 — CLOSED by this audit (informational).** CODING_LOG §7 residual item "P8.2 on the real 504 M
  GLA checkpoint not verified" is covered here: real conversion path verified (425 file keys/60 gate,
  229,240 fp32 gates, init b=log γ, fp32 identity, bf16 loss, group/LR asserts, corrupted-check
  regression).
- **N6 — measurement note (not a defect).** My 2-window `delta_marginal` values (−0.0153/+0.0181)
  differ slightly from the planner's 2×4096-token run (−0.0133/+0.0189) because of the window/batch
  settings; both are inside the tightened baselines and the planner's own numbers are consistent with
  the published baseline. No action.

## 4. What I verified myself / what I could not

**Verified with commands/output:** all charter acceptance runs (copy above); clean-`f378a1d` vs patched
identity in separate processes (parallel + chunkwise, real 504M, bit-equal logits + equal state-dict
hash); real converted-checkpoint pipeline (convert → from_pretrained → reload/pin → identity/loss →
groups/LR → check/corrupted-check/load-drop); P0 on the real revived + dead-shell manifests and the
real 504M models; P2 clamp/log; P3 slab set equality + exit(3) subprocess; 15 task/plan JSONs and their
sums; static patch-literal checks against the plan blocks; Step-0p copy hashes; git status/snapshot
cleanliness; `plan_eval` ctx-metric reproduction (B-A1 numbers above).

**Could not verify locally:** 2-rank DDP all-reduce/exit path (paid-instance smoke, stated in plan);
the actual GLA training step dynamics (needs data staging + GPU, P0/GC0 probes own it); on-target
compiled step time (GC0c gate at execution). No cloud spend; GPU used only for local inference audits.

## 5. Sign-off

**Reviewer A: A FINAL: APPROVE (coding).** Signed on the final tree, verified by me on 2026-10-25:
`retnet_hf/train.py efd8b5e85ad520c3…` (44,859 B), `retnet_hf/plan.py ba4100c3a5f5a3df…` (24,880 B),
`retnet_hf/modeling_retnet.py 6df46ea46af27f2c…` (37,261 B), `retnet_hf/gla_kernel.py
ffea43ee55f62d43…` (9,311 B), `retnet_hf/gla_train_patch.py d160d8ea0854eceb…` (19,012 B),
`scripts/repair/plan_eval.py 51f15b2664395cf3…` (14,138 B), `scripts/repair/plan_tests.py
35c7f5cd612cfc19…` (10,447 B), `scripts/repair/gla_convert.py 5124faec6071ea45…` (9,136 B),
`tests/test_plan_integration.py bdfab3eaf6f3c2fc…` (12,160 B); `tasks/plan_gla_r3.json` lr aligned.
Final runs (all executed by me on this tree): `pytest tests -q` **66 passed**; `plan_tests.py -q`
**8/8** and `--slow -q` **10/10**; `gla_tests.py` **18/18**; `gla_train_patch.py --selftest` **OK**;
clean-vs-patched `gla_rank=0` bit-identical; real GLA conversion/identity/bf16-loss/groups/LR/check
audit green; snapshots untouched; no cloud spend. The tree is code-complete for the executing agent
(stage data, run P0/gates/training/GLA-S; no code patching).
