# CODING_LOG — applied code for the approved repair + GLA-S plans

Planner, 2026-10-25 11:0x Asia/Shanghai. Scope: `CODING_CHARTER.md` §0. No cloud spend; no GPU used
(CPU verification only). The working tree is the final artifact; the snapshot/`20261024_*` trees were
not touched.

## 1. Test results (all green)

| command | result | log |
|---|---|---|
| `python -m pytest tests -q` | **66 passed, 0 failed** (56 existing + 10 integration checks) | `logs/repair_v21_planner/coding_pytest.log` |
| `python scripts/repair/plan_tests.py -q` | **8 passed, 0 failed** | `coding_plan_tests.log` |
| `python scripts/repair/plan_tests.py --slow -q` | **10 passed, 0 failed** | `coding_plan_tests_slow.log` |
| `python scripts/repair/gla_tests.py` | **18 passed, 0 failed** | `coding_gla_tests.log` |
| `python scripts/repair/gla_train_patch.py --selftest` | **OK** (absolute LR groups, no-kwargs freeze callback, GateStatCheck relative bound, rung env LRs) | `coding_selftest.log` |

## 2. Files changed / added

`git diff --stat` (tracked):
```
 retnet_hf/modeling_retnet.py |  41 ++++++++-
 retnet_hf/plan.py            |  11 ++-
 retnet_hf/train.py           | 193 +++++++++++++++++++++++++++++++++++++++++--
 3 files changed, 233 insertions(+), 12 deletions(-)
```
New files: `retnet_hf/gla_kernel.py`, `retnet_hf/gla_train_patch.py` (byte-identical copies of the
`scripts/repair/` modules, sha256 matches), `tasks/*.json` (15 files), `tests/test_plan_integration.py`.

### `retnet_hf/train.py`
* P0: top-level `import json, os, torch.distributed as dist`; `_preflight` accepts a
  `surgery_manifest.json` (verifies `total_params`, every `declared_zero` 2-D region is bit-zero,
  every `declared_zero_1d` slice is bit-zero, `nonzero_at_rest`; `dead_shell` kind requires
  `RETNET_ALLOW_DEAD_SHELL=1`; revived prints the planned "declared-zero …, live … — expected to wake
  to 100 % by step 5" line). Without a manifest the old `ratio < 0.95` rejection is unchanged.
* P2: `GammaGuard(TrainerCallback)` clamps `msr.gamma` to `[0.05, 1-1e-6]` every step and logs
  min/p50/max + live ratio on eval.
* P3: `_slab_specs()` (1,920 slabs, identical to `scripts/repair/plan_verify.py::_slab_specs`) and
  `SlabAudit(TrainerCallback)` — dead-slab count on every rank at steps 1/5/100 and every eval,
  `dist.all_reduce(MAX)`, rank-0 log, and on any dead slab at step ≥5:
  `dist.destroy_process_group()` (if initialized) + `os._exit(3)` on all ranks.
* P8.2: GLA-aware load — for a checkpoint whose `config.json` has `gla_rank>0`,
  `from_pretrained(model_dir, dtype=torch.bfloat16)` → `reload_gates_fp32` (exact fp32 gate tensors
  from the safetensors file) → step-1 asserts core `bf16` / gates `fp32` / gate count; the repair
  checkpoint path (`gla_rank=0`) keeps the original `from_pretrained(model_dir)` call byte-for-byte.
  `CompileSafeTrainer.create_optimizer` uses `_gla_groups` (from
  `gla_train_patch.build_param_groups`, gate `lr_abs`, wd=0) when set. After trainer construction:
  `create_optimizer()` + `apply_lr_abs(plan_lr)` + `print_group_lrs` + `pre_spend_lr_check` +
  `GateStatCheck(steps=(152,305))` + optional `FreezeCoreUntil(GLA_FREEZE_STEPS)` callbacks. GLA runs
  use `lr_scheduler_type="constant"`, `warmup_steps=0` — the plan callback owns the LR.
* P2/P3 callbacks are attached on **all** runs (repair and GLA).

### `retnet_hf/plan.py`
P8.3: `_set_lr` now calls `gla_train_patch.apply_lr_abs(opt, lr)`: groups carrying `lr_abs` keep it
(GLA gate / frozen core), all other groups get exactly `plan.lr_at(step)` as before. The fallback is
`except ImportError` **only** (module missing on a pure repair tree); any other error surfaces instead
of silently training gates at the plan LR.

### `retnet_hf/modeling_retnet.py`
P8.1: `RetNetHFConfig` gains `gla_rank`, `gla_groups`, `gla_layers`; `MultiScaleRetention.__init__`
takes `layer_idx` and, when `gla_rank>0` and the layer is selected (`gla_layers` = "all" / list / None),
creates `self.gate = HeadGate(...)` (registered submodule, fp32 params, function-preserving init);
`forward` routes `mode="chunkwise"` through `gla_chunkwise` when a gate exists; recurrent/parallel keep
the scalar-gamma kernel (training-only scope, per plan). `_init_weights` skips gate parameters instead
of zeroing `gate.w2.bias`, then re-applies `init_gate_from_gamma` (`W2=0`, `b=log γ`). With
`gla_rank=0` there is no gate module, no `.gate.` state-dict key, and the forward dispatch is the
original one.

### `retnet_hf/gla_kernel.py`, `retnet_hf/gla_train_patch.py`
Byte-identical copies of `scripts/repair/gla_kernel.py` / `gla_train_patch.py` (sha256 verified:
`5877248b…` / `4668619c…`). `gla_train_patch.py` was extended before copying: self-contained
`_kernel_cls()`/`_gate_classes()` (works both as `retnet_hf.*` and `scripts.repair.*`),
`reload_gates_fp32()` exact fp32 gate reload, native `load_model_for_gla()`, `pin_gates_fp32` /
`assert_gates_fp32` implemented without `scripts` imports.

### `scripts/repair/gla_convert.py`
`attach_gates` now assigns `msr.gate = gate` (P8.1 leaves a `gate` placeholder attribute; `add_module`
would raise). Used by conversion/tests; the P8.2 training path uses the identical `HeadGate` class.

## 3. Task/plan JSONs (15 files, exact content from PLAN §6.4/§8.8 + GLA_PLAN §4/§7)

`tasks/repair_v21_r1.json`, `repair_v21_r2.json`, `repair_p05_rev.json`, `repair_p05_ctl.json`,
`plan_repair_r1.json` (14,000 + 40,000), `plan_repair_r2.json` (22,000 + 5,000), `plan_p05.json`
(2,000), `gla_probe.json`, `gla_r1.json`, `gla_r2.json`, `gla_r3.json`, `plan_gla_probe.json` (100),
`plan_gla_r1.json`, `plan_gla_r2.json`, `plan_gla_r3.json` (763 each). All load through
`run_task.load_config` and `plan.py::parse_plan`; integration test asserts sums
**81,000 repair + 2×2,000 P0.5 = 85,000** and **3×763 = 2,289** GLA.

## 4. Integration tests (`tests/test_plan_integration.py`, 8 checks)

1. `from retnet_hf.gla_kernel import HeadGate` works; `RetNetHFConfig(gla_rank=8)` builds and registers
   gates (2 gates, 6 state-dict keys, fp32).
2. `gla_rank=0`: no `.gate.` params/keys; forward equals a state-copied model; monkeypatched
   `gla_chunkwise` that raises is **never called** (branch not taken) and logits unchanged.
3. GLA init identity: fp32 `max|Δlogits| ≤ 1e-4` and bf16 criterion-loss `|Δ| ≤ 0.005` on real-shaped
   tiny checkpoints (fast kernel).
4. `_preflight`: accepts a revived manifest; accepts dead-shell only with `RETNET_ALLOW_DEAD_SHELL=1`;
   rejects a bad normal checkpoint (ratio<0.95, planned message) and dead-shell without env.
5. `plan.py::_set_lr`: core `lr_abs=0` → 0, gate `lr_abs=2e-4` → 2e-4, plain group → `plan.lr_at`.
6. `SlabAudit` runs on a tiny model, binds it, `_sync` no-op single-rank (no KeyError); slab count 1,920.
7. All task/plan JSONs parse; step sums match the 85,000 / 4,000 / 3×763 budget.
8. `load_model_for_gla` after bf16 load: core bf16, gates fp32, `assert_gates_fp32` count > 0; the
   assert rejects a bf16 gate.

## 5. Final hashes (sha256, full; also `logs/repair_v21_planner/coding_hashes.txt`)

```
retnet_hf/train.py  efd8b5e85ad520c3c3ca8d642f897a96503d5e9ccaf89ffc98edacdb9cafa7e1  44859 B
retnet_hf/plan.py  ba4100c3a5f5a3df15f51976ce8ebc3bd908be4cba9140789143000afd6c52b0  24880 B
retnet_hf/modeling_retnet.py  6df46ea46af27f2c341947f2a28c345424fc09ff4409f15bdc0f19b6d85eb9f2  37261 B
retnet_hf/gla_kernel.py  ffea43ee55f62d43755d157625063bbe8706e0f516dc62e2e15359df71ec0074  9311 B
retnet_hf/gla_train_patch.py  d160d8ea0854eceb0d975509bcea8e3503591b938844d5e1b8cd46d4d0bf2169  19012 B
scripts/repair/gla_kernel.py  ffea43ee55f62d43755d157625063bbe8706e0f516dc62e2e15359df71ec0074  9311 B
scripts/repair/gla_train_patch.py  d160d8ea0854eceb0d975509bcea8e3503591b938844d5e1b8cd46d4d0bf2169  19012 B
scripts/repair/gla_convert.py  5124faec6071ea4558108f30d9f5e2052cf1f429070a9d18bcb58da0f2458a4f  9136 B
scripts/repair/plan_eval.py  51f15b2664395cf359659732aae361a1351c3c2587ad65be8e3ea25c111a1cfb  14138 B
scripts/repair/plan_tests.py  35c7f5cd612cfc19aa348c4d272ba5ad9456de96dbd1542b1d8479a25ba984e1  10447 B
tasks/plan_gla_r3.json  261ac4447369936f2140d832052b97f0d4d1b9f86a3f5dfdef753bb41d298b37  380 B
tests/test_plan_integration.py  bdfab3eaf6f3c2fc7e790821939164b9c416157d861e0ffeac2a732b1a121a2d  12655 B
```
Lead to pin them in `CODE_BASE.md` (Lead-owned per charter §2).

## 6. Notes, minimal choices, and one doc inconsistency

* **Slab count:** the applied in-training `SlabAudit` and the offline G0.4 audit agree at **1,920
  slabs** (`scripts/repair/plan_verify.py::_slab_specs` re-derived: 20 × (4×22 + 2×3 + 2)). The
  "1,280 slabs" wording in `FULL_TRAINING_PLAN.md` is stale (older slab set) and should read 1,920;
  that doc is Lead-owned, so it is left untouched and flagged here.
* **GLA depth selection:** `gla_layers` is honoured per `MultiScaleRetention(layer_idx)`; the priced
  plan uses `"all"`. Partial-depth variants only need a different `gla_layers` list — no code change.
* **Recurrent/parallel GLA paths** intentionally stay scalar (P8.1's documented training-only scope);
  GC4/export labels remain as in `GLA_PLAN.md`.
* **GLA scheduler:** constant scheduler in GLA runs because the plan callback sets every group LR each
  step (HF cosine would otherwise interact with `lr_abs`); repair runs keep
  `cosine_with_min_lr` exactly as before.
* `scripts/repair/gla_tests.py` imports the canonical `retnet_hf.gla_kernel.HeadGate` class first;
  `_gate_classes()` treats both file copies as the same identity so tests and the model never disagree.
* No edits to `20261024_Submit_pre-audit/**` or `20261024_verification/**`; no cloud spend; no GPU work.

## 7. Extra read-only verification (not required by §1, run after the suites; no code changes)

Command: `python logs/repair_v21_planner/verify_extra_paths.py` → `logs/repair_v21_planner/coding_verify_extra.json`.

**Verified:**
* **P0 against the real revived checkpoint:** `_preflight(logs/repair_v21_planner/revived)` prints
  `live params 296,510,377/504,179,896 = 58.81%` and accepts the manifest
  (`declared-zero 207,618,048 (41.18%)`, `live … — expected to wake to 100% by step 5`); the
  manifest's `nonzero_at_rest` equals the recomputed live count exactly (296,510,377). The same
  manifest with `kind="dead_shell"` is rejected without `RETNET_ALLOW_DEAD_SHELL=1` (planned message)
  and accepted with it (planned control-arm line). Real tensor names/rows from the manifest validated
  against the loaded model (zero regions are bit-zero, 1-D slices are bit-zero).
* **P2 `GammaGuard`** on a model with parameter `gamma`: out-of-range values 0.01 / 0.9999999 are
  clamped to 0.05 / 0.999998987 on `on_step_end`; `on_evaluate` prints
  `min/p50/max/live` (observed `live=99.75%` for a tiny model).
* **P3 slab set:** `_slab_specs()` = **1,920** slabs, identical to
  `scripts/repair/plan_verify.py::_slab_specs` (20 × (4×22 + 2×3 + 2)).

**Not verified in this pass (accepted-risk list for the reviewers / execution-time gates):**
1. **P8.2 on the real 504 M GLA checkpoint** — only tiny converted checkpoints are loaded locally.
   The real conversion runs on the instance as GLA Step 3 and is gated by GC0a/GC0b; the step-1
   dtype asserts are the guard.
2. **P3 `os._exit(3)` path at step ≥5** — deliberately terminates the process; only `_sync`/`_check`
   and step-1 logging are unit-exercised. The real liveness check runs on the instance at steps
   1/5/100 and every eval (offline G0.4 audit = `plan_verify.py audit`).
3. **P8.4 `GLA_FREEZE_STEPS` branch inside train.py** — the callback class is unit-tested (T10), but
   train.py only wires it if the env var is set; the rung-by-rung design instead uses `core lr_abs=0`
   (R1), so the branch is optional and not exercised in the default path.
4. **2-rank DDP** — no GPU/paid instance: the all-reduce/exit path is not exercised on 2 ranks (paid
   smoke; stated in the plan as such).
5. **`transformers` optimizer-factory signature** — `create_optimizer` calls
   `get_optimizer_cls_and_kwargs(self.args, self.model)` with a `TypeError` fallback to the
   one-argument form; local transformers 4.57 is the same version pinned for the instance, but the
   exact 8-bit optimizer construction is only exercised on a real GLA run.
6. **Pure-repair `except ImportError` fallback** in `plan.py` — `retnet_hf/gla_train_patch.py` exists
   in the tree, so the fallback branch is dormant (2 lines; intentional).
7. **Task JSON paths** (`model_dir`, `data_dir`, `plan`) are parser-validated only; existence is the
   data-staging step on the instance. `core_lr`/`gate_lr` keys in GLA task JSONs are documentation —
   the effective values come from `GLA_CORE_LR`/`GLA_GATE_LR` (Steps 4–6 export them; env wins).

## 8. Post-review fixes (B-r1 C1/C2/C4 + B-CODING-1 + evaluator GLA pin)

All closed in code/tests; the tree is re-tested (65 pytest / 8+10 plan_tests / 18 gla_tests / selftest OK).

* **B-CODING-1 (blocking) — `gla_convert.check()` was vacuous.** On the patched tree a converted dir's
  config carries `gla_rank`, so `from_pretrained(<gla dir>)` built gates and the check compared
  GLA-vs-GLA (clean printed 0.0, corrupted gates still passed). Fixed: the reference is now an
  **explicit scalar model** (`RetNetHFConfig.from_pretrained(dir)` with `gla_rank=0, gla_groups=1,
  gla_layers=None`), both models run `mode="chunkwise"`/`chunk_size=128`, and ids come from
  `base.config.vocab_size` (no hardcoded 20,000 → smaller-vocab checkpoints no longer IndexError).
  New test `T16` (`gla_tests.py`): clean conversion passes with `max|Δ| ≤ 1e-4`, and a copy with one
  corrupted gate value **fails** with a true delta >1e-4 (so GC0a is a real gate).
* **Evaluator GLA pin (Lead-found gap).** `scripts/repair/plan_eval.py::_load` now detects
  `gla_rank>0` from the converted config and calls
  `gla_train_patch.reload_gates_fp32` → `pin_gates_fp32` → `assert_gates_fp32` **before** moving the
  model to the device, so GC0b/GC2/GC3 probes measure the trained fp32-gate function, not a bf16-gate
  cast. Integration test 9 (`test_plan_eval_load_pins_gates`) converts a tiny checkpoint and asserts
  `plan_eval._load` returns core bf16 + fp32 gates.
* **B C1 — `SlabAudit._dead` on non-500M weights.** Row slices can be empty when a model's rows are
  shorter than the 20-layer/1408-row slab spec; added `if sub.numel() == 0: continue`. Integration
  test 6 now does a real tiny-model forward/backward before `_dead`, so it is not vacuous; it also
  asserts no exception on the empty-slice path.
* **B C2 — GLA core weight decay.** `build_param_groups` now puts **1-D core params (msr.gamma, norm
  scales, growth gammas) in a separate `wd=0` group** and keeps `wd` only on ≥2-D core params,
  preserving the repair plan's `--no_decay_1d` default on the GLA ladder. Groups carry stable
  `gla_role` markers (`core_decay` / `core_no_decay` / `gate`); `pre_spend_lr_check`, `freeze_core`
  and the tests identify groups by role (not `weight_decay==0`), and `freeze_core` also zeroes
  `lr_abs` (restoring it on unfreeze) since `apply_lr_abs` prefers absolute LRs. Tests T9/T14 assert
  the role→LR/wd table.
* **B/Lead C4 docs.** `modeling_retnet.py`: `gla_layers=None` is documented as **all layers** (matches
  the code; explicit lists restrict). `gla_kernel.py` header now states **chunkwise-only** scope
  (recurrent/parallel stay scalar; export is training/chunkwise-eval only, GC4). `reload_gates_fp32`
  docstring notes the load-before-pin exactness on transformers 4.57.6.
* **Lead's early notes** are also in: `plan.py::_set_lr` fallback narrowed to `except ImportError`
  (GLA bugs fail loudly); `PreSpendLRCheck` callback asserts effective per-group LRs at **steps
  1/3/764** (integration test 5 covers pass + wrong-env failure), in addition to the construction-time
  `pre_spend_lr_check`; `gla_layers=None` code/comment aligned.
* Test-hygiene: T12/T15/T16 use per-PID scratch dirs and mmap-safe tensor clones (Windows cannot
  rewrite a mapped safetensors file); the vacuous-check test runs last.

## 9. B-A1 fix (ctx-ablation P=512 arm was off-protocol) + A's non-blocking items

**B-A1 (blocking, instrumentation) — fixed and measured.** `plan_eval.py`'s P=512 arm had drifted to
`forward(x[1280:], offset=1280)` (768-token pass / **512** tokens of context) instead of PLAN §4.4's
`forward(x[1536:], offset=1536)` (**512**-token pass / **256** tokens of context). The slice start is
now a unit-testable helper `ctx512_arm_start(cut) = cut - 256`. Re-measured on the real
`checkpoints/retnet_500m_v21_export` (bf16, 2 windows/file, 4,096 tok/file):

| file | delta_ablate | delta_marginal (fixed) | published |
|---|---:|---:|---:|
| chinese_fineweb_edu_v2 | **+0.2539** | **−0.0133** | +0.255 / −0.0127 (old arm gave ≈−0.0011) |
| wikipedia_zh | **+0.1996** | **+0.0189** | +0.199 / +0.0182 |

Validation rows `|T_ctx − T_full|` = 2.4e-4 / 2.4e-3 (≤5e-3). This restores the C-T1 and GLA GC3
marginal gate to the approved metric.
`scripts/repair/plan_tests.py::test_ctx_metrics_match_published_baseline` is tightened: CFE
`delta_marginal ∈ [−0.020, −0.006]` **and** wiki `∈ [+0.011, +0.026]` (previously a ±0.03 sanity box);
the slow run now evaluates both files and still passes 10/10. New pytest check
`test_ctx_marginal_arm_geometry` pins the arm: `cut=1792 → start=1536`, pass length 512, context 256
(pytest total now **66**).

**A non-blocking items:** `tasks/plan_gla_r3.json` plan `lr` aligned to 5e-6 (it was 2e-6; `lr_abs`
owns the actual group LRs either way). `PLAN.md` Appendix A P2 text now shows the applied
`GammaGuard(model)` constructor (transformers 4.57 callbacks receive no `model` kwarg, so the model is
bound explicitly; the applied class stores `self.model`).
