# CODING_CHARTER — finish all code before the executing agent trains

Written by the Lead, 2026-10-25 10:25. Same team (`planner`, `reviewer-a`, `reviewer-b`), new task:
**finish all coding work** so the executing agent only has to stage data and run training. No cloud
spend; the free RTX 3070/CPU may be used for verification. Deadline **14:00**.

## 0. What "code complete" means

The working tree at `E:\Workspaces\RetNet` (clean commit `f378a1d` + delivered `scripts/repair/`)
must contain the **actual applied, tested code** for the approved plans, not patches-in-prose:

1. `retnet_hf/train.py`:
   - P0: module imports (`json`, `os`, `torch.distributed as dist`), surgery/dead-shell manifest
     acceptance in `_preflight` (exact code in `PLAN.md` Appendix A P0).
   - P2: `GammaGuard` callback (clamp γ, log stats).
   - P3: `_slab_specs()` + DDP-safe `SlabAudit(model)` with the all-reduce/`os._exit(3)` path.
   - P8.2: optimizer param groups (`build_param_groups`), `pin_gates_fp32(model)` after
     `from_pretrained(..., dtype=torch.bfloat16)` + step-1 dtype asserts, `GLA_CORE_LR`/
     `GLA_GATE_LR` env readers, pre-spend group-LR print.
   - P8.4: freeze/unfreeze callback with trainer binding (no `kw["trainer"]`).
2. `retnet_hf/plan.py`: P8.3 `_set_lr` honors `lr_abs` (via `gla_train_patch.apply_lr_abs`; groups
   without `lr_abs` keep the plan LR exactly).
3. `retnet_hf/modeling_retnet.py`: P8.1 `RetNetHFConfig` gains `gla_rank`, `gla_groups`,
   `gla_layers`; `MultiScaleRetention` creates `self.gate = HeadGate(...)` when `gla_rank>0`;
   `forward` routes `mode="chunkwise"` through `gla_chunkwise` (recurrent/parallel stay scalar);
   the gate is a registered submodule with fp32 params.
4. `retnet_hf/gla_kernel.py` + `retnet_hf/gla_train_patch.py`: copies of the delivered
   `scripts/repair/` modules (Step 0p).
5. `tasks/`: all JSONs written:
   - `repair_v21_r1.json`, `repair_v21_r2.json`, `repair_p05_rev.json`, `repair_p05_ctl.json`
   - `plan_repair_r1.json`, `plan_repair_r2.json`, `plan_p05.json`
   - `gla_probe.json`, `gla_r1.json`, `gla_r2.json`, `gla_r3.json`, `plan_gla_r1.json`,
     `plan_gla_r2.json`, `plan_gla_r3.json`
   Exact content from `PLAN.md` §6.4/§8.8 and `GLA_PLAN.md` §4/§7; validate by loading them with the
   real config/plan parsers.
6. Update `CODE_BASE.md` to the **applied patched state**: new hashes for
   `retnet_hf/train.py`, `plan.py`, `modeling_retnet.py`, plus the task JSONs; remove "Step 0p
   applies patches" from the executing-agent instructions.
7. Update `FULL_TRAINING_PLAN.md` + `EXECUTION_CHECKLIST.md`: the executing agent only stages data,
   runs P0/gates/training/GLA-S; no code patching.

## 1. Acceptance tests (all must pass locally, no cloud)

- `python -m pytest tests -q` → **56 passed** (or more with new tests, 0 failed).
- `python scripts/repair/plan_tests.py -q` → 8/8; `--slow` → **10/10**.
- `python scripts/repair/gla_tests.py` → **17/17**.
- `python scripts/repair/gla_train_patch.py --selftest` → OK.
- **Integration tests** (new `tests/test_plan_integration.py` or `scripts/repair/verify_*`):
  1. `from retnet_hf.gla_kernel import HeadGate` works; `RetNetHFConfig(gla_rank=8)` builds.
  2. `gla_rank=0` forward is bit-identical to the clean f378a1d forward (same weights, same ids).
  3. `gla_rank=8` forward at init (`W2=0`, `b=log γ`) is ≤1e-4 max|Δlogits| vs baseline (fp32,
     real tokens); bf16 criterion loss |Δ| ≤0.005.
  4. `_preflight` accepts the surgery manifest and the dead-shell manifest (env), rejects a normal
     bad checkpoint; the error messages are the planned ones.
  5. `plan.py::_set_lr` honors `lr_abs` (core 0, gates 2e-4) and leaves groups without `lr_abs` at
     the plan LR.
  6. `SlabAudit` runs on a tiny model, binds the model, and the DDP-safe path is exercised (single
     rank is fine; the code path must not KeyError).
  7. The task/plan JSONs parse (`plan.py::parse_plan`, `run_task.py` config loader) and their step
     sums match the budget (85,000 / 4,000 / 3×763).
  8. `pin_gates_fp32` after a bf16 `from_pretrained` leaves gates fp32 and the core bf16.
- The patched tree is the **final artifact**; record the hashes in `CODE_BASE.md`.

## 2. File ownership (avoid collisions)

| owner | may write |
|---|---|
| Planner | `retnet_hf/train.py`, `retnet_hf/plan.py`, `retnet_hf/modeling_retnet.py`, `retnet_hf/gla_*.py`, `tasks/*.json`, new `tests/test_plan_integration.py`, `CODING_LOG.md` |
| Reviewer A | read-only + `scripts/repair/verify_a_code_*.py`, `CODING_REVIEW_A.md` |
| Reviewer B | read-only + `scripts/repair/verify_b_code_*.py`, `CODING_REVIEW_B.md` |
| Lead | final integration, `CODE_BASE.md`, `FULL_TRAINING_PLAN.md`, `EXECUTION_CHECKLIST.md`, git commit, `CODING_FINAL.md` |

No edits to `20261024_Submit_pre-audit/**` or `20261024_verification/**`. No cloud spend.

## 3. Process

1. Planner implements and self-tests; writes `CODING_LOG.md` (files changed, exact diff summary,
   test outputs) by **11:30**.
2. Reviewer A and B audit independently (same acceptance tests, run them themselves; check the
   patch code against the plan's exact blocks, dtype/registration/DDP, task JSONs, no repair-path
   regression); write `CODING_REVIEW_A.md` / `CODING_REVIEW_B.md` by **12:15**.
3. Planner fixes blocking items; Lead integrates; both reviewers re-check; consensus by **13:15**.
4. Lead pins the patched hashes in `CODE_BASE.md`, updates the handoff to "code complete; execute
   training only", and commits the code (if clean). Final decision by **14:00**.

## 4. Non-negotiables

- The repair path (`gla_rank=0`) must be **byte-identical** in behaviour to clean f378a1d; no
  semantic change to the repair run.
- The GLA path is function-preserving at init; the gate is registered/fp32/wd=0; `lr_abs` honored.
- The snapshot is read-only; the execution tree is the working tree.
- No cloud spend; the paid instance is not started.
