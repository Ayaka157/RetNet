# CODE_BASE — the applied code the executing agent trains with

Written by the Lead, 2026-10-25 (applied-state revision). **Authoritative for the executing agent.**
The coding work is **done**: this working tree already contains the tested P0/P2/P3/P8 code, all task
and plan JSONs, the GLA conversion/eval/training patches and the integration tests. The executing
agent only stages data and runs training — **no code patching, no Step 0p**.

> **Execution hotfixes 2026-10-27 (all documented in `P0_EVIDENCE.md`; gate semantics unchanged).**
> 1. **`SlabAudit` (P3) sampled gradients in a callback** — impossible: transformers 4.5x runs
>    `optimizer.step()` → `scheduler.step()` → `zero_grad()` **before** `on_step_end`; the first real
>    run saw all 365 params with `grad is None`, reported 1,920 dead slabs and exited 3 at step 5. Now
>    the audit records per-slab `max|grad|` from **backward hooks** (armed only at audit steps) and
>    reports/exits in `on_step_end`; a `_check` compatibility helper is kept. Dead-shell control runs
>    (`RETNET_ALLOW_DEAD_SHELL=1`) report but do not exit. Verified: step-1 dead slabs **868** (expected
>    cascade), step 5 clean.
> 2. **`FreezeReadSide` (P6b) had the same grad-timing bug** and is now a backward-hook mask; wired
>    into `train.py` behind `RETNET_FREEZE_READ_STEPS` (+ `RETNET_FREEZE_L1819` for the gate set).
> 3. **Fused linear CE has a wrong backward in this environment** (torch 2.8.0+cu128 / bf16 / driver
>    580.82): a controlled 60-step probe raises val 3.595→3.871 with the fused path vs 3.595→3.568 with
>    the chunked CE on identical batches. The Trainer passes `wcodes`, activating the fused path — this
>    was the root cause of every training run diverging. `modeling_retnet.py` now requires
>    `RETNET_FUSED_CE=1` **and** `RETNET_ALLOW_FUSED_CE=1`; **training runs must not export either**.
>
> `retnet_hf/train.py` is now `E3B59710AFAC7420F9386ECD4469590A683F96089C8958B78AE65470547867FD`
> (was `EFD8B5E8…`), `retnet_hf/modeling_retnet.py` is
> `DCB363884B08DC97292BF1B5F993AD78BE1C1220AF4ECF76DAC1E0A03C3CA578` (was `6DF46EA4…`),
> `scripts/repair/plan_freeze.py` is `6A873C80425C6E83E0EC77FF7BAAF76C386ED068F564A641184FFD7FFC757039`.
> All other hashes below are unchanged. `pytest` 66/66 and `plan_tests --slow` 10/10 after the fixes.

## 0. The answer in one line

**Execute `E:\Workspaces\RetNet` as it stands (commit `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`
plus the applied, tested code listed below). Do not execute from `20261024_Submit_pre-audit/`, and do
not re-apply the patches.**

## 1. What is applied in the tree

| area | file(s) | state |
|---|---|---|
| P0 manifest preflight, P2 `GammaGuard`, P3 DDP-safe `SlabAudit` (1,920 slabs), P8.2 GLA-aware load (`from_pretrained(dtype=bf16)` + `reload_gates_fp32` + step-1 asserts + absolute-LR groups), `PreSpendLRCheck` (steps 1/3/764), P8.4 freeze callback | `retnet_hf/train.py` | **modified** |
| P8.3 `_set_lr` honors `lr_abs`; `ImportError`-only fallback | `retnet_hf/plan.py` | **modified** |
| P8.1 config `gla_rank/gla_groups/gla_layers`, registered fp32 `HeadGate`, chunkwise routing through `gla_chunkwise`; `gla_rank=0` has no gate path | `retnet_hf/modeling_retnet.py` | **modified** |
| GLA kernel/gate + training patch (absolute LRs, `gla_role` groups, 1-D core wd=0, `GateStatCheck`, `FreezeCoreUntil`, fp32 reload/pin, pre-spend checks) | `retnet_hf/gla_kernel.py`, `retnet_hf/gla_train_patch.py` | **new, byte-identical to `scripts/repair/` copies** |
| Conversion/load/check (`check()` is the real GC0a: explicit scalar reference, chunkwise, non-vacuous) | `scripts/repair/gla_convert.py` | **updated** |
| Evaluator pins GLA gates fp32 for `gla_rank>0` before eval, and the ctx-ablation P=512 arm is the approved `x[1536:]`/`offset=1536` protocol (512-token pass, 256 context; GC0b/GC2/GC3/C-T1) | `scripts/repair/plan_eval.py` | **updated** |
| Surgery/verify/data/tests/freeze/analyze scripts | `scripts/repair/plan_*.py` | present |
| 15 task/plan JSONs (`repair_v21_r1/r2`, `repair_p05_rev/ctl`, `gla_probe`, `gla_r1/l2/l3`, `plan_repair_r1/r2`, `plan_p05`, `plan_gla_probe`, `plan_gla_r1/l2/l3`) | `tasks/*.json` | **written + parsed** |
| 9 integration checks (config/gate, `gla_rank=0` unchanged, init identity, preflight, lr_abs, slab audit, task sums, pin-after-bf16, eval pin) | `tests/test_plan_integration.py` | **new** |

## 2. Why not the audited snapshot

`CANONICAL.md` §0: `20261024_Submit_pre-audit/` is the **immutable audited snapshot**; the rest of the
repository is the **working tree**, "what actually runs". The two are not byte-identical; the snapshot
has **no `scripts/repair/`** and does not contain the applied patches. Its `verify.py` is the snapshot
audit gate, not the execution gate. `20261024_verification/` is read-only. **Do not copy the snapshot
over the working tree.**

## 3. Pinned hashes (applied state)

| path | SHA256 |
|---|---|
| `retnet_hf/train.py` | `E3B59710AFAC7420F9386ECD4469590A683F96089C8958B78AE65470547867FD` (hotfixes 1–2, 2026-10-27, see top note; was `EFD8B5E8…`) |
| `retnet_hf/modeling_retnet.py` | `DCB363884B08DC97292BF1B5F993AD78BE1C1220AF4ECF76DAC1E0A03C3CA578` (hotfix 3: fused-CE interlock; was `6DF46EA4…`) |
| `retnet_hf/plan.py` | `BA4100C3A5F5A3DF15F51976CE8EBC3BD908BE4CBA9140789143000AFD6C52B0` |
| `retnet_hf/gla_kernel.py` (= `scripts/repair/gla_kernel.py`) | `FFEA43EE55F62D43755D157625063BBE8706E0F516DC62E2E15359DF71EC0074` |
| `retnet_hf/gla_train_patch.py` (= `scripts/repair/gla_train_patch.py`) | `D160D8EA0854ECEB0D975509BCEA8E3503591B938844D5E1B8CD46D4D0BF2169` |
| `scripts/repair/gla_convert.py` | `5124FAEC6071EA4558108F30D9F5E2052CF1F429070A9D18BCB58DA0F2458A4F` |
| `scripts/repair/plan_eval.py` | `51F15B2664395CF359659732AAE361A1351C3C2587AD65BE8E3EA25C111A1CFB` |
| `scripts/repair/gla_tests.py` | `1C48CA47BA3472A1B4BE4735E07C4F9FC04A741AB1ACCA6D7E63AE9680C8136F` |
| `scripts/repair/plan_surgery.py` | `58949B4E4C311D9743CBDFE6309762834D28196F42D712FED90CC7028D3D6AE8` |
| `scripts/repair/plan_verify.py` | `F203729B667E6488E1267EC5B94D459C8586D9E11F0D9EB6154A2FA664EA8C6E` |
| `scripts/repair/plan_build_data.py` | `54638EEE8F9ABD09DEDEF73AF59D066D1AF5D662BF42A33720DE97FF5D0E1CC9` |
| `scripts/repair/plan_tests.py` | `35C7F5CD612CFC19AA348C4D272BA5AD9456DE96DBD1542B1D8479A25BA984E1` |
| `scripts/repair/plan_freeze.py` | `6A873C80425C6E83E0EC77FF7BAAF76C386ED068F564A641184FFD7FFC757039` (hotfix 2: hook-based freeze) |
| `scripts/repair/plan_analyze.py` | `D70E342D62AE7DC7096695E3ADAD4C43B2D9A6C1893BAE8FBA036487955EA9FB` |
| `tests/test_plan_integration.py` | `BDFAB3EAF6F3C2FC7E790821939164B9C416157D861E0FFEAC2A732B1A121A2D` |

Task/plan JSON hashes are in `CODING_LOG.md` §5 / `logs/repair_v21_planner/coding_hashes.txt`.

## 4. What the developer verified on the real 504 M model (local, free)

- Conversion: `gla_convert.py --src checkpoints/retnet_500m_v21_export --dst … --rank 8 --groups 1
  --layers all` → 229,240 gate params, 60 gate keys, total 504,409,136.
- **GC0a:** `gla_convert.py --check <dst>` → `gate mismatches=0`, **max|Δlogits| = 1.621e-05**
  (Lead) / **1.526e-05** (A) — true scalar-reference delta, pass. A gate-corrupted copy fails:
  A measured **6.813e-02** with CLI rc≠0; B's probe **1.45e-01** fail. The `--check` is non-vacuous.
- **P8.2 training load:** `gla_train_patch.load_model_for_gla(dst, dtype=bf16)` → core bf16,
  229,240 gate params, gate dtype **fp32**, 20 gates; forward on 128 tokens OK.
- **Ctx-ablation protocol restored (B-A1):** P=512 arm is `x[1536:]`/`offset=1536` (512-token pass,
  256 context), not the drifted 768-token pass. Measured on `v21_export` bf16: `delta_marginal` CFE
  **−0.0133** (planner) / **−0.0153** (A), wiki **+0.0189** / **+0.0181**; `delta_ablate`
  +0.2539/+0.1996; published **−0.0127 / +0.0182**. The repaired/eval thresholds C-T1 and GLA GC3
  are therefore on the approved metric. `plan_tests` gate is tightened to CFE ∈[−0.020,−0.006],
  wiki ∈[+0.011,+0.026]; `test_ctx_marginal_arm_geometry` pins the arm.
- `gla_rank=0` path: no `.gate.` params/keys, chunkwise branch not taken; A/B independently verified
  46/46 state-dict hashes + bit-equal logits vs clean f378a1d on the real 504 M export.
- Suite: pytest **66 passed**, plan_tests **8/8 + 10/10 slow**, gla_tests **18/18**, selftest OK;
  both reviewers signed `A FINAL: APPROVE (coding)` / `B FINAL: APPROVE (coding)`.

## 5. Pre-flight (local, free) — the executing agent runs this once

```powershell
git rev-parse HEAD          # f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb
git status --short -- retnet_hf scripts tests tasks
# expected: M retnet_hf/modeling_retnet.py, M retnet_hf/plan.py, M retnet_hf/train.py;
#           ?? retnet_hf/gla_kernel.py, ?? retnet_hf/gla_train_patch.py, ?? scripts/repair/,
#           ?? tasks/*.json, ?? tests/test_plan_integration.py
python -m pytest tests -q                  # 66 passed
python scripts/repair/plan_tests.py -q     # 8 passed
python scripts/repair/plan_tests.py --slow # 10 passed
python scripts/repair/gla_tests.py         # 18 passed
python scripts/repair/gla_train_patch.py --selftest  # OK
```

If a hash differs or a test fails, stop and reconcile — do not spend. If you start from a clean
checkout instead, apply the exact patch blocks from `PLAN.md` Appendix A and `GLA_PLAN.md` §7 and
re-run this list; the resulting hashes must match §3.

## 6. Notes

- `tasks/*.json` **already exist**; there is nothing to write at execution. `run_task.py --config
  tasks/repair_v21_r1.json` etc. work as-is (B verified `--dry` builds the exact commands).
- The P0.5 control arm still needs `RETNET_ALLOW_DEAD_SHELL=1` and the dead-shell manifest copied
  into `checkpoints/retnet_500m_v21_export/` (PLAN.md lines 1040–1042); that is execution, not code.
- The GLA conversion command is **two commands** (convert, then `--check <dst>`); see
  `FULL_TRAINING_PLAN.md` §10 / `EXECUTION_CHECKLIST.md` §6.
- The snapshot's `verify.py` is the audit gate for `20261024_Submit_pre-audit/`; it is **not** the
  execution gate. The execution gate is §5.

