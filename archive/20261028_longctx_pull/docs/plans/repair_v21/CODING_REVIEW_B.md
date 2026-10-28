# CODING_REVIEW_B — independent systems audit of the applied repair + GLA-S code

Reviewer B, 2026-10-25 10:5x Asia/Shanghai. Scope: `CODING_CHARTER.md` §1 — the applied code in
`E:\Workspaces\RetNet` (clean `f378a1d` + the P0/P2/P3/P8 patches, 15 `tasks/*.json`,
`tests/test_plan_integration.py`). Read-only; no edits to `retnet_hf/` or `tasks/`; no GPU, no cloud
spend. I ran every acceptance command myself and wrote my own probes
(`scripts/repair/verify_b_code_*.py`; logs in `logs/repair_v21_planner/coding_review_b/`).
Round-1 findings were reported in the interim message and are re-checked below on the final tree.

**FINAL VERDICT: APPROVE (C3 closed by Lead doc state verified; coding round complete).**
No blocking findings remain. The one blocking item from my first pass (B-CODING-1, vacuous GC0a
`gla_convert --check`) is fixed and I proved it with a corruption probe; C1, C2 and C4 are fixed in
the tree; lead's `plan_eval` concern is fixed and verified. After the B-A1 ctx-ablation fix changed
`scripts/repair/plan_eval.py`/`plan_tests.py`/`test_plan_integration.py`/`tasks/plan_gla_r3.json` I
re-ran the whole suite and all five probes against the new hashes (§3b) and independently reproduced
the published 2k-metric baseline on the real export (CFE `delta_marginal` −0.0133 vs published
−0.0127; wiki +0.0189 vs +0.0182; delta_ablate +0.2539/+0.1996; validation rows 2.4e-4/2.4e-3).
**C3 (Lead docs/hashes) is now closed** — I re-read the current Lead docs: `CODE_BASE.md` says the
executing agent only stages data/runs training and must not re-apply patches, pins
`plan_eval 51F15B26…` / `test_plan_integration BDFAB3EA…` (lines 46/54) and records pytest 66 /
plan 8+10 / gla 18; `FULL_TRAINING_PLAN.md` line 44 "There is no Step 0p at execution." and line 49
"no code changes at execution"; `EXECUTION_CHECKLIST.md` line 12 "The applied working tree — no
Step 0p, no code patching."; a search for stale "apply the patches / to be applied" phrases finds
nothing, and the 1,280-slab wording is gone from the current Lead docs (historical revision trail
only). All code hashes are unchanged from §2.

---

## 1. Acceptance suite — my final runs

| command | my result | log |
|---|---|---|
| `python -m pytest tests -q` | **66 passed, 0 failed** (56 + 10 integration) | `coding_review_b/pytest2.log` |
| `python scripts/repair/plan_tests.py -q` | **8 passed, 0 failed** | `coding_review_b/plan_tests2.log` |
| `python scripts/repair/plan_tests.py --slow -q` | **10 passed, 0 failed** | `coding_review_b/plan_tests_slow2.log` |
| `python scripts/repair/gla_tests.py` | **18 passed, 0 failed** | `coding_review_b/gla_tests2.log` |
| `python scripts/repair/gla_train_patch.py --selftest` | **OK** | `coding_review_b/selftest2.log` |

## 2. Final hashes (verified equal to `CODING_LOG.md` §5)

```
retnet_hf/train.py            efd8b5e8…   retnet_hf/plan.py           ba4100c3…
retnet_hf/modeling_retnet.py  6df46ea4…   retnet_hf/gla_kernel.py     ffea43ee…
retnet_hf/gla_train_patch.py  d160d8ea…   scripts copies             identical to retnet_hf/*
scripts/repair/gla_convert.py 5124faec…   scripts/repair/plan_eval.py 51f15b26…  (post-B-A1)
scripts/repair/plan_tests.py  35c7f5cd…   tasks/plan_gla_r3.json     261ac444…
tests/test_plan_integration.py bdfab3ea… (post-B-A1)
```

## 3. Independent verification (charter §1 items + Lead asks)

| # | check | result |
|---|---|---|
| 1 | imports / executability | `retnet_hf.train` imports; `json`, `os`, `torch.distributed as dist`, `TrainerCallback` at module top |
| 2 | `_preflight` manifest / dead-shell | normal accepted; sub-95 % rejected with planned message; revived accepted; dead-shell gated by `RETNET_ALLOW_DEAD_SHELL=1`; `nonzero_at_rest` mismatch and non-zero declared regions rejected |
| 3 | `GammaGuard` | binds model, clamps γ to `[0.05, 1−1e-6]` (probe min 0.05000 / max 0.9999990), eval logging safe |
| 4 | `SlabAudit` | binds model; 1,920 slabs identical to `plan_verify._slab_specs()`; all 1,920 names in bounds on the real 504 M export (281,600 rows); `_sync` no KeyError (single rank); dead slab at step ≥5 → rc=3; **C1 fixed** (empty-slice guard, my tiny-model-with-grads probe now PASS; integration test uses a real forward/backward) |
| 5 | `plan.py::_set_lr` | gate group `lr_abs=2e-4`; core groups (2-D decay + 1-D no-decay) `lr_abs=0`; ordinary group exactly `plan.lr_at(step)=5.0e-6`; fallback narrowed to `ImportError` |
| 6 | GLA config/registration/routing | `RetNetHFConfig(gla_rank=8)` builds; `msr.gate` registered fp32 submodule; chunkwise routes to `gla_chunkwise`; parallel/recurrent logits bit-identical to scalar (max|Δ|=0.0); `gla_rank=0` branch not taken |
| 7 | **repair-path regression** | `gla_rank=0` vs clean `f378a1d`: 46/46 state-dict hashes identical, logits `0.000e+00`, loss equal; real export loads 504,179,896 params, 0 gate keys → **non-negotiable met** |
| 8 | bf16 load + gate pinning | `from_pretrained(dtype=bf16)` → core bf16 / gates fp32; `reload_gates_fp32` leaves gate tensors **bit-exact fp32**; `assert_gates_fp32` count correct; `pin_gates_fp32` idempotent/safe |
| 9 | env LRs | `GLA_CORE_LR`/`GLA_GATE_LR` readers; `lr_abs` groups; `apply_lr_abs` semantics; `GateStatCheck` init-relative decay bound; `pre_spend_lr_check` asserts R1 (core 0) and R2 (core 5e-6) — **C2 fixed** (1-D core params in a wd=0 `core_no_decay` group, roles `gla_role`, `freeze_core` handles `lr_abs`) |
| 10 | task/plan JSONs (15) | all load via `run_task.load_config` and `plan.py::parse_plan`; 54,000 + 27,000 + 2×2,000 = **85,000**; GLA 763/763/763 + probe 100; LR/warmup/save/eval/stage dirs match PLAN §6.4; GLA rung wiring (r1←converted dir, r2←r1, r3←r2) correct; `run_task --dry` builds the exact commands |
| 11 | native init | fresh `gla_rank=8`: `w2=0`, `bias==log γ`, identity vs same-weight scalar model **1.67e-6** (no manual re-init) |
| 12 | `plan_eval._load` (Lead ask) | config `gla_rank` detected; `from_pretrained(dtype=bf16)` + `reload_gates_fp32` + pin + assert (lines 49–67); probe: core bf16, gate dtypes fp32, values bit-exact; prints `[eval] GLA-S gates pinned fp32` → GC0b/GC2/GC3 measure the fp32-gate model. **Closed.** |
| 13 | **B-CODING-1 closure** (GC0a) | `gla_convert.check()` now builds an explicit **scalar** reference (`gla_rank=0`, `mode="chunkwise"`, `vocab_size` ids). CLI on a converted tiny dir: `[check] … max|dlogits|=1.574e-06 (scalar reference, vocab=256) pass=True`. My corruption probe: clean 1.97e-7 (true scalar-vs-GLA), corrupted copy 1.45e-1 **and `check` now returns `pass=False`** (new `gla_tests` T16: clean 6.56e-07, corrupted 4.95e-01). The gate is non-vacuous. **Closed.** |
| 14 | snapshot untouched | no file under `20261024_Submit_pre-audit/**` / `20261024_verification/**` modified after 10:00 today |
| 15 | five probes (final tree) | clean compare **PASS** (repair path bit-identical), GLA integration **PASS**, reload **PASS** (bit-exact fp32 gates), train audit **PASS**, conversion-check **PASS** (non-vacuous; corrupt copy → `pass=False`) — logs `coding_review_b/*2.log` |

## 3b. Post-approval revision B-A1 (ctx-ablation geometry) — re-verified

After my first sign-off, A found and the planner fixed B-A1: the ctx-ablation **P=512 arm** was
`forward(x[1280:], offset=1280)` (768-token pass / 512 context) instead of PLAN §4.4's
`forward(x[1536:], offset=1536)` (512-token pass / **256** context). I re-read the fixed code
(`ctx512_arm_start(cut) = cut-256`; on seq=2048, cut=1792 → start 1536 ✓), re-ran the suite and all
five probes on the new hashes, and **independently reproduced the published 2k-metric baseline** on
the real `v21_export` (bf16, CUDA 3070, 2 windows/file, `plan_eval --ctx-ablation`):

| file | delta_marginal (mine) | published | delta_ablate | validation row |
|---|---:|---:|---:|---:|
| chinese_fineweb_edu_v2 | **−0.0133** | −0.0127 | +0.2539 | 2.4e-04 |
| wikipedia_zh | **+0.0189** | +0.0182 | +0.1996 | 2.4e-03 |

This matches the planner's re-measurement exactly (CFE −0.0133 / wiki +0.0189) and the published
baseline, so the fixed arm geometry is correct and the tightened `plan_tests --slow` baseline ranges
pass (10/10). `tasks/plan_gla_r3.json`'s plan LR 2e-6→5e-6 now matches the r1/r2 plan files; it is
harmless because every GLA group carries `lr_abs` from `GLA_CORE_LR`/`GLA_GATE_LR` (R3 task still
`core_lr=2e-6`, `gate_lr=1e-4`), so the plan LR is only a fallback and the pre-spend check still
asserts the intended absolute values. New hashes: `plan_eval 51f15b26…`, `plan_tests 35c7f5cd…`,
`test_plan_integration bdfab3ea…`, `plan_gla_r3 261ac444…`; `pytest` is now **66 passed**.

## 4. Findings — final status

| ID | severity | finding | status on final tree |
|---|---|---|---|
| B-CODING-1 | blocking (round 1) | `gla_convert --check` (GC0a) was vacuous: base model was also GLA → GLA-vs-GLA identity | **CLOSED** — scalar reference + chunkwise + vocab-size ids; CLI + corruption probe + T16 prove it |
| C1 | minor | `SlabAudit._dead` crashed on non-500 M shapes with grads (empty row slices); integration test passed only vacuously | **CLOSED** — `if sub.numel()==0: continue`; my tiny-model-with-grads probe PASS; integration test now does a real forward/backward |
| C2 | minor | GLA optimizer core group applied wd=0.1 to 1-D params (bypassing repair's `--no_decay_1d`) | **CLOSED** — core split into `core_decay` (wd=args) + `core_no_decay` (wd=0) with `gla_role`; my group probe + `plan._set_lr` probe PASS |
| C4 | doc-only | config comment for `gla_layers=None`, kernel header claiming all three retention paths, reload load-before-pin noted | **CLOSED** — headers/comments updated |
| C3 | Lead action | Lead docs/hashes update for the applied state (no "apply Step 0p" instructions, pinned hashes, 1,280 → 1,920) | **CLOSED** — verified in current docs: `CODE_BASE.md` "executing agent only stages data and runs training" / "not re-apply the patches", pinned `plan_eval 51F15B26…` + `test_plan_integration BDFAB3EA…`, pytest 66; `FULL_TRAINING_PLAN.md` "There is no Step 0p at execution." / "No code changes at execution"; `EXECUTION_CHECKLIST.md` "The applied working tree — no Step 0p, no code patching."; no stale apply-patches phrases; 1,280 wording gone from current Lead docs |
| F5 | note | `SlabAudit._sync` builds its reduction tensor on `torch.cuda.current_device()` (fine for the CUDA+NCCL execution; a CPU/gloo DDP smoke would need handling) | documented scope limit, no action |
| B-A1 | blocking (found by A after first sign-off) | ctx-ablation P=512 arm used 512 tokens of context instead of 256 → delta_marginal did not reproduce the published baseline | **CLOSED & independently re-verified** — geometry `cut-256`, CFE −0.0133 / wiki +0.0189 vs published −0.0127/+0.0182; `pytest` 66 |

## 5. Residual limits of this audit

1. **No 2-rank DDP run and no paid-instance run** (charter: no cloud spend): callbacks are
   single-rank-tested; the DDP-safe design (absolute `lr_abs` instead of `requires_grad` toggling,
   `all_reduce(MAX)`, `os._exit(3)`) is verified by code reading + single-rank probes. The runbook's
   first paid hour must smoke it (already planned).
2. **No real 504 M converted GLA checkpoint locally** (conversion happens at execution): verified on
   tiny checkpoints with the real `HeadGate`/`gla_index.json`/safetensors format plus the real 504 M
   repair export (params/keys). The runbook's `gla_convert.py --check` is the on-instance GC0a gate
   and is now a real gate.
3. The audited state is the tree whose hashes are listed in §2 (all matching `CODING_LOG.md` §5);
   any further edit invalidates these hashes and needs a 2-minute re-run of the suite + my five probes.

## 6. Sign-off

The applied code satisfies the charter: the repair path (`gla_rank=0`) is byte-identical to clean
`f378a1d`; the GLA-S path is registered, fp32, function-preserving and correctly reloaded on both the
training and evaluator paths; the optimizer/LR plumbing honours `lr_abs`, weight-decay semantics and
the rung schedule; `_preflight`, `GammaGuard` and `SlabAudit` are executable and non-vacuous;
all 15 task/plan JSONs parse with the budgeted step counts; every acceptance command passes on my
independent runs; the GC0a identity gate now actually catches a broken conversion; after the
post-approval B-A1 revision the ctx-ablation geometry reproduces the published 2k-metric baseline on
the real export to within 0.0006/0.0007 (CFE/wiki), re-verified by my own run; and the Lead docs now
state the applied, "execute training only" state with the pinned hashes and no Step 0p patching.

**B FINAL: APPROVE (coding) — all conditions C1–C4 and B-A1 are closed; the coding round is
complete.** The handoff may say "execute training only" (the only execution-time checks are the
runbook's GC0a/GC0b/GC0c and the paid first-hour smoke as planned).
