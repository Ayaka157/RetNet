# GLA_RESPONSE_r2 — planner answers to Reviewer A r2 (C1–C5) and Reviewer B r2 (C1–C4)

Against `GLA_PLAN_v3.md` = the final `GLA_PLAN.md` (v1/v2/v3 kept on disk). All conditions **CLOSED**
in v3 and/or by delivered code; no rejections. Evidence tags: `[measured]` = recorded run in
`logs/repair_v21_planner/gla_*.json`; `[measured-A]`/`[measured-B]` = reviewer measurements; `[derived]`.

---

## 1. Reviewer A r2 (C1–C5)

| ID | A's condition | Verdict | Closure / evidence | v3 location |
|---|---|---|---|---|
| **C1** | The ladder as written is one 2,289-step run; a 50 M failure would cost ~¥11.3–12.1, not ¥5.3 — make it rung-by-rung | **CLOSED** | §4 and §7 are now **rung-by-rung**: R1 = `tasks/gla_r1.json` with a **763-step** plan (50 M) → eval → ctx probe → **if `Δ_marginal` delta < +0.02 CFE: stop and revert (≈¥5.3)**; only then R2 = `gla_r2.json` (763 more steps) → probe; R3 only under the GC5/underspend rule. Each rung is a separate short run starting from the previous rung's export; no 2,289-step run can be started before the 50 M decision. (The plan-hot-reload "rewrite steps=1526 + `--resume`" alternative is supported but deliberately not used: an export boundary is simpler and avoids E18 reschedule/LR fragility — stated in §4.) The required "provably stops before 100 M on a failed probe" is inherent: **R2 is a different config that is simply not launched**; the CPU tests (`T9/T10/T12`) plus the runbook sequence are the dry-run evidence available without GPU (no model execution on GPU this round by Lead decision). | §4, §5, §6 GC3, §7 steps 4–6 |
| **C2** | P8 patches not executable: (i) `from .gla_kernel` wrong; (ii) gate LR collapses to plan LR 5e-6; (iii) `kw["trainer"]` KeyError; (iv) fp32 gates cast to bf16; (v) `gate_lr` not plumbed | **CLOSED** | (i) runbook **Step 0p** copies `scripts/repair/gla_kernel.py` → `retnet_hf/gla_kernel.py` (and `gla_train_patch.py`), so `from .gla_kernel import …` is valid. (ii) delivered `gla_train_patch.build_param_groups(model, wd, gate_lr, core_lr)` sets **absolute `lr_abs`** on both groups (core 0/5e-6/2e-6 for R1/R2/R3; gates 2e-4/2e-4/1e-4), and patched `plan.py::_set_lr` body is `g["lr"] = g.get("lr_abs", plan_lr × g.get("lr_mult", 1))`; **pre-spend check at steps 1/3/764** prints/asserts gates=2e-4, core=0→5e-6. Tests `T9` (absolute LR at three rung configs) and `T6` (core bit-identical while frozen, gates move) pass. (iii) `FreezeCoreUntil` **binds the trainer by reference** (`bind(trainer)`) and never reads kwargs; `T10` calls `on_step_begin(args, state, control)` with **no kwargs** and passes. (iv) `gla_convert.pin_gates_fp32(model)` re-asserts fp32 gates after a bf16 load; `load_gla` loads gate tensors as fp32; `T11` (fp32 gates on a bf16 model) and `T12` (converted checkpoint loads with 1,044 gate params in the tiny model, all fp32) pass. (v) `--gate_lr` is **not needed**: the gate LR is read from env `GLA_GATE_LR` (default 2e-4) by `gla_train_patch`, so `run_task.py`/`train.py` need no new flag; the task JSON documents `gate_lr`/`core_lr` and the runbook sets `GLA_GATE_LR`. | §4, §7 Step 0p/2 |
| **C3** | Commands that do not run: GC0c `--max_steps`; GC1 gate-stat scheduling; GC0b unpaired; GC5 manual key count | **CLOSED** | (a) `tasks/gla_probe.json` is a **100-step config/plan** (written in Step 2, exact content in §7); GC0c measures steps 20–100 after compile. (b) P8.5 gate-stat callback at **steps 152/305 (10/20 M)** logs `|median Δb|` and max decay and hard-fails GC1 bounds. (c) GC0b now runs **paired** `plan_eval.py` on the same 2-window/file subset (base C-end then converted) and diffs the losses. (d) GC5's runbook step prints the key count and asserts **425** for G=1 r=8 (365 + 60). | §6 GC0b/GC0c/GC1/GC5, §7 |
| **C4** | Arithmetic corrections | **CLOSED** | (i) repair **16.868 GPU-h** (not 17.23); combined GPU-billed = 16.868 + 0.79 = **17.66 h** ⇒ ¥246.7 + staging ¥0.49 = **¥247.2 ≤ ¥248 ✓**; **elapsed** ≈2 h staging + 17.66 h + slack = **19.7–20.0 h** (both definitions stated; wall stop 20.5 h). (ii) overrun line fixed: with repair at ¥241.19 the cap is **¥6.81** and **R1 fits at any p∈[2,15 %] (worst ¥5.93 ≤6.81); R2/R3 do not** ⇒ defer/separate instance. (iii) §9 #4 now **¥22.1–31.6**. (iv) §9 #2 (G=8) and #6 (200 M) rewritten with clean per-rung arithmetic. | §5, §9 |
| **C5** | Minor consistency/labels | **CLOSED** | (i) §3 fixed: the **delivered G=1** kernel keeps `T @ U_flat` with a **data-dependent** per-batch `T`; the `einsum(...,->bhngk)` formulation belongs only to the **non-delivered** G>1 path. (ii) mask memory corrected to **23 MB/layer, 462 MB/model** (≈0.9–1.4 GB with temporaries). (iii) `min_free_gb=30` + an explicit pre-ladder cleanup step. (iv) "write the task/plan JSONs" is a **numbered Step 2** with exact content. (v) each rung has its **own plan JSON** (763 steps, different `core_lr`/`gate_lr`), no "identical except model_dir" claim remains. (vi) **P(pass\|continue)=1.0** is stated with the joint masses (0.15/0.10/0.05/0.70). (vii) the repair runbook's shutdown is explicitly **deferred** until the GLA addendum completes. | §1, §3, §5, §7 |

---

## 2. Reviewer B r2 (C1–C4)

| ID | B's condition | Verdict | Closure / evidence | v3 location |
|---|---|---|---|---|
| **C1** | LR plumbing does not implement the plan's own LR table (gates would train at 5e-6) | **CLOSED** | Absolute per-group `lr_abs` (core: **0 / 5e-6 / 2e-6**; gates: **2e-4 / 2e-4 / 1e-4**, wd=0) implemented in `gla_train_patch.py`; patched `_set_lr` honours `lr_abs`; pre-spend check at steps 1/3/764 asserts effective LRs; tests `T9`/`T6`/`T10` pass. | §4, §7 P8.2/P8.3, tests |
| **C2** | `--gate_lr` not plumbed through `train.py`/`run_task.py` | **CLOSED** | Avoided the plumbing entirely: gate LR comes from env **`GLA_GATE_LR`** (default 2e-4) read by `gla_train_patch.gate_lr_from_env`; no `run_task.py`/`train.py` flag change is needed. Task JSONs still document `gate_lr`/`core_lr`; Step 0p prints the effective LRs at steps 1/3/764. | §4, §7 Step 0p/2 |
| **C3** | P8.1 import path wrong; no explicit patch/loader verification step | **CLOSED** | Step 0p numbered: copy kernel/train_patch into `retnet_hf/`, apply P8.1–P8.5, run `pytest tests -q`, `gla_tests.py` (**15/15 pass**), `gla_train_patch.py --selftest`, and `gla_convert.py --check` which asserts the converted checkpoint **loads with its 229,240 gate params, all fp32, fp32 logit identity ≤1e-4** — so the evaluator cannot silently drop the gates. | §7 Step 0p, tests T11/T12 |
| **C4** | `tasks/gla_l1.json`/`plan_gla_l1.json` are inline JSON, not files; GC0c command invalid | **CLOSED** | Step 2 is a numbered write of **`tasks/gla_probe.json`, `tasks/gla_r1.json` + `plan_gla_r1.json`, `gla_r2`, `gla_r3`** with exact content (planner's write scope this round is `scripts/repair/gla_*.py` + `GLA_*.md`; the runbook performs the writes on the instance). GC0c uses `tasks/gla_probe.json` (100-step plan) instead of a non-existent `--max_steps`, measuring steps 20–100 after compile. | §7 Step 2/3 |

---

## 3. Final state and honest residual limits

**Delivered:** `GLA_PLAN.md` (final record = v3), `GLA_PLAN_v1/v2/v3.md`, this response, `GLA_RESPONSE_r1.md`;
artifacts `gla_kernel.py`, `gla_convert.py`, `gla_train_patch.py`, `gla_bench.py`, `gla_probe.py`,
`gla_tests.py` (**15/15 pass**: identity fp32, forward+gradient equivalence, registration, round-trip,
converted-load gate count/fp32, absolute LR groups, freeze-callback-no-kwargs, group wd, frozen-core
invariance, gate-grad audit, G>1 `NotImplementedError`), `gla_smoke.py` (quarantined run). All cost
numbers are derived from measured constants; the only execution-time measurement is the GC0c 100-step
probe.

**Residual limits (unchanged, stated):**
1. **GLA-S is not full per-channel GLA** — the additional goal is partially met; G=8 is an inactive
   conditional branch until a production kernel ≤1.3×/layer is delivered and tested.
2. **P(success by 150 M) ≈0.30 is an assumption**; the 50 M trend gate bounds the spend.
3. **The 2-card compiled kernel penalty is unmeasured** (no cloud spend); GC0c measures it and aborts >15 %.
4. **2-rank DDP freeze behavior** is a paid-instance smoke; the design uses absolute zero LR, not
   `requires_grad` toggling.
5. **The GLA export is training/chunkwise-eval only**; the non-GLA repaired chat model remains the
   serving/headline model.

---

## 4. Reviewer A final items (closed in `GLA_PLAN_v3.1`)

| ID | item | Verdict | Closure / evidence |
|---|---|---|---|
| **A-final-1** | `GateStatCheck` / median-Δb code was not delivered; GC1 at steps 152/305 could not run | **CLOSED** | Delivered in `scripts/repair/gla_train_patch.py`: `GateStatCheck(gates, steps=(152, 305))` computes per gate `|median Δb|` vs the init bias and the max bias-level decay `exp(clamp(b, max=0))`, logs both, and **hard-fails** outside GC1's bounds (`|median Δb| ≤ 0.05`, `max decay ≤ 0.999`); `bind(trainer)`/no-kwargs (4.57 signature). GC1 in §6 now references the delivered callback; Step 0p runs `gla_train_patch.py --selftest` which exercises it. Test **T13** passes at init and raises on a simulated 0.2 bias drift and on decay>0.999 (`gla_tests.py`: **15/15 pass**, 14 fast + real-model identity). |
| **A-final-2** | Per-rung LR wiring incomplete: no `GLA_CORE_LR` env reader, JSON keys not forwarded, Steps 4–6 don't export the env, pre-spend print did not cover both groups | **CLOSED** | Delivered `core_lr_from_env()` (`GLA_CORE_LR`), `gate_lr_from_env()` (`GLA_GATE_LR`), `resolve_lrs(cfg)` where **env wins over JSON**, and `build_param_groups` reads the env when explicit values are absent. Runbook Step 0p/4/5/6 now export `GLA_CORE_LR=0/5e-6/2e-6` and `GLA_GATE_LR=2e-4/2e-4/1e-4`; the pre-spend check calls `print_group_lrs` and asserts **both** groups' effective LRs at steps 1/3/764 (core 0 in R1 — not the plan LR 5e-6; gates 1e-4 in R3 — not 2e-4). Test **T14** proves env precedence and the three rung tables; `--selftest` also covers it. |
