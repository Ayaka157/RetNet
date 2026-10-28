# GLA_PLAN — cheapest credible input-dependent GLA-S for the approved repair (final record)

> **Code base:** the working tree at `E:\Workspaces\RetNet`, commit
> `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`, **with the Step 0p patches/copies already applied**
> (`retnet_hf/gla_kernel.py`/`gla_train_patch.py`, the `plan_eval` gate pin, the GLA task/plan
> JSONs). There is **no Step 0p at execution** — verify the applied code, do not re-apply.
> `20261024_Submit_pre-audit/` is the immutable audited reference, **not** the execution tree. See
> `CODE_BASE.md`.

This is the final record copy of GLA_PLAN_v3.2.md (kept unchanged on disk), closing Reviewer A r2 C1–C5 + A final items 1–3 and Reviewer B r2 C1–C4 + B final items 1–3. **A FINAL: APPROVE (r3)**; **B FINAL: APPROVE (r3)** — see GLA_CONSENSUS.md.

v3.2 closes Reviewer B's final items: (1) rung env LR readers/exports (already in v3.1, B #1),
(2) **training-path fp32 gate pin** — P8.2 now calls `pin_gates_fp32(model)` immediately after
`from_pretrained` and asserts `assert_gates_fp32(model) == 229,240` at the step-1 pre-spend check
(real code blocks, not prose); (3) the former `gate_lr` typo is fixed to `gate_lr_from_env()`.
Everything else is v3.1/v3. No strategy or budget change.

v3.1 (final round): closes Reviewer A's last two items — the **delivered GC1 `GateStatCheck`**
callback (A final item 1) and the **per-rung env LR wiring** (`GLA_CORE_LR`/`GLA_GATE_LR`,
A final item 2). Everything else is v3, verified closed by A. No strategy/budget change.

Planner revision 3, 2026-10-25 10:1x Asia/Shanghai (`GLA_PLAN_v1.md`, `GLA_PLAN_v2.md` kept
unchanged). Closes Reviewer A r2 C1–C5 and Reviewer B r2 (LR plumbing, imports/patches, rung-by-rung
early stop, probe/task files, arithmetic). Fixed context unchanged: the approved repair is untouched
(85,000 steps, ¥236.14 committed); combined stop **¥248.0**; no cloud spend.
**Additional goal status: PARTIALLY MET — GLA-S (input-dependent scalar decay), not full per-channel
GLA.** G=8 remains an inactive conditional branch (no delivered production kernel).

---

## 0. Decision summary (what this plan actually proposes)

**Additional goal status: PARTIALLY MET. This plan delivers GLA-S, an input-dependent scalar decay,
not full per-channel GLA.** No full-GLA or grouped G=8 branch is priced as deliverable: no production
grouped kernel exists in this round (our grouped path is deliberately a loud `NotImplementedError`;
Reviewer A's corrected vectorised prototype still costs +647 %/layer = ≈+97 % end-to-end at B=1
`[measured-A]`), so the conditional branch below is inactive until someone delivers and tests a kernel
at ≤1.3× scalar per layer.

**Recommended pilot (GLA-S):**
- **Variant:** one input-dependent scalar log-decay per head (grouped-GLA with G=1), low-rank r=8
  bottleneck `W1: d→8`, `W2: 8→22`, bias `b = log γ`; **229,240 params = 0.0455 %**; conversion
  function-preserving.
- **Insertion:** **after the whole repair run finishes**, i.e. **post-D**. The approved R2 (C+D) runs
  once, unchanged; D runs on the **non-GLA C-end model** and produces the approved chat deliverable.
  The instance is then kept warm and the **C-end checkpoint** (saved before D) is adapted to GLA-S.
  The GLA export is **heldout-only** (no chat SFT): it is a research artifact, not a serving model.
- **Ladder = rung-by-rung runs (this is what makes ~¥6 real):** R1 = `tasks/gla_r1.json` with a
  **763-step** plan (50 M, core `lr_abs=0`, gates `lr_abs=2e-4`); in-run eval → `plan_eval
  --ctx-ablation` → if the `Δ_marginal` delta vs C-end is < +0.02 CFE, **stop and revert** (≈¥5.3).
  Only then R2 = `tasks/gla_r2.json` (763 more steps, core `lr_abs=5e-6`, gates 2e-4) → probe → and
  R3 = `tasks/gla_r3.json` (763 steps, core 2e-6, gates 1e-4) only under the GC5/underspend rule.
  **Default cap = 100 M.** Each rung starts from the previous rung's export (`from_pretrained` +
  `pin_gates_fp32`), fresh optimizer, warm compile cache (one extra start ≈¥0.5 per rung).
- **Cost:** fixed ≈¥2.4 (one GLA graph compile + in-process conversion; warm inductor cache, no
  extra D restart, no separate instance) + tokens ×(1+p) + probes; **50 M ≈¥6.0–6.7, 100 M
  ≈¥8.9–9.9, 150 M ≈¥11.3–12.5** `[computed below; A/B reconciled ranges]`. Default 100 M worst case
  ≈¥9.9 ≤ the full-repair GLA cap **¥11.86** (`248.0 − 236.14`). Failed pilot at 100 M ≈¥9.0–9.5.
- **Expected spend ≈¥6.1** because the ladder is **rung-by-rung** (each rung a separate short run; the
  next run is simply not started when a probe fails). Joint masses: P(pass@R1)=0.15, P(pass@R2)=0.10,
  P(pass@R3)=0.05, P(no pass)=0.70 (P(pass|continue)=1.0 for those who continue) ⇒
  E[spend] = 0.15·5.8 + 0.10·9.25 + 0.05·12.7 + 0.70·5.3 ≈ **¥6.1** `[assumption]`; P(success)=0.30.
- **Kernel carry:** measured ranges, not a constant: A derived **+10.3 %** end-to-end at B=1 from a
  measured per-layer +67–73 % and a 15.5 % attention share; B independently measured **+14.7 %**
  (GLA-S all, eager, fp32 gate path, exclusive window); last-8 +6.1 %, last-4 +3.2 % `[measured-B]`.
  Cost lines carry **p = 2–15 %**; a 100-step **on-target probe** at execution (≈¥0.5) aborts the pilot
  if p > 15 %.
- **Identity / step-0 cost:** fp32 logits `max|Δ| = 1.36–1.53e-05` `[measured]` (A: 5.34e-5 on the real
  model `[measured-A]`); **bf16 criterion loss delta = +2.53e-4 nat** over 10 real windows
  `[measured-A]` (gate ≤0.005 nat). "No step-0 cost" is therefore stated as *≤0.005 nat in bf16*,
  not exact.
- **Headline unchanged:** the non-GLA repaired checkpoint (held-out + chat) stays the deliverable and
  the serving model; the GLA checkpoint is exported separately and adopted only if all GC gates pass.

---

## 1. Variant definition (exact; and what it is not)

`z_t = W2 · W1 x_t + b`, `g_t = min(z_t, 0)` (log decay, fp32), `decay_t = exp(g_t)`, one decay per
head (all 64 key channels of a head share it; v is untouched).

* This is **GLA-S** (input-dependent scalar per head) = the G=1 member of the grouped-GLA family.
  **Not** full per-channel GLA, **not** "GLA" without qualification. Every occurrence in this plan and
  in the final decision says "GLA-S".
* Parameterization note: the charter's `g = log σ(W_g x + b)` with `b = log γ` is inconsistent
  (`σ(log γ) ≠ γ`). The delivered code uses the direct log-decay form `g = min(W2(W1x)+b, 0)`,
  `b = log γ`, so at init `exp(g) = γ` exactly and the kernel reduces to the scalar fast kernel
  (constant-gate equivalence **relative 2.2e-7** `[measured]`). The σ-form with `b = logit γ` is
  mathematically equivalent but not used.
* Gate compute: 11,440 MAC/token/layer × 20 ≈ 0.02 % of model FLOPs `[derived]`; memory +229 k params,
  gate activations fp32 `[B,L,H]` ≈ 180 kB/batch `[derived]`.
* **Gate path precision:** gate projection, log-decay, cumulative sums, masks and `T` in **fp32**;
  only `q@k`, `(qk·mask)@v` and `k^T v` in the activation dtype `[measured-B: bf16 cumsum gives 3.06 %
  mask error; the delivered kernel keeps the gate path fp32]`. The fp32 mask is `[B,H,nc,C,C]` fp32 = 22·16·128·128·4 B =
  **23 MB/layer** (462 MB/model; ≈0.9–1.4 GB peak with temporaries at B=1). The 3070 fits it at B=1;
  the real run is batch 16/GPU on 96 GB cards, so this is not the binding limit.
* **Gate registration:** `msr.gate` is a real submodule (`HeadGate`), parameters fp32; it appears in
  `model.parameters()` (+229,240), `state_dict()` (+60 keys for G=1 r=8), DDP and `save_pretrained`
  `[measured]`. `gla_convert.py` implements conversion, a loader, `pin_gates_fp32`, and a save→load round-trip test
  (gate tensors bit-equal) `[measured: 13/13 tests pass]`; `gla_train_patch.py` is the delivered
  P8 optimizer/LR module (absolute `lr_abs` groups, freeze callback with trainer binding, pre-spend
  LR check; `--selftest` passes) `[measured]`.

---

## 2. Parameter cost table (`[derived]`; `per-layer = r·d + r·H·G + H·G`)

| variant | params/layer | total | % of 504 M | input-dependent | status in this round |
|---|---:|---:|---:|---|---|
| **GLA-S G=1 r=8 (recommended)** | 11,462 | **229,240** | **0.0455 %** | yes, scalar/head | **delivered + measured** |
| GLA-S last-4 layers (V2) | 11,462 | 45,848 | 0.0091 % | yes, partial depth | costed only (§9) |
| GLA-S r=4 / r=16 | 5,742 / 22,902 | 114,840 / 458,040 | 0.023 / 0.091 % | yes | parameter options |
| grouped G=8 r=8 (GLA-G8) | 12,848 | 256,960 | 0.0510 % | yes, 8-channel groups | **not delivered**; kernel not production |
| per-channel r=8 (needs G=64 kernel) | 23,936 | 478,720 | 0.0950 % | yes | not delivered |
| per-head linear d→H | 30,998 | 619,960 | 0.1230 % | yes | alternative bottleneck |
| full d→H·kd (old +39.7 M figure) | 1,983,872 | 39,677,440 | 7.8697 % | yes | rejected (§9) |

The previous +39.7 M figure was the **full d→d** gate; GLA-S is 173× smaller. Parameter cost is not
the obstacle — the kernel is.

---

## 3. Kernel: what is delivered, what is measured, what is not

**Delivered (`scripts/repair/gla_kernel.py`, `gla_bench.py`, `gla_convert.py`, `gla_tests.py`):**
- `HeadGate` fp32 + `gla_chunkwise` G=1 chunkwise kernel (C=128, exact cumulative-gate mask). The
  **G=1 path keeps the scalar kernel's `T @ U_flat` contraction** but with a *data-dependent*
  per-batch scan matrix `T[b,h,i,j] = exp(Ce_i − P_j)` built from per-token cumulative log-decays
  (the scalar constant-T closed form does not survive unchanged; the grouped-subgroup algebra
  `einsum("bhgnm,bhmgk->bhngk")` belongs only to the **non-delivered G>1** kernel).
- Conversion/loader/export + tests + the delivered P8 optimizer module. `gla_tests.py`: **17/17 pass**
  `[measured]` (16 fast + real-model identity): real-model fp32 identity (1.36–1.53e-05),
  constant-gate **forward and gradient** equivalence (2.2e-7 / 2.7e-7), registration/state-dict,
  save→load bit-equal gate tensors, converted-load gate count + fp32 gates on a bf16 model,
  **absolute per-group LR** (`lr_abs`: core 0/5e-6/2e-6 vs gate 2e-4/1e-4), freeze callback with
  **no kwargs** (4.57 call signature), param-group wd=0, frozen-core bit-identical + gates move,
  gate-gradient audit, G>1 raises `NotImplementedError`, **T13 `GateStatCheck`** (pass at init, fail
on bias drift; relative decay bound, design-γ exempt), **T14 env rung LRs** (env wins over JSON; R1/R2/R3 table), **T15 training-path loader** (bf16 model,
fp32 gates, assert rejects bf16 gates);
`gla_train_patch.py --selftest` passes (incl. GC1 callback).
- **G>1 grouped path is NOT delivered.** The first prototype's einsum ordering was wrong (A B5 /
  B B3 measured the crash); A's corrected vectorised design still costs **16.928 ms/layer vs 2.265 ms
  scalar (+647 %)** `[measured-A]` ⇒ ≈+97 % end-to-end at B=1 — unaffordable in this envelope. The
  shipped code raises a clear `NotImplementedError`; no crashing path and **no priced G=8 branch** until
  a production kernel is delivered, tested and measured.

**Measured kernel cost (exclusive-window, 3070, bf16, seq 2048, C=128, B=1, fwd+bwd)** `[measured-A,
measured-B]`:

| arm | per-layer kernel | end-to-end 504 M (baseline 301.5–312.6 ms) |
|---|---:|---:|
| scalar baseline | 2.265–2.330 ms | — |
| GLA-S G=1 | 3.884–3.924 ms (+67–73 %) | **+10.3 % derived (A)** / **+14.7 % measured (B)** |
| GLA-S last-8 | — | +6.1 % `[measured-B]` |
| GLA-S last-4 | — | +3.2 % `[measured-B]` |
| grouped G=8 (corrected prototype) | 16.928 ms (+647 %) | ≈+97 % (B=1) `[measured-A]`, unusable |
| grouped G=8 (loop prototype) | 26.795 ms (+1050 %) | +162 % (B=1) — not the delivered design |

**Contaminated measurement excluded:** an early exact-config smoke (`gla_smoke.py`, bnb AdamW8bit) run
while the GPU was shared reported +577 %, with min 1.77 s vs median 2.64 s and a baseline 25 % above the
exclusive-window number; it is arithmetically incompatible with the measured attention share. It is
quarantined as `logs/repair_v21_planner/gla_time_CONTAMINATED_DO_NOT_USE.json` and **must not be cited**.
The plan carries the A/B exclusive-window evidence instead (2–15 %).

**Not measured:** 2×PRO6000 compensated/compiled batch-16 step time (no cloud spend). The runbook's
**100-step on-target probe** (≈¥0.5, §6 GC0c) measures it on the rented instance before the ladder and
aborts if the penalty exceeds 15 %.

**Scope declaration (GC4):** the GLA export is **training/chunkwise-evaluation only** in this round.
Decode/prefill stay on the scalar-γ path; the export is therefore labelled `training-only` and the
**non-GLA repaired chat model remains the serving model**. The P8 patch list in §7 includes the
recurrent/parallel GLA paths as future work; adopting a GLA serving path requires GC4b (32-token
teacher-forced parity ≤1e-2 fp32), which this round does not claim.

---

## 4. Insertion point and schedule (post-D, rung-by-rung early stop, same instance)

**Insertion: after the full repair, post-D.** The approved R2 (C then D) executes once, unchanged; D
produces the approved chat model from the non-GLA C-end checkpoint. The instance stays warm; the
**C-end checkpoint** is converted in-process to GLA-S and the ladder runs; the GLA export is
**heldout-only** (no chat SFT, not a serving model).

**Rung-by-rung ladder (every rung is a separate short run; a failed probe means the next run is never
started — this is what makes E[spend] ≈¥6 real):**

| rung | run | steps | cum tokens | core `lr_abs` | gate `lr_abs` | per-rung gate |
|---|---|---:|---:|---:|---:|---|
| R0 | `gla_convert.py` in-process | — | 0 | — | — | GC0a/GC0b |
| R1 | `tasks/gla_r1.json` (+ 763-step plan) | 763 | **50 M** | **0.0** (DDP-safe freeze via zero LR, not `requires_grad`) | **2e-4** | in-run eval → ctx probe → **50 M trend gate** |
| R2 | `tasks/gla_r2.json` (763-step plan) | 763 | **100 M** | **5e-6** | 2e-4 | eval → probe → continue only on positive trend |
| R3 | `tasks/gla_r3.json` (763-step plan) | 763 | **150 M** | **2e-6** | **1e-4** | eval → probe; R3 only under GC5/underspend rule |

- Each rung starts from the previous rung's export via `load_gla(model_dir, dtype=bf16)` +
  `pin_gates_fp32` (fresh optimizer; warm compile cache; ≈¥0.5 per extra start). The alternative
  "rewrite plan steps=1526 and `--resume`" is supported by the plan hot-reload but **not used**: a
  rung export boundary is simpler and avoids E18 reschedule/LR fragility. This satisfies Reviewer A
  r2 C1's requirement (no single 2,289-step run can be started before the 50 M decision).
- **Per-rung env wiring (A final item 2):** `gla_train_patch.resolve_lrs(cfg)` merges the task
  JSON keys with the **environment**, which wins: `GLA_CORE_LR` ∈ {0, 5e-6, 2e-6} and
  `GLA_GATE_LR` ∈ {2e-4, 2e-4, 1e-4} for R1/R2/R3. The runbook exports both before every run;
  `build_param_groups(...)` reads them when explicit values are not passed, so a missing/typo env
  cannot silently put R1's core on the plan LR or R3's gates on 2e-4 (a `resolve_lrs` test, `T14`,
  proves the env wins over the JSON keys). The pre-spend check at steps 1/3/764 calls
  `print_group_lrs` and asserts **both** groups' effective LRs.
- **Training-path fp32 pin (B final item 2):** the converted checkpoint's gate tensors are fp32 on
  disk, but `from_pretrained(..., dtype=torch.bfloat16)` in `train.py` would cast them to bf16. P8.2
  therefore calls `pin_gates_fp32(model)` **immediately after the model load** (before the optimizer
  groups) and `assert_gates_fp32(model)` at the pre-spend check (step 1), which must print
  **229,240**; the interim loader `load_model_for_gla` does load_gla + pin + assert. Test **T15**
  loads a converted checkpoint on the bf16 training path, gets fp32 gates, and proves the assert
  rejects a bf16 gate.
- **GC1 callback delivered (A final item 1):** `gla_train_patch.GateStatCheck(gates, steps=(152,305))`
  computes, per gate, `|median Δb|` vs the init bias and the max bias-level decay
  `exp(clamp(b, max=0))`, logs them, and **hard-fails** outside GC1's bounds: **`|median Δb| ≤ 0.05`
  absolute**, and a **decay bound relative to each gate's init** `dec ≤ max(0.999, init_dec + 0.002)`.
  The relative bound is required by the repair plan: the C-end checkpoint is built with
  `--gamma-heads design`, so revived heads have γ≈0.999992…0.999999 and an absolute 0.999 bound
  would false-fail at step 152 with **zero drift** (aborting R1 at ~¥1.3). Design-γ heads are
  therefore exempt from the absolute 0.999 bound by construction; only an upward drift beyond their
  own init+0.002 (or any head drifting > +0.002) fails. Test **T13b** covers this. It binds the trainer and needs no kwargs (4.57 signature). Test `T13`
  proves it passes at init and raises on a simulated 0.2 bias drift and on a near-1 decay.
- **Absolute LR plumbing (A C2ii / B C1-2):** `scripts/repair/gla_train_patch.py` —
  `build_param_groups(model, wd, gate_lr, core_lr)` gives the core group `lr_abs = {0, 5e-6, 2e-6}`
  and the gate group `lr_abs = {2e-4, 2e-4, 1e-4}` with **wd=0**; patched `plan.py::_set_lr` is
  `g["lr"] = g.get("lr_abs", plan_lr * g.get("lr_mult", 1.0))`, so the old bug (gates trained at the
  plan LR 5e-6 ≈ 40× too slow) is impossible. **Pre-spend check at steps 1/3/764** prints all group
  LRs and asserts gate=2e-4, core=0, then core=5e-6 after unfreeze; CPU tests T6/T9/T10 prove core
  bit-identical while frozen, gates moving, and the callback working with **no kwargs** (4.57 calls
  `on_step_begin(args, state, control)`); the callback binds the trainer like `plan.py` does.
- Gate lr = **2e-4** (R3 1e-4), never 5e-4: at 5e-4 `b=log γ` could move ~0.38 over 50 M (silent
  γ-reset). **Gate-stat check at steps 152/305 (≈10/20 M)** via the delivered `GateStatCheck`: `|median Δb| ≤ 0.05` absolute, and the
  decay bound **relative to each gate's init** `dec ≤ max(0.999, init_dec + 0.002)` — design-γ
  revived heads (γ≈0.999999) are exempt from the absolute 0.999 by construction (GC1).
- At init `W2=0` ⇒ **W1.weight grad exactly 0**: R1 trains only `W2`/`b` (LoRA-style cascade, A
  measured; test T7); the low-rank basis starts learning after `W2≠0`.
- Data `data_cache/repair_anneal`; in-run `eval_loss` on `data_cache/val_pack` = the 4,454,400-token
  criterion; `eval_steps=save_steps=763`.
- Cleanup before the ladder: delete checkpoint dirs not needed by the repair deliverables so
  `min_free_gb=30` is satisfied (the repair plan's own pruning already leaves ~30–40 GB; the ladder
  writes 3×≈3.1 GB checkpoints).

## 5. Cost table in ¥ (itemised, single-counted, rung-by-rung; sign conventions stated)

**Constants.** 1 B tokens = **¥38.5407** (10 % eval/save/restart overhead already inside — no ×1.1).
Token line = `tokens × 38.5407/1B × (1+p)`, p = measured kernel penalty **2–15 %** (A derived +10.3 %,
B measured +14.7 % at B=1; GC0c replaces the carry with an on-target measurement at execution).
**Fixed (post-D, same instance):** one GLA-graph compile with warm inductor cache **≈¥1.86** +
in-process conversion **≈¥0.50** = **¥2.36**; **no** extra D restart or new instance; **≈¥0.50 per
additional rung start** (R2, R3) because the rung-by-rung design needs one warm start each; export
**≈¥0.50** only if adopted. **Probes:** C-end `Δ_marginal` is the repair's paid G3 probe; one
`plan_eval --ctx-ablation` per rung reached ≈¥0.85. In-run evals are inside the 10 % overhead.
**Sign conventions:** `Δ_marginal = L(tail|512) − L(tail|1792)`; adoption requires
`Δ_marginal_adapted − Δ_marginal_C-end ≥ +0.02` (delta vs C-end, positive = more effective context);
the repair's absolute +0.05/+0.08 is not the GLA gate.

| line | R1 (50 M) | R2 (100 M) | R3 (150 M) |
|---|---:|---:|---:|
| tokens ×(1+p), p = 2–15 % | 1.97–2.22 | 3.93–4.43 | 5.90–6.65 |
| fixed (GLA compile + conversion) | 2.36 | 2.36 | 2.36 |
| extra rung starts | 0.00 | 0.50 | 1.00 |
| ctx probes (one per rung reached) | 0.85 | 1.70 | 2.55 |
| export if adopted | 0.50 | 0.50 | 0.50 |
| **stop-and-adopt at this rung** | **≈5.7–5.9** | **≈9.0–9.5** | **≈12.3–13.1** |
| **stop-and-revert (no export)** | ≈5.2–5.4 | ≈8.5–9.0 | ≈11.8–12.6 |

`[derived]`. Cross-checks: A 5.3–6.3 / 8.0–9.9 / 11.3–12.5; B 5.9–6.4 / 8.9–9.9 / 11.1–12.4.
**Default 100 M worst ¥9.5 ≤ the full-repair GLA cap ¥11.86**; R3 worst ¥13.1 needs cap ≥13.3
(repair ≤¥234.7). The rung-by-rung design means a 50 M failure costs **≈¥5.3**, not the 150 M total.

**Expected spend = ¥6.1** (joint masses: pass@R1 .15, pass@R2 .10, pass@R3 .05, no-pass .70;
`E = .15·5.8 + .10·9.25 + .05·12.7 + .70·5.3`; P(pass|continue)=1.0 is stated explicitly) `[derived]`.

**Money source / S5 ledger.** Combined stop **¥248.0** (hard cap ¥250). Repair unchanged: its own S5
¥240/17.0 h, committed **¥236.14**. `gla_draw_cap = 248.0 − repair_spend_at_C_end` (billing console).
At full repair commitment: cap **¥11.86** ⇒ **default rungs R1–R2 only** (worst ¥9.5). R3 only if
`repair_spend_at_C_end ≤ ¥234.7` (cap ≥¥13.3, covers R3 worst ¥13.1) **and** the R2 trend is positive.
No repair tokens are cut. If the repair overruns to ¥241.19, cap = **¥6.81**: **R1 fits at any
p∈[2,15 %] (worst ¥5.93 ≤6.81); R2/R3 do not** ⇒ defer or use a separate short instance (+≈¥2) at the
Lead's explicit choice.
**Wall clock (definitions stated):** GPU-billed = repair **16.868 h** + GLA **0.79 h** (runs 2,289
steps ≈0.38 h + compile/starts/probes ≈0.41 h) = **17.66 GPU-h** ≈ 16.868·13.97 + 0.79·13.97 =
**¥247.2** including staging (¥0.49 inside the repair commitment) ≤ ¥248 ✓; **elapsed wall** ≈ 2 h
staging + 17.66 h GPU + slack ≈ **19.7–20.0 h** (combined wall stop 20.5 h).

**Failed-pilot accounting.** R1 trend-gate stop ≈¥5.2–5.4; R2 revert ≈¥8.5–9.0; R3 revert ≈¥11.8–12.6.
Reported with the measured ladder numbers.

## 6. Gates and rollback (numeric; main-goal protection first)

| gate | when | pass condition | fail action |
|---|---|---|---|
| **GC0a fp32 identity** | before training | `max|Δlogits| ≤ 1e-4` fp32 real tokens (1.36–1.53e-05 ours, `5.34e-05` A) | do not train; conversion bug |
| **GC0b bf16 step-0 cost** | before training | **paired** `plan_eval.py` runs on the same 2-window/file subset: base C-end vs converted, `|Δloss| ≤ 0.005 nat` (measured **+2.53e-4** `[measured-A]`) | do not train; accept only as documented transient if ≤0.01 with Lead sign-off |
| **GC0c on-target kernel probe** | before ladder | run `tasks/gla_probe.json` (a **100-step plan**, not `--max_steps`); measure steps 20–100 after compile: GLA-S kernel penalty **≤15 %**; abort if >15 % (≈¥0.5) | abort pilot; GLA cost claim withdrawn |
| **GC1 gate stability** | **steps 152/305 (10/20 M) via the delivered `GateStatCheck` callback**, and R1 eval | `|median Δb| ≤ 0.05` absolute; decay bound **relative to init** `dec ≤ max(0.999, init_dec + 0.002)` (the repaired **design-γ heads** start at ≈0.999999 and are exempt from the absolute 0.999); criterion ≤ C-end + 0.01, no NaN, W2 non-zero | stop at 50 M; revert |
| **GC2 held-out** | every rung | criterion ≤ **C-end + 0.02** (main-goal protection; headline is unchanged anyway) | revert immediately |
| **GC3 context (delta vs C-end)** | **after each rung's short run** (rung-by-rung design) | **`Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` CFE AND ≥ +0.02 wiki** (delta, not the absolute +0.05/+0.08); `Δ_ablate ≥ C-end − 0.02`; validation row ≤5e-3 | no pass → next rung; **50 M trend gate**: if the delta is < +0.02 CFE at 50 M, stop at rung 1 and report (no 100/150 M spend) |
| **GC4 scope** | before export | export labelled `training-only`; decode/prefill parity only if P8.1 recurrent path delivered (32-token teacher-forced logits ≤1e-2 fp32), else training-only label and non-GLA serving | adopt only with the label |
| **GC5 adoption/export** | after ladder | all above + `verify_export` clean and its **printed key count must be 425** for G=1 r=8 (365 + 3 gate keys/layer ×20; command in §7); chat-val ≤2.60 only if a GLA+chat variant is ever created (none this round); GLA export heldout-only | revert; keep non-GLA headline |

**Rollback is exact:** the pre-conversion C-end checkpoint and the non-GLA exports are untouched; a
reverted pilot changes no repair artifact. A failed pilot is reported as: measured identity, measured
kernel penalty, the ladder's `Δ_marginal`/criterion numbers, spend, and the exact failure point —
replacing the old unmeasured 15–35 % rejection.

**Expected outcome:** P(GC3 delta ≥+0.02 by 150 M) ≈ **0.30** `[assumption]` (baseline `Δ_marginal ≈0`;
100–150 M adaptive-decay tokens on a converged model may be too few). Expected spend ≈**¥6–8**
(most mass stops at the 50 M rung). Even on success, the additional goal is reported as
**partially met (GLA-S, not full per-channel GLA)**.

---

## 7. Runbook (rung-by-rung; every artifact is a delivered file or exact content written in step 2)

**Step 0p — verify the applied P8 patches (already in the tree; no re-apply).** If starting from a
clean checkout, the copy commands below create the two `retnet_hf/` modules; on the delivered tree
they are already present, so just verify `from retnet_hf.gla_kernel import HeadGate` and run the tests.
```
cd /root/autodl-tmp/RetNet
cp scripts/repair/gla_kernel.py        retnet_hf/gla_kernel.py        # resolves P8.1's `from .gla_kernel`
cp scripts/repair/gla_train_patch.py   retnet_hf/gla_train_patch.py   # P8.2/P8.3 optimizer + lr_abs
# P8.1: RetNetHFConfig gains gla_rank/groups; MultiScaleRetention.__init__ creates
#       `self.gate = HeadGate(d, H, rank, groups, gamma=self.gamma.data)` when gla_rank>0;
#       forward routes mode=="chunkwise" through gla_chunkwise (recurrent/parallel stay scalar for now).
# P8.2 (training path) - exact code; core MUST be bf16, gates MUST be fp32:
#   model = RetNetForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)   # core bf16, repair regime
#   # interim before P8.1 native build: model = gla_train_patch.load_model_for_gla(model_dir)
#   gla_train_patch.pin_gates_fp32(model)                                        # gates stay fp32
#   # step-1 pre-spend assert:
#   assert next(model.parameters()).dtype == torch.bfloat16
#   assert next(model.blocks[0].msr.gate.parameters()).dtype == torch.float32
#   n_gate = gla_train_patch.assert_gates_fp32(model)   # == 229,240 for the real checkpoint
#   groups = gla_train_patch.build_param_groups(
#       model, args.weight_decay,
#       gate_lr=gla_train_patch.gate_lr_from_env(),     # GLA_GATE_LR (2e-4 R1/R2, 1e-4 R3)
#       core_lr=gla_train_patch.core_lr_from_env())     # GLA_CORE_LR (0 R1, 5e-6 R2, 2e-6 R3)
# P8.3: plan.py::_set_lr body = gla_train_patch.apply_lr_abs(optimizer, plan.lr_at(step)).
# P8.4: optional single-run FreezeCoreUntil; the rung-by-rung design uses absolute core lr_abs=0 in R1.
# P8.5: gc1_cb = gla_train_patch.GateStatCheck(gla_train_patch.gates_of(model), steps=(152,305));
#       gc1_cb.bind(trainer)   # logs |median Δb| / max decay, hard-fails GC1 bounds, no kwargs needed
python -m pytest tests -q
python scripts/repair/gla_tests.py            # must print 17/17 pass (16 fast + identity)
python scripts/repair/gla_train_patch.py --selftest   # GC1 callback + rung env LRs + freeze + lr_abs
export GLA_CORE_LR=0 GLA_GATE_LR=2e-4                   # R1; R2: 5e-6/2e-4; R3: 2e-6/1e-4
# pre-spend check prints BOTH group LRs at steps 1/3/764 (gates 2e-4/1e-4; core 0 -> 5e-6)
# evaluator sanity: converted checkpoint must report the gate params (not silently drop them)
python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla
# expect: 229,240 gate params on load, all fp32 on the bf16 model, max|dlogits| <= 1e-4  (core bf16, gates fp32)
python - <<'PY'
import torch
from scripts.repair.gla_train_patch import load_model_for_gla, assert_gates_fp32
m = load_model_for_gla('checkpoints/retnet_500m_repair_heldout_gla')   # core bf16, gates fp32
assert next(m.parameters()).dtype == torch.bfloat16
assert next(m.blocks[0].msr.gate.parameters()).dtype == torch.float32
print('gate params (fp32):', assert_gates_fp32(m))                     # must print 229,240
PY
```

**Step 2 — write the task/plan JSONs (numbered; exact content below).**
```
# 2a) tasks/gla_probe.json: 100-step probe plan (GC0c)
# 2b) tasks/gla_r1.json + tasks/plan_gla_r1.json   (763 steps, core lr_abs=0,    gate 2e-4)
# 2c) tasks/gla_r2.json + tasks/plan_gla_r2.json   (763 steps, core lr_abs=5e-6, gate 2e-4)
# 2d) tasks/gla_r3.json + tasks/plan_gla_r3.json   (763 steps, core lr_abs=2e-6, gate 1e-4)
```
```json
{"name":"gla_r1","model_dir":"checkpoints/retnet_500m_repair_heldout_gla",
 "output_dir":"checkpoints/repair_v21/gla_r1","plan":"tasks/plan_gla_r1.json",
 "nproc":2,"master_port":29500,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":16,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"eval_batch_mult":2,"save_total_limit":3,"seed":1234,
 "resume":false,"auto_restart_max":0,"restart_wait_min":3,
 "core_lr":0.0,"gate_lr":2e-4}
```
```json
{"plan_version":1,"seq_len":2048,"min_free_gb":30,
 "stages":[{"name":"gla_r1","data_dir":"data_cache/repair_anneal","mode":"flat",
            "steps":763,"gc":false,"min_shards":30}],
 "lr":{"peak":5e-06,"min":5e-06,"warmup":0},
 "save_steps":763,"eval_steps":763,"val_dir":"data_cache/val_pack"}
```
(`gla_r2`/`gla_r3` identical except `model_dir` = the previous rung export, `output_dir`, and
`core_lr`/`gate_lr` = {5e-6, 2e-4} / {2e-6, 1e-4}; each plan has its own 763-step JSON.)

**Step 3 — convert + gates (GC0a/GC0b/GC0c; no training until all pass).**
```
python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout \
    --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all
python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla
# GC0b paired bf16 loss on identical windows:
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout \
    --files chinese_fineweb_edu_v2,wikipedia_zh --max-windows-per-file 2 --tag gla_bf16_base
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout_gla \
    --files chinese_fineweb_edu_v2,wikipedia_zh --max-windows-per-file 2 --tag gla_bf16_conv
# GC0c probe (100 steps; measure steps 20-100 after compile; abort if penalty >15%)
python run_task.py --config tasks/gla_probe.json
```

**Step 4 — R1 (50 M): run, then the decisive 50 M trend gate. NO training before this gate.**
```
export GLA_CORE_LR=0 GLA_GATE_LR=2e-4                     # R1 absolute LRs (env wins over JSON)
python run_task.py --config tasks/gla_r1.json          # 763 steps; GateStatCheck at 152/305
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gla_r1 \
    --by-position --ctx-ablation --tag gla_r1_50m
# stop-and-revert if Δ_marginal(gla) − Δ_marginal(C-end) < +0.02 CFE or criterion > C-end+0.02
# revert = delete gla_r1 checkpoint dir; the non-GLA repair deliverables are untouched (~¥5.3 spent)
```

**Step 5 — R2 (100 M) only if R1 passed the trend gate.**
```
export GLA_CORE_LR=5e-6 GLA_GATE_LR=2e-4                  # R2 absolute LRs
python run_task.py --config tasks/gla_r2.json          # from the R1 export; 763 steps
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gla_r2 \
    --by-position --ctx-ablation --tag gla_r2_100m
```

**Step 6 — R3 (150 M) only if `repair_spend_at_C_end ≤ ¥234.7` and the R2 trend is positive.**
```
export GLA_CORE_LR=2e-6 GLA_GATE_LR=1e-4                  # R3 absolute LRs
python run_task.py --config tasks/gla_r3.json
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gla_r3 \
    --by-position --ctx-ablation --tag gla_r3_150m
```

**Step 7 — adopt or revert, then shut down.**
```
# adopt: export (heldout-only) and verify; printed key count MUST be 425 for G=1 r=8
cp -r checkpoints/repair_v21/gla_r<N> checkpoints/retnet_500m_repair_heldout_gla_final
python - <<'PY'
import json, struct
p = 'checkpoints/retnet_500m_repair_heldout_gla_final/model.safetensors'
with open(p, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
ks = [k for k in h if k != '__metadata__']
print('keys', len(ks), 'expected 425'); assert len(ks) == 425
assert not any(k.startswith('_orig_mod.') for k in ks)
PY
# then stop the instance. NOTE: the repair runbook's "stop after D" step is DEFERRED until this
# GLA addendum completes; the non-GLA deliverables are already exported before the ladder starts.
```

**Artifacts delivered:** `gla_kernel.py` (GLA-S kernel + gate), `gla_convert.py` (convert/load/check,
`pin_gates_fp32`), `gla_train_patch.py` (P8 optimizer/LR module: absolute `lr_abs`, `FreezeCoreUntil`, **`GateStatCheck`**
(GC1), env rung LRs, pre-spend group-LR print, `--selftest`), `gla_bench.py`,
`gla_probe.py`, `gla_tests.py` (**13/13 pass**: identity, forward+gradient equivalence, registration,
round-trip, converted-load gate count/fp32, absolute LR groups, freeze callback no-kwargs, group wd,
frozen-core invariance, gate-grad audit, G>1 `NotImplementedError`), `gla_smoke.py` (quarantined run).
Task/plan JSONs are written in Step 2 (planner's write scope this round is `scripts/repair/gla_*.py`
and `GLA_*.md`; the exact content is above).

## 8. Risk register

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | GLA-S adaptation does not move `Δ_marginal` even though gates learn | 0.60 | none to headline | 50 M trend gate → stop at ≈¥6 (expected); full probe at 50 M | GC3 |
| R2 | ladder damages held-out | 0.25 | medium | GC2 per rung; lr 2e-4/5e-6; revert | GC2 |
| R3 | kernel slower on the real 2-card config than the 2–15 % carry | 0.30 | ≤¥1.3 | GC0c 100-step probe aborts >15 %; last-4/last-8 fallback (3.2/6.1 % measured-B) | GC0c |
| R4 | decode/prefill mismatch (GLA export decodes scalar γ) | 0.90 if served | medium | training-only label; non-GLA model remains serving; P8.1 recurrent path required before any serving claim | GC4 |
| R5 | gate LR too high silently resets γ (lead check) | 0.20 | medium | lr 2e-4, gate-stat checkpoint at 10–20 M (`|Δb|≤0.05`, decay bound relative to init `dec ≤ max(0.999, init_dec+0.002)`) | GC1 |
| R6 | repair overruns → GLA draw shrinks | 0.20 | small | `gla_draw_cap` rule; 50 M-only or defer; separate short instance fallback | billing console |
| R7 | grouped G=8 branch mistaken for delivered GLA | 0.30 | claim risk | label GLA-S everywhere; conditional branch inactive until a tested kernel ≤1.3×/layer exists | decision |
| R8 | wall-clock overrun | 0.15 | small | ≤150 M; combined GPU-billed 17.66 h and wall stop 20.5 h; probes bounded | S5 combined |

---

## 9. Rejected variants (measured/derived arithmetic)

1. **Full d→d gate (old +39.7 M):** 39,677,440 params (+7.87 %), +3.9 % pre-project compute, same kernel
   problem as grouped; no measured benefit at 504 M. Rejected on cost.
2. **Grouped G=8 with the current kernels:** A's corrected vectorised design measures
   **16.928 ms/layer vs 2.265 ms scalar = +647 %/layer ≈ +97 % end-to-end at B=1** `[measured-A]`
   (loop prototype +1050 % — not the delivered design). At p≈97 % a 100 M ladder costs
   ≈¥3.85×1.97 + fixed 2.36 + probes 1.7 + export 0.5 ≈ **¥12.1**, above the full-repair cap ¥11.86, and
   at 150 M ≈¥17.6 — unaffordable even if the kernel were production-grade. **Rejected this round;
   conditional branch inactive** until a delivered, tested production kernel measures **≤1.3× scalar
   per layer** (then a 100 M branch ≈¥10.5 per the Lead's decision envelope).
3. **Grouped G=8 last-2 layers:** 2×14.663 ms extra / 301.5 ms = **+9.7 %** end-to-end `[derived from
   measured-A per-layer]`; a 100 M ladder ≈¥3.85×1.097+2.36+1.7+1.0 ≈ **¥9.3** — plausible *if* a
   production kernel exists, but it only covers 2/20 layers (partial-depth variant) and has no quality
   evidence. Kept as the G=8 conditional branch (pilot ≈¥10.5) only behind the ≤1.3× kernel condition.
4. **In-run GLA-S from repair step 0:** penalty applies to ¥214.69 → +10.3–14.7 % = **¥22.1–31.6**,
   exceeding the ¥13.86 contingency; would need ~3,000–4,000 repair steps cut (¥7.6–10.1) and perturbs
   the repair loss curve. Rejected.
5. **In-run last-4 only (no ladder):** +3.2 % (B) × ¥214.69 ≈ **¥6.9**; cheaper, but gates train only on
   the anneal tokens with no `Δ_marginal` probe budget and no early-stop evidence; strictly less
   informative than the post-repair ladder. Rejected as the sole plan; kept as fallback if
   `gla_draw_cap` collapses.
6. **200 M ladder:** R3 (150 M) already costs ≈¥12.3–13.1 and requires the repair-underspend
   condition; a 200 M rung would be ≈¥15–16 (beyond the ¥248 combined stop even with no repair
   overrun) and would force a repair-token cut. Rejected; cap R3 at 150 M and default at 100 M.
7. **Longest-heads-only gate:** no kernel saving (mask is per head regardless); parameter savings
   negligible. Rejected.
8. **Separate short instance for GLA:** +≈¥2 compile/start plus instance-risk; only as the fallback if
   the repair overruns and the Lead wants the full ladder.

---

## 10. Local measurements actually run (commands + outputs; no cloud spend; exclusive windows only)

1. `python scripts/repair/gla_tests.py` → **13/13 pass** `[measured]` (13 fast + real-model identity):
   T1 real-model fp32 identity (1.36–1.53e-05), T2 constant-gate forward+gradient equivalence
   (2.2e-07 / 2.7e-07), T3 registration
   (`229,240` gate params / 60 state-dict keys for r=8), T4 save→load gate tensors bit-equal,
   T5 param-group wd=0/0.1 + lr split, T6 frozen core bit-identical + gates move, T7 gate-grad audit
   (W2 grads nonzero, W1 exactly 0 at init → nonzero after one step), T8 grouped G>1 raises
   `NotImplementedError`.
2. `python scripts/repair/gla_kernel.py` → parameter table: GLA-S r=8 = **11,462/layer, 229,240 total,
   0.0455 %**; full d→d = 39,677,440 (7.87 %) `[measured]`.
3. `python scripts/repair/gla_convert.py --check <dir>` → round-trip pass, gate tensors bit-equal,
   fp32 identity ≤1e-4 `[measured]`.
4. **Exclusive-window kernel/timing evidence (quoted from the reviewers, not re-run under contention):**
   A: baseline 2.265–2.330 ms/layer, planner GLA-S 3.884–3.924 ms (+67–73 %), corrected G=8 16.928 ms
   (+647 %); end-to-end baseline 301.5 ms, attention share 15.0–15.5 %, derived GLA-S all +10.3 %,
   last-4 +2.1 %; bf16 conversion criterion loss delta **+2.53e-4 nat** over 10 real windows
   (per-file −3.6e-4…+9.1e-4), fp32 real-model logit identity 5.34e-5; gate grads at init W2 6.9 /
   W1 exactly 0; gate-lr analysis (5e-4 moves b by ~0.38 over 50 M → use 2e-4) `[measured-A]`.
   B: baseline 312.6 ms, **GLA-S all +14.7 %**, last-8 +6.1 %, last-4 +3.2 % (eager, fp32 gate path,
   exclusive window) `[measured-B]`.
5. **Excluded/quarantined:** the early shared-GPU smoke (`gla_time_CONTAMINATED_DO_NOT_USE.json`,
   +577 %, min/median spread 1.77/2.64 s) — arithmetically incompatible with the measured attention
   share; not cited anywhere in this plan.
6. **Not measured:** 2-card compiled step time (GC0c probe at execution), decode-path throughput,
   the ladder's `Δ_marginal` trajectory (that is the pilot's job), and 2-rank DDP freeze behavior
   (paid-instance smoke).
