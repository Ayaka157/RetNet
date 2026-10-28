# GLA_PLAN_v1 — cheapest credible input-dependent GLA for the approved repair

Planner draft, 2026-10-25 09:5x Asia/Shanghai. Budget envelope: the approved repair's **¥250** hard cap
(repair committed ¥236.14, contingency ¥13.86, S5 ¥240/17.0 h). No cloud spend was made.
Evidence tags: `[measured]` = recorded in `logs/repair_v21_planner/gla_*.json` (this round, 3070/CPU);
`[measured-A]` = Reviewer A's independent 3070 timing relayed by the Lead (full r1 on disk);
`[file]` = repository path; `[derived]` = formula shown; `[assumption]` = justified guess.

---

## 0. Executive summary

**Recommended: input-dependent scalar decay (grouped GLA with G=1) on all 20 layers, low-rank r=8
(`W1: d→8`, `W2: 8→22`, `b=log γ`), 229,240 params = 0.045 % of the model, applied only after the
repair at the C-end checkpoint, with an early-stopping adaptation ladder 50 M → 100 M → 150 M tokens
and a hard 150 M cap.** Total incremental spend **¥9.3–13.3** (expected ≈¥11.5), paid from the repair's
¥13.86 contingency; **no repair tokens are cut** in the recommended path. Conversion is
function-preserving (`max|Δlogits| = 1.526e-05` `[measured]`). Expected gain: **Δ_marginal +0.05 CFE /
+0.08 wiki** if the ladder passes; honest probability **≈0.30** `[assumption]`; if it does not pass by
150 M we revert, keep the non-GLA repaired checkpoint as the headline, and report the measured failed
cost (≤¥13.3).

**Kernel cost is the binding constraint, and it is measured.** Per-layer kernel (3070, bf16, seq 2048,
C=128, fwd+bwd): scalar **2.330 ms**, G=1 **3.884 ms (+66.7 %)**, grouped-G=8 prototype
**26.795 ms (+1050 %)** `[measured-A]`. End-to-end 504 M model at B=1 is **301.5 ms** with attention
15.5 % of it `[measured-A]` ⇒ all-layers G=1 adds **+10.3 %** at B=1 (upper bound; compiled 2-card
batch-16 expected 2–10 % `[assumption, Lead bracket]`), last-4 adds **+2.1 %** `[derived]`, G=8 all
**+162 %** (unusable as-is). Post-repair tokens dominate the cash cost: 50/100/150/200 M =
¥1.93/3.85/5.78/7.71 before kernel overhead `[derived]`.

**G=8 is not affordable with a real (non-toy) kernel in this round.** It is costed and rejected in §9;
a production grouped kernel is a separate engineering item with its own measurement.

---

## 1. Variant definition (precise, and what it is not)

**Recommended variant V1 — input-dependent scalar decay (G=1), all 20 layers, rank 8:**
`z_t = W2 · W1 x_t + b`, `g_t = min(z_t, 0)`, `decay_t = exp(g_t)`, one decay per head
(`kd = 64` key channels share it). Per-head-group GLA with G=1; **not** full per-channel GLA.
Parameterization note (fixes the charter's inconsistent formula): the charter wrote
`g_t = log σ(W_g x_t + b_g)` with `b_g = log γ`; that is inconsistent (`σ(log γ) ≠ γ`). This plan uses
the direct **log-decay** form `g = min(W2(W1x)+b, 0)`, `b = log γ`, so at init `exp(g)=γ` exactly and
the kernel reproduces the scalar fast kernel (`max|Δ| = 6.1e-04` on a logit scale of 2,006 = 3e-7
relative `[measured]`). If the log-σ form is wanted, the bias must be `logit(γ)`; we do not use it.

**Alternatives costed here:** V2 = same gate on the last 4 layers only (**partial-depth** variant,
labelled); V3 = grouped G=8 r=8 (256,960 params, 0.051 %) on all layers (**needs a production kernel**;
measured prototype too slow); V4 = full per-channel low-rank r=8 (478,720 params, 0.095 %; kernel
requires grouping to be tractable, so it is really V3 with more params); V5 = full `d→d` gate
(39,677,440 params, 7.87 %) — rejected on cost (§9).

Gate compute overhead: `r·(d + H)` = 11,440 MAC/token/layer, ×20 = 229 k MAC/token vs ~1.0 G MAC/token
⇒ **0.02 %** `[derived]`. Parameter/optimizer cost negligible; memory +229 k params + fp32 gate
activations `[B,L,H,G]` = 1×2048×22×4 B = 180 kB/batch `[derived]`.

---

## 2. Parameter table (`[derived]`; formulas shown)

d_model=1408, H=22, kd=64, 20 layers, total 504,179,896.
`per-layer = r·d + r·H·G + H·G`.

| variant | params/layer | total | % of 504 M | input-dependent? | scope |
|---|---:|---:|---:|---|---|
| **V1 G=1 r=8 (recommended)** | 11,462 | **229,240** | **0.045 %** | yes (scalar/head) | all 20 layers |
| V2 G=1 r=8, last 4 | — | 45,848 | 0.009 % | yes | layers 16–19 only (**partial depth**) |
| G=1 r=4 / r=16, all | — | 114,840 / 458,040 | 0.023 / 0.091 % | yes | all |
| V3 G=8 r=8, all | 12,848 | 256,960 | 0.051 % | yes (per 8-channel group) | all; kernel not production-ready |
| V4 per-channel r=8, all (grouped impl.) | 23,936 | 478,720 | 0.095 % | yes (per channel) | needs G≥8 kernel |
| per-head linear `d→H` (no bottleneck) | 30,998 | 619,960 | 0.123 % | yes | all |
| V5 full `d→H·kd` (=old +39.7 M figure) | 1,983,872 | 39,677,440 | 7.87 % | yes (per channel) | all |
| static per-channel (no input dep.) | 1,408 | 28,160 | 0.006 % | **no** | for reference only |

The old +39.7 M / +7.9 % cost was the **full `d→d` gate**; the recommended gate is 173× smaller.

---

## 3. Kernel prototype, correctness and measured step time

Implemented: `scripts/repair/gla_kernel.py` — chunkwise GLA with cumulative-gate masks, C=128, single
level (exact for per-token gates), fp32 gates/cumsum/mask, bf16 matmul on activations. Every exponent is
a difference of cumulative log-decays in the safe direction, so no `exp(+large)` overflow for γ→0.1.
The data-dependent scan uses the same closed-form `T` matrix as the scalar kernel, generalised to
`T[b,h,g,i,j]` and contracted with `einsum("bhgnm,bhmgk->bhngk")` instead of the scalar `T @ U_flat`
(the scalar closed form does not survive unchanged — Reviewer B's earlier point is explicitly honoured).

**Conversion identity (`[measured]`, `logs/repair_v21_planner/gla_identity.json`):**
`python scripts/repair/gla_bench.py identity` — all 20 layers converted (W2=0, b=log γ), fp32 CPU,
256 real tokens: **max|Δlogits| = 1.526e-05**, pass gate ≤1e-4, gate params 229,240 registered.

**Kernel equivalence (`[measured]`, `gla_equiv.json` / this round's constant-gate test):** GLA with
constant gates vs `retention_fast.chunkwise_batched` scalar kernel: **max|Δ| = 6.104e-04** on a scale of
2,006 (3e-7 relative; fp32 cumsum vs `γ^Δ` rounding) — the kernel computes the same function.

**Per-layer and end-to-end step time (`[measured-A]`, 3070 bf16 seq 2048 C=128 fwd+bwd):**

| arm | per-layer kernel | end-to-end (504 M, B=1, 301.5 ms) | notes |
|---|---:|---:|---|
| scalar baseline | 2.330 ms | 301.5 ms | attention share 15.5 % |
| G=1 | 3.884 ms (+66.7 %) | **+10.3 %** all layers (B=1 upper bound; compiled 2-card 2–10 % `[assumption]`) | recommended variant |
| G=1, last 4 | — | **+2.1 %** `[derived: 4×1.554/301.5]` | partial-depth |
| G=1, last 8 | — | +4.1 % `[derived]` | partial-depth |
| G=8 prototype | 26.795 ms (+1050 %) | +162 % all / +16.2 % last-2 `[derived]` | prototype kernel, not recommended |

**Coverage:** training + chunkwise evaluation use the GLA kernel. Decode/prefill: the prototype's
`gla_recurrent_reference` is a correct reference loop but slow; the plan's P8 patch (runbook §8) makes
the gate a first-class `msr.gate` submodule and routes **all three** retention paths — chunkwise
(training/eval), recurrent (decode), parallel prefill via the chunkwise path — so the exported model does
not evaluate one function and decode another. If P8's decode path is not delivered, the GLA export is
marked **training-only** and the non-GLA export remains the serving model; this is a gate in §6.

**Not measured here:** 2-card PRO 6000 compensated/compiled step time (no cloud spend). We therefore
carry the kernel penalty as a **range 2–10 %** for V1 in all cost lines and reject V1 if the P0 probe on
the real config exceeds 15 %.

---

## 4. Insertion point and schedule (post-repair ladder)

Chosen: **post-repair, at the C-end checkpoint** (after the anneal, before the chat stage D). Why:
1. conversion is function-preserving, so the pre-forgetting repair quality is untouched at step 0 of
   the ladder; 2. the repair's own 85,000-step loss curve cannot be perturbed (main-goal protection);
3. the chat stage D can then run on the *chosen* model (GLA if adopted, non-GLA otherwise), so no
   separate chat replay is paid; 4. a failed pilot costs only the ladder, not repair tokens.

**Ladder (early stop at the first passing rung):**

| rung | cumulative tokens | phase | LR | gate/core |
|---|---:|---|---|---|
| R0 | 0 | convert C-end checkpoint (`b=log γ`, W2=0) | — | identity ≤1e-4 |
| R1 | 50 M | gates-only: core lr=0, wd=0; gate lr=5e-4, wd=0 | 5e-4 | core frozen (lr=0 group) |
| R2 | 100 M | unfreeze core at low LR | 5e-6 | all params |
| R3 | 150 M (cap) | continue | 2e-6 | all params |

Evaluation every 750 steps (49.15 M tokens) on `val_pack` (in-run `eval_loss` = the 5-file criterion
exactly); a **ctx probe** (`plan_eval.py --ctx-ablation`, both `Δ_ablate` and `Δ_marginal`) is run at the
candidate rung where the held-out condition is first met. LR groups and the frozen core are implemented
by optimizer **parameter groups** (`lr=0, wd=0` for the core in R1) — **never** by toggling
`requires_grad` mid-run (DDP-safety). The scheduler is per group; see P8 patch list in §8.

---

## 5. Cost table in ¥ (where the money comes from)

Constants: 1 B tokens = ¥38.5407 (10 % overhead included); 1,000 steps = ¥2.5258; contingency = ¥13.86.
Penalty p = measured kernel penalty of the chosen variant (V1: 2–10 %, carried as a range; V2: 0.4–2.1 %).

| line | formula | V1 G=1 all (p=2–10 %) | V2 G=1 last-4 (p=0.4–2.1 %) |
|---|---|---:|---:|
| conversion + identity/export check | 0.05 h × ₹13.97 | 0.70 | 0.70 |
| 3 extra cold starts (ladder run, D restart, export) | 3 × 0.07 h × 13.97 | 2.93 | 2.93 |
| ladder tokens 50 M | 1.93×(1+p) | 1.97–2.12 | 1.94–1.97 |
| ladder tokens 100 M | 3.85×(1+p) | 2.93–4.24 | 2.87–3.93 |
| ladder tokens 150 M (cap) | 5.78×(1+p) | 5.90–6.36 | 5.80–5.90 |
| in-run evals (every 750 steps; val_pack) | 6 evals × 0.05 | 0.30 | 0.30 |
| ctx probes at candidate rungs (2×) | 2 × 0.85 | 1.70 | 1.70 |
| D-stage kernel penalty if adopted | 12.63×p | 0.25–1.26 | 0.05–0.27 |
| **total: stop at rung 1 (50 M)** | | **8.27–8.42** | **8.24–8.27** |
| **total: stop at rung 2 (100 M)** | | **9.80–11.11** | **9.74–10.80** |
| **total: stop at rung 3 (150 M cap)** | | **12.77–13.23** | **12.67–12.77** |
| total: revert after 150 M with no pass | same as rung-3 line but no D penalty | 12.52–11.97 | 12.62–12.50 |

`[derived]` from the constants above. **All rungs fit the ¥13.86 contingency**; the recommended cap is
150 M (`≤¥13.23`, leaving ≥¥0.63 safety). A 200 M rung would cost ≈¥15.0–16.2 for V1 and is **rejected**
unless repair tokens are cut; the arithmetic for a 1,000-step cut is in §9.

**Money source: (a) the ¥13.86 contingency.** No repair token cut in the recommended path; the repair
stays at its approved 85,000 steps / ¥236.14. If the repair overruns to its S5 worst case ¥241.19, the
GLA draw shrinks to ≤¥6.8 → only the 50 M rung (V1) is affordable, or the pilot is deferred. A separate
short instance (≈+¥2 compile/start) is the fallback if the repair overruns and the user wants the full
ladder.

**S5 amendment (combined ledger).** Repair S5 stays ¥240/17.0 h for the repair itself. The same-instance
GLA add-on needs a combined ledger: **combined stop ¥248.0 / 18.0 h**, repair sub-cap unchanged
¥236.14 (`G0`-`G4`), GLA draw sub-cap **¥13.5** (so total ≤¥249.6). Arithmetic:
`236.14 + 13.23 = 249.37 ≤ 248?` — careful: if the repair spends its committed ¥236.14 and GLA worst
case ¥13.23, cumulative is ¥249.37 > combined stop ¥248; therefore the GLA draw cap must be
`248.0 − 236.14 = ¥11.86` when the repair is at full commitment. This means: **if the repair spend is
at committed (¥236.14), only rungs 1–2 are affordable for V1 (`≤¥11.11`); rung 3 needs either a repair
spend ≤¥234.7 or the explicit ¥250 hard cap with the Lead's approval.** We state the rule as:
`gla_draw_cap = min(13.5, 248.0 − repair_spend_at_C_end)`; measured at C-end from the billing console.
Wall clock: repair 16.87 GPU-h + ladder ≤0.60 h (150 M at ≤110 k tok/s) + 3 starts/evals 0.35 h ⇒
**≤17.9 h**, inside the 18.0 h combined stop.

---

## 6. Recovery gates and rollback (numeric, before/after)

| gate | when | pass condition | action on failure |
|---|---|---|---|
| **GC0 conversion identity** | R0 | `max|Δlogits| ≤ 1e-4` (measured 1.53e-05), gate params in `state_dict` (229,240), all three paths patched or training-only scope declared | do not train; fix conversion |
| **GC1 gates-only stability** | R1 end (50 M) | in-run criterion ≤ pre-C-end + 0.01 and no NaN; gate stats finite, `|Δγ|` bounded (decay ∈ [0.05, 1]) | revert to pre-conversion checkpoint; report |
| **GC2 held-out** | each rung | criterion ≤ pre-C-end + 0.02 (this is the main-goal protection; repair headline unchanged) | if > +0.02 at any rung → revert immediately |
| **GC3 context** | candidate rung (first rung passing GC2) | **Δ_marginal ≥ +0.05 CFE and ≥ +0.08 wiki** (the 2 k effective-length target; `plan_eval.py --ctx-ablation`); Δ_ablate ≥ pre − 0.02; validation row ≤5e-3 | not passed → continue to next rung; no pass by 150 M → revert |
| **GC4 decode/prefill** | before adoption | GLA decode path produces the same 32-token continuation as chunkwise eval within tolerance, or the export is labelled training-only and serving stays non-GLA | fail → training-only label, adopt only with the label |
| **GC5 adoption** | after ladder | all above and total spend ≤ cap; else revert | revert; keep non-GLA headline |

Rollback is exact: the pre-conversion C-end checkpoint is kept; no repair weights are modified by a
reverted pilot. Adoption adds a **separate export** (`retnet_500m_repair_heldout_gla`); the headline
stays the non-GLA repaired checkpoint. Probability of GC3 success by 150 M: **P ≈ 0.30** `[assumption]`
(the baseline `Δ_marginal ≈ 0`, and 100–150 M adaptive-decay tokens on a converged model may be too few);
P(fit within contingency) ≈ 0.95 `[derived from the table above]`.

---

## 7. Risk register

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | adaptation does not move `Δ_marginal` (gates learn but no effective-context gain) | 0.70 | none to main goal | early-stop ladder; revert; report measured failed cost ≤¥13.2 | GC3 |
| R2 | ladder damages held-out (unfreeze phase drifts) | 0.25 | medium | low LR (≤5e-6), GC2 per rung, revert at +0.02 | GC2 |
| R3 | kernel slower on 2-card compiled config than assumed (2–10 %) | 0.30 | small (≤¥1.3 over budget) | abort if P0 probe >15 %; use V2 last-4 (+0.4–2.1 %) | G0.7-GLA probe |
| R4 | decode/prefill mismatch (training vs serving function) | 0.40 | medium | P8 patches all three paths; otherwise training-only label + non-GLA serving | GC4 |
| R5 | G=8 temptation: production kernel not ready | 0.90 | — | G=8 rejected this round; separate engineering item | §9 |
| R6 | repair overruns, GLA budget shrinks | 0.20 | small | gla_draw_cap rule; drop to 50 M rung or defer; separate short instance fallback | billing console |
| R7 | wall-clock overrun | 0.15 | small | 150 M cap; combined 18.0 h stop; ladder on the same instance | S5 combined |

---

## 8. Runbook (exact commands; both checkpoints kept; adopt only if it wins)

**P8 patches (first, before any run; code snippets are in `scripts/repair/gla_bench.py` and `gla_kernel.py`):**
1. `retnet_hf/modeling_retnet.py`: `MultiScaleRetention.__init__` creates `self.gate = HeadGate(...)`
   when `config.gla_rank>0`; `forward` uses `gla_chunkwise` for `mode="chunkwise"` (training/eval),
   `gla_recurrent` for `mode="recurrent"` (decode, per-token gate), and the chunkwise path for
   `mode="parallel"` (prefill) — one function across all three paths;
2. gates are **fp32** parameters, registered submodules, exported in `model.safetensors` (state_dict
   gains `blocks.*.msr.gate.*` keys); config gains `gla_rank`, `gla_groups`, `gla_layers`;
3. `retnet_hf/train.py`: optimizer param groups — gates `lr=5e-4, wd=0`; core `lr` from the plan;
   R1 gates-only run sets the **core group `lr=0, wd=0`** (no `requires_grad` toggling → DDP-safe);
4. `--decay_1d` unchanged; gates are not 1-D so they need their own wd=0 group (explicit).

**Commands (on the repair instance, after C-end / G3; spends from contingency):**
```
# 1) convert function-preservingly, write the GLA checkpoint + gates into state_dict
python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout \
    --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all
python scripts/repair/gla_bench.py identity        # must print max|Δlogits| ≤ 1e-4
# 2) R1 gates-only (50 M): core group lr=0/wd=0, gate group lr=5e-4
python run_task.py --config tasks/gla_l1.json      # plan: 763 steps, save/eval 750, val_pack
# 3) GC1/GC2 at 50 M; GC3 ctx probe at the candidate
python scripts/repair/plan_eval.py --model checkpoints/gla_l1 --tag gla_r1 \
    --by-position --ctx-ablation
# 4) R2 unfreeze (50 M): resume from R1 with core lr=5e-6, gates 2e-4
python run_task.py --config tasks/gla_l2.json --resume
# 5) R3 up to 150 M if needed (LR 2e-6); stop early via ctrl
python run_task.py --ctrl next-checkpoint
# 6) adopt only if all gates pass: run the chat stage D on the GLA model, export both
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout_gla --tag gla_final \
    --by-position --ctx-ablation
```
`tasks/gla_l1.json`/`gla_l2.json`: seq 2048, chunk 128, bf16, AdamW-8bit, `fast_chunkwise:true`,
`save_total_limit:3`, `eval_steps:750`, `val_dir:data_cache/val_pack`, `min_free_gb:40`; data
`data_cache/repair_anneal` (the anneal mix, to target CFE/wiki without code domains).

---

## 9. Rejected variants (with the arithmetic)

1. **Full `d→d` gate (old +39.7 M assumption):** 39,677,440 params (+7.87 %) and 39.7 M extra
   MAC/token (+3.9 % compute) before any kernel; adaptation-token cost is unchanged but the kernel
   problem is identical to G=8; no measured benefit at 504 M scale. **Rejected on cost/benefit.**
2. **Grouped G=8 all layers with the current kernel:** measured prototype **+1050 % per layer**
   (+162 % end-to-end) `[measured-A]` → a 150 M ladder would cost ≈¥19.5–25, impossible; even 50 M
   ≈¥6.3–10.4 with poor odds. **Rejected until a production kernel is built and measured** (that
   engineering item is not funded here).
3. **G=8 last-2 layers:** derived end-to-end +16.2 % `[derived]`; 100 M ladder ≈¥8.3–8.7 + overhead
   ¥5.3 + D penalty ¥2.0 ⇒ ≈¥15.6 > contingency. **Rejected.**
4. **In-run GLA from step 0 (all layers):** kernel penalty applies to 214.69 → +10 % = ¥21.5 + =,
   exceeding the ¥13.86 contingency; to fit, cut 3,000 repair steps (¥7.58) + lose ≈0.02–0.03 nat
   (`1,000 steps = ¥2.5258`, measured repair slope 0.05 nat/B late). It also perturbs the repair loss
   curve being optimised. **Rejected for this budget.**
5. **In-run last-4 only (no post ladder):** end-to-end +2.1 % → ¥4.5 in-run; but gates start at
   identity and only 1.44 B tokens (anneal) train them, and there is no `Δ_marginal` probe budget;
   cheaper but strictly worse evidence/probability than the post-repair ladder. **Rejected as sole plan;
   kept as fallback if `gla_draw_cap` collapses.**
6. **200 M ladder for V1:** ≈¥15.0–16.2 > contingency; would need a 1,000-step repair cut (¥2.53) —
   then total ≈¥12.5–13.7 fits but the held-out cost is paid for an unproven context gain.
   **Rejected; 150 M cap.**
7. **Longest-heads-only gate:** parameter savings only (cost is kernel mask per head regardless);
   no kernel saving. **Rejected.**

---

## 10. Local measurements actually run (commands + output)

1. `python scripts/repair/gla_kernel.py` → parameter table printed; confirms
   r=8/G=1 **11,462/layer, 229,240 total, 0.0455 %** `[measured]`.
2. `python scripts/repair/gla_bench.py identity` → `layers=20 gate_params=229,240
   max|Δlogits|=1.526e-05` `[measured]`; JSON in `logs/repair_v21_planner/gla_identity.json`.
3. `python scripts/repair/gla_bench.py equiv` → G=1 constant-gate GLA vs scalar fast kernel
   `max|Δ|=6.104e-04` on scale 2,006 (3e-7 relative) `[measured]`; G=8 grouped prototype path was
   erroring in this round's first build and is being fixed for v2 (its measured cost comes from
   `[measured-A]`, not from our kernel).
4. Kernel timing (from Reviewer A, relayed by the Lead; full r1 on disk): per-layer B=1 scalar
   **2.330 ms**, G=1 **3.884 ms (+66.7 %)**, G=8 **26.795 ms (+1050 %)**; end-to-end 301.5 ms at 504 M,
   attention share 15.5 % `[measured-A]`; derived all-layer G=1 +10.3 %, last-4 +2.1 %.
5. Not measured here: 2-card PRO 6000 compensated step time (no cloud spend); decode-path throughput;
   the ladder's actual `Δ_marginal` trajectory (that is the pilot's job). These are gates in §6, not
   assumptions in the cost table.
