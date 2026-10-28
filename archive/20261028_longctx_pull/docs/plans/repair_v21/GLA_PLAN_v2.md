# GLA_PLAN_v2 — cheapest credible input-dependent GLA-S for the approved repair

Planner revision 2, 2026-10-25 09:5x Asia/Shanghai (`GLA_PLAN_v1.md` kept unchanged).
Closes Reviewer A r1 (B1–B8), Reviewer B r1 (B1–B14) and the Lead's decisions. Fixed context: the
approved repair plan is untouched (85,000 steps = 5.5706 B tokens; committed **¥236.14**, contingency
**¥13.86**, hard cap **¥250**; combined stop now **¥248.0**). No cloud spend was made.

**Tags:** `[measured]` = this round's recorded output in `logs/repair_v21_planner/gla_*.json`;
`[measured-A]` = Reviewer A's independent 3070/CPU measurement (`GLA_REVIEW_A_*` / relay);
`[measured-B]` = Reviewer B's independent measurement (`GLA_REVIEW_B_r1.md`); `[derived]` = formula;
`[assumption]` = justified guess.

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
- **Ladder:** a single continuous adaptation run, gates-only for the first 50 M tokens (core frozen
  by `lr_mult=0`), then unfreeze at low LR; early-stop rungs at **50 M → 100 M → 150 M** tokens
  (`eval_steps=save_steps=763` = 50 M so the in-run `eval_loss` is exactly the 4.45 M-token criterion
  at every 50 M boundary). **Default cap = 100 M**; **150 M only if** the repair underspent
  (`repair_spend_at_C_end ≤ ¥234.7`) **and** the 100 M trend is positive.
- **Cost:** fixed ≈¥2.4 (one GLA graph compile + in-process conversion; warm inductor cache, no
  extra D restart, no separate instance) + tokens ×(1+p) + probes; **50 M ≈¥6.0–6.7, 100 M
  ≈¥8.9–9.9, 150 M ≈¥11.3–12.5** `[computed below; A/B reconciled ranges]`. Default 100 M worst case
  ≈¥9.9 ≤ the full-repair GLA cap **¥11.86** (`248.0 − 236.14`). Failed pilot at 100 M ≈¥9.0–9.5.
- **Expected spend ≈¥6.1** because the 50 M rung is the first decision point; stated pass/fail mass:
  P(pass@50M)=0.15, P(pass@100M)=0.10, P(pass@150M)=0.05, P(no pass)=0.70 ⇒
  E[spend] = 0.15·5.9 + 0.10·8.9 + 0.05·11.7 + 0.70·5.3 ≈ **¥6.1** `[assumption]`; P(success)=0.30.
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
  mask error; the delivered kernel keeps the gate path fp32]`. The fp32 mask is `[B,H,nc,C,C]` fp32 =
  46 MB/layer at B=1 (736 MB/model) — measured peak fits the 3070 at B=1; the real run is batch 16/GPU
  on 96 GB cards, so this is not the binding limit.
* **Gate registration:** `msr.gate` is a real submodule (`HeadGate`), parameters fp32; it appears in
  `model.parameters()` (+229,240), `state_dict()` (+60 keys for G=1 r=8), DDP and `save_pretrained`
  `[measured]`. `gla_convert.py` implements conversion, a loader, and a save→load round-trip test
  (gate tensors bit-equal) `[measured: tests 9/9 pass]`.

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
- `HeadGate` fp32 + `gla_chunkwise` G=1 chunkwise kernel (C=128, exact cumulative-gate mask; scan
  matrix generalised to `T[b,h,i,j]`, contracted as `einsum("bhgnm,bhmgk->bhngk")` instead of the
  scalar `T @ U_flat` — the scalar closed form does not survive unchanged).
- Conversion/loader/export + tests. `gla_tests.py`: **9/9 pass** `[measured]`: real-model fp32 identity,
  constant-gate equivalence (2.2e-7), registration/state-dict, save→load bit-equal gate tensors,
  param-group wd=0/lr split, frozen-core bit-identical + gates move, gate-gradient audit, G>1 raises
  `NotImplementedError`.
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

## 4. Insertion point and schedule (post-D, same instance, one continuous ladder)

**Insertion: after the full repair, post-D.** The approved R2 run (C then D) executes once, unchanged;
D produces the approved chat model from the non-GLA C-end checkpoint. Then, before shutting the
instance down, the C-end checkpoint is loaded and converted in-process (warm compile cache), and the
GLA-S ladder runs. This is the cheapest coherent insertion:
- no R2 split, no second D execution, no chat replay;
- the repair's approved deliverable and the non-GLA headline are produced first and are unaffected;
- the GLA export is heldout-only, so it does not need chat SFT (and is not a serving candidate).

**Ladder in one continuous run (`tasks/gla_l1.json`, `tasks/gla_l2.json` are the same run at different
`lr_mult`; provided as exact JSON in §7):**

| phase | tokens | steps | core | gates | eval/probe |
|---|---:|---:|---|---|---|
| R0 | 0 | — | — | convert (`W2=0`, `b=log γ`), in-process | GC0a/GC0b identity + bf16 loss delta |
| R1 | 50 M | 763 | **frozen** (`lr_mult=0, wd=0`) | lr **2e-4**, wd **0** | gate-stat at 10–20 M; in-run eval every 763; ctx probe at 50 M |
| R2 | 100 M | 1,526 | unfrozen: lr 5e-6 | lr 2e-4 | in-run eval; ctx probe at 100 M |
| R3 | 150 M (cap) | 2,289 | lr 2e-6 | lr 1e-4 | in-run eval; ctx probe at 150 M |

- **Gate LR = 2e-4** (fallback 1e-4), not 5e-4: at 5e-4 the bias `b=log γ` can move ~0.38 over 50 M,
  silently resetting mid-γ heads (0.5→0.7–1.0) in ways the held-out-only gate can miss
  `[measured-A analysis]`. Gate-stat checkpoint at 10–20 M: `|median Δb| ≤ 0.05`, `max decay ≤ 0.999`
  unless `Δ_marginal` is improving.
- **Freeze policy (DDP-safe):** never toggle `requires_grad` mid-run. `--no_decay_1d` does not protect
  the 2-D gate tensors, so the gates get their own optimizer group with **wd=0**; the frozen core is
  **`lr_mult=0, wd=0`** in its own group, restored at unfreeze via the `plan.py` patch (§7 P8.3).
  Tested on CPU: frozen core bit-identical over 5 steps while gates move `[measured]`; the 2-rank DDP
  behavior is a paid-instance smoke (B's requirement, stated not claimed).
- At init `W2=0` ⇒ **W1.weight grad is exactly 0**; R1 trains only `W2.weight`, `W2.bias` (LoRA-style
  cascade) `[measured-A: W2 grads max 6.9, W1 grad 0; after one step W1 grad becomes nonzero — tested]`.
- Data: `data_cache/repair_anneal` (the anneal mix) for adaptation; in-run `eval_loss` uses
  `data_cache/val_pack` (= the 4,454,400-token criterion exactly), so every 50 M rung has a direct
  held-out number.

---

## 5. Cost table in ¥ (itemised, single-counted, post-D; sign conventions stated)

**Constants and conventions.** 1 B tokens = **¥38.5407** (the 10 % eval/save/restart overhead is already
inside it — do **not** multiply by 1.1 again; this fixes v1's double count). Token line =
`tokens × 38.5407/1B × (1+p)`, p = measured kernel penalty range **2–15 %** (A derived +10.3 %,
B measured +14.7 % at B=1; the on-target GC0c probe replaces the carry at execution).
**Fixed cost** (post-D insertion): one new GLA-graph compile with a warm inductor cache **≈¥1.86**
(8 min) + in-process conversion **≈¥0.5** = **¥2.36**; no extra D restart (D has already run on the
non-GLA model), no new instance. **Probes:** the C-end baseline `Δ_marginal` comes from the repair's
G3 probe (already paid in the repair commitment); one `plan_eval --ctx-ablation` per rung reached
**≈¥0.85** each. **In-run evals** (`eval_steps=763` on `val_pack`) are covered by the 10 % overhead
inside ¥38.5407/1B — no separate line (Reviewer A's itemization adds ~¥0.35/rung explicitly; the
difference is ≤¥1.0 and is inside the stated ranges). **Export** **≈¥0.5** only if adopted.
**Sign conventions** (both stated): `Δ_marginal = L(tail|512) − L(tail|1792)` as in `plan_eval.py`;
adoption requires `Δ_marginal_adapted − Δ_marginal_C-end ≥ +0.02` (a **delta vs C-end**, positive =
more effective context); the repair's absolute C-T1 target (+0.05/+0.08) is *not* the GLA gate.

| line | 50 M rung | 100 M rung | 150 M rung |
|---|---:|---:|---:|
| tokens ×(1+p), p = 2–15 % | 1.97–2.22 | 3.93–4.43 | 5.90–6.65 |
| fixed (GLA compile + conversion) | 2.36 | 2.36 | 2.36 |
| ctx probes, one per rung reached (¥0.85 each) | 0.85 | 1.70 | 2.55 |
| export if adopted | 0.50 | 0.50 | 0.50 |
| **stop-and-adopt at this rung** | **≈5.7–5.9** | **≈8.5–9.0** | **≈11.3–12.1** |
| **stop-and-revert (no export)** | ≈5.2–5.4 | ≈8.0–8.5 | ≈10.8–11.6 |

`[derived]` from the constants above. Cross-checks: A's reconciled ranges 50 M 5.3–6.3, 100 M 8.0–9.9,
150 M 11.3–12.5; B's 5.9–6.4 / 8.9–9.9 / 11.1–12.4. Our default **100 M worst case ¥9.0 is below the
full-repair GLA cap ¥11.86**; the 150 M worst case ¥12.1 exceeds it at full repair ⇒ **rung 3 is
conditional** (repair underspend ≤¥234.7 ⇒ cap ≥¥13.3). All three estimates agree on
"≈¥6 at 50 M, ≈¥9 at 100 M, ≈¥11.3–12.5 at 150 M".

**Expected spend = ¥6.1** with the stated mass: `E = 0.15·5.9 + 0.10·8.9 + 0.05·11.7 + 0.70·5.3`
(pass at 50/100/150 M vs no-pass; no-pass reverts at the 50 M trend gate and costs ≈¥5.3) `[derived]`.

**Money source / S5 ledger.** Combined stop **¥248.0** (hard cap ¥250.0). The repair is unchanged and
stops under its own S5 (¥240/17.0 h) at committed **¥236.14**. `gla_draw_cap = 248.0 −
repair_spend_at_C_end` (billing console). At full repair commitment: **cap ¥11.86 ⇒ default rungs 1–2
only** (worst ¥9.0 ≤ 11.86). **Rung 3 (150 M)** only if `repair_spend_at_C_end ≤ ¥234.7` (cap ≥¥13.3)
**and** the 100 M trend is positive. No repair tokens are cut in the recommended path. If the repair
overruns to ¥241.19, cap = ¥6.8 < 50 M worst ¥5.9? — 50 M fits only at p≤2 % (¥5.2–5.4 fits); otherwise
**defer** the pilot or use a separate short instance (+≈¥2 compile/start) at the Lead's explicit choice.
Wall clock: repair 17.23 GPU-h + GLA compile 0.13 h + ladder ≤0.51 h (150 M at ≥110 k tok/s) + probes/
export 0.15 h ⇒ **≤18.0 h**; combined S5 wall **18.2 h**.

**Failed-pilot accounting.** 50 M trend-gate stop ≈¥5.2–5.4; 100 M stop/revert ≈¥8.0–8.5; 150 M
revert ≈¥10.8–11.6. All are reported with the measured ladder numbers as the cost of the failed pilot
(≤¥11.6, and ≈¥5.3 expected), replacing the old unmeasured 15–35 % rejection.

## 6. Gates and rollback (numeric; main-goal protection first)

| gate | when | pass condition | fail action |
|---|---|---|---|
| **GC0a fp32 identity** | before training | `max|Δlogits| ≤ 1e-4` fp32 real tokens (1.36–1.53e-05 ours, `5.34e-05` A) | do not train; conversion bug |
| **GC0b bf16 step-0 cost** | before training | bf16 criterion loss `|Δ| ≤ 0.005 nat` on real windows (measured **+2.53e-4** `[measured-A]`) | do not train; accept only as a documented transient if ≤0.01 with Lead sign-off |
| **GC0c on-target kernel probe** | before ladder | 100 steps on the rented config (fused CE, chunk 128, bf16, B=16/card): measured GLA-S kernel penalty **≤15 %**; abort if >15 % (≈¥0.5) | abort pilot; GLA cost claim withdrawn |
| **GC1 gates-only stability** | 10–20 M (in R1) | `|median Δb| ≤ 0.05`, `max decay ≤ 0.999`, criterion ≤ C-end + 0.01, no NaN; W2 is non-zero | stop at 50 M; revert |
| **GC2 held-out** | every rung | criterion ≤ **C-end + 0.02** (main-goal protection; headline is unchanged anyway) | revert immediately |
| **GC3 context (delta vs C-end)** | each rung | **`Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` CFE AND ≥ +0.02 wiki** (delta, not the absolute +0.05/+0.08); `Δ_ablate ≥ C-end − 0.02`; validation row ≤5e-3 | no pass → next rung; **50 M trend gate**: if the delta is < +0.02 CFE at 50 M, stop at rung 1 and report (no 100/150 M spend) |
| **GC4 scope** | before export | export labelled `training-only`; decode/prefill parity only if P8.1 recurrent path delivered (32-token teacher-forced logits ≤1e-2 fp32), else training-only label and non-GLA serving | adopt only with the label |
| **GC5 adoption/export** | after ladder | all above + `verify_export` clean (`365 + 60 = 425` keys for G=1 r=8, no `_orig_mod.`); chat-val ≤2.60 only if a GLA+chat variant is ever created (this round does not); GLA export is heldout-only | revert; keep non-GLA headline |

**Rollback is exact:** the pre-conversion C-end checkpoint and the non-GLA exports are untouched; a
reverted pilot changes no repair artifact. A failed pilot is reported as: measured identity, measured
kernel penalty, the ladder's `Δ_marginal`/criterion numbers, spend, and the exact failure point —
replacing the old unmeasured 15–35 % rejection.

**Expected outcome:** P(GC3 delta ≥+0.02 by 150 M) ≈ **0.30** `[assumption]` (baseline `Δ_marginal ≈0`;
100–150 M adaptive-decay tokens on a converged model may be too few). Expected spend ≈**¥6–8**
(most mass stops at the 50 M rung). Even on success, the additional goal is reported as
**partially met (GLA-S, not full per-channel GLA)**.

---

## 7. Runbook (exact commands; artifacts are real files or exact code here)

**P8 patches (exact code; apply before the GLA phase only — the repair run does not need them):**

P8.1 `retnet_hf/modeling_retnet.py` — gate submodule + config + chunkwise routing:
```python
# in RetNetHFConfig.__init__: add kwargs gla_rank=0, gla_groups=1, gla_layers=None (store them)
# in MultiScaleRetention.__init__, after self.gamma:
if getattr(config, "gla_rank", 0):
    from .gla_kernel import HeadGate
    self.gate = HeadGate(d_model, num_heads, rank=config.gla_rank,
                         groups=getattr(config, "gla_groups", 1), gamma=self.gamma.data)
# in MultiScaleRetention.forward: before the mode dispatch
if getattr(self, "gate", None) is not None and mode == "chunkwise":
    q, k, v, g = self._project_and_rotate(x, offset)
    from .gla_kernel import gla_chunkwise
    out, new_state = gla_chunkwise(q, k, v, self.gate(x), state, chunk_size)
    out = self._head_group_norm(out, self.num_heads, self.group_norm, bsz, tgt_len)
    out = F.silu(g) * out
    out = self.dropout(out); out = self.out_proj(out)
    return (out, new_state) if return_state else out
```
P8.2 `retnet_hf/train.py` — parameter groups (gate wd=0; core wd from config) and group `lr_mult`:
```python
gate_ids = {id(p) for n, p in model.named_parameters() if ".gate." in n}
core = [p for p in model.parameters() if id(p) not in gate_ids]
gates = [p for p in model.parameters() if id(p) in gate_ids]
groups = [{"params": core, "weight_decay": args.weight_decay, "lr_mult": 1.0}]
if gates:
    groups.append({"params": gates, "weight_decay": 0.0, "lr": args.gate_lr,
                   "lr_mult": 1.0})          # fp32 gate params; never weight-decayed
```
P8.3 `retnet_hf/plan.py::_set_lr` — honour per-group multipliers (currently it overwrites every group):
```python
def _set_lr(self, trainer, state):
    lr = self.plan.lr_at(state.global_step)
    for g in trainer.optimizer.param_groups:
        g["lr"] = lr * float(g.get("lr_mult", 1.0))
```
P8.4 freeze schedule — exact callback (single continuous run; step 763 = 50 M tokens):
```python
class FreezeCoreUntil(TrainerCallback):
    """Core group lr_mult=0 (and wd already 0) until `step`; never touches requires_grad (DDP-safe)."""
    def __init__(self, step, gate_ids):
        super().__init__()
        self.step = int(step)
        self.gate_ids = set(gate_ids)
    def on_step_begin(self, args, state, control, **kw):
        frozen = state.global_step < self.step
        for g in kw["trainer"].optimizer.param_groups:
            is_gate = bool(g["params"]) and id(g["params"][0]) in self.gate_ids
            g["lr_mult"] = 1.0 if is_gate else (0.0 if frozen else 1.0)
...
gate_ids = {id(p) for n, p in model.named_parameters() if ".gate." in n}
trainer.add_callback(FreezeCoreUntil(763, gate_ids))
```
(Freeze uses `lr_mult=0` + `wd=0`, never `requires_grad`; a 2-rank DDP smoke on the paid instance is
stated, not claimed. CPU test `T6` proves the core is bit-identical while frozen and the gates move.)

**Artifacts (delivered):** `scripts/repair/gla_kernel.py` (GLA-S kernel + gate), `gla_convert.py`
(convert/load/check, round-trip), `gla_bench.py` (identity/equiv/timing harness), `gla_probe.py`
(per-layer/bf16/SGD diagnostics), `gla_tests.py` (**9/9 pass**, CPU). **`tasks/gla_l1.json` /
`gla_l2.json` (exact content; write them in runbook step 2):**
```json
{"name":"gla_l1","model_dir":"checkpoints/retnet_500m_repair_heldout_gla",
 "output_dir":"checkpoints/repair_v21/gla_l1","plan":"tasks/plan_gla_l1.json",
 "nproc":2,"master_port":29500,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":16,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"eval_batch_mult":2,"save_total_limit":3,"seed":1234,
 "resume":false,"auto_restart_max":0,"restart_wait_min":3,"gate_lr":2e-4}
```
```json
{"plan_version":1,"seq_len":2048,"min_free_gb":40,
 "stages":[{"name":"gla_adapt","data_dir":"data_cache/repair_anneal","mode":"flat",
            "steps":2289,"gc":false,"min_shards":30}],
 "lr":{"peak":5e-06,"min":2e-06,"warmup":0},
 "save_steps":763,"eval_steps":763,"val_dir":"data_cache/val_pack"}
```
(`gla_l2.json` identical except `model_dir`/`output_dir`; the single-run design uses one task with the
P8.4 freeze callback and `max_steps=2289`. If the two-run form is preferred: L1 = 763 steps
gates-only (`peak=min=2e-4`, core frozen), L2 = 1,526 steps unfrozen.)

**Commands (on the repair instance, after D completes and before shutdown):**
```
# 0) non-GLA deliverables first (approved plan): C-end export + chat export + verify_export
# 1) convert the C-end checkpoint in-process and verify (fp32 identity + bf16 loss delta)
python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout \
    --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all
python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla  # <=1e-4
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout_gla \
    --files chinese_fineweb_edu_v2,wikipedia_zh --max-windows-per-file 2 --tag gla_bf16_delta
# 2) 100-step on-target kernel probe (GC0c) before the ladder
python run_task.py --config tasks/gla_l1.json --max_steps 100   # measure tok/s; abort if penalty >15%
# 3) the ladder
python run_task.py --config tasks/gla_l1.json
# 4) probes + gates at rungs
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gla_l1/checkpoint-763 \
    --by-position --ctx-ablation --tag gla_50m
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gla_l1/checkpoint-1526 \
    --by-position --ctx-ablation --tag gla_100m
# 5) adopt -> export; else revert and report
```
Ledger rule: `gla_draw_cap = 248.0 − repair_spend_at_C_end`; the ladder is aborted and reverted when the
next rung's committed spend would exceed the cap.

---

## 8. Risk register

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | GLA-S adaptation does not move `Δ_marginal` even though gates learn | 0.60 | none to headline | 50 M trend gate → stop at ≈¥6 (expected); full probe at 50 M | GC3 |
| R2 | ladder damages held-out | 0.25 | medium | GC2 per rung; lr 2e-4/5e-6; revert | GC2 |
| R3 | kernel slower on the real 2-card config than the 2–15 % carry | 0.30 | ≤¥1.3 | GC0c 100-step probe aborts >15 %; last-4/last-8 fallback (3.2/6.1 % measured-B) | GC0c |
| R4 | decode/prefill mismatch (GLA export decodes scalar γ) | 0.90 if served | medium | training-only label; non-GLA model remains serving; P8.1 recurrent path required before any serving claim | GC4 |
| R5 | gate LR too high silently resets γ (lead check) | 0.20 | medium | lr 2e-4, gate-stat checkpoint at 10–20 M (`|Δb|≤0.05`, decay ≤0.999) | GC1 |
| R6 | repair overruns → GLA draw shrinks | 0.20 | small | `gla_draw_cap` rule; 50 M-only or defer; separate short instance fallback | billing console |
| R7 | grouped G=8 branch mistaken for delivered GLA | 0.30 | claim risk | label GLA-S everywhere; conditional branch inactive until a tested kernel ≤1.3×/layer exists | decision |
| R8 | wall-clock overrun | 0.15 | small | ≤150 M, combined 18.2 h stop; probes bounded | S5 combined |

---

## 9. Rejected variants (measured/derived arithmetic)

1. **Full d→d gate (old +39.7 M):** 39,677,440 params (+7.87 %), +3.9 % pre-project compute, same kernel
   problem as grouped; no measured benefit at 504 M. Rejected on cost.
2. **Grouped G=8 with the current kernels:** loop prototype +1050 %/layer; A's corrected vectorised
   design **+647 %/layer ≈ +97 % end-to-end** `[measured-A]` ⇒ a 100 M ladder ≈¥4.24+2.36+1.7+1.0
   ≈¥9.3 at p=10 %... but p≈97 % ⇒ ≈¥4.24×1.97+… ≈¥11.6–12.3 for 100 M and worse at 150 M; and the
   kernel is not production-tested. **Rejected this round; conditional branch inactive** until a
   delivered, tested production kernel measures **≤1.3× scalar per layer** (then 100 M ≈¥10.5).
3. **Grouped G=8 last-2 layers:** 2×14.663 ms extra / 301.5 ms = **+9.7 %** end-to-end `[derived from
   measured-A per-layer]`; a 100 M ladder ≈¥3.85×1.097+2.36+1.7+1.0 ≈ **¥9.3** — plausible *if* a
   production kernel exists, but it only covers 2/20 layers (partial-depth variant) and has no quality
   evidence. Kept as the G=8 conditional branch (pilot ≈¥10.5) only behind the ≤1.3× kernel condition.
4. **In-run GLA-S from repair step 0:** penalty applies to ¥214.69 → +10.3–14.7 % = **¥22.1–24.5**,
   exceeding the ¥13.86 contingency; would need ~3,000–4,000 repair steps cut (¥7.6–10.1) and perturbs
   the repair loss curve. Rejected.
5. **In-run last-4 only (no ladder):** +3.2 % (B) × ¥214.69 ≈ **¥6.9**; cheaper, but gates train only on
   the anneal tokens with no `Δ_marginal` probe budget and no early-stop evidence; strictly less
   informative than the post-repair ladder. Rejected as the sole plan; kept as fallback if
   `gla_draw_cap` collapses.
6. **200 M ladder:** ≈¥12.3–13.1 at 150 M already exceeds the full-repair cap ¥11.86; 200 M would be
   ≈¥15+ and needs repair cuts. Rejected; cap 150 M and default 100 M.
7. **Longest-heads-only gate:** no kernel saving (mask is per head regardless); parameter savings
   negligible. Rejected.
8. **Separate short instance for GLA:** +≈¥2 compile/start plus instance-risk; only as the fallback if
   the repair overruns and the Lead wants the full ladder.

---

## 10. Local measurements actually run (commands + outputs; no cloud spend; exclusive windows only)

1. `python scripts/repair/gla_tests.py` → **9/9 pass** `[measured]`: T1 real-model fp32 identity
   (`1.36–1.53e-05`), T2 constant-gate forward+gradient equivalence (relative 2.2e-07 / 2.7e-07), T3 registration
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
