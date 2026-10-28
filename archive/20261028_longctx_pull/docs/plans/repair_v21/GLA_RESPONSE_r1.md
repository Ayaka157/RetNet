# GLA_RESPONSE_r1 — planner answers to Reviewer A r1 (B1–B8) and Reviewer B r1 (B1–B15)

Against `GLA_PLAN_v2.md` (on disk before the 10:30 review deadline). Verdicts: **ACCEPT** /
**ACCEPT-WITH-EVIDENCE** / **CLOSED** (fixed in code or plan) — no rejections. Every item names the v2
section and, where relevant, the delivered artifact/test/measurement.

---

## 1. Reviewer A r1 (B1–B8)

| ID | A's finding | Verdict | Closure / evidence | v2 location |
|---|---|---|---|---|
| **B1** | Headline is an input-dependent **scalar** gate; label it GLA-S, record the goal as partially met | **ACCEPT** | v2 says "GLA-S (input-dependent scalar per head, G=1), **not** full per-channel GLA" in §0, §1, §2, §9, the risk table (R7) and the gates; the decision summary states **additional goal partially met**; G=8 is a conditional branch only (§9 item 2), inactive until a tested production kernel measures ≤1.3× scalar/layer. | §0, §1, §2, §9, R7 |
| **B2** | Budget vs the fixed ¥248 combined stop; 150 M at full repair violates the cap | **ACCEPT** | Combined stop **¥248.0**, hard cap ¥250; `gla_draw_cap = 248.0 − repair_spend_at_C_end` (runbook ledger rule); at full repair (¥236.14) cap = **¥11.86** ⇒ **default rungs 1–2 only** (100 M worst ¥9.0 ≤ cap). Rung 3 (150 M) only if `repair_spend_at_C_end ≤ ¥234.7` (cap ≥13.3, covers the 150 M worst ¥12.1) **and** the 100 M trend is positive. No repair tokens cut. | §5 (money/S5), §7 runbook, GC5 |
| **B3** | Fixed-cost line double-counts; rung totals do not reconcile | **ACCEPT** | §5 rewritten: single-counted constants (¥38.5407/1B already includes 10 % — v1's ×1.1 double count is gone), fixed **¥2.36** (one GLA compile ¥1.86 + in-process conversion ¥0.50; post-D insertion means **no extra D restart/instance**), probes ¥0.85/rung (C-end baseline Δ_marginal is the repair's paid G3 probe), export ¥0.50 only if adopted, in-run evals inside the 10 % overhead. Totals: **50 M ≈5.7–5.9, 100 M ≈8.5–9.0, 150 M ≈11.3–12.1** (adopt), cross-checked against A's 5.3–6.3/8.0–9.9/11.3–12.5 and B's 5.9–6.4/8.9–9.9/11.1–12.4. | §5 |
| **B4** | Failed-pilot cost; missing 50 M trend gate (v1 could spend ~10–13 before any decision) | **ACCEPT** | **50 M first decision point with a trend gate**: if `Δ_marginal_adapted − Δ_marginal_C-end` is < +0.02 CFE at 50 M, stop at rung 1 and report (≈¥5.2–5.4). 100 M/150 M only on a positive trend. Stated P mass: pass@50/100/150 M = 0.15/0.10/0.05, no-pass 0.70 ⇒ **E[spend] ≈ ¥6.1**. Failed-pilot costs: 50 M ≈5.3, 100 M ≈8.0–8.5, 150 M ≈10.8–11.6 — all reported with measured ladder numbers. | §5 (expected spend), §6 GC3, §0 |
| **B5** | Shipped grouped kernel crashes; G=8 cost quoted from a non-delivered design | **ACCEPT** | The G>1 path now **raises a clear `NotImplementedError`** (no crashing path) and **no G=8 branch is priced as deliverable**. v2 cites A's corrected vectorised G=8 at **+647 %/layer ≈ +97 % end-to-end (B=1)** as the reason it is unaffordable, not the loop prototype's +1050 %. V4 wording corrected: per-channel needs a **G=64** kernel; grouped G=8 is a different kernel. Conditional G=8 branch only with a delivered, tested production kernel ≤1.3×/layer (then 100 M ≈¥10.5). | §3, §9.2, tests T8 |
| **B6** | Runbook references files/patches that do not exist | **ACCEPT** | Delivered: `gla_kernel.py` (GLA-S kernel+gate), `gla_convert.py` (convert/load/check, round-trip; tested), `gla_bench.py`, `gla_probe.py`, `gla_tests.py` (**9/9 pass**, `[measured]`), `gla_smoke.py` (quarantined run). `tasks/gla_l1.json`/`gla_l2.json` and plan JSON are given as **exact content** in §7 (planner's write scope this round is `scripts/repair/gla_*.py` and GLA_*.md; the runbook has an explicit "write the task files" step). P8.1–P8.4 are **exact code blocks** (config/gate submodule + three-path routing, train.py param groups, plan.py `_set_lr` per-group `lr_mult`, freeze callback). | §7, §3, tests |
| **B7** | Adoption gate misses chat/export conditions | **ACCEPT** | **GC5**: `verify_export` clean with **365 + 60 = 425 keys** for G=1 r=8 (3 gate keys/layer ×20; no `_orig_mod.`), plus GC4 scope. The GLA export is **heldout-only** (post-D insertion on the C-end checkpoint; no chat SFT), so **chat-val ≤2.60 is required only if a GLA+chat variant is ever created** — this round does not create one; the **non-GLA repaired chat model remains the serving/headline model**. | §6 GC4/GC5, §0 |
| **B8** | Step-time measured on the wrong configuration; "2–10 %" is an assumption | **ACCEPT** | v2 carries only **exclusive-window measured** numbers: A per-layer 2.265–2.330 ms scalar vs **3.884–3.924 ms GLA-S (+67–73 %)** ⇒ derived **+10.3 % end-to-end** at B=1 (attention share 15.0–15.5 %); B independently **+14.7 %** GLA-S all (last-8 +6.1 %, last-4 +3.2 %). The carry is a **range p = 2–15 %**, and the runbook adds **GC0c: a 100-step on-target probe on the rented 2-card config (≈¥0.5) that aborts if the penalty >15 %** — the 2-card number is measured at execution, not assumed. | §3, §5, §6 GC0c |

---

## 2. Reviewer B r1 (B1–B15)

| ID | B's finding | Verdict | Closure / evidence | v2 location |
|---|---|---|---|---|
| **B1** | Gate parameters invisible to optimizer/DDP/checkpointing | **CLOSED** | `msr.gate` is a registered submodule (`add_module`); measured `model.parameters()` gains **229,240** gate params and `state_dict()` **60** gate keys at r=8; optimizer gets them as a separate group (wd=0). Tests: `T3 registration`, `T4 save→load gate tensors bit-equal` `[measured 9/9]`. | §1, §7 P8.2, tests |
| **B2** | Timing arm used bf16 gates/log-decay/cumsum; must be fp32 | **CLOSED** | Delivered kernel keeps gate/log-decay/cumsum/mask/`T` in **fp32**, casts only the matmul operands; B's re-measured fp32 numbers are the ones quoted (+14.7 %). Conversion is gated in both precisions: **GC0a fp32 logits ≤1e-4** (1.36–1.53e-05 ours, 5.34e-05 A) and **GC0b bf16 criterion loss |Δ| ≤0.005 nat** (measured **+2.53e-4** A). | §1, §3, §6 GC0a/GC0b |
| **B3** | G=1 is scalar, not the relevant GLA; G=8 cost unmeasured/unavailable | **CLOSED** | GLA-S label everywhere; grouped G=8 **not delivered** (G>1 raises `NotImplementedError`; no priced branch) and its cost is reported from A's corrected prototype (+647 %/layer ≈ +97 % e2e) as evidence of unaffordability; conditional branch only with a production kernel ≤1.3×/layer. | §0–§3, §9.2, tests T8 |
| **B4** | Budget/ledger wrong (cold starts, un-carried measured penalty) | **CLOSED** | Same closure as A B3/B2: post-D in-process insertion removes the 3 cold starts (one ¥1.86 compile only), token line single-counted, measured penalty carried as 2–15 %, A/B ranges reconciled in §5. | §5 |
| **B5** | Decode/prefill scope vague; GC4 tolerance undefined | **CLOSED** | Explicitly **training/chunkwise-eval-only** GLA export, labelled `training-only`; non-GLA model serves; P8.1 routes all three paths as future work; **GC4** defines the optional parity test (32-token teacher-forced logits ≤1e-2 fp32) and the default label; no serving claim for GLA. | §3 scope, §6 GC4, §7 P8.1 |
| **B6** | In-run evaluated rungs / resume mechanics | **CLOSED** | Single continuous ladder run with `eval_steps=save_steps=763` (=50 M), so in-run `eval_loss` on `val_pack` is exactly the 4.45 M-token criterion at 50/100/150 M; no restart is needed (post-D in-process; the freeze is `lr_mult`, not a restart); the 50 M trend gate is explicit. | §4, §6 GC1/GC3 |
| **B7** | Freeze/wd=0 only in prose; `plan.py::_set_lr` overwrites every group's LR | **CLOSED** | P8.3 exact patch: `g["lr"] = lr * g.get("lr_mult", 1.0)`; P8.2 defines the gate group (wd=0) and core group; P8.4 exact `FreezeCoreUntil` callback (**no `requires_grad` toggling**); tests `T5 groups_wd`, `T6 frozen-core bit-identical + gates move` `[measured]`. The 2-rank DDP smoke is stated as a paid-instance test, not claimed. | §4, §7 P8.2–P8.4, tests |
| **B8** | G>1 crash; tests missing; bf16 start point unquantified | **CLOSED** | G>1 raises `NotImplementedError` (no crashing path, T8); the bf16 step-0 cost is measured and gated (**GC0b +2.53e-4 ≤0.005**); tests delivered (9/9) covering identity fp32+bf16 delta, forward+gradient equivalence, registration, round-trip, wd/LR groups, freeze, gate-grad audit, G>1. | §3, §6, tests, §10 |
| **B9** | `plan.py` incompatibility + runbook artifacts missing | **CLOSED** | Same as B7 plus delivered `gla_convert.py`/`gla_tests.py`/`gla_bench.py`/`gla_probe.py`; tasks/plan JSON exact content; P8 patches exact code; the runbook step "write task files" is explicit (write-scope statement in §7). | §7 |
| **B10** | GC3 absolute target: adoption could pass with zero incremental value | **CLOSED** | **GC3 is a delta vs C-end**: `Δ_marginal_adapted − Δ_marginal_C-end ≥ +0.02` on CFE **and** wiki, with the sign convention stated (`Δ_marginal = L(tail|512) − L(tail|1792)`, positive = more effective context); the repair's absolute +0.05/+0.08 is explicitly not the GLA gate. | §5 conventions, §6 GC3 |
| **B11** | S5 decision not implemented | **CLOSED** | Combined stop **¥248.0**, hard cap ¥250; `gla_draw_cap = 248.0 − repair_spend_at_C_end` (runbook ledger rule); full-repair cap ¥11.86 ⇒ default rungs 1–2; rung 3 only with repair ≤¥234.7 and positive trend; wall-clock bound 18.2 h. | §5, §7, GC5 |
| **B12** | Insertion before D conflicts with the approved R2 and chat deliverable | **CLOSED** | **Post-D insertion**: R2 runs once unchanged (C then D), D on the non-GLA C-end model → approved chat deliverable; afterwards the instance stays warm and the **C-end checkpoint** is adapted to GLA-S; GLA export is **heldout-only** (no chat SFT, not a serving model). No R2 split, no second D, no chat replay. | §0, §4, §7 |
| **B13** | Fixed costs and kernel-penalty range | **CLOSED** | One GLA compile **¥1.86** + in-process conversion **¥0.50** = ¥2.36; no D restart/instance; penalty carry **2–15 %** from A/B exclusive measurements; GC0c on-target 100-step probe (≈¥0.5) abort >15 %. All rung totals re-derived in §5 and reconciled with A/B. | §5, §6 GC0c |
| **B14** | G=8 conditional branch / label | **CLOSED** | G=8 branch is **inactive** (no delivered production kernel); condition ≤1.3× scalar/layer; if met later, 100 M ≈¥10.5; GLA-S label everywhere; additional goal recorded as partially met. | §0, §9.2, R7 |
| **B15** | Gate bias at lr 5e-4 is a silent γ-reset | **CLOSED** | Gate **lr 2e-4** (fallback 1e-4, never 5e-4); **gate-stat checkpoint at 10–20 M**: `|median Δb| ≤ 0.05`, `max decay ≤0.999` unless `Δ_marginal` is improving; GC1 fails the run otherwise. Documented that at init `W2=0` ⇒ W1.weight grad exactly 0, so rung 1 trains only `W2`/`b` (A's measurement, test T7). | §4, §6 GC1, tests T7 |

---

## 3. What changed from v1 (summary) and residual honest limits

**Changes:** GLA-S label + partially-met goal; post-D insertion; combined S5 ¥248 with cap formula;
default 100 M cap (150 M conditional on repair underspend + trend); single-counted cost table with
reconciled A/B ranges and E[spend] ≈¥6.1; 50 M trend gate (GC3 delta vs C-end); fp32+bf16 conversion
gates; gate lr 2e-4 + gate-stat checkpoints; G>1 path dropped to an informative `NotImplementedError`
(no priced G=8 branch); delivered `gla_convert.py` + `gla_tests.py` (9/9) + exact tasks/P8 code;
contaminated timing quarantined and not cited.

**Residual limits (not hidden):**
1. **GLA-S is not full GLA.** The additional goal is partially met; full per-channel/grouped GLA needs
   a production kernel that does not exist in this round (A's corrected design +647 %/layer).
2. **P(success by 150 M) ≈ 0.30 is an assumption** — quality outcome is unmeasurable in planning; the
   50 M trend gate bounds the spend if it fails.
3. **The 2-card compiled kernel penalty is unmeasured** (no cloud spend). GC0c measures it at execution
   and aborts >15 %; the cost carry is a measured-bracket range, not a point.
4. **DDP freeze behavior on 2 ranks is untested locally** (one 3070); it is a paid-instance smoke, and
   the design avoids `requires_grad` toggling for that reason.
5. **The GLA export is training-only** (decode/prefill stay scalar γ); it is not a serving candidate.
