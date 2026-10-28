# GLA REVIEW B — round 2 (audit of `GLA_PLAN_v2.md` + delivered artifacts)

Reviewer B, 2026-10-25 09:4x Asia/Shanghai. Inputs: `GLA_PLAN_v2.md` (436 lines, 09:32),
`GLA_RESPONSE_r1.md` (09:32), `GLA_FINAL_DECISION.md`, the delivered artifacts
(`gla_kernel.py` 09:27, `gla_convert.py` 09:29, `gla_bench.py`, `gla_tests.py` 09:31, `gla_probe.py`),
my r1 measurements, and the Lead's decisions. I did not read Reviewer A's files.

**VERDICT: APPROVE WITH CONDITIONS.**
`GLA_PLAN_v2` closes B1–B15 of my r1 and implements every Lead decision: post-D insertion, GLA-S
labelling, GC3 as a **delta vs C-end**, ¥248 combined stop with `gla_draw_cap`, default rungs
50/100 M with 150 M conditional, measured (not assumed) kernel penalty 2–15 %, gate lr 2e-4 with a
gate-stat checkpoint, G>1 dropped with a loud `NotImplementedError` (no priced G=8 branch),
`gla_convert.py` + `gla_tests.py` (I ran it: **9/9 pass**), quarantined contaminated smoke, and a
cost table whose arithmetic I re-derived line by line (single-counted, correct). It is a credible,
honest, executable plan.
Four **implementation defects** remain in the plan's own P8 patches/runbook; none changes the
strategy, budget or claims, but each would either make the pilot silently do nothing or fail at
start. They are conditions C1–C4 with exact fixes and pre-spend checks below. With them applied
(or accepted in writing with the checks), my verdict is APPROVE.

---

## 1. What I verified myself (commands/output)

| check | result |
|---|---|
| `python scripts/repair/gla_tests.py` | **9 passed, 0 failed** — T1 real-model fp32 identity 1.359e-5, T2 constant-gate equivalence rel 2.2e-7, T2b gradient rel 2.7e-7, T3 registration 1,044 params (tiny)/6 keys, T4 save→load gate tensors bit-equal, T5 core wd 0.1/lr 1e-4 vs gate wd 0/lr 2e-4, T6 frozen core bit-identical while gates move, T7 W2 grad 0.18 / W1 grad exactly 0 at init → 5.29e-5 after one step, T8 grouped G>1 raises `NotImplementedError`. |
| `gla_convert.py` | conversion writes base+gate weights, `gla_index.json`, config `gla_rank/gla_groups/gla_layers`; `--check` uses the documented `load_gla()` loader, verifies gate tensors bit-equal and fp32 identity (1.36e-5). The `from_pretrained` warning about unused gate keys in `check()` is **expected** (the base model is loaded to compare, gates dropped deliberately). |
| G>1 path | raises a clean `NotImplementedError` (no crashing path) — my r1 crash finding is resolved by dropping the branch; no G=8 cost is claimed. |
| cost table (v2 §5) | re-derived: 50 M `1.93×(1+p)` = 1.97–2.22; 100 M 3.93–4.43; 150 M 5.90–6.65; + fixed 2.36 + probes 0.85/rung + export 0.50 if adopted → **50 M 5.7–5.9 / 100 M 8.5–9.0 / 150 M 11.3–12.1** ✓ exactly as tabulated; revert lines ✓; E[spend] 0.15·5.9+0.10·8.9+0.05·11.7+0.70·5.3 = **6.07 ≈ 6.1** ✓; cap arithmetic `248−236.14 = 11.86` ✓, 100 M worst 9.0 ≤ 11.86 ✓, 150 M 12.1 > 11.86 → conditional ✓. Constants single-counted (38.5407 already includes 10 %; no ×1.1 twice) ✓. |
| GC3 / GC2 / GC1 | GC3 is a delta vs C-end with the 50 M trend gate ✓; GC2 held-out ≤C-end+0.02 ✓; GC1 gate-stat `|median Δb| ≤0.05`, `max decay ≤0.999` at 10–20 M ✓; GC0a fp32 ≤1e-4 + GC0b bf16 ≤0.005 ✓ (A +2.53e-4, my own independent **+3.17e-4** on 2 real windows) ✓. |
| labels/decisions | "GLA-S (input-dependent scalar, G=1; not full per-channel)" everywhere ✓; post-D insertion ✓; combined stop ¥248 / cap formula ✓; G=8 branch inactive until a tested kernel ≤1.3× scalar ✓; training-only export with non-GLA serving ✓; 425-key export check ✓. |

---

## 2. Conditions of approval (owner: planner; each has a pre-spend check)

### C1 — The LR plumbing does not implement the plan's own LR table (gates would train at 5e-6, not 2e-4)
**Defect:** P8.3's `_set_lr` sets `g["lr"] = plan_lr(step) × g["lr_mult"]`; P8.4's freeze callback sets
the **gate** group `lr_mult = 1.0`. The gate group's configured `lr=args.gate_lr` (2e-4) is therefore
**overwritten every step by the plan LR (5e-6) × 1.0 = 5e-6** — 40× too low — and the whole gates-only
rung trains at ~5e-6, i.e. the "adaptation" does essentially nothing (bias moves ~0.004 in log space
over 50 M, not 0.38). Additionally the plan's single cosine (`peak 5e-6 → min 2e-6`) cannot encode the
plan's own piecewise table (gates 2e-4 constant, core 0 → 5e-6 → 2e-6).
**Fix:** carry an **absolute per-group LR** and honour it in `_set_lr`:
```python
# train.py param groups
groups = [{"params": core,  "weight_decay": args.weight_decay, "lr_abs": 0.0},
          {"params": gates, "weight_decay": 0.0,              "lr_abs": args.gate_lr}]
# plan.py
for g in trainer.optimizer.param_groups:
    g["lr"] = g.get("lr_abs", lr * float(g.get("lr_mult", 1.0)))
```
and let the freeze/unfreeze callback set the **core** `lr_abs` to 0 / 5e-6 / 2e-6 at the rung
boundaries (piecewise, matching §4's table), gate `lr_abs` 2e-4 (R1/R2) → 1e-4 (R3). This also makes
resume safe (the callback re-applies the absolute values every step).
**Pre-spend check:** after Step 0 + patch, at the first 3 steps print every param group's actual `lr`
and assert gates == 2e-4, core == 0; after the unfreeze (step 764) assert core == 5e-6; and after
5 steps assert the gate `W2.weight` moved (‖Δ‖ > 0) while the frozen core is bit-identical (T6 covers
the latter on CPU; this is the on-instance check).

### C2 — `--gate_lr` is not plumbed through `train.py`/`run_task.py`
**Defect:** the task JSON carries `"gate_lr": 2e-4` and P8.2 references `args.gate_lr`, but
`retnet_hf/train.py` has no `--gate_lr` argument and `run_task.py` forwards only its known keys
(unknown config keys are silently ignored). Applied as written, the run either raises
`AttributeError: args.gate_lr` or (if defaulted) silently uses the wrong gate LR.
**Fix:** add `--gate_lr` to `train.py` and forward `cfg["gate_lr"]` in `run_task.py`'s command builder
(one line each), or read `gate_lr` from the plan file. **Pre-spend check:** `run_task.py --config
tasks/gla_l1.json --dry` prints the exact command including `--gate_lr 0.0002`, and the first-step LR
audit (C1) shows 2e-4.

### C3 — P8.1's import path is wrong and the runbook has no explicit patch/loader verification step
**Defect:** P8.1 inserts `from .gla_kernel import HeadGate` into `retnet_hf/modeling_retnet.py`, but
`gla_kernel.py` lives in `scripts/repair/` — the relative import fails (`retnet_hf/gla_kernel.py` does
not exist). Also the runbook (Steps 0–5) never applies P8.1–P8.4 or verifies that the converted
checkpoint loads with its gates: `plan_eval.py` uses `RetNetForCausalLM.from_pretrained`, which on the
current code **drops gate tensors with a warning** (I observed it) — so GC3 would silently evaluate a
scalar-γ model and report delta≈0.
**Fix:** ship the kernel inside the package (e.g. `retnet_hf/gla_kernel.py` re-exporting/duplicating
`scripts/repair/gla_kernel.py`, or move it and keep a shim) and use
`from .gla_kernel import HeadGate, gla_chunkwise`; add a numbered runbook **Step 0p**: apply P8.1–P8.4,
run `gla_tests.py` (expect 9/9), then
`python -c "from retnet_hf import RetNetForCausalLM as M; m=M.from_pretrained('checkpoints/retnet_500m_repair_heldout_gla', dtype=torch.float32); assert sum(p.numel() for n,p in m.named_parameters() if '.gate.' in n)==229240; print('gates loaded')"`
and an fp32 identity ≤1e-4 on that loaded model. **Pre-spend check:** that command prints
`gates loaded` and the identity; `plan_eval --model <gla dir>` reports the GLA model's gate count in
its load line (add it if absent).

### C4 — `tasks/gla_l1.json` / `plan_gla_l1.json` are inline JSON, not files; GC0c's probe command is invalid
**Defect (a):** §7 gives the task JSON and a second JSON block (the plan file) as text; the second
block is not named `tasks/plan_gla_l1.json`, and no runbook step writes either file. The Lead's
instruction was to check exactly this: they must be files or an explicit "write them at Step 0"
with the exact content (one of the two forms is fine; currently it is neither clearly).
**Defect (b):** the GC0c command `python run_task.py --config tasks/gla_l1.json --max_steps 100` is
**invalid** — `run_task.py` has no `--max_steps` flag, and in plan mode `train.py` overwrites
`args.max_steps` with the plan's `total_steps` (line 363), so a 100-step probe cannot be requested
that way.
**Fix:** Step 0w writes both JSON files (exact content from §7) and validates with
`run_task.py --config tasks/gla_l1.json --dry`; GC0c becomes either (i) "start the ladder, read the
first 100 steps' it/s from the log, then `python run_task.py --ctrl stop`" (≈100 steps of cost, the
compile is needed anyway) or (ii) a dedicated small plan file `plan_gla_probe.json` with a 100-step
stage (a probe run costs one extra compile ≈¥1.9 — prefer (i)). **Pre-spend check:** the dry run
succeeds and the first-100-step rate from the log is computed before the ladder continues (the
ladder's first rung is 763 steps, so stopping at 100 loses nothing).

---

## 3. Non-blocking corrections

1. **GC0b original-side measurement:** the runbook's bf16-delta line only evaluates the converted
   model. Add the C-end export on the same windows
   (`plan_eval.py --model checkpoints/retnet_500m_repair_heldout --files chinese_fineweb_edu_v2,wikipedia_zh
   --max-windows-per-file 2 --tag gla_bf16_base`) and record both losses; A's +2.53e-4 and my
   independent **+3.17e-4** are the evidence, but the run log should show the on-instance pair.
2. **Cap note at repair overrun:** with cap ¥6.81 (repair at ¥241.19), the 50 M worst case is
   ¥5.7–5.9 ≤ 6.81, so 50 M **does fit** (the plan's "only at p≤2 %" is over-pessimistic); state the
   correct rule: at overrun, run the 50 M rung only if `p ≤ (6.81−2.36−0.85−0)/(1.93) − 1 ≈ 86 %`,
   i.e. effectively always; but keep the Lead's defer option.
3. **Wall clock:** state GPU-billed vs elapsed explicitly: 17.23 h (repair GPU) + 0.13 compile +
   0.51 ladder + 0.15 probes ≈ **18.0 h GPU-billed** and ≈ **20.0–20.2 h elapsed** with staging;
   the combined S5 wall (18.2 h GPU) is consistent, but the elapsed window is borderline — record
   the staging time in the ledger.
4. **GC0c abort threshold:** >15 % is conservative (cost-wise even p=35 % fits the 100 M cap); keep it
   as a *quality/time* guard but say why (the ladder's wall clock), so a 15.5 % measurement does not
   discard a viable pilot without a judgement.
5. **Gate-stat checkpoint phrasing:** with C1 fixed, gates at 2e-4 can move b by ~0.38 over 50 M —
   the `|median Δb| ≤0.05` gate at 10–20 M will likely **trip** (0.05 in log space ≈ 5 % decay change
   in ~150–300 steps at 2e-4). State whether tripping means freeze-bias, lower LR, or revert; the
   plan currently says "unless Δ_marginal is improving" which is not a decision rule. Recommend:
   bias updates allowed only up to `|Δb| ≤ 0.05`, then set gate-bias lr_abs to 0 (freeze b, keep W2);
   that preserves input-dependent GLA and avoids the silent γ reset entirely.
6. **`tasks/plan_gla_l1.json` LR block:** after C1, the plan LR becomes the **core** schedule
   (5e-6 → 2e-6); make that explicit and note gates use `lr_abs` (not the plan cosine).

---

## 4. C1–C10 status (v2)

| C | status | note |
|---|---|---|
| C1 definition | **PASS** | GLA-S label everywhere; full/grouped explicitly not delivered; σ-form inconsistency resolved and documented |
| C2 parameter arithmetic | **PASS** | all rows re-derived; 229,240 = 0.0455 %; full d→d 7.87 % rejected |
| C3 kernel correctness/coverage | **PASS with C3 condition** | fp32 path verified (my tests), identity 1.36e-5, equivalence 2.2e-7, registration, roundtrip, freeze, grad audit; decode/prefill declared training-only with non-GLA serving ✓; **P8.1 import path must be fixed** |
| C4 measured step time | **PASS** | exclusive-window evidence: A per-layer +67–73 % / derived +10.3 %, B end-to-end **+14.7 %**, last-8 +6.1 %, last-4 +3.2 %; contaminated smoke quarantined; GC0c on-target probe required before the ladder ✓ |
| C5 training cost | **PASS with C4 condition** | table single-counted, re-derived exactly; fixed ¥2.36; caps/conditional rungs correct; expected ¥6.1 |
| C6 gates/rollback | **PASS with non-blocking 5** | GC0a/b, GC0c, GC1–GC5 numeric; 50 M trend gate; exact rollback; gate-stat decision rule needs sharpening |
| C7 main-goal protection | **PASS** | post-D, repair untouched, non-GLA headline + chat deliverable produced first, delta-vs-C-end adoption, revert exact |
| C8 runbook executability | **FAIL until C1–C4** | inline JSONs, invalid probe command, missing patch/loader step, gate-lr not plumbed; all small |
| C9 risks | **PASS** | 8 risks incl. quality/kernel/decode/gate-lr/budget/wall-clock; R5 matches the measured gate-lr analysis |
| C10 consistency | **PASS with corrections** | labels, numbers, costs consistent; minor corrections in §3 |

---

## 5. Bottom line

The plan is the right answer to the user's question: **the cheapest credible way to add GLA to the
approved repair is a post-repair, heldout-only GLA-S pilot (input-dependent scalar decay, 229 k
params) with a 50→100 M early-stop ladder, expected ≈¥6 and ≤¥9.0 worst case at the default cap,
paid from the ¥13.86 contingency under the ¥248 combined stop.** It is honest that this is a partial
GLA (G=1, not per-channel), that the kernel penalty is a measured 2–15 % carry, and that P(success)
≈0.30. With C1–C4 fixed (all mechanical, each with a pre-spend check) I will sign **APPROVE**.
