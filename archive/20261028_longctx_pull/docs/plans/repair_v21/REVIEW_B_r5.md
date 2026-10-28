# REVIEW B — round 5 (final audit of `PLAN_v5.md` + current artifacts)

Reviewer B, 2026-10-25 02:1x Asia/Shanghai. Inputs: `PLAN_v5.md` (01:55:07), `RESPONSE_r2.md`,
current artifacts (`plan_eval.py` 01:54:23, `plan_verify.py` 01:47:06, `plan_tests.py` 01:52:11,
`plan_surgery.py` 01:52:07, `plan_freeze.py`), my own runs, and the Lead's independently measured
context baselines. No Reviewer-A file was read.

**VERDICT: APPROVE WITH CONDITIONS.**
`PLAN_v5` closes B1–B20 of my rounds 1–4. The four remaining defects are mechanical (three lines of
patch code, one stale JSON, one response addendum), each with an exact fix and a pre-spend check
below; none changes the strategy, the token budget, the success criteria, or the context claim.
Under the protocol's "APPROVE WITH CONDITIONS" rule (non-blocking conditions with an owner and a
check that can be run before money is spent), I sign approval subject to C1–C4.

---

## 1. Closure of every blocking finding

| ID | r1–r4 finding | status in v5 | evidence |
|---|---|---|---|
| B1/B10 | preflight rejects the 58.81 % surgery | **CLOSED** | P0 patch = manifest validation (declared 2-D/1-D zeros, `nonzero_at_rest`, gamma checks), no woken weights; `plan_surgery.py` writes the manifest; dead-shell variant with `RETNET_ALLOW_DEAD_SHELL=1` for the control arm. |
| B2/B4 | per-tensor liveness audit; 2.1 M slab | **CLOSED** | 1,280-slab audit in `plan_verify.py` + P3; honest wording (868→0 slabs; gated fallback count 502,081,720/2,098,176); I reproduced 868/210,501,632 → 0 independently. |
| B3 | `--save-woken` overfit trap | **CLOSED** | never saved by default; `plan_verify.py` hard-refuses lr>1e-5; fallback gated by lr=1e-6 + loss/Δctx/per-tensor assertions. |
| B4/B13 | A/B before the heal spend | **CLOSED** | P0.5 = 2×2,000 steps, strictly sequential, full-criterion readout (Lead requested this allocation; v5 implements it), `crit_rev(0)` measured in Step 3b, fallbacks (heal-first / write-side-only / freeze) written and funded. |
| B5/B14/B17 | context metric wrong / ablation vs marginal | **CLOSED** | `plan_eval.py` now uses the state from the **256 tokens immediately before the tail** (`x[cut-256:cut]` at `offset=cut-256`); §4.4 formula `Δ_marginal = T_marg − T_ctx`; both metrics reported; C-T1 = `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`; published claim = "partially addressed", never "restored"; validation row required. Lead measured Δ_ablate ≈ +0.25 and Δ_marginal ≈ 0 (mean +0.009); plan's smoke −0.0008; my P=256→2048 sweep −0.013/+0.018. **All three agree.** |
| B6/B11 | eval glob / wrong evaluator | **CLOSED** | `plan_eval.py` 5-file default; all runbook/gate commands switched; `eval_holdout.py` declared legacy. |
| B7 | GLA annex | **CLOSED as scoped** | full GLA costed and deferred (+39.68 M params, +15–35 % step); pilot explicitly a constant per-channel variant, default NO-GO; recurrent-path note still a condition (C4). |
| B8/B15/B19 | budget/inconsistency | **CLOSED** | one allocation (A/B 2×2,000 + D 5,000; 81,000+4,000 = 85,000 steps = 5.5706 B); committed ¥236.14, contingency ¥13.86; S5 ¥240/17 h; `save_total_limit=4`; G0.10 conditional disk; GLA post-D ≤¥245 (residual ≥5); staging ¥0.50; T1 wording "matches 2.8471, strict beat ≤2.84"; P90 3.07 aligned. |
| B8.6/γ | γ rounding to 1.0 in fp32 | **CLOSED** | `plan_surgery.py` clamps the design formula to ≤1−1e−6 before saving. |
| B12 | L18/19 gates self-open | **CLOSED by decision** | Lead decision: accept the gradual co-trained opening; all four gate vectors logged every eval; freeze fallback delivered (`plan_freeze.py` + passing `test_gated_gate_stays_zero`) with the honest 502,081,720/2,098,176 gated count. "Stays closed" wording deleted. |
| B16/B20 | phantom artifacts | **CLOSED except C3/C4** | `plan_tests.py` delivered; **my run: fast 6/6 PASS; `--slow` 8 passed, 1 failed** only on the stale audit JSON (C3); P3 now exact DDP-safe code; `RESPONSE_r2.md` answers A's B8–B16 and my B10–B16 (addendum for B17–B22 needed, C4). |
| chat criterion | ≤2.60 permitted regression | **CLOSED** | T1 chat-val ≤2.46 (=current 2.4595), acceptable ≤2.60, stretch ≤2.30, hard-fail >2.80. |

Lead's independent marginal-baseline measurement (`common_ctx_marginal.py`: Δ_ablate +0.247/+0.259/
+0.243, Δ_marginal +0.012/−0.041/+0.056, validation 6.6e−4…1.7e−3 bf16) is consistent with the
corrected protocol and with my sweep; the C-T1 +0.05 target is a real ~0.05-nat long-position
improvement over a ≈256-token-effective baseline.

---

## 2. Conditions of approval (owner, exact fix, check-before-spend)

### C1 — P0 patch must import `json` and `os` (owner: planner; 1-line fix)
**Defect:** the P0 code inserted into `_preflight` uses `json.loads(...)` and `os.environ.get(...)`,
but `retnet_hf/train.py` imports **neither at module level** (top imports: `argparse`, `sys`,
`pathlib.Path`, `torch`, `transformers`; `json` is imported inside `_sync_resume_state`, `os as _os`
inside `main`). Applied as written, the first launch dies with `NameError: name 'json' is not
defined` inside the preflight — after paying for P0.
**Fix:** the patch's first line must be `import json, os` (or the diff adds them to the module
header). Add the imports to P2/P3 as needed (`os`, `torch.distributed as dist`).
**Check:** after patching, `python -c "import json,os; import retnet_hf.train"` and then the G0.5
preflight print (`surgery manifest accepted`) on the first launch — G0.5 would fail immediately, so
the cost of a miss is one compile-free launch, not a paid step.

### C2 — P3 callback must bind the model; `kw.get("model", self.model)` cannot work (owner: planner; 2-line fix)
**Defect:** transformers 4.57's `CallbackHandler.on_step_end(args, state, control)` passes no `model`
kwarg, and `SlabAudit` never sets `self.model`, so `kw.get("model", self.model)` raises
`AttributeError` on the first step-1 audit. (P2's `GammaGuard` is fine — it closes over `model` from
`main`.)
**Fix:** `SlabAudit(model)` constructor storing `self.model = model`, and call `self._check(args,
state)` using `self.model`; same constructor-binding pattern the repo already uses in
`make_plan_callback(...).bind(trainer, train_ds)`.
**Check:** `train.py` step-1 audit line must appear in the smoke (it prints the 868 expected
read-side dead slabs); the run does not proceed silently without it.

### C3 — regenerate `audit_slabs.json` with the current `plan_verify.py` (owner: planner; 1 command)
**Defect:** `logs/repair_v21_planner/audit_slabs.json` (01:55:07, 2,345 B) is the old format without
`slab_hist`, so `plan_tests.py --slow` is **8 passed, 1 failed**
(`test_grad_coverage_and_slabs: "audit JSON has no per-slab history"`); v5 claims it was regenerated.
The current script does write `slab_hist` — I re-ran it and got 868 → 0 dead slabs with the field
present.
**Fix:** `python scripts/repair/plan_verify.py audit --revived logs/repair_v21_planner/revived
--seq 128 --steps 5 --lr 1e-4 --device cpu --out logs/repair_v21_planner/audit_slabs.json`
(or make the test invoke the audit itself). This is a local-artifact claim, not an execution risk —
the runbook re-runs the audit fresh in Step 3.
**Check:** `python scripts/repair/plan_tests.py --slow` → 9/9 PASS.

### C4 — RESPONSE addendum for B17–B22 and the two remaining annex conditions (owner: planner; docs)
**Defect:** `RESPONSE_r2.md` predates my r4/r5 and does not answer B17 (marginal metric), B18
(dead-shell), B19 (allocation), B20 (artifacts), or C1/C2. The protocol requires every blocking ID
answered with accept/reject + evidence. Also the GLA annex still needs two written conditions if the
pilot is ever run: (i) `_recurrent_retention` / `_parallel_final_state` must be converted too (or the
pilot declared eval-only) — otherwise train/eval and decode use different decays; (ii) the
inter-chunk closed form under per-channel decay is a per-channel weighted `einsum`, not the unchanged
`T[None] @ U_flat`.
**Fix:** a short `RESPONSE_r3.md` (or an appendix to `RESPONSE_r2.md`) with the five answers, and the
two GLA notes added to §10.
**Check:** written document; the Lead's final-approval checklist can verify each ID appears.

No other condition is attached: the surgery proof (bit-identical step-0 logits, per-slab liveness),
the data plan (exact token inventory, 2.50 / 1.82 passes, eos id 2 at 0.073 %), the budget
(85,000 steps = 5.5706 B = ¥214.69 training, ¥236.14 committed, ¥13.86 contingency, GLA ≤¥8 →
residual ≥5), the gate structure (P0 / G0.9 A/B / G1–G4 with numeric thresholds and rollbacks), the
evaluation protocol (5-file criterion, state-reset ablation **and** marginal metric with a validation
row), and the runbook (cold instance → staging → P0 → sequential A/B → R1 → boundary gates → R2 →
chat → export → shutdown) are all verified against the repository and my measurements.

---

## 3. What I verified with commands in this round

* `plan_eval.py` (01:54:23): marginal arm now `pre_m = xb[:, cut-256:cut]` at `offset=cut-256`;
  reports `delta_ablate`, `delta_marginal`, `ablation_valid_max`; 5-file default.
* `plan_verify.py` (01:47:06): `slab_hist` is written by `cmd_audit` (line 199); I re-ran the audit on
  the planner's revived checkpoint: step 1 = 868 dead slabs / 210,501,632 params, step 2–5 = 0,
  non-finite gradients = 0.
* `plan_tests.py`: fast **6/6 PASS**; `--slow` **8 passed, 1 failed** (C3).
* `plan_surgery.py`: `--manifest-only --kind dead_shell`; γ design formula clamped to ≤1−1e−6;
  γ-top `torch.maximum`; manifest writer with 140 regions / 207,618,048 params.
* `plan_freeze.py`: `freeze_l1819_gates` / `FreezeReadSide` / `assert_gates_zero`; the freeze test
  passed with the expected 502,081,720 / 2,098,176 split.
* v5 budget re-derived: 5.05+5.05+35.36+101.03+55.57+12.63 = 214.69 ✓; 5,570,560,000 × 38.5407e−9 =
  214.69 ✓; +21.45 = 236.14 ✓; 250−236.14 = 13.86 ✓; GLA 244.14 ≤245, residual 5.86 ✓; wall clock
  19.4 h ✓.
* Context protocol cross-check: my offset-preserving sweep (CFE `L(tail|P=256..2048)` = 3.38286 /
  3.39416 / 3.39559 / 3.39633; marginal −0.013; wiki +0.018) agrees with the Lead's independent
  immediate-256 measurement (Δ_marginal mean +0.009) and with the plan's smoke (−0.0008).

Could not verify (correctly deferred to P0): paid-instance throughput, P0.5 A/B outcome, final
criterion, GLA kernel cost.

---

## 4. Residual risk statement (as the plan itself gives it)

P(≤2.85) ≈ 0.55, P(≤3.10) ≈ 0.85, point 2.79, 80 % interval [2.60, 3.02], P90 3.07; the revived
338 M parameters are upside, not premise; the context goal is "partially addressed" by construction
and only claimed on `Δ_marginal`; the GLA additional goal is explicitly deferred with arithmetic.
With C1–C4 closed, the plan is execution-ready and I approve it.
