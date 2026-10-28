VERDICT (round 3, on `PLAN_v3.md` + the settled context-metric definitions): **APPROVE WITH
CONDITIONS**. v3 closes 8 of the 9 round-2 blocking items verifiably (surgery manifest writer +
tests, 5-file evaluator, sequential A/B, disk gate, identity on CPU + GPU tolerance, budget
236.14/13.86/5.86, frozen-gate fallback, honest liveness lines, delivered files). One substantive
condition remains — the delivered marginal-context arm does not implement the settled
`Δ_marginal` definition and returns +0.37 where the cross-validated baseline is −0.013 (AC1) — plus
four small consistency/delivery conditions (AC2–AC5). All are checkable before the first paid
minute; none changes the training plan, budget or main success claim.

# REVIEW_A — round 3

Reviewer A (numbers & evidence). Inputs: `PLAN_v3.md` (1,215 lines), `RESPONSE_r1.md`,
`REVIEW_PROTOCOL.md`, Lead's settled context definitions (Δ_ablate / Δ_marginal), and my own runs.
Independence kept: I did not read `REVIEW_B_*` files; where the Lead relayed B's numbers I
cross-checked them with my own measurement.

## 1. Round-2 blocking findings: closure status on v3

| r2 ID | item | v3 status | how I verified |
|---|---|---|---|
| B8 | L18/19 gates self-open, freeze-or-accept | **RESOLVED** | §2.5 “default = accept the self-opening”, P3 logs all four gate vectors every eval; freeze fallback delivered as `scripts/repair/plan_freeze.py` + `test_gated_gate_stays_zero`; honest liveness line 502,081,720 (99.584 %) / 2,098,176 (0.416 %) when frozen. I ran the fast tests: `test_gated_gate_stays_zero` PASS. |
| B9 | P0 baseline evaluated 6 files (3.5773) | **RESOLVED** | `scripts/repair/plan_eval.py` filters to the 5 criterion shards by default (`--all-files` for skypile only); `test_eval_default_is_five_files` PASS; step-0 `revived_g1` eval added (step 3b) for the A/B `crit_rev(0)`. |
| B10 | context metric | **PARTIALLY RESOLVED — see AC1** | the plan now distinguishes Δ_ablate and Δ_marginal (§2.5, §4.4), deletes the truncation probe, and targets C-T1 on Δ_marginal. But the delivered marginal arm is not the settled metric (measurement below). |
| B11 | concurrent P0.5 arms on one 2-GPU box | **RESOLVED** | budget rows say “sequential” and runbook step 4 has `wait` between arms; 2×1,500 steps ≈35 min, ¥7.58 ✓. |
| B12 | phantom patches/tests/manifest | **RESOLVED** | `plan_surgery.py` writes `surgery_manifest.json` (declared-zero regions + `nonzero_at_rest`); delivered `plan_eval.py`, `plan_tests.py`, `plan_freeze.py`; P0/P2/P3 supplied as concrete code blocks in Appendix A. I ran `python scripts/repair/plan_tests.py`: **7 passed, 0 failed** (slow identity/slab tests are opt-in and must be run in P0 — AC4). |
| B13 | G0.1 ≥70 GB vs 50 GB adapter | **RESOLVED** | G0.10 conditional disk gate: ≥70 GB → limit 4; 50–70 → limit 2 + prune; <50 → stop; §6.3 disk arithmetic ≈65 GB peak / 50 GB adapter ≈38 GB. |
| B14 | contingency <5 %, GLA buffer <5 | **RESOLVED** | B 42,000→40,000: step-based ¥214.69 + non-training ¥21.45 = **¥236.14**; contingency **¥13.86 (5.54 %)**; GLA 8.00 ⇒ residual **¥5.86 ≥5**; S5 ¥240 with one-checkpoint worst case ¥241.19 <250 ✓. (I re-derived all rows: 5,570,560,000 × 38.5407e-9 = 214.69 ✓; sums ✓.) |
| B15 | identity gate exact on CUDA | **RESOLVED** | G0.3 splits: fp32 **CPU** exact `max|Δlogits|=0.0` (G0.3) + CUDA tolerance row `≤1e-6 × max|logits|`; runbook step 3 runs both. |
| B16 | consistency sweep | **RESOLVED except 4 stale strings** | save_total_limit=4 (all sites), R10/S5 ¥240, R5 0.25 B, R11 2.50 passes, §2.4 BC updated, §8.4 gate-opening text now a contingency, GLA contingency consistent. Remaining stale: §5.4 “(2.61 vs ≤4)”, rejected-alternatives #5 “2.61”, rejected-alternatives #3 wording (“open at t=0 … Rejected” — now the default *is* a gradual co-trained opening; reword), §4.2 “Δ_ctx ≥ +0.20 at G2” label (should name Δ_ablate/Δ_marginal). → AC3. |

## 2. Condition AC1 (must fix before P0 code-freeze) — the marginal-context arm is wrong

**Claim in v3**: §4.4 defines `Δ_marginal = T_short − T_ctx` where `T_ctx` = tail with states from the
**full** prefix `x[:1792]`; `plan_eval.py` implements a “marginal arm” as states from `x[:256]` then
the tail `x[1792:]`, skipping the 1536-token middle; §2.5 quotes the correct baseline (−0.013 CFE /
+0.018 wiki).
**Evidence (my independent run, RTX 3070 bf16, fast chunkwise, 2 windows/file; saved in
`REVIEW_A_marginal.json`)**:

| quantity | CFE | wiki |
|---|---:|---:|
| T_full (full-window last-256 CE) | 3.39796 | 4.14057 |
| T_short (fresh 256-token tail, zero state, offset 1792) | 3.65297 | 4.33988 |
| **Δ_ablate** = T_short − T_full | **+0.25501** | **+0.19931** |
| T_ctx512 (contiguous 512-token context: `forward(x[1536:], offset=1536)`, tail CE) | 3.38567 | 4.15943 |
| T_ctx1792 (contiguous 1792-token context: `forward(x[256:], offset=256)`, tail CE) | 3.39834 | 4.14125 |
| **Δ_marginal** = T_ctx512 − T_ctx1792 (settled definition) | **−0.01268** | **+0.01818** |
| plan_eval's current marginal arm (state from `x[:256]` → tail, gap) minus T_full | **+0.36863** | +0.20772 |

- My Δ_ablate (+0.255 CFE) reproduces the Lead's +0.248; my Δ_marginal (−0.0127 CFE / +0.0182 wiki)
  reproduces Reviewer B's −0.01347 / +0.01754 within 1e-3. **The cross-validation is settled and my
  numbers confirm both sides.**
- Therefore: (a) §4.4 step 3 (`x[1792:]` with full-prefix states, `Δ_marginal = T_short − T_ctx`)
  is algebraically identical to the ablation (`T_ctx = T_full` by the validation row) → it does not
  measure effective length; (b) `plan_eval.py`'s actual arm skips the 1536-token middle, so its
  state carries no gap decay and the wrong content → its reported `delta_marginal ≈ +0.37` (my
  measurement of its arm), i.e. ~0.38 nat away from the settled baseline. A gate reading this number
  cannot test C-T1.

**Required fix (small, no kernel work):**
1. Replace the marginal computation in `plan_eval.py` with two *contiguous* context-length arms on
   the same last-256 targets:
   ```python
   def _ctx_at_P(model, xb, yb, P):
       cut = xb.shape[1] - P
       lg = model._forward_hidden(xb[:, cut:], mode="chunkwise", offset=cut)
       return float(_ce_from_logits(lg, yb[:, cut:])[-256:].mean())
   T512, T1792 = _ctx_at_P(m, xb, yb, 512), _ctx_at_P(m, xb, yb, 1792)
   delta_marginal = T512 - T1792          # 512 provides >=256 tokens of history for the tail
   delta_ablate   = T_short - T_full      # keep the existing state-reset arm
   ```
   (`x[1536:]`/`x[256:]` are chunk-aligned: 1536/256 are multiples of 128.)
2. Fix §4.4's numbered protocol to describe these arms (and state why P=512 not 256 is the
   “≥256 history” arm), and state that the validation row is `|T_ctx1792 − T_full| ≤ 1e-6 fp32 /
   ≤5e-3 bf16` (my measurement: 3.39834 vs 3.39796 in bf16).
3. Add `test_ctx_metrics_match_published_baseline` to `plan_tests.py`: on `v21_export`, a few CFE
   windows must give `Δ_ablate ∈ [+0.18, +0.28]` and `Δ_marginal ∈ [−0.03, +0.03]`; wiki
   `Δ_marginal ∈ [0.00, +0.04]`. This makes the published protocol self-checking.
4. Only then may C-min/C-T1 read `delta_marginal`; C-T1 targets remain Δ_marginal ≥ +0.05 CFE /
   +0.08 wiki, and the report must still say “partially addressed” unless C-T1 holds.

## 3. Conditions AC2–AC5 (small)

- **AC2** (labels, C12): G0.6 currently says “`Δ_ctx₀` (state-reset) ≥ +0.10” — replace with
  “record `Δ_ablate₀` (expect +0.18…+0.28) and `Δ_marginal₀` (expect −0.03…+0.03); refuse to report
  if the validation row fails”. G1/G2 lines “`Δ_ctx ≥ Δ_ctx₀ − 0.05/−0.02`” → name them
  `Δ_ablate` and add “record Δ_marginal”. §4.2 “only if … `Δ_ctx ≥ +0.20` at G2” → `Δ_ablate ≥
  +0.18`.
- **AC3** (stale text, C12): §5.4 and rejected-alternatives #5 still say “2.61 passes” (v3 is
  2.50/3.50); rejected-alternatives #3 (“Aggressive revival (open 768:1024 at t=0) … Rejected; the
  block stays closed”) now contradicts the accepted self-opening default — reword to “rejected as a
  hard one-shot switch; the default is the gradual co-trained opening (R17) with the freeze
  fallback”; §2.5's “planner's +0.239 from plan_verify.py ctxprobe is the same metric” should note
  ctxprobe is the old truncation implementation (diagnostic only), not the gate.
- **AC4** (P0 completeness, C2/C10): P0 must run `python scripts/repair/plan_tests.py --slow` (the
  identity + slab tests; they take minutes, not the fast 7), apply the P0/P2/P3 code blocks to
  `retnet_hf/train.py` **before** the GPU billing starts (they are given verbatim in App A — confirm
  `import json`/`Path` are already imported there, and that the manifest path is resolved against the
  model dir, not cwd), and record the `[preflight] surgery manifest accepted` line.
- **AC5** (delivery): runbook step 0 must say “patch `retnet_hf/train.py` with P0/P2/P3 and run
  `plan_tests.py --slow` green” as a numbered step (currently the patch instruction is in the
  preamble, not in the step list); `RESPONSE_r1.md` must answer my r1 B1–B7 and r2 B8–B16 by ID
  (it answers C1–C6 and L1–L15) — the protocol requires the mapping for the record.

## 4. Independent calculations re-checked in v3 (all consistent with mine)

- budget: 85,000 steps × 65,536 = 5,570,560,000 tokens; ×38.5407e-9 = ¥214.69; non-training
  ¥21.45; committed ¥236.14; contingency ¥13.86; +GLA ¥8 ⇒ ¥244.14, residual ¥5.86 ✓.
- passes: 4.981 B pretrain = 2.50 Chinese passes this round, 3.50 cumulative; EN 1.76 this round.
- stage arithmetic: A 14,000 + B 40,000 = 54,000 (G2); C 22,000 (G3 at 76,000); D 6,000 (82,000);
  +P0.5 3,000 = 85,000 ✓.
- liveness: post-surgery 296,510,377 = 58.81 %; frozen-fallback count 502,081,720 / 2,098,176
  (0.416 %) ✓ (my derivation).
- disk: limit-4 ≈ 3.1 GB/checkpoint; peak ≈65 GB; conditional gate at 70/50 GB ✓.
- S5 ¥240: committed 236.14 + one 2,000-step checkpoint ¥5.05 = 241.19 < 250 ✓.

## 5. What I verified myself (commands + observed output)

- `python scripts/repair/plan_tests.py` → **7 passed, 0 failed** (includes
  `test_manifest_matches`, `test_gated_gate_stays_zero`, `test_eval_default_is_five_files`,
  `test_beta_bytes_preserved`, `test_read_side_columns_zero`, `test_new_rows_filled`,
  `test_gamma_edit_only_touches_gamma`); slow identity/slab tests are skipped without `--slow`.
- `scripts/repair/verify_a_marginal*.py` → the table in §2 (bf16, 3070): Δ_ablate +0.255 CFE /
  +0.199 wiki, Δ_marginal −0.0127 / +0.0182, plan_eval's marginal arm ≈ +0.37 wrong.
- Read: `plan_eval.py` (5-file default; `_forward_hidden` arms; delta_ablate/delta_ctx/
  delta_marginal fields), `plan_surgery.py` manifest block, `plan_freeze.py` existence,
  `plan_tests.py` list, `retnet_hf/train.py::_preflight`, `plan_build_data.py`, App A code blocks,
  runbook steps 1–8.
- Earlier rounds' evidence still stands: boundary identity 0.0 (fp32 CPU, planner artifact),
  slab/gate self-opening trace, budget/mix arithmetic, data inventory, baseline 3.5023
  reproducibility.

## 6. What I could not verify

- `plan_eval.py` on the two-card instance (throughput/precision) — P0 covers it; my GPU checks were
  single-window bf16 on the 3070.
- `plan_tests.py --slow` runtime (identity + slab) on this machine — must be recorded in P0 (AC4).
- The preflight patch applied to the real `train.py` (only the code text exists now).
- GLA kernel (annex, default NO-GO, unchanged).
