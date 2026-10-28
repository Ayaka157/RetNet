# REVIEW B — round 4 (audit of `PLAN_v3.md` + delivered artifacts)

Reviewer B, 2026-10-25 02:0x Asia/Shanghai. Inputs: `PLAN_v3.md` (86,569 B, 01:51:05), the delivered
artifacts as of 01:52–01:53 (`plan_eval.py` 11,987 B, `plan_surgery.py` 19,988 B, `plan_verify.py`
16,665 B, `plan_freeze.py`, `plan_tests.py` 8,470 B), the planner logs, and my own runs of the
delivered tests. No Reviewer-A file was read.

**VERDICT: REJECT — narrow, 4 items.**
`PLAN_v3` resolves B1–B13 and B15–B16 of my rounds 1–3 (with the artifacts largely delivered, not
just promised). Four things still block approval, all small and named precisely below:
(1) the context `Δ_marginal` metric is both mis-formulated in §4.4 and mis-implemented in
`plan_eval.py` — as written it reproduces the ablation, not the effective-length metric;
(2) the P0.5 control arm / heal-first fallback still have no dead-shell manifest in the plan though
the artifact that generates one exists;
(3) the v3 budget/allocation text contradicts itself in four places;
(4) the residual artifact/response gaps (one delivered test fails on the delivered audit JSON, P3 is
prose only, `RESPONSE_r2.md` is absent). Fix these and my verdict is **APPROVE**.

---

## 1. Status of every earlier blocking finding

| ID | status against v3 | evidence |
|---|---|---|
| B1/B10 preflight vs 58.81 % surgery | **FIXED (design)** | P0 patch is now exact code (§ App. A, lines 1152-1178): manifest validation, declared 2-D and 1-D zero regions, `nonzero_at_rest`; no woken weights. `plan_surgery.py` writes the manifest (140 regions / 207,618,048 params). |
| B1/B10 residual: control arm has no manifest | **OPEN (item 2)** | P0 code path ends `else: if ratio < 0.95: raise`; `v21_export` is 32.92 % non-zero with no manifest → P0.5 control arm and §8.8 fallback (a) still cannot start. `plan_surgery.py --manifest-only --kind dead_shell` now exists (lines 112-197) but PLAN_v3 never uses it. |
| B2 per-slab liveness | **FIXED** | `plan_verify._slab_specs/_slab_audit` + v3 §2.5/§3.4/§11.12 honest wording (one-sided identity, 868→0 dead slabs, gated fallback count 502,081,720/2,098,176). I reproduced 868→0 independently in r3. |
| B3 woken trap | **FIXED** | audit never saves; `plan_verify.py` hard-refuses `--save-woken` with lr>1e-5; §8.1.1 conditions intact. |
| B4/B13 A/B gate | **FIXED in content, inconsistent in length** | §8.8 is a real decision table with full-criterion readout and three fallbacks (revive-first / warm-up / heal-first), step-0 measurement added (`crit_rev(0)` Step 3b) ✓. **Length/allocation contradiction = item 3.** |
| B5/B14 context metric | **OPEN (item 1)** | `plan_eval.py` *does* now implement the ablation correctly (state reset, offset preserved, validation row). But see item 1 for `Δ_marginal`. |
| B6 eval glob | **FIXED** | `plan_eval.py` defaults to the 5 criterion shards; all runbook eval commands switched to `plan_eval.py` (Steps 3/3b/6/7). |
| B7 GLA annex | **FIXED** | correctly states full GLA is not affordable (+39.68 M params / +15-35 % step) and labels the pilot as constant per-channel, not GLA. Conditions remain (recurrent path, per-channel inter-chunk formula) but the annex is optional and default NO-GO. |
| B8 inconsistencies | **MOSTLY FIXED** | T1 wording ("matches 2.8471; strict beat ≤2.84") ✓; P90 upper bound 3.07 aligned with scenarios ✓; `save_total_limit=4` everywhere ✓; S5 ¥240 / R10 ¥240 ✓; G0.10 conditional disk gate ✓; staging ¥0.20 ✓; γ-top `max()` ✓; **γ clamped to 1−1e-6 at surgery** ✓ (`plan_surgery.py:70-82`); eos id 2 ✓. Remaining: item 3 and chat target (non-blocking). |
| B9 P0 disk/config gates | **FIXED** | G0.7 re-plan table (1.69/1.60/1.50/1.45), G0.10 disk, G0.3 CPU-exact + GPU tolerance row, G0.6 per-file targets. |
| B11 runbook tool mismatch | **FIXED** | every eval command uses `scripts/repair/plan_eval.py`. |
| B12 L18/19 gates "permanently closed" | **FIXED** | v3 accepts the self-opening ("one-sided identity"), logs all four gate vectors each eval, budgets it via P0.5, and delivers `plan_freeze.py` + `test_gated_gate_stays_zero` as fallback; the "never" wording is corrected. |
| B15 budget contradictions | **PARTIALLY FIXED (item 3)** | rollback ¥9.6 now covered by contingency ¥13.86 ✓; GLA post-D committed 244.14 ≤245, residual 5.86 ✓; S5 consistent ✓. Allocation and §0's sum still conflict. |
| B16 phantom files / patches / response | **PARTIALLY FIXED (item 4)** | `plan_tests.py` delivered and **I ran it**: fast = 6/6 PASS; `--slow` = **8 passed, 1 failed** (`test_grad_coverage_and_slabs`: "audit JSON has no per-slab history — rerun plan_verify.py audit"), `test_identity_exact` PASS, `test_gated_gate_stays_zero` PASS, `test_manifest_matches` PASS. P0/P2 code now shown; **P3 remains prose**; **`RESPONSE_r2.md` absent**. |

---

## 2. Remaining blocking findings

### B17 (was B14) — `Δ_marginal` is wrong in the plan *and* in the code; as written it equals the ablation
**Claim in v3:** §2.5 makes C-T1 = `Δ_marginal ≥ +0.05 CFE / +0.08 wiki` the 2k criterion and
states "`Δ_marginal` baseline ≈ 0 (CFE −0.013, wiki +0.018)"; §4.4 gives the formula
`Δ_marginal = T_short − T_ctx`.
**Evidence (two independent problems):**
1. **Formula:** with `T_short` = tail with `states=None` and `T_ctx` = tail with the full-prefix state,
   `T_short − T_ctx` **is** the ablation (`Δ_ablate`). The marginal metric needs a third arm:
   `T_marg` = tail with the state from **the 256 tokens immediately preceding the tail**
   (`x[:, cut−256:cut]`, run at `offset=cut−256`); then `Δ_marginal = T_marg − T_ctx`.
2. **Implementation (`plan_eval.py:116-122`, mtime 01:51:51):** the marginal arm takes the state from
   `xb[:, :256]` — the **window start** (positions 0–255) — and then jumps the tail to offset 1792:
   a 1,536-token-stale state. For the shipped checkpoint all heads have γ<1, so that state decays to
   ~0 and `T_marg ≈ T_short` → the code would report `delta_marginal ≈ delta_ablate ≈ +0.25`, not
   the +0.00 my correct-protocol sweep measured, and the plan's §2.5 numbers would be contradicted by
   its own evaluator on every gate.
**Why it changes the plan:** C-T1 is the context success criterion; an evaluator that returns the
ablation under the marginal name would either fail a good run or pass a bad one, and P0's recorded
`Δ_marginal₀` would be wrong before any money is spent.
**Required fix (2 lines + 1 paragraph):** in `plan_eval.py` change the marginal arm to
`pre_marg = xb[:, cut-256:cut]`; `_, states_marg = m._forward_hidden(pre_marg, mode="chunkwise",
return_state=True, offset=cut-256)`; keep the tail at `offset=cut`. In §4.4 replace the formula with
`Δ_marginal = T_marg − T_ctx` and label arm 3 "state from the 256 tokens immediately before the
tail". Re-run the P0.6 baseline and confirm `Δ_marginal₀ ≈ 0` (my sweep: CFE −0.013, wiki +0.018)
and `Δ_ablate₀ ≈ +0.14…+0.25`.

### B18 (was B10 residual) — the plan must generate the dead-shell manifest for the control arm and the fallback
**Evidence:** `plan_surgery.py --manifest-only --kind dead_shell` exists (verified in the artifact)
and writes a manifest for the unmodified shell, but **PLAN_v3's runbook and patch never invoke it**:
Step 3 builds only `revived`/`revived_g1`; Step 4 launches `repair_p05_ctl.json` from `v21_export`
(no manifest); P0's `else` branch still raises for <95 % live; §8.8 fallback (a) "run R1-A unrevived
from `v21_export`" has no manifest step. So the two runs that the A/B decision depends on are refused
by the just-installed preflight.
**Required fix:** add to Step 3, before Step 4:
`python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
  --dst checkpoints/repair_v21/ctl_shell --manifest-only --kind dead_shell`
(and copy the manifest next to `v21_export`, or point the P0 patch at `--manifest`), plus the expected
preflight line for the control arm (`32.92 % live, dead-shell manifest accepted`); reference the same
step in §8.8 fallback (a) and in G0.5.

### B19 (was B15 residual) — four-way allocation/budget contradiction; one choice needed
**Evidence (all from v3):** §0 item 5/6: A/B = **2×2,000** steps (0.262 B, ¥10.10), stage D =
**5,000**, committed **¥235.85**, contingency **¥14.15**. §6.2/§7 rows: A/B = **2×1,500** (¥3.79+3.79),
D = **6,000**, committed **¥236.14**, contingency **¥13.86**. §8.8: "Two **2,000-step** runs", but
its formulas use `crit(1500)` and the decision table says "gap after **1,500** steps". §6.4:
`plan_p05.json` = **2,000 steps**; §12 Step 4 = **2×1,500** and "read step-1500 eval_loss".
Both allocations give the same 85,000 total steps / 5,570,560,000 tokens / ¥214.69 (so the token and
money totals are safe), but the plan cannot be executed from a self-contradictory instruction set, and
§0's committed total is arithmetically wrong either way (214.69+21.45 = **236.14**, cont **13.86**).
**Required fix:** pick one allocation and make it consistent in §0, §6.2, §6.4, §7, §8.8, §12.
Recommendation: keep the **2×2,000** A/B (more statistical power, matches §0's rationale) and
**D = 5,000**; then §7's two A/B rows become 2,000 steps / 131,072,000 tok / 0.362 h / ¥5.05 each,
the subtotal stays 85,000 steps / ¥214.69, committed ¥236.14, contingency ¥13.86, §8.8 formulas use
`crit(2000)`, §12 Step 4 says 2×2,000 / ≈45 min / ¥10.10. Fix §0's ¥235.85 → ¥236.14 and ¥14.15 →
¥13.86.

### B20 (was B16 residual) — one delivered test fails on the delivered artifacts; P3 and RESPONSE_r2 still missing
**Evidence (my run of `scripts/repair/plan_tests.py --slow`):** `8 passed, 1 failed` —
`test_grad_coverage_and_slabs` fails with "audit JSON has no per-slab history — rerun
plan_verify.py audit": `logs/repair_v21_planner/audit_slabs.json` is still the old 2-KB format (the
new `plan_verify.py` writes `slab_hist`, and `audit_slabs.log` shows the slab lines, but the JSON was
not regenerated). Also: Appendix A **P3 (SlabAudit) is still prose** ("~60 lines, reuses
_slab_specs copied into train.py"), while P0/P2 are exact code; and **`RESPONSE_r2.md` does not
exist**, so my B1–B9 and B10–B20 have no written accept/reject answers — the protocol requires them.
**Required fix:** (a) re-run `plan_verify.py audit` (or make the test parse `audit_slabs.log`) so
the delivered test suite is green on the delivered artifacts; (b) give P3 as exact code, including
the DDP exit path (`sys.exit` → `RuntimeError` so torchrun tears down cleanly) and the expected
step-1 dead-slab set; (c) deliver `RESPONSE_r2.md` answering every B-ID from rounds 1–4 (and A's
B-IDs) with accept/reject + evidence.

---

## 3. Non-blocking items still open

1. **Chat criterion**: v3 keeps chat-val T2 ≤2.60 / hard-fail 2.80 while the current export is
   2.4595 — a T2 target that permits regression. Set T2 ≤2.46 (no regression), hard-fail >2.60,
   stretch ≤2.30.
2. **G0.3 GPU identity tolerance**: §8. G0.3 specifies a GPU tolerance row
   (`≤1e-6 × max|logits|`) but `plan_verify.py identity` prints only `max|dlogits|` (fp32). Either add
   a `--tolerance` exit code or state that the GPU row is a human-recorded diagnostic.
3. **`plan_eval.py` marginal-arm cost**: the fixed marginal arm adds 256 prefix + 256 tail tokens
   per window (+12.5 % over the plain eval); the 0.35 h probe line still covers it — state it.
4. **Fused CE provenance**: G0.7 covers it; keep the "unmeasured component" caveat in §6.1.
5. **`test_gated_gate_stays_zero`** is already in `plan_tests.py` as promised (PASS in my run) — keep
   the reference.
6. **Export round-trip**: `verify_export` still only greps `_orig_mod.`; add the load-and-compare row
   to Step 8 (365 keys, tied `lm_head`, logits vs the training model).

---

## 4. What I verified with commands

* `python scripts/repair/plan_tests.py` → **6/6 PASS** (fast).
* `python scripts/repair/plan_tests.py --slow` → **8 passed, 1 failed** (`test_grad_coverage_and_slabs`,
  stale audit JSON); `test_identity_exact` PASS, `test_manifest_matches` PASS,
  `test_gated_gate_stays_zero` PASS with the expected 502,081,720/2,098,176 gated split.
* Read `plan_surgery.py`: γ clamped to 1−1e-6 (lines 70-82); `--manifest-only --kind dead_shell`
  exists (112-197); γ-top uses `torch.maximum` (pure extension).
* Read `plan_eval.py`: ablation arm correct; marginal arm takes `xb[:, :256]` (B17).
* Read `plan_freeze.py`: `freeze_l1819_gates`, `FreezeReadSide`, `assert_gates_zero` present.
* Re-derived v3 budget: 85,000 steps = 5,570,560,000 tokens × 38.5407e-9 = ¥214.69; +21.45 =
  ¥236.14; 250−236.14 = ¥13.86; GLA draw 244.14 ≤245, residual 5.86 ✓ (the §0 alternative numbers
  are the stale ones).
* Did not verify on GPU (3070 occupied by other agents' jobs): the paid-instance throughput, the
  fixed marginal metric's actual baseline, P0.5 outcome. The plan correctly routes these to P0.

---

## 5. Acceptance list for `PLAN_v3.1` (then APPROVE)

1. B17: `plan_eval.py` marginal arm fixed to the 256 tokens immediately before the tail; §4.4
   formula and labels fixed; P0 re-measures `Δ_ablate₀` and `Δ_marginal₀`; C-T1 stays
   `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`.
2. B18: dead-shell manifest command in Step 3 for the control arm, referenced from §8.8 fallback (a)
   and G0.5, with the expected preflight line.
3. B19: one allocation, consistently in §0/§6.2/§6.4/§7/§8.8/§12; committed ¥236.14, contingency
   ¥13.86.
4. B20: regenerate `audit_slabs.json` (green test suite), exact P3 code, `RESPONSE_r2.md` answering
   all B-IDs.
5. Non-blocking §3.1 (chat target) adopted; §3.2–3.6 answered or accepted.

If those land, I will sign APPROVE: the surgery is proven and instrumented, the data and budget
arithmetic are exact, the A/B gate protects the spend, the context claim is honestly re-scoped to a
measurable marginal metric, and the residual risks (P(≤2.85)≈0.55, revival transient, γ-curriculum
recovery) are stated rather than hidden.
