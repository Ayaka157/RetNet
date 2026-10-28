# REVIEW B — round 2 (full audit of `PLAN_v1.md` against C1–C12)

Reviewer B, 2026-10-25 01:4x Asia/Shanghai. Inputs: `PLAN_v1.md` (953 lines), `REVIEW_PROTOCOL.md`,
`BRIEF.md` + Lead corrections, `evidence/LEAD_MEASUREMENTS.md`, the planner's deliverables
(`scripts/repair/plan_surgery.py`, `plan_verify.py`, `plan_build_data.py`) and my own round-1
measurements (re-measured where PLAN_v1 makes a new numeric claim). I did not read Reviewer A's file.

**VERDICT: REJECT (PLAN_v1).**
The plan's strategy is right and most of its arithmetic is right, but as written it cannot execute:
run 1 is refused by the trainer's own preflight (B1), the liveness claim it certifies is not the
claim it measures (B2), the "woken checkpoint" escape hatch would silently corrupt the starting
weights if used (B3), the revival transient is not gated before the ¥32 heal spend (B4), the
context criterion is measured with a position confound and is already satisfied by the *baseline*
(B5), and the P0 baseline command will read the wrong (6-file) number and stop the run (B6). All
nine findings below are fixable in `PLAN_v2.md` without changing the architecture, the token budget
or the headline. I list exactly what "fixed" means at the end of each item; I expect v2 to clear
them.

---

## 1. Blocking findings

### B1 — Run 1 cannot start: `_preflight` rejects the surgery checkpoint (58.81 % ≠ ≥95 %)
**Claim in PLAN_v1:** §12 step 4 expects `[preflight] live params 504,179,896/504,179,896 = 100.00 %`,
and G0.5 requires "preflight live ratio > 99 %".
**Evidence:** the launch model is `checkpoints/repair_v21/revived` (or `revived_g1`), which is
**296,510,377 / 504,179,896 = 58.81 % non-zero by design** (read-side columns must be exactly zero to
keep step-0 logits identical; §11.3 of the plan quotes this number itself).
`retnet_hf/train.py:226-231` computes `live_param_ratio(model)` and raises `SystemExit` when
`ratio < 0.95`; the call at `train.py:352` happens after `from_pretrained`, before the Trainer is
built. Nothing in the plan's patch list (P1 eval, P2 γ-guard, P3 per-tensor grad audit) patches this
function, and the runbook's 5-step audit is read-only (no `--save-woken` in step 3). So the cold
runbook halts at launch, after paying for P0.
**Why it changes the plan:** it is the single most concrete execution blocker; also G0.5's wording
(>99 %) and §12's expected output are inconsistent with the checkpoint the run is launched from.
**Required fix:** choose one and write it into the plan + runbook:
(a) *preferred* — replace the value-count preflight with a **manifest-based** gate: the surgery
writes the exact set of regions that are structurally zero at step 0 (read-side columns), preflight
asserts `zero == manifest` and refuses on any *unexpected* zero; liveness is then certified by the
gradient-coverage audit of B2 after the first optimizer step. Keep a ≥95 % *final* check for
checkpoints loaded later (resume/R2).
(b) train from a "woken" checkpoint only under the B3 conditions (lr ≤ 1e-6, held-out-checked).
And fix G0.5/§12's expected print to match the actual launch ratio.

### B2 — The liveness claim is per-tensor, but 2.1 M parameters are slab-dead at steps 1–3; "all 504 M used" is not proven
**Claim in PLAN_v1:** §3.4 "step 3: 504,179,896/504,179,896 non-zero; 0 zero-grad parameters from
step 2 on `[measured]`", §3.5 `test_grad_coverage_5step`, §2.5 "all-parameter liveness 100 %".
**Evidence:** those statements are about `p.grad.abs().max() != 0` per **tensor**. Independently
confirmed on the planner's surgery: `blocks.18/19.msr.out_proj` and `blocks.18/19.ffn.2` rows
768:1024 (2 × 256 × 2048 × 2 = **2,097,152 params = 0.42 %**) have **grad_absmax = 0.0 at steps
1–3**, because they write residual dimensions whose only readers (`norm1/norm2.gamma_new[0:256]` of
layers 18/19, `final_norm.gamma_new`) are gated to 0; `final_norm.gamma_new` itself does receive
0.0063. My round-1 `verify_b_surgery.py` shows the same failure mode of the predicate: on a good
revival the per-element zero-grad fraction is 48.05 % → 6.86 % → 0 % at steps 1/2/3, while the
per-tensor count is already 0 from step 2 — i.e. the implemented predicate cannot see a dead slab
inside a live tensor, and it accepts NaN (only `isnan`, not `isfinite`, is checked in
`plan_verify.py::cmd_audit`, and there only in `grad_nan`).
**Why it changes the plan:** the mission's item 1 is "use all 504 M parameters"; the plan's headline
secondary claim ("100 % used") is currently unsupported at the 0.42 % level, and the plan itself
says the gate-opening costs +0.224 nat if forced. An honest claim is available and cheap.
**Required fix (three parts):**
1. Per-slab audit in `plan_verify.py`: per-head slabs for q/k (64 rows) and v/g (128 rows),
   per-value-column slabs (128 cols) for out_proj, per-row blocks for ffn.0/ffn.2, 1-D gates whole;
   `torch.isfinite(grad).all()`; run at **step 5 and step 2,000** with 2+ fresh batches.
2. A written expected-zero manifest: at step 5 the only allowed zero-grad slab is the 2.1 M
   write-side rows 768:1024 of `out_proj`/`ffn.2` in layers 18/19 (pending gate chain); everything
   else must be non-zero.
3. Honest liveness line in §2.5/§3.4/§8: *"504,179,896 non-zero after step 3; 502.1 M gradient-
   covered by step 5; 2.1 M (0.42 %) are gated write-side rows that wake only after
   `norm*_new[0:256]`/`final_norm.gamma_new` open; status re-measured at step 2,000."* If still
   zero-grad at 2,000 steps: report the 0.42 % as gated capacity and either schedule a gate-opening
   (measured +0.224 nat → needs its own recovery allowance) or drop the "all parameters used" claim.
   Do not count a zero-grad slab as used (E07's whole lesson).

### B3 — The `--save-woken` preflight escape is a 5-step memorisation trap; if used it must be re-specified
**Claim / mechanism:** `plan_verify.py::cmd_audit --save-woken DIR` saves the model after 5 AdamW
steps at the default `--lr 1e-4`, on **one fixed batch**. Its own log shows the batch loss collapsing
3.86 → 0.06 (memorised); the saved "woken" checkpoint is therefore a 5-step fit to one 128-token
window, not a neutral wake-up. `plan_verify.py:135` even documents its purpose as "used to pass the
trainer preflight". PLAN_v1's runbook does not use it today, so it is a latent trap that a v2
"fix" for B1 could step into.
**Why it changes the plan:** if v2 resolves B1 this way, run 1 starts from weights that have already
been moved away from the verified function on a single batch, invalidating G0.3/G0.6's baseline and
the step-0 neutrality claim.
**Required fix:** either do not use `--save-woken` (keep the pure surgery + manifest preflight, B1a),
or specify exactly: `--lr ≤ 1e-6`, ≥ 16 distinct batches cycled over the 5 steps, and a gate that the
woken checkpoint's criterion loss differs from the pure surgery by ≤ 1e-3 while its non-zero ratio is
≥ 99 %. State which checkpoint is the reference for G0.3.

### B4 — The revival transient is real and measured; the plan gates it only after 0.92 B tokens (≈¥32)
**Claim in PLAN_v1:** R1 heal is 14,000 steps / 0.9175 B / ≈¥32.15 before the first gate (G1); §9 R3
lists "revival hurts" at P = 0.25 with G1 as the trigger.
**Evidence:** Lead's 400-step A/B (0.82 M tokens, seq 2048, lr 5e-5, one CFE shard, fixed 8-window
val): control 3.8191 → 3.7506 (**−0.0685**), revived 3.8191 → 3.8336 (**+0.0145**); Δ_ctx drops
0.235 → 0.166 on the revived arm; new read-side columns are already growing (L0 q[:,768:] → 7.5e-4).
So after ~0.8 M tokens the revived arm is ~0.08 nat *behind* control. That does not prove the 0.9 B
heal fails, but the first decision point is 1,100× later than the evidence and costs ¥32.
**Why it changes the plan:** a cheap early A/B is the only way to choose between "revive + heal",
"write-side-only warm-up", "lower read-side LR", and "fallback to unrevived" without risking the
heal budget. This is the C6 requirement that gates be measurable *before* money is spent at scale.
**Required fix:** add a **G0.9 A/B gate before the heal budget**: two short runs from the same
data/LR seed — (i) `revived_g1`, (ii) unrevived `v21_export` (or write-side-only variant) — each
~2,000 steps (0.13 B ≈ 0.36 h ≈ ¥5 per arm, two arms ≈ ¥10, inside the ¥15.1 contingency, and
budget lines must be added). Pass condition, e.g.: revived arm's criterion after 2,000 steps
≤ control + 0.10 nat, and its step-loss slope over the last 500 steps ≥ control's − 0.01 nat/step;
else switch to the write-side-only warm-up (hold read-side columns at 0 and `final_norm.gamma_new`
at 0 for the first N steps = the plan's own §9 fallback) before spending the heal budget.

### B5 — Δ_ctx is measured with a position confound, and the "2k-capable" definition is already satisfied by the baseline
**Evidence (a), position confound:** `plan_verify.py::cmd_ctxprobe` line 257 evaluates the tail as
`m(input_ids=x[i:i+1, 1792:], labels=y[i:i+1, 1792:])` — a fresh 256-token sequence at **position 0**.
RetNet's θ-shift is absolute-position dependent, so the "without context" arm is evaluated at
positions 0…255, not 1792…2047; the measured Δ_ctx mixes lost context with positional shift. My
counterfactual keeps the absolute offset (prefix run with `offset=CUT-P`, tail run with
`offset=1792`, state reset) and gives **Δ_ctx = +0.143** on the same kind of sample where the plan's
position-shifted probe gives +0.204…+0.239 — consistent in sign, different in magnitude; and the
split is exact (`suffix-with-state` vs full-window tail: 2.4e−7).
**Evidence (b), baseline already passes:** §4.4 defines "2k-capable iff `Δ_ctx ≥ +0.20`;
`Δ_ctx ≥ Δ_ctx₀ − 0.02`; last-256 loss −0.50; last bucket ≤ first + 0.05; no NaN". The unmodified
`v21_export` has Δ_ctx = +0.204 (plan's own number) and its by-position buckets
[4.085, 4.055, 4.193, 4.073, 4.166, 3.849, 4.023, 3.942] give last − first = **−0.143**. So four of
the five conditions are met at t = 0; only the absolute quality term is not. The definition cannot
distinguish "context restored" from "baseline".
**Why it changes the plan:** mission item 2 is a context claim; as specified it would be certified by
not regressing.
**Required fix:** (1) P1 `--ctx-ablation` must use the state-reset counterfactual with preserved
absolute offsets, and must print a validation row (`suffix-with-state == full-window tail` within
1e−5); (2) add a *marginal* context target that baseline does not satisfy, e.g.
`Δ_ctx(512→1792) = L(tail|P=512) − L(tail|P=1792) ≥ baseline + 0.05`, with the baseline measured in
P0 on the same windows (my `scripts/repair/verify_b_ctxsweep.py` is a ready implementation); (3) make
the "2k-capable" statement explicitly a *no-regression + absolute-quality* claim, not a capability
claim, and say so in §2.

### B6 — The P0 baseline command reads the wrong number (6 files, 3.5773) and G0.6 would stop the run
**Claim in PLAN_v1:** §12 step 3 `python scripts/eval_holdout.py --model ... --tag p0_base
--seq-len 2048 --chunk-size 128 --batch 4  # must print 3.5023 +-0.02`; G0.6 fails → "escalate".
**Evidence:** `eval_holdout.py` globs `data_cache/pretrain_v2/*val*.npy` (6 files, **includes
skypile**). The Lead's own run with the default glob printed **3.5773 over 5,459,968 tokens**; the
5-shard criterion 3.5023 over 4,454,400 tokens requires excluding skypile. The runbook command
passes no `--val-glob` and no `--files`; P1(c) *adds* `--files` but the runbook never uses it, and
P1 does not change the default. The same applies to G1/G2/G3 (step 5) and Step 7.
**Why it changes the plan:** every gate threshold in §2/§8 is defined on the 5-file criterion; with
the default glob the P0 gate cannot pass and the G1–G3 numbers are not comparable to 2.8471/3.5023.
**Required fix:** make the criterion the *default* of P1 (exclude `skypile`), or pass an explicit
`--val-glob data_cache/val_pack/*.npy` / `--files` in every runbook command; state in §2.2 that the
criterion is 4,454,400 tokens / 5 files and that all-6 is only a diagnostic.

### B7 — The GLA annex is not GLA, and its kernel spec is wrong in two places; fix or drop it
**Claim in PLAN_v1 §10:** "**Full GLA** = per-key-channel log decay `g_t ∈ R^{d_k}`
(**input-independent variant**)"; "the defensible variant is **grouped GLA**: … one learned
log-decay per group. Params: 22 heads × 8 groups × 20 layers = **3,520**"; inter-chunk "scan formula
unchanged otherwise".
**Evidence / why wrong:**
1. A `g` that does not depend on `t` is a *static learned multi-scale decay*, not GLA. The mission's
   optional goal is "full GLA (per-channel diagonal gating) or a defensible variant"; a static
   per-group decay is a defensible *variant of RetNet's γ*, but it delivers no data-dependent
   gating, and §10's own numbering conflates the two. State the design correctly and say what it
   buys (nothing that γ-per-head-family does not already buy).
2. **Recurrent path**: §10 keeps `msr.gamma` "used by … the recurrent path until the kernel covers
   it" — that means training/eval use per-group decay while `generate`/prefill use scalar γ, i.e. the
   exported model decodes a different function than it evaluates. `_recurrent_retention`,
   `_parallel_final_state` and `_decay_mask` all use the scalar γ. A pilot that changes the kernel
   must change all three paths (or be training-only and say so).
3. **Inter-chunk scan**: the fast path's closed-form `S_all = T[None] @ U_flat` requires one scalar
   chunk decay per head; with per-key-channel decay it becomes a per-channel weighted sum
   (`S[i,k,:] = Σ_j (Π decays_k) U[j,k,:]`), i.e. an `einsum('hijk,bhjkv->bhikv')` or a sequential
   scan — not "unchanged". The intra-chunk secondary-chunking description (log-space, fp32) is
   correct and matches the paper (§4.3) but must be stated as the *only* stable way.
4. A 0.20 B-token pilot on a converged 0.5 B model cannot demonstrate a ±0.02 nat quality benefit
   (the paper's evidence is 7 B-token from-scratch: RetNet 16.55 → GLA 14.77 training ppl). The
   pilot's go-conditions are non-regression tests; keep that honest.
**Required fix:** either (A) drop §10 to "not attempted in this plan" (the mission allows it — it is
strictly optional) and keep the ¥8 in contingency, or (B) fix the four points: rename to "grouped
static multi-scale decay", specify all three retention paths, write the per-channel inter-chunk
formula, and keep the go/no-go as a non-regression gate with the measured tok/s condition.

### B8 — Internal inconsistencies that change execution or the success claim
1. **`model_dir` contradiction:** §6.4's `tasks/repair_v21_r1.json` says
   `"model_dir":"checkpoints/repair_v21/revived"`, but §12 step 3 builds and step 4 must launch
   `checkpoints/repair_v21/revived_g1` (γ1 applied; +0.02 nat). Launching `revived` silently drops
   the whole context curriculum step 1.
2. **T1 threshold contradicts its own wording:** §2.2 "T1 primary (full success) ≤2.85 — beat the
   pre-forgetting best 2.8471". 2.85 > 2.8471; to beat 2.8471 the threshold must be ≤2.84 (or say
   "match"). The headline claim must be exactly as strict as the number.
3. **Interval vs scenario:** §2.4 gives 80 % interval [2.60, 3.02] but its own pessimistic scenario
   is 3.07 (outside the interval); print the three scenarios as scenarios and derive the interval
   from a stated distribution, or widen to include 3.07.
4. **Budget line item:** §7 "data staging on no-GPU instance (2 h @ ¥0.1/h)" has ¥0.50 in the ¥
   column but "(0.2 ¥)" in the note; with 0.20 every sum checks (217.22 + 5.59 + 4.89 + 2.79 + 0.20
   + 4.19 = 234.88, contingency 15.12 ✓); with 0.50 it is 235.18 / 14.82. Fix the entry.
5. **γ1 mechanics:** §4.2 says "extend the top-4 live heads per layer to 0.98"; the implementation
   (`plan_surgery.py --gamma-top top4:0.98`) *sets* them to exactly 0.98. 33 of the 248 live heads
   are already above 0.98 (e.g. layer 10's top three are 0.9984/0.9983/0.9982), so the operation
   *shortens* them to half-life 34 tokens. Use `g[idx] = max(g[idx], 0.98)` (a pure extension) and
   re-measure the +0.020 cost and Δ_ctx; the plan's own rationale ("extend") requires it.
6. **`design_gamma` fp32:** `1-2^(-5-h)` for h ≥ 19 rounds to exactly 1.0 in float32 (the plan's
   §3.2 states h=21→0.99999952, a float64 value); the saved checkpoint therefore has 60 heads with
   γ = 1.0 (no decay). P2's clamp fixes it at the first step, but the surgery should save
   `min(γ, 1-1e-6)` so the identity test and the uploaded checkpoint are already valid.
7. **eos audit wording:** §5.5 says "count token id 1" but eos is id **2** (0=pad/1=bos/2=eos, per
   `retnet_hf/data.py::_FlatStage._check_boundaries` and `plan_build_data.py`'s own comment). The
   implemented audit correctly counts id 2 (I measured eos = 0.073 % on a CFE shard) — fix the text.

### B9 — No pre-money gate on the two things the ¥250 assumption depends on
§7 assumes 110,755.84 tok/s measured on the **v21 config** (no fused CE, `eval_steps=1200`,
`eval_batch_mult=4`, `save_total_limit=4`). R1 changes to fused CE + `eval_steps/save_steps=2000`
+ `eval_batch_mult=2` + `save_total_limit=10`. G0.7 checks ≥1.60 it/s over 100 steps — good — but
the plan does not state the fallback arithmetic explicitly enough to protect the budget (its
"drop D, cut C to 16,000" branch is only one line), and it does not verify disk capacity for
10 checkpoints × ~2.2 GB per run + data + inductor cache (autoDL disk size unverified; G0.2 only
checks the data dirs). Also `RETNET_FUSED_CE=1` is unproven at this batch/seq on the paid instance.
**Required fix:** add to P0 (cheap): (i) the exact re-plan table for 1.45/1.50/1.60 it/s showing
token totals and ¥; (ii) `df -h` ≥ 80 GB free check; (iii) a 100-step run with the *exact* final
config (fused CE on) and the same compile mode, not a generic smoke.

---

## 2. Numeric cross-check of PLAN_v1 (re-derived; everything that checked out is listed in §4)

| plan claim | my re-derivation | verdict |
|---|---|---|
| 5.6361 B training tokens = 86,000 × 65,536 | 5,636,096,000 ✓ | ✓ |
| Chinese passes 2.61 / cumulative 3.61 | (0.9175+2.8836)×0.540571 + 1.4418×0.831608 = 3.2533 B / 1.2472 B = 2.6085; +1 v21 pass = 3.61 ✓ | ✓ |
| EN/math passes 1.88 / cumulative 2.79 | 3.8011×0.459429 + 1.4418×0.168392 = 1.9893 B / 1.0600 B = 1.877 ✓ | ✓ |
| anneal mix 1,499,835,100 tok @ 83.16 % zh | 25 zh shards + 2 fineweb + 2 cosmo + 1 math = 1,247,202,821 + 101,300,246 + 100,741,650 + 50,590,383 = 1,499,835,100 ✓ | ✓ |
| val_pack 2,175 rows = 4,454,400 tok | 928+395+526+146+180 = 2,175; ×2048 = 4,454,400 ✓ (plan_build_data.py reproduces `eval_holdout`'s row arithmetic exactly) | ✓ |
| eos audit range [0.03 %,0.15 %] | measured id=2 rate 0.0730 % on CFE shards (2 M tokens); id=1 (bos) also 0.0731 % | ✓ |
| cost ¥38.5407/1B incl 10 % | 13.97/3600×1e9/110755.84 = 35.0370; ×1.1 = 38.5407 ✓ | ✓ |
| stage GPU-h 2.301/7.232/3.616/0.986 | steps × 0.591716 s / 3600 ✓ | ✓ |
| ¥ per stage 32.15/101.03/50.51/13.78; subtotal 197.47; ×1.1 = 217.22 | ✓ ✓ ✓ | ✓ |
| committed 234.88 + contingency 15.12 = 250.00 | ✓ only if the staging line is ¥0.20 (see B8.4) | ✓ with B8.4 |
| surgery fill count 117,702,656 | 18×(640·768·2 + 1280·768·2 + 640·1536·3)… re-derived = 117,702,656 exactly; +embedding 12,800,000 + original 165,983,160 + 24,576 opened gates = 296,510,392 ≈ 296,510,377 (15 off, harmless) | ✓ |
| step-0 non-zero 58.81 % | 296,510,377/504,179,896 = 58.810 % ✓ | ✓ |
| per-domain T1 profile sums to 2.854 | 0.42666·3.14+0.18161·2.35+0.24184·2.85+0.06713·2.25+0.08276·2.98 = 2.8537 ✓ | ✓ |
| three-slope central 2.78 | 3.5023−0.9175·0.55=2.998; −4.3254·0.05=2.782 ✓ | ✓ (assumption) |
| Chinchilla reject-shrink arithmetic | with N in absolute params, D in absolute tokens (the only interpretation that gives ~2.87): revive 504 M @6.49 B = 1.69+0.447+0.736 = **2.873** (plan 2.872 ✓); shrink 166 M @21.7 B = 1.69+0.650+0.524 = **2.863** (plan 2.880 ✗, −0.017). The "tie" conclusion holds, but the fit is extrapolated to 131 tok/param for the shrunken model, far outside Chinchilla's fit range — say so | ≈ |
| live-head median γ 0.6849 | my measurement 0.6926 over 248 live heads (method: live = first 12/16 heads); 0.6849 is within rounding/definition differences | ✓ |
| T1 ≤2.85 "beats 2.8471" | 2.85 > 2.8471 → not "beats" | ✗ (B8.2) |

---

## 3. C1–C12 audit

| C | status | evidence |
|---|---|---|
| C1 fact base | **PASS** | my X1–X7 and the plan's §1 match; the three BRIEF corrections (78/82, 16 heads in L18/19, residual width 768) are all in PLAN_v1 and are right. §1.2's "4,194,304 live weights read the β constant" re-derived exactly (q/k 2×1024×256 + v/g 2×2048×256 + ffn.0 2048×256, ×2 layers) ✓ |
| C2 surgery | **FAIL (B2, B3)** | recipe matches the verified spec and `plan_surgery.py` implements it correctly (I audited it line by line: LIVE table, RESID_OUT=768, ffn.0 rows at 1536/2048, β preserved, mid gates `open_from=h_in−768`, per-head γ only for revived heads). Identity ✓ 0.000 (planner, and independently at 2 chunks). But liveness proof is per-tensor, and the 2.1 M slab is unaccounted (B2); no assert that source embedding[768:] and read-side blocks are zero before overwriting (`plan_surgery.py` would destroy weights if pointed at a wrong checkpoint) — add the asserts |
| C3 context/γ | **FAIL (B5, B8.5/B8.6)** | curriculum direction is right and evidence-based; but Δ_ctx is position-confounded, baseline satisfies the "2k" definition, γ1 shortens 33 heads, design γ rounds to 1.0 |
| C4 data | **PASS** | inventory exact; mixes/hardlinks/val_pack/criterion arithmetic exact; eos audit correct (id 2, 0.073 %); no retokenisation; val disjoint; passes 2.61/1.88 inside the repeated-data band; fresh-data rejection is defensible (metric-defined on local sources) and kept optional with conditions |
| C5 budget | **PASS with B8.4** | every multiplication re-derived ✓; total 234.88 + 15.12 = 250 ✓; wall-clock 19 h stated; the only arithmetic slip is the ¥0.50/¥0.20 staging line |
| C6 gates | **FAIL (B1, B4, B6)** | gates are numeric and actionable, but P0/G0.5 cannot pass (B1), the transient A/B is missing before the heal spend (B4), and P0 reads the wrong baseline number (B6) |
| C7 training systems | **FAIL (B1, B2, B9)** | optimizer/decay/precision/compile/DDP/`fast_chunkwise` all correct; `plan_verify` sets the kernel env var at import ✓; but preflight blocks launch, liveness predicate is too weak, and the throughput/disk provenance is incomplete. Fused-CE/flat-stage wcodes: `_FlatStage` emits wcodes, so the fused path will engage — good, but it is unmeasured with this config |
| C8 evaluation | **FAIL (B6, B5)** | baseline path reproducible only with the 5-file glob; P1 must default to it; `--ctx-ablation` needs the offset fix and the split-validation row |
| C9 GLA | **FAIL (B7)** | annex is mislabelled, one path is inconsistent, the inter-chunk formula is wrong, pilot cannot show a quality benefit. Optional → fix or drop; not a reason to reject the main plan either way |
| C10 runbook | **FAIL (B1, B8.1)** | ordering is right (no-GPU staging → GPU P0 → smoke → run 1 → boundary gates → run 2 → chat → measurement), and the `--ctrl next-checkpoint` stop protocol is the right one; but the launch command uses the wrong model dir (§6.4 vs §12) and the preflight blocks. Also missing: external deadman/watchdog (v21 used `_guard.sh`; the plan has no guard if the training process hangs, only S5 inside the process), crash-resume command (`run_task --config ... --resume` + confirm `optimizer.pt` exists), and disk check |
| C11 risks | **PASS with additions** | R1–R13 are the right risks; add: preflight/launch failure (now B1), γ1-shortening side effect, GLA path mismatch, disk exhaustion, and the 2.1 M gated capacity |
| C12 consistency | **FAIL (B8)** | six concrete inconsistencies listed; the rest of the document is internally coherent (unusually so) |

---

## 4. What I confirmed is right (fair credit)

- **Surgery.** `plan_surgery.py` is a faithful implementation of the verified FPI recipe, including
  the two fixes that matter: β_new preserved and `out_proj`/`ffn.2` rows 768:1408 filled in every
  layer. My independent identity check on the planner's checkpoint: `max|Δlogits| = 0.000000` at
  seq 256 (2 chunks, cross-chunk path); the β-zeroed negative control fails at 7.43 (Lead 6.93 at
  seq 128). The fill-count arithmetic (117,702,656) is exact.
- **Data.** The mix construction, hardlink farm, val_pack window arithmetic, criterion token count,
  and passes are all arithmetically exact; the eos audit uses the correct id (2) and the measured
  rate (0.073 %) is inside the plan's own band. This part is ready to execute.
- **Budget.** Per-stage GPU-hours, ¥/1B, 10 % overhead, subtotal ×1.1 and the 86,000-step token
  count all re-derive exactly. The two-run structure (start R2 at R1's final LR, no per-stage warm
  restarts) is a good systems decision.
- **Two-run / headline discipline.** Headline = last pretrain checkpoint (not best-of-N), selection
  bias explicitly rejected — correct and unusual.
- **Rejected alternatives.** 1–10 are the right list; the keep-dead and design-γ-reset rejections
  match my measurements (+2.27…+2.70 nat for a global reset). The Chinchilla "shrink" arithmetic is
  ≈right in conclusion (tie) though not exactly reproducible (B8/§2).
- **Systems decisions.** `find_unused_parameters=False` (all params live → +30 % throughput),
  `adamw_bnb_8bit`, `--no_decay_1d`, `fast_chunkwise`, `max-autotune-no-cudagraphs`,
  `save_total_limit=10`, plan-callback LR re-application (which removes the "missing optimizer.pt
  ⇒ LR re-warm" trap) are all correct or well-justified.

---

## 5. Non-blocking conditions (must be in v2, but do not change budget/strategy)

1. **P1 must also carry the one-line kernel dtype fix** (`inner_mask.to(q.dtype)` in
   `_chunkwise_retention`) + a bf16 forward test; relying only on the env var leaves the reference
   path silently broken for every future chunkwise bf16 eval. (Verified: current code raises
   `expected m1 and m2 to have the same dtype`; patched code matches the fast path at 0.000e+00.)
2. **Export gate**: `verify_export` only checks the `_orig_mod.` prefix. Add a real
   `from_pretrained` round-trip: load the export, assert 365 keys / tied `lm_head.weight`, and
   compare logits vs the trainer's model on one fixed batch. The §12 step 7 one-liner
   `json.load(open(...,'rb').read(8))` is invalid Python and the `grep -c` pipeline does not count
   keys — replace both.
3. **Chat criterion is weaker than the starting point:** target ≤2.60 while `v21_export` is already
   at 2.4595. Set ≤2.46 (no regression) as T2 and ≤2.30 as stretch, with the 0.71-pass chat stage as
   the mechanism.
4. **Fused CE:** add it to the P0 config smoke (it is in §6.1 but not in `tasks/*.json`; if the Wcode
   path falls back to chunked CE the memory/throughput story changes). Also state that
   `RETNET_FUSED_CE` is unmeasured in the 1.69 it/s number.
5. **Deadman/watchdog:** the plan has S5 inside the training process only. Reuse the v21 external
   guard (budget hard-stop + "save and exit" control file) so a hung/compiling process cannot burn
   the contingency.
6. **`plan_surgery.py` robustness asserts:** assert source `embedding[768:]` and every read-side
   column block are exactly zero before filling, and assert final_norm γ/β are zero (the last is
   already there). This is what makes a wrong `--src` fail loudly.
7. **Sampling/mixing note:** the plan says mixing is global within a stage; for hardlinked dirs
   `_FlatStage` samples rows uniformly over the concatenated shard space — correct, but the *order*
   within a shard is a fixed flat stream (no shuffle within shard). For 1.6 passes over a
   concatenated corpus this is fine; state it so nobody expects true document shuffling.
8. **R2's `min_free_gb`/disk** and the 10-checkpoint retention should be checked in P0 (`df -h`),
   not only assumed.

---

## 6. What I verified with a command (this round)

- Re-ran my r1 probes against the plan's claims: `scripts/repair/verify_b_{audit,data,gamma,kernel,surgery,freegamma,ctxsweep}.py`.
- `plan_surgery.py` line-by-line audit vs §3.2 rules 1–9 (python read; arithmetic of the region fill
  counts re-derived by hand: 117,702,656 ✓).
- `plan_verify.py` audit: found `--save-woken` semantics (5 steps, lr 1e-4 default, one fixed
  batch, loss 3.86→0.06), `grad_zero`/`grad_nan` predicate limits, and the position-0 tail pass in
  `cmd_ctxprobe` (line 257).
- `plan_build_data.py`: val_pack arithmetic, mix file lists, eos id and rate (measured id=2 0.0730 %
  on 2 M CFE tokens; id=1 = 0.0731 %).
- Data: 46 non-skypile train shards, 1,499,835,100-token anneal mix, 2,175×2049 val_pack arithmetic.
- Budget: every line re-derived (table §2).
- γ1 mechanics: 33 of 248 live heads > 0.98 (layer 10 top-3 = 0.9984/0.9983/0.9982) → the
  `top4:0.98` operation shortens them.
- Lead's 400-step A/B numbers are used as given (I did not re-run a training A/B; the 3070 was
  occupied by other agents' jobs for most of this window).

**Could not verify (and will not PASS):** the C-end/chat criterion trajectory (needs the paid run);
the actual G0.7 throughput on the final config; the GLA tok/s penalty; disk capacity on the instance;
fresh-data bandwidth. The plan correctly routes these to P0/first-hour checks.

---

## 7. What r3 will check (v2 acceptance list)

1. B1: preflight replacement spelled out (function-level diff) OR woken checkpoint with B3's
   conditions; G0.5 and §12 expected output corrected to the real launch ratio.
2. B2: per-slab audit script spec + expected-zero manifest + honest liveness sentence.
3. B3: `--save-woken` either unused or re-specified (lr ≤ 1e-6, ≥16 batches, held-out Δ ≤ 1e-3).
4. B4: G0.9 A/B gate with budget lines and decision rule before the heal spend.
5. B5: P1 `--ctx-ablation` with preserved absolute offsets + split validation + a marginal-context
   target the baseline does not satisfy.
6. B6: criterion glob defaulted/parameterised in every runbook command.
7. B7: GLA annex corrected or explicitly dropped.
8. B8: model_dir, T1 threshold, interval, staging ¥, γ-top `max()`, fp32 γ=1 clamp, eos id.
9. B9: P0 disk + exact-config 100-step + re-plan table.
10. Non-blocking items 1–8: adopted or answered with a written reason.

If v2 resolves B1–B9 and answers the non-blocking list, my verdict will be **APPROVE** (the strategy
and arithmetic are sound; the remaining risk is the one the plan itself quantifies, P(≤2.85)≈0.55).
