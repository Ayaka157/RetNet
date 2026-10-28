# GLA REVIEW B — round 1 (independent audit of the prototype and the cost question)

Reviewer B, 2026-10-25 09:0x–10:3x Asia/Shanghai. Inputs: `GLA_CHARTER.md`,
`GLA_LEAD_COST_NOTES.md`, the delivered prototype (`scripts/repair/gla_kernel.py`,
`scripts/repair/gla_bench.py`), `PLAN.md`/`CONSENSUS.md` (repair), the retnet_hf code, and my own
measurements. I did not read `REVIEW_A_*` or the planner's `GLA_PLAN_v1.md` before writing §1–§4; the
plan audit is §5 (added when the plan appeared).

**VERDICT: REJECT (round 1).**
The prototype proves the *math* is right — I verified the kernel against a naive O(L²) reference
(7.2e-7 fp32), verified state carry (0.0), reproduced the conversion identity (4.2e-7 tiny / 1.53e-5
real, fp32) and the constant-gate equivalence (relative 3e-7) — and I measured the missing number:
fp32-gate GLA-S on all 20 layers costs **+14.7 %** end-to-end on the 3070 (uncompiled upper bound;
last-8 +6.1 %, last-4 +3.2 %), which makes a post-repair pilot affordable. The planner fixed
registration and the fp32 gate path in code while this review ran (§0b) — credit for that — but
`GLA_PLAN_v1` still cannot be approved or executed: the grouped kernel **does not run** (G>1
`RuntimeError`, so the Lead's G=8 conditional branch has no evaluable kernel), the bf16
mixed-precision identity is 1.17e-2 absolute and unquantified (B8), its per-group LR/freeze scheme is
overwritten by `plan.py` every step and its runbook references files that do not exist (B9), its
context gate is absolute rather than incremental to the repaired checkpoint (B10), it has not adopted
the Lead's S5/draw-cap/50 M-trend decisions and still advertises a 150 M default (B11/B13), its
insertion point was resolved by the Lead to post-D but the plan still says C-end-before-D (B12), and
the Lead's conditional G=8 branch and GLA-S label are missing (B14). A v2 that fixes B8–B14, applies
the Lead's decisions, and ships the missing artifacts (convert script, task configs,
modeling/train patches, tests) is executable within the ¥248 combined stop; my verdict then turns to
APPROVE WITH CONDITIONS.

---

## 0. What I measured / verified myself (all CPU unless noted)

| check | result | command |
|---|---|---|
| planner kernel vs naive O(L²), **input-dependent** gates, fp32 | **max\|Δ\| = 1.9e-6** | `verify_b_gla_dbg`-style run, see §7 |
| state carry across two calls vs one call | **1.9e-6** | same |
| constant-gate GLA vs `retention_fast.chunkwise_batched` | **max\|Δ\| = 6.1e-4 on scale 2006** (rel 3e-7) — the planner's own `equiv` test | `gla_bench.py equiv` |
| conversion identity, real 504 M checkpoint, 256 real tokens, fp32 CPU | **max\|Δlogits\| = 1.526e-05** ≤ 1e-4 ✓ | `gla_bench.py identity` |
| **measured step time** (3070, bf16, seq 2048, batch 1, fp32-gate path, SGD, fwd+bwd, 8-step median) | **baseline 312.6 ms (6,551 tok/s); GLA all-20 +14.7 % (358.6 ms); last-8 +6.1 %; last-4 +3.2 %**; mask/exp per layer G=1 0.376 ms, G=4 1.462 ms, G=8 2.878 ms | `verify_b_gla_time.py` (exclusive GPU window granted by the Lead; JSON in `logs/repair_v21_planner/gla_time_reviewerB.json`) |
| gate registration after `patch_gla(layers="all")` | **model params 504,179,896 → 504,179,896 (+0); 0 gate params visible; state_dict 366 keys, 0 gate keys** | `verify_b_gla_static.py` §1 |
| gate gradient at init (W1 random, W2=0) | W2 grad 18.5, bias grad 128, **W1 grad 0.0** (learns from step 1-2) — self-healing, fine | same §4 |
| bf16 log-decay/cumsum/mask error | cumsum last-position abs err **0.0169**; mask **relative error 3.06e-2 (3 %)** at C=128 | same §2 |
| parameter arithmetic (20 layers, d=1408, H=22) | G=1 r=8 **229,240 (0.0455 %)**; G=1 r=16 458,040; **G=8 r=8 256,960 (0.0510 %)**; G=8 r=16 510,400; per-channel r=8 478,720 (0.095 %); per-channel r=16 929,280; full d→d 39,677,440 (7.87 %) | same §3 |

The planner's kernel **math is correct** for G=1 — the `T`-matrix generalisation, the
`Ce_i − P_j` exponent direction (no `exp(+large)`), the value-decay placement and the new-state row
are all right, and my independent naive reference agrees to fp32 rounding. This is confirmed, not
assumed.

---

## 0b. Artifact update (09:08–09:11): what the planner fixed while this review was running

The planner updated `gla_kernel.py` (09:08:55) and `gla_bench.py` (09:09:11) and added
`gla_smoke.py` (09:11:44). I re-read and re-ran the current code; the following r1 findings are
**resolved in code** (still need tests/plan-text alignment, and one new defect appeared):

* **Registration fixed:** `patch_gla` now does `msr.add_module("gate", gate)`; measured on a tiny
  model: 1,060 gate params appear in `model.parameters()` and 6 `.gate.` keys in `state_dict`
  (analogous to 229,240 params / 60 keys on the real model). Plan §8 P8 item 2 is now backed by code.
* **fp32 gate path fixed:** `HeadGate` uses fp32 layers and `x.float()`; the kernel casts the gate to
  fp32 before cumsum/mask/T. My independent tests on the current kernel:
  **G=1 vs naive O(L²): 7.15e-7; state-carry: 0.0; fp32 conversion identity (tiny model): 4.17e-7**
  (real model: 1.526e-5, planner's JSON). The plan §3 "fp32 gates/cumsum/mask" is now true.
* **NEW defect (blocking for any grouped claim): the G>1 path raises `RuntimeError`** — for G=2 and
  G=4: `The size of tensor a (2) must match the size of tensor b (8) at non-singleton dimension 5`
  (`gla_kernel.py:151`, the G-indexed einsum / mask shape). So the newly added grouped kernel is not
  runnable, exactly as the plan's §10 note admits ("G=8 prototype path was erroring"). A G=8
  conditional branch cannot be evaluated until this is fixed and unit-tested against the naive
  reference.
* **Mixed-precision caveat — measured twice, passes:** conversion identity is exact in fp32 but not
  in the training dtype. Reviewer A (relayed): **+2.53e-4 nat** on 10 real windows. **My independent
  run (exclusive GPU, `verify_b_gla_bf16delta.py`, 2 CFE val windows, seq 2048): bf16 criterion loss
  3.526396 → 3.526713 = +3.17e-4 nat (|Δlogits| 0.219 absolute / 7.6e-3 relative) — passes a
  ≤0.005-nat gate.** The plan should adopt **GC0a (fp32 logits ≤1e-4) + GC0b (bf16 |Δloss| ≤0.005)**
  as two separate conversion gates and state both numbers; the fp32 identity cannot certify the bf16
  starting point, and the bf16 logit difference is real (0.2 absolute) while the loss cost is
  negligible.

Everything else in §1 (B1–B7) and §5 (B8–B14) of this review remains the v2 work list, with B8 now
meaning "bf16 identity quantification + G>1 fix/tests" rather than "fp32 is missing".

### 0c. The planner's exact-config smoke (`gla_time.json`, 09:18) is contaminated and must not be quoted

The planner's `gla_smoke.py` produced: baseline **0.390 s/step** (AdamW8bit, B=1, seq 2048) vs
GLA-S all **2.642 s/step (+577 %)** and last-4 0.970 s (+148 %). Those numbers are **not credible as
kernel costs** and must be re-run in an exclusive GPU window:
* two other 504 M jobs were running on the same 8 GB card during the smoke (`verify_a_gla_share.py`,
  then `gla_probe.py`/`verify_a_gla_identity.py`); two concurrent 504 M training jobs on 8 GB
  thrash the allocator and invalidate both timings — the smoke's own variance (min 1.77 s vs median
  2.64 s) shows it;
* even the smoke baseline (0.390 s) is 25 % above my exclusive-window baseline (0.3126 s), and the
  penalty is 39× my exclusive-window measurement (+14.7 % GLA-S all, SGD, fp32 gate path). A +577 %
  kernel is arithmetically inconsistent with the 15.5 % attention share (bounded by ~+10 % derived).
**Rule for the plan:** quote the exclusive-window measurement (mine: GLA-S all +14.7 %, last-8 +6.1 %,
last-4 +3.2 %, uncompiled eager upper bound) or re-run the exact-config smoke alone on the card; do
not quote `gla_time.json` as delivered.

---

## 1. Blocking findings

### B1 — The gate parameters are invisible to the optimizer, DDP and checkpointing
**Evidence (measured):** `patch_gla` sets `model.blocks[i].msr.forward = make_gla_forward(msr, gate)`
and keeps `gates = torch.nn.ModuleList([...])` **local**. After patching all 20 layers:
`sum(p.numel() for p in model.parameters())` is unchanged (504,179,896), no gate parameter appears in
`model.named_parameters()`, and `model.state_dict()` has no gate keys. The gate is reachable only
through the forward closure.
**Why it is blocking:**
* `torch.optim.*(model.parameters())` (and the plan's adaptation loop) **never steps the gates** —
  the planner's own `_train_step_time` does exactly this, so its GLA arms train a model whose gates
  are frozen at random W1 / zero W2 (i.e. it measures the *extra forward cost* only, which is fine for
  timing, but no runbook can reuse this wiring for adaptation).
* In DDP the gates are not in the gradient-allreduce set → ranks diverge or, here, stay frozen; the
  adaptation silently trains nothing but W1-decay-free random gates.
* `save_pretrained` drops the gates → the "export both models" deliverable (charter §4.8) would
  produce a GLA checkpoint **without its GLA parameters**, which then loads as a random-gated model.
**Required fix:** register the gate as a real submodule (`msr.gate = gate`, or a `ModuleList` assigned
to the model), verify `sum(model.parameters()) == 504,179,896 + 229,240`, add the gate params to the
optimizer as their own group with **wd = 0** (they are 2-D, so `--no_decay_1d` does not protect them;
weight decay would push W2/W1→0 and silently revert GLA to scalar γ), and add a round-trip test
(`save_pretrained` → `from_pretrained` → gate params bit-equal).

### B2 — The timing arm uses bf16 gates/log-decay/cumsum; the real run must use fp32 for the gate path
**Evidence (measured):** bf16 cumulative log-decay over a 128-token chunk has absolute error 0.0169
and the resulting decay mask has **3.06 % relative error** (fp32: 0). In `gla_bench.py time`,
`patch_gla(..., dtype=torch.bfloat16)` and `HeadGate` are bf16, and `gla_chunkwise` does
`cumsum/exp/T` in `g.gtype` (bf16). The `identity` arm is fp32 — so the delivered evidence mixes an
fp32 identity claim with a bf16 timing arm that no longer computes the same function.
**Why it is blocking:** the cheapest-variant cost would be measured on a numerically broken arm; and
a plan that trains with this wiring would start adaptation from a decay pattern 1-3 % different from
the verified function, breaking the "function-preserving conversion" guarantee that justifies the
whole approach.
**I re-measured the arm correctly** (fp32 gate/log-decay/cumsum/mask, only matmuls bf16; 3070,
batch 1, seq 2048, fwd+bwd, SGD, exclusive window): baseline **312.6 ms** (6,551 tok/s),
**GLA all-20 +14.7 %**, last-8 +6.1 %, last-4 +3.2 % (see §0/§4). These are the numbers a plan may
quote; the bf16 arm's numbers may not.
**Required fix:** gate projection, log-decay, cumsum, mask and `T` in **fp32**; only the
`q@k`, `(qk*mask)@v`, `k^T v` matmuls in bf16 (mask/T cast to bf16 at the matmul). `plan_eval`/identity
must use the same path. Cost side: fp32 mask doubles the mask memory
(`[B,H,nc,C,C]` fp32 = 46 MB/layer at batch 1, 736 MB/model → at batch 16 = 11.8 GB/model; a
sub-chunked mask avoids it) — this must be measured, not ignored.

### B3 — G=1 is a scalar variant, not the "relevant" GLA variant; the G=8 kernel cost is unmeasured
**Evidence:** `gla_kernel.py` docstring says it: variant = per-head **scalar** gate, G=1
(`z_t = W2(W1x_t)+b ∈ R^H`). The plan must cost G=8 grouped (or per-channel) to claim the user's
"GLA recovery". Parameter cost is trivial for all variants (G=8 r=8 = 0.051 %); the **kernel** is the
cost: for G=1 the intra-chunk mask is `[B,H,nc,C,C]` (one scalar per (t,s)); for G=8 it is
`[B,H,nc,C,C,8]` if materialised (8× the exps and 8× the fp32 memory) and a pure-PyTorch
per-channel mask needs either the G-fold mask or secondary sub-chunking — a different kernel, not a
parameter tweak. The delivered `gla_bench.py mask` microbenchmark only times cumsum+diff+exp for
G=1/4/8, not a full step.
**Required fix:** the plan must (a) label the implemented variant honestly
("input-dependent scalar per head, G=1 — a grouped-GLA family member, not full GLA"), and (b) measure
a **full step** for the chosen variant at G=8 (grouped) *and* G=1, or derive G=8 from measured
mask/exp scaling plus the extra matmul count and say it is derived.
**Measured evidence (my run):** mask/exp per layer = **0.376 ms (G=1) / 1.462 (G=4) / 2.878 (G=8)**,
i.e. G=8 masks cost 7.6× G=1; the G=1 full-step penalty is +14.7 % (all layers). A pure-PyTorch G=8
kernel therefore lands at ≈**+35–60 %** (8× masks and 8× inner matmul), and the Lead-relayed Reviewer-A
prototype measured ≈+1050 % for a naive implementation — unusable. A production Triton grouped kernel
has a hard lower bound of ≈+7 % step (the 8× inner matmul cannot be reused across groups) plus its
mask/exp work; **no measured production G=8 number exists, so a plan may not claim cheap G=8**.

### B4 — The budget/wall-clock ledger and the S5 stop of the approved repair plan are not updated
**Evidence:** the approved plan commits ¥236.14 with contingency ¥13.86, an **S5 hard stop at ¥240 /
17 h GPU**, and a ~19.4 h elapsed wall clock (`PLAN.md` §7 lines 624-633, §8.6 line 715). Two extra
constraints matter for the GLA phase:
1. **The S5 stop fires before the contingency is reachable.** S5 triggers at cumulative ¥240; the
   repair run's own overshoot arithmetic reserves up to ¥241.19 (`PLAN.md` line 723), so the money
   above the S5 line (¥250−240 = ¥10) exists only if the stop rule is raised. If the repair ends at
   its planned ¥236.14 the remaining headroom is ¥13.86; if S5 fires it is ≈¥8.8. **The GLA plan must
   state the revised ledger and obtain a written S5 amendment** (e.g. "S5 = ¥250.0 for the combined
   run, with the GLA phase capped at ¥13.86 and the repair's own S5 retained as a *pre-GLA* trigger"),
   otherwise the adaptation is killed by the repair's own stop rule after ≈¥3.9 of spend.
2. **The hidden costs are not in the token table.** A separate session costs staging+compile ≈¥2–3;
   a new compile in the same session ≈¥1.9 (8 min); each `--ctx-ablation` probe ≈¥0.4 (2.5× a plain
   eval); a stop/restart ladder costs one compile per resume. Only the token line is in the Lead's
   table.
**Arithmetic (this is the cost search the charter asks for; token line = tokens × 38.5407/1B × 1.1):**
| adaptation tokens | tokens × ¥38.5407/1B × 1.1 | + compile ¥1.9 | + 4 Δ_marginal probes ¥1.6 | + ¥2 safety | total | fits ¥13.86? | fits after an S5-fired repair (≈¥8.8)? |
|---:|---:|---:|---:|---:|---:|---|---|
| 50 M | 2.12 | 1.9 | 1.6 | 2.0 | **7.6** | yes, ¥6.3 spare | yes, ¥1.2 spare |
| 100 M | 4.24 | 1.9 | 1.6 | 2.0 | **9.7** | yes, ¥4.2 spare | **no** |
| 150 M | 6.36 | 1.9 | 1.6 | 2.0 | **11.9** | yes, ¥2.0 spare | no |
| 200 M | 8.48 | 1.9 | 1.6 | 2.0 | **14.0** | **no — exceeds ¥13.86** | no |
So the **credible ladder tops out at ≈150 M tokens (and only ≈50–100 M if the repair overruns), not
200 M**, once the non-token costs are counted. The Lead's note's "200 M leaves ¥1.7–2.5 at +35 %"
uses only tokens+2 evals and omits compile/probe/safety.
**Required fix:** the plan must (i) state the revised ledger (repair ¥236.14 + GLA ≤ ¥13.86 = ≤¥250.00)
and **raise S5 to ¥250 / extend the wall-clock rule**, or explicitly decide the adaptation runs in a
new session with its own ledger; (ii) include compile/probe/safety in the arithmetic; (iii) fit the
20 h window (19.4 h + adaptation 150 M ≈ 0.4 h + 0.15 h probes + 0.13 h compile ≈ 20.1 h — over the
window unless the repair is trimmed or the window is extended).

### B5 — No decode/prefill coverage and no exported-checkpoint loading path
**Evidence:** `make_gla_forward` routes **only `mode=="chunkwise"`** to the GLA kernel; every other
mode falls back to `orig_forward` (scalar γ). `generate()` uses `parallel` prefill + `recurrent`
decode, so a GLA-trained model would **generate with the old scalar decay** while training/evaluating
with input-dependent gates — a silent train/decode mismatch. Separately, `retnet_hf/modeling_retnet.py`
has no gate module, no config flag and no `from_pretrained` construction path for gates: even with
registered parameters, the GLA checkpoint cannot be rebuilt by the repo's model class.
**Why it is blocking:** the charter's C3 explicitly asks for "recurrent/parallel paths covered or a
declared training-only scope and a decode fallback", and §4.8 requires exporting both models. A
checkpoint that cannot be loaded by `from_pretrained` is not a deliverable. Also the export's key
count changes: 365 + 3 gate keys/layer × 20 = **425 keys** for G=1 r=8 (gate keys: `w1.weight`,
`w2.weight`, `w2.bias`), so the repair plan's "365 clean keys" `verify_export` check must gain a
GLA-aware expected count and a round-trip test.
**Required fix:** choose and write:
(a) **training/eval-only scope** — the GLA model is an experiment/artifact, never served; the
non-GLA repaired checkpoint remains the only headline; the export is a raw safetensors dir with a
documented loader patch, and the plan says so explicitly; or
(b) **full coverage** — implement `_parallel_retention_gla` (prefill; gate on the full sequence),
`_parallel_final_state_gla`, `_recurrent_retention_gla` (per-token gate + per-head scalar state
decay, ~40 lines), a `RetNetHFConfig.use_input_gate` flag, gate construction in `MultiScaleRetention`,
and `from_pretrained` round-trip test. Cost: ~150–250 lines + tests; the plan must budget the
engineering time and include it in the runbook.

### B6 — The early-stopping ladder is under-specified: "evaluated, not just checkpointed"
**Evidence:** the charter requires the ladder points to be *actually evaluated*; the prototype has no
training loop or ladder. A stop/restart ladder (stop at 50 M → probe → resume) costs ≈¥1.9 compile per
restart, which alone would consume the contingency at 3-4 stops.
**Required fix (cheapest correct design):** one continuous adaptation run of N_max ≈150 M with
`eval_steps`/`save_steps` aligned to the ladder (50/100/150 M = 763/1,526/2,289 steps at 65,536
tok/step; step times scale with the measured kernel penalty). The in-run `eval_loss` on `val_pack`
**is** the 4,454,400-token criterion, so the ladder criterion is read from the log at each point with
no restart. After the run, evaluate `Δ_marginal` with `plan_eval.py --ctx-ablation` on the ladder
checkpoints (4 × ≈100 s ≈ ¥1.6 total) and adopt the **earliest** checkpoint that passes the gates;
if none passes, revert to the non-GLA export (failed pilot ≈¥7–10). No mid-run stops.

### B7 — Gate optimisation details are missing and one of them silently reverts GLA
**Evidence:** gates are 2-D `w1/w2` → they get `weight_decay=0.1` under the plan's AdamW unless
excluded; `--no_decay_1d` only removes 1-D params, so W2 and W1 decay toward 0 every step → the gate
converges back to its scalar init (GLA disappears), and the measured Δ_marginal gain would be
partly the repair's, not GLA's. Also no gate LR is specified: with the core frozen the gates need a
much higher LR than the unfrozen phase (1e-4 vs 5e-6 per the Lead's notes), and the current
`train.py` has **no per-parameter-group LR mechanism** — a patch is required (and the plan must say
so, test it, and state that the optimizer's `no_decay_1d` logic must not be relied on for gates).
**Required fix:** explicit two param groups (gates: wd=0, lr_gate; core: the plan's `--no_decay_1d`
rules), freeze/unfreeze callback with a step boundary, and a test that (a) gate weights are neither
decayed nor frozen after the unfreeze step, (b) `w2` is non-zero after N steps (the gate actually
learned something), (c) a frozen-core phase leaves the core bit-identical.

**Freeze/unfreeze under DDP — do not toggle `requires_grad` mid-run.** With 2 ranks, the DDP reducer
is built from the trainable parameter set at engine construction. Setting `requires_grad=False` for
the core before DDP (gates-only phase) is safe, but flipping it back to `True` after DDP was built
leaves those params **outside the reducer**: their gradients are never all-reduced and the two ranks
silently diverge. The robust design is to keep `requires_grad=True` for everything (so DDP buckets
are complete) and implement "frozen" as **core-group `lr=0` and `weight_decay=0`** in its own
optimizer group, restored at the unfreeze step. The plan must specify this (and test it on 2 ranks,
which cannot be done on the 3070 — state that as a paid-instance smoke).

---

## 2. Non-blocking findings / recommendations

### 2.0 Gate parameterisation: the charter mixes two inconsistent forms (fix the text, keep the code's form)

The charter (§2) writes `g_t = log σ(W_g x_t + b_g)` **and** `b_g = log γ_h` — those are mutually
inconsistent: if `g = log σ(z)` then at init `g = log γ` requires `σ(b) = γ`, i.e.
`b = logit(γ) = log(γ/(1−γ))`, not `log γ`. The prototype uses a different, equally valid form:
`g_t = min(W x_t + b, 0)`, `decay = exp(g)`, `b = log γ` — its own formula and init are consistent.

Both are function-preserving at init (identity passes for either), but they differ in gradient
scaling, which matters exactly for the heads that carry long memory:
* **σ form**: `∂decay/∂z = γ(1−γ)` → at γ = 0.9989 this is 1.1e-3 (≈900× smaller than the log form)
  → the long heads learn orders of magnitude slower; the long-context goal is the one that needs
  them to learn.
* **log-space + clamp form** (the code): `∂decay/∂z = decay = γ ≈ 1` for long heads → healthy
  gradient, at the cost of a hard clamp at `z=0` (zero gradient once saturated, headroom to lengthen
  a γ≈1 head is tiny).
**Recommendation:** keep the code's log-space form, make the charter/plan text say
`g_t = min(W_g x_t + b_g, 0)`, `b_g = log γ_h`, and state the init derivation
(`exp(log γ) = γ` exactly); if the plan instead adopts the paper's σ form it must use `b = logit(γ)`
and budget for the gradient attenuation on long-γ heads. One form in code and text, with the init
constant derived in the conversion test.

1. **Conversion identity must be re-measured for the actual chosen variant on the actual C-end
   checkpoint** (fp32, real tokens, ≤1e-4) and for G=8 (bias per group = log γ_h).
2. **Gradient-flow start**: with W2=0/W1 random, W1's gradient is exactly 0 at step 0 (measured); it
   wakes when W2 becomes non-zero (1–2 steps). That is fine but must be stated, and the plan should
   log gate-parameter delta norms at steps 1/10/100 as a "the gate is learning" health check.
3. **Clamp semantics**: `g = min(z, 0)` has zero gradient at the clamp; heads with γ≈1 (log γ≈−1e-5)
   have almost no headroom to lengthen, so GLA can only *shorten* them. The plan should not claim
   "GLA restores 2k context by extending decays"; the honest mechanism is selective forgetting plus
   the repaired long-γ heads.
4. **Kernel memory at batch 16**: G=1 fp32 mask `[16,22,16,128,128]` = 92 MB/layer → 1.8 GB model
   (saved for backward); G=8 naive = 8×. A sub-chunked mask (`ns=8, sc=16`) is ~8× smaller but needs
   the secondary-chunk block matmuls. The plan must state the memory plan for the 96 GB cards (it
   fits for G=1; G=8 needs sub-chunking to stay comfortable).
5. **Layer subset**: partial-depth GLA is a *variant*, not full GLA; if the plan uses last-4/last-8
   layers it must label it so, and the measured penalty should be reported per coverage.
6. **The `use_gla=true` config flag is a misnomer** (it only makes scalar γ learnable); the new
   feature needs its own flag and the plan must not claim the existing flag does GLA.

---

## 3. Cost arithmetic I re-derived (see B4 table)

* token cost: `tokens × 38.5407e-9 ¥` (includes the 10 % steady-state overhead) — Lead's table is
  `tokens × 42.3948e-9`, i.e. it already bakes in a **+10 % kernel penalty**; state that assumption.
* evals: one full criterion pass = 4,454,400 tok / 110,756 tok/s ≈ 40 s ≈ ¥0.16 compute; a
  `--ctx-ablation` probe is ≈2.5× → ≈¥0.4 per probe point; in-training evals are inside the 10 %.
* compile: one new graph ≈8 min ≈ ¥1.86; a stop/restart ladder = one compile per resume.
* S5/ledger: repair committed ¥236.14; GLA must come from ¥13.86 and requires the S5 rule to be
  revised (B4).
* wall clock: repair ≈19.4 h + 150 M adaptation ≈0.4 h + compile/probes ≈0.3 h ≈ 20.1 h.

### 3.1 The kernel penalty is **not** the binding constraint for a post-repair pilot (corrects the old NO-GO rationale)

The v1 plan rejected full GLA partly because a +15–35 % step-time penalty applied to 85,000 steps
(¥214.69 × 0.15–0.35 = ¥32–75, far beyond the contingency). That arithmetic **does not apply** to the
lowest-cost insertion point: a post-repair adaptation of 50–150 M tokens is 0.9–2.7 % of the full
run, so even a +35 % kernel penalty costs only:

| adaptation tokens | ¥ tokens (×1.1) | +35 % kernel | +20 % | +10 % |
|---:|---:|---:|---:|---:|
| 50 M | 2.12 | +0.74 | +0.42 | +0.21 |
| 100 M | 4.24 | +1.48 | +0.85 | +0.42 |
| 150 M | 6.36 | +2.23 | +1.27 | +0.64 |

So the kernel cost is a **¥0.2–2.2 decision**, not a ¥30–75 one: it should be measured (C4) but it
cannot by itself reject the cheapest credible design. The binding constraints are (i) the token
budget (≈¥8–12 of contingency after overheads), (ii) the hidden compile/probe/safety costs (B4), and
(iii) the *quality probability* (does a short adaptation raise Δ_marginal) — in that order.
Conversely, **in-run conversion** (GLA from step 0) is dominated: it pays the penalty on 5.57 B
tokens (¥32–75 at 15–35 %) and endangers the main loss recovery. The cost search thus points to
**post-repair adaptation** as the only option that can fit, independent of the kernel variant.

### 3.2 G=1 vs G=8 kernel cost (derived; must be measured)

* **G=1 (planner's prototype)**: the only extra work is the data-dependent mask
  `[B,H,nc,C,C]` (cumsum + diff + exp: at B=16, L=2048: 92 M elements/layer, 1.84 G exps/forward)
  plus a per-batch `T` matrix. Estimated +2–5 % step time; mask memory 92 MB/layer fp32 (1.8 GB
  model) if saved for backward — a sub-chunked recomputation lowers it.
* **G=8 grouped**: masks ×8 (736 M exps/layer forward → 14.7 G/forward) **and** the intra-chunk
  inner matmul ×8 (Σ_g (q_g k_gᵀ · mask_g) @ v; the G=1 inner matmul is ~1.4 % of forward FLOPs, so
  ×8 adds ~+11 % of forward ≈ +3–4 % step, and it cannot be reused across groups) → estimated
  **+15–30 % step**, plus 8× mask memory unless sub-chunked. This is close to the old 15–35 %
  assumption, but it is now applied to ≤150 M tokens (¥0.5–2.0), so it is affordable.
* Consequence for the plan: **choose the variant by expected Δ_marginal, not by kernel cost**, and
  label G=1 honestly. If the plan can only afford one measurement, measure G=8 (the relevant
  variant); G=1's cost is bounded by it.

### 3.3 Incremental-value condition (main-goal protection)

The repair plan already targets `Δ_marginal ≥ +0.05` CFE / `+0.08` wiki through its γ curriculum
and the long-γ revived heads. A GLA pilot must therefore be judged **against the repaired C-end
checkpoint**, not against the original v21: require
`Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` (or a stated equivalent) and
`criterion(GLA) ≤ criterion(C-end) + 0.02`; otherwise adopt nothing and keep the non-GLA headline.
Without this delta rule the pilot could "pass" the absolute Δ_marginal gate while adding nothing
over the repair.

### 3.4 The Lead's revised fit table checks out — with two caveats

The Lead's 09:15 amendment (combined S5 at ¥248, G=1 +3 % / G=8 +20 %) re-derives as:
`tokens × 38.5407e-9 × (1+p) + ~¥5.5` (compile ¥1.9 + probes ¥1.6 + safety ¥2):
G=8: 50 M → ¥7.3–7.8, 100 M → ¥9.6–10.1, 150 M → ¥11.9–12.5, 200 M → ¥14.3–15.0;
G=1: 50 M → ¥7.0–7.5, 100 M → ¥9.0–9.5, 150 M → ¥11.0–11.5, 200 M → ¥12.9–13.4.
Two caveats the plan must fix:
1. **"G=1 fits through 200 M" leaves only ¥0.46 of buffer** against ¥13.86 — that is not a safety
   margin; 150 M is the defensible G=1 maximum and 100 M the safe G=8 maximum.
2. **A failed pilot costs the full ladder, not ¥9**: if the G=8 ladder runs to 150 M without passing,
   it has spent ≈¥12.5, leaving ≈¥1.4 — below any reasonable safety margin. Either cap the G=8 ladder
   at 100 M (worst-case failure ≈¥10.1) or state the worst-case failed-pilot cost honestly and keep
   the ≥¥2 safety line.

---

## 4. C1–C10 checklist (round 1, prototype-level)| C | status | note |
|---|---|---|
| C1 definition | **FAIL (B3)** | G=1 scalar labelled "grouped diagonal gate"; plan must say "not full GLA" and cost G=8 |
| C2 parameter arithmetic | **PASS** | all variants re-derived and match Lead's notes; full d→d 7.87 % is the only expensive one |
| C3 kernel correctness | **PASS (math) / FAIL (scope)** | naive-reference 1.9e-6, state carry 1.9e-6, identity 1.5e-5, constant-gate equivalence rel 3e-7; decode/prefill + loading path missing (B5) |
| C4 measured step time | **PASS for G=1 (my run) / FAIL for G=8** | my fp32-gate measurement: baseline 312.6 ms, G=1 all-20 **+14.7 %**, last-8 +6.1 %, last-4 +3.2 % (3070, batch 1, seq 2048, fwd+bwd, SGD, uncompiled). G=8 has no production number (pure-PyTorch ≈+35–60 %, naive prototype ≈+1050 %); the plan may not claim cheap G=8 without a measured kernel |
| C5 training cost | **FAIL (B11, B13)** | token arithmetic fine; the Lead S5/draw-cap decision is not implemented (150 M default still advertised), fixed costs and penalty range are wrong; corrected rungs: 50 M ¥5.9–6.4, 100 M ¥8.9–9.9 (fits ¥11.86 cap), 150 M ¥11.1–12.4 (not under the cap) |
| C6 gates/rollback | **FAIL (B10)** | GC0–GC5 numeric and revert is exact; but GC3 is absolute vs C-end (can pass with zero GLA value) and the 50 M trend gate is missing |
| C7 main-goal protection | **FAIL (B10, B12)** | post-repair insertion is right; but absolute GC3 + the D/insertion conflict can either pass worthless GLA or damage the approved chat deliverable; the non-GLA export must be secured before any conversion |
| C8 runbook | **FAIL (B9)** | `gla_convert.py`, task configs, P8 modeling/train patches and tests are missing; `plan.py::_set_lr` overwrites every group LR each step (freeze impossible); resume/optimizer-group LRs unhandled |
| C9 risks | **PARTIAL** | plan §7 has 7 risks incl. quality/decode/kernel/budget; add: registration/export bug, plan.py LR overwrite, insertion/D conflict, 50 M trend stop |
| C10 consistency | **FAIL (B8, B11, B13, B14)** | fp32 claim vs bf16 code; 150 M default vs the plan's own cap rule; penalty 2–10 % assumed vs measured +14.7 % upper bound; "grouped GLA G=1" vs the GLA-S label; G=8 conditional branch missing |

---

## 5. Plan audit (`GLA_PLAN_v1.md`, on disk 09:11; Lead's S5 decision 09:1x)

`GLA_PLAN_v1` is a credible first draft: the variant is defined honestly (§1), the parameter table is
exact (matches my arithmetic to the digit), the conversion identity/equivalence are measured, the
early-stop ladder and GC gates are numeric, the rejection list is costed, and P(GC3)≈0.30 is honest.
It is **not yet executable or correctly capped**: seven blocking findings (B8–B14), plus the Lead's
S5 decision and my B1–B7 implementation items.

### 5.1 Status of my prototype findings in the plan

| finding | status | note |
|---|---|---|
| B1 registration (gates not in `model.parameters()`/`state_dict`) | **FIXED IN CODE (09:08)** | `patch_gla` now registers `msr.gate`; measured gate params/state_dict keys present (see §0b). Needs a runbook test (non-gamma tensors bit-identical after convert, gate keys in the export, `from_pretrained` round-trip). |
| B2 fp32 gate path | **FIXED IN CODE (09:08)** | kernel/gate now fp32; my independent G=1 tests pass (7.15e-7 vs naive, state carry 0, fp32 identity 4.17e-7). Remaining: **bf16 mixed-precision identity is 1.17e-2 absolute** → quantify the bf16 step-0 loss delta (§0b). |
| B3 G=1 label / G=8 cost | **PARTIAL** | §1 is honest ("not full per-channel GLA"); the newly added G>1 kernel is **broken** (RuntimeError at `gla_kernel.py:151` for G=2/4) → the Lead's G=8 conditional branch cannot be evaluated until fixed+tested; no production kernel timing exists. |
| B4 budget/ledger | **PARTIAL** | §5's S5 amendment arithmetic is right (cap = 248 − repair spend), but §0/§4 still advertise a 150 M cap that §5 itself says is not affordable at full repair spend; the cold-start line is wrong (B13) and my measured upper-bound penalty is not carried (B13). |
| B5 decode/prefill | **PARTIAL** | §3 declares all three paths via P8, else training-only label + non-GLA serving (acceptable); but `gla_recurrent` does not exist, the GC4 tolerance is undefined, and the cheapest default should be training-only (see §5.3). |
| B6 in-run evaluated rungs | **MOSTLY OK** | in-run eval every 750 steps = the criterion, ctx probe at the candidate rung (§4/§8); add the Lead's 50 M trend gate and the resume mechanics (B9). |
| B7 gate wd=0 / DDP lr=0 freeze | **TEXT ONLY** | §4/§8 say the right thing (optimizer group lr=0/wd=0, never `requires_grad`) but `retnet_hf/plan.py::_set_lr` (lines 427-441) overwrites **every** param group's LR with the plan's single LR every step — the freeze and the gate/core LR split cannot work without a patch (B9). |

### 5.2 Blocking findings on the plan

**B8 — The G>1 kernel does not run; tests are missing; the bf16 start point must be gated.** The
fp32 gate path is fixed in the current code (§0b), and the bf16 conversion loss delta is now measured
at +2.53e-4 nat (A, relayed) — negligible, so GC0b should adopt that gate (≤0.005). Remaining blockers:
(a) the newly added grouped path is **broken** (`gla_kernel.py:151`, `RuntimeError` for G=2/4) → the
G=8 conditional branch (B14) cannot be evaluated until it is fixed and unit-tested against the naive
reference; (b) none of the required tests exist (fp32+bf16 identity, equivalence, gate
registration/export round-trip, LR-group freeze, gate-bias drift).

**B9 — Per-group LR/freeze is incompatible with `plan.py`; runbook artifacts missing.** (a)
`plan.py::_set_lr` sets `for g in opt.param_groups: g["lr"] = plan.lr_at(step)` — every step it
overwrites the gates' 5e-4/2e-4 and the core's 0/5e-6/2e-6 with the single plan LR. The freeze
(core lr=0) therefore does not survive even one step. Required: patch `_set_lr` to apply a per-group
multiplier stored in the param group (e.g. `g["lr_mult"]`), define the groups in `train.py`
(gates: wd=0, lr_mult=1, base lr from the plan; core: wd per `--no_decay_1d`, lr_mult=1; **frozen
phase: core lr_mult=0 and wd=0**), and add a test: after N steps in the frozen phase the core weights
are bit-identical and the gates are not, and the gate LR equals the intended value (not the plan LR).
On resume, the optimizer state's saved per-group LRs must be re-normalised by the multipliers.
(b) The runbook references `scripts/repair/gla_convert.py`, `tasks/gla_l1.json`, `tasks/gla_l2.json`,
the P8 modeling/train patches and tests — **none exist**; §8 says "code snippets are in gla_bench.py/
gla_kernel.py", but those do not convert/register/export. The plan must ship (or give exact diffs
for) `gla_convert.py`, the two task configs, the modeling patch (gate submodule + config flags +
`from_pretrained` construction + all three forward paths), the train.py patch (param groups + freeze
callback), and the tests. Until then the runbook cannot run.

**B10 — GC3 is an absolute target; adoption can pass with zero incremental value.** The repaired
C-end checkpoint is produced by a plan whose own context target is `Δ_marginal ≥ +0.05 CFE / +0.08
wiki`; if the repair meets it, GC3 passes at 0 M of GLA adaptation. Required: gate on the **delta vs
the C-end**: `Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` (CFE; state a wiki equivalent) **and**
criterion(GLA) ≤ criterion(C-end) + 0.02 **and** the absolute target; otherwise revert and record the
pilot as failed. This is the main-goal-protection rule the charter asks for.

**B11 — The S5 decision is not implemented.** The Lead's rule is: combined stop **¥248.0**,
`gla_draw_cap = 248.0 − repair_spend_at_C_end`, at full repair (¥236.14) cap **¥11.86** → **default
rungs 1–2 (50/100 M)**; 150 M only if repair spend ≤¥234.7 and the 100 M trend is positive.
PLAN_v1 still recommends a 150 M cap in §0/§4 and says "all rungs fit". Required: adopt the Lead's
rule verbatim (cap formula, default two rungs, 150 M conditional), delete the "150 M default", and
make the runbook compute the cap from the billing console at C-end before choosing the rung.

**B12 — Insertion before D conflicts with the approved R2 and with the non-GLA chat deliverable.**
The approved repair plan runs R2 = C (22,000) + D (5,000) as **one continuous run** (PLAN.md §6.2)
and expects a non-GLA chat export; PLAN_v1 inserts the ladder at C-end and says "D can then run on the
chosen model ... no separate chat replay". Required: state exactly (a) whether D runs on the GLA model
or the non-GLA model, and **only once**; (b) what the non-GLA chat deliverable is if GLA is adopted;
(c) the exact D config/command and its resume/cold-start cost; (d) whether splitting the approved R2
needs the Lead's written approval (it does). The cheapest coherent option is **post-D insertion** (the
repair completes untouched; the GLA export is held-out-only and never chat-tuned; no D restart, no
split), or pre-D insertion with an explicit "D on GLA only if adopted, non-GLA chat export dropped"
statement approved by the Lead.

**B13 — Fixed costs and the kernel-penalty range.** §5 charges 3 cold starts at 0.07 h = ¥2.93. On
the Lead's corrected accounting the ladder runs on the same instance with a warm inductor cache: one
new GLA compile (≈8 min ≈¥1.86), conversion in-process (≈¥0.5), D resume/export only with warm cache
(≈¥0.3–0.6) → **fixed ≈¥1.5–2.5, not ¥2.93 + 3 starts**. Also the penalty range must be
**2–15 %** (A's derived +10.3 %; my measured fp32-gate eager upper bound +14.7 %), not 2–10 %
`[assumption]`. At the upper bound the rung costs are: 50 M ≈ **¥5.9–6.4**; 100 M ≈ **¥8.9–9.9**;
150 M ≈ **¥11.1–12.4** (before the Lead's cap) → rung 2 fits the ¥11.86 cap with ≈¥2–3 buffer, rung 3
does not (agrees with the Lead's decision). Required: recalculate the table with these numbers and add
the Lead's **50 M Δ_marginal trend gate**: run the ctx probe at 50 M; continue to 100 M only if the
CFE `Δ_marginal` is ≥ +0.02 and improving; otherwise stop and revert (saves ≈¥4–6). This makes the
expected cost the rung-1/2 cost, as the ladder intends.

**B14 — G=8 conditional branch and label.** The Lead's decision makes G=8 a *conditional* branch
(100 M, ≈¥10.5, only if a production grouped kernel measures ≤1.3× the scalar kernel per layer);
PLAN_v1 flatly rejects G=8 (§9) and calls V1 "grouped GLA with G=1" in §0. Required: add the
conditional branch with its trigger/measurement, and use **"GLA-S (input-dependent scalar per head,
G=1 of the grouped family; not full per-channel GLA)"** consistently in §0/§1/§5 and in the final
claim ("additional goal partially met unless the G=8 branch is taken and passes"). Note the current
G>1 kernel **crashes** (B8b), so the branch is not evaluable until fixed+tested.

**B15 — Gate bias at lr 5e-4 is a silent γ-reset; freeze it or budget it.** Independent of A's
finding (relayed by the Lead): the gate is `z = W2(W1x) + b`, `b = log γ`, and **W1's gradient is
exactly 0 at init** (measured: W1 grad 0.0, W2 grad 18.5, bias grad 128) — so the gates-only rung
trains almost entirely the **bias**, i.e. it re-learns the scalar decays. At lr 5e-4 over 763 steps
(50 M tokens) AdamW can move `b` by ≈0.38 in log space → decay ×e^0.38 ≈ 1.46 (capped at 1), which is
a **deliberate-silent version of the γ overwrite the repair plan explicitly rejected** (+2.3–2.7 nat
when done abruptly; here it is gradual but unmonitored and it may saturate many heads to γ=1).
Required: either **freeze the bias** (learn only the input-dependent deviations: `decay_t = γ_h ·
exp(Δ_t)`, which preserves the repair's γ curriculum by construction) or give it a separate low LR
(≤1e-4) with a **drift gate**: log `|b − b0|` and decay statistics (min/median/max, clamp fraction)
at every eval and stop/revert if `max|b−b0| > 0.1` or the median decay moves more than a stated
amount. Also lower the gate LR to 2e-4/1e-4 as A recommends and log gate-stat checkpoints (the plan's
GC1 currently only checks "gate stats finite / decay ∈[0.05,1]").

### 5.3 Non-blocking findings on the plan

1. §0 says "kernel cost is the binding constraint": at post-repair scale the kernel penalty is a
   ¥0.2–1.3 item; the binding constraints are the ¥11.86 cap, the non-token overheads, and the
   quality probability. Fix the sentence.
2. §9·4 (in-run conversion) uses the 10 % derived penalty; my +14.7 % upper bound makes it ¥31.6,
   which only strengthens the rejection — update the number.
3. Wall clock: state GPU-billed vs elapsed explicitly. 16.87 h + 0.6 h + 0.35 h ≈ 17.9 h GPU-billed
   plus ~2 h staging ≈ 19.9 h elapsed — inside 20 h only by a hair; note the contingency.
4. Decode: make **training-only the default** for the cheapest credible plan (`gla_recurrent` and the
   P8 prefill routing are optional engineering); if P8 is not delivered, the GLA export must be
   labelled training-only and the serving model stays non-GLA. Define GC4's tolerance (e.g. 32-token
   teacher-forced logits vs chunkwise ≤1e-2 fp32) or drop decode from scope.
5. In-run eval cadence 750 steps (6 evals × 4.45 M tokens ≈ 9 % of tokens) is already inside the
   10 % overhead of the token line — say so rather than adding a separate 0.30 line, or keep it as a
   rounding allowance.
6. Data `repair_anneal` (83 % Chinese) is the right choice for CFE/wiki; state that a Chinese-heavy
   anneal mix also means the held-out check must use the full 5-file criterion (it does).

### 5.4 Acceptance list I will apply to `GLA_PLAN_v2`

The cheapest credible design that satisfies the charter and my findings — the plan must meet or beat
it, with arithmetic:

1. **Ordering.** Repair run completes and the non-GLA C-end checkpoint is exported + `verify_export`ed
   **before** any GLA work; the non-GLA checkpoint stays the headline (Lead point 4).
2. **Conversion.** Post-repair, fp32 gate path (`HeadGate` + `gla_chunkwise` with cumsum/mask/T in
   fp32), registered gate submodules, new config flag + `from_pretrained` construction; identity
   `max|Δlogits| ≤ 1e-4` on real tokens, measured on the actual C-end checkpoint.
3. **Variant.** G=8 grouped r=8 (256,960 params, 0.051 %) **or** G=1 scalar r=8 (229,240, 0.046 %);
   whichever has the better measured cost/benefit, labelled honestly (G=1 is a variant, not full
   GLA). Kernel penalty measured on the 3070 for all/last-8/last-4 layers, fp32 gates, not assumed.
4. **Optimisation.** Gate group with **wd=0**, lr_gate ≈1e-4, core frozen for the first 25–50 M
   tokens (or entirely if gates-only passes), then unfreeze at ≈5e-6; a gate-Δ-norm health check at
   steps 1/10/100; test that W2 is non-zero after N steps.
5. **Single continuous ladder, not stop/restart.** One run of N_max ≤150 M tokens (= 2,289 steps),
   `eval_steps`/`save_steps` = 763 (50 M) so the in-run `eval_loss` = the 4.45 M-token criterion at
   50/100/150 M; after the run, `plan_eval --ctx-ablation` on the ladder checkpoints (≈¥0.4 each,
   no restarts).
6. **Gates.** Adoption requires, versus the **repaired C-end**: criterion ≤ C-end + 0.02, held-out
   not worse, `Δ_marginal(GLA) − Δ_marginal(C-end) ≥ +0.02` CFE (and a stated wiki equivalent),
   identity ≤1e-4; else revert and keep the non-GLA headline. Failed pilot ≤¥10.
7. **Budget/ledger.** Token line = N × 38.5407/1B × (1 + measured penalty); + one compile ≈¥1.9;
   + probes ≈¥1.6; + safety ≥¥1.5; total ≤¥13.86 (or ≤ the S5-amended headroom); S5 rule amended in
   writing; wall clock either extended to ~21 h or the repair trimmed 2,000 steps (¥5.05 saved,
   ≈0.007 nat cost at the plan's late slope) — state the choice.
8. **Export/decode.** Export the GLA model with its gate keys (425 for G=1 r=8: 365 + 3/layer) and a
   load round-trip test; declare either (a) training/chunkwise-eval-only scope with the non-GLA model
   as the serve path, or (b) full prefill+decode GLA paths; never ship a model whose decode silently
   reverts to scalar γ without saying so.
9. **Failure accounting.** If any of the above fails, the deliverable is: the repaired non-GLA model
   (unchanged), the measured GLA pilot numbers (identity, penalty, Δ_marginal ladder), and a written
   NO-GO with the exact measured reason — replacing the old unmeasured 15–35 % rejection.

---

## 6. What I could not verify / measurement caveats

* **G=8 production kernel cost**: no implementation exists. My measurements bound the G=1 variant and
  the mask/exp scaling (G=8 masks 7.6× G=1); the Lead-relayed Reviewer-A naive prototype is ≈+1050 %,
  and the FLOP lower bound for an 8-group inner matmul is ≈+7 % step. A plan that proposes G=8 must
  deliver a measured production kernel (Triton or a fused PyTorch implementation) or explicitly price
  the uncertainty.
* **Paid-instance penalty**: my +14.7 % is an **uncompiled eager 3070 upper bound** (fp32 mask
  materialised for backward, SGD). The real run is `torch.compile(max-autotune-no-cudagraphs)` on
  2×PRO6000; fusing the mask/exp and the larger batch should lower the percentage. The plan must
  measure 100 steps with the exact adaptation config on the paid instance before committing the
  ladder (≈¥0.5), and may budget with my upper bound until then.
* **Cross-check against Reviewer A (relayed by the Lead, not copied):** A's end-to-end baseline
  301.5 ms vs my 312.6 ms (−3.5 %, consistent given different load/warm-up); A's per-layer attention
  kernel G=1 +67 % vs my end-to-end +14.7 % is consistent with the attention share (~15.5 %) —
  two independent protocols agree that **G=1 all-layers is a single-digit-to-mid-teens percentage,
  not a 2× cost**.
* **Quality outcome** (does the adaptation move Δ_marginal) is unmeasurable in planning; it is the
  plan's P0.5-style first-hour gate.

## 7. Reproduction

```
python scripts/repair/gla_bench.py identity     # 1.526e-05 <= 1e-4
python scripts/repair/gla_bench.py equiv        # 6.1e-4 on scale 2006 (rel 3e-7)
python scripts/repair/verify_b_gla_static.py    # registration / bf16 precision / params / grads
python scripts/repair/verify_b_gla.py conv      # my independent G=1/G=8 kernels vs naive O(L^2)
python scripts/repair/verify_b_gla_time.py      # (GPU, pending) fp32-gate step time
```
