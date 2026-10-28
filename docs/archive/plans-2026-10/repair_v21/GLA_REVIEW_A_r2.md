VERDICT (round 2, on `GLA_PLAN_v2.md` + `GLA_RESPONSE_r1.md`): **APPROVE WITH CONDITIONS** —
the design, budget, gates, claims and cross-validation are now sound; all eight of my r1 blocking
findings (B1–B8) are closed and I verified the key ones myself (artifacts exist, 9/9 tests pass,
cost table reconciles, G>1 is a loud `NotImplementedError`). Five execution conditions remain
(C1–C5 below, all checkable before the first GLA token, none changes the plan's budget, design or
success claim). If the Lead prefers the strict reading of the protocol's "blocking" rule, C1 (the
early-stop runbook does not yet implement the plan's own 50 M trend gate) is the one to treat as
blocking; I sign APPROVE WITH CONDITIONS because it is a small, testable runbook delta, not a
design/claim defect.

# GLA_REVIEW_A_r2 — audit of GLA_PLAN_v2

Reviewer A (numbers & evidence). Inputs: `GLA_CHARTER.md`, `GLA_PLAN_v2.md` (31.5 KB, 09:32),
`GLA_RESPONSE_r1.md`, Lead decisions (09:15–09:35), my r1 review, delivered artifacts
(`gla_kernel.py`, `gla_convert.py`, `gla_bench.py`, `gla_probe.py`, `gla_tests.py`), and my own
measurements (`GLA_REVIEW_A_measurements.json` + this round's runs). Independence kept: I have not
read `GLA_REVIEW_B_*`.

## 0. Lead decisions — verified in v2

| # | decision | v2 | my check |
|---|---|---|---|
| 1 | post-D insertion; D once on non-GLA C-end; GLA export heldout-only | ✓ §0/§4/§7 | text consistent; approved repair deliverable untouched; no R2 split/second D |
| 2 | combined S5 ¥248; cap = 248 − repair_spend_at_C_end; 50/100 M default, 150 M conditional | ✓ §5/§7/GC5 | arithmetic: 248−236.14 = **11.86**; 100 M worst ≈¥9.0 ≤ cap; 150 M needs repair ≤234.7 (cap 13.3 ≥ 12.1) ✓ |
| 3 | GLA-S label; partially met; G=8 conditional only (≤1.3×/layer) or not priced | ✓ §0/§1/§2/§9/R7 | G=8 branch inactive; no priced G=8 deliverable; label everywhere |
| 4 | fixed ≈¥1.5–2.5; 50 M ≈6.0–6.7 / 100 M ≈8.9–9.9 / 150 M ≈11.3–12.5; E[spend]≈6 | ✓ §5 | I re-added every row: 50 M 5.68–5.93, 100 M 8.49–8.99, 150 M 11.31–12.06 (adopt) — matches; E=0.15·5.9+0.10·8.9+0.05·11.7+0.70·5.3 = **6.07** ✓ |
| 5 | GC3 = delta vs C-end ≥+0.02 CFE/wiki; sign convention stated | ✓ §5/§6 | `Δ_marginal = L(tail|256-history) − L(tail|full)` (positive = context helps); plan_eval.py delivers exactly this (verified in r1 §1.1); adoption delta ≥+0.02 |
| 6 | 50 M trend gate | ✓ GC3 | explicit: `<+0.02 CFE at 50 M ⇒ stop at rung 1, no 100/150 M spend` |
| 7 | fp32 logit identity + bf16 criterion-loss delta | ✓ GC0a/GC0b | 1.526e-5 fp32 (planner), **5.34e-5** my real-token run; bf16 loss delta **+2.53e-4** my 10-window run vs gate ≤0.005 ✓ |
| 8 | G>1 fixed+tested or dropped from priced plan | ✓ §3/§9/test T8 | code now raises `NotImplementedError`; no crashing path; no priced branch; my corrected-design +647 %/layer ≈ +97 % e2e quoted as the affordability evidence |

## 1. My independent measurements (final; 3070, no cloud, exclusive windows)

- Kernel, bf16, seq 2048, C=128, B=1, fwd+bwd: baseline **2.265–2.330 ms/layer**; planner GLA-S G=1
  kernel **3.884–3.924 ms/layer (+67–73 %)**; G>1 **RuntimeError** in the old build (now replaced by
  `NotImplementedError`); my corrected vectorised G=8 of the planner's design **16.928 ms (+647 %)**.
- End-to-end 504 M model B=1: **301.5 ms**, 20 baseline kernels = 45.3–46.6 ms ⇒ attention share
  **15.0–15.5 %** (un-compiled batch-1 upper bound) ⇒ derived GLA-S all +10.3 %, last-4 +2.1 %.
  B's exclusive harness independently gives +14.7 % (all), +6.1 % (last-8), +3.2 % (last-4) — the
  plan's 2–15 % carry is the honest bracket; the on-target probe is rightly a gate.
- Conversion: fp32 real-token `max|Δlogits| = 5.34e-5` (≤1e-4); loss delta 0.0; **bf16 criterion-loss
  delta +2.53e-4 nat** over 10 real windows (per-file −3.6e-4…+9.1e-4) — the "≤0.005 nat in bf16"
  statement is measured, not asserted.
- Gate init: `W2` grads nonzero (max 1.03/6.94), **`W1` grad exactly 0** (W2=0; LoRA-style cascade);
  after one step W1 becomes nonzero — matches T7.
- Parameter table re-derived: GLA-S **229,240 (0.0455 %)**, last-4 45,848, G=8 r=8 256,960 (0.051 %),
  per-channel r=8 478,720 (0.095 %), per-head linear 619,960 (0.123 %), full 39,677,440 (7.87 %) ✓.
- Artifacts: `python scripts/repair/gla_tests.py` → **9 passed / 0 failed** (T1 real-model fp32
  identity 1.36e-5, T2 equivalence 2.2e-7 rel, **T2b gradient rel 2.7e-7**, T3 registration,
  T4 round-trip bit-equal, T5 wd/lr groups 0/0.1 and 2e-4/1e-4, T6 frozen-core bit-identical,
  T7 gate-grad audit, T8 G>1 raises). `gla_convert.py --check` implemented.
- Cost table single-counting verified: the C-end baseline `Δ_marginal` is indeed the repair's paid G3
  probe (`PLAN.md` runbook: `plan_eval.py --model checkpoints/retnet_500m_repair_heldout
  --by-position --ctx-ablation`), so it is not charged again; one probe/rung is charged (0.85/1.70/
  2.55 cumulative); in-run evals at 763 = 50 M on `val_pack` = the 4,454,400-token criterion, covered
  by the 10 % overhead inside ¥38.5407/1B (763 steps = 451 s ×10 % = 45 s > a ~25 s criterion eval) ✓.

## 2. GLA C1–C10 checklist

| row | verdict | notes |
|---|---|---|
| C1 variant/claim | **PASS** | GLA-S everywhere; additional goal partially met; G=8 inactive conditional with ≤1.3×/layer criterion; charter's `log σ` inconsistency handled correctly (b=log γ with direct log-decay). |
| C2 parameters/registration | **PASS** | 229,240 = 0.0455 %; registered submodule (+60 keys, 425 total); fp32 claim needs the pinning fix (C2 condition below). |
| C3 kernel correctness/scope | **PASS (conditions)** | G=1: output + gradient equivalence tested (2.2e-7 / 2.7e-7 fp32 CPU; my bf16 checks 9.8e-4); G>1 loud NotImplementedError, not priced; scope training/chunkwise-eval only, decode stays scalar, export labelled training-only — honest. |
| C4 measured step-time | **PASS (condition)** | A/B exclusive measurements 2.265–2.330 vs 3.884–3.924 ms/layer; end-to-end bracket 10.3–14.7 % (B=1 upper bound); cost carry 2–15 %; on-target GC0c probe exists but its command is broken (C3 condition). |
| C5 training-cost arithmetic | **PASS (conditions)** | single-counted table reconciles to ±0.1 ¥; E[spend] 6.07 vs stated ≈6.1 ✓; S5 ledger ✓; two arithmetic/wall-clock inconsistencies to correct (C4). |
| C6 gates/rollback | **PASS (conditions)** | GC0a/0b/0c, GC1, GC2 (≤C-end+0.02), GC3 delta, GC4 scope, GC5 export; exact rollback; failed-pilot ladder costs stated. C1/C3 conditions: early-stop runbook + GC1's 10–20 M check scheduling. |
| C7 main-goal protection | **PASS** | post-D, headline/serving model unchanged, GC2 per rung, heldout-only export, no repair tokens cut; contingency-only funding with cap rule. |
| C8 runbook executability | **FAIL → conditions** | the plan text is complete but 5 execution bugs in the P8/runbook code (C1–C3) would prevent it running as written. |
| C9 risks | **PASS** | R1 no-move 0.60 → 50 M trend gate; R2 held-out damage → GC2; R3 kernel penalty → GC0c; R4 decode → training-only label; R5 gate LR → lr 2e-4 + GC1; R6 budget; R7 label; R8 wall. Missing: a P8-patch-defect risk and the disk-cleanup risk (minor, covered by conditions). |
| C10 consistency | **PASS (minor corrections)** | numbers agree across §0/§2/§3/§5/§6/§9; four stale/garbled arithmetic strings to fix (C4/C5). |

## 3. Conditions (all before the first GLA token; owner planner/Lead; verifiable on CPU or by dry-run)

**C1 — the early-stop runbook must be segmented (or probe-driven); as written the ladder cannot stop
at the plan's own 50 M trend gate.** §7 commands run **one 2,289-step run** (`tasks/gla_l1.json`,
`max_steps=2289`) and only then run the rung probes on `checkpoint-763/1526`; a 50 M failure would
therefore cost the full ≈¥11.3–12.1, not the stated ≈¥5.3, and would contradict the default 100 M
cap. Required: rung-by-rung execution — run plan `steps=763` → `plan_eval --ctx-ablation` → if delta
<+0.02 CFE stop and revert (≈¥5.3) → else rewrite the plan to `steps=1526` and `--resume` → probe at
100 M → 150 M only under the GC5 condition. (The plan callback supports live plan reload; state this
and give the exact `sed`/JSON rewrite + resume commands.) A probe callback inside the run is an
acceptable alternative. Acceptance: a dry-run sequence that provably stops before 100 M on a
simulated failed probe.

**C2 — the P8 patches as printed are not executable; five bugs to fix with a CPU test each.**
(i) P8.1 imports `from .gla_kernel import …` inside `retnet_hf/modeling_retnet.py`, but the delivered
kernel is `scripts/repair/gla_kernel.py` (line 268/274) → `ModuleNotFoundError`; ship
`retnet_hf/gla_kernel.py` (or a correct absolute import) and a test.
(ii) **Gate LR collapse:** P8.3's `_set_lr` sets `g["lr"] = plan_lr × lr_mult`; with the ladder plan
lr = 5e-6 and the gate group's mult 1, the gates would train at **5e-6, not 2e-4** (40× too slow) —
and `plan.py`'s existing `_set_lr` is called on every step. Needed: per-group **absolute** LR support
(e.g. group key `lr_abs` applied after the plan LR), or set the gate group's `lr_mult = 2e-4/5e-6 = 40`
*and* assert the gate group's effective LR at steps 1/763/1526 in a test.
(iii) P8.4's `FreezeCoreUntil.on_step_begin` uses `kw["trainer"]` (line 308); in transformers 4.57
`on_step_begin` is called as `handler.on_step_begin(args, state, control)` with **no kwargs**
(verified in the installed `trainer.py:2664`; the repo's own `plan.py` comment says the same) →
`KeyError`. Bind the trainer/optimizer by reference as `plan.py`'s callback does.
(iv) **fp32 gate pinning under bf16 load is not implemented:** `gla_convert.load_gla(dtype=...)`
currently does `f.get_tensor(k).to(dtype)` (line 100) and the P8.1-native path creates fp32 gates in
`__init__` but `from_pretrained(..., dtype=bf16)` will cast every parameter, gates included. Required:
construct/convert gates **after** the bf16 load and keep them fp32 (`gate.float()`, exclude from any
dtype cast), plus a test asserting `gate.w1.weight.dtype == torch.float32` on a bf16 model; the
identity/gradient gates must run on that bf16 model path.
(v) **wiring:** the task JSON's `"gate_lr"` is not forwarded — `run_task.py` only maps known config
keys (build_cmd/build_cmd_full) and `train.py` has no `--gate_lr` (P8.2 assumes `args.gate_lr`);
add the argparse flag + run_task mapping (or have train.py read the JSON), and a `--dry` test that
the command line carries it.
Acceptance for C2: an actual runnable patch file (not a sketch) + `gla_tests.py` extended with the
five checks (import, gate-LR-vs-plan-LR at steps 1/763/1526, freeze callback without kwargs, fp32
gate dtype on bf16 model, `--dry` shows `--gate_lr 2e-4`).

**C3 — probe/gate commands that do not run as written.**
(a) GC0c: `run_task.py --config tasks/gla_l1.json --max_steps 100` — `run_task.py` has no
`--max_steps` option (only `--config/--status/--dry/--monitor/--resume/--ctrl`); write
`tasks/gla_probe.json` with `steps=100` (or a 100-step plan file) and use it; also measure after
warmup (e.g. steps 20–100), not including compile.
(b) GC1's "gate-stat at 10–20 M": the run's only eval is at step 763 (50 M) and no callback computes
`|median Δb|`/max decay; add a small callback at step 152/305 (10/20 M) logging the statistics
(no eval needed for the b/r bounds; the criterion part of GC1 can be checked at the 50 M eval).
(c) GC0b: the runbook only evaluates the converted model; the bf16 *delta* needs the paired C-end
evaluation on the same windows — add `plan_eval.py --model checkpoints/retnet_500m_repair_heldout
--files chinese_fineweb_edu_v2,wikipedia_zh --max-windows-per-file 2 --tag gla_bf16_base` and diff.
(d) GC5's `365+60=425` key count is a manual check (the shipped `verify_export` only checks
`_orig_mod.` and prints the count) — state that the printed count must be 425 (G=1 r=8).

**C4 — S5/wall-clock arithmetic corrections.**
(i) §5 says "repair 17.23 GPU-h"; the approved plan's repair is **16.868 GPU-h** (PLAN.md §7:
step-based 15.368 + non-training 1.500). Combined GPU-billed = 16.868 + GLA 0.79 = **17.66 h** ⇒
¥246.7 + staging ¥0.49 = **¥247.2 ≤ ¥248** ✓; elapsed wall = +2 h staging ≈ **19.7 h** — state both
definitions (GPU-billed vs elapsed) instead of the inconsistent "≤18.0 h wall / 18.2 h".
(ii) §5 overrun line: "cap = ¥6.8 < 50 M worst ¥5.9? — 50 M fits only at p≤2 %" is muddled — with
cap 6.8, the 50 M adopt worst ¥5.93 fits at **any** p in 2–15 %; say "50 M fits, 100 M/150 M do not;
defer or separate instance".
(iii) §9 #4: +14.7 % × ¥214.69 = **¥31.6**, not ¥24.5 (range should be ¥22.1–31.6).
(iv) §9 #2/#6 arithmetic is garbled (mixes p=10 % for a G=8 rejection, and "≈¥12.3–13.1 at 150 M
already exceeds" is self-contradictory) — rewrite cleanly.

**C5 — minor consistency/labels.** (i) §3 says the delivered scan is "contracted as
einsum('bhgnm,bhmgk->bhngk')" — that is the non-delivered grouped formulation (and that subscript
was the bug); the delivered G=1 path uses `T @ U_flat` — fix. (ii) §3's "fp32 mask [B,H,nc,C,C] =
46 MB/layer (736 MB/model)" is inconsistent: the mask alone is **23 MB/layer, 462 MB/model** (46 MB
with the delta temporary; ~0.9–1.4 GB peak with temporaries) — state it correctly. (iii) `min_free_gb
= 40` in the GLA plan JSON may block the ladder after the repair (4×3.1 GB checkpoints + exports + the
queue); add a cleanup step (delete R1 dir/non-needed checkpoints) or lower to the repair's sustained
level, and state it. (iv) task/plan JSONs are given as exact content but not files (planner write
scope) — acceptable, but the runbook must explicitly include the "write these 3 files" step (it says
so only in prose at line 320); make it a numbered command. (v) state that the early-stop form means
`gla_l2.json` needs its own plan JSON (763 vs 1526 steps), which the "identical except
model_dir/output_dir" sentence contradicts. (vi) P(pass|continue) = 1.0 is implied by the stated
masses (0.15+0.10+0.05 = 0.30 continuers, all who continue eventually pass); either state it or use
joint probabilities. (vii) add the deferred-shutdown instruction (the approved repair runbook ends
with "stop the instance"; the GLA addendum must explicitly defer that step).

## 4. Corrections of numbers (v2)

| # | v2 | corrected | arithmetic |
|---|---|---|---|
| 1 | repair 17.23 GPU-h; "≤18.0 h wall"; "18.2 h" | repair **16.868** GPU-h; combined GPU-billed **17.66 h** (¥247.2 incl. staging ≤248); elapsed ≈19.7 h incl. 2 h staging | PLAN.md §7; 16.868+0.79 |
| 2 | overrun: "cap ¥6.8 < 50 M worst ¥5.9? … only at p≤2 %" | 50 M (¥5.93 adopt) fits cap 6.8 at any p; 100 M/150 M do not | 5.90–5.93 ≤ 6.8 |
| 3 | §9 #4 "+10.3–14.7 % → ¥22.1–24.5" | ¥22.1–**31.6** | 214.69 × 0.103 / 0.147 |
| 4 | §3 mask "46 MB/layer, 736 MB/model" | mask **23 MB/layer, 462 MB/model**; ~2× with temporaries | 22·16·128·128·4 B |
| 5 | E[spend] implied P(pass\|continue)=1 | state conditional masses or joint probabilities | 0.15+0.10+0.05 = 0.30 |
| 6 | `run_task.py --max_steps 100` | no such flag; use a 100-step config | run_task.py argparse |
| 7 | `from .gla_kernel` inside retnet_hf | kernel lives in scripts/repair → ship `retnet_hf/gla_kernel.py` or fix import | file layout |
| 8 | gate lr via plan lr × lr_mult | needs absolute gate LR (2e-4) after the plan LR override | P8.3 vs §4 |
| 9 | gate tensors fp32 | loader/P8 path casts them to model dtype → pin fp32 + test | gla_convert.py:100 |

## 5. What I verified myself / what I could not

**Verified (commands/output this round):** cost table row-by-row reconciliation; E[spend]=6.07;
cap 11.86 / rung-3 condition; C-end baseline already paid at G3; `gla_tests.py` **9/9 pass**; artifact
existence (kernel/convert/bench/probe/tests; tasks absent but content given); G>1 `NotImplementedError`;
my kernel/identity/bf16/gate-grad measurements; `run_task.py` argparse and the transformers 4.57
callback call site (for C2iii); `gla_convert.load_gla` dtype cast (C2iv). No GPU work beyond the
earlier exclusive runs (Lead instruction); no cloud spend.

**Could not verify:** on-target 2-card compiled kernel penalty (GC0c at execution); 2-rank DDP freeze
behavior (paid-instance smoke); the ladder's Δ_marginal trajectory and P(success) (the pilot's job);
P8 patches as applied code (they are sketches — hence C2); the repair plan's actual spend at C-end
(TBD at execution; the cap rule handles it).

## 6. Bottom line

v2 responds correctly to all eight r1 findings and to every Lead decision: GLA-S is labelled and the
additional goal is honestly partial, the post-D insertion protects the approved repair and its
headline, the cost model is token-dominated, single-counted, capped by the ¥248 rule and shows
E[spend]≈¥6.1 with a 50 M trend gate, the conversion is gated in fp32 and bf16 with my measured
numbers, the kernel is honestly scoped (G=1 delivered and tested; G>1 a loud NotImplementedError,
no priced branch), and the expected outcome is stated with an honest P≈0.30 and exact rollback.
The remaining work is five execution-package fixes (C1–C5), each with an owner and a check that runs
before any GLA token. **Reviewer A signs APPROVE WITH CONDITIONS.**
