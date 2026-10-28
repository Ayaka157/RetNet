# PLAN_v1 — repair `v21_export` into an all-parameter, 2 k-context, held-out-improved 0.5B model

Planner draft, 2026-10-25 02:0x Asia/Shanghai. Supersedes nothing; `PLAN_v2.md` will follow review.
Budgets: hard cap **¥250** on 2× RTX PRO 6000 (¥13.97/h). Execution is later; no spend was made for this plan.

**Number tags.** `[measured]` = I ran the command and the output is quoted (§11) · `[measured-Lead]` =
`docs/plans/repair_v21/evidence/LEAD_MEASUREMENTS.md` · `[measured-A]` = `REVIEW_A_r1.md` independent
measurement · `[file]` = path:line · `[derived]` = formula shown · `[assumption]` = justified guess.
All arithmetic is re-derived below; where BRIEF §2 is wrong the corrected value is used (F2 corrections:
16 live heads in layers 18/19, residual write width 768 everywhere, 78/82 growth-affine zeros, val
4,454,400, cost ¥38.5407/1B).

---

## 0. Executive summary (the recommended plan in ten lines)

1. **Do not shrink, do not re-anchor the baseline.** `v21_export` reproduces **3.5023** exactly on the
   4,454,400-token 5-file criterion with `RETNET_FAST_CHUNKWISE=1` `[measured-Lead]`; that is the number
   to beat. Shrinking to the 166 M live core is a scaling-law tie at fixed FLOPs and needs a model class
   the repo cannot express; it is rejected with arithmetic in §13.
2. **Revive all 504,179,896 parameters** by applying the *fixed* growth recipe to the shipped core:
   write-side rows random with matched std, read-side columns exactly zero, middle `gamma_new = 1` only
   where the residual input is provably zero, `final_norm.gamma_new = 0`, embedding new columns
   `N(0,0.02)`, **`beta_new` preserved byte-for-byte**. Step-0 logits are **exactly identical**
   (`max|Δlogits| = 0.000000e+00`, `|Δloss| = 0.000` `[measured]`); after 3 AdamW steps
   **504,179,896/504,179,896** parameters are non-zero and zero-grad coverage is complete `[measured]`.
3. **Context is a curriculum, not a γ overwrite.** Baseline is already context-using
   (`Δ_ctx = +0.204` `[measured-Lead]`, `+0.202…+0.239` `[measured]`), and raising γ costs real loss at
   step 0 (+0.177 for ×1.02; +1.6 for the design formula `[measured]`/`[measured-Lead]`). The plan
   therefore (a) gives only the *new, dead-at-step-0* heads long decays (free), (b) extends the top-4
   live heads per layer to γ=0.98 at t=0 (measured +0.020 `[measured-Lead]`), (c) extends top-6 to 0.99
   only at run 2 start behind a measured-recovery gate, and (d) never overwrites all heads.
4. **Data: local only.** 2,307,246,540 unique non-skypile tokens [measured]; a main mix at the natural
   54.06 % Chinese ratio and a Chinese-heavy anneal mix (83.16 %). 5.243 B pretrain tokens = **2.61 Chinese
   passes** this round (3.61 cumulative including v21's first pass), 1.88 English/math passes. Fresh
   acquisition is **rejected for the main plan** for held-out-metric and pipeline reasons, not money
   (§5.4), and kept as an optional A0 block with explicit conditions.
5. **One continuous LR schedule across two runs**: run 1 = heal (14,000 steps) + main (44,000 steps),
   run 2 = anneal (22,000) + chat recovery (6,000). 86,000 steps × 65,536 = **5.636 B tokens**.
6. **Budget ¥234.9** (training ¥217.22 + measurement/staging/restart lines ¥17.66), contingency
   **¥15.1**, GLA pilot **¥0 unless** every go-condition holds (max additional ¥8.0).
7. **Primary success: criterion ≤ 2.85 — beat the pre-forgetting best (2.8471)**, with **≤3.10 as the
   acceptable/minimal-deliverable floor** and **2.70 as stretch**; the old 3.2659 is a *floor*, not a
   goal. Reference per-domain profile in §2.3; all 504 M live; `Δ_ctx ≥ +0.20` with last-256 loss ≥0.50
   nat better than baseline; chat-val ≤2.60 (stretch 2.30).
8. **Expected final: 2.78, 80 % interval [2.60, 3.02]** `[assumption, from the recovery-slope scenarios
   in §2.4]`; P(≤3.10) ≈ 0.85; P(≤2.85) ≈ 0.55. The 3.5023 start is a *forgetting artefact*: the same
   architecture reached 2.8666/2.8471 on balanced pretrain `[measured-Lead]`.
9. **Two-run structure is deliberate**: it lets γ-step-2 and the C-end deliverable be edited/measured
   offline with no mid-run weight surgery, at the cost of one optimizer-state reset (~0.02 nat transient
   absorbed in the C warmup).
10. **Minimal deliverable if a gate fails**: the revived+verified checkpoint family, the fixed evaluator
    with probes, a measured slope table, and a report — plus the best checkpoint at whatever stage we
    stopped (§8.6). Nothing is thrown away; all runs checkpoint every 2,000 steps.

---

## 1. Diagnosis (evidence pointers, corrected where BRIEF is wrong)

### 1.1 The checkpoint is a 166 M-parameter model inside a 504 M paid shell

| fact | value | source |
|---|---|---|
| total params | **504,179,896** (365 state-dict keys) | `[measured]` `logs/repair_v21_planner/tensors.json`; `[measured-A]` X1 |
| non-zero params | **165,983,160 (32.9208 %)** | `[measured]` |
| exactly-zero params | **338,196,736 (67.0792 %)** | `[measured]`; decomposition in `[measured-A]` §2.1 |
| live layout | layers 0–17: q/k out 768 (12 heads), v/g out 1,536, out_proj/ffn.2 write 768; layers 18–19: q/k out 1,024 (**16 heads**), v/g out 2,048, out_proj/ffn.2 write 768 | `[measured]`; corrects BRIEF F2 ("only 12 of 22 heads") |
| effective residual width | **768 in all 20 layers** (dims 768:1024 are never written by any tensor; they enter layers 18/19 only as the trained constant `beta_new[0:256]`) | `[measured]`; `[measured-A]` C1/C2 |
| embedding | 20,000×768 live, tied lm_head | `[measured]` |
| growth affines | **78 of 82 are exactly zero.** Non-zero: `beta_new[0:256]` of norm1/norm2 in layers 18/19 — absmax 0.0287 / 0.2516 / 0.0412 / 0.2099 | `[measured]`; corrects BRIEF F2 ("all 82 zero") |

Consequence: every training step pays 504 M-parameter FLOPs and gets a 166 M model. `v21` then saw
≈10.2 B tokens (`docs/archive/restored-2026-10-24/31`), i.e. **61 tokens per *live* parameter** — the
live core is far past Chinchilla, the bottleneck is capacity, not data.

### 1.2 Why the capacity is dead (mechanism, verified at tensor level)

`gamma_new = 0` kills `∂(new channels)/∂(residual)`; new input columns received exactly zero gradient
forever. One subtlety the BRIEF misses and the surgery must preserve: `beta_new` is *not* gated — its
gradient is `∂L/∂beta = upstream`, so it trains even when `gamma_new = 0`. Layers 18/19 therefore carry a
trained constant bias on dims 768:1024, and 4,194,304 live weights (q/k 1024×256 each, v/g 2048×256,
ffn0 2048×256, ×2 layers) read that constant `[measured-A]` §2.2. Those weights are part of the trained
function: zeroing `beta_new` changes the forward by `max|Δlogits| = 6.93` `[measured-Lead]`/`[measured]`.

### 1.3 The γ damage (measured, corrected medians)

`msr.gamma` is a bare `nn.Parameter`; AdamW wd=0.1 decayed it by a fixed factor per epoch. Live-head
medians are **v21 0.6849 / ep3 0.8400** `[measured-A]` (BRIEF's "0.55–0.58" was a per-layer range).
Dead heads sit at formula×wd: heads 12–15 = 0.17545, heads 16–21 = 0.213622 in `v21_export`
`[measured]` — proof they never saw gradient. `--no_decay_1d` is now **default on**
`retnet_hf/train.py:314`, so a new run stops the bleeding but cannot repair the values.

### 1.4 Quality state and the real distance to close

5-file criterion (4,454,400 tokens; per-file tokens CFE 1,900,544 / cosmo 808,960 / fineweb 1,077,248 /
math 299,008 / wiki 368,640; weights 42.67/18.16/24.19/6.71/8.28 %) `[measured-Lead]`:

| | CFE | cosmo | fineweb | math | wiki | weighted |
|---|---:|---:|---:|---:|---:|---:|
| ep3 | 3.8519 | 3.0564 | 3.7223 | 3.3976 | 3.6474 | 3.6287 |
| v21_export | 3.8609 | 2.8393 | 3.5005 | 2.7465 | 3.7320 | **3.5023** |

`v21` reached **2.8471** at step 17,500 after 1.15 B tokens on the same pretrain data, then catastrophic
forgetting on 8.2 B code/math tokens brought it back to 3.5023 (`logs/holdout_eval.jsonl`). The data that
produced 2.8471 still exists locally. **The primary job is to re-earn that state on a mix that does not
forget, then keep going**; reviving the shell is free extra capacity on top.

---

## 2. Target state and numeric success criteria

### 2.1 Target state

A single 504,179,896-parameter RetNet checkpoint where (a) every parameter is non-zero and trainable,
(b) the learned decays carry real multi-scale memory (long-context heads exist and are used),
(c) the 5-file criterion improves by a wide margin over 3.5023, (d) chat is not destroyed,
(e) the export loads with `from_pretrained` and 365 clean keys.

### 2.2 Primary criterion

`criterion = Σ_file (tokens_file × loss_file) / 4,454,400` on `data_cache/pretrain_v2/*_val.npy`
(5 files, skypile excluded), seq 2048, chunk 128, **fast chunkwise**, `mode=chunkwise`.

| tier | criterion | Δ vs 3.5023 | PPL |
|---|---:|---:|---:|
| **stretch** | **≤ 2.70** | −0.80 | ≤ 14.9 |
| **T1 primary (full success)** | **≤ 2.85** — beat the pre-forgetting best 2.8471 | −0.65 | ≤ 17.3 |
| **T2 acceptable / minimal deliverable** | **≤ 3.10** | −0.40 | ≤ 22.2 |
| old criterion (external floor only) | 3.2659 | −0.24 | 26.2 |
| failure (no publishable claim) | > 3.10 | — | — |

The Lead's anchor is the basis: `logs/holdout_eval.jsonl` on the *same* 4,454,400-token criterion gives
ep3 3.6287 → v21@15k (0.983 B balanced tokens) **2.8666** → v21@17.5k (1.147 B) **2.8471** → v21_final
3.5023 after ~9 B code/math/SFT tokens `[measured-Lead]`. 3.5023 is therefore a forgetting artefact, not
the pretrain ceiling; the fast-chunkwise re-measure reproduces 3.5023 exactly, so the old scale is
consistent.

### 2.3 Per-domain reference profile for T1 (the decomposition that sums to 2.85)

CFE ≤ 3.14 (from 3.8609), cosmo ≤ 2.35 (2.8393), fineweb ≤ 2.85 (3.5005), math ≤ 2.25 (2.7465),
wiki ≤ 2.98 (3.7320). Weighted check: 0.4267·3.14 + 0.1816·2.35 + 0.2419·2.85 + 0.0671·2.25 +
0.0828·2.98 = 1.340 + 0.427 + 0.689 + 0.151 + 0.247 = **2.854 ≈ 2.85** `[derived]`.
These are *recovery* numbers, not new capability: `v21` itself moved CFE 3.8605 → 3.2194 in 0.983 B
tokens of this data at this LR.

### 2.4 Expected final number (three-slope arithmetic, not a promise)

The only reliable slopes we have are from v21's own pretrain stage on the same criterion
(`[measured-A]` §6.4): −0.775 nat/B over the first 0.983 B, −0.119 nat/B over the next 0.164 B, then
+0.070 nat/B during the code phase. Recovery is assumed to be at least as fast as first learning
(chat recovery measured 4.546 → 2.4595 in 0.92 B). Let A = 0.917 B (heal), BC = 4.326 B (main+anneal):

| scenario | heal slope | late slope | criterion after heal | final | narrative |
|---|---:|---:|---:|---:|---|
| pessimistic | 0.40 nat/B | 0.015 nat/B | 3.5023−0.367 = 3.135 | **3.07** | initial recovery slower than first learning; late gains evaporate |
| central | 0.55 nat/B | 0.050 nat/B | 2.998 | **2.78** | recovery ≈70 % of v21's first-pass slope, late slope 0.05 |
| optimistic | 0.75 nat/B | 0.080 nat/B | 2.815 | **2.47**, capped 2.55 | v21's first-pass slope reproduced; late gains hold |

Point estimate **2.78**; 80 % interval **[2.60, 3.02]** (pessimistic/central weighted, upper tail for
recovery being data-starved by the 2.61 passes); P(≤2.85) ≈ 0.55, P(≤3.10) ≈ 0.85. The 338 M revived
parameters are treated as an upside of −0.02…−0.05 nat, not as a premise. `[assumption, formula shown]`

### 2.5 Secondary criteria

| metric | baseline | T1 target | measurement |
|---|---:|---:|---|
| all-parameter liveness | 32.9208 % | **100.0000 %** after step 5; ≥99.99 % at every eval | §3.6 test; train preflight |
| `Δ_ctx` (2048 vs 256, last 256 positions) | **+0.204** | ≥ +0.20 and not worse than baseline −0.02 | `eval_holdout.py --ctx-ablation` |
| last-256-position loss @2048 | measure in P0 (`B_last`) | ≤ `B_last` − 0.50 | same probe |
| by-position shape | last bucket − first bucket = −0.14 (CFE probe) | last bucket ≤ first bucket + 0.05 | `--by-position` |
| chat-val | 2.4595 (ep3 1.9459) | ≤ 2.60 (stretch ≤ 2.30) | `scripts/eval_chat.py` |
| NaN/Inf at 2048 | none | none in any eval | eval logs |
| export keys | 365, no `_orig_mod.` | same | `verify_export` |

### 2.6 Stretch (optional, only after T1 is met)

Full/grouped GLA conversion + 0.25 B pilot (§10). Not part of the success claim.

---

## 3. Weight surgery specification (exact, tensor by tensor)

Input: `checkpoints/retnet_500m_v21_export` (read-only). Output: `checkpoints/repair_v21/revived`.
Script: `scripts/repair/plan_surgery.py` (this plan's deliverable; run log in §11). Seed 1234.
`config.json` copied unchanged. Shapes never change.

### 3.1 Per-tensor live widths used (measured, §11.1)

| layer class | q/k out `ho` | v/g out `vo` | ffn.0 out `fh` | out_proj/ffn.2 out | input cols `hi` (q,k,v,g,ffn.0) | out_proj/ffn.2 input cols |
|---|---:|---:|---:|---:|---:|---:|
| 0–17 | 768 | 1,536 | 1,536 | **768** | 768 | 1,536 |
| 18–19 | 1,024 | 2,048 | 2,048 | **768** | 1,024 | 2,048 |

### 3.2 Rules (per layer `i`, per tensor)

1. **Write-side rows (class 1, must be non-zero):** for rows `[out_live, out_shape)` and cols `[0, in_live)`:
   `W ← N(0, σ²)` with `σ = std(W[:out_live, :in_live])` clamped to `[0.004, 0.03]` (measured per-tensor
   matched init; `σ` values 0.0194–0.0213 in §11.3). `ffn.0` new rows start at `fh` (1,536/2,048), not at
   `ffn_dim`; `out_proj`/`ffn.2` new rows start at **768 in every layer**. The 768–1,024 band of
   `out_proj`/`ffn.2` in layers 18/19 is deliberately included: it writes residual dims that no gate reads
   at step 0, so it is free, and it gives `final_norm.gamma_new[0:256]` a gradient path to open later.
2. **Read-side columns (class 2, must stay exactly zero):** for cols `[in_live, in_shape)`: `= 0` on
   *every* row (also the dead×dead block). For layers 18/19 the trained 768:1024 columns are part of the
   live core and are **preserved** (their gate is closed, so they act as a constant bias — §3.3).
3. **`norm1.gamma_new` / `norm2.gamma_new`** (each 640 = dims 768:1408):
   layers 0–17 → all 640 = **1.0**; layers 18/19 → `[0:256] = 0.0` (their residual input at 768:1024 is
   the trained `beta_new` constant; opening it changes the forward) and `[256:640] = 1.0`.
4. **`beta_new`: untouched, byte-for-byte** (this is the fix for the Lead's failed attempt).
5. **`final_norm.gamma_new = 0`** (output gate; preserves logits), `final_norm.beta_new = 0` (already).
6. **`embedding.weight[:, 768:1408] ← N(0, 0.02)`**; `[:, :768]` untouched (tied lm_head follows).
7. **`msr.gamma`:** live heads unchanged; for the heads whose rows are being revived (heads 12–21 in
   layers 0–17, heads 16–21 in layers 18/19): `γ_h = 1 − 2^(−5−h)` (RetNet design formula;
   h=12→0.99999237 … h=21→0.99999952). These heads are dead at step 0, so their decay value costs
   nothing now and gives the model a no-decay long-memory bank to train (§4).
8. **`group_norm.weight/bias`:** unchanged (new heads are already `1/0`, measured).
9. Assert `final_norm.gamma_new == 0` and `|beta_new| == 0` on the source, else refuse to run.

### 3.3 Why the forward is *exactly* preserved (chain of zero paths)

At step 0 every new column is exactly 0, so `W_old_rows · x` is unchanged for every old row; new rows
write only into channels whose consumers are zero columns, so old hidden dims are unchanged; the only
route from new dims to logits is `final_norm`, and `final_norm.gamma_new = 0` maps every new dim to
exactly 0 (`y_new = x_new·0 + 0`). Layers 18/19's residual dims 768:1024 are fed by zero rows at step 0,
so the preserved `beta_new` constant is unchanged. Floating point: shapes are unchanged and every new
contribution is an exact `0·w = 0` addend, hence bit-identical, not merely close.
**Measured: `max|Δlogits| = 0.000000e+00`, `mean|Δlogits| = 0`, `|Δloss| = 0.000e+00`** on 256 real CFE
val tokens in fp32 on CPU (§11.4).

### 3.4 What wakes up, in what order (proved by the 5-step audit, §11.5)

- step 0 gradient: embedding new cols, every read-side zero column (inputs non-zero), `final_norm.gamma_new`;
  72 one-dimensional growth gates still zero-grad (expected).
- step 1–2: write-side rows, new-head q/k/v/g rows, group-norm new-head params.
- step 3: **504,179,896/504,179,896 non-zero; 0 zero-grad parameters from step 2 on** `[measured]`.
- After the first optimizer step the read-side columns are non-zero; the model uses all parameters.

### 3.5 The tests that must fail on a wrong recipe (each is a real test file)

| test | wrong recipe it catches | expected |
|---|---|---|
| `test_surgery_identity` | any of: random new columns, `final_gamma_new≠0`, `beta_new` zeroed, wrong `in_live` per layer class | orig vs revived `max|Δlogits| == 0.0` (bit-exact); a beta-zeroed variant measured **6.93** |
| `test_beta_bytes_preserved` | any surgery that rewrites `beta_new` | `torch.equal` for all 82 affines |
| `test_grad_coverage_5step` | shipped recipe (`gamma_new=0`) and any recipe that leaves `ffn.0` new rows at zero | 0 zero-grad 2-D params at step 5; shipped recipe leaves ≈325 M zero-grad forever |
| `test_live_ratio` | dead shell | ≥0.9999 after 5 steps (measured 100.0000 %) |
| `test_ffn0_rows_and_outproj_rows` | using `ffn_dim` as ffn.0 live width, or `ho` as out_proj live width | new rows start at 1,536/2,048 and 768; the wrong variants leave ≈19.3 M/2.6 M params dead |
| `test_ddp_no_unused` | DDP `find_unused_parameters=True` regression | 100 DDP steps, no unused-parameter error, no `_orig_mod.` keys |

### 3.6 Live-ratio measurement at each eval (cheap, prevents silent death)

Add to the eval log: `live = Σ(p!=0)`, `total = Σ numel`, ratio. Preflight already refuses <95 %
`[file] retnet_hf/train.py:228`; for this run we raise the bar to **>99 %** in the P0 gate and print the
ratio at every eval (patch P3). A drop below 99 % at any eval = stop (S3).

---

## 4. γ / context plan (training curriculum with measured recovery)

### 4.1 Measured dose–response (the design constraint)

Two independent measurements agree that live-γ changes are expensive at step 0 and that the model
already uses context:

| variant | Δloss (30,720 tok, Lead) | Δ_ctx | | variant | Δloss (40,960 tok, mine, equal windows) |
|---|---:|---:|---|---|---:|
| γ unchanged | — | **+0.2038** | | unchanged | — |
| all heads ×1.02 | +0.177 | −0.0512 | | ep3 restore | +0.031 |
| all heads ×1.05 | +0.318 | −0.1602 | | design reset | +1.602 |
| floor 0.90 | +0.278 | +0.1535 | | capped 4→8192 | +0.708 |
| top-4 heads →0.98 | **+0.020** | **+0.2009** | | all heads ×2 (scale 0.5) | +0.860 |
| top-6 →0.98 | +0.058 | +0.1815 | | | |
| top-6 →0.99 | +0.106 | +0.1550 | | | |
| 18/19 1024-gates on | +0.224 | +0.2063 | | 18/19 gates not applied | — |

Rules this forces: (i) never a one-shot global γ overwrite; (ii) only selective, cheap extensions;
(iii) every extension has a recovery budget and a rollback checkpoint; (iv) the 18/19 trained-1024 block
stays closed permanently (it costs +0.224 and does not improve Δ_ctx).

### 4.2 Schedule (three γ states, two of them free or nearly free)

**γ0 — surgery (t=0, free).** New heads (10/layer in 0–17, 6/layer in 18/19) get the design formula
(γ ≥ 0.999992 at h=12). They are dead at step 0 (write rows random, downstream columns zero), so this
buys 16–22 long-memory heads per layer at **zero** step-0 loss; γ is learnable afterwards and is excluded
from weight decay, so the model can shorten them if they are useless. This is the main long-context
mechanism of the plan.

**γ1 — top-4 live heads → 0.98 (t=0, measured +0.020 `[measured-Lead]`).** Applied to the pre-training
checkpoint (same script, `--gamma-live top4:0.98`), *after* the identity test on the pure surgery. Live
heads stay at their current values; only the 4 highest-γ heads per layer are raised. Half-life per head
34 tokens, per-layer span 20/(1−0.98) ≈ 1,000 tokens; with 20 layers this is the first genuinely 2 k-capable
path that does not require retraining all weights. Recovery is expected in ≤0.1 B tokens; because the +0.02
is paid at t=0 it is inside the normal heal slope and no separate recovery stage is needed.

**γ2 — top-6 live heads → 0.99 (run-2 start, measured +0.106).** Applied to the end-of-run-1 export only
if G2 passes **and** `Δ_ctx ≥ +0.20` at G2. Budget: 0.15 B-token recovery allowance. Rollback: if the
criterion after 2,300 steps of run 2 is not ≤ (pre-γ2 value + 0.03), stop, restore the run-1 export, and
relaunch run 2 without γ2 (the run-2 plan and model dir are unchanged apart from the weights copy).

**Never:** design-formula reset on live heads; raising all heads; opening layers-18/19's 768:1024 gate.

### 4.3 Numerical guardrails (patch P2)

`msr.gamma` is clamped after every optimizer step to `[0.05, 1 − 1e-6]`. Reason: chunkwise kernels use
`γ^C`/`γ^Δ`; `γ>1` overflows at Δ=2048 and `γ=0` produces `log(0)` (the kernel already clamps, but the
parameter must not run away). A callback logs `min/median/max` γ per eval; S1 aborts if the live-head
median falls below 0.98× its step-0 value (proves `--no_decay_1d` is effective).

### 4.4 Measurement of context ("2 k capable" definition)

`Δ_ctx = mean over the last 256 positions of [L(only last 256 tokens) − L(full 2048)]` on the criterion
set; plus the 8-bucket by-position curve; plus a NaN check; plus the last-256 absolute loss. A model is
called **2 k-capable** iff all of: `Δ_ctx ≥ +0.20`; `Δ_ctx ≥ Δ_ctx₀ − 0.02`; last-256 loss improves by
≥0.50 nat; by-position curve's last bucket is not above its first bucket by more than 0.05 nat; no
NaN/Inf at 2048. This is meaningful because the baseline is *not* Δ_ctx=0: it already uses 200+ tokens
of context, so the claim we can honestly make is "improved long-position quality without losing the
long-context advantage", not "context appears from zero".

---

## 5. Data plan

### 5.1 Inventory (measured; train shards only) `[measured]` `logs/repair_v21_planner/data.json`

| source | train tokens | files | share | role |
|---|---:|---:|---:|---|
| chinese_fineweb_edu_v2 | 1,013,826,215 | 20 | zh | main |
| wikipedia_zh | 202,958,320 | 4 | zh | main |
| poetry_zh | 30,418,286 | 1 | zh | trace (capped) |
| **Chinese total** | **1,247,202,821** | 25 | 54.06 % of all | |
| fineweb_edu | 504,765,133 | 10 | en | main |
| cosmopedia | 403,355,751 | 8 | en | main |
| open_web_math | 151,922,835 | 3 | en/math | main |
| **EN/math total** | **1,060,043,719** | 21 | 45.94 % | |
| non-skypile total | **2,307,246,540** | 46 | | training corpus |
| skypile | 504,097,083 | 10 | | **excluded** (licence + it is a held-out shard) |
| val (6 files) | 5,470,698 | 6 | | criterion = 5 non-skypile files = 4,454,400 tokens |

### 5.2 Mixes (built once on the instance with NTFS/ext4 hardlinks; `_FlatStage` globs top-level `*.npy`)

| dir | files | unique tokens | Chinese share | used by |
|---|---|---:|---:|---|
| `data_cache/repair_main` | all 46 non-skypile shards | 2,307,246,540 | 54.06 % | run 1 stages `heal`+`main` |
| `data_cache/repair_anneal` | 25 Chinese shards + fineweb 0000–0001 + cosmopedia 0000–0001 + math 0000 | 1,499,835,100 | **83.16 %** | run 2 stage `anneal` |
| `data_cache/chat_pack_v13` | existing packed dir (269,561×2049 + 833×2049 val) | 552,330,489 | zh chat | run 2 stage `chat_sft` |
| `data_cache/val_pack` | 2,175×2049 int16 + uint8 ones | 4,454,400 | — | fixed val for the whole run |

Because HF's `RandomSampler` samples rows uniformly over the concatenated shard space, **mixing is global
within a stage**: every shard appears with probability proportional to its token count throughout the
stage, which is what the repeated-data evidence requires (a full shuffled pass, not "unique then repeat").

### 5.3 Token budget, passes and Chinese share (arithmetic shown)

| stage | training tokens | mix | Chinese tokens | EN/math tokens |
|---|---:|---|---:|---:|
| A heal (14,000 steps) | 917,504,000 | repair_main | 495,931,900 | 421,572,100 |
| B main (44,000 steps) | 2,883,584,000 | repair_main | 1,558,359,000 | 1,325,225,000 |
| C anneal (22,000 steps) | 1,441,792,000 | repair_anneal | 1,199,026,500 | 242,765,500 |
| D chat (6,000 steps) | 393,216,000 | chat_pack_v13 | (chat) | — |
| **pretrain total (A+B+C)** | **5,242,880,000** | | **3,253,317,400** | **1,989,562,600** |

`[derived]` A+B: 3,801,088,000 × 0.540571; C: 1,441,792,000 × 0.831608.
- Chinese passes **2.61** this round (`3.2533/1.2472`), **3.61 cumulative** with v21's first pass.
- Per source: CFE 2,645 M / 1,013.8 M = **2.61 passes**; wiki 529 M / 203 M = 2.61; poetry 79 M / 30.4 M
  = 2.61; fineweb 905 M / 504.8 M = 1.79; cosmopedia 721 M / 403.4 M = 1.79; math 272 M / 151.9 M = 1.79.
  Cumulative with v21: CFE 3.61, wiki 3.61, English/math 2.79.
- `2.61 ≤ 4` epochs sits inside the repeated-data evidence band (data-constrained scaling,
  <https://arxiv.org/abs/2305.16264>), and the mix never sequences "unique then repeat".
- Poetry is only 2.4 % of Chinese and 0 % of the criterion; it is included at its natural share, not more.
- Chat stage = 0.71 pass over `chat_pack_v13` (no unique-token claim; SFT only, never pretraining mix).

### 5.4 Fresh-data acquisition — evaluated and rejected for the main plan

Money is not the blocker: a no-GPU instance is ¥0.1/h and tokenisation ran at 0.52–1.35 M tok/s in the
v21 builds (`[measured-A]` §4.3), so 1–2 B fresh tokens cost <¥1 of CPU. The rejection is deliberate and
threefold. **(i) Metric:** the success criterion is defined on local sources' val splits; external text
improves generalisation but not the number that gates the decision, while diluting the mix at a fixed
token budget. **(ii) Passes are already inside the evidence band** (2.61 vs ≤4). **(iii) Risk:** v21 lost
days to ten data-pipeline bugs (E09–E14, downloads, corrupt parquet); a 1.5–3 h staging block plus a
retokenisation path with a 20 k BPE that has no code corpus left is the single most likely way to miss
the wall-clock. The acquisition block is kept as **optional A0** (§12 step 2b) and is only permitted if
(a) ≥4 h of wall-clock slack exist before the plan's hard stop, (b) the download rate is measured
≥2 MB/s in the first 10 min, (c) the new shards pass the eos audit, and (d) the fresh share of any mix
is ≤30 %. Its absence changes no gate.

### 5.5 Packing, validation, eos audit, disjointness

- No retokenisation: all pretrain shards are already int16 token ids of the same 20 k BPE.
- `repair_main` / `repair_anneal` are hardlink farms of existing shards — no disk duplication, no
  content change, no rebuild command needed. `gc:false` everywhere (E13).
- `val_pack` build (exact): for each criterion file in sorted order (CFE, cosmo, fineweb, math, wiki),
  `n = len(arr)//2049`, rows `arr[:n*2049].reshape(n,2049)`; concatenate; `val.wcode.npy` = ones uint8.
  This reproduces `eval_holdout.py`'s window arithmetic exactly: tokens = 1,900,544/808,960/1,077,248/
  299,008/368,640 = 4,454,400 and 2,175 windows (928+395+526+146+180) `[derived]`.
- Disjointness: `assert_val_disjoint` (`retnet_hf/train.py:198`) refuses any stage dir equal to the val
  dir; our dirs are all distinct. Additionally the eos audit (below) and the P0 gate re-check that the
  val dir contains exactly 2 files and 2,175 rows.
- **eos audit (before each stage's first step):** sample 1,000 rows = 2,048,000 tokens from the stage dir,
  count token id 1. Pass range **[0.03 %, 0.15 %]**; expected 0.071 % [measured in v21, `docs/02` §3.4].
  Zero → abort stage (data corruption); >0.15 % → warn (duplicate eos).
- `min_shards`: 46 (repair_main), 30 (repair_anneal); stage will not start until met (E13 behaviour).

---

## 6. Training plan

### 6.1 Hardware / systems

2× RTX PRO 6000 (Blackwell, 96 GB each, `SYS` inter-GPU topology = no NVLink) at ¥13.97/h; measured
**1.69 it/s = 110,755.84 tok/s** with 2×batch16×seq2048 = 65,536 tokens/step, `fast_chunkwise`,
`torch.compile(max-autotune-no-cudagraphs)` `[measured, docs/archived 31]`. DDP with
`find_unused_parameters=False` (no parameter is unused after surgery; audit in P0; this is worth +30 %
throughput per docs/31). `adamw_bnb_8bit`, wd 0.1, `--no_decay_1d` (default on), max_grad_norm 1.0,
bf16, fused CE on (`RETNET_FUSED_CE=1`), chunk 128, `mode=chunkwise`, `RETNET_FAST_CHUNKWISE=1`.
Eval: `eval_steps=2000`, `eval_batch_mult=2`, `save_steps=2000`, `save_total_limit=10`, dataloader
workers 0, seed 1234.

### 6.2 Two runs, four stages (single continuous cosine per run; no per-stage warm restarts)

| run | stage | global steps | local steps | tokens | data | peak→end LR | purpose |
|---|---|---:|---:|---:|---|---|---|
| **R1** | A `heal` | 0–14,000 | 14,000 | 0.9175 B | repair_main | 1.0e-4 → 8.2e-5 | recover forgotten in-distribution quality; wake new capacity |
| R1 | B `main` | 14,000–58,000 | 44,000 | 2.8836 B | repair_main | 8.2e-5 → 3.5e-5 | push the criterion down on the natural mix |
| **R2** | C `anneal` | 58,000–80,000 | 22,000 | 1.4418 B | repair_anneal | 3.5e-5 → 1.15e-5 | Chinese-heavy anneal; γ2 already applied at t=0 of R2 |
| R2 | D `chat` | 80,000–86,000 | 6,000 | 0.3932 B | chat_pack_v13 | 1.15e-5 → 1.0e-5 | chat/format recovery; primary deliverable is the C-end checkpoint |

LR schedule: `plan.lr_at` cosine-with-min-lr (same shape as HF `cosine_with_min_lr`): R1 peak 1.0e-4,
min 3.5e-5, warmup 300; R2 peak 3.5e-5, min 1.0e-5, warmup 100. The two runs form one monotone
schedule (R1 ends exactly where R2 starts). Optimizer state is reset once, at the R1→R2 boundary; the
0.02–0.03 nat transient is inside the C slope and is covered by the recovery allowance.

Rationale for the split: (a) it lets γ2 be applied offline between runs (no mid-run weight surgery, no
untested callback), (b) it creates a natural C-end deliverable checkpoint before the chat stage can hurt
held-out, (c) it keeps the number of cold starts at 2 (≈¥5.6), which the budget absorbs.

### 6.3 Checkpoints and selection

- Every 2,000 steps: `checkpoint-N` (model+optimizer+scheduler+rng), last 10 kept.
- **Headline model = the C-end checkpoint** (global 80,000, R2 `checkpoint-22000`), i.e. the last
  pretrain checkpoint, *not* the best-of-N checkpoint. Reason: selecting on the same 5-file set used for
  the claim is optimistic by 0.02–0.04 nat with ~43 evals (`[measured-A]` §6.3); the headline must be
  unbiased.
- Secondary report: best checkpoint by in-training `eval_loss` (val_pack = criterion) with the selection
  caveat stated.
- Chat export = R2 final export (global 86,000). Both exports are kept; chat claims are reported
  separately and the post-chat held-out is measured (must be ≤ C-end + 0.10).
- Exports: `checkpoints/retnet_500m_repair_heldout/` (copy of R2 `checkpoint-22000` cleaned to
  `model.safetensors`+`config.json`) and `checkpoints/retnet_500m_repair_chat/` (R2 root export).
  `verify_export` must print 365 clean keys for both.

### 6.4 Config files (exact, to be written at execution time)

`tasks/repair_v21_r1.json`:
```json
{"name":"repair_v21_r1","model_dir":"checkpoints/repair_v21/revived",
 "output_dir":"checkpoints/repair_v21/run1","plan":"tasks/plan_repair_r1.json",
 "nproc":2,"master_port":29500,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":16,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"eval_batch_mult":2,"save_total_limit":10,"seed":1234,
 "resume":false,"auto_restart_max":0,"restart_wait_min":3}
```
`tasks/plan_repair_r1.json`:
```json
{"plan_version":1,"seq_len":2048,"min_free_gb":25,
 "stages":[{"name":"heal","data_dir":"data_cache/repair_main","mode":"flat","steps":14000,
            "gc":false,"min_shards":46},
           {"name":"main","data_dir":"data_cache/repair_main","mode":"flat","steps":44000,
            "gc":false,"min_shards":46}],
 "lr":{"peak":0.0001,"min":3.5e-05,"warmup":300},
 "save_steps":2000,"eval_steps":2000,"val_dir":"data_cache/val_pack"}
```
`tasks/repair_v21_r2.json`: same as r1 but `model_dir` = `checkpoints/repair_v21/run1`,
`output_dir` = `checkpoints/repair_v21/run2`, `plan` = `tasks/plan_repair_r2.json`.
`tasks/plan_repair_r2.json`: stages `anneal` (22,000 steps, repair_anneal, min_shards 30) and
`chat_sft` (6,000 steps, `data_cache/chat_pack_v13`, `mode":"packed"`); `lr` peak 3.5e-5, min 1e-5,
warmup 100; same val_pack.

### 6.5 Resume semantics

`--resume` finds the latest `checkpoint-*` under `output_dir` and `_sync_resume_state` fixes the HF
batch-size trap `[file] retnet_hf/train.py:122,541`. The plan callback re-applies LR from the plan file
every step, so a resume cannot re-warm the LR (except when `optimizer.pt` is missing — the log prints a
warning `[file] retnet_hf/train.py:184`; in that case resume is refused by the runbook).
Restart protocol: `python run_task.py --ctrl next-checkpoint` (never `taskkill`; `run_task.py` would
auto-restart a killed process, `docs/02` §6). R2 always starts **fresh** from run1's root export, never
`--resume` from R1's checkpoints.

---

## 7. Budget table (¥, tokens, GPU-hours; total ≤ ¥250)

Constants: price ¥13.97/h `[file AGENTS.md]`; throughput 110,755.84 tok/s `[measured]`;
**pure ¥35.0370/1B, with 10 % overhead ¥38.5407/1B, 1,000 steps ¥2.5258** `[derived]`
(13.97×1e9/(110,755.84×3600)=35.0370; ×1.1). One step = 65,536 tokens = 0.591716 s `[derived]`.

| line | steps | tokens | GPU-h (incl. 10 %) | ¥ | notes |
|---|---:|---:|---:|---:|---|
| R1-A heal | 14,000 | 0.9175 B | 2.301 | 32.15 | repair_main, LR 1.0e-4 |
| R1-B main | 44,000 | 2.8836 B | 7.232 | 101.03 | repair_main |
| R2-C anneal | 22,000 | 1.4418 B | 3.616 | 50.51 | repair_anneal |
| R2-D chat | 6,000 | 0.3932 B | 0.986 | 13.78 | chat_pack_v13 |
| **training subtotal** | **86,000** | **5.6361 B** | **14.136** | **197.47** | pure + 10 % → 217.22 |
| training with 10 % overhead | | | 15.550 | **217.22** | 197.47×1.1 |
| P0: baseline eval ×2 models + probes + surgery/audit | — | 4.46 M×2 eval | 0.40 | 5.59 | §12 step 4 |
| boundary probes ×3 (G1/G2/G3: per-file + Δ_ctx + by-position) | — | 0.35 h | 0.35 | 4.89 | offline eval |
| final: per-file eval ×2 exports, chat-val, export+verify | — | — | 0.20 | 2.79 | §12 step 7 |
| data staging on no-GPU instance (2 h @ ¥0.1/h) | — | — | (0.2 ¥) | 0.50 | upload/verify/hardlinks |
| restart/compile reserve (2 cold starts, 2 resumes) | — | — | 0.30 | 4.19 | bounded by S5 |
| **total committed** | | | **16.80** | **234.88** | |
| contingency (held until gates pass) | | | 1.08 | **15.12** | hard stop at ¥250 |
| GLA pilot (only if §10 GO; paid from contingency) | 3,052 | 0.20 B | 0.57 | 8.00 | max draw; NO-GO default |

Arithmetic checks: 86,000×2.5258/1000 = 217.22 ✓; 0.9175+2.8836+1.4418+0.3932 = 5.6361 B ✓;
5.6361×38.5407 = 217.22 ✓; 217.22+17.66 = 234.88 ✓; 234.88+15.12 = 250.00 ✓.
Wall clock ≈ 2 h staging + 15.55 h training + 0.95 h measurement/restart ≈ **18.5 h** GPU-billed
instance time (16.8 h) plus staging. The remote rental is hourly; the plan needs a **19 h** window.

---

## 8. Gates and stop rules (numeric, measurable, with actions)

All gates are evaluated with the fixed fast-chunkwise evaluator (`scripts/eval_holdout.py` + patch P1)
on the criterion set; gates G1–G3 also read the in-training `eval_loss` on `val_pack`, which is the same
4,454,400 tokens by construction (§5.5).

### 8.1 P0 — before any training step (≈40 min, ¥5.6)

| # | check | pass condition | fail action |
|---|---|---|---|
| G0.1 | instance/price | 2× PRO 6000 visible, no foreign process, ≤¥14.02/h | stop, re-book |
| G0.2 | data staged | repair_main=46 shards, repair_anneal=30, chat_pack_v13 present, val_pack 2 files/2,175 rows | upload missing (§12 step 2); do not start until complete |
| G0.3 | **surgery identity** | `max|Δlogits| == 0.0` and `|Δloss| < 1e-6` (fp32, real tokens) | refuse to run; re-derive surgery |
| G0.4 | **gradient coverage** | 5 AdamW steps on real tokens: zero-grad params = 0 by step 5; live = 504,179,896/504,179,896 | refuse; the recipe is wrong |
| G0.5 | preflight | `live ratio > 99 %`; `min γ > 0.05`; `median live γ ≥ 0.60` | refuse |
| G0.6 | **baseline re-measure** | v21_export criterion = 3.5023 ± 0.02; per-file within ±0.02 of Lead's; `Δ_ctx₀ ≥ +0.15`; `B_last` recorded | if outside: re-derive criterion with printed formula; escalate to Lead before spending |
| G0.7 | throughput | 100 measured steps: ≥1.60 it/s | 1.45–1.60 → re-plan tokens: drop D, cut C to 16,000, keep total ≤¥230; <1.45 → stop |
| G0.8 | es/os + audit | eos rate on 1,000 rows in [0.03 %, 0.15 %]; zero-grad audit logged | abort stage |

### 8.2 G1 — end of heal (step 14,000, ≈0.92 B, spend ≈¥32)

- `criterion ≤ 3.20` (slope ≥0.33 nat/B; v21's demonstrated heal slope was 0.775 nat/B, so this is a
  2.3× allowance) **and** live ratio ≥0.999 **and** train−val gap ≤0.60 **and** `Δ_ctx ≥ +0.15`.
- 3.20 < value ≤ 3.35 → continue but flag; cut D stage and C to 16,000 steps at the R2 planning step
  (saves ¥20.7 for recovery elsewhere); require G2 to be hit.
- > 3.35 → **stop**: the heal is not working. Consume S5 graceful stop, evaluate best checkpoint, and
  switch to the minimal deliverable (§8.6). Do not throw the remaining budget at it.

### 8.3 G2 — end of main (step 58,000, ≈3.80 B, spend ≈¥146)

- `criterion ≤ 2.95` **and** held-out not worse than G1 by any file by >0.10 **and** `Δ_ctx ≥ +0.20`.
- 2.95–3.10 → continue, **skip γ2**, keep C+D but re-target to T2 (≤3.10); report the central estimate
  honestly.
- > 3.10 → stop run 1, skip run 2, minimal deliverable (≤3.10 is already unreachable if the trend is
  worse; export the best checkpoint and stop spending).

### 8.4 G3 — end of anneal (step 80,000, ≈5.24 B, spend ≈¥219)

- T1 if `criterion ≤ 2.85`; stretch if ≤2.70; acceptable/minimal if ≤3.10. Δ_ctx/last-256/shape checks
  as §4.4.
- If the criterion is >3.10: do **not** run D; export the best checkpoint as the minimal deliverable and
  stop.
- If T1 or T2 reached: run D (¥13.8) and report both exports (headline = C-end).

### 8.5 G4 — after chat (step 86,000)

- chat-val ≤2.60 (stretch ≤2.30) **and** post-D criterion ≤ C-end + 0.10.
- If post-D criterion degrades >0.10: headline stays the C-end export; chat export is labelled "chat
  variant"; no rerun (the money is spent).

### 8.6 Stop rules (checked every 200 steps by the watchdog; exact `if` lines)

```
S1 gamma decayed:  step in (500, 2000) and median(live gamma) < 0.98 * median_at_step0
                   -> abort: --no_decay_1d ineffective (code error). Do not resume.
S2 divergence:     any eval NaN/Inf, or criterion eval > best_eval + 1.0
                   -> ctrl next-checkpoint; restore best; abort run.
S3 liveness:       live_ratio < 0.999 at any eval  OR  train_loss_200 < criterion_eval - 0.60
                   -> stop graceful; audit (memorisation / data leak / weight death).
S4 stall/regress:  two consecutive evals both > best + 0.05 -> ctrl next-checkpoint, restore best.ckpt,
                   abort run; do not spend on a new plan without a written reason.
S5 budget:         cumulative spend >= 236.0 CNY  OR  GPU wall >= 17.2 h  OR  R2 local step >= 28,000
                   -> ctrl next-checkpoint; graceful stop after save.
S6 OOM:            OOM at batch 16 -> 12 (steps ×16/12), then 8 (steps ×12/8), restart from last ckpt;
                   never lower seq_len (2048 is the criterion). batch 8 OOM -> stop, restore best.
S7 plan integrity: plan parse error, or total_steps decreased without a written E18 reason
                   -> stop graceful.
S8 data:           eos rate 0, shard count below min_shards for >200 steps, or any stage dir == val dir
                   -> stop; fix data; do not train through it.
```
Budget arithmetic for S5: committed ¥234.9 + the last checkpoint-to-stop overrun (≤2,000 steps = ¥5.1)
= ¥240.0 < ¥250 ✓.

### 8.7 Minimal deliverable (valid if any gate fails; T2 threshold ≤3.10)

1. `checkpoints/repair_v21/revived` — the function-preserving revived 504 M checkpoint, with the
   identity/gradient audit record (this alone satisfies mission item 1).
2. The best checkpoint reached, exported and `verify_export`-clean, evaluated on all 5 files + probes
   (whatever its number; report honestly). Any checkpoint with criterion ≤ 3.10 counts as the T2
   deliverable; the 3.2659 old criterion is beaten by construction if T2 holds.
3. The patched evaluator (`--by-position`, `--ctx-ablation`, fast path), the surgery script + tests,
   and the measured slope table (criterion vs tokens at G1/G2/G3).
4. This plan + the P0/G tables filled with measured values.

---

## 9. Risk register (probability × impact, mitigation, trigger)

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | data missing on the retained instance disk; upload slow | 0.30 | high (delay) | start no-GPU instance first, check `ls data_cache/pretrain_v2 | wc -l`; upload only if missing (8.5 GB); hardlink mixes | repair_main <46 shards |
| R2 | throughput < 1.69 it/s (compile/autotune, DDP) | 0.30 | med (fewer tokens) | P0 100-step measurement; S6-style token re-plan; drop D first, then trim C | G0.7 |
| R3 | **revival hurts**: heal stage slower than keep-dead | 0.25 | med | identity + grad audit prove neutrality at step 0; G1 has a 2.3× slope allowance; fallback = re-launch R1 from `v21_export` unrevived with the remaining budget (heal already paid) | G1 > 3.35 |
| R4 | catastrophic forgetting returns (mix/anneal wrong) | 0.15 | high | no code-only phase; Chinese-heavy anneal; S3/S4 rules; headline = last pretrain ckpt | S3/S4 |
| R5 | γ1/γ2 cause irrecoverable spike | 0.20 | med | +0.02/+0.106 measured costs; γ2 behind G2; recovery allowance 0.15 B; rollback = run1 export | recovery gate §4.2 |
| R6 | baseline is not comparable (eval path) | 0.10 | high | Lead re-measured 3.5023 exactly; P0 re-measures with the same script; gates are deltas vs P0 | G0.6 |
| R7 | selection/eval noise inflates the claim | 0.30 | med | headline = last checkpoint; margins ≥0.03–0.05; report per-file | any claim <0.03 |
| R8 | export/compile-prefix bug corrupts checkpoints | 0.10 | high | `verify_export` at both run ends; `scripts/strip_compile_prefix.py` if needed; P0 loads the export | 365 keys / `_orig_mod.` |
| R9 | DDP / plan-callback bugs (stage switch, LR) | 0.20 | med | 100-step smoke before commitment; `--dry` config validation; P0 prints plan stages/lr | smoke |
| R10 | billing overshoot / instance preemption | 0.15 | high | S5 hard stop at ¥236; ctrl next-checkpoint; resume discipline; 2-run structure limits loss to one run | S5 |
| R11 | repeated-data overfit to val (2.61 passes, criterion on same sources) | 0.30 | med | global random mixing; train−val gap monitor; S3; report passes honestly | gap >0.6 |
| R12 | GLA pilot destabilises / slows training | 0.60 | low | default NO-GO; §10 conditions; separate export | §10 |
| R13 | chat stage degrades held-out | 0.40 | low | D evaluated separately; C-end checkpoint is the headline; rollback trivial | G4 |

---

## 10. GLA annex (optional; go/no-go protects the main goal)

**Definition.** Full GLA = per-key-channel log decay `g_t ∈ R^{d_k}` (input-independent variant):
`S_t = diag(exp(g)) S_{t-1} + k_t v_tᵀ`. The defensible variant for this repo is **grouped GLA**:
per-head key channels partitioned into G=8 groups of `d_k/G = 8` channels, one learned log-decay per
group. Params: 22 heads × 8 groups × 20 layers = **3,520** (0.0007 % of the model; full per-channel would
be 28,160 = 0.0056 %). The scalar-γ path is the special case where all groups of a head share one value.

**Function-preserving conversion.** `g[h,grp] ← log(γ_h)` for every group. The kernel then computes
`exp(g·Δ)` per group; with equal groups this equals `γ_h^Δ` up to fp32 rounding. Test: converted model vs
original `max|Δlogits| ≤ 1e-4` (fp32, 128 real tokens) — the conversion is a reparameterisation, not a
reset. `msr.gamma` is kept (used by the scalar fallback and by the recurrent path until the kernel covers
it).

**Kernel.** New branch in `retnet_hf/retention_fast.py::chunkwise_batched`:
- intra-chunk: per-group causal mask `[B,H,G,C,C]` built as `exp(Gcum_i − Gcum_j)` (both indices from the
  same cumsum, hence ≤1 — no overflow), scores accumulated per group: `Σ_g einsum(q_g, k_g) ⊙ mask_g`;
- inter-chunk state: per-key-channel decay `exp(g·C)` broadcast over the `vd` axis; scan formula
  unchanged otherwise.
- Cost estimate: the inner `q@kᵀ` matmul is unchanged; added work = 22×8×128×128 elementwise + exps per
  layer (≈2.9 M exps/layer/micro-batch) ≈ 1–4 % of the layer's MACs → expected step-time penalty
  **5–20 %** `[assumption]`. Must be measured, not assumed.

**Cost if GO.** 0.20 B-token pilot = 3,052 steps ≈ ¥7.0 + one eval ≈ ¥0.9 → **¥8.0**, paid from
contingency. Separate export; the main checkpoint is not modified.

**Go/no-go (all six required).**
1. Main goal **T1 or T2** met at G3; 2. remaining contingency ≥ ¥20 at G3; 3. conversion identity test
   passes (`max|Δlogits| ≤ 1e-4`); 4. step-time penalty measured on the 2-card instance ≤ **15 %**;
   5. pilot's criterion at 0.20 B ≤ pre-conversion value + 0.05; 6. Δ_ctx after the pilot > baseline.
Any failure → **NO-GO**, write why, keep the ¥8 in contingency. Default expectation: **NO-GO** (we
have no evidence that per-channel gating buys loss at this scale, and the kernel risk is real).

---

## 11. Local verification actually executed (RTX 3070 free for this, CPU for the rest; no cloud spend)

### 11.1 Tensor inventory — `python scripts/repair/plan_analyze.py tensors --ckpt checkpoints/retnet_500m_v21_export > logs/repair_v21_planner/tensors.json`

```
total_params 504179896  nonzero 165983160  ratio 0.32921   keys 365
L0  q/k out rows 0:767, in cols 0:767; v/g out 0:1535, in 0:767; out_proj out 0:767, in 0:1535;
    ffn.0 out 0:1535 in 0:767; ffn.2 out 0:767 in 0:1535; norm1/2 gamma_new nonzero 0/640
L17 same as L0
L18 q/k out 0:1023 in 0:1023; v/g out 0:2047 in 0:1023; out_proj out 0:767 in 0:2047;
    ffn.0 out 0:2047 in 0:1023; ffn.2 out 0:767 in 0:2047
L19 same as L18
```
Note `out_proj`/`ffn.2` output rows are **768 in layers 18/19 as well** (BRIEF F2's "1024" is wrong).
Growth-affine check: **only 4 of 82 non-zero** — `beta_new[0:256]` of L18/19 norm1/norm2
(absmax 0.02872 / 0.25161 / 0.04115 / 0.20991). `final_norm.gamma_new` = 0, `beta_new` = 0.
Gamma: live per-layer values are heterogeneous (e.g. L0 = [0.109, 0.226, 0.664, 0.768, 0.918, 0.600,
0.682, 0.726, 0.886, 0.555, 0.763, 0.956]); dead heads are exactly 0.175451–0.175453 (h12–15) and
0.213622 (h16–21) across all 20 layers — pure weight decay, no gradient.

### 11.2 Data inventory — `python scripts/repair/plan_analyze.py data --dir data_cache/pretrain_v2`

62 `.npy` files sum to 2,816,814,321 tokens including val; 56 training shards = **2,811,343,623**
(non-skypile 2,307,246,540 : CFE 1,013,826,215 + wiki 202,958,320 + poetry 30,418,286 + fineweb
504,765,133 + cosmopedia 403,355,751 + math 151,922,835; skypile 504,097,083); 6 val files = 5,470,698.
Criterion 5 files → 4,454,400 tokens (window arithmetic §5.5).

### 11.3 Surgery build — `python scripts/repair/plan_surgery.py --dst logs/repair_v21_planner/revived --gamma-heads design --gamma-live keep --seed 1234`

```
params: total 504,179,896  nonzero 296,510,377 (58.81 %)  new_rows_filled 117,702,656
embedding: live cols 768, filled 12,800,000
L0:  in=768  qk=768  vg=1536  ffn=1536  resid=768  new_rows=640  std_q=0.019558
L17: in=768  qk=768  vg=1536  ffn=1536  resid=768  new_rows=640  std_q=0.020435
L18: in=1024 qk=1024 vg=2048  ffn=2048  resid=768  new_rows=384  std_q=0.019421
L19: in=1024 qk=1024 vg=2048  ffn=2048  resid=768  new_rows=384  std_q=0.019617
```
NB this is the *state immediately after surgery* (58.81 % non-zero by design — the read-side columns must
start at zero); it is not the training state. In-training liveness is measured after steps 1–5.

### 11.4 Step-0 identity — `python scripts/repair/plan_verify.py identity --seq 256 --device cpu`

```
[data] chinese_fineweb_edu_v2 seq=256
[orig]    loss=3.80711126
[revived] loss=3.80711126
[identity] max|dlogits|=0.000000e+00  mean|0.000000e+00  |dloss|=0.000e+00
```
The same test on the Lead's first recipe (which zeroed `beta_new`) gives `max|Δlogits| = 6.93`,
`|Δloss| = 0.1158` — the test has teeth.

### 11.5 5-step gradient audit — `python scripts/repair/plan_verify.py audit --seq 128 --steps 5 --lr 1e-4 --device cpu`

```
step 1: loss=3.859581 grad_none=0 grad_zero=72  grad_nan=0 gnorm=25.371 nonzero=296,510,377/504,179,896
step 2: loss=2.273326 grad_none=0 grad_zero=0   grad_nan=0 gnorm=44.268 nonzero=411,331,753/504,179,896
step 3: loss=1.205938 grad_none=0 grad_zero=0   grad_nan=0 gnorm=18.215 nonzero=504,179,896/504,179,896
step 5: loss=0.062665 grad_none=0 grad_zero=0   grad_nan=0 gnorm=3.614  nonzero=504,179,896/504,179,896
zero-grad survivors after 5 steps: 0
```
The 72 step-1 zero-grad parameters are exactly the growth-affine gates (2 norm gates × 2 norms × 18
layers, plus L18/19's partially-gated ones) — expected; they are non-zero-grad from step 2. The loss
collapse to 0.06 is single-batch overfit of an audit probe, not a training signal.

### 11.6 Gamma dose–response (independent replication) — `python scripts/repair/plan_verify.py gammasweep --device cuda --seq 512 --n-win 16`

Sample: first 16×512 tokens of each criterion file (40,960 tokens/config, equal windows; baseline 3.4449).

| variant | weighted loss | Δ |
|---|---:|---:|
| keep (v21 γ) | 3.44493 | — |
| ep3 per-head γ restored | 3.47625 | +0.03132 |
| design formula (all heads) | 5.04696 | +1.60203 |
| capped log-spaced, half-life 4…8192 | 4.15313 | +0.70819 |
| all γ → 1−(1−γ)/2 | 4.30515 | +0.86022 |
| all γ → 1−(1−γ)/0.3 | 5.04727 | +1.60234 |

Direction and magnitude agree with the Lead's 30,720-token sweep (§4.1): selective/cheap yes, global no.

### 11.7 Context probe — `python scripts/repair/plan_verify.py ctxprobe --device cuda --n-win 4 --vals chinese_fineweb_edu_v2,wikipedia_zh`

```
CFE:  L2048=4.0484  L(last256|ctx256)=4.1805  delta_ctx=+0.23852
      by-pos [4.085, 4.055, 4.193, 4.073, 4.166, 3.849, 4.023, 3.942]
wiki: L2048=3.7887  L(last256|ctx256)=3.9644  delta_ctx=+0.20225
      by-pos [3.798, 3.801, 3.817, 3.777, 3.892, 3.841, 3.622, 3.762]
```
So the baseline `Δ_ctx` is **+0.20 to +0.24**, not 0 (Leads' independent 30,720-token measurement:
+0.2038). Any plan that claims to *create* context use from zero is contradicted by this.

### 11.8 What I did not measure locally and how execution resolves it (first hour)

- throughput of the revived model on 2× PRO 6000 (P0 100 steps, G0.7);
- full-criterion baseline (Lead measured it; P0 re-measures in place, G0.6);
- the exact +0.02/γ1 recovery curve (measured at G1, 14,000 steps);
- eos rates on the mix dirs (P0 audit, G0.8);
- GLA kernel throughput (only if §10 GO).

---

## 12. Execution runbook (cold, off instance → finished exports)

Paths: local repo `E:\Workspaces\RetNet`; remote `/root/autodl-tmp/RetNet` (v21's working dir).
Instance: 2× RTX PRO 6000, image that ran v21. All commands are Linux on the remote unless marked `PS`.

**Step 0 — local, free.** `python -m pytest tests -q` (must be green before any change); copy
`scripts/repair/plan_*.py`, `docs/plans/repair_v21/` and the patch files to the remote (step 2).

**Step 1 — start the instance WITHOUT GPU (¥0.1/h).**
```
nvidia-smi  # expect "No devices were found" on the CPU start-up
df -h /root/autodl-tmp; ls /root/autodl-tmp/RetNet
ls /root/autodl-tmp/RetNet/data_cache/pretrain_v2/*.npy | wc -l        # want 62
ls /root/autodl-tmp/RetNet/data_cache/chat_pack_v13/                  # train.ids.npy, val.ids.npy...
ls /root/autodl-tmp/RetNet/checkpoints/retnet_500m_v21_export/        # config.json, model.safetensors
```
If any missing, from `PS`:
```
scp -r E:\Workspaces\RetNet\data_cache\pretrain_v2 autodl6000:/root/autodl-tmp/RetNet/data_cache/
scp -r E:\Workspaces\RetNet\data_cache\chat_pack_v13 autodl6000:/root/autodl-tmp/RetNet/data_cache/
scp -r E:\Workspaces\RetNet\checkpoints\retnet_500m_v21_export autodl6000:/root/autodl-tmp/RetNet/checkpoints/
```
Upload code/deliverables:
```
scp -r scripts retnet_hf tasks docs/plans autodl6000:/root/autodl-tmp/RetNet/
```
**Step 2 — build data (CPU, free).**
```
cd /root/autodl-tmp/RetNet
python scripts/repair/plan_build_data.py --mode mixes   # hardlinks repair_main / repair_anneal
python scripts/repair/plan_build_data.py --mode valpack # data_cache/val_pack (2,175×2049)
python scripts/repair/plan_build_data.py --mode audit   # eos audit + shard/row counts
```
Expected: repair_main 46 shards / 2,307,246,540 tok; repair_anneal 30 shards / 1,499,835,100 tok;
val_pack `val.ids.npy (2175, 2049) int16`, `val.wcode.npy (2175, 2049) uint8`.
*(2b optional A0 acquisition — only under the four §5.4 conditions; otherwise skip.)*

**Step 3 — switch the instance to GPU billing; P0 gates.**
```
nvidia-smi                       # 2× RTX PRO 6000, >=95 GB free each
export RETNET_FAST_CHUNKWISE=1 RETNET_FUSED_CE=1
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
    --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python scripts/repair/plan_verify.py identity --orig checkpoints/retnet_500m_v21_export \
    --revived checkpoints/repair_v21/revived --seq 512 --device cuda
python scripts/repair/plan_verify.py audit --revived checkpoints/repair_v21/revived \
    --seq 128 --steps 5 --lr 1e-4 --device cuda
python scripts/eval_holdout.py --model checkpoints/retnet_500m_v21_export --tag p0_base \
    --seq-len 2048 --chunk-size 128 --batch 4          # must print 3.5023 +-0.02
python scripts/repair/plan_verify.py ctxprobe --model checkpoints/retnet_500m_v21_export \
    --device cuda --n-win 4 --out logs/p0_ctx.json     # B_last, delta_ctx0, by-position
# gamma1: raise the top-4 live heads per layer to 0.98 (forward changes by the measured +0.02)
python scripts/repair/plan_surgery.py --src checkpoints/repair_v21/revived \
    --dst checkpoints/repair_v21/revived_g1 --gamma-only --gamma-top top4:0.98
```
(γ1 is a deliberate, measured function change, not part of the identity claim: the identity test runs on
`revived`; the γ1 cost is confirmed with `ctxprobe`/`eval_holdout` on `revived_g1` and must be ≈+0.02.)

**Step 4 — launch run 1.**
```
export RETNET_FAST_CHUNKWISE=1 RETNET_FUSED_CE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
nohup python run_task.py --config tasks/repair_v21_r1.json > logs/run1.out 2>&1 &
sleep 300; tail -40 logs/run1.out       # [preflight] live ratio >99 %, gamma min>0, chunkwise=batched
python run_task.py --config tasks/repair_v21_r1.json --status
# measure 100 steps by hand: (step_delta)/(elapsed s) -> it/s; G0.7
```
Expected first lines: `[plan] 载入 ... 2 段，合计 58000 步`; `[preflight] live params
504,179,896/504,179,896 = 100.00 %`; `chunkwise kernel: batched (FAST_CHUNKWISE=1)`.

**Step 5 — G1/G2 gates (offline, at steps 14,000 and 58,000).** Watch `--monitor`; at the boundary run:
```
python scripts/eval_holdout.py --model checkpoints/repair_v21/run1/checkpoint-14000 --tag g1 \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
python scripts/eval_holdout.py --model checkpoints/repair_v21/run1/checkpoint-58000 --tag g2 \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
```
Apply §8.2/§8.3 decisions. If G2 passes and Δ_ctx≥0.20: build run 2's start model:
```
python scripts/repair/plan_surgery.py --src checkpoints/repair_v21/run1 \
    --dst checkpoints/repair_v21/run2_start --gamma-only --gamma-top top6:0.99   # γ2, measured +0.106
```

**Step 6 — launch run 2** (`model_dir` in `tasks/repair_v21_r2.json` = `checkpoints/repair_v21/run2_start`):
```
nohup python run_task.py --config tasks/repair_v21_r2.json > logs/run2.out 2>&1 &
# recovery gate after 2,300 local steps: eval_loss(criterion) must be <= pre-γ2 value + 0.03
# at local step 22,000 (global 80,000) -> G3 -> stop before chat or continue
python run_task.py --ctrl next-checkpoint     # graceful stop for an offline gate check
python run_task.py --config tasks/repair_v21_r2.json --resume   # continue if the save happened
```
At local step 22,000: `python run_task.py --ctrl next-checkpoint`, wait for save, then run G3
(§8.4), copy the C-end checkpoint to `checkpoints/retnet_500m_repair_heldout`, then resume to run D.

**Step 7 — final measurement and exports.**
```
python scripts/eval_holdout.py --model checkpoints/retnet_500m_repair_heldout --tag final_heldout \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
python scripts/eval_holdout.py --model checkpoints/repair_v21/run2 --tag final_chat \
    --seq-len 2048 --chunk-size 128 --batch 4
python scripts/eval_chat.py --model checkpoints/repair_v21/run2 --tag final_chat_val
python -c "import json,struct;h=json.load(open('checkpoints/retnet_500m_repair_heldout/model.safetensors','rb').read(8))" # verify_export already ran in train.py
grep -c "_orig_mod." <(python - <<'PY'
import json,struct
p='checkpoints/retnet_500m_repair_heldout/model.safetensors'
with open(p,'rb') as f: n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
print([k for k in h if k!='__metadata__'])
PY
)   # expect 0 matches / 365 keys
```
Stop the instance (`shutdown` / autoDL console). Do not leave it billing.

**Step 8 — write the result table** into `docs/plans/repair_v21/RESULT.md` (Lead owns FINAL_*.md):
per-file losses, criterion, Δ_ctx, last-256, liveness, γ stats, chat-val, spend.

---

## 13. Rejected alternatives (with the arithmetic that rejects them)

1. **Shrink to the 166 M live core.** 166.0/504.2 = 32.92 % of FLOPs → ¥35.037×0.3292 = ¥11.53/1B →
   ¥250 buys ≈21.7 B tokens. Chinchilla fit (A=406.4, α=0.34; B=410.7, β=0.28; E=1.69):
   revive-504 M at 6.49 B → 1.69+406.4/504.2^0.34+410.7/6.49^0.28 = **2.872**;
   shrink-166 M at 21.7 B → 1.69+406.4/166^0.34+410.7/21.7^0.28 = **2.880** → a tie, so scaling laws
   do not favour shrinking. Against it: mission item 1 requires all 504 M used; a mixed-width model class
   (18×d768 + 2×input-d1024/H16) does not exist in the repo; and the 338 M zero weights are an exact
   crop, so the "retrain" would start from the same 166 M function anyway. Rejected.
2. **Keep-dead (no revival).** Same ¥/token (the shell's FLOPs are paid either way), zero upside, and the
   mission's item 1 fails. Revival is function-preserving, costs one `eval` of risk, and is measured to be
   neutral at step 0. Strictly dominated. Rejected.
3. **Aggressive revival (open layers-18/19's trained 768:1024 gates at t=0).** Measured +0.224 nat step-0
   cost and Δ_ctx unchanged (+0.2063 vs +0.2038). Recovery at a late 0.05 nat/B slope needs 4.5 B tokens
   ≈ ¥160. Rejected; the block stays closed.
4. **Design-formula γ reset for live heads.** +1.60 `[measured]` / +2.0–2.6 `[measured-Lead]` nat at step
   0; at 0.05–0.1 nat/B that is 16–50 B tokens of recovery, i.e. 2–6× the entire budget. Rejected.
5. **Fresh data acquisition in the main plan.** See §5.4: money is cheap, but the criterion is on local
   sources, passes are already safe (2.61), and the pipeline risk is documented (10 bugs in v21). Kept as
   optional A0 with conditions; absence changes no gate.
6. **Full GLA as a main goal.** No measured quality benefit at this scale; kernel throughput risk 5–20 %;
   converting mid-run would invalidate the checkpoint line. Deferred to §10 stretch. Rejected for the main
   budget.
7. **Context training at seq 4096/16384.** The criterion is 2048; the 16 k attempt failed on compile time
   (`docs/32` §4); chunk count doubles → VRAM/compile risk; no measured benefit on the criterion. Rejected.
8. **Multiple warm-restart legs (the ep1/ep2/ep3 pattern).** Each leg restarts a full cosine: measured
   +0.076 / +0.131 nat regression at the start of ep2/ep3 (`README.md` Training). Our two-run split ends
   R1 exactly at R2's peak LR and uses a 100-step warmup, so the reset is ≤0.03 nat. Rejected for the
   general case, used only for the γ2 boundary.
9. **Choosing the best checkpoint on the criterion as headline.** Selection bias ≈0.02–0.04 nat at ~43
   evals `[measured-A]` §6.3. Headline = last pretrain checkpoint; best-of-N secondary. Rejected as the
   headline.
10. **Narrow "all-params non-zero" claim by leaving read-side columns at zero.** The mission asks that the
    model *use* 504 M params, not that 504 M entries are non-zero at step 0; the plan's criterion is
    non-zero **and** gradient-covered by step 5 (measured 100 % at step 3). Rejected as a shortcut.

---

## 14. Residual uncertainties and how the first hour resolves them

| # | uncertainty | what resolves it (first hour) | if it breaks |
|---|---|---|---|
| U1 | data retained on the instance disk / upload bandwidth | step 1 `ls` + 10-min transfer sample | upload from local; budget ¥0.5 + 1–3 h |
| U2 | throughput on the revived model (1.69 it/s assumption) | P0 100 steps | G0.7 re-plan (drop D, trim C) |
| U3 | the criterion baseline on the instance's code version | P0 re-measure | if ≠3.5023±0.02 → re-derive thresholds from the printed formula and escalate |
| U4 | heal slope (0.33 nat/B gate is a 2.3× allowance) | G1 at 14,000 steps | fallback R1-unrevived or stop (§8.2) |
| U5 | whether new long-decay heads actually help Δ_ctx | G2/G3 probes | if Δ_ctx < +0.20, γ2 is skipped and the context claim is downgraded to "maintained" |
| U6 | eos/boundary quality of the mixes | P0 audit | rebuild mix set; no token changes |
| U7 | chat-val recovery with 0.393 B | G4 | report both exports; chat claim downgraded |
| U8 | GLA kernel penalty | only if §10 GO | default NO-GO, ¥0 spent |
| U9 | instance preemption / price drift | S5 + price check at P0 | stop at a checkpoint; resume later from the last checkpoint |
| U10 | selection noise on the headline (last checkpoint) | reporting rule fixed in advance | no post-hoc change of the headline |

---

### Appendix A — patches required before execution (exact, small)

**P1 `scripts/eval_holdout.py`**: (a) at module import (before `from retnet_hf import ...`):
`os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")`; (b) add `--by-position` (8 position buckets) and
`--ctx-ablation` (second pass on the last 256 tokens, report `last256_loss`, `delta_ctx`); (c) add
`--files` subset and `--rows {all,even,odd}` for a select/report split; (d) append `per_file` entries
with `delta_ctx`/by-position to `logs/holdout_eval.jsonl` and print `live_ratio`. ~60 lines.

**P2 `retnet_hf/train.py`**: a `GammaGuard(TrainerCallback)` after `trainer` construction:
`on_step_end`: clamp every `msr.gamma` to `[0.05, 1-1e-6]`; `on_evaluate`: log `gamma min/median/max` for
live heads (live = first 12/16 heads per layer) and `live_ratio`. ~25 lines. (Guardrail, not a behavior
change on a healthy run.)

**P3 `retnet_hf/train.py`**: a `GradAudit(TrainerCallback)` that at step 1 and step 5 computes
`max|grad|==0` per parameter and prints/aborts if any 2-D parameter still has zero grad. This is E07's
missing measurement. ~20 lines.

**P4 `retnet_hf/plan.py`** (only if γ2 is later moved in-run): a `gamma_edits` list in the plan JSON,
applied at stage start by `_sync_stage` (absolute target values → idempotent on replay). Not needed for
v1 because the two-run structure applies γ2 offline; listed for completeness.

**P5 `scripts/repair/plan_build_data.py`** (delivered with this plan): `--mode mixes` (hardlinks),
`--mode valpack` (§5.5), `--mode audit` (eos rate, shard counts, token sums).
