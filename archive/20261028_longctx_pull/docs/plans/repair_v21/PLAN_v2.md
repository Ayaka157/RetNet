# PLAN_v2 — repair `v21_export` into an all-parameter, 2 k-context,
held-out-improved 0.5B model

Planner revision 2, 2026-10-25 02:5x Asia/Shanghai. `PLAN_v1.md` is kept unchanged on disk.
This revision applies the Lead's pre-audit (L1–L9) and the numeric corrections:
(a) the revived checkpoint is **not** passed through a woken-weight hack — the trainer preflight is
patched to validate a **surgery manifest** (Lead point L7, Reviewer B B3), keeping the exact function;
(b) a **P0.5 A/B revival gate at 0.1 B tokens** is added (Lead evidence: a 0.82 M-token transient of
+0.083 nat against revival), funded by trimming stage B 44,000 → 42,000 steps;
(c) γ1 is actually used (`model_dir = revived_g1`), the γ-only edit mode now exists and is tested;
(d) eos audit uses id **2**; (e) the budget table sums exactly to ¥250.00; (f) disk plan with
`save_total_limit=4` and measured checkpoint size; (g) tiered context criteria (C-min / C-T1);
(h) the GLA annex stops calling a static gated variant "full GLA" and states the additional goal is
not met within ¥250; (i) liveness stated as ≥99.9999 % / 0 zero-grad, not exactly 100.0000 %; (j) a **per-slab** gradient
audit (head slabs, 768:1024 / 1024:1408 write slabs, ffn-row slabs) is required at step 5 and at the
first eval because a per-tensor audit passes even when a 2.1 M-parameter slab is inert (Reviewer A).

---

---

## 0. Executive summary (the recommended plan in ten lines)

1. **Do not shrink, do not re-anchor the baseline.** `v21_export` reproduces **3.5023** exactly on the
   4,454,400-token criterion with `RETNET_FAST_CHUNKWISE=1` `[measured-Lead]`; that is the number to beat.
2. **Revive all 504,179,896 parameters** with the fixed-growth recipe (write-side rows random with
   matched std, read-side columns exactly zero, middle `gamma_new=1` only over provably-zero residual
   channels, `final_norm.gamma_new=0`, embedding new cols `N(0,0.02)`, **`beta_new` preserved**).
   Step-0 logits are **bit-identical** (`max|Δlogits| = 0.000000e+00`, `|Δloss| = 0.000` `[measured]`).
   The post-surgery checkpoint is 58.81 % non-zero **by design** (read-side columns must start at zero);
   after 3 optimizer steps it is **≥99.9999 % non-zero (504,179,894–504,179,896 measured) with 0 zero-grad
   *tensors* from step 2** `[measured]`. The per-slab audit (1,280 slabs: 22 head slabs per q/k/v/g per
   layer, out_proj/ffn.2 row slabs 0:768 / 768:1024 / 1024:1408, ffn.0 row slabs) finds **0 dead slabs at
   step 5** and 0 at step 2 `[measured]`; at step 1 exactly 868 expected read-side slabs (210.5 M params)
   are still zero-grad — the cascade — so the honest claim is: **504,179,896 non-zero; all 1,280 slabs
   gradient-covered from step 2 (measured)**. If a slab were still zero-grad at step 2,000 the P3 callback
   reports it, and the result table reports the gated count (worst case 2.1 M = 0.42 %, the L18/19
   out_proj/ffn.2 768:1024 slabs) instead of silently counting it as used. The trainer preflight is patched to validate a surgery manifest
   instead of being fed a 5-step-overfit "woken" model (§8.1, Appendix A P0).
3. **Context is a curriculum, not a γ overwrite.** Baseline is already context-using
   (`Δ_ctx = +0.204` `[measured-Lead]`, `+0.202…+0.239` `[measured]`); raising γ costs real loss
   (+0.177 for ×1.02; +1.6 for a design reset `[measured]`). γ0 = new dead heads get long decays (free);
   γ1 = top-4 live heads → 0.98 at t=0 (+0.020 `[measured-Lead]`); γ2 = top-6 → 0.99 at run-2 start,
   conditional, with a 0.25 B-token recovery allowance and an explicit rollback. No global overwrite.
4. **Data: local only.** 2,307,246,540 unique non-skypile tokens; natural-ratio main mix (54.06 % zh)
   and a Chinese-heavy anneal (83.16 % zh). 5.112 B pretrain tokens = **2.55 Chinese passes** this round
   (3.55 cumulative). Fresh acquisition is rejected for the main plan on metric/pipeline grounds, not
   money (§5.4), and kept as an optional A0 block.
5. **Two training runs plus a mandatory P0.5 A/B gate.** P0.5: 2 × 1,500 steps (0.197 B tokens, ¥7.58)
   revived vs. unrevived from identical data/LR; if revival is worse by >0.05 nat after 0.1 B the plan
   falls back to heal-first-then-revive (§8.8). This makes the measured revival transient a decision,
   not a post-hoc excuse.
6. **84,000 training steps (A 14,000 heal + B 42,000 main + C 22,000 anneal + D 6,000 chat) plus 3,000
   A/B steps = 5.702 B tokens.** Run 1 = A+B (56,000 steps); run 2 = C+D (28,000 steps, γ2 applied
   offline at t=0). One continuous cosine per run, no per-stage warm restarts.
7. **Budget: training ¥219.74 + measurement/staging/restart lines ¥21.45 = committed ¥241.19;
   contingency table ¥8.81; total exactly ¥250.00.** GLA pilot ≤¥8.00 from contingency only if §10 GO.
8. **Primary success: criterion ≤ 2.85 (beat the pre-forgetting best 2.8471); acceptable/minimal
   deliverable ≤ 3.10; stretch ≤ 2.70.** Context: C-min = Δ_ctx ≥ +0.20 and not below baseline−0.02;
   C-T1 (2 k restoration) = Δ_ctx ≥ +0.25 **and** last-256-position loss improvement ≥ overall
   improvement + 0.05 `[derived]`. All-params, chat-val ≤2.60 (stretch 2.30), exported and verified.
9. **Expected final 2.78, 80 % interval [2.60, 3.02]** `[assumption, three-slope arithmetic §2.4]`;
   P(≤2.85) ≈ 0.55, P(≤3.10) ≈ 0.85. The 3.5023 start is a forgetting artefact: the same architecture
   reached 2.8666/2.8471 on balanced pretrain `[measured-Lead]`.
10. **Minimal deliverable if a gate fails**: removed+verified 504 M checkpoint family, the patched
    evaluator with probes, the surgery tests, and the measured slope table — plus the best checkpoint
    reached, exported and reported honestly (§8.7).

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

### 2.5 Secondary criteria (liveness, context, chat)

**Liveness.** Post-surgery the checkpoint has 296,510,377 non-zero (58.8104 %) by construction; the
training-state target is **≥99.9999 % non-zero after 3 optimizer steps** (measured 504,179,896 at step 3
in the planner run and 504,179,894 at step 5 in the Lead's run; the residual entries are gate scalars,
not dead capacity) and **0 zero-grad tensors from step 2** `[measured]`, **0 zero-grad slabs at step 2
and step 5** on a 1,280-slab audit `[measured]`. A no-optimizer-step gradient probe leaves the L18/19
out_proj/ffn.2 768:1024 slabs (2,097,152 params) zero-grad because `final_norm.gamma_new` is still
exactly 0; with optimizer steps the gate moves on step 1 and those slabs receive non-zero gradient on
step 2 (measured). At the first eval (2,000) the run reports per-slab coverage; a slab still zero then
is reported as *gated* (≤0.42 % of params), not as used. At every eval the run logs
the live ratio; a drop below 0.9999 is a stop condition (S3).

**Context tiers** (the v1 wording only required "do not lose", which is not a 2 k goal — Lead L5):

| tier | `Δ_ctx` | last-256 loss | by-position shape |
|---|---|---|---|
| **C-min** (no-loss floor, required) | ≥ +0.20 and ≥ Δ_ctx₀ − 0.02 | improves at least as much as the overall criterion drop D = criterion₀ − criterion_final | last bucket ≤ first bucket + 0.05 |
| **C-T1 (2 k restoration, success)** | **≥ +0.25** | **improvement ≥ D + 0.05** (long positions improve faster than the average) | same, plus last bucket improves by ≥ first bucket + 0.05 |
| C-stretch | ≥ +0.30 | ≥ D + 0.10 | same |

`Δ_ctx`, `D` and `d_last = B_last − L_last256_final` are defined in §4.4; `B_last` is measured in P0.
γ2 is judged against **C-T1** at G3, not against C-min.

**Chat** (reported, secondary): chat-val ≤2.60 (stretch 2.30, hard-fail >2.80), measured on both the
C-end and chat exports.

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

### 3.6 Live-ratio and gradient-coverage measurement (kills the "silent death" failure)

- `_preflight` already refuses a model with <95 % non-zero `[file] retnet_hf/train.py:228`; our pure
  surgery checkpoint is 58.81 % non-zero **by design** and would be refused. Resolution (Lead L1/L7,
  Reviewer B B3): `plan_surgery.py` writes `surgery_manifest.json` next to the weights, declaring every
  structurally-zero region (`{tensor, row_range, col_range}`) plus expected totals; a small patch
  (Appendix A P0) makes `_preflight` accept the model iff (a) the manifest's declared zero regions are
  exactly zero, (b) the non-zero count matches the manifest, and (c) the gamma checks pass. No woken
  weights are used; the exact function is kept.
- In-run gradient audit (P3): **per-tensor AND per-slab** at optimizer steps 1, 5, 100 and at every
  eval. The 1,280 slabs are: q/k rows per head (22×64), v/g rows per head (22×128), out_proj/ffn.2
  row ranges 0:768 / 768:1024 / 1024:1408, ffn.0 rows 0:live / live:2816. At step 1 the expected
  zero-grad set is exactly the read-side cascade (868 slabs / 210.5 M params — measured); at step 5 the
  expected set is empty (measured). Any *unexpected* zero-grad tensor or slab hard-stops the run; any
  slab still zero-grad at step 2,000 is logged and reported in the result table as gated capacity
  (worst case 2.1 M = 0.42 %). The manifest lists the 1-D gates that are legitimately zero-grad at
  step 1 only.
- At every eval the log prints `live = Σ(p!=0)/Σnumel`, gamma min/median/max for live heads, and
  `live_ratio` (P2). Trigger S3 fires below 0.9999.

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

**γ2 — top-6 live heads → 0.99 (run-2 start, measured +0.106), conditional and with a written
rollback.** Applied only if G2 passes **and** `Δ_ctx ≥ +0.20` at G2. Recovery arithmetic: the edit costs
+0.106 nat at step 0; the repair is not driven by the data slope (0.05 nat/B over 0.25 B would only give
0.0125 nat) but by the optimizer reverting the six edited heads' decay — Adam moves a γ parameter by
≈lr per consistent step (~1e-5…3.5e-5 at R2's LR), so closing 30–70 % of the injected gap needs
≈10²–10³ steps = 0.01–0.07 B tokens. The plan therefore allows **0.25 B tokens (3,815 steps, which are
simply part of stage C — no extra ¥)** and monitors the criterion at every 2,000-step eval.
Rollback trigger: if at +0.25 B the criterion is not ≤ (pre-γ2 value + 0.03), stop, restore the run-1
export, and relaunch R2 without γ2 (wasted work ≤0.25 B = ¥9.6, covered by contingency; risk R5).
Success is judged against **C-T1** (§2.5), not merely on not losing the loss.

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
| A heal (14,000 steps) | 917,504,000 | repair_main | 495,939,000 | 421,565,000 |
| B main (42,000 steps) | 2,752,512,000 | repair_main | 1,487,988,000 | 1,264,524,000 |
| C anneal (22,000 steps) | 1,441,792,000 | repair_anneal | 1,199,026,500 | 242,765,500 |
| D chat (6,000 steps) | 393,216,000 | chat_pack_v13 | (chat) | — |
| **pretrain total (A+B+C)** | **5,111,808,000** | | **3,182,953,900** | **1,928,854,000** |

`[derived]` A+B: 3,670,016,000 × 0.540571; C: 1,441,792,000 × 0.831608.
- Chinese passes **2.55** this round (`3.1830/1.2472`), **3.55 cumulative** with v21's first pass.
- Per source: CFE 2,588 M / 1,013.8 M = **2.55 passes** (cumulative 3.55); wiki 518 M/203 M = 2.55;
  poetry 78 M/30.4 M = 2.55; fineweb 878 M/504.8 M = 1.74; cosmopedia 699 M/403.4 M = 1.74; math
  264 M/151.9 M = 1.74 (cumulative English/math 2.74).
- `2.55 ≤ 4` epochs is inside the repeated-data evidence band
  (<https://arxiv.org/abs/2305.16264>), and mixing is global (uniform row sampling), never
  "unique then repeat".
- Poetry is 2.4 % of Chinese and 0 % of the criterion; kept at its natural share, not amplified.
- Chat stage = 0.71 peak pass over `chat_pack_v13` (SFT only, never a pretraining mix).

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
  count token id **2** (`0=pad, 1=bos, 2=eos`; the same id `retnet_hf/data.py::_FlatStage._check_boundaries`
  hard-requires in the first 2 M tokens). Pass range **[0.03 %, 0.15 %]**; expected 0.071 % [measured in
  v21, `docs/02` §3.4 — the 0.071 % figure is the bos/eos density, one of each per document].
  Zero → abort stage (data corruption); >0.15 % → warn (duplicate boundaries). This audit is the second,
  independent check after `_check_boundaries`.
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

### 6.2 Two runs, four stages, plus the P0.5 A/B gate
(single continuous cosine per run; no per-stage warm restarts)

| run | stage | global steps | local steps | tokens | data | LR | purpose |
|---|---|---:|---:|---:|---|---|---|
| **P0.5** | A/B `revive` vs `control` | — | 2×1,500 | 2×0.098 B | repair_main | 9.9e-5 const (warmup 300) | decide revive-first vs heal-first (§8.8) |
| **R1** | A `heal` | 0–14,000 | 14,000 | 0.9175 B | repair_main | 1.0e-4 → 9.1e-5 | recover forgotten in-distribution quality; wake new capacity |
| R1 | B `main` | 14,000–56,000 | 42,000 | 2.7525 B | repair_main | 9.1e-5 → 3.5e-5 | push the criterion down on the natural mix |
| **R2** | C `anneal` | 56,000–78,000 | 22,000 | 1.4418 B | repair_anneal | 3.5e-5 → 1.15e-5 | Chinese-heavy anneal; γ2 applied at R2 t=0 |
| R2 | D `chat` | 78,000–84,000 | 6,000 | 0.3932 B | chat_pack_v13 | 1.15e-5 → 1.0e-5 | chat/format recovery; headline is the C-end checkpoint |

Total training 84,000 steps + 3,000 A/B steps = **87,000 GPU steps = 5.702 B tokens**. LR schedule is
driven by the plan file (`plan.lr_at`, cosine-with-min-lr): R1 peak 1.0e-4, min 3.5e-5, warmup 300 over
56,000 steps; R2 peak 3.5e-5, min 1.0e-5, warmup 100 over 28,000 steps. R1 ends exactly at R2's peak.
Optimizer state resets once at the R1→R2 boundary (transient ≈0.02–0.03 nat, inside the C slope).

Why two runs: (a) γ2 is applied **offline** between runs (no untested in-run weight surgery); (b) the
C-end deliverable exists before chat can hurt held-out; (c) cold starts are 4 (P0.5×2 + R1 + R2), all
inside the ¥7.68 restart/compile reserve.

### 6.3 Checkpoints, selection and disk plan

- Every 2,000 steps: `checkpoint-N` = model (2.02 GB) + 8-bit AdamW state (~1.0 GB) + scheduler/rng
  (~0.05 GB) ⇒ **≈3.1 GB per checkpoint** `[derived; verify with `du -sh` in P0]`.
  **`save_total_limit=4`** per run, `save_steps=2000`, `min_free_gb=30`.
- Disk budget (GB): data 6.3 + source ckpt 2.0 + revived 2.0 + revived_g1 2.0 + P0.5 (2 roots×2.0 +
  2 ckpts×3.1 = 10.2) + R1 (4×3.1 + export 2.0 = 14.4) + R2 (4×3.1 + export 2.0 = 14.4) + gate copies
  3×3.1 = 9.3 + final exports 4.0 ⇒ **peak ≈65 GB**. **Requirement: ≥70 GB free on the data disk at P0**
  (G0.1). If the ordered disk is 50 GB: set `save_total_limit=2`, delete the P0.5 output dirs right after
  the A/B decision (keep only the two roots), delete each gate copy after the next gate passes, and delete
  all but the last R1 checkpoint before starting R2 ⇒ peak ≈38 GB `[derived]`.
- **Headline model = the C-end checkpoint** (global 78,000 = R2 `checkpoint-22000`), i.e. the last
  pretrain checkpoint, *not* the best-of-N. Selection on the same 5-file set used for the claim is
  optimistic by 0.02–0.04 nat at ~40 evals `[measured-A]` §6.3. Best checkpoint reported as secondary
  with the caveat stated.
- Chat export = R2 final. Both exports kept; post-chat held-out measured (must be ≤ C-end + 0.10).
- Exports: `checkpoints/retnet_500m_repair_heldout/` (clean copy of R2 `checkpoint-22000`:
  `model.safetensors` + `config.json`) and `checkpoints/retnet_500m_repair_chat/` (R2 root export).
  `verify_export` must print 365 clean keys for both.

### 6.4 Config files (exact, to be written at execution time)

`tasks/repair_v21_r1.json`:
```json
{"name":"repair_v21_r1","model_dir":"checkpoints/repair_v21/revived_g1",
 "output_dir":"checkpoints/repair_v21/run1","plan":"tasks/plan_repair_r1.json",
 "nproc":2,"master_port":29500,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":16,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"eval_batch_mult":2,"save_total_limit":4,"seed":1234,
 "resume":false,"auto_restart_max":0,"restart_wait_min":3}
```
`tasks/plan_repair_r1.json`:
```json
{"plan_version":1,"seq_len":2048,"min_free_gb":30,
 "stages":[{"name":"heal","data_dir":"data_cache/repair_main","mode":"flat","steps":14000,
            "gc":false,"min_shards":46},
           {"name":"main","data_dir":"data_cache/repair_main","mode":"flat","steps":42000,
            "gc":false,"min_shards":46}],
 "lr":{"peak":0.0001,"min":3.5e-05,"warmup":300},
 "save_steps":2000,"eval_steps":2000,"val_dir":"data_cache/val_pack"}
```
`tasks/repair_v21_r2.json`: same but `model_dir` = `checkpoints/repair_v21/run2_start`
(= end-of-R1 weights with γ2 applied), `output_dir` = `checkpoints/repair_v21/run2`,
`plan` = `tasks/plan_repair_r2.json`.
`tasks/plan_repair_r2.json`: stages `anneal` (22,000 steps, repair_anneal, min_shards 30) and
`chat_sft` (6,000 steps, `data_cache/chat_pack_v13`, `mode":"packed"`); `lr` peak 3.5e-5, min 1e-5,
warmup 100; `save_steps`/`eval_steps` 2000; `min_free_gb` 30; same val_pack.
`tasks/repair_p05_rev.json` / `tasks/repair_p05_ctl.json`: `plan` = `tasks/plan_p05.json`
(1 stage: 1,500 steps, repair_main, min_shards 46; `lr` peak=min=9.9e-5, warmup 300; eval/save 1500),
`model_dir` = `checkpoints/repair_v21/revived_g1` vs `checkpoints/retnet_500m_v21_export`,
`output_dir` = `checkpoints/repair_v21/p05_rev` vs `.../p05_ctl`, `save_total_limit=1`.

### 6.5 Resume semantics

`--resume` finds the latest `checkpoint-*` under `output_dir` and `_sync_resume_state` fixes the HF
batch-size trap `[file] retnet_hf/train.py:122,541`. The plan callback re-applies LR from the plan file
every step, so a resume cannot re-warm the LR (except when `optimizer.pt` is missing — the log prints a
warning `[file] retnet_hf/train.py:184`; in that case resume is refused by the runbook).
Restart protocol: `python run_task.py --ctrl next-checkpoint` (never `taskkill`; `run_task.py` would
auto-restart a killed process, `docs/02` §6). R2 always starts **fresh** from run1's root export, never
`--resume` from R1's checkpoints.

---

## 7. Budget table (¥, tokens, GPU-hours; total exactly ¥250.00)

Constants: ¥13.97/h `[file AGENTS.md]`; 110,755.84 tok/s `[measured]`; one step = 65,536 tokens =
0.591716 s; **pure ¥35.0370/1B; with 10 % overhead ¥38.5407/1B; 1,000 steps ¥2.5258** `[derived]`
(13.97·1e9/(110,755.84·3600) = 35.0370; ×1.1 = 38.5407). Every training row below is
`¥ = tokens × 38.5407e-9` and `GPU-h = ¥/13.97`, i.e. it already includes the 10 % overhead
(eval/save/restart/steady-state inefficiency); the non-training lines are measured/estimated separately.
All ¥ are rounded to 0.01; sums are computed from unrounded values.

| line | steps | tokens | GPU-h | ¥ | notes |
|---|---:|---:|---:|---:|---|
| P0.5 A/B (revived arm) | 1,500 | 98,304,000 | 0.272 | 3.79 | 1 CFE-ish pass, 9.9e-5 constant |
| P0.5 A/B (control arm) | 1,500 | 98,304,000 | 0.272 | 3.79 | from `v21_export`, identical schedule |
| R1-A heal | 14,000 | 917,504,000 | 2.531 | 35.36 | repair_main |
| R1-B main | 42,000 | 2,752,512,000 | 7.593 | 106.08 | repair_main |
| R2-C anneal | 22,000 | 1,441,792,000 | 3.978 | 55.57 | repair_anneal |
| R2-D chat | 6,000 | 393,216,000 | 1.085 | 15.15 | chat_pack_v13 |
| **step-based subtotal** | **87,000** | **5,701,632,000** | **15.731** | **219.74** | |
| P0: baseline eval, surgery, identity+audit, ctx probes | — | — | 0.40 | 5.59 | §12 step 3 |
| boundary probes ×3 (G1/G2/G3: per-file + Δ_ctx + by-position) | — | — | 0.35 | 4.89 | offline |
| final: per-file ×2 exports, chat-val, export+verify | — | — | 0.20 | 2.79 | §12 step 7 |
| data staging on no-GPU instance + switch overhead | — | — | — | 0.49 | 2 h @ ¥0.1/h + round |
| restart/compile reserve (4 cold starts + 2 resumes) | — | — | 0.55 | 7.68 | S5 caps it |
| **non-training subtotal** | | | **1.50** | **21.45** | 1.50×13.97+0.49 = 21.45 |
| **committed total** | | **5,701,632,000** | **17.231** | **241.19** | 219.74+21.45 |
| contingency (hard cap ¥250.00) | | | 0.630 | **8.81** | 250.00−241.19 |
| GLA pilot (only if §10 GO; drawn from contingency) | 3,052 | 200,000,000 | 0.572 | 8.00 | max draw; NO-GO default |

Checks `[derived]`: 3.79+3.79+35.36+106.08+55.57+15.15 = 219.74 ✓; 5.59+4.89+2.79+0.49+7.68 = 21.44
(21.45 from unrounded: 0.40+0.35+0.20+0.55 = 1.50 h × 13.97 = 20.955 + 0.49 = 21.45) ✓;
219.74+21.45 = **241.19** ✓; 241.19+8.81 = **250.00** ✓. With the GLA draw: 249.19 total, residual 0.81.
Wall clock: 2 h staging + 17.23 h GPU-billed + planning slack ≈ **19.5 h elapsed**; the rental needs a
**20 h** window. Hard stop S5 at spend ≥ ¥242.0 (worst case after one more 2,000-step checkpoint =
¥247.05 < ¥250) or GPU wall ≥17.4 h.

---

## 8. Gates and stop rules (numeric, measurable, with actions)

All gates use the fixed fast-chunkwise evaluator (`scripts/eval_holdout.py` + patch P1) on the criterion
set. Gates G1–G4 may also read the in-training `eval_loss` on `val_pack`, which is the same 4,454,400
tokens by construction (§5.5).

### 8.1 P0 — before any training step (≈40 min, ¥5.59)

| # | check | pass condition | fail action |
|---|---|---|---|
| G0.1 | instance | 2× PRO 6000 visible, no foreign process, ≤¥14.02/h, **≥70 GB free** on the data disk | stop / re-book |
| G0.2 | data staged | repair_main=46 shards, repair_anneal=30, chat_pack_v13 present, val_pack 2 files/2,175 rows | upload missing (§12 step 2); do not start |
| G0.3 | **surgery identity** (on pure `revived`) | `max|Δlogits| == 0.0` and `|Δloss| < 1e-6` (fp32, real tokens) | refuse; re-derive surgery |
| G0.4 | **gradient coverage** (offline audit, no save) | 5 AdamW steps: zero-grad 2-D params = 0 by step 5; **0 dead slabs at step 2 and step 5**; step-1 dead slabs = the expected cascade (≤900 slabs); non-zero ≥99.9999 % | refuse; recipe wrong |
| G0.5 | **preflight with manifest** | patched preflight prints "surgery manifest accepted"; declared zeros exact; manifest non-zero count matches; `min γ > 0.05`; live-head median γ ≥0.60 | refuse; if the patch cannot be applied, use the fallback §8.1.1 |
| G0.6 | **baseline re-measure** | v21_export criterion = 3.5023 ± 0.02; per-file within ±0.02 of Lead's; `Δ_ctx₀ ≥ +0.15`; `B_last` recorded | escalate to Lead before spending; re-derive thresholds with the printed formula |
| G0.7 | throughput | 100 measured steps: ≥1.60 it/s | 1.45–1.60 → re-plan tokens (drop D, trim C); <1.45 → stop |
| G0.8 | eos + data audit | id-2 eos rate on 1,000 rows in [0.03 %, 0.15 %]; shard counts | abort stage |
| G0.9 | **P0.5 A/B revival gate** | see §8.8 | fallback (a) heal-first (§8.8) |

**§8.1.1 fallback if the preflight patch (P0) cannot be applied on the instance.**
Use `plan_verify.py audit --save-woken` **but only with `lr=1e-6`** (enough to wake the read-side
columns, too small to move the function), and require before launch: `|Δloss(woken vs pure)| ≤ 1e-3` on
the criterion subset, `Δ_ctx` unchanged ±0.01, and every tensor's max|Δ| ≤ 1e-3 except the declared
read-side columns. If any assertion fails, do not train — fix the patch instead. `--save-woken` is
**not** a default path.

### 8.2 G1 — end of heal (step 14,000, ≈0.92 B, spend ≈¥50)

- `criterion ≤ 3.20` (slope ≥0.33 nat/B; v21's demonstrated heal slope was 0.775 nat/B, so this is a
  2.3× allowance) **and** in-run live ratio ≥0.9999 **and** train−val gap ≤0.60 **and** `Δ_ctx ≥ +0.15`.
- 3.20 < value ≤ 3.35 → continue but flag; cut D and trim C to 16,000 steps at the R2 planning step
  (saves ≈¥20.7 into contingency); require G2.
- > 3.35 → **stop**: heal not working. Graceful stop, evaluate best checkpoint, minimal deliverable.

### 8.3 G2 — end of main (step 56,000, ≈3.67 B, spend ≈¥158)

- `criterion ≤ 2.95` **and** no file worse than at G1 by >0.10 **and** `Δ_ctx ≥ +0.20`.
- 2.95–3.10 → continue with **γ2 skipped**; C+D kept, target re-based to T2 (≤3.10).
- > 3.10 → stop run 1, skip run 2, minimal deliverable.

### 8.4 G3 — end of anneal (step 78,000, ≈5.11 B, spend ≈¥215)

- T1 if `criterion ≤ 2.85`; stretch if ≤2.70; acceptable/minimal if ≤3.10. Context C-min/C-T1 per §2.5;
  γ2 is counted as successful only if C-T1 is met at G3. The result table must state gradient coverage
  as: *504,179,896 non-zero; all 1,280 slabs gradient-covered from step 2 (or N slabs gated = X params,
  % of model)*. A slab still gated at G3 is reported, never silently counted as used; opening the L18/19
  768:1024 gates costs +0.224 nat and would need ≈0.2 B recovery (measured), so it is a contingency
  decision (contingency ≥¥12), not an automatic action.
- If >3.10: do **not** run D; export the best checkpoint as the minimal deliverable and stop.
- If T1 or T2 reached: run D (¥15.15) and report both exports (headline = C-end).

### 8.5 G4 — after chat (step 84,000)

- chat-val ≤2.60 (stretch ≤2.30) **and** post-D criterion ≤ C-end + 0.10.
- If post-D degrades >0.10: headline stays the C-end export; chat export labelled "chat variant"; no
  rerun (money spent).

### 8.6 Stop rules (checked every 200 steps by the watchdog; exact `if` lines)

```
S1 gamma decayed:  step in (500, 2000) and median(live gamma) < 0.98 * median_at_step0
                   -> abort: --no_decay_1d ineffective (code error). Do not resume.
S2 divergence:     any eval NaN/Inf, or criterion eval > best_eval + 1.0
                   -> ctrl next-checkpoint; restore best; abort run.
S3 liveness:       live_ratio < 0.9999 at any eval  OR  train_loss_200 < criterion_eval - 0.60
                   -> stop graceful; audit (memorisation / data leak / weight death).
S4 stall/regress:  two consecutive evals both > best + 0.05 -> ctrl next-checkpoint, restore best.ckpt,
                   abort run; no new plan without a written reason.
S5 budget:         cumulative spend >= 242.0 CNY  OR  GPU wall >= 17.4 h
                   -> ctrl next-checkpoint; graceful stop after save.
S6 OOM:            OOM at batch 16 -> 12 (steps x16/12), then 8 (steps x12/8), restart from last ckpt;
                   never lower seq_len (2048 is the criterion). batch 8 OOM -> stop, restore best.
S7 plan integrity: plan parse error, or total_steps decreased without a written E18 reason -> stop.
S8 data:           eos(id2) rate 0, shard count below min_shards for >200 steps, or stage dir == val dir
                   -> stop; fix data; do not train through it.
```
Budget arithmetic for S5: committed ¥241.19 + one more 2,000-step checkpoint ¥5.05 = ¥246.24 < ¥250 ✓.

### 8.7 Minimal deliverable (valid if any gate fails; T2 threshold ≤3.10)

1. `checkpoints/repair_v21/revived` + `revived_g1` — the function-preserving revived 504 M checkpoints
   with the identity/gradient audit record (satisfies mission item 1).
2. The best checkpoint reached, exported and `verify_export`-clean, evaluated on all 5 files + probes
   (honest number). Any checkpoint with criterion ≤3.10 is the T2 deliverable; 3.2659 is beaten by
   construction if T2 holds.
3. The patched evaluator (`--by-position`, `--ctx-ablation`, fast path), surgery script + tests, and the
   measured slope table (criterion vs tokens at G1/G2/G3).
4. This plan + the P0/G tables filled with measured values.

### 8.8 P0.5 A/B decision (protects ¥141 of A+B spend)

Two 1,500-step runs (0.098 B each) from identical data/LR: `rev` from `revived_g1`, `ctl` from
`v21_export`. Compare the *change from each arm's own step-0 value* (γ1 makes the revived start ~0.02
higher): `Δ_rev = crit_rev(1500) − crit_rev(0)`, `Δ_ctl = crit_ctl(1500) − 3.5023`,
`gap = Δ_rev − Δ_ctl`. Also compare `Δ_ctx` of the two arms.

| gap at 1,500 steps | decision |
|---|---|
| ≤ +0.02 | **GO revive-first** (default) |
| +0.02 … +0.05 | GO revive-first, log R14; optional write-side-only arm C (Appendix A P6) only if contingency ≥¥12 — it costs ¥3.79 |
| > +0.05 | **fallback (a): heal first, revive later** — run R1-A unrevived from `v21_export` (14,000 steps); at step 14,000 export the A-end model, apply surgery + γ1 to it, launch R1-B from the revived healed checkpoint. Token budget unchanged; one extra cold start (≤¥1.1, inside the restart reserve). |

Rationale: the Lead measured a 0.82 M-token transient of +0.083 nat against revival (400 steps, seq 2048,
lr 5e-5); the heal stage is ~1,100× longer, so this is expected to be transient — but G1 at 0.917 B is too
late to discover the opposite. 0.197 B tokens (¥7.58) buys a measurement over 240× the Lead's probe.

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
| **R14** | **revival transient is larger than 0.1 B** (Lead measured +0.083 nat at 0.82 M tokens) | 0.35 | med | P0.5 A/B at 0.1 B; fallback heal-first-then-revive; write-side-only warmup arm C; G1 allowance | §8.8 gap > +0.05 |
| **R15** | **disk exhaustion mid-run** (4–6 checkpoints × 3.1 GB + data + exports ≈65 GB peak) | 0.20 | high | G0.1 requires ≥70 GB free; `min_free_gb=30`; limit 4; pruning steps in §12; 50 GB adapter in §6.3 | `df` < 20 GB or S7 |
| **R16** | preflight patch not applied / manifest mismatch | 0.15 | high | G0.5 checks the patched line; manifest written by the surgery script and copied with the checkpoint; §8.1.1 fallback only with lr=1e-6 + assertions | G0.5 |

---

## 10. GLA annex (optional; the additional goal is **not** met within ¥250 — stated honestly)

**What the additional goal asks.** Replace the scalar per-head decay γ with full GLA: an
input-dependent per-channel diagonal gate `g_t = log σ(W_g x_t + b_g) ∈ R^{H·k_d}` per layer and the
recurrence `S_t = diag(exp(g_t)) S_{t-1} + k_t v_tᵀ`.

**Why it is out of scope for this budget (arithmetic).** `H·k_d = 22·64 = 1,408` gates/layer needs
`W_g: 1408→1408` + bias = 1,983,872 params/layer ⇒ **39.7 M params (+7.87 % of the model)** and
+7.9 % FLOPs before any kernel overhead. More importantly, *any* input dependence destroys the current
closed-form chunkwise scan (`retnet_hf/retention_fast.py` computes constant `γ^Δ` tables once per call):
the kernel must be rewritten as a two-level (outer chunk 128 / inner sub-chunk 16) cumulative-gate
kernel, with a per-position gate cumsum and per-group masks. Estimated effort 250–400 lines + tests, and
**+15–35 % step time** `[assumption]`; the input-dependent-scalar variant (`W_g: 1408→22`, +0.62 M params)
is *not* cheaper — input dependence is the expensive part, not the channel count.

**What the ¥250 plan can actually deliver (and does, only if the main goal is already safe):**

| variant | params | input-dependent? | kernel | status in this plan |
|---|---:|---|---|---|
| scalar per-head γ (current) | 440 | no | existing | baseline |
| **GLA-C: constant per-key-channel diagonal gating** (grouped G=8 for the kernel prototype) | 3,520 (G=8) / 28,160 (full per-channel) | no | new group-mask branch, no closed-form break for the cross-chunk state; intra-chunk needs per-channel relative-decay masks | **the deliverable of the optional pilot** — a *per-channel diagonal gate*, correctly labelled **not** full GLA |
| GLA-I: input-dependent scalar per head | +619,520 | yes | two-level kernel | not attempted (kernel cost) |
| **full GLA (GLA-F)** | +39,677,440 | yes | two-level kernel | **not met within ¥250** — future round, costed ≈¥30–40 for kernel + 0.5–1 B token retrain |

Function-preserving conversion for GLA-C: `g[h,c] = log γ_h` ⇒ identical function up to fp32 rounding;
test `max|Δlogits| ≤ 1e-4` on 128 real tokens. The kernel prototype starts grouped (G=8, mask
`[B,H,G,C,C]` = 22·8·128·128 per layer, no overflow because `i−j ≥ 0`), then full per-channel with a
two-level sub-chunk 16 if throughput allows.

**Go/no-go (all required; default expectation NO-GO).** 1. main goal T1 or T2 met at G3;
2. spend at G3 ≤ ¥218 (contingency ≥ ¥8); 3. conversion identity ≤1e-4; 4. measured step-time penalty
on the 2-card instance ≤15 %; 5. 0.20 B-token pilot (3,052 steps, ¥8.00) criterion ≤ pre-conversion
+0.05; 6. Δ_ctx improves (C-T1 at the pilot scale or better). Any failure → NO-GO; write why; the ¥8
stays in contingency. Even on GO the honest statement to the user is: *per-channel diagonal gating
delivered; full input-dependent GLA not delivered in this budget*.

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

### 11.9 γ-only edit mode — implemented and tested

`python scripts/repair/plan_surgery.py --src <old> --dst <new> --gamma-only --gamma-top top4:0.98`
rewrites **only** `blocks.*.msr.gamma` (all other tensors are loaded and saved unchanged; the script
copies `config.json`). Evidence run in §11.10; the invariant test is: for every one of the 365 keys
except `blocks.*.msr.gamma`, `torch.equal(new[key], old[key])` is True, and within each gamma tensor only
the top-4 live indices differ. This replaces the stale `--gamma-live top4:0.98 --no-reinit` flag in
PLAN_v1 and fixes Lead L2/L3.

### 11.10 Woken-state and manifest decision (Lead L1/L7)

The offline 5-step audit is run **without saving** (`--save-woken` exists for diagnosis only). Measured
on the planner's checkpoint: step 5 non-zero = **504,179,894/504,179,896** with 0 zero-grad survivors;
on the earlier run 504,179,896/504,179,896 at steps 3–5 — hence the wording "≥99.9999 %", not
"exactly 100.0000 %" (Lead point 6). Starting a 5.7 B-token run from a model that has taken 5 AdamW
steps at lr 1e-4 on one batch would start from a 5-step-overfit point (batch loss 3.81 → 0.06 in the
audit), so the plan does **not** do it: the trainer preflight is patched to accept the validated surgery
manifest and the exact `v21_export` function is preserved (Appendix A P0).

### 11.11 Revival short-horizon A/B (Lead measurement, drives P0.5)

Lead, 3070, 400 steps, seq 2048, lr 5e-5, one CFE shard, fixed 8-window val set: control (v21_export)
3.8191 → 3.7506 (−0.0685), revived (Lead's prototype) 3.8191 → 3.8336 (+0.0145); d_ctx 0.235 → 0.192
vs 0.166. That is a 0.083 nat gap at 0.82 M tokens *against* revival. It is a transient measurement, not
proof, but it is the reason P0.5 exists (§8.8) and why G1 has a 2.3× slope allowance.

### 11.8 What I did not measure locally and how execution resolves it (first hour)

- throughput of the revived model on 2× PRO 6000 (P0 100 steps, G0.7);
- full-criterion baseline (Lead measured it; P0 re-measures in place, G0.6);
- the exact +0.02/γ1 recovery curve (measured at G1, 14,000 steps);
- eos rates on the mix dirs (P0 audit, G0.8);
- GLA kernel throughput (only if §10 GO).

---

### 11.12 Per-slab gradient audit (Reviewer A finding, measured)

`python scripts/repair/plan_verify.py audit --revived logs/repair_v21_planner/revived --seq 128
--steps 5 --lr 1e-4 --device cpu` with the new per-slab audit (1,280 slabs):

```
step 1: grad_zero=72 (1-D gates)  nonzero=296,510,377/504,179,896  dead_slabs=868 (210,501,632 params)
step 2: grad_zero=0               nonzero=411,331,753/504,179,896  dead_slabs=0   (0 params)
step 3: grad_zero=0               nonzero=504,179,896/504,179,896  dead_slabs=0
step 4: grad_zero=0               nonzero=504,179,894/504,179,896  dead_slabs=0
step 5: grad_zero=0               nonzero=504,179,896/504,179,896  dead_slabs=0
```
The step-1 dead slabs are exactly the read-side cascade (new head rows, new read columns, ffn rows) and
they all wake by step 2, **including** layers 18/19 `out_proj`/`ffn.2` rows 768:1024 — because step 1
updates `final_norm.gamma_new` (grad 0.0063 at step 0) off zero. A gradient probe that does **not** take
optimizer steps therefore measures 2,097,152 permanently-zero-grad params in those four slabs; that is
the artifact Reviewer A saw, and why the in-run audit must sample at steps 1/5/100/2,000 **with** steps.
Conclusion: this recipe is not the Lead's prototype — it fills those rows (296,510,377 vs 290,481,068
non-zero at rest) and they are gradient-covered from step 2 (measured). The plan still reports gated
capacity honestly if step 2,000 disagrees.

## 12. Execution runbook (cold, off instance → finished exports)

Paths: local repo `E:\Workspaces\RetNet`; remote `/root/autodl-tmp/RetNet`. Instance: 2× RTX PRO 6000,
image that ran v21. Apply the three code patches (Appendix A P0/P1, plus P2/P3 from this plan's repo
copy) **before** launching anything, and run `python -m pytest tests -q` after patching.

**Step 0 — local, free.** `python -m pytest tests -q` green; copy `scripts/repair/plan_*.py`,
the patched `retnet_hf/{train,plan}.py` and `scripts/eval_holdout.py` to the remote.

**Step 1 — start the instance WITHOUT GPU (¥0.1/h).**
```
nvidia-smi; df -h /root/autodl-tmp; ls /root/autodl-tmp/RetNet
ls /root/autodl-tmp/RetNet/data_cache/pretrain_v2/*.npy | wc -l          # want 62
ls /root/autodl-tmp/RetNet/data_cache/chat_pack_v13/
ls /root/autodl-tmp/RetNet/checkpoints/retnet_500m_v21_export/
```
If missing, upload from `PS`: `scp -r E:\Workspaces\RetNet\data_cache\pretrain_v2
autodl6000:/root/autodl-tmp/RetNet/data_cache/` (same for `chat_pack_v13`, the source checkpoint, and
`scripts retnet_hf tasks docs/plans`).

**Step 2 — build data (CPU, free, on the instance).**
```
cd /root/autodl-tmp/RetNet
python scripts/repair/plan_build_data.py mixes     # hardlinks repair_main (46) / repair_anneal (30)
python scripts/repair/plan_build_data.py valpack   # val_pack 2 files, 2,175 rows
python scripts/repair/plan_build_data.py audit     # eos id-2 rate + shard/row counts; must print ALL PASS
```
*(2b optional A0 acquisition — only under the four §5.4 conditions; otherwise skip.)*

**Step 3 — switch the instance to GPU billing; P0 gates.**
```
nvidia-smi; free -g; df -h /root/autodl-tmp        # G0.1: 2 GPUs, >=70 GB free
export RETNET_FAST_CHUNKWISE=1 RETNET_FUSED_CE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
    --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python scripts/repair/plan_verify.py identity --orig checkpoints/retnet_500m_v21_export \
    --revived checkpoints/repair_v21/revived --seq 512 --device cuda       # must be exactly 0.0
python scripts/repair/plan_verify.py audit --revived checkpoints/repair_v21/revived \
    --seq 128 --steps 5 --lr 1e-4 --device cuda        # NO --save-woken; 0 zero-grad by step 5
# gamma1 edit (measured function change, NOT part of the identity claim)
python scripts/repair/plan_surgery.py --src checkpoints/repair_v21/revived \
    --dst checkpoints/repair_v21/revived_g1 --gamma-only --gamma-top top4:0.98
cp checkpoints/repair_v21/revived/surgery_manifest.json checkpoints/repair_v21/revived_g1/
# baseline + probes (G0.6)
python scripts/eval_holdout.py --model checkpoints/retnet_500m_v21_export --tag p0_base \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation    # 3.5023 +-0.02
python scripts/repair/plan_verify.py ctxprobe --model checkpoints/retnet_500m_v21_export \
    --device cuda --n-win 4 --out logs/p0_ctx.json
```
Record `B_last`, `Δ_ctx₀`, by-position curve, and the patched `[preflight] surgery manifest accepted`
line. If the preflight patch is not in place, stop (do not substitute the woken model except via §8.1.1).

**Step 4 — P0.5 A/B (≈1 h, ¥7.58).**
```
nohup python run_task.py --config tasks/repair_p05_rev.json > logs/p05_rev.out 2>&1 &
nohup python run_task.py --config tasks/repair_p05_ctl.json > logs/p05_ctl.out 2>&1 &
# wait for both to finish 1,500 steps; read the step-1500 eval_loss from each log
python scripts/run_task_status.py  # or: python run_task.py --config .../repair_p05_rev.json --status
```
Apply the §8.8 decision table. If fallback (a) is chosen, do not launch R1 as configured; launch R1-A
from `checkpoints/retnet_500m_v21_export` and add the revive-at-A-end step (same surgery + γ1 commands
applied to R1's A-end export, then R1-B from it).
Clean up: delete `p05_rev/checkpoint-1500`, `p05_ctl/checkpoint-1500`, keep the two root exports.

**Step 5 — launch run 1.**
```
export RETNET_FAST_CHUNKWISE=1 RETNET_FUSED_CE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
nohup python run_task.py --config tasks/repair_v21_r1.json > logs/run1.out 2>&1 &
sleep 300; tail -60 logs/run1.out     # [plan] 2 stages 56,000 steps; preflight manifest accepted;
                                      # chunkwise=batched; live ratio >99.9999 % by step ~3
# 100-step throughput check: (step delta)/(elapsed) must be >=1.60 it/s (G0.7)
```

**Step 6 — G1/G2 gates (offline, steps 14,000 and 56,000).** Copy the boundary checkpoint first (it will
rotate later):
```
cp -r checkpoints/repair_v21/run1/checkpoint-14000 checkpoints/repair_v21/gates/g1_14000
python scripts/eval_holdout.py --model checkpoints/repair_v21/gates/g1_14000 --tag g1 \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
cp -r checkpoints/repair_v21/run1/checkpoint-56000 checkpoints/repair_v21/gates/g2_56000
python scripts/eval_holdout.py --model checkpoints/repair_v21/gates/g2_56000 --tag g2 \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
```
Apply §8.2/§8.3. If G2 passes and Δ_ctx≥+0.20, build run 2's start model (γ2):
```
python scripts/repair/plan_surgery.py --src checkpoints/repair_v21/run1 \
    --dst checkpoints/repair_v21/run2_start --gamma-only --gamma-top top6:0.99
# measure the γ2 step-0 cost: eval_holdout on run2_start vs run1 (expect ~ +0.106); record it
```
Prune before R2: `rm -rf checkpoints/repair_v21/run1/checkpoint-*` except the last one; keep run1 root
export; `df -h` must show ≥30 GB.

**Step 7 — launch run 2 and G3/G4.**
```
nohup python run_task.py --config tasks/repair_v21_r2.json > logs/run2.out 2>&1 &
# recovery gate at local step 2,000/2,300: eval_loss must be <= pre-γ2 + 0.03; else rollback (S5/R5)
# at local step 22,000 (= global 78,000): graceful stop for G3
python run_task.py --ctrl next-checkpoint; sleep 60; tail -20 logs/run2.out
cp -r checkpoints/repair_v21/run2/checkpoint-22000 checkpoints/retnet_500m_repair_heldout
python scripts/eval_holdout.py --model checkpoints/retnet_500m_repair_heldout --tag final_heldout \
    --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation
# G3 decision -> resume to finish stage D (or stop here on failure)
python run_task.py --config tasks/repair_v21_r2.json --resume
```
After step 84,000: final eval of both exports (criterion + probes); `python scripts/eval_chat.py --model
checkpoints/repair_v21/run2 --tag final_chat_val`; `verify_export` (train.py already ran it — check the
log) and count 365 keys / 0 `_orig_mod.`; then stop the instance. Never leave it billing.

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

### Appendix A — patches required before execution (exact, small; all are proposed diffs)

**P0 `retnet_hf/train.py` — surgery-manifest preflight (Lead L1/L7, Reviewer B B3).** In `_preflight`,
after `live, total, ratio = live_param_ratio(model)`: if `<model_dir>/surgery_manifest.json` exists,
load it; assert every declared zero region `(tensor, r0, r1, c0, c1)` is exactly zero, assert the
non-zero count equals the manifest's `nonzero_after_surgery`, print
`[preflight] surgery manifest accepted: declared-zero X, live Y/Z (expected to wake to 100% by step 5)`,
and skip the 95 % refusal; otherwise keep the current behaviour. Also print `manifest.expected_wake`.
`plan_surgery.py` must write the manifest (it already writes `surgery_report.json`; add
`surgery_manifest.json` with explicit per-tensor regions).

**P1 `scripts/eval_holdout.py`.** (a) `os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")` before the
`retnet_hf` import; (b) `--by-position` (8 buckets); (c) `--ctx-ablation` (second pass on the last 256
tokens; report `last256_loss`, `delta_ctx`); (d) `--files` subset and `--rows {all,even,odd}`;
(e) append per-file `delta_ctx`/by-position/`live_ratio` to the JSONL. ~60 lines.

**P2 `retnet_hf/train.py` — GammaGuard(TrainerCallback).** `on_step_end`: clamp every `msr.gamma` to
`[0.05, 1-1e-6]`. `on_evaluate`: log gamma `min/median/max` for live heads (12/16 per layer) and
`live_ratio`. ~25 lines.

**P3 `retnet_hf/train.py` — GradAudit(TrainerCallback), per-tensor AND per-slab.** At optimizer steps
1, 5, 100 and every eval: (a) list 2-D parameters with `grad is None or max|grad|==0`; any hit outside
the step-1 expected set → `sys.exit(3)`; (b) the 1,280-slab audit (same spec as `plan_verify.py`):
expected dead set at step 1 = the read-side cascade (≤900 slabs, printed); any dead slab at step 5 or
later is printed, and at step 2,000 it is accumulated into `gated_params` which the result table must
report. ~60 lines, reusing `_slab_specs()`.

**P5 `scripts/repair/plan_build_data.py`** — delivered with this plan (hardlink mixes, valpack, audit
with eos id **2**). Tested locally: valpack = (2175, 2049) int16, 4,454,400 evaluated tokens.

**P6 (only for the optional write-side-only warmup arm, §8.8).** A backward hook on the seven weight
families per layer that zeros `grad[:, in_live:]` (the read-side columns) for the first N steps; the
model then trains write-side rows/embedding with the old path untouched (final gate 0), and the read
side is unfrozen at low LR. ~40 lines. Not needed unless the A/B gap lands in (+0.02, +0.05].

