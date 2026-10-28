# REVIEW B — round 1 (independent code/systems audit, before PLAN_v1 existed)

Reviewer B. Time: 2026-10-25 01:20–02:05 Asia/Shanghai. Inputs: `BRIEF.md`, `REVIEW_PROTOCOL.md`,
the repository at HEAD `f378a1d`, and `evidence/LEAD_MEASUREMENTS.md` (published at 01:31, after my
own measurements were already running; where I re-measured the same quantity both numbers are
reported). No plan was available at writing time (checked 02:05: `PLAN_v1.md` absent).

**VERDICT: REJECT (round 1, of the current code + prototype state).**
There is no plan to approve yet, so this is a phase-1 verdict on the *status quo*: the mission cannot
be executed on `main` as it stands, and the most tempting recipes ("re-init γ", "run the fixed
`grow_500m.py`", "keep the current preflight") each fail in a way that is silent or fatal. Nine
blocking findings (B1–B9) are listed; each has a required fix that a PLAN_v1 must contain before I
can approve it. Everything that *is* right — the function-preserving revival surgery, the data
inventory, the optimizer-decay fix — is confirmed with measurements in §3.

---

## 0. What this rounds covers

Phase 1 of `REVIEW_PROTOCOL.md`: fill X1–X15 from the repo, plus a fixed C1–C12 audit. Because the
plan does not exist yet, the C-rows are marked `PASS/FAIL/PENDING` against the *current repository
state*; plan-dependent rows are explicitly `PENDING` and will be re-audited against PLAN_v2 in
round 2. I did not read `REVIEW_A_r1.md` (independence).

---

## 1. Independent cross-check table (X1–X15)

Every row: value → how I got it. `E:` = evidence file/command. Full commands in §6.

| # | quantity | my value | derivation |
|---|---|---|---|
| X1 | total parameters | **504,179,896** | 20×23,800,854 (blocks) + 28,160,000 (tied embedding) + 2,816 (final_norm) — matches `sum(t.numel())` over 365 safetensors tensors |
| X2 | non-zero parameters | **165,983,160 (32.916 %)** | `(t != 0).sum()` over the state dict |
| X3 | exactly-zero parameters | **338,196,736** | X1−X2; decomposition: blocks 325,395,456 / embedding 12,800,000 / final_norm 1,280 |
| X4 | live hidden width per layer | **layers 0–17: input 768; layers 18–19: input 1024** | non-zero columns of `q_proj`; q/k live out = 768/1024; v/g live out = 1536/2048; `out_proj` live cols = 1536/2048, live rows 768/768; `ffn.0` rows 1536/2048; `ffn.2` cols 1536/2048 |
| X5 | live heads / value width | **12/22 heads (layers 0–17), 16/22 (18–19); key head 64, value head 128** | v/g non-zero rows / 128; `out_proj` non-zero col blocks |
| X6 | growth-affine zero pattern | **78 of 82 tensors exactly zero; 4 non-zero** — `blocks.18/19.norm1/norm2.beta_new[0:256]`, absmax **0.028721 / 0.251610 / 0.041152 / 0.209913**; all 20 `gamma_new` zero; final_norm γ/β zero | direct tensor check (`verify_b_kernel.py` part c) |
| X7 | `pretrain_v2` tokens | total **2,816,814,321** incl. val; **train non-sky 2,307,246,540**; Chinese **1,247,202,821**; EN/math **1,060,043,719**; skypile train **504,097,083**; val **5,470,698** (non-sky **4,463,629**) | `verify_b_data.py`; matches BRIEF F6 to the token |
| X8 | planned training tokens / Chinese share | **PENDING (no plan).** Current repo plan `tasks/plan_ddp2.json` = 159,857 steps × 65,536 = **10.48 B tokens** — at X10 that is **¥404**, 1.6× the authorised budget | stage steps × 65,536 |
| X9 | Chinese passes | passes = planned_Chinese_tokens ÷ 1,247,202,821 (unique). Example: 6.4 B total at 55 % Chinese → 3.52 B → **2.8 passes** | arithmetic |
| X10 | cost per 1 B tokens | **¥35.04 pure, ¥38.54 with 10 % overhead** | 13.97 ¥/h ÷ 3600 ÷ 110,756 tok/s. `¥250` = **17.90 h** = 7.13 B tok pure = **6.49 B tok incl. 10 % overhead** |
| X11 | grand total | **PENDING**; ceiling at X10 = 6.49 B tokens / 17.9 h on 2×PRO6000 | sum of stage table (cannot exist yet) |
| X12 | tokens per parameter | nominal **12.9** (6.49 B/504 M); live **39.1** (6.49 B/166 M) | X8÷X1 / X8÷X2 |
| X13 | baseline held-out | **3.502742** over 4,454,400 tokens (5 criterion shards); documented 3.5023 agrees to +4e−4 | re-weighted from the per-file numbers in `LEAD_MEASUREMENTS.md` §1; reproduces the documented value |
| X14 | Δ_ctx baseline / target | baseline **+0.143 nat** (my 4,096-token paired probe) / **+0.204** (Lead, 30,720 tokens). Target **PENDING** | `verify_b_gamma.py`: last-512 loss with state reset at 1536 vs full prefix, absolute rotary offsets kept; protocol exactness vs full-window tail = 2.4e−7 |
| X15 | GLA added params / cost / go-no-go | full per-channel low-rank gate **+46,464 params/layer = +0.93 M (+0.18 %)**; scalar input-dependent gate **+31,022/layer = +0.62 M (+0.12 %)**. Step-time cost **unmeasured**; my structural estimate is **+2–5 % (scalar)** to **+10–20 % (full, pure PyTorch)**, dominated by the secondary-chunking Python loop, not by FLOPs | arithmetic from `Papers/03_Gated-Linear-Attention` Table 1/4 + `retention_fast.py` analysis |

---

## 2. Blocking findings

### B1 — Any one-shot γ overwrite destroys the checkpoint; the plan must use a measured curriculum
**Claim:** the rescue path "reset `msr.gamma` to a long-half-life schedule, then fine-tune" is
budget-destroying; even a mild multiplicative raise is expensive; γ=1 heads are numerically
forbidden.
**Evidence (measured, `verify_b_gamma.py`, 2×2048-token windows of
`data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy`, fp32 CPU, chunkwise/chunk=128):**

| schedule | mean loss | Δ vs current | Δ_ctx |
|---|---:|---:|---:|
| current | 3.52605 | — | **+0.1435** |
| logspace τ∈[128,8192] (i.e. `reinit_gamma.py` default) | 6.22120 | **+2.695** | **−0.5748** |
| logspace τ∈[128,2048] | 6.18159 | +2.656 | −0.5360 |
| paper formula `1−2^(−5−h)` | 5.80014 | +2.274 | −0.5914 |

Lead's independent sweep agrees: ×1.02 on all heads → +0.177 nat and Δ_ctx flips negative (−0.051);
design reset → +2.0–2.6. **The model's weights are adapted to short memory; adding long memory is
noise until the weights are retrained.** Also: the paper formula produces `gamma == 1.0` exactly in
fp32 for heads 19–21 (`half-life = inf`, state never decays) — `reinit_gamma.py --formula orig` must
be removed or clamped; `preflight` only checks `gamma > 0`, not `< 1`.
**Why it changes the plan:** a plan that budgets "γ reset + 1 B token recovery" is off by the
recovery cost of ~2.3–2.7 nat on 504 M params (tens of B tokens at normal LR), i.e. it cannot fit
¥250. **Required fix:** a *curriculum* — γ (or per-head half-life) moved in small multiplicative
steps inside the main run, each step followed by measured recovery (step-loss back within a fixed
tolerance before the next step); no one-shot reset anywhere in the runbook; a hard validation
`0 < gamma < 1 − 1e−8` at load. The plan must state the number of γ stages, the step-loss budget per
stage, and the rollback rule.

**Free improvement the plan must use (verified after submission):** newly revived heads (10/22 in
layers 0–17, 6/22 in 18–19 — currently exactly-dead at γ=0.2136/0.17545) have their output path
gated by `out_proj` new columns which are exactly 0 at step 0, so **their γ can be initialised
directly to the target long-half-life schedule at zero step-0 cost**. Measured
(`verify_b_freegamma.py`, seq 256): setting heads 12–21 (layers 0–17) / 16–21 (layers 18–19) to
logspace half-life 128–8192 gives `max|Δlogits| = 0.000e+00`. This affects 192 of 440 heads
(43.6 %); only the 12 damaged live heads per layer 0–17 (16 in layers 18–19) need the expensive
ramp. The Lead's dose–response already shows the cheapest first step on live heads is "extend the
4–6 longest heads to 0.98" (+0.02–0.06 nat), so a curriculum of *selective* extensions is the only
affordable route.

### B2 — The reference chunkwise kernel is broken in bf16/fp16; every gate that evaluates on GPU is currently unrunnable
**Evidence (measured, `verify_b_kernel.py`):** with bf16 model weights and no autocast — exactly what
`eval_holdout.py` does (`from_pretrained(..., dtype=torch.bfloat16)`):
```
current code, torch.bfloat16: RuntimeError: expected m1 and m2 to have the same dtype, but got: float != struct c10::BFloat16
current code, torch.float16:  RuntimeError: ... float != struct c10::Half
```
Root cause: `modeling_retnet.py:241-242` builds `inner_mask` from a bf16 base and a
`torch.zeros_like(..., dtype=torch.float32)` branch → the `torch.where` promotes to fp32 →
`matmul(inner_scores_fp32, v_bf16)` raises. Training never hit it because `tasks/v21_resume.json`
sets `fast_chunkwise: true` (`run_task.py` then exports `RETNET_FAST_CHUNKWISE=1`), and v21 training
used the batched path. `FAST_CHUNKWISE` is read **once at import time** (`modeling_retnet.py:26`), so
`eval_holdout.py` only works if the *shell* exports the variable before Python starts; the file
itself does not set it.
**Minimal patch (verified working, byte-identical to the fast path in bf16: max|Δ|=0.000e+00):**
```python
# retnet_hf/modeling_retnet.py, inside _chunkwise_retention, right after inner_mask is built
inner_mask = torch.where(causal, gamma[:, None, None] ** delta.masked_fill(~causal, 0),
                         torch.zeros_like(delta, dtype=torch.float32)).to(q.dtype)
```
**Test that fails on current code and passes after:** tiny config, `mode="chunkwise"`,
`model.to(torch.bfloat16)`, one forward must not raise (and must match
`RETNET_FAST_CHUNKWISE=1` within 1e−2). Add it to `tests/test_parallel_chunkwise_equiv.py`.
**Why it changes the plan:** every success criterion in the plan is measured by
`eval_holdout.py`-style chunkwise evaluation; today that crashes on any GPU in bf16. A plan that
does not carry this patch + test is not executable.

### B3 — `_preflight`'s 95 %-live gate rejects the only correct surgery
**Evidence (measured):** after the validated function-preserving revival (Lead's `v21_revived2`),
the model has **290,481,068 / 504,179,896 = 57.61 %** non-zero parameters at step 0 — because all
new input columns *must* be exactly zero to keep logits bit-identical. `retnet_hf/train.py::_preflight`
raises `SystemExit` when `live/total < 0.95`. So the cold runbook cannot start; worse, anyone
"fixing" the gate by lowering the threshold re-opens exactly the E07 hole the gate was built to
close.
**Required fix:** replace the value-count gate with a **manifest + gradient-coverage** gate:
(a) the surgery writes an explicit list of structurally-zero regions; preflight asserts zero-fraction
== manifest expectation; (b) after step 1–2, a callback asserts gradient coverage per tensor *slab*
(see B4) and hard-stops with a named list otherwise. Keep a *nonzero-total* sanity check only for
regions outside the manifest. This must be a test in `tests/` (the repo currently has no test that
would catch a 42 %-dead model passing preflight).

### B4 — The prototype's gradient audit is per-tensor, not per-element, and treats NaN as "alive"
**Evidence (measured, `verify_b_surgery.py`, revived checkpoint, seq 256 = 2 chunks, 5 AdamW steps):**
```
step 1: zero-grad ELEMENTS = 242,274,496/504,179,896 (48.05 %)   per-tensor zero-grad = 72
step 2: zero-grad ELEMENTS =  34,603,008/504,179,896 ( 6.86 %)   per-tensor zero-grad = 0
step 3: zero-grad ELEMENTS = 0 (0.0000 %)                        per-tensor zero-grad = 0
dead per-head/row slabs after 5 steps: 0 ; non-finite grads: 0
```
The cascade the Lean's prototype relies on is real and completes by step 3 — I confirm it on a
**2-chunk** sequence (the Lead's probe used seq=128 = 1 chunk, which never exercises the cross-chunk
state path; identity still holds at 2 chunks: max|Δlogits| = 0.000). **But** the audit predicate
`p.grad.abs().max() == 0` cannot see a *dead head inside a live tensor*: a 64-row q_proj slab with
zero gradient passes as long as another head has gradient. It also passes NaN/inf
(`nan == 0 → False`), and AdamW on a single fixed batch drives the loss to 0.034, so "nonzero
gradient" becomes true even for pure memorisation. This is not hypothetical: the fixed
`grow_500m.py` recipe leaves heads 12–15 of layers 0–17 dead (rows 768:1024 are copied as zeros,
`fill()` only randomises rows ≥ the old out-shape) and the per-tensor audit would still go green.
**Required fix:** audit elementwise: per-head slabs for q/k/v/g (64/128 rows), per-head column slabs
for `out_proj`, per-row for ffn, plus `torch.isfinite(grad).all()`; run 2 fresh batches; report the
count of dead slabs (must be 0). Ship the β-zeroed checkpoint as the **negative control**: measured
max|Δlogits| = **7.430345** at seq 256 (Lead: 6.93 at seq 128) — the identity test must fail on it.

### B5 — `scripts/grow_500m.py` cannot be the repair vehicle, and its recipe is incomplete anyway
**Evidence:** (a) `RUNBOOK.md` §0: the 272 M checkpoints (`retnet_272m_rp`, `retnet_272m_v10`,
`retnet_272m_v13`) were deleted locally, weights only on HF; `grow_500m.py` asserts `d_model==1024`
so it cannot consume `retnet_500m_v21_export`. (b) In `fill()` the "new rows" are
`w[ow.shape[0]:, :ow.shape[1]]` — for layers 0–17 that starts at row 1024, so the previously-grown
768:1024 rows are copied as zeros and heads 12–15 stay dead forever; `fill()` never writes
`w[768:1024, :]`. (c) The in-place repair is the only route that keeps the v21 training (166 M
trained params), and it must be written against the *measured* per-layer structure (X4/X5/X6), not
against the 272 M→500 M growth assumptions.
**Required fix:** the plan's surgery spec must be an explicit tensor-region table for **both layer
classes**, with the β_new preservation rule, and must not reference `grow_500m.py` as executable.
The validated prototype (`scripts/repair/common_revive.py` → `v21_revived2`) is the right basis: I
independently confirm step-0 identity 0.000 at 2 chunks and the region list in X4/X6.

### B6 — E07's "first-step gradient-coverage stop" exists only as a comment
**Evidence:** `retnet_hf/train.py:425-430` says "另加一次梯度覆盖检查：第 1 步之后统计
grad.abs().max()==0 的参数，超过阈值直接停机", but no callback implements it (grep for
`abs().max()`, `coverage`, `覆盖` finds only the comment; the only callbacks added are the ctrl flag
and the plan watcher). `find_unused_parameters=False` only detects *missing* grads, not zero ones —
that is exactly how 338 M dead parameters trained silently for a whole run (E07).
**Required fix:** implement it as a `TrainerCallback` with per-slab manifest from B4, hard-stop, and
a unit test that feeds a deliberately dead tensor and asserts the callback raises. Without this, the
patched preflight (B3) leaves the run unprotected.

### B7 — Δ_ctx is not measurable with the current evaluator; the val glob silently includes skypile
**Evidence:** `scripts/eval_holdout.py` has no by-position or context-ablation option (confirmed by
reading; `--seq-len/--chunk-size/--batch/--max-tokens/--tag/--device/--out` only). It globs
`data_cache/pretrain_v2/*val*.npy`, which includes `skypile_val.npy` — the "5-file criterion
3.5023" is only reproducible by knowing to exclude it (Lead did; the script does not). The correct
Δ_ctx counterfactual is implementable with today's model API — I built and validated it
(`verify_b_gamma.py`): run the prefix, keep the recurrent state, run the tail with
`offset=1536`; ablate by dropping the state but **keeping the absolute rotary offset**, otherwise
the tail tokens change positions and the comparison is invalid. Exactness: suffix-with-state vs
full-window tail = **2.4e−7**.
**Required fix:** add `--by-position` (per-position loss buckets over a 2048 window) and
`--ctx-ablation` (paired state-reset counterfactual, tail = 512 tokens, split at a chunk multiple),
fix the val glob to the five criterion shards, and define "2k capable" numerically. My proposal:
`Δ_ctx ≥ +0.35 nat` with a non-positive by-position slope beyond mid-window, versus a measured
baseline of **+0.14…+0.20 nat** — and, importantly, the plan must *not* claim baseline Δ_ctx ≈ 0:
**the current model does use context beyond 256 tokens**.

### B8 — Resume/runbook traps that are still live
**Evidence:** `checkpoints/retnet_500m_v15b/checkpoint-67390/` contains
`optimizer.pt.part0 … optimizer.pt.part7` and **no `optimizer.pt`** (the local pull was split by
`scripts/_pull_parallel.ps1`; no join step exists anywhere in the repo). HF `Trainer` restores the
optimizer **and** scheduler only if `optimizer.pt` exists (`trainer.py:3523`), so resuming that
checkpoint silently restarts LR at the warmup peak (the exact self-lock documented at
`train.py:144-153`); `_sync_resume_state` only *warns*. Also: `_sync_resume_state` rewrites
`trainer_state.json` from every DDP rank (benign content, racy write), and the E18 guard protects
hot-plan extension but **not** a resume after editing the plan file — a resumed run whose
`total_steps` changed gets the old scheduler state and a mismatched cosine floor.
**Required fix (runbook):** either (a) join + verify (`cmd /c copy /b part0+…+part7 optimizer.pt`,
then `torch.load` succeeds) before any resume, or (b) mandate a fresh optimizer + explicit warmup
budget and say so in the cost table; freeze the plan JSON before launch and record its hash;
single-rank `_sync_resume_state`; assert `optimizer.pt`/`scheduler.pt` presence in the pre-launch
checklist (the remote script `scripts/linux/_resume_v21.sh` already does this correctly — reuse it).

### B9 — Budget arithmetic: the repo's own plan length cannot fit ¥250
**Evidence:** measured throughput 110,756 tok/s (F7, 1.69 it/s × 65,536). ¥250 = 17.90 h = **7.13 B
tokens pure**, **6.49 B with 10 % overhead**. `tasks/plan_ddp2.json` is **10.48 B tokens** ⇒ ¥404.
The mission's Q1/Q3 assume 5–6 B tokens, which fits — but any plan that inherits the old plan length,
adds GLA (+10–20 % step time), or spends >10 % on eval/restarts must show the arithmetic and a hard
stop *before* the balance runs out. The deadline 08:00 is for the *plan*, not the run, so wall-clock
is not the binding constraint — cash is.
**Required fix:** stage table with per-stage ¥, tokens, GPU-h and *measured* (not assumed) tok/s;
explicit overhead %, contingency, and a stop rule for "throughput below X". State the provenance of
the throughput number and re-measure it in the first hour on the paid instance (a 100-step smoke).

---

## 3. Corrections to BRIEF facts (re-derived)

* **F2 ("every one of the 82 growth-affine tensors is exactly zero")** — wrong, as already corrected
  by the Lead mid-round: **78/82 zero**; the four non-zero ones are
  `blocks.18/19.norm1/norm2.beta_new[0:256]` with absmax **0.028721 / 0.251610 / 0.041152 /
  0.209913** (verified independently). Consequence for surgery: zeroing β_new breaks step-0 identity
  (measured max|Δlogits| = 7.43) — keep it.
* **F4 ("12 live heads sit at median 0.55–0.58")** — not the global statistic. Across the 20 layers
  the 12 live heads have γ ∈ [0.1057, 0.9989], **p50 = 0.6926**, half-life **p50 = 1.89 tok, p25 =
  1.32, p75 = 7.98, max = 604**; 92.9 % of live heads have half-life < 128 (F4's "96.1 %" is the same
  quantity measured over all heads incl. dead). Layer 17's live heads are indeed all ≈0.57–0.65
  (which is where 0.55–0.58 comes from); layer 0 spans 0.11–0.96. The dead-head pattern is also not
  one value: heads 12–15 are at 0.175451–0.175453 and heads 16–21 at 0.213622 (they started from
  different `1−2^(−5−h)` values before the same weight-decay factor). ep3's live p50 = 0.8458
  (half-life 4.21) matches F4's ≈0.848. **Any plan that quotes a single γ median must say whether
  dead heads are included; the training-relevant number is live-head p50 = 0.69 / 1.9 tok.**
* **F7 (cost)** — ¥35.28/1B pure and ¥38.81/1B with overhead are ~0.7 % high; re-derived
  **¥35.04** and **¥38.54**, ¥250 = 6.49 B tokens incl. overhead. Rounding-level, no plan impact.
* **F9 ("`scripts/reinit_gamma.py` per-head rewrite" is a gap)** — stale: the script in `main` is
  already per-head (writes `gamma_h = 0.5^(1/τ_h)` with per-head logspace τ and refuses duplicate
  values). What *is* a gap: the script reads only `files[0]` (silently wrong for sharded
  checkpoints), copies only `.json/.txt` sidecar files, and its `--formula orig` yields γ=1.0 in fp32
  (half-life ∞) — see B1.
* **F10 ("use_gla makes the scalar γ learnable")** — correct: `use_gla=true` only switches
  `msr.gamma` from buffer to `nn.Parameter` (`modeling_retnet.py:98-103`); `g_proj` is a SiLU output
  gate and has nothing to do with decay. The repo's name is a misnomer; the plan must not treat
  `use_gla` as evidence of GLA.
* **X13 nuance** — the five criterion shards give **3.502742** over 4,454,400 tokens; the documented
  3.5023 differs by 4e−4 (windowing drops 9,229 tokens: 4,463,629 vs 4,454,400). Harmless, but the
  plan's gate should quote the token count it uses.

---

## 4. What I confirm is right (credit where due)

1. **Revival surgery (FPI) is correct and provably near-identity.** With β_new preserved, new input
   columns zero, middle γ_new=1 only for identically-zero residual channels, final γ_new=0, embedding
   new cols N(0,0.02): measured **max|Δlogits| = 0.000000** at seq 256 (2 chunks) and step loss
   exactly equal. The negative control (β zeroed) fails at 7.43, so the test discriminates.
2. **Gradient coverage of the revival is real and fast** (B4 caveats aside): per-element zero-grad
   fraction 48.05 % → 6.86 % → 0 % at steps 1→2→3; the cascade (out_proj new cols step 1 → new heads
   step 2 → new input cols/middle gates step 3) is exactly as claimed.
3. **The data inventory in F6 is exact to the token** (X7) — including the 5,470,698/4,463,629 val split.
4. **E06 fix is correct**: `--no_decay_1d` defaults on; I checked `Trainer.get_decay_parameter_names`
   in transformers 4.57.6 — 1-D params are in `decay_parameters` by default (the forbidden patterns
   `bias/layernorm/norm` do not match `norm1.ln_old.weight` / `gamma_new` / `msr.gamma`), and the
   subclass filter removes them; the GroupNorm weight too.
5. **E16's `accepts_loss_kwargs=False` override works**: 4.57.6 `Trainer.__init__` does
   `hasattr(unwrapped_model, "accepts_loss_kwargs")` → uses the class attribute, so the GA
   over-scaling bug cannot trigger.
6. **E22 chunke CE and E17 `save_total_limit`** are both in `main`; the export is 365 clean keys,
   `lm_head.weight` is absent and re-tied by `from_pretrained` (correct behaviour).
7. **The documented 3.5023 baseline is reproducible on `main`** with `RETNET_FAST_CHUNKWISE=1`
   (Lead measured; consistent with my X13 re-weighting), so C8's comparability question is settled:
   the baseline path *is* the training path, once B2 is patched.

---

## 5. C1–C12 status (phase 1, against the current repo; plan rows PENDING)

| C | status | note |
|---|---|---|
| C1 fact base | **PASS with corrections** | §3; F2 fixed by Lead, F4 needs the live-head framing, F6/F7/F10 confirmed |
| C2 surgery | **PASS (prototype), PENDING (plan)** | identity 0.000, gradient coverage proven; per-element audit (B4) and negative control still to be specified in the plan |
| C3 context/γ | **FAIL** | any one-shot reset: +2.3…+2.7 nat and Δ_ctx negative; no curriculum exists; Δ_ctx not measurable with current eval (B7) |
| C4 data | **PASS (inventory) / PENDING (mix)** | X7 exact; mix, acquisition, eos-boundary (`_FlatStage` E12 check exists), val disjointness still plan work |
| C5 budget | **FAIL (current repo)** | old plan = 10.48 B tok = ¥404 > ¥250; plan table absent |
| C6 gates | **PENDING** | must be numeric, pre-money, with defined minimal deliverable; see B9 |
| C7 training systems | **FAIL** | E07 coverage stop is a comment (B6); preflight rejects the surgery (B3); bf16 chunkwise eval broken (B2); resume artifact (B8) |
| C8 evaluation | **FAIL until B2/B7 patched** | baseline reproducible only with the import-time env var; no by-position/Δ_ctx; val glob includes skypile |
| C9 GLA | **PENDING / high risk** | no implementation; paper's own ablation (340 M, 7 B tok) says RetNet 16.55 → scalar data-dependent 15.56 → full GLA 14.77 training ppl, i.e. a scalar gate captures ~60 % of the gain at a fraction of the kernel risk; full per-channel needs fp32 intra-chunk + secondary chunking (finite-precision §4.3) and cannot use `retention_fast`'s closed-form T-scan (that assumes a per-head scalar chunk decay) |
| C10 runbook | **PENDING / known traps** | optimizer.part artifact, freeze-plan, pre-launch checkpoint-load check, guard-by-process-group (the remote script has the right pattern) |
| C11 risks | **PENDING** | top risks should be: γ-transition cost, revival transient, data passes, GLA kernel, budget |
| C12 consistency | **PENDING** | — |

---

## 6. Commands run (reproducible)

```powershell
# X1–X6, per-layer live structure, zero decomposition
C:\Tools\Miniconda3\envs\AI\python.exe scripts\repair\verify_b_audit.py checkpoints/retnet_500m_v21_export
# X7 token inventory
C:\Tools\Miniconda3\envs\AI\python.exe scripts\repair\verify_b_data.py
# B1 / X14: γ dose-response + exact Δ_ctx counterfactual (fp32 CPU, chunkwise 128)
C:\Tools\Miniconda3\envs\AI\python.exe scripts\repair\verify_b_gamma.py --windows 2 --threads 8
# B2 + negative control + β_new check
C:\Tools\Miniconda3\envs\AI\python.exe scripts\repair\verify_b_kernel.py
# B3/B4: cross-chunk identity + per-element gradient coverage + preflight ratio
C:\Tools\Miniconda3\envs\AI\python.exe scripts\repair\verify_b_surgery.py --seq 256 --steps 5
```
Key outputs: γ table in B1; `max|Δlogits|` = 0.000000 (revived2) vs 7.430345 (β-zeroed control),
both seq 256; per-element zero-grad 48.05 % → 6.86 % → 0 %; step-0 non-zero ratio 57.61 %;
`bfloat16/float16 RuntimeError` on the reference chunkwise path and 0.000e+00 bf16 agreement after
the one-line fix.

**What I could not verify:** GPU throughput of the revived model or any GLA prototype (the local 3070
was at 98 % utilisation by other agents' eval jobs for the whole window — I deliberately stayed on
CPU); the paid remote (off); fresh-data download bandwidth/cost; and anything plan-dependent (X8,
X9-share, X11, X13 target, X15 measured cost). The γ-curriculum *recovery* cannot be verified
without a training run; my measurements only bound the cost of the first step.

---

## 7. What PLAN_v1 must contain to clear these findings (my round-2 checklist)

1. Surgery spec as an explicit per-tensor-region table for both layer classes, β_new preservation,
   the validated FPI recipe, and the **negative control** (β-zeroed) as a required test.
2. Per-element/per-slab gradient audit with `isfinite`, fresh batches, and a hard-stop callback
   (patches for B4+B6, with tests that fail on the broken recipes).
3. Preflight replacement: manifest of structural zeros + gradient-coverage gate (B3), not a
   threshold change.
4. γ curriculum with stage count, per-stage step-loss budget, rollback, and the free
   revived-head-γ initialisation; no one-shot reset; γ ∈ (0,1) validation.
5. Eval patch: `--by-position` + state-reset Δ_ctx (absolute offsets), five-shard glob, explicit
   `RETNET_FAST_CHUNKWISE=1` (or the B2 kernel patch), baseline numbers quoted with token counts.
6. Budget table ≤ ¥250 at a *measured* throughput, with the 6.49 B-token ceiling and an explicit
   GLA slowdown assumption; stop rule if throughput < X.
7. Runbook from a cold, off instance: instance start → upload → surgery → patched preflight →
   100-step smoke with throughput measurement and step-0 identity re-check → staged run → export
   round-trip check → eval → shutdown; frozen plan hash; resume artifact handling (B8).
8. GLA go/no-go that protects the main goal: scalar input-dependent gate as the default optional
   variant (paper evidence, +0.12 % params, small kernel), full per-channel GLA only after a measured
   tok/s on the paid instance in hour 1, and only if the budget leaves ≥ 1.0 B token of contingency.
