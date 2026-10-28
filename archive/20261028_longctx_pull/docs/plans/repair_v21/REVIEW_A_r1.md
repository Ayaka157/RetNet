VERDICT (round 1, on `PLAN_v1.md`): **REJECT** — 7 blocking findings (B1–B7). Three of them
(B1 preflight/launch contradiction, B2 no early revival A/B gate, B6 disk/budget contradictions)
mean the plan as written cannot be executed to its own gates without an on-the-fly code change or
an unbudgeted risk. The diagnosis, surgery recipe, data inventory, cost model and quality target
are sound and well-evidenced; this is a “fix the execution-critical 20 %” rejection, not a
rejection of the approach.

# REVIEW_A — round 1 (independent phase + PLAN_v1 audit)

Reviewer A (numbers & evidence). Independent phase in §0–§9; plan audit in §8.
Protocol: `docs/plans/repair_v21/REVIEW_PROTOCOL.md`. Every number below is re-derived by me from
the repository; commands are in §7 and §9.

---

## 0. Independent cross-check (protocol X1–X15)

Rows X8/X11/X13/X14/X15 that depend on the plan are marked *pending PLAN_v1*; the others are final.

| # | quantity | value I derive | how |
|---|---|---|---|
| X1 | total parameters | **504,179,896** | 20×23,800,854 + 20,000×1408 + 2,816. Per-layer 23,800,854 = q 1,982,464 + k 1,982,464 + v 3,964,928 + g 3,964,928 + out 3,964,928 + ffn0 3,964,928 + ffn2 3,964,928 + 2×(ln_old 1,536 + gamma_new 640 + beta_new 640) + gamma 22 + group_norm 5,632 |
| X2 | non-zero parameters | **165,983,160** (32.9208 %) | `p != 0` over all 365 tensors |
| X3 | exactly-zero parameters | **338,196,736** (67.0792 %) | X1−X2. Decomposes exactly: matrices 325,320,704 + embedding 12,800,000 + norm-affine 76,032 |
| X4 | live hidden width / layer via q cols | layers 0–17: **768**; layers 18–19: **1024** (cols 0:1024). Residual-stream (not just q) live width is **768 in all 20 layers** — see §2.3 | non-zero cols of `msr.q_proj.weight` |
| X5 | live heads / value width / layer | q,k rows: **768 (12 heads)** 0–17, **1024 (16 heads)** 18–19; v,g rows: **1,536 (12×128)** 0–17, **2,048 (16×128)** 18–19; `out_proj` **output (residual write) rows = 768 in *all* layers**, input cols 1,536/2,048; ffn2 output rows 768 all layers | non-zero rows of q/v + out_proj cols |
| X6 | growth-affine zero pattern | **78 of 82 are exactly zero.** All 41 `gamma_new` are 0. 37/41 `beta_new` are 0; the 4 non-zero are `beta_new[0:256]` of norm1/norm2 in layers 18/19: absmax 0.0287 / 0.2516 / 0.0412 / 0.2099 | tensor check (confirms Lead 01:55 correction) |
| X7 | pretrain_v2 tokens | total **2,811,343,623**; Chinese **1,247,202,821**; EN/math **1,060,043,719**; skypile **504,097,083**; non-sky **2,307,246,540**; val 6 files **5,470,698**; **criterion 5-file eval = 4,454,400 tokens** (floor-to-2048 windows; weights CFE 42.67 %, cosmo 18.16 %, fineweb 24.19 %, math 6.71 %, wiki 8.28 %) | sum of `.npy` shapes; weights from `logs/holdout_eval.jsonl` per-file token counts |
| X8 | plan training tokens / Chinese share | *pending PLAN_v1* | stages × 65,536 token/step |
| X9 | Chinese / English passes | *pending PLAN_v1*. Reference: 6.0 B @ 55 % zh = 3.30 B zh = **2.65 passes** over 1.247 B this round, **≈3.65 cumulative** including v21 stage-0's 1.0 pass; EN 2.70 B / 1.060 B = 2.55 passes | arithmetic |
| X10 | cost per 1B tokens | **¥35.0370 pure**, **¥38.5407** with 10 % overhead. (BRIEF's ¥35.28 / ¥38.81 are computed with a rounded 110,000 tok/s; measured is 110,755.84.) 1,000 steps = 65.536 M tokens = **¥2.5258** incl. 1.1× (BRIEF/02 say ¥2.58 — arithmetic slip). ¥250 ⇒ **17.8955 h wall**, 16.2686 h training, **6.4866 B training tokens** | 13.97·1e9/(110,755.84·3600) |
| X11 | plan grand total / GPU-h | *pending PLAN_v1* | stage table re-multiplication |
| X12 | tokens per parameter | 6.49 B ⇒ **12.87 tok/nominal-param**, **39.10 tok/live-param**, **19.19 tok/new(dead)-param**; 6.0 B ⇒ 11.90 / 36.15 / 17.74 | X8 ÷ X1, X2, X3 |
| X13 | expected final held-out / Δ vs 3.5023 | *pending plan's claim*. My position (§6.4 + §9.4): target is **≤2.85, 3.2659 is only a floor**. Needs −0.65 nat; measured replay slope 0.68–0.78 nat/B ⇒ 0.9–1.0 B tokens, plus shock recovery. My expectation 2.70–2.90 (≈70–80 % ≤2.85) for a sane plan | `logs/holdout_eval.jsonl`, §9.4 |
| X14 | Δ_ctx baseline / target | **Measured baseline d_ctx = +0.2038** (Lead, 30,720-token fixed sample; my §6.5 arithmetic agrees it is non-zero). Design-γ reset costs **+2.0–2.6 nat** ⇒ 2.9–26 B recovery tokens ⇒ infeasible; ×1.02 flips d_ctx negative; top-4 heads→0.98 is +0.020 nat with **no** d_ctx gain at step 0. A credible plan is a curriculum, not an overwrite. Target: d_ctx ≥ 0.25–0.30 *after training* or an explicit downgrade | Lead `evidence/LEAD_MEASUREMENTS.md` §3; §6.5 |
| X15 | GLA added params / penalty / go-no-go | *pending annex*. Param arithmetic I can already state: per-channel log-decay needs H·d_k = 1,408 gates/layer = 28,160 params total (or d_model if one gate per channel), i.e. **≤0.006 % of the model**; cost is kernel throughput, not parameters — must be measured, not asserted | model arithmetic |

---

## 1. Corrections to BRIEF / prior documents

C1. **BRIEF F2 "In every layer the output width of q_proj/k_proj is 768 … only 12 of 22 heads
live" is false for layers 18/19.** Measured live q/k rows = **1024 (16 heads)** in layers 18/19;
live v/g rows = 2048 there. Live heads = 18×12 + 2×16 = **248 of 440**. The corrected sentence
should read: *layers 0–17 are d768/H12, layers 18–19 are input-d1024/H16, and the residual write
width of every layer is 768.*

C2. **BRIEF F2 "layers 18–19 have live hidden width 1024" is only half true.** The residual stream
dims 768:1024 are never written by any tensor (`out_proj`/`ffn2` output rows 768:1024 are exactly
zero, embedding cols ≥768 zero). They enter q/k/v/g/ffn0 only as the **constant** vector
`beta_new[0:256]` of layers 18/19's norms. So layers 18/19 are *d1024 at their inputs, but their
extra 256 channels carry a learned constant, not context*. Any "capacity restored" arithmetic must
not count them as contextual width, and any surgery must preserve `beta_new[0:256]` (the Lead's
first attempt zeroed it: max|Δlogits| 6.93, Δloss 0.1158 — consistent with this analysis).

C3. **BRIEF F6 val count**: 4,463,629 is the raw shard total; the criterion evaluator consumes
**4,454,400** tokens (per-file floor to seq+1=2049 stride, seq 2048). Use 4,454,400 and the weights
above when recomputing any weighted threshold, or the arithmetic will be off by ~0.001 nat.

C4. **BRIEF F7 cost model**: see X10. The three errors are small (¥0.24/1B, ¥0.27/1B, ¥0.05/1000
steps) but they propagate into every stage row; use ¥38.5407/1B.

C5. **BRIEF F4 "12 live heads sit at median 0.55–0.58" is not reproducible.** Measured over the
live heads (12/layer in 0–17, 16 in 18/19): **v21 median 0.6849** (min 0.1057, max 0.9989);
**ep3 median 0.8400** (min 0.1999, max 0.9985). Per-layer medians do span ≈0.55–0.70, which is
probably where the range came from, but the aggregate figures are 0.685 / 0.840 (docs/02's 0.693
is the correct one). Dead-head values are pure weight decay and differ per checkpoint:
growth-product 0.822 → v15b 0.548 → ep3 0.446 → v21 0.1754 — proof they never saw gradient.

C6. **The 338,120,704 dead count in `docs/02` and `docs/00`** = measured 338,196,736 **minus the
76,032 zero entries in 82 growth-affine tensors + group_norm biases**. Both numbers are right under
their own definition; the plan must state which one it uses.

---

## 2. Additional structural measurements (beyond X1–X7)

### 2.1 Exact zero inventory (where the 338.2 M are)

From measured non-zero per tensor (`REVIEW_A_params_v21.json`); all dead regions are exact
top-left-block complements, verified element-wise:

| family | zeros | note |
|---|---:|---|
| 18 layers × matrices | 18 × 16,711,680 = **300,810,240** | (new rows×old cols) + (old rows×new cols) + (new×new) |
| 2 layers 18/19 × matrices | 2 × 12,255,232 = **24,510,464** | out_proj/ffn2 dead rows are 768:1408, not 1024:1408 |
| embedding cols 768:1408 | **12,800,000** | 20,000 × 640 |
| growth-affine + group_norm biases | **76,032** | 41 gamma_new = 26,240; 37 beta_new; gn biases |
| **total** | **338,196,736** | matches X3 exactly |

### 2.2 Exact live inventory (where the 166.0 M are)

| family | live | note |
|---|---:|---|
| layers 0–17 (each 7,085,334) | **127,536,012** | q/k 768×768; v/g 1536×768; out 768×1536; ffn0 1536×768; ffn2 768×1536; norms 7,446 |
| layers 18/19 (each 11,542,806) | **23,085,612** | q/k 1024×1024; v/g 2048×1024; out 768×2048; ffn0 2048×1024; ffn2 768×2048; norms 8,470 |
| embedding (tied) | **15,360,000** | 20,000×768 |
| final_norm (ln only) | **1,536** | gamma_new/beta_new zero |
| **total** | **165,983,160** | matches X2 exactly |

Of the live count, **4,194,304 weights (2.5 %) read the constant 768:1024 channels** of layers
18/19 (q/k 1024×256 each, v/g 2048×256 each, ffn0 2048×256, ×2 layers) and act as a learned bias.
They are not contextual capacity.

### 2.3 What "revive 338 M" means at tensor level

The dead set splits into three functional classes (this classification matters for C2):

1. **new rows × old cols** (write-side): 18×5,898,240 + 2×5,767,168 = **117,703,616** — these can
   be made non-zero *without changing the forward* (their outputs are read only by zero columns at
   step 0). This is what `grow_500m.py` randomises.
2. **old rows × new cols + new×new** (read-side): 18×10,813,440 + 2×6,488,064 = **207,617,120** —
   must stay zero at step 0 for function preservation; they become non-zero through gradient once
   (1) and embedding new columns are active.
3. **norm-affine zeros** 76,032 + embedding dead 12,800,000 = 12,876,032; the gamma gates are the
   switch that turns class-2 gradients on.

`grow_500m.py` verbatim is **not** the right surgery for v21_export: it asserts a 272M
(d1024/L20/H16) source, it resets `beta_new=0` (destroys the trained constant offsets — C2), and
its `fill` assumes one uniform old width, so it would mis-handle the 18×768 / 2×1024 split. A new
script with per-layer `(old_d, old_vd) ∈ {(768,1536)×18, (1024,2048)×2}` and per-tensor write-side
rules is required.

---

## 3. Q1 — revival arithmetic (independent derivation)

**Compute is paid on the 504.18 M dense shell regardless.** Measured 110,756 tok/s at 504.18 M
means ¥35.04/1B; nothing about surgery changes that. So "revive vs keep 166 M live" is *not* a
token-cost trade at fixed model size: not reviving buys **zero** extra tokens. The real rejected
alternative is **shrinking** to the 166 M live core (a function-preserving crop, since all dead
weights are exactly zero): 166/504 = 32.9 % of the FLOPs ⇒ ≈¥11.55/1B ⇒ ¥250 buys ≈21.7 B tokens.

Arithmetic comparison, all [derived]:

| option | tokens for ¥250 | tokens/param | Chinchilla-fit L (from-scratch, coarse) |
|---|---:|---:|---:|
| revive 504 M | 6.49 B | 12.9 nominal / 19.2 new-param | 2.872 |
| shrink 166 M | 21.7 B | 130 live / — | 2.880 |

Chinchilla constants (A=406.4, α=0.34; B=410.7, β=0.28; E=1.69) give essentially a tie at fixed
FLOPs — the scaling law does **not** by itself favour either. What breaks the tie:
- growth literature: a grown initialisation reaches the from-scratch target quality with **up to
  ~50 % of from-scratch compute** (LiGO, [arXiv:2303.00980](https://arxiv.org/abs/2303.00980));
  6.49 B is 65 % of the 10.08 B Chinchilla budget for 504 M — inside the plausible band;
- the 338 M new params get 19.2 tok/param, i.e. Chinchilla-level exposure;
- shrink requires code work the repo explicitly cannot express today (mixed-width config,
  `docs/02` §0 note 1) and contradicts mission item 1 (use all 504 M).
⇒ **Revive is the defensible path, conditional on (a) step-0 forward preservation proved by a test
that fails on a broken variant, (b) gradient coverage proved by a 5-step audit, (c) the loss
response measured before spending — all of which the plan must specify.**

The revival is not free of quality risk: classes 1+2 are 325 M weights whose random/zero
initialisation perturbs the loss surface. Two bounded variants exist:
- **A (safe)**: randomise class 1 only where its writes land in channels read solely by zero
  columns; keep `gamma_new[0:256]=0` at layers 18/19 (preserve C2), leave rows 768:1024 of
  out_proj/ffn2 at zero and let gradient wake them (upstream grad is non-zero through layers
  18/19's trained columns). Forward is *exactly* preserved. Cost: slower wake-up.
- **B (aggressive)**: also randomise/zero-gate the 768:1024 write path at layers 18/19. This
  changes the forward and produces a step-0 loss jump that must be measured. The Lead's failed
  attempt (Δlogits 6.93) is evidence that B is dangerous unless carefully scaled.
The plan must choose A or B **by name**, give the loss measurement, and budget the recovery.

---

## 4. Q3 — data arithmetic (independent derivation)

Inventory (X7, exact). Consequences:

1. **Repetition**: 6.0 B at 55 % Chinese = 3.30 B Chinese = 2.65 passes this round; cumulative
   ≈3.65 passes after v21's 1.0 pass. Data-constrained scaling ([arXiv:2305.16264](https://arxiv.org/abs/2305.16264))
   finds **up to 4 epochs of repeated data is nearly as good as unique data** at fixed compute, so
   2.2–2.9 passes is inside the evidence-backed safe zone — *but* only if each epoch is a full,
   shuffled pass (the repo's `_FlatStage` shard-order determinism must be checked) and mixing is
   global, not "unique data exhausted then repeat".
2. **English is scarcer than Chinese in relative terms**: EN/math unique 1.060 B; a 45 %-EN mix at
   6 B needs 2.7 B = **2.55 passes**. Total mix ~2.5–2.9 passes of *everything*.
3. **Fresh data acquisition is cheap in money and borderline in wall-clock, not "unaffordable":**
   measured tokeniser/prep throughput from `data_cache/pretrain_v2/manifest.json` is
   0.52–1.35 M tok/s (e.g. CFE 1.014 B tokens in 934 s = 1.09 M tok/s). 4 B fresh tokens ≈ 1–2 h
   CPU; a no-GPU instance costs ¥0.1/h ⇒ **< ¥1 total**. The binding constraint is HF download
   bandwidth (Chinese 20k-BPE ≈ 0.27 token/byte per `docs/31` §3.1 ⇒ 4 B tokens ≈ 15 GB text:
   ≈25 min at 10 MB/s, ≈4 h at 1 MB/s) and pipeline risk (v21 burned time on 10 data bugs).
   **A plan that rejects fresh data as "too expensive" is wrong**; a plan that adopts it must
   (i) run acquisition on the separate CPU instance concurrently with GPU training, (ii) gate the
   stage start on `min_shards` actually met (E13), (iii) keep the held-out shards disjoint
   (E14), (iv) add an eos-rate audit (E09/E10: 1,000-row sample, eos fraction in [0.03 %, 0.15 %]).
4. **No local code corpus survives.** If the plan wants code/chat recovery it must either acquire
   fresh code data or use `chat_pack_v13` (552.3 M tokens) for SFT only — not as pretraining mix
   (distribution shift would pull CFE/wiki up, as v21 showed: CFE 3.852 → 3.861 after 9.3 B
   code/math tokens).
5. **Chat/val protocol**: chat-val is 833 rows = 1.7 M tokens (`chat_pack_v13/val.ids.npy`,
   269,561×2049 train). With ~1.7 M tokens its standard error is larger than the 4.45 M-token
   held-out; any chat-val criterion must be a band, not a point.

---

## 5. Q4 — budget model (independently re-derived, ready to audit the plan's table)

- unit price ¥13.97/h [AGENTS.md]; throughput 110,755.84 tok/s [1.69 it/s × 65,536].
- **pure ¥35.0370/1B; with 10 % overhead ¥38.5407/1B**; 1,000 steps ¥2.5258.
- ¥250 = 17.8955 h wall = 16.2686 h training + 1.6269 h overhead = **6.4866 B training tokens**.
- **Eval is a real budget line.** One pass over the 4,454,400-token criterion set costs
  22–111 s depending on eval throughput (40–200 k tok/s) = **¥0.09–0.43/eval**:
  - 25 evals ≈ ¥2–11 (1–4 %); 50 evals ≈ ¥4–22 (2–9 %); 100 evals ≈ ¥9–43 (3–17 %).
  - A `--ctx-ablation` probe doubles each eval (two forward passes).
  - The "10 % overhead" assumption is therefore only valid for **≤ ~50 plain evals** or
    ≤~25 evals with probes; the plan must show `eval_steps` and the probe cadence explicitly.
- A stage-table row is consistent iff `¥ = tokens × 38.5407e-9` (within rounding) and
  `GPU-h = ¥/13.97`; contingency must be a separate line, and the total must include the P1
  re-baseline, export/verify, and restart/warmup lines.

---

## 6. Q6 — success criteria and evaluation (independent derivation)

### 6.1 The documented baselines are internally consistent (I verified the arithmetic)

`logs/holdout_eval.jsonl`, weighted by per-file token counts over 4,454,400 tokens:

| eval | weighted loss | reported | check |
|---|---:|---:|---|
| ep3_full | 3.628652 | 3.628652 | ✓ |
| v21_step15000 | 2.866593 | 2.866593 | ✓ |
| v21_step17500 | 2.847053 | 2.847053 | ✓ |
| v21_final | 3.502288 | 3.502288 | ✓ |

So 3.5023 / 3.6287 are real measurements **as documented** — but see 6.2: they are measurements of
the **old parallel path**, not of the training function.

### 6.2 Baseline comparability — RESOLVED by Lead measurement (01:40), with one residual duty

- `RETNET_FAST_CHUNKWISE=1` (env var read **at import time**) + `scripts/eval_holdout.py`
  reproduces the documented per-file losses **exactly** (3.8609 / 2.8393 / 3.5005 / 2.7465 /
  3.7320; 5-file weighted **3.5023** on 4,454,400 tokens). So the criterion *can* stay anchored to
  3.5023 and no re-anchoring is required — contrary to my earlier concern, the old parallel path and
  the fast-chunkwise path agree on these checkpoints.
- Residual duty for the plan: (i) the runbook must export `RETNET_FAST_CHUNKWISE=1` for **both**
  training and every eval (including the in-trainer `eval_loss` and any probe), because the
  reference chunkwise path is bf16-broken; (ii) spend one eval point on the instance to reproduce
  3.5023 from `v21_export` *before* the budget clock starts; (iii) if it deviates by >0.02, stop
  and fix the eval path rather than proceeding.

### 6.3 Statistical validity

- 4,454,400 tokens, ~2,175 non-overlapping windows; token-level loss sd ≈ 3–4 nats ⇒ naive SE of
  the mean ≈ 0.0015–0.002; document clustering (≈1 doc/1,400 token ⇒ ~3,200 docs) raises the
  realistic SE to ~0.005–0.015. Differences below ~0.02 nat are not distinguishable; gates should
  use ≥0.03–0.05 margins.
- **Selection bias**: choosing the best checkpoint on the same 5-file set used for the success
  claim is optimistic by roughly the eval noise × best-of-N order statistic. With ~50 evals this is
  ~0.02–0.04 nat. The plan should either split val into select/report halves (e.g. per-file
  even/odd windows), or report the *last* checkpoint as the headline and the best checkpoint as
  secondary.
- Single seed, no variance estimate: any claim of "expected improvement" must be labelled
  [assumption] with a range, not a point.

### 6.4 Is 3.2659 achievable from 3.5023? — and what should the target actually be?

- Criterion 3.2659 needs **−0.2364 nat** from 3.5023 (= 3.6287 × 0.90 exactly).
- Measured slopes (same evaluation protocol):
  - v21 stage-0 (ep3 → step 15 k, 0.983 B tokens): **−0.775 nat/B**; to step 17.5 k (1.147 B):
    −0.119 nat/B. Combined −0.682 nat/B, ending at **2.8471**.
  - v21 code/math+SFT phase (1.147 B → 10.476 B): **+0.0702 nat/B** (catastrophic forgetting).
  - chat-val recovery during 0.92 B SFT tokens: 4.546 → 2.4595 = −2.27 nat/B (fast recovery of a
    degraded distribution is possible).
- **The 3.2659 criterion is far too weak.** The same data mix, on the same evaluator, already
  reached 2.8471 once; the current checkpoint is only 0.65 nat away from that state. A replay to
  ≤2.85 needs ≈0.9–1.0 B tokens at the measured first-pass slope. **⇒ The plan's primary quality
  target must be ≤2.85 (I would accept ≤2.90 with uncertainty), with 3.2659 demoted to "floor /
  no-regression" and >2.85 flagged as a quality failure even if it beats 3.2659.**
- The *surgery and γ curriculum* are the real risk to this claim, not the forgetting: a design-γ
  reset (+2.0–2.6 nat) would consume 2.9–26 B recovery tokens (infeasible); a ×1.02 all-head raise
  (+0.177 nat, d_ctx flips negative) would consume 0.26–1.5 B and produce no context gain. So the
  plan must keep shock ≤~0.10 nat total and prove the context measure improves *during* training.
- Minimal deliverable if gates fail: beat 3.5023 by ≥0.10 nat on the fixed evaluator, all-504 M
  non-zero with gradient coverage, d_ctx ≥ baseline, chat-val ≤2.46+0.10 — plus the measured slope
  table and fixed evaluator as reusable assets.

### 6.5 "2k capable" and Δ_ctx — the physics the plan must respect

- Single-head half-life = ln2/(1−γ). Design values `1−2^(−5−h)` for h=0…11 are
  0.96875…0.999985 ⇒ half-lives **21.8…45,426 tokens**; live-head *current* medians are 0.685
  (v21, half-life 1.86) and 0.840 (ep3, half-life 4.0).
- Effective span per head across L=20 layers ≈ L/(1−γ): v21 ≈ **63 tokens**, ep3 ≈ **125 tokens**,
  design h=0 ≈ **640**, h=2 ≈ **2,500**. **γ ≥ 0.9902 is the threshold for a single head's
  20-layer receptive field to reach 2048** — "ep3 γ = 0.848" is *not* 2k-capable.
- **Measured baseline Δ_ctx = +0.2038** (Lead, 30,720-token fixed sample), i.e. the v21 model
  already gains 0.20 nat from 256→2048 context even at γ median 0.685. Any plan text that says the
  baseline context is ~0 is wrong.
- **Measured dose–response (Lead, same sample; base loss 3.3134):**

  | γ intervention | Δloss at step 0 | Δ d_ctx | verdict |
  |---|---:|---:|---|
  | all heads ×1.02 | +0.177 | **−0.051** (flips negative) | not useful |
  | all heads ×1.05 | +0.318 | −0.160 | worse |
  | design-formula reset | **+2.0…2.6** | (large) | **infeasible**: recovery 2.9–26 B tokens |
  | floor 0.90 | +0.278 | +0.154 (still < base) | not useful |
  | top-4 heads → 0.98 | **+0.020** | +0.201 (no gain) | cheap, but unproven |
  | top-6 heads → 0.98 | +0.058 | +0.182 | cheap, unproven |
  | 18/19 1024-gates on | +0.224 | +0.206 (no gain) | not a free win |
- ⇒ A defensible context plan is a **curriculum**: start from the cheap top-4/6-head extension
  (+0.02–0.06 nat) and raise more heads *gradually during training* so the model adapts, with a
  measured recovery budget per step; it must not claim a step-0 d_ctx win (there is none) and must
  define the success threshold on the *trained* model. The honest target is d_ctx ≥0.25–0.30 after
  training (≥1.2–1.5× baseline) or an explicit written downgrade of mission item 2.
- Δ_ctx definition from the prior plan (`mean(L(256) − L(2048))` on the last 256 positions) is
  sound; add a by-position shape check (buckets 1792–2047 not worse than bucket 0–255 by >0.05 nat)
  so "2k capable" is not a single scalar.

---

## 7. What I verified myself (commands + observed output)

All of these I ran; outputs are in `docs/plans/repair_v21/REVIEW_A_*.json`:

1. `python scripts/repair/verify_a_params.py checkpoints/retnet_500m_v21_export --full --out REVIEW_A_params_v21.json`
   → `total=504,179,896 nonzero=165,983,160 dead=338,196,736`; per-tensor live row/col ranges and
   exact top-left-block structure for all 20 layers; group_norm.bias zeros; 78/82 affine zeros;
   spectra for layer 18/19 slices.
2. `python scripts/repair/verify_a_data.py --dump REVIEW_A_data.json` → 62 `.npy` headers summed:
   2,811,343,623 / 1,247,202,821 / 504,097,083 / 4,454,400-eval-derivation; also chat_pack_v13
   552,330,489 (269,561×2049 int16) and val 1,706,817 (833×2049).
3. `python scripts/repair/verify_a_extra.py` → γ per checkpoint (ep3 0.840, v15b 0.835, growth
   0.896, v21 0.685 medians; dead-head decay chain 0.822→0.548→0.446→0.175) and exact weighted
   means of all 5 `holdout_eval.jsonl` records.
4. `python scripts/repair/verify_a_budget.py` → X10/X12 arithmetic; eval-cost table; passes table.
5. Read: BRIEF, REVIEW_PROTOCOL, config.json, `scripts/repair/analyze_weights.py`,
   `scripts/grow_500m.py`, `retnet_hf/modeling_retnet.py` (GrowthLayerNorm, FAST_CHUNKWISE at
   import time), `scripts/eval_holdout.py`, `docs/02`, `docs/30`, `docs/31`, `docs/23` grep,
   `logs/holdout_eval.jsonl`, `logs/repair_verify.json` (Lead's failed surgery attempt),
   `tasks/v21_resume.json`, `tasks/plan_ddp2.json`.

**Could not verify (yet):** a dtype-correct chunkwise re-measurement of ep3/v21 (Lead owns,
`common_eval.py`); the local 3070 throughput; the actual fresh-data download bandwidth; the 272M
source checkpoint no longer exists in the repo, so "trained at d1024" is inferred from the measured
non-zero structure + the growth scripts, not from a direct 272M↔500M weight diff; GLA kernel cost
(likely unmeasureable until implemented).

---

## 8. PLAN_v1 audit (C1–C12, blocking findings, corrections)

Inputs: `PLAN_v1.md` (954 lines), planner artifacts (`scripts/repair/plan_*.py`,
`logs/repair_v21_planner/*`), Lead evidence (`evidence/LEAD_MEASUREMENTS.md`), and my own
re-runs. Executed by me: `verify_a_plan_surgery.py` (identity/non-zero/grad on the planner's
`logs/repair_v21_planner/revived`), `verify_a_slab_wake.py` (5-step slab behaviour),
`verify_a_mix.py` (mix/passes), `verify_a_revive_check.py` and `verify_a_trace.py` (Lead's
revived checkpoints). Records: `REVIEW_A_plan_surgery_check.json`, `REVIEW_A_slab_wake.json`.

### 8.1 C-row table

| row | verdict | evidence |
|---|---|---|
| C1 fact base | **PASS** (minor corrections) | plan adopts my corrected X1–X7 (504,179,896 / 165,983,160 / 338,196,736 / 18×d768+2×input-d1024 / write-width 768 / 78-of-82 / 4,454,400 / ¥38.5407). Two residual claims off: “61 tok/live-param” (actual 10.476 B/165.98 M = **63.1**), “per-source EN passes 1.79 each” (see §8.3). |
| C2 surgery | **FAIL** | identity claim is **true** (I re-measured on real tokens: max&#124;Δlogits&#124; = 0.000e+00 on `logs/repair_v21_planner/revived`, fp32 CPU; non-zero at rest 296,510,377 = plan's number). But (a) B3 “all 504 M used / 0 zero-grad” is not supported at parameter level; (b) the promised test files (§3.5) do not exist; (c) B5 identity gate is specified on CUDA with exact equality. |
| C3 context/γ | **FAIL** | the dose–response is honestly incorporated and “curriculum not overwrite” is right. But the plan's “Never: opening layers-18/19's 768:1024 gate” is **not enforced** and is false in practice — see B3; and the “2k-capable” threshold is not discriminative — B4. |
| C4 data | **PASS** | my independent header sum reproduces every number: 2,811,343,623 total, 1,247,202,821 zh, 504,097,083 skypile, 4,454,400 criterion; repair_main 46 shards/2,307,246,540/54.06 %; repair_anneal 30 shards/1,499,835,100/83.16 % (exact); val_pack 2,175×2049 = 4,454,400 ✓; `_FlatStage` samples globally over sorted shards (HF RandomSampler over concatenated rows) so the “not unique-then-repeat” claim is correct. Per-source EN pass numbers wrong (bounded correction). |
| C5 budget | **FAIL** | training arithmetic checks out exactly (86,000 steps ¥217.22 incl 10 %, lines sum, 234.88 + 15.12 = 250.00). But B6: staging line, S5 vs contingency/GLA contradiction, mislabeled GPU-h column. |
| C6 gates | **FAIL** | good gate structure and stop rules, but B2 (no early A/B revival gate before the ¥35 heal) and B4 (context gate) and the too-loose G1 band. |
| C7 systems | **FAIL** | B1: the run cannot start — revived model is 58.81 % non-zero and `_preflight` raises SystemExit below 95 % (`retnet_hf/train.py:226-236`); no exemption patch is specified, and the only escape hatch (`plan_verify.py --save-woken`) saves the post-audit overfit state. B6 disk/checkpoints. |
| C8 evaluation | **PASS (conditions)** | baseline reproduction is right (`RETNET_FAST_CHUNKWISE=1` → 3.5023; plan spends a P0 eval point on it); headline = last checkpoint avoids selection bias; per-file weights correct. Conditions: B4 threshold, B5 identity path, P1 patch delivery. |
| C9 GLA | **PASS (conditions)** | annex is well specified (grouped GLA, 3,520 params, function-preserving reparameterisation, go/no-go, default NO-GO) and correctly demoted to stretch. Condition: its ¥8 cannot be paid under S5 (B6). |
| C10 runbook | **FAIL** | B1 + B7 (patches/config files not delivered; broken step-7 command; missing write-config step). |
| C11 risks | **PASS (conditions)** | register is honest (R3 revival hurts is the right risk); add the revival transient the Lead just measured (+0.08 nat over 0.82 M tokens) and the disk risk; R3’s P=0.25 should move up. |
| C12 consistency | **FAIL** | B3 (two irreconcilable statements about the 768:1024 gate), B6 (three budget arithmetic inconsistencies), C4 per-source passes, “step 3 = 504,179,896” vs Lead’s step-5 504,179,894 vs my step-3 504,179,895 (all three audits disagree by ≤5 entries — harmless, but the plan must quote a defensible statement, not “100.0000 %”). |

### 8.2 Blocking findings

**B1 (C7/C10) — the training run cannot start from the plan's own start state.**
Claim: runbook step 4 launches `run_task.py --config tasks/repair_v21_r1.json` with
`model_dir = checkpoints/repair_v21/revived`.
Evidence: `retnet_hf/train.py::_preflight` computes `live/total` and raises
`SystemExit("[preflight] 有效参数只有 58.81% …")` when `< 0.95` (`train.py:226-236`; the plan itself
cites this rule). The surgery output has **296,510,377/504,179,896 = 58.81 %** non-zero by design (I
re-measured it). There is no exemption flag and no patch P for it in Appendix A; the only available
escape hatch is `plan_verify.py audit --save-woken`, whose own help text says “used to pass the
trainer preflight” — but that saves the model after 5 AdamW steps at lr 1e-4 on a single batch,
whose loss collapsed 3.81 → 0.054 (overfit to that batch). Launching from that state silently
starts training from a polluted checkpoint.
Why it changes the plan: as written the run dies at step 0 (or is made to run by using the polluted
checkpoint). Either way the plan is not executable as specified.
Required fix: (i) add an explicit, logged preflight exemption for this run
(`--allow_live_below 0.95` or equivalent) whose justification is the identity + 5-step gradient
audit record; (ii) launch run 1 from the **unmutated** `revived` weights; (iii) if `--save-woken` is
ever used, run the audit at `lr=0` (forward/backward only) or reload the pre-audit weights before
launch — never train from the post-audit state; (iv) add a P0 assertion that after 5 steps the
in-training live ratio is ≥ 0.9999.

**B2 (C6) — no early A/B gate on the revival transient; the first gate is ¥35 and 0.917 B too late.**
Claim: the revived model trains like the unrevived one (the plan treats revival as neutral/upside,
R3 P=0.25, and its first gate is G1 at 14,000 steps / 0.917 B / ≈¥35).
Evidence: the Lead's new A/B (400 steps = 0.82 M tokens, seq 2048, lr 5e-5, one CFE shard, fixed
8-window val) shows control 3.8191→3.7506 (**−0.0685**) vs revived 3.8191→3.8336 (**+0.0145**), and
Δ_ctx 0.235→0.192 (control) vs 0.235→0.166 (revived). Even at this tiny sample the revived arm is
≈0.08 nat worse over 0.82 M tokens, and there is a visible context regression. The plan's risk
register does not include this measured transient, and discovering it only at 0.917 B costs ¥35.
Why it changes the plan: the whole 5.6 B-token budget assumes the heal works; a recoverable
transient is fine, a compounding one is not. A 0.1 B A/B costs ≈¥5.5–8.3 (2×1,500 steps ≈ 0.197 B
tokens = ¥7.58 + 2 criterion evals ≈ ¥0.7) — 3 % of budget — and converts an unbounded risk into a
gate.
Required fix: add an **A0 gate before the heal budget**: two short runs (revived vs unrevived) on
the same data/LR/val, ~1,500 steps each (0.098 B each), accept revived iff
`criterion_revived ≤ criterion_control + 0.05` at the same token count; else fall back to
unrevived for R1 and either freeze read-side columns for the first ~0.5–1 B (write-side-only
warmup) or lower the LR on revived parameters (param-group multiplier 0.3–0.5). Budget the ~¥8 by
cutting D 6,000→4,000 steps (¥4.9) and drawing the rest from contingency after fixing B6.
Secondary: the Lead's measurement is 8 windows only (SE ~0.03), so it is evidence of a *possible*
transient, not proof. The A0 gate should use ≥100 windows (the full criterion eval) so the
accept/reject rule has power.

**B3 (C2/C3/C12) — the “never open layers-18/19's 768:1024 gate” claim is false, and “all 504 M
used / zero-grad = 0 from step 2” is only true at tensor granularity.**
Claim: §3.2 rule 3 sets `gamma_new[0:256] = 0` at layers 18/19, §4.2 lists “Never: opening
layers-18/19's 768:1024 gate”, §3.4 claims 504,179,896/504,179,896 non-zero and 0 zero-grad params
from step 2; the slab is counted as used.
Evidence (my independent 5-step run on the planner's own artifact `logs/repair_v21_planner/revived`,
`REVIEW_A_slab_wake.json`):
- step 1: `out_proj`/`ffn.2` rows 768:1024 in layers 18/19 have **grad_absmax = 0.0 exactly**;
- `gamma_new[0:256]` of those norms are **0 at surgery but are ordinary trainable parameters with
  non-zero gradient** — they move to 1.0e-4 after step 1, 2.0e-4 after step 2, 5.0e-4 after step 5;
- from step 2 on, the slab gets gradient (2e-6…7.5e-6) **because those gates self-open**, not
  because anything was scheduled;
- at lr 1e-4 that gate reaches ~0.1 within ~1,000 steps — i.e. the “constant-bias” 768:1024 block
  becomes a live read path inside the heal stage, which is exactly the perturbation the Lead
  measured at **+0.224 nat, no Δ_ctx gain** when turned on at t=0.
Why it changes the plan: the plan simultaneously (a) relies on that block staying gated (“never”),
(b) claims all parameters are used, and (c) does not budget the loss drift caused by them opening
mid-heal; and its per-tensor `zero_grad` audit cannot see a zero-gradient slab inside a tensor that
has other live rows. Also, if the plan *did* freeze the gates as written, 2,883,584 entries (rows
768:1024 of out_proj+ffn2 at layers 18/19 = 2×2×256×2816 = 0.572 %) would be non-zero-at-surgery
but forever unused.
Required fix — pick one and write it into §3.2/§4.2 and the tests:
(a) **freeze** `gamma_new[0:256]` of layers 18/19 for the whole run (`requires_grad=False`, excluded
    from the optimizer and from decay groups) → then the honest statement is
    “504,179,896 non-zero; **502.7 M gradient-covered; 2.88 M (0.57 %) gated and unused**”, and the
    plan must state that mission item 1 is satisfied for 99.43 % of parameters with a written
    reason; or
(b) **schedule** the opening deliberately (e.g. at γ2 time) and budget the measured +0.224 nat /
    its recovery at 0.05–0.15 nat/B (▲ 1.5–4.5 B tokens, i.e. **not affordable** in this budget) —
    in practice this means (a) for v2.
In both cases: add a **per-slab audit at step 5 and step 2,000** (rows 768:1024 of out_proj/ffn2 at
layers 18/19, and `gamma_new[0:256]` of norm1/norm2 at layers 18/19) with an expected-zero list,
and stop counting this slab as “used” in the all-parameter claim.

**B4 (C6/C8) — the “2k capable” success criterion does not measure context.**
Claim: §2.5/§4.4 define 2k-capable as `Δ_ctx ≥ +0.20`, `Δ_ctx ≥ Δ_ctx₀ − 0.02`, and last-256
loss improving by ≥0.50 nat.
Evidence: baseline `Δ_ctx = +0.2038` (Lead) / +0.2022–+0.2385 (planner ctxprobe). A gate at
+0.20 is therefore “no regression”, not capability. The “last-256 improves by 0.50 nat” condition is
implied by the primary criterion improving by 0.65 nat (if the whole distribution improves, the
last-256 slice improves with it) — it is a general-quality statement, not a context statement.
Meanwhile the Lead's revived A/B shows Δ_ctx **drops** (0.235→0.166) and the dose–response shows
every all-head γ raise degrades Δ_ctx at step 0; the plan's γ1/γ2 have *no measured* Δ_ctx gain
(top-4→0.98: +0.2009 vs 0.2038, i.e. flat).
Why it changes the plan: mission item 2 (“handles 2048 context”) cannot be claimed on this gate; a
plan that reports “2k capable” from it would overstate the result.
Required fix: (i) define a context-specific threshold, e.g. `Δ_ctx ≥ +0.25` (≥ +0.05 over
baseline) **and** `[L_last256(2048) − L_last256(256)]` improving by ≥0.03 nat relative to baseline
(both measured on the fixed criterion with ≥2,000 windows), plus the by-position shape check;
(ii) add a written downgrade: if only “maintained”, the report must say “long-decay heads present
and trainable; 2k advantage maintained, not proven improved”; (iii) measure at P0 and at G3 with
the same probe; (iv) consider the cheap experiment the Lead suggested (fine-tune 0.1–0.2 B on the
top-4-γ model and re-measure Δ_ctx) before claiming anything at G3.

**B5 (C2/C10) — G0.3's exact-equality identity gate is specified on CUDA; it can false-fail P0.**
Claim: runbook step 3 runs `plan_verify.py identity … --seq 512 --device cuda`, gate G0.3 requires
`max|Δlogits| == 0.0`.
Evidence: the planner's own identity measurement (§11.4) is fp32 **CPU** and returns exactly 0.0;
my independent re-run also gets exactly 0.0 on CPU fp32. Widening a matmul's K from 768→1408 adds
exact-zero products, but cuBLAS changes its reduction tree/order, so 1-ulp differences are possible
on CUDA; an exact `== 0.0` gate then refuses to run (`plan_verify.py` "refuse to run" semantics).
Also the plan's §3.3 says “bit-identical, not merely close” — true on CPU/fp32, not guaranteed on
CUDA/bf16.
Required fix: run the identity gate on CPU fp32 (seq 256–512, ≈20–40 s for two forwards) or define
it as `max|Δlogits| ≤ 1e-6 × max|logits|`; record both CPU (exact) and GPU (tolerance) numbers in
P0. Keep the beta-zeroed 6.93 delta as the “test has teeth” control.

**B6 (C5/C7) — budget, contingency and disk arithmetic are internally inconsistent.**
Claim: total committed ¥234.88 + contingency ¥15.12 = ¥250.00; S5 hard stop at ¥236; GLA pilot
¥8 from contingency; `save_total_limit=10`.
Evidence/corrections:
1. the staging line prints “2 h @ ¥0.1/h” in the GPU-h column (0.20) but ¥0.50 in the ¥ column;
   the stated total 17.66 only works with **¥0.20** (5.59+4.89+2.79+0.20+4.19 = 17.66).
2. **S5 stop at ¥236 leaves ¥1.12 over committed spend.** Any >10.6 % overhead (the plan's own
   10 % + the explicit P0/boundary/final lines are separate) triggers the stop before the 86,000
   steps complete; and the GLA pilot (234.88+8.00 = ¥242.88) is **above the S5 threshold** — the
   annex cannot be funded under the plan's own hard stop. Fix: raise S5 to ¥244–246 **or** cut
   committed lines by ~¥8; state explicitly which.
3. `save_total_limit=10` × two run directories = up to 20 checkpoints; each is model 2.0 GB +
   8-bit optimizer ≈ 0.6–1.5 GB + scheduler/rng ⇒ **2.6–3.5 GB**, so 52–70 GB. v21's instance had
   41 GB free at start and `scripts/linux/_disk_guard.py` deletes checkpoints when free space
   <10 GB — the same mechanism that lost the 2.8471 checkpoint in v21 (E17). The runbook must
   compute `df -h` in P0, cap `save_total_limit` at 4 per run, delete run1's `checkpoint-*` after
   R2 starts (keep the root export + the C-end copy), and explicitly protect
   `checkpoints/retnet_500m_repair_heldout` from the guard.
4. “GPU-h (incl. 10 %)” column is mislabeled: the per-line values are pure (0.9175 B/110,755.84/3600
   = 2.301 h); the 10 % is added once at the subtotal (14.136→15.550, ¥197.47→¥217.22). Fine
   arithmetic, wrong header — fix before someone double-counts.
5. G1 “spend ≈¥32” is pure-only (14,000 steps × ¥2.2957 = ¥32.14; incl. overhead ¥35.36); G2/G3
   quotes are overhead-inclusive. State one convention.

**B7 (C10) — the runbook is not executable as written (missing patch files, config files, broken
command).**
Evidence: (i) runbook steps 3/5/7 call `scripts/eval_holdout.py --by-position --ctx-ablation` —
these flags do not exist (`scripts/eval_holdout.py` has only `--max-tokens`, `--tag`, etc.);
Appendix A P1–P3 are prose, no patch files were delivered, yet step 0 says “copy … the patch
files to the remote”; (ii) `tasks/repair_v21_r1.json` / `plan_repair_r1.json` are printed in §6.4 as
JSON but no runbook step writes them; (iii) step 7's first `python -c` reads the safetensors header
with `json.load(open(p,'rb').read(8))` — malformed (the heredoc version below it is correct); (iv)
§3.5 says the six tests are “each a real test file”, but `tests/` contains only the older
`test_growth_trainable.py` / `test_live_params.py` / `test_no_decay_1d.py` / `test_val_disjoint.py` /
`test_eos_present.py` / `test_parallel_chunkwise_equiv.py` — no `test_surgery_identity.py`,
`test_beta_bytes_preserved.py`, `test_grad_coverage_5step.py`, `test_ffn0_rows_and_outproj_rows.py`,
`test_ddp_no_unused.py`.
Why it changes the plan: P0 is billed GPU time (¥5.6) and every missing artifact becomes an
on-the-fly code change during execution — the exact failure mode the plan is trying to avoid.
Required fix: deliver P1/P3 as actual files (or inline `sed`/`patch` commands) in `PLAN_v2`'s
appendix; add a runbook step “write `tasks/*.json` from §6.4”; fix step 7; either deliver the six
tests or mark them “to be written in P0 as part of the code-freeze step” with time budgeted.

### 8.3 Corrections of numbers

| # | plan statement | corrected value | arithmetic |
|---|---|---|---|
| 1 | per-source EN passes “fineweb 1.79, cosmopedia 1.79, math 1.79” | **fineweb 1.84, cosmopedia 1.89, math 1.97** (total 1.8766 unchanged) | A+B = 3,801,088,000 × source/main (831.6/664.5/250.3 M) + C = 1,441,792,000 × source-share in anneal (97.4/96.8/48.6 M); ÷ unique 504.77/403.36/151.92 M |
| 2 | staging “2 h @ ¥0.1/h … ¥0.50” | **¥0.20** (total 17.66 then correct) | 2×0.1 = 0.20 |
| 3 | “62 files sum 2,816,814,321 incl val; 56 training shards = 2,811,343,623” | correct | 2,811,343,623 + 5,470,698 = 2,816,814,321; 46+10 = 56 |
| 4 | “61 tokens per live parameter” | **63.1** | 159,857×65,536 = 10.476 B; /165.98 M = 63.1 |
| 5 | “non-zero 504,179,896/504,179,896 at step 3; zero-grad 0 from step 2” | tensor-level true; **parameter-level overstates by 2.88 M** (B3) | rows 768:1024 slab 2×out+2×ffn2 = 2×2×256×2816 = 2,883,584 |
| 6 | “Δ_ctx ≥ +0.20” is 2k-capability | it is “no regression” (baseline +0.2038) | B4 |
| 7 | G1 “spend ≈¥32” | ¥32.14 pure / ¥35.36 incl. overhead | 14,000×2.2957 vs ×2.5258 |
| 8 | “GPU-h (incl. 10 %)” per line | column is pure GPU-h; 10 % added at subtotal | B6.4 |

### 8.4 Non-blocking suggestions

1. **G1 band**: 3.20 passes even the pessimistic scenario (heal slope 0.33 → final 3.07). Tighten
   the “on track for T1” boundary to ≤3.08 (slope 0.46) and treat 3.08–3.20 as “continue but
   pre-commit to T2 and cut D/C”, so the gate actually discriminates T1.
2. **“first genuinely 2k-capable path”** (§4.2 γ1): 0.98 gives per-layer mean lag 50 tokens, ×20
   layers ≈ 1,000-token mean span; to reach 2,048 mean span you need γ ≥ 0.9902. Keep the claim
   calibrated (“1k-scale extension + long-memory bank”) until Δ_ctx shows a real gain.
3. **Dead-head γ from the design formula** (γ = 1−2^(−5−h) for h=12…21 ⇒ 0.9999924–0.9999995,
   effective span 2.6 M–45 M tokens) is numerically extreme for a chunkwise kernel (`γ^C` ≈ 1).
   Consider capping new-head half-lives to a band (e.g. 8k–64k tokens, the existing
   `--gamma-cap-half-life` machinery) so the state carries a finite memory and the guard does not
   clip them.
4. **chat-val protocol**: plan says ≤2.60 but does not specify which chat-val file/metric
   `scripts/eval_chat.py` uses, and its 833-row/1.7 M-token SE is larger than the criterion's.
   Fix the tag and report the baseline 2.4595 with its CI.
5. **A/B probe design**: for A0 use ≥100 criterion windows, not 8; report paired per-window delta.
6. **`--save-woken`** should be removed from `plan_verify.py` or hard-fail when `--steps>0 and
   lr>0`, to eliminate the trap rather than document it (B1).
7. **Fresh-data rejection**: the reasons are sound, but the “≥4 h wall-clock slack” condition has
   no owner/clock in the runbook; either wire it into S5 or leave A0 out of v2.
8. **Plan's per-domain T1 profile** (CFE ≤3.14, cosmo ≤2.35, fineweb ≤2.85, math ≤2.25, wiki ≤2.98)
   sums to 2.854 correctly, but it is *not* the v21@17.5k profile (3.219/1.974/2.939/2.580/2.791).
   State that it is one feasible combination, so a per-domain miss does not read as a failure of
   the whole claim.

### 8.5 What I verified myself for this audit (commands + observed output)

- `verify_a_plan_surgery.py` on `logs/repair_v21_planner/revived`: nonzero at rest
  **296,510,377** (plan: 296,510,377 ✓); identity on real CFE tokens (fp32 CPU, seq 256):
  `max|dlogits|=0.000e+00`, `|dloss|=0.000e+00` (orig 3.807112 = revived 3.807112) ✓; one
  backward: b18/b19 out_proj & ffn2 grad rows 768:1024 = **0.0**, rows 1024:1408 = 0.0 at step 1;
  `final_norm.gamma_new` grad 0.0063 ≠ 0; after steps: nonzero 411.3 M → 504,179,896 → 504,179,895.
- `verify_a_slab_wake.py`: 5-step trace of the 768:1024 slab and the gating `gamma_new[0:256]`
  (0 → 1e-4 → 2e-4 → 3e-4 → 4e-4 → 5e-4), slab grad 0 at step 1, 2e-6…7.5e-6 from step 2 ⇒ B3.
- `verify_a_mix.py`: exact token sums and per-source passes in §8.3.1.
- `verify_a_revive_check.py` (Lead's `v21_revived2`): identity 0.0; nonzero at rest 290,481,068;
  after 3 steps 504,179,891 (5 zeros) — consistent with Lead's 504,179,894/5 steps.
- `retnet_hf/train.py:226-236` (`live < 0.95 → SystemExit`), `scripts/repair/plan_verify.py`
  `--save-woken` help text, `retnet_hf/data.py::_FlatStage` (global mixing + eos id 2 boundary
  check), `scripts/repair/plan_build_data.py` (exists ✓), `scripts/eval_chat.py` (exists ✓),
  `tests/` listing (promised surgery tests absent).
- `verify_a_eos.py`: CFE shard id 1 = 3,587/5 M (0.0717 %), id 2 = 3,586 (0.0717 %) — plan's audit
  band [0.03 %,0.15 %] passes, but it should count **id 2 (eos)** to match `_FlatStage`'s check.

### 8.6 What I could not verify

- the 0.1 B A/B itself (not run; costs money — the plan must run it);
- CUDA exact-identity behaviour (B5) — needs the instance;
- disk sizes on the retained remote instance (B6.3) — remote is off; P0 must `df -h`;
- GLA kernel cost/benefit — no implementation;
- 2× PRO 6000 throughput on the revived model (plan G0.7 covers it).


---

## 9. Supplement — lineage, surgery and γ facts established after the independent phase

### 9.1 "Is `blocks.18/19.q_proj[:, 768:1024]` trained or random?" — answered from code + weights

`archive/20261019_instance_pull/scripts/grow_272m.py` inserted layers 18/19 as: q/k/v/g/ffn.0 =
`randn·0.02`, **out_proj = 0, ffn.2 = 0**, ln_old = identity, gamma_new = beta_new = 0, gamma =
design formula. The 500M growth (`grow_500m.py` old E01 version) then copied the 272M top-left and
zeroed the new rows/cols, and set gamma_new = 0. Consequences, all verified against weights:

| fact | measured evidence |
|---|---|
| dead rows of `out_proj`/`ffn2` at layers 18/19 are **768:1024** (not 1024:1408) | 500M growth product and every later checkpoint differ by **exactly 0.000e+00** in those rows |
| gradient analysis explains it | those rows write residual dims 768:1024, which are never read (all downstream gamma_new on that block is 0) ⇒ symmetric-zero initialisation + zero gradient forever |
| `q/k/v/g` cols 768:1024 in layers 18/19 are **nonzero random-0.02 values carried from 272M**, never trained on token-dependent input | max&#124;Δ&#124; vs growth product is 0.13–0.26 after v15b/ep3/v21 (they did train later, but only on a *constant* input path: `beta_new`) |
| q/v slices are not random any more | v21 layer-18 q[0:768,0:768] kurtosis 3.18, sv_frac_top32 19.8 vs random-probe (std 0.0266, kurtosis 1.80, from `probe_500m`) |
| the 4 live `beta_new[0:256]` are inherited, not new | growth product already has absmax 0.0032; v21 has 0.0287/0.2516/0.0412/0.2099 — they trained during v21 |
| γ decay chain proves dead heads got no gradient | dead-head γ: growth 0.822 → v15b 0.548 → ep3 0.446 → v21 0.1754 (layers 0–17) and 0.6672 → 0.543 → 0.2136 (layers 18/19 heads 16–21) |

⇒ For the plan's C1/C2 text: layers 18/19 are **input-d1024 / write-768** layers; the 768:1024
block carries a *constant* trained bias, and the residual write width is 768 in **all** layers.
"All 504 M used" requires a deliberate decision to open the 768:1024 write path (which the
validated surgery does **not** do — see 9.2).

### 9.2 Surgery verification — Lead's claim reproduced independently, with the honest count

My independent run (`scripts/repair/verify_a_revive_check.py`) on
`checkpoints/repair_probe/v21_revived2`:

```
identity max|Δlogits| = 0.000e+00 ; |Δloss| = 0.000e+00
step 1: zero_grad=72 ; nonzero=386,428,076 ; zeros_left=117,751,820
step 2: zero_grad=0  ; nonzero=484,912,310 ; zeros_left=19,267,586
step 3: zero_grad=0  ; nonzero=504,179,891 ; zeros_left=5
```

So the Lead's "504,179,894 after 5 steps, 0 zero-grad params from step 2" is **confirmed**. The
cascade mechanism (worth a sentence in the plan): residual dims 768:1408 carry the new random
embedding columns, so `final_norm.gamma_new` gets gradient at step 1; that opens the gradient path
back into residual dims 768:1408 at step 2, then the whole write path wakes. Two caveats the plan
must state honestly:
1. the **checkpoint at rest has 290,481,068/504,179,896 non-zero** — "all 504 M used" only becomes
   literally true after ≥5 optimizer steps; the export gate should require the *trained* model be
   ≥99.9 % non-zero, not the step-0 file;
2. the 5-step probe is run on **random token ids** — its loss (7.16 → 0.15 in 3 steps) is not a
   quality signal and must not be cited as one. The real evidence of learning quality is the
   held-out trajectory, which starts after the first few hundred steps.

Also: the surgery leaves the layers-18/19 `out_proj`/`ffn2` rows 768:1024 at zero; they stay zero
until the plan explicitly opts into `--revive-1024-gates` (which breaks step-0 identity, measured
+0.224 nat and **no** d_ctx gain). The plan must either accept them as permanently dead (2.1 M
params — incompatible with the "all 504 M" claim) or schedule the gate switch with its measured
+0.224 nat cost. It cannot have both identity and full usage.

### 9.3 EOS / document boundary audit (my own count)

`data_cache/pretrain_v2/chinese_fineweb_edu_v2_00000.npy`, first 5 M tokens: token id 1
(bos) = 3,587 (0.0717 %), id 2 (eos) = 3,586 (0.0717 %) ⇒ ~1 document per ~697 tokens
(bos+eos), i.e. ~2.9 document boundaries per 2,048 window — about twice the "1.45" figure in
`docs/02`. The plan's eos audit range [0.03 %, 0.15 %] is still met by the per-id density; the
"miscomputed tokens" estimate should be updated to ~0.14 % of positions, still negligible
(≤0.02 nat). This does not change the plan; it is a documentation correction.

### 9.4 Quality-target cross-check (Lead's X13 question) — my position

Evidence table (all `[measured]`, `logs/holdout_eval.jsonl`):

| state | tokens into that state | weighted 5-file loss |
|---|---:|---:|
| ep3 | — | 3.6287 |
| v21 step 15 k (stage-0) | 0.983 B | 2.8666 |
| v21 step 17.5 k (stage-0) | 1.147 B | **2.8471** |
| v21 final (after 9.33 B code/math/SFT) | 10.476 B | 3.5023 |

⇒ 3.5023 is a *forgetting artefact*, not a capability floor. Replay arithmetic: need −0.65 nat to
2.85. At the measured first-pass slope (−0.775/B first 0.98 B; −0.682/B net over 1.147 B) that is
0.84–0.95 B tokens. Even at half the slope it is 1.9 B. The degradation slope was only
+0.070 nat/B, and recovery from a degraded distribution is measurably fast (chat-val −2.27 nat/B).
I therefore reject "2.85 unreachable" unless the plan itself injects a large shock
(design-γ reset = +2.0–2.6 nat would indeed make it unreachable). **Target ≤2.85; 3.2659 is a
floor.** My expected range for a sane plan: 2.70–2.90 (≈70–80 % on ≤2.85).

### 9.5 What I still could not verify

- 3070 throughput (revived model / any GLA kernel) — Lead lists it unmeasured; it does not change
  the 110,756 tok/s cost model because the dense shape is unchanged.
- Fresh-data download bandwidth; my acquisition estimate is [assumption] on MB/s.
- The GLA annex's kernel feasibility — no implementation exists yet; only the "gates on" loss
  penalty (+0.224 nat, no d_ctx gain) is measured.
- Whether a γ curriculum actually raises d_ctx — needs the planned short training experiment; no
  pre-existing evidence either way.

