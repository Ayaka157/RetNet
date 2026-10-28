# PLAN_v5 — repair `v21_export` into an all-parameter, 2 k-context,
held-out-improved 0.5B model

> **Code base:** the working tree at `E:\Workspaces\RetNet`, commit
> `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`, **with this plan's P0/P2/P3/P8 patches already
> applied** (plus `scripts/repair/`, `retnet_hf/gla_*.py`, the 15 `tasks/*.json`, and
> `tests/test_plan_integration.py`). There is **no Step 0p at execution** — verify the applied code,
> do not re-apply. `20261024_Submit_pre-audit/` is the immutable audited reference, **not** the
> execution tree. See `CODE_BASE.md`.

Planner revision 5, 2026-10-25 03:0x Asia/Shanghai. `PLAN_v1..v4.md` stay on disk. v5 closes Reviewer
B r4 (B17–B20) and is the version offered for final approval:

* **B17 / A r3 — marginal probe is the contiguous two-arm protocol** (both reviewers cross-validated it
  to within 1e-3): P=512 arm = `forward(x[1536:], offset=1536)`, CE on the last 256 positions; P=1792 arm =
  `forward(x[256:], offset=256)`, CE on the last 256 positions; **`Δ_marginal = CE(P=512) − CE(P=1792)`**;
  `Δ_ablate` = no-state tail at offset 1792 vs full-window tail. Baselines: `Δ_ablate` +0.255 CFE /
  +0.199 wiki; **`Δ_marginal` −0.0127 CFE / +0.0182 wiki**, validation 3.8e-4 bf16 (A) / 6.6e-4…1.7e-3
  (Lead). Planner's delivered evaluator reproduces them (CFE +0.2522 / +0.0101 on 3 windows, wiki
  +0.2080 / +0.0013, validation ≤3.3e-4). `test_ctx_metrics_match_published_baseline` enforces the
  published ranges.
* **B18 — dead-shell command in Step 3** for the control arm / heal-first fallback
  (`plan_surgery.py --manifest-only --kind dead_shell`, expected `32.92 % live, dead-shell manifest
  accepted (control arm)`).
* **B19 — one allocation.** **A/B 2×2,000 steps + D 5,000** (total 85,000 steps, 5.5706 B tokens,
  training ¥214.69, non-training ¥21.45, committed **¥236.14**, contingency **¥13.86**). §0/§5.3/§6.2/
  §6.4/§7/§8.8 are reconciled to this; §8.8 uses `crit(2000)`.
* **B20 — per-slab audit regenerated** with the current `plan_verify.py`; P3 ships as exact code with a
  DDP-safe exit path (all-reduce the dead-slab flag, rank-0 logs, `destroy_process_group` + `os._exit(3)`).
* **Chat target tightened** (B's suggestion): T1 chat-val **≤2.46** (= v21's 2.4595, i.e. do not lose the
  last trained chat state), acceptable ≤2.60, stretch ≤2.30. Rationale: D is 0.328 B clean
  `chat_pack_v13` tokens (≈0.59 epoch) starting from a pretrained model; v21 needed 0.37 B conversation
  tokens to go 4.546 → 2.4595, so matching 2.46 is a reasonable T1 and 2.60 is the non-loss floor.

---

## 0. Executive summary (the recommended plan in ten lines)

1. **Do not shrink, do not re-anchor.** `v21_export` reproduces **3.5023** exactly on the 4,454,400-token
   criterion with `RETNET_FAST_CHUNKWISE=1` `[measured-Lead]`; 3.5023 is a forgetting artefact (same
   architecture reached 2.8666 at 0.983 B and 2.8471 at 1.147 B on balanced pretrain) `[measured-Lead]`.
2. **Revive all 504,179,896 parameters.** Surgery = fixed-growth recipe with `beta_new` byte-preserved,
   read-side columns exactly zero, write-side rows random matched-std, embedding new cols N(0,0.02),
   `final_norm.gamma_new=0` (γ clamped ≤1−1e-6). Step-0 logits are **bit-identical**
   (`max|Δlogits|=0.000000e+00`, `|Δloss|=0.000` `[measured]`). This is a **one-sided** guarantee: from
   step 1 the new capacity starts contributing (L18/19 `gamma_new[0:256]` measured 1e-4→5e-4 over 5
   steps), which is the intended recovery. Liveness: 504,179,896 non-zero after step 3; **all 1,920
   slabs gradient-covered from step 2 (measured, 0 dead slabs)**; the four L18/19 768:1024 write slabs'
   2,097,152 live params wake through the gate chain at step 2. The trainer preflight is patched to
   validate a **surgery manifest** (never a woken/overfit checkpoint).
3. **Context is a curriculum, not a γ overwrite.** Baselines are measured in P0 with the contiguous
   two-arm protocol (A/B cross-validated): `Δ_ablate ≈ +0.25 CFE / +0.20 wiki` (context-use floor) and
   **`Δ_marginal ≈ 0` (effective context ≈256 tokens)**; the truncation and stale-gap variants are
   deleted. γ0 = new dead heads get long decays (free); γ1 = **extend** (max, never shorten)
   the top-4 live heads per layer to 0.98 at t=0; γ2 = top-6 → 0.99 at run-2 start, conditional, with a
   0.25 B-token recovery allowance and rollback. Context is judged by C-T1 (marginal improvement over
   baseline + faster improvement of long positions), not by "not losing".
4. **Data: local only.** 2,307,246,540 unique non-skypile tokens; natural-ratio main mix (54.06 % zh) and
   a Chinese-heavy anneal (83.16 % zh). 4.981 B pretrain tokens = **2.50 Chinese passes** this round
   (3.50 cumulative). Fresh acquisition rejected for the main plan on metric/pipeline grounds (§5.4),
   kept as optional A0.
5. **Two runs plus a mandatory P0.5 A/B gate at 0.1–0.26 B tokens** (2×2,000 steps, strictly
   sequential, ¥10.10, read out on the full criterion): revived vs unrevived from identical data/LR. If revived is >0.05 nat worse, the
   plan switches to **heal-first / revive-later** or the write-side-only warm-up; if the L18/19 gate
   opening is the cause, the freeze patch P6b is applied.
6. **81,000 training steps (A 14,000 + B 40,000 + C 22,000 + D 5,000) + 4,000 A/B steps = 85,000
   GPU steps = 5.5706 B tokens.** Run 1 = A+B (54,000); run 2 = C+D (27,000, γ2 offline at t=0).
7. **Budget: training ¥214.69 + measurement/staging/restart ¥21.45 = committed ¥236.14;
   contingency ¥13.86; total ¥250.00.** GLA draw ≤¥8 (only if §10 GO; post-GLA+D committed ≤¥245).
8. **Primary success: criterion ≤ 2.85** (matches the all-time best 2.8471; strict beat ≤2.84 reported
   separately); acceptable/minimal deliverable ≤3.10; stretch ≤2.70. Context C-min/C-T1 per §2.5; all
   504 M non-zero + slab-covered; chat-val ≤2.60 (stretch 2.30).
9. **Expected final 2.79; 80 % interval [2.60, 3.02]; P90 upper bound 3.07** (the pessimistic scenario);
   optimistic scenario 2.55. P(≤2.85) ≈ 0.55, P(≤3.10) ≈ 0.85 `[assumption, §2.4]`.
10. **Minimal deliverable if a gate fails**: revived+verified checkpoint family, delivered evaluator and
    tests, measured slope table, and the best checkpoint exported and reported honestly (§8.7).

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
≈10.2 B tokens (`docs/archive/restored-2026-10-24/31`), i.e. **63.1 tokens per *live* parameter** (10.476 B train tokens / 165.98 M live) — the live core is
far past Chinchilla, the bottleneck is capacity, not data.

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
(**5 files, skypile excluded**), seq 2048, chunk 128, **fast chunkwise**, via
`scripts/repair/plan_eval.py` (5-file default). All-6 files (3.5773) is a diagnostic only.

| tier | criterion | Δ vs 3.5023 | PPL |
|---|---:|---:|---:|
| **stretch** | **≤ 2.70** | −0.80 | ≤ 14.9 |
| **T1 primary** | **≤ 2.85** — matches the pre-forgetting best 2.8471; the strict-beat line is **≤2.84** | −0.65 | ≤ 17.3 |
| **T2 acceptable / minimal deliverable** | **≤ 3.10** | −0.40 | ≤ 22.2 |
| old criterion (external floor only) | 3.2659 | −0.24 | 26.2 |
| failure (no publishable claim) | > 3.10 | — | — |

The Lead's anchor: `logs/holdout_eval.jsonl` on the same criterion gives ep3 3.6287 → v21@15k (0.983 B
balanced tokens) **2.8666** → v21@17.5k (1.147 B) **2.8471** → v21_final 3.5023 after ~9 B code/math/SFT
tokens `[measured-Lead]`; the fast-chunkwise re-measure reproduces 3.5023 exactly, so the scale is
consistent. The plan reports "match or beat 2.8471"; only a result ≤2.84 is called a strict beat.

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
(chat recovery measured 4.546 → 2.4595 in 0.92 B). Let A = 0.9175 B (heal), BC = 4.063 B (main 40,000 + anneal 22,000 steps = 62,000 steps):

| scenario | heal slope | late slope | criterion after heal | final | narrative |
|---|---:|---:|---:|---:|---|
| pessimistic | 0.40 nat/B | 0.015 nat/B | 3.5023−0.367 = 3.135 | **3.07** | initial recovery slower than first learning; late gains evaporate |
| central | 0.55 nat/B | 0.050 nat/B | 2.998 | **2.79** | recovery ≈70 % of v21's first-pass slope, late slope 0.05 |
| optimistic | 0.75 nat/B | 0.080 nat/B | 2.815 | **2.47**, capped 2.55 | v21's first-pass slope reproduced; late gains hold |

Point estimate **2.79**. The three scenarios are the outer bounds: **2.55 (optimistic) … 2.79
(central) … 3.07 (pessimistic, P90)**; the **80 % interval is [2.60, 3.02]**, i.e. central bands around
the two interior slopes, and the declared P90 upper bound is the pessimistic 3.07. P(≤2.85) ≈ 0.55,
P(≤3.10) ≈ 0.85. The 338 M revived parameters are an upside of −0.02…−0.05 nat, not a premise.
`[assumption, formula shown]`

### 2.5 Secondary criteria (liveness, context, chat)

**Liveness (default = accept the self-opening).** Post-surgery non-zero = 296,510,377 (58.81 %) by
construction; after 3 optimizer steps **504,179,896 non-zero** (≤5 entries vary between runs; wording
"≥99.9999 %"), **0 zero-grad tensors from step 2** and **0 dead slabs at steps 2–5 on the 1,920-slab
audit** `[measured]`. The four L18/19 `out_proj`/`ffn.2` 768:1024 slabs (2,097,152 live params) are
gradient-covered from step 2 because the learned gates move off zero on step 1 (their grad is small but
non-zero: measured 2e-6…7.5e-6). In-run P3 logs all four gate vectors (`norm1/norm2.gamma_new[0:256]`
of L18/19 and `final_norm.gamma_new[0:256]`) at every eval.
**If the freeze fallback is taken** (P6b, only after P0.5 gap > +0.05 or visible gate drift), the honest
count becomes: *504,179,896 non-zero / 502,081,720 gradient-covered (99.584 %) / 2,098,176 gated
(0.416 %)*, and the result table says so.

**Context — the contiguous two-arm protocol, both metrics at every gate** (Reviewer A r3 and Reviewer B
B17 cross-validated it to within 1e-3; state-reset and truncation variants are deleted).
1. **`Δ_ablate`** — no preceding tokens vs the full window, same absolute position:
   `L(tail256 | states=None, offset=1792) − L(tail256 | full 2048)`. Baseline **+0.255 CFE / +0.199 wiki**
   (A), Lead +0.247/+0.259/+0.243 on 3 CFE windows, planner smoke +0.230 weighted. This is the
   context-use floor (the model *does* use context at all).
2. **`Δ_marginal`** — the *effective-length* metric, contiguous two-arm (A r3 / B B17, cross-validated
   to 1e-3): `CE(tail | forward x[1536:], offset=1536) − CE(tail | forward x[256:], offset=256)`, both
   CE on the last 256 positions. Do the extra 1280 tokens between P=512 and P=1792 help?
   Baseline **−0.0127 CFE / +0.0182 wiki** (A) ≈ B's −0.0135/+0.0175; Lead +0.0121/−0.0413/+0.0565
   (mean +0.009); planner smoke +0.0101 CFE / −0.0013 wiki. Any arm that leaves a gap between the
   context boundary and the tail (e.g. state from `x[:256]`) is invalid: it reports ≈+0.37 on CFE.
Validation row: the P=1792 arm must reproduce the full-window tail loss — A 3.39834 vs 3.39796 (bf16,
3.8e-4); Lead 6.6e-4…1.7e-3; planner ≤3.3e-4. Assert ≤1e-6 fp32 / ≤5e-3 bf16, else refuse to report.
`test_ctx_metrics_match_published_baseline` enforces `Δ_ablate ∈ [0.18, 0.28]` and
`Δ_marginal ∈ [−0.03, +0.03]` on CFE.

| tier | `Δ_marginal` (effective length — **the 2 k metric**) | ablation / by-position |
|---|---|---|
| **C-min** (required) | ≥ Δ_marginal₀ − 0.03 (no effective-length loss) | no NaN at 2048; by-position last bucket ≤ first bucket + 0.05; `Δ_ablate` ≥ 0.15 |
| **C-T1 (2 k progress)** | **Δ_marginal ≥ +0.05 on CFE and ≥ +0.08 on wiki** (a real gain over the ≈0 baseline) | `Δ_ablate` ≥ Δ_ablate₀ − 0.02; long-position loss improves faster: d_last ≥ D + 0.05 |
| C-stretch | ≥ +0.10 CFE / +0.15 wiki | d_last ≥ D + 0.10 |

`D = criterion₀ − criterion_final`, `d_last = B_last − L_last256_final`, both measured in P0 on the same
windows. **The published claim is**: "2 k **window processing** works and long positions do not degrade
(by-position + NaN + ablation)"; the **2 k effective-context goal is partially addressed** and is only
claimed as *progress* when C-T1 on `Δ_marginal` holds. The truncation probe is deleted from the
protocol; `plan_eval.py` reports both metrics.

**Chat** (reported, secondary): **T1 chat-val ≤2.46** (= v21's 2.4595 — do not lose the last trained chat
state), acceptable ≤2.60 (non-loss floor), stretch ≤2.30; hard-fail >2.80. Why 2.46 is credible: D is
0.328 B clean `chat_pack_v13` tokens ≈0.59 epoch from a pretrained model, and v21 recovered 4.546 → 2.4595
with ≈0.37 B conversation tokens. Measured on both the C-end and chat exports.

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
3. **`norm1.gamma_new` / `norm2.gamma_new`** (each 640 = dims 768:1408): layers 0–17 → all 640 =
   **1.0**; layers 18/19 → `[0:256] = 0.0`, `[256:640] = 1.0`. **Important, corrected in v3:** those
   `[0:256]` entries are `nn.Parameter` and **self-open by gradient** (measured 0 → 1e-4 → 5e-4 over 5
   AdamW steps). Step-0 identity is therefore *one-sided*: exact at step 0, then the 768:1024 residual
   block becomes live capacity. The plan **accepts** this (it is the capacity we want) but makes it
   explicit, monitors it, and keeps the freeze patch P6b as a fallback. Three distinct switches must not
   be conflated: (i) L18/19 norm `gamma_new[0:256]` = learnable, opens gradually (not frozen by default);
   (ii) `final_norm.gamma_new` = starts 0, learns to open (this is what puts new dims into the logits);
   (iii) write-side rows of `out_proj`/`ffn.2` = random from step 0 and gradient-covered through (i)+(ii).
4. **`beta_new`: untouched, byte-for-byte.** The 4 trained non-zero tensors are the constant-bias path
   of the 18/19 block; zeroing them changes the forward (measured 6.93). This is the fix for the Lead's
   failed first attempt.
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

- step 0 gradient: embedding new cols, every read-side zero column (their inputs are non-zero),
  `final_norm.gamma_new`; the 72 zero-grad 1-D growth gates are expected at step 0.
- step 1: `final_norm.gamma_new` and L18/19 norm `gamma_new[0:256]` move off zero (measured 1e-4→5e-4
  over 5 steps), so the residual 768:1024 block starts to become live; write-side rows begin to move.
- step 2: **0 dead slabs** (1,920-slab audit) `[measured]`; all write-side rows covered.
- step 3: **504,179,896 non-zero** (≥99.9999 %); from step 2 on 0 zero-grad tensors survive `[measured]`.
- **One-sided identity:** the step-0 logit equality is a statement about *before training only*. After
  step 1 the function evolves through the new capacity; the P0.5 A/B (§8.8) measures whether that
  evolution is net-positive at 0.197 B tokens, and the freeze patch P6b exists if it is not.

### 3.5 The tests that must fail on a wrong recipe — **delivered** in `scripts/repair/plan_tests.py`

| test (in `plan_tests.py`) | wrong recipe it catches | expectation |
|---|---|---|
| `test_identity_exact` (slow) | random new columns, `final_gate≠0`, `beta_new` zeroed, wrong per-layer `in_live` | max|Δlogits| == 0.0 bit-exact; the beta-zeroed variant measured **6.93** |
| `test_beta_bytes_preserved` | any surgery that rewrites `beta_new` | `torch.equal` over all 82 affines |
| `test_read_side_columns_zero` | any non-zero new input column (identity break) | every read-side region exactly 0 |
| `test_new_rows_filled` | recipes leaving `ffn.0` new rows / `768:1408` rows at zero (Lead prototype: 19.3 M/2.1 M dead) | non-zero write-side rows in every layer |
| `test_manifest_matches` | manifest not equal to the actual structurally-zero set | declared regions exact; `nonzero_at_rest` matches |
| `test_grad_coverage_and_slabs` (slow) | shipped recipe (`gamma_new=0`) and any slab-dead recipe | 0 dead slabs at step ≥2; 0 zero-grad survivors |
| `test_gamma_edit_only_touches_gamma` | a γ edit that perturbs other weights | all 365 keys equal except `blocks.*.msr.gamma` |
| `test_eval_default_is_five_files` | evaluator including skypile (wrong criterion number) | default = 5 criterion shards |
| `test_gated_gate_stays_zero` (slow) | freeze fallback not actually freezing (final_norm would reopen the block) | the full 768:1024 gate set stays exactly 0 after 5 steps |
| `test_ctx_metrics_match_published_baseline` (slow) | an evaluator whose marginal arm skips the context gap (measured ≈+0.37 instead of ≈0) | `Δ_ablate ∈ [0.18,0.28]`, `Δ_marginal ∈ [−0.03,+0.03]` on CFE |

Run: `python scripts/repair/plan_tests.py` (fast) / `--slow` (identity + gradient coverage, minutes).
The plan also keeps the β-zeroed variant as the negative control for the identity test.

### 3.6 Live-ratio, per-slab gradient coverage and the manifest

- `_preflight` refuses a <95 % non-zero model `[file] retnet_hf/train.py:228`; the surgery checkpoint is
  58.81 % **by design**, so `plan_surgery.py` writes **`surgery_manifest.json`** (2-D declared-zero
  regions, 1-D zero gates, expected counts, expected wake schedule) and patch P0 makes `_preflight`
  accept the model iff (a) declared 2-D/1-D zero regions are exactly zero, (b) `nonzero_at_rest` matches,
  (c) the gamma checks pass; it keeps the ≥95 % rule for later checkpoints (resume/R2). No woken
  weights are used. `--save-woken` is guarded: it hard-refuses unless `--lr ≤ 1e-5`, and its only
  permitted use is the §8.1.1 fallback (`lr=1e-6`, ≥16 distinct batches, three assertions).
- In-run audit (P3): per-tensor **and** per-slab at steps 1, 5, 100 and every eval. Slab set = q/k rows
  per head (22×64), v/g rows per head (22×128), out_proj/ffn.2 rows 0:768 / 768:1024 / 1024:1408,
  ffn.0 rows 0:live / live:2816 (1,920 slabs). Gradients are checked with `torch.isfinite` (not just
  NaN). Expected step-1 dead set = the read-side cascade (≤900 slabs, printed); any dead slab at
  step ≥5 → hard stop; a slab still dead at step 2,000 is accumulated into `gated_params` and reported
  in the result table (never counted as used).
- Every eval logs `live`, `live_ratio`, gamma min/median/max for live heads (P2). S3 fires below
  0.9999.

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

**γ1 — extend (never shorten) the top-4 live heads to 0.98 (t=0; cost re-measured in P0, upper bound
+0.020 `[measured-Lead]`).** Applied to the pre-training checkpoint (same script,
`--gamma-only --gamma-top top4:0.98`), *after* the identity test on the pure surgery. The edit is a pure
extension: `γ ← max(γ, 0.98)` — 33 of the 248 live heads are already above 0.98 (e.g. layer 10's top
three are 0.9984/0.9983/0.9982) and must **not** be shortened to 0.98 (Reviewer B B8.5). P0 re-measures
the actual step-0 cost on the criterion under the corrected protocol; if it exceeds +0.05 the step is
dropped. Half-life per edited head 34 tokens, per-layer span 20/(1−0.98) ≈ 1,000 tokens; this is a
supplementary long-context path on top of the free γ0 heads.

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

**Never:** a design-formula reset on live heads, or raising *all* heads. **Corrected v3 position on the
L18/19 768:1024 gates:** they are not "kept closed" — they are learnable and self-open from step 1
(measured). The plan accepts the gradual opening as intended capacity recovery, monitors it (P3 logs the
four gate vectors), and keeps **P6b (freeze the four `gamma_new[0:256]` vectors with a gradient-mask
callback and an exact-zero test)** as the fallback if the P0.5 A/B shows the opening is net-negative.
A one-shot forced opening (+0.224 nat measured) is rejected; the gradual, co-trained opening is not the
same intervention and is what the A/B evaluates.

### 4.3 Numerical guardrails (patch P2)

`msr.gamma` is clamped after every optimizer step to `[0.05, 1 − 1e-6]`. Reason: chunkwise kernels use
`γ^C`/`γ^Δ`; `γ>1` overflows at Δ=2048 and `γ=0` produces `log(0)` (the kernel already clamps, but the
parameter must not run away). A callback logs `min/median/max` γ per eval; S1 aborts if the live-head
median falls below 0.98× its step-0 value (proves `--no_decay_1d` is effective).

### 4.4 Measurement of context — contiguous two-arm protocol (final)

`plan_eval.py --ctx-ablation` computes (no state resets, no truncation-to-position-0):
1. full window (2048) forward → per-position CE → `T_full = mean(CE[1792:])`;
2. **P=1792 arm:** `forward(x[256:], mode="chunkwise", offset=256)` → `T_ctx` = CE on the last 256
   positions;
3. **P=512 arm:** `forward(x[1536:], mode="chunkwise", offset=1536)` → `CE(P=512)` on the last 256
   positions;
4. **ablation arm:** `forward(x[1792:], mode="chunkwise", states=None, offset=1792)` → `T_no`.
Then `Δ_ablate = T_no − T_full` (context-use floor; baseline +0.255 CFE / +0.199 wiki) and
**`Δ_marginal = CE(P=512) − T_ctx`** (the 2 k metric: do the extra 1280 tokens help? baseline −0.0127
CFE / +0.0182 wiki).
Validation row: `|T_ctx − T_full|` (A 3.8e-4 bf16; Lead 6.6e-4…1.7e-3; planner ≤3.3e-4), gate ≤1e-6 fp32
/ ≤5e-3 bf16. `test_ctx_metrics_match_published_baseline` asserts the published ranges on CFE.
The plan publishes: "2 k **window processing** works and long positions do not degrade" (by-position +
NaN + `Δ_ablate`); the **2 k effective-context goal is partially addressed** and claimed as *progress*
only when C-T1 on `Δ_marginal` holds (§2.5).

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
| B main (40,000 steps) | 2,621,440,000 | repair_main | 1,417,157,000 | 1,204,283,000 |
| C anneal (22,000 steps) | 1,441,792,000 | repair_anneal | 1,199,026,000 | 242,766,000 |
| D chat (5,000 steps) | 327,680,000 | chat_pack_v13 | (chat) | — |
| **pretrain total (A+B+C)** | **4,980,736,000** | | **3,112,122,000** | **1,868,614,000** |

`[derived]` A+B: 3,538,944,000 × 0.540571; C: 1,441,792,000 × 0.831608.
- Chinese passes **2.50** this round (`3.1121/1.2472`), **3.50 cumulative** with v21's first pass.
- Per source: CFE 2,529.5 M / 1,013.8 M = **2.50 passes** (cumulative 3.50); wiki 506.4/203.0 = 2.50;
  poetry 76.0/30.4 = 2.50; **fineweb 871.7/504.8 = 1.73; cosmopedia 715.9/403.4 = 1.78; math
  281.6/151.9 = 1.85** (cumulative EN/math 2.73/2.78/2.85).
- `2.50 ≤ 4` epochs is inside the repeated-data evidence band
  (<https://arxiv.org/abs/2305.16264>) and mixing is global (uniform row sampling), never
  "unique then repeat".
- Poetry is 2.4 % of Chinese and 0 % of the criterion; kept at its natural share.
- Chat stage = 0.59 epoch over `chat_pack_v13` (SFT only, never a pretraining mix).

### 5.4 Fresh-data acquisition — evaluated and rejected for the main plan

Money is not the blocker: a no-GPU instance is ¥0.1/h and tokenisation ran at 0.52–1.35 M tok/s in the
v21 builds (`[measured-A]` §4.3), so 1–2 B fresh tokens cost <¥1 of CPU. The rejection is deliberate and
threefold. **(i) Metric:** the success criterion is defined on local sources' val splits; external text
improves generalisation but not the number that gates the decision, while diluting the mix at a fixed
token budget. **(ii) Passes are already inside the evidence band** (2.50 vs ≤4). **(iii) Risk:** v21 lost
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
bf16, **fused CE OFF** (execution finding 2026-10-27: the fused linear CE backward is wrong in the
current env — a controlled 60-step probe raises val 3.595→3.871 with the fused path vs 3.595→3.568 with
the chunked CE; do **not** export `RETNET_FUSED_CE`; see `P0_EVIDENCE.md`), chunk 128, `mode=chunkwise`,
`RETNET_FAST_CHUNKWISE=1`.
Eval: `eval_steps=2000`, `eval_batch_mult=2`, `save_steps=2000`, `save_total_limit=4`, dataloader
workers 0, seed 1234.

### 6.2 Two runs, four stages, plus the P0.5 A/B gate
(single continuous cosine per run; no per-stage warm restarts)

| run | stage | global steps | local steps | tokens | data | LR | purpose |
|---|---|---:|---:|---:|---|---|---|
| **P0.5** | A/B `revive` vs `control` | — | 2×2,000 (sequential) | 0.2621 B | repair_main | 9.9e-5 const (warmup 300) | decide revive-first vs heal-first (§8.8) |
| **R1** | A `heal` | 0–14,000 | 14,000 | 0.9175 B | repair_main | 1.0e-4 → 9.1e-5 | recover forgotten quality; wake new capacity |
| R1 | B `main` | 14,000–54,000 | 40,000 | 2.6214 B | repair_main | 9.1e-5 → 3.5e-5 | push the criterion down on the natural mix |
| **R2** | C `anneal` | 54,000–76,000 | 22,000 | 1.4418 B | repair_anneal | 3.5e-5 → 1.15e-5 | Chinese-heavy anneal; γ2 at R2 t=0 |
| R2 | D `chat` | 76,000–81,000 | 5,000 | 0.3277 B | chat_pack_v13 | 1.15e-5 → 1.0e-5 | chat recovery; headline is the C-end checkpoint |

Training 81,000 steps (5.3084 B) + A/B 4,000 steps (0.2621 B) = **85,000 GPU steps = 5.5706 B tokens**.
LR driven by the plan file (`plan.lr_at`, cosine-with-min-lr): R1 peak 1.0e-4, min 3.5e-5, warmup 300
over 54,000; R2 peak 3.5e-5, min 1.0e-5, warmup 100 over 27,000. R1 ends exactly at R2's peak; one
optimizer-state reset at the boundary (transient ≈0.02–0.03 nat, inside the C slope). Cold starts: 4
(P0.5×2 + R1 + R2), inside the ¥7.68 restart/compile reserve.

### 6.3 Checkpoints, selection and disk plan

- Every 2,000 steps: `checkpoint-N` = model 2.02 GB + 8-bit AdamW ≈1.0 GB + scheduler/rng ≈0.05 GB
  ⇒ **≈3.1 GB** `[derived; verify with `du -sh` in P0]`. `save_total_limit=4` per run,
  `save_steps=2000`, `min_free_gb=30`.
- **Disk plan (peak) `[derived]`:** data ≈7.3 (pretrain 5.25 + chat 1.1 + val_pack + index) + source ckpt 2.0 + revived 2.0 + revived_g1 2.0 +
  P0.5 (2 roots×2.0 + 2 ckpt×3.1 = 10.2) + R1 (4×3.1 + export 2.0 = 14.4) + R2 (14.4) + gate copies
  3×3.1 = 9.3 + exports 4.0 ≈ **65 GB**. With the scheduled pruning (delete P0.5 checkpoints after the
  A/B decision, delete all but the last R1 checkpoint before R2, keep only the G2/G3 gate copies) the
  sustained peak is ≈46 GB.
- **Conditional disk gate (G0.10):** free ≥70 GB → limit 4 as planned; **50–70 GB** → limit 2, prune
  after each gate (sustained peak ≈43 GB); **<50 GB** → stop and re-book with a bigger data disk.
- **Headline = the C-end checkpoint** (global 76,000 = R2 `checkpoint-22000`), i.e. the last pretrain
  checkpoint, not best-of-N (selection bias 0.02–0.04 nat at ~40 evals `[measured-A]` §6.3). Best
  checkpoint reported as secondary with the caveat.
- Exports: `checkpoints/retnet_500m_repair_heldout/` (clean copy of R2 `checkpoint-22000`) and
  `checkpoints/retnet_500m_repair_chat/` (R2 root); `verify_export` must print 365 clean keys for both.
  Post-chat held-out must be ≤ C-end + 0.10.

### 6.4 Config files (written in runbook step 2; exact)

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
           {"name":"main","data_dir":"data_cache/repair_main","mode":"flat","steps":40000,
            "gc":false,"min_shards":46}],
 "lr":{"peak":0.0001,"min":3.5e-05,"warmup":300},
 "save_steps":2000,"eval_steps":2000,"val_dir":"data_cache/val_pack"}
```
`tasks/repair_v21_r2.json`: same, `model_dir = checkpoints/repair_v21/run2_start` (end-of-R1 weights +
γ2), `output_dir = checkpoints/repair_v21/run2`, plan = `tasks/plan_repair_r2.json`.
`tasks/plan_repair_r2.json`: stages `anneal` (22,000, repair_anneal, min_shards 30) and `chat_sft`
(5,000, `data_cache/chat_pack_v13`, `mode:"packed"`); lr peak 3.5e-5, min 1e-5, warmup 100; save/eval
2000; min_free_gb 30; val_pack.
`tasks/repair_p05_rev.json` / `..._ctl.json`: plan `tasks/plan_p05.json` (1 stage, **2,000 steps**,
repair_main, min_shards 46; lr peak=min=9.9e-5, warmup 300; eval/save 2000; `min_free_gb` 30), model_dir
`revived_g1` vs `v21_export`, output_dir `p05_rev`/`p05_ctl`, `save_total_limit=1`.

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

Constants: ¥13.97/h `[file AGENTS.md]`; 110,755.84 tok/s `[measured]`; 1 step = 65,536 tokens =
0.591716 s; **pure ¥35.0370/1B; with 10 % overhead ¥38.5407/1B; ¥2.5258/1,000 steps** `[derived]`.
Training rows are `¥ = tokens × 38.5407e-9` (i.e. include the 10 % eval/save/restart overhead);
non-training lines are measured/estimated separately. ¥ rounded to 0.01; totals from unrounded values.

| line | steps | tokens | GPU-h | ¥ | notes |
|---|---:|---:|---:|---:|---|
| P0.5 A/B revived arm | 2,000 | 131,072,000 | 0.361 | 5.05 | lr 9.9e-5 const; **sequential** |
| P0.5 A/B control arm | 2,000 | 131,072,000 | 0.361 | 5.05 | from `v21_export`; after arm 1 exits |
| R1-A heal | 14,000 | 917,504,000 | 2.531 | 35.36 | repair_main |
| R1-B main | 40,000 | 2,621,440,000 | 7.232 | 101.03 | repair_main |
| R2-C anneal | 22,000 | 1,441,792,000 | 3.978 | 55.57 | repair_anneal |
| R2-D chat | 5,000 | 327,680,000 | 0.904 | 12.63 | chat_pack_v13 |
| **step-based subtotal** | **85,000** | **5,570,560,000** | **15.368** | **214.69** | |
| P0: baseline, surgery, identity+audit, ctx probes | — | — | 0.40 | 5.59 | §12 step 3 |
| boundary probes ×3 (G1/G2/G3) | — | — | 0.35 | 4.89 | offline |
| final: per-file ×2 exports, chat-val, export+verify | — | — | 0.20 | 2.79 | §12 step 8 |
| data staging on no-GPU instance (2 h @ ¥0.1/h + ¥0.30 switch overhead) | — | — | — | 0.50 | step 1 |
| restart/compile reserve (4 cold starts + 2 resumes) | — | — | 0.55 | 7.68 | S5 caps |
| **non-training subtotal** | | | **1.50** | **21.45** | 5.59+4.89+2.79+7.68+0.50 = 21.45 |
| **committed total** | | **5,570,560,000** | **16.868** | **236.14** | 214.69+21.45 |
| contingency (hard cap ¥250.00) | | | 0.992 | **13.86** | 250.00−236.14 |
| GLA pilot (only if §10 GO; from contingency) | 3,052 | 200,000,000 | 0.572 | 8.00 | post-GLA committed ≤245 |

Checks `[derived]`: 5.05+5.05+35.36+101.03+55.57+12.63 = **214.69** ✓; 5,570,560,000×38.5407e-9 =
214.69 ✓; non-training 5.59+4.89+2.79+0.50+7.68 = **21.45** ✓; committed **236.14** ✓; contingency
**13.86**; 236.14+13.86 = **250.00** ✓. GLA draw: 236.14+8.00 = **244.14**, residual **5.86 ≥ 5** ✓. Wall clock: 2 h staging + 16.87 h GPU-billed +
slack ≈ **19.4 h elapsed**; needs a 20 h window. **S5 hard stop: spend ≥¥240.0 or GPU wall ≥17.0 h**
(worst case after one more 2,000-step checkpoint = ¥245.05 < ¥250).

---

## 8. Gates and stop rules (numeric, measurable, with actions)

All gates use `scripts/repair/plan_eval.py` (5-file criterion default; fast chunkwise; **contiguous
two-arm** `--ctx-ablation` with the validation row). G1–G4 also read the in-training `eval_loss` on `val_pack`, the same 4,454,400 tokens.

### 8.1 P0 — before any training step (≈40 min, ¥5.59)

| # | check | pass condition | fail action |
|---|---|---|---|
| G0.1 | instance | 2× PRO 6000, no foreign process, ≤¥14.02/h, `df -h` recorded | stop / re-book |
| G0.2 | data staged | repair_main=46, repair_anneal=30, chat_pack_v13 present, val_pack 2 files/2,175 rows | upload; do not start |
| G0.3 | **surgery identity** (pure `revived`) | fp32 **CPU** run: `max|Δlogits| == 0.0` and `|Δloss| < 1e-6`; GPU cross-check: `max|Δlogits| ≤ 1e-6 × max|logits|` (bf16/inductor reductions are not bit-exact) | refuse; re-derive |
| G0.4 | **gradient coverage** (offline audit, no save) | 5 AdamW steps: 0 zero-grad 2-D params, **0 dead slabs at step 2 and step 5**, step-1 dead slabs = expected cascade (≤900); non-zero ≥99.9999 % | refuse; recipe wrong |
| G0.5 | **preflight with manifest** | patched preflight prints `surgery manifest accepted`; declared 2-D/1-D zeros exact; `nonzero_at_rest` matches; `min γ > 0.05`; live-head median γ ≥0.60 | refuse (§8.1.1 fallback only) |
| G0.6 | **baseline re-measure** | `plan_eval.py` 5-file criterion = 3.5023 ± 0.02; per-file 3.8609/2.8393/3.5005/2.7465/3.7320 ±0.02; **record `Δ_ablate₀`** (expect +0.18…+0.28) **and `Δ_marginal₀`** (expect −0.03…+0.03, contiguous protocol); `B_last`, by-position recorded; **refuse to report context numbers if the validation row fails** | escalate to Lead before spending |
| G0.7 | throughput | 100 measured steps with the **exact** R1 config (fused CE on, eval 2000): ≥1.60 it/s; re-plan table below | see below |
| G0.8 | eos + data audit | id-2 eos on 1,000 rows in [0.03 %, 0.15 %]; shard counts | abort |
| G0.9 | **P0.5 A/B** | see §8.8 | fallback (a)/(b) |
| G0.10 | disk | see §6.3 conditional gate: ≥70 GB → limit 4; 50–70 → limit 2+prune; <50 → stop | re-book |

**G0.7 throughput re-plan** (cost per step = 15.367/(3600·R) ¥; training budget ¥214.69):
| measured R | ¥/1B incl. overhead | tokens affordable | action |
|---|---:|---:|---|
| 1.69 (measured) | 38.54 | 5.571 B | as planned (85,000 steps) |
| 1.60 | 40.71 | 5.273 B (80,470 steps) | drop D; A+B+C only |
| 1.50 | 43.42 | 4.944 B (75,440 steps) | drop D, cut C 22,000→16,500; pre-commit T2 |
| 1.45 | 44.92 | 4.779 B (72,920 steps) | drop D, cut C to 14,000; pre-commit T2 |
| <1.45 | — | — | stop after P0; keep tokens for a re-plan with the Lead |

**§8.1.1 fallback if the preflight patch cannot be applied.** `plan_verify.py audit --save-woken` is
guarded by the script (hard-refuses lr>1e-5). If used: `--lr 1e-6`, ≥16 distinct batches cycled over the
5 steps, and before launch assert (i) woken criterion loss within 1e-3 of the pure surgery, (ii) non-zero
ratio ≥99 %, (iii) per-tensor max|Δ| ≤1e-3 except the declared read-side columns, (iv) `Δ_ctx` unchanged
±0.01. The **reference checkpoint for G0.3 remains the pure `revived`**; the woken file is only the
launch model and this must be written in the run log.

### 8.2 G1 — end of heal (step 14,000, ≈0.92 B, spend ≈¥53)

- **T1 on-track:** `criterion ≤ 3.08` (heal slope ≥0.46 nat/B — v21's demonstrated slope was 0.775, so
  still a 1.7× allowance). Continue unchanged.
- 3.08 < value ≤ 3.25 → continue, but **pre-commit to T2** (≤3.10): drop D and trim C to 18,000 steps
  (saves ≈¥17.7 into contingency); require G2.
- 3.25 < value ≤ 3.35 → conditional: continue only if the last two evals are improving by ≥0.05/B;
  otherwise stop.
- **> 3.35 → stop** (heal not working): graceful stop, evaluate best checkpoint, minimal deliverable.
- Always: live ratio ≥0.9999, train−val gap ≤0.60, **`Δ_marginal` recorded and `Δ_ablate ≥ Δ_ablate₀ − 0.05`** (E1 labels: G1 reads `Δ_ablate`, not `Δ_ctx`).

### 8.3 G2 — end of main (step 54,000, ≈3.56 B, spend ≈¥156)

- `criterion ≤ 2.95` and no file worse than at G1 by >0.10 and **`Δ_marginal ≥ Δ_marginal₀ − 0.03`**; `Δ_ablate` recorded.
- 2.95–3.10 → continue with γ2 skipped; target re-based to T2.
- >3.10 → stop run 1, skip run 2, minimal deliverable.

### 8.4 G3 — end of anneal (step 76,000, ≈5.11 B, spend ≈¥213)

- T1 if ≤2.85 (strict-beat line ≤2.84 also reported); stretch ≤2.70; acceptable/minimal ≤3.10. Context
  C-min/C-T1 per §2.5 under the contiguous protocol (**C-T1 reads `Δ_marginal` ≥ +0.05 CFE / +0.08
  wiki**); γ2 counts as successful only if C-T1 is met.
- If >3.10: do **not** run D; export the best checkpoint as the minimal deliverable.
- If T1/T2 reached: run D (¥12.63) and report both exports (headline = C-end).

### 8.5 G4 — after chat (step 81,000)

- chat-val ≤2.46 T1 (≤2.60 acceptable, stretch ≤2.30) and post-D criterion ≤ C-end + 0.10; else the
  chat export is labelled a variant.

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
S5 budget:         cumulative spend >= 240.0 CNY  OR  GPU wall >= 17.0 h
                   -> ctrl next-checkpoint; graceful stop after save.
S6 OOM:            OOM at batch 16 -> 12 (steps x16/12), then 8 (steps x12/8), restart from last ckpt;
                   never lower seq_len (2048 is the criterion). batch 8 OOM -> stop, restore best.
S7 plan integrity: plan parse error, or total_steps decreased without a written E18 reason -> stop.
S8 data:           eos(id2) rate 0, shard count below min_shards for >200 steps, or stage dir == val dir
                   -> stop; fix data; do not train through it.
```
S5 arithmetic: committed ¥236.14 + one more 2,000-step checkpoint ¥5.05 = ¥241.19 < ¥250 ✓.

### 8.7 Minimal deliverable (valid if any gate fails; T2 threshold ≤3.10)

1. `checkpoints/repair_v21/revived` + `revived_g1` with `surgery_manifest.json`, identity and per-slab
   audit records (mission item 1).
2. The best checkpoint reached, exported and `verify_export`-clean, evaluated on the 5 criterion files +
   probes (honest number). Any checkpoint ≤3.10 is the T2 deliverable; 3.2659 is beaten if T2 holds.
3. The delivered evaluator (`plan_eval.py`) and test suite (`plan_tests.py`), the surgery script, and the
   measured slope table (criterion vs tokens at G1/G2/G3).
4. This plan + the P0/G tables filled with measured values.

### 8.8 P0.5 A/B decision (protects ¥136 of A+B spend)

Two **2,000-step runs (0.131 B each, ¥5.05/arm), strictly sequential** (one 2-GPU box, one DDP run at
a time; Reviewer A B11): `rev` from `revived_g1`, `ctl` from `v21_export` (control needs
`RETNET_ALLOW_DEAD_SHELL=1` + its dead-shell manifest). **Readout = the full 2,175-window criterion** (4,454,400 tokens; SE ≈0.005–0.015
`[measured-A]` §6.3), not an 8-window sample. Compare changes from each arm's own step-0 value
(γ1 makes the revived start ≈+0.02 higher):
`Δ_rev = crit_rev(2000) − crit_rev(0)`, `Δ_ctl = crit_ctl(2000) − crit_ctl(0)`, `gap = Δ_rev − Δ_ctl`;
record both `Δ_ablate` and `Δ_marginal` values.

| gap after 2,000 steps | decision |
|---|---|
| ≤ +0.02 | **GO revive-first** (default) |
| +0.02 … +0.05 | GO revive-first; apply `scripts/repair/plan_freeze.py` (write-side-only warm-up: hold the read-side columns + the full L18/19 768:1024 gate set at 0 for the first 0.1 B of stage A, then unfreeze at low LR) |
| > +0.05 | **fallback (a): heal first, revive later** — run R1-A unrevived from `v21_export` (14,000 steps); at step 14,000 export the A-end model, apply surgery + γ1 to it, launch R1-B from the revived healed checkpoint (`plan_surgery.py` works on any checkpoint; one extra cold start ≤¥1.1 inside the reserve) |
| any arm loses >0.5 nat at step 500, or NaN | stop; keep the control arm; no revival this round |

Rationale: the Lead measured a 0.82 M-token transient of +0.083 nat against revival, but 0.262 B tokens
(320× the Lead's probe) with the full criterion gives the decision statistical power. This turns R14
from an excuse into a measurement.

---

## 9. Risk register (probability × impact, mitigation, trigger)

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | data missing on the retained instance disk; upload slow | 0.30 | high (delay) | start no-GPU instance first, check `ls data_cache/pretrain_v2 | wc -l`; upload only if missing (8.5 GB); hardlink mixes | repair_main <46 shards |
| R2 | throughput < 1.69 it/s (compile/autotune, DDP) | 0.30 | med (fewer tokens) | P0 100-step measurement; S6-style token re-plan; drop D first, then trim C | G0.7 |
| R3 | **revival hurts**: heal stage slower than keep-dead | 0.35 | med | P0.5 A/B at 0.262 B (full-criterion readout) decides before the heal budget; fallbacks: heal-first-then-revive, write-side-only warm-up, or freeze the L18/19 gates (P6b); G1 has a 1.7× slope allowance | §8.8 gap > +0.05, G1 > 3.35 |
| R4 | catastrophic forgetting returns (mix/anneal wrong) | 0.15 | high | no code-only phase; Chinese-heavy anneal; S3/S4 rules; headline = last pretrain ckpt | S3/S4 |
| R5 | γ1/γ2 cause irrecoverable spike | 0.20 | med | +0.02/+0.106 measured costs; γ2 behind G2; recovery allowance **0.25 B**; rollback = run1 export | recovery gate §4.2 |
| R6 | baseline is not comparable (eval path) | 0.10 | high | Lead re-measured 3.5023 exactly; P0 re-measures with the same script; gates are deltas vs P0 | G0.6 |
| R7 | selection/eval noise inflates the claim | 0.30 | med | headline = last checkpoint; margins ≥0.03–0.05; report per-file | any claim <0.03 |
| R8 | export/compile-prefix bug corrupts checkpoints | 0.10 | high | `verify_export` at both run ends; `scripts/strip_compile_prefix.py` if needed; P0 loads the export | 365 keys / `_orig_mod.` |
| R9 | DDP / plan-callback bugs (stage switch, LR) | 0.20 | med | 100-step smoke before commitment; `--dry` config validation; P0 prints plan stages/lr | smoke |
| R10 | billing overshoot / instance preemption | 0.15 | high | **S5 hard stop ¥240.0 / 17.0 h**; ctrl next-checkpoint; resume discipline; 2-run structure limits loss to one run | S5 |
| R11 | repeated-data overfit to val (**2.50 passes**, criterion on same sources) | 0.30 | med | global random mixing; train−val gap monitor; S3; report passes honestly | gap >0.6 |
| R12 | GLA pilot destabilises / slows training | 0.60 | low | default NO-GO; §10 conditions; separate export | §10 |
| R13 | chat stage degrades held-out | 0.40 | low | D evaluated separately; C-end checkpoint is the headline; rollback trivial | G4 |
| **R14** | **revival transient is larger than 0.1 B** (Lead measured +0.083 nat at 0.82 M tokens) | 0.35 | med | P0.5 A/B at 0.1 B; fallback heal-first-then-revive; write-side-only warmup arm C; G1 allowance | §8.8 gap > +0.05 |
| **R15** | **disk exhaustion mid-run** (limit-4 peak ≈65 GB; sustained ≈46 GB) | 0.20 | high | G0.10 conditional disk gate (≥70 GB → limit 4; 50–70 → limit 2+prune; <50 → stop); `min_free_gb=30`; pruning in §12 | `df` < 20 GB or S7 |
| **R16** | preflight patch not applied / manifest mismatch | 0.15 | high | G0.5 checks the patched line; manifest written by the surgery script and copied with the checkpoint; §8.1.1 fallback only with lr=1e-6 + assertions | G0.5 |
| **R17** | **L18/19 gates self-open and the new block hurts before it helps** (measured 1e-4→5e-4 in 5 steps) | 0.30 | med | default = accept the gradual co-trained opening (what uses the trained 1024 block); P0.5 A/B with the full criterion; freeze fallback `scripts/repair/plan_freeze.py` + `test_gated_gate_stays_zero`; log all four gate vectors each eval | §8.8 gap > +0.05 or gate drift |
| **R18** | evaluator/context protocol wrong (this was real: truncation and stale-gap variants measured +0.20…+0.37 where the contiguous two-arm protocol gives `Δ_marginal ≈ 0`) | 0.10 | high | delivered `plan_eval.py` with the **contiguous two-arm** `--ctx-ablation`, the validation row (A 3.39834 vs 3.39796 bf16), and `test_ctx_metrics_match_published_baseline`; P0 records both baselines before any spend | G0.6 + slow tests |
| **R19** | the context goal is over-claimed (effective-context baseline `Δ_marginal ≈ 0`, so C-T1 is a real, non-trivial target) | 0.40 | low | goal re-scoped in §2.5/§4.4: 2 k window processing + no by-position degradation + `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`; the result table says "partially addressed", not "restored" | final report |

---

## 10. GLA annex (optional; the additional goal is **not** met within ¥250 — stated honestly)

**What full GLA is.** `g_t = log σ(W_g x_t + b_g) ∈ R^{H·k_d}` per layer (input-dependent per-key-
channel log decay) and `S_t = diag(exp(g_t)) S_{t-1} + k_t v_tᵀ`. It is *input dependence* that matters:
the paper's 7 B-token from-scratch result (RetNet training ppl 16.55 → GLA 14.77) is a different
training regime and scale, not something a 0.2 B fine-tune on a converged 0.5 B model can reproduce.

**Cost (why it is out of scope here).** `H·k_d = 1,408` gates/layer needs `W_g: 1408→1408` + bias =
1,983,872 params/layer ⇒ **+39,677,440 params (+7.87 %)** and +7.9 % pre-project FLOPs. Any input
dependence destroys the closed-form chunkwise scan: the kernel becomes a two-level (outer C=128 /
inner C'=16) cumulative-gate kernel; estimated 250–400 lines + tests and **+15–35 % step time**
`[assumption]`. All **three** retention paths must change together — `_parallel_retention`/
`_parallel_final_state`, `_recurrent_retention`, and `retention_fast.chunkwise_batched` — or the
exported model would decode a different function than it evaluates. Estimated **≈¥30–40** for kernel +
0.5–1 B of retraining in a future round.

**What the ¥250 plan can deliver (only if the main goal is already safe).** A **grouped static
multi-scale decay** — *not* GLA: one learned log-decay per group of 8 key channels, input-independent,
3,520 params (full per-channel would be 28,160 = 0.006 %). It buys multi-scale memory that per-head γ
already partially provides; its honest description is "a cheaper γ variant", and the plan says so.
Function-preserving conversion: `g[h,grp] = log γ_h` (test `max|Δlogits| ≤ 1e-4`). Kernel sketch: all
three paths get the per-channel decay; the inter-chunk scan replaces the scalar `T[None] @ U_flat` by the
per-channel weighted sum `S_all[i,k,:] = Σ_j (Π_{m=j+1..i-1} d_m,k) U[j,k,:]` (an
`einsum('hijk,bhjkv->bhikv')`-shaped operation, not the scalar closed form); intra-chunk uses the
log-space secondary-chunk formula with per-group masks `[B,H,G,C,C]` (safe because `i−j ≥ 0`).

**Go/no-go (all required; default expectation NO-GO).**
1. main goal T1 or T2 met at G3; 2. **post-GLA + D committed total ≤¥245** (i.e. 236.14 + 8.00 = 244.14,
residual 5.86 ≥ 5); 3. conversion identity ≤1e-4; 4. measured step-time penalty ≤15 % on the 2-card instance;
5. the 0.20 B pilot (3,052 steps, ¥8.00) is a **non-regression test** (criterion ≤ pre-conversion +0.05
and tok/s penalty within bounds) — it cannot demonstrate a quality gain; 6. `Δ_marginal` does not
regress. **Two further hard conditions (Reviewer B r5 C4):** (7) the conversion must patch
`_recurrent_retention` and `_parallel_final_state` as well as the chunkwise kernel — a training-only
change would make decode a different function from eval and is not allowed; (8) the inter-chunk
per-channel decay is an einsum (per-key-channel weighted sum over chunks), **not** the unchanged scalar
closed form — no pilot may claim the old `T[None] @ U_flat` path is still valid.
Any failure → NO-GO; the ¥8 stays in contingency. Even on GO the deliverable is labelled "grouped static
multi-scale decay", and **full GLA is explicitly not delivered in this budget**.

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
proof, but it is the reason P0.5 exists (§8.8) and why G1 has a 1.7× slope allowance.

### 11.8 What I did not measure locally and how execution resolves it (first hour)

- throughput of the revived model on 2× PRO 6000 (P0 100 steps, G0.7);
- full-criterion baseline (Lead measured it; P0 re-measures in place, G0.6);
- the exact +0.02/γ1 recovery curve (measured at G1, 14,000 steps);
- eos rates on the mix dirs (P0 audit, G0.8);
- GLA kernel throughput (only if §10 GO).

---

### 11.12 Per-slab gradient audit (Reviewer A finding, measured)

`python scripts/repair/plan_verify.py audit --revived logs/repair_v21_planner/revived --seq 128
--steps 5 --lr 1e-4 --device cpu` with the new per-slab audit (1,920 slabs):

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

### 11.13 Delivered artifacts and the one-sided-identity statement

Delivered with this plan (no phantom files): `scripts/repair/plan_eval.py` (5-file criterion default,
fast chunkwise, `--by-position`, **contiguous two-arm** `--ctx-ablation` with validation row),
`plan_tests.py` (the ten tests of §3.5, incl. the published-context-baseline test), `plan_surgery.py` (build + `--gamma-only` + `surgery_manifest.json`),
`plan_verify.py` (identity, 1,920-slab audit, gamma sweep, ctx probe, guarded `--save-woken`),
`plan_build_data.py` (mixes/valpack/audit with eos id 2). The `retnet_hf/train.py` patches P0/P2/P3
are given as exact diffs in Appendix A and are **already applied** in the working tree (see
`CODE_BASE.md`); the runbook's Step 0p only verifies them.
**One-sided identity (final wording):** "step-0 logits are bit-identical to `v21_export` (max|Δlogits| =
0.000000e+00, fp32 CPU, 256 real tokens); after step 1 the revived capacity begins to participate
(measured L18/19 `gamma_new[0:256]` 0→1e-4→5e-4 over 5 steps), so the equality is a starting-point
statement, not a training invariant."

## 12. Execution runbook (cold, off instance → finished exports)

Paths: local `E:\Workspaces\RetNet`; remote `/root/autodl-tmp/RetNet`. **Step 0 (verify; the
P0/P2/P3/P8 patches are already applied in the working tree — see `CODE_BASE.md`): copy `retnet_hf/`,
`scripts/repair/`, `tasks/`, `tests/`, then run `python -m pytest tests -q` (65), `python
scripts/repair/plan_tests.py --slow` (10/10, exact identity + per-slab coverage + published context
baselines), `python scripts/repair/gla_tests.py` (18/18) and `gla_train_patch.py --selftest`. Do not
re-apply the patches.**
`scripts/eval_holdout.py` is legacy: the plan does not call it (it has no `--files/--by-position/--ctx-ablation`).**

**Step 1 — CPU instance (¥0.1/h).**
```
nvidia-smi; df -h /root/autodl-tmp; ls /root/autodl-tmp/RetNet
ls /root/autodl-tmp/RetNet/data_cache/pretrain_v2/*.npy | wc -l          # want 62
ls /root/autodl-tmp/RetNet/data_cache/chat_pack_v13/
ls /root/autodl-tmp/RetNet/checkpoints/retnet_500m_v21_export/
```
Missing files: upload from `PS` (`scp -r ... data_cache/pretrain_v2`, `chat_pack_v13`, the source
checkpoint, `scripts retnet_hf tasks docs/plans`). *(1b optional A0 acquisition only under §5.4.)*

**Step 2 — write configs (exact §6.4) and build data (CPU, free).**
```
cd /root/autodl-tmp/RetNet
mkdir -p tasks && cat > tasks/plan_repair_r1.json <<'JSON'
{ ... §6.4 ... }
JSON
# ... same for plan_repair_r2.json, plan_p05.json, repair_v21_r1.json, repair_v21_r2.json,
#     repair_p05_rev.json, repair_p05_ctl.json
python scripts/repair/plan_build_data.py mixes
python scripts/repair/plan_build_data.py valpack
python scripts/repair/plan_build_data.py audit      # must print ALL PASS (eos id 2)
```

**Step 3 — GPU billing on; P0 gates (≈40 min).**
```
nvidia-smi; free -g; df -h /root/autodl-tmp        # G0.1 + G0.10
# NOTE(2026-10-27): do NOT export RETNET_FUSED_CE — the fused CE backward is wrong in this env
# (measured; see P0_EVIDENCE.md). RETNET_FAST_CHUNKWISE is fine.
export RETNET_FAST_CHUNKWISE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
unset RETNET_FUSED_CE || true
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
    --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python scripts/repair/plan_verify.py identity --orig checkpoints/retnet_500m_v21_export \
    --revived checkpoints/repair_v21/revived --seq 512 --device cpu        # exact 0.0 (G0.3)
python scripts/repair/plan_verify.py identity --orig checkpoints/retnet_500m_v21_export \
    --revived checkpoints/repair_v21/revived --seq 512 --device cuda       # tolerance row
python scripts/repair/plan_verify.py audit --revived checkpoints/repair_v21/revived \
    --seq 128 --steps 5 --lr 1e-4 --device cuda        # NO --save-woken; slab audit (G0.4)
python scripts/repair/plan_surgery.py --src checkpoints/repair_v21/revived \
    --dst checkpoints/repair_v21/revived_g1 --gamma-only --gamma-top top4:0.98
cp checkpoints/repair_v21/revived/surgery_manifest.json checkpoints/repair_v21/revived_g1/
# dead-shell manifest for the P0.5 control arm / heal-first fallback (Reviewer B B18)
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
    --dst checkpoints/repair_v21/dead_shell --manifest-only --kind dead_shell
cp checkpoints/repair_v21/dead_shell/surgery_manifest.json checkpoints/retnet_500m_v21_export/
# expected: dead-shell manifest accepted (control arm): 32.92% live, 165,983,160/504,179,896
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_v21_export --tag p0_base \
    --by-position --ctx-ablation       # EXPECT per-file 3.8609/2.8393/3.5005/2.7465/3.7320, 3.5023
```
Run the slow suite here (identity + slab coverage, **≈7 min CPU**, inside the ¥5.59 P0 line):
`python scripts/repair/plan_tests.py --slow`. Record `B_last`, `Δ_ablate₀`, `Δ_marginal₀`, by-position,
the `surgery manifest accepted` line, and the
γ1 step-0 cost (`plan_eval.py` on `revived_g1`, expect ≤+0.05; if >+0.05 drop γ1).

**Step 3b — step-0 eval of `revived_g1`** (Reviewer A r2 B9; for `crit_rev(0)`):
```
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/revived_g1 --tag p05_rev_step0
```
expect ≈3.5223 (γ1 costs +0.020; if >+0.05 drop γ1 and use `revived`).

**Step 4 — P0.5 A/B (2×2,000 steps, sequential, ≈45 min, ¥10.10).**
```
# dead-shell manifest for the control arm (Reviewer B B10)
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export \
    --dst checkpoints/repair_v21/dead_shell --manifest-only --kind dead_shell
cp checkpoints/repair_v21/dead_shell/surgery_manifest.json checkpoints/retnet_500m_v21_export/
nohup python run_task.py --config tasks/repair_p05_rev.json > logs/p05_rev.out 2>&1 &
wait   # arm 1 must exit before arm 2 starts (one 2-GPU box, one DDP run at a time)
RETNET_ALLOW_DEAD_SHELL=1 nohup python run_task.py --config tasks/repair_p05_ctl.json > logs/p05_ctl.out 2>&1 &
wait
# read each step-2000 eval_loss (full val_pack = criterion) and apply §8.8
```
Apply §8.8. Cleanup: delete `p05_*/checkpoint-*`, keep the two root exports (disk).

**Step 5 — launch run 1; measure throughput.**
```
nohup python run_task.py --config tasks/repair_v21_r1.json > logs/run1.out 2>&1 &
sleep 300; tail -60 logs/run1.out   # 54,000 steps, 2 stages, manifest accepted, chunkwise=batched
# G0.7: 100-step rate must be >=1.60 it/s, else apply the §8.1 re-plan table before step 0 is far
```
(If fallback (a) was chosen: run R1-A alone from `v21_export`, then revive the A-end export and launch
R1-B from it.)

**Step 6 — G1/G2 (steps 14,000 and 54,000).**
```
cp -r checkpoints/repair_v21/run1/checkpoint-14000 checkpoints/repair_v21/gates/g1_14000
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gates/g1_14000 --tag g1 \
    --by-position --ctx-ablation
cp -r checkpoints/repair_v21/run1/checkpoint-54000 checkpoints/repair_v21/gates/g2_54000
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/gates/g2_54000 --tag g2 \
    --by-position --ctx-ablation
```
Apply §8.2/§8.3. If γ2: `plan_surgery.py --src run1 --dst run2_start --gamma-only --gamma-top top6:0.99`;
measure its step-0 cost and record. Prune R1 checkpoints (keep last) before R2; `df -h` ≥30 GB.

**Step 7 — run 2.**
```
nohup python run_task.py --config tasks/repair_v21_r2.json > logs/run2.out 2>&1 &
# recovery gate at local steps 2,000/2,300: eval_loss <= pre-γ2 + 0.03, else rollback (S5/R5)
python run_task.py --ctrl next-checkpoint     # at local step 22,000 (global 76,000) for G3
cp -r checkpoints/repair_v21/run2/checkpoint-22000 checkpoints/retnet_500m_repair_heldout
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout --tag final_heldout \
    --by-position --ctx-ablation
python run_task.py --config tasks/repair_v21_r2.json --resume     # to finish stage D
```

**Step 8 — final measurement, exports, shutdown.**
```
python scripts/repair/plan_eval.py --model checkpoints/repair_v21/run2 --tag final_chat \
    --by-position --ctx-ablation
python scripts/eval_chat.py --model checkpoints/repair_v21/run2 --tag final_chat_val
grep -c "TRAINING DONE" logs/run2.out        # verify_export ran inside train.py (365 keys, 0 _orig_mod.)
python - <<'PY'
import json, struct
for d in ("checkpoints/retnet_500m_repair_heldout", "checkpoints/repair_v21/run2"):
    with open(d + "/model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    ks = [k for k in h if k != "__metadata__"]
    print(d, len(ks), "orig_mod:", sum(k.startswith("_orig_mod.") for k in ks))
PY
```
Then stop the instance (never leave it billing) and write `RESULT.md`.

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
3. **Aggressive revival (force open layers-18/19's trained 768:1024 gates at t=0).** Measured +0.224 nat step-0
   cost and Δ_ctx unchanged (+0.2063 vs +0.2038). Recovery at a late 0.05 nat/B slope needs 4.5 B tokens
   ≈ ¥160. Rejected as a **hard one-shot switch**; the accepted default is the gradual co-trained opening
monitored by P3 (R17), with the `plan_freeze.py` fallback if the opening is net-negative.
4. **Design-formula γ reset for live heads.** +1.60 `[measured]` / +2.0–2.6 `[measured-Lead]` nat at step
   0; at 0.05–0.1 nat/B that is 16–50 B tokens of recovery, i.e. 2–6× the entire budget. Rejected.
5. **Fresh data acquisition in the main plan.** See §5.4: money is cheap, but the criterion is on local
   sources, passes are already safe (2.50), and the pipeline risk is documented (10 bugs in v21). Kept as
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

### Appendix A — patches and delivered files (execution-ready)

**Delivered files (exist now in the repo, no patch needed):**
- `scripts/repair/plan_eval.py` — 5-file criterion evaluator, fast chunkwise, `--by-position`,
  contiguous two-arm `--ctx-ablation` with the validation row.
- `scripts/repair/plan_tests.py` — the ten tests of §3.5 (fast + `--slow`).
- `scripts/repair/plan_surgery.py` — build / γ-only / manifest.
- `scripts/repair/plan_verify.py` — identity, 1,920-slab audit (isfinite), gamma sweep, ctx probe,
  guarded `--save-woken`.
- `scripts/repair/plan_build_data.py` — mixes, valpack, audit (eos id 2).
- `scripts/repair/plan_analyze.py` — tensor/data inventory.

**P0 `retnet_hf/train.py::_preflight` — surgery-manifest acceptance.** First add the module-level
imports the P0/P3 snippets need (Reviewer B r5 C1 — `json` is currently imported only inside
`_sync_resume_state`, `os` only as `_os` inside `main`, and `dist` is not imported at all, so without
these the run raises `NameError` at launch):
```python
# at the top of retnet_hf/train.py, next to the existing imports
import json
import os
import torch.distributed as dist
```
Then, after the `live, total, ratio =` line, insert:
```python
manifest = Path(getattr(args, "model_dir", "")) / "surgery_manifest.json"
if manifest.exists():
    man = json.loads(manifest.read_text(encoding="utf-8"))
    assert man["total_params"] == total, "manifest/model param mismatch"
    declared = 0
    for r in man.get("declared_zero", []):
        w = dict(model.named_parameters())[r["tensor"]].detach()
        r0, r1 = r["rows"]; c0, c1 = r["cols"]
        if float(w[r0:r1, c0:c1].abs().max()) != 0.0:
            raise SystemExit(f"[preflight] manifest zero region not zero: {r['tensor']}")
        declared += (r1 - r0) * (c1 - c0)
    for r in man.get("declared_zero_1d", []):
        w = dict(model.named_parameters())[r["tensor"]].detach()
        a, z = r["slice"]
        if int((w[a:z] != 0).sum()) != 0:
            raise SystemExit(f"[preflight] manifest 1-D zero region not zero: {r['tensor']}")
    if int(man["nonzero_at_rest"]) != live:
        raise SystemExit("[preflight] manifest nonzero_at_rest mismatch")
    kind = man.get("kind", "revived")
    if kind == "dead_shell":
        if os.environ.get("RETNET_ALLOW_DEAD_SHELL") != "1":
            raise SystemExit("[preflight] dead-shell manifest present but RETNET_ALLOW_DEAD_SHELL!=1")
        print(f"[preflight] dead-shell manifest accepted (control arm): "
              f"{ratio*100:.2f}% live, {live:,}/{total:,}")
    else:
        print(f"[preflight] surgery manifest accepted: declared-zero {declared:,} "
              f"({declared/total:.2%}), live {live:,}/{total:,} — expected to wake to 100% by step 5")
else:
    if ratio < 0.95:
        raise SystemExit(...)   # existing behaviour retained for normal checkpoints
```

**P2 `GammaGuard(TrainerCallback)`** (add after trainer construction):
```python
class GammaGuard(TrainerCallback):
    # Applied code (retnet_hf/train.py) takes the model in the constructor; callbacks in
    # transformers 4.57 get no `model`/`trainer` kwarg, so binding is explicit.
    def __init__(self, model):
        super().__init__()
        self.model = model
    def on_step_end(self, args, state, control, **kw):
        for n, p in self.model.named_parameters():
            if n.endswith("msr.gamma") and p.requires_grad:
                with torch.no_grad():
                    p.clamp_(0.05, 1.0 - 1e-6)
    def on_evaluate(self, args, state, control, **kw):
        g = [p.detach().float() for n, p in self.model.named_parameters()
             if n.endswith("msr.gamma")]
        if g:
            gg = torch.cat(g)
            live_ratio = sum(int((p != 0).sum()) for p in self.model.parameters()) / \
                         sum(p.numel() for p in self.model.parameters())
            print(f"[gamma] min={gg.min():.5f} p50={gg.median():.5f} max={gg.max():.6f} "
                  f"live={live_ratio:.6%}", flush=True)
trainer.add_callback(GammaGuard(model))
```

**P3 `SlabAudit(TrainerCallback)` — exact DDP-safe code** (add to `retnet_hf/train.py`; reuses a
`_slab_specs()` copy). At steps 1, 5, 100 and every eval it computes the dead-slab count **on every
rank**, all-reduces the maximum, lets rank 0 log it, and on an unexpected dead slab at step ≥5
broadcasts a stop flag, calls `torch.distributed.destroy_process_group()` (when initialized) and
`os._exit(3)` on all ranks (never `sys.exit` inside a DDP callback — the other ranks would keep training):
```python
class SlabAudit(TrainerCallback):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def _dead(self, model):
        grads = {n: p.grad for n, p in model.named_parameters()}
        dead = []
        for name, r0, r1 in _slab_specs():
            g = grads.get(name)
            if g is None or not torch.isfinite(g[r0:r1]).all() or float(g[r0:r1].abs().max()) == 0.0:
                dead.append((name, r0, r1))
        return dead
    def _sync(self, v):
        if dist.is_available() and dist.is_initialized():
            t = torch.tensor([v], device=torch.cuda.current_device(), dtype=torch.long)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return int(t.item())
        return v
    def _check(self, args, state, model):
        dead = self._dead(model)
        worst = self._sync(len(dead))
        if state.is_world_process_zero and worst:
            print(f"[slab] step {state.global_step}: {worst} dead slabs, e.g. {dead[:8]}", flush=True)
        if worst and state.global_step >= 5:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
            os._exit(3)
    def on_step_end(self, args, state, control, **kw):
        if state.global_step in (1, 5, 100):
            self._check(args, state, self.model)
    def on_evaluate(self, args, state, control, **kw):
        self._check(args, state, self.model)
trainer.add_callback(SlabAudit(model))
```
(Reviewer B r5 C2: 4.57's `on_step_end`/`on_evaluate` pass no `model` kwarg and `self.model` was never
set; binding at construction is required — same pattern as `make_plan_callback(...).bind(...)`.)
Expected dead set at step 1 = the read-side cascade (≤900 slabs, printed); it must be empty from
step 2. Any slab dead at step 2,000 is accumulated into `gated_params` and reported in the result table.
(~70 lines.)

**P6b (fallback only) — delivered as `scripts/repair/plan_freeze.py`.** It contains
`freeze_l1819_gates(model)` (sets `requires_grad=False` on the full 768:1024 gate set: L18/19
`norm1/norm2.gamma_new[0:256]` **and** `final_norm.gamma_new[0:256]`), `FreezeReadSide(TrainerCallback)`
(gradient-mask hook zeroing the read-side column grads for the first N steps), and
`assert_gates_zero(model)`. `scripts/repair/plan_tests.py::test_gated_gate_stays_zero` checks the frozen
model keeps those entries exactly 0 after 5 steps. Used only if §8.8 sends the run to fallback (b); the
honest liveness line then is 502,081,720 gradient-covered / 2,098,176 gated (0.416 %).

**P6 (optional write-side-only warm-up arm)** — as P6b plus freezing the read-side column grads; measured
as A/B arm (c) only if the gap is in (+0.02, +0.05].

