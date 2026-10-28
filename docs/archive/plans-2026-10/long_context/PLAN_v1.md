# PLAN_v1 — long-context phase: 2 k → 16 k (32 k probe) on the repaired RetNet-0.5B

> **Status:** DRAFT v1 for two independent reviewers (same protocol as `docs/plans/repair_v21/REVIEW_PROTOCOL.md`).
> Planner: `planner-next`, 2026-10-27 ~20:30 Asia/Shanghai. **No cloud spend was made for this document;
> no training or evaluation was run.** Every GPU number below is either a repo measurement (cited) or a
> labelled assumption to be measured in P0.
>
> **Inputs:** `docs/plans/repair_v21/{RUN_STATE,RESULT,PLAN,EXECUTION_CHECKLIST,P0_EVIDENCE,CODE_BASE}.md`,
> `docs/plans/repair_v21/evidence/LEAD_MEASUREMENTS.md`,
> `docs/archive/restored-2026-10-24/{11,30,31,32,33,34}_*.md`, the working tree at commit
> `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb` + the applied repair patches, and local read-only
> measurements of `data_cache/` and `checkpoints/retnet_500m_v21_export` (Appendix A).
>
> **Write scope of this document:** `docs/plans/long_context/` only. The four new `scripts/longctx/*.py`
> files and the six `tasks/longctx_*` JSONs are *specified here* and are prerequisites for execution
> (§10); nothing in `retnet_hf/` needs to change (verified against
> `train.py`/`plan.py`/`data.py`/`retention_fast.py`, §2.3).
>
> **Budget authority:** AutoDL balance **¥144.50 at 20:07 on 2026-10-27**, price **¥13.97/h** (user
> confirmation via the Lead; the older ¥267.76 screenshot is obsolete). Repair completion (R2 01:00 +
> exports ≈01:40) consumes ≈¥70, leaving **≈¥70 ≈ 5.0 GPU-hours** for this phase, **¥10 reserve**.

---

## 0. Executive summary (the recommended plan in ten lines)

1. **Do the decision the evidence forces: extend the context window by continued pretraining (variant A),
   and treat post-training (variant B) as a short tail, not as the main track.** Chat was already done by
   repair's D stage (0.328 B tokens, target chat-val ≤2.46); no local data or training recipe can turn a
   2 k model into a 16 k model by SFT alone, and the user's explicit goal is the window (§1).
2. **Start from the C-end held-out export** (`checkpoints/retnet_500m_repair_heldout`, R2 `checkpoint-22000`),
   not from the chat export: it is the pretrain-quality peak and the lineage of the project's primary
   metric. The R2 chat export stays the chat deliverable (§1.4, open question O1).
3. **The binding constraint is decay, not data or FLOPs.** At G2 only **9/440 heads have γ ≥ 0.999**
   (half-life ≥693 tokens); a token 16 k away contributes `γ^16384 = e^-16.4 ≈ 1e-7` to such a head.
   Without a decay policy the model *cannot* see 16 k tokens, no matter how many tokens we train. The
   plan therefore calibrates a small set of heads (top-1/2 per layer) to **γ ≈ 0.9999–0.99995**
   (half-life 6.9 k–13.9 k, 16 k-weight 0.19–0.44), chosen by a step-0 cost gate measured on the 2 k
   criterion, and lets training extend the rest (§2.2–2.3).
4. **Train at 16 k directly, 14,600 steps = 0.957 B tokens**, tokens/step unchanged at **65,536**
   (batch 2/GPU × seq 16,384 × 2 GPUs), so the measured 1.66 it/s ⇒ **≈3.1 h of GPU time** and the whole
   phase fits ¥60 spend / ¥10 reserve (§4, §6).
5. **Data: build one long-document pack from local raw text** — measured **582.7 M trainable tokens in
   documents ≥4 k tokens, 335 M of them in documents ≥16 k** (wikisource zh/en, 113 Chinese novels,
   moegirlpedia), with a deterministic **2 % document-hash hold-out (11.9 M tokens, 417 windows at 16 k)**
   for the long-context eval. Mix: stage A1 79 % long / 21 % general replay, A2 41 % / 59 %, then a 16 k
   chat tail (§3, §4).
6. **`pretrain_v2` cannot supply long documents:** its tokenizer capped every document at 8,000 chars
   (`--max_chars 8000`, `scripts/prepare_pretrain_v2.py:102`) → max observed 10,706 tokens. Its 2.31 B
   tokens are used **only as replay** (multi-document 16 k windows) at **≈37 % of the pretrain tokens**
   (0.14 pass over the 2.31 B replay pool; §3.1).
7. **Mandatory short-context regression gate:** the 5-file 2 k criterion (4,454,400 tokens, the same
   `plan_eval.py` harness) may rise **≤ +0.05 nat (T1) / ≤ +0.10 (T2)** over the C-end value; so may the
   in-window `Δ_ablate`. A failed G2 stops the run before the last half of the token budget (§4.5).
8. **The delivery claim is bounded and pre-registered:** "16 k **trained and measurably improved**
   (long-tail by-position loss at 16 k down ≥0.20 nat T2 / ≥0.30 T1; needle retrieval at 16 k up
   ≥0.10 T2 / ≥0.15 T1 absolute over the step-0 model), **not** 16 k parity with 2 k". **32 k is not trained in Tier 0**; it gets a zero-shot
   window-processing + needle probe only. Tiers 1 (+¥100) and 2 (+¥250) buy the 32 k rung and the full
   post-training variant, and are specified but **unfunded** (§6.4–6.5).
9. **Compile is the known killer and is handled first:** the 2026-10-19 16 k attempt died at step 2
   because compile/autotune time was mistaken for training time (three attempts, 393 s first step,
   killed at step 2; root cause re-analysed in `docs/32` §4.1 and `docs/33` §23). P0 therefore
   (a) sets a persistent `TORCHINDUCTOR_CACHE_DIR`, (b) measures **eager** step rate first, (c) waits
   200 compiled steps, and (d) has a `--no-compile` / default-mode fallback measured in the same window (§2.7).
10. **Cost/reachability:** Tier 0 commits **¥59.2** (training **¥43.4** + non-training **¥15.8**), keeps
    **¥10.00 reserve** of the ¥70. 16 k is reachable **iff** P0 measures ≥1.25 it/s at 16 k; below that
    the plan trims A2 at runtime (table §6.3), at <1.05 it/s it falls back to an 8 k run (1.03 B tokens,
    same ¥). 32 k training needs Tier 1 (0.3 B tokens at 32 k, **¥15.4**) and is honestly out of Tier 0.

---

## 1. Decision analysis: continue pretraining (long-context) vs post-training

### 1.1 The state we inherit (all measured; pointers in Appendix A)

| item | value | source |
|---|---|---|
| base checkpoint | `retnet_500m_repair_heldout` = R2 `checkpoint-22000` (post-anneal, pre-chat) | `RESULT.md` §Files |
| 5-file 2 k criterion | **2.5209** at G2 (step 54,000; baseline 3.5027); per-file 2.8952/1.6249/2.6373/2.2446/2.4422 | `RESULT.md`/`RUN_STATE.md` |
| G3/G4 | pending (R2 = C 22,000 + D 5,000 = 27,000 steps, ends ≈01:00; exports ≈01:40) | `RUN_STATE.md` 20:07 |
| liveness | 504,179,896/504,179,896 non-zero; 0 dead slabs; γ no longer weight-decayed | `RUN_STATE.md` G1 |
| γ at G1 | min 0.1275 / p25 0.7476 / **p50 0.9613** / p95 0.9970 / max 1.0; **9/440 ≥0.999**, 118 ≥0.99, 5 <0.5 | `RUN_STATE.md` |
| γ in `v21_export` (before repair) | p50 **0.5660**, max **0.9989**, **0/440 ≥0.999**, 22 ≥0.99, 33 ≥0.98 | [measured] local, Appendix A.1 |
| context at G2 | `Δ_ablate +0.2075`, **`Δ_marginal +0.0202`** ⇒ effective context still ≈256–512 tokens | `RESULT.md`; `LEAD_MEASUREMENTS.md` §5 |
| chat | D stage target ≤2.46 (v21's 2.4595); pre-chat C-end expected **4.3–4.7** [assumption, measured at G1]; the 833-window protocol anchors at `v21_export = 2.4741` | `PLAN.md` §2.5; `logs/repair_v21_planner/_chat_val.py` |
| throughput | **1.66 it/s = 108,760 tok/s** at 65,536 tokens/step (2× PRO 6000, chunkwise, bf16, bnb-8bit) | `RUN_STATE.md` 10:27; v21 1.69/110,756 `docs/31` §2 |
| data on the instance | `pretrain_v2` 62 shards, `chat_pack_v13`, `v21_export`, repair mixes, `val_pack`; **no literature/raw long-doc corpus** | `logs/repair_v21_planner/instance_phase1_evidence.log` |

So the inherited model is a **repaired 2 k model**: quality recovered to 2.5209 (R2 will move it further),
all 504 M parameters alive, but long-range memory is still absent. That is the gap this phase targets.

### 1.2 What has been tried, and what it cost (the evidence that shapes the decision)

1. **v21 from-scratch-style pretraining (10.2 B tokens, ¥291, 20.8 h)** moved the same criterion
   3.6287 → 2.8471 (best, 1.15 B tokens) and then **back to 3.5023** in 8.2 B code/math tokens. The
   lesson is *mix, not token count* (`docs/31` §5.1, `docs/32` §2, `docs/33` §1–2). Any long-context run
   below therefore keeps a **large general replay share** (21 % of A1, 59 % of A2, 37 % overall) and
   gates the 2 k criterion.
2. **Repair (5.57 B tokens planned, ≈¥257 spend, 17 h)** re-earned 2.5209 by step 54,000 with a
   natural-ratio mix (54 % zh) and revived the 338 M dead parameters. It cost most of the remaining
   budget; the hold-out number is the project's best *balanced* result.
3. **The repair's own context work was diagnostic, not a solution.** The plan explicitly deferred
   4 k/16 k training ("criterion is 2048; the 16 k attempt failed on compile time; chunk count doubles
   → VRAM/compile risk; no measured benefit on the criterion" — `PLAN.md` §13 item 7). The dose–response
   measurements say the same thing from the other side: a global γ reset costs **+1.60 nat**
   (`[measured]`, §4.1 of the repair plan), and even a +2 % decay raise costs **+0.177 nat and flips
   `Δ_ctx` negative** (`LEAD_MEASUREMENTS.md` §3) — the weights are adapted to short memory. Only a
   *training experiment* can change that (`LEAD_MEASUREMENTS.md` §3.3 conclusion).
4. **The only prior 16 k full run attempt (v22, 2026-10-19) failed operationally, not technically**:
   first 16 k attempt mis-ran an old `train.py`; second hit `rows are 2049 wide, expected 16385`
   (packed chat val is 2049 wide — our plan builds a 16,385-wide val pack); third started, used 81 GiB,
   took **393 s on step 1**, was killed at step 2 (2 min) — and the post-mortem concluded that most of
   that was **one-time Inductor compile/autotune**, with the advice: persistent cache, measure
   `--no_compile` pure rate first, wait ≥3 compiled steps (`docs/32` §4.1; `docs/33` §21–23).
   **8 k was never tried** (`docs/33` §7).
5. **The context budget was never spent on context.** Every GPU-hour so far went to quality repair; the
   user's 16 k/32 k goal is the one inherited objective that has had **zero** dedicated training compute
   (v22's 16 k attempt ran for minutes).

### 1.3 The option space

| option | what it buys | cost in Tier 0 | verdict |
|---|---|---|---|
| **A. Long-context continued pretraining** (16 k, long-doc + replay mix, γ calibration) | the only mechanism that can extend the *effective* window; trains the decay and the weights together | ¥43.4 training | **recommended main track** |
| **B. Post-training only** (SFT / chat / long-context instruction at 2 k, or a 16 k chat SFT on re-sliced chat data) | chat behaviour; already delivered by repair D (0.328 B) | 0.1–0.5 B tokens = ¥7–35 | **tail only**: cannot create 16 k ability (§1.4) |
| C. γ-only edit (calibration, no long training) | nothing durable: a one-shot γ overwrite is measured to cost +0.02…+1.60 nat and does **not** improve `Δ_marginal` (`LEAD_MEASUREMENTS` §3) | ¥1–2 | rejected as a standalone |
| D. Architecture change (full GLA / per-channel decay / extra attention) | possibly better long-range modelling at scale | kernel + 0.5–1 B retraining ≈¥30–40 (repair plan §10) and unproven at 0.5 B | out of scope, unfunded |
| E. Do nothing / archive the 2 k result | — | 0 | fails the user's explicit goal |

### 1.4 Recommendation: A now, with B0 as a tail; B-full only in Tier 1+

**A is the only track that can move the target metric.** Three independent arguments:

1. **Capacity argument.** The model has no position table; position enters only through the xPos-style
   rotation (`_project_and_rotate`, `modeling_retnet.py:166-190`) and the decay `γ^Δ`. The rotation
   extrapolates by construction; the decay does not — a 16 k-old token survives only in heads whose γ
   is ≈1. At G2 only 9 heads satisfy γ ≥ 0.999, and `Δ_marginal = +0.02` says even the 2 k window is not
   being used beyond ~256–512 tokens. A post-training pass at 2 k cannot change this: it never optimises
   any loss at positions >2 k, so no gradient ever reaches the long-range weights/γ.
2. **Data argument.** "Long-context instruction" data does not exist locally at the needed length: all
   chat/SFT packs are packed at 2,049 columns; `longevorolebench` profiles are ≤9 k chars; the only
   genuinely long local text is prose (wikisource/novels/moegirl, §3). A B track at 16 k would have to
   *be* mostly re-cut chat, i.e. a weaker version of A's tail, at a higher cost per useful token.
3. **Budget argument.** Tier 0 is ~5 GPU-hours. A B-only round spends them on a distribution that the
   repair just spent 0.328 B tokens on (chat-val ≤2.46 target) and leaves the explicit goal untouched.
   The cheap, correct sequencing is **A (context) → B0 (short chat tail, 0.098 B)**, with B-full (long
   context SFT, 0.3–0.5 B) only if Tier 1/2 money arrives.

**Starting checkpoint choice.** Use the **C-end held-out export**. The chat export's own gate allows its
2 k held-out to be ≤ C-end + 0.10 (`PLAN.md` §8.5), i.e. it is the weaker pretrain base; long-context
training from it would start 0.03–0.10 nat behind and the phase's primary comparison (2 k criterion
regression vs start) would be noisier. The chat tail (A3/B0) then restores part of the chat behaviour and
the **R2 chat export remains the product chat model** until a fully funded B track exists. (O1 asks the
Lead to confirm; the plan is written so that swapping the base is a one-line config change and does not
alter any other number.)

**GLA-S competes for the same ¥.** Its measured target is `Δ_marginal ≥ +0.02` at 2 k for ≈¥5.7–9.5
(`GLA_FINAL_DECISION.md`). That is a 2 k marginal-context pilot, not a 16 k mechanism; funding it in
Tier 0 would cut 0.13–0.21 B tokens of 16 k training. **Recommendation: defer GLA-S until the
long-context rung is measured** (O3).

### 1.5 What would change this decision

- If G3/G4 shows the repair's C-end criterion is much worse than expected (>3.10) or chat/held-out
  exports are broken → re-plan with the Lead before spending; the LC phase assumes a ≤2.85-class base.
- If the P0 rate gate fails (<1.05 it/s at 16 k) → 8 k fallback (§6.3); A remains the right track but the
  deliverable claim becomes "8 k trained + 16 k/32 k zero-shot".
- If the Lead decides the *product* must be a conversation model before any context work → swap in
  B-only (0.25 B chat tokens at 2 k, ≈¥10) and keep context for the next funding tier; the plan makes
  this a one-configuration switch, not a rewrite (§5).

---

## 2. Technical route: RetNet at 16 k and 32 k

### 2.1 Why context length is a decay problem in this model, and only a decay problem

RetNet-0.5B has **no position embedding table** (`config.json`: no `max_position_embeddings`). Position
enters through two paths only: the xPos-style rotation on q/k (`retnet_hf/modeling_retnet.py:166-190`)
and the per-head geometric decay `γ_h^Δ`. The rotation is relative and extrapolates by construction; the
**decay is the memory length**. In chunkwise mode the long-range path is the inter-chunk state scan
`retention_fast.py:121-171`: state is multiplied by `γ^(C·κ)` every chunk (C = 128), and a token Δ
positions back contributes `γ^Δ` to the current output. Hence:

| quantity | formula | meaning |
|---|---|---|
| contribution of a token Δ back | `w(Δ) = γ^Δ` | information actually retrievable |
| half-life | `H = ln 0.5 / ln γ` | position at which the weight is 0.5 |
| nominal span | `1/(1−γ)` | the scale the decay was "designed" for |
| 16 k requirement | `w(16384) ≥ 0.1 ⇒ γ ≥ 0.99986`; `w ≥ 0.4 ⇒ γ ≥ 0.99994` | heads that can carry 16 k |
| 32 k requirement | `w(32768) ≥ 0.1 ⇒ γ ≥ 0.99993`; `w ≥ 0.4 ⇒ γ ≥ 0.99997` | heads that can carry 32 k |

The chunkwise kernel supports any `seq_len` that is a multiple of `chunk_size`
(`retention_fast.py:103-105` raises otherwise): 16,384/128 = 128 chunks, 32,768/128 = 256 chunks. The
model, the trainer, the rotation cache and the evaluator are all length-agnostic; **nothing needs to be
rewritten to *run* at 16 k, but the model cannot *see* 16 k until the decays are long enough.**

### 2.2 γ half-life table (measured) and the resulting policy

**Measured distributions** (Appendix A.1 and `RUN_STATE.md`):

| γ | half-life | span | `w(2048)` | `w(16384)` | `v21_export` heads | repair G1 heads |
|---:|---:|---:|---:|---:|---:|---:|
| 0.900 | 6.6 | 10 | ≈0 | ≈0 | 66 ≥0.9 | — |
| 0.9613 | 17.6 | 26 | 1e-35 | 0 | **p50** | **p50** |
| 0.980 | 34.3 | 50 | ≈0 | 0 | 33 ≥0.98 | — |
| 0.990 | 69.0 | 100 | 1e-9 | 0 | 22 ≥0.99 | 118 ≥0.99 |
| 0.997 | 230.8 | 333 | 2.1e-3 | 5e-22 | p95 = 0.9896 | **p95 = 0.9970** |
| 0.999 | 692.8 | 1,000 | 0.129 | **7.5e-8** | **0** | **9** |
| 0.9999 | 6,931 | 10,000 | 0.815 | **0.194** | 0 | ? (≤9) |
| 0.99995 | 13,863 | 20,000 | 0.902 | **0.441** | 0 | 0 assumed |
| 0.99999 | 69,315 | 100,000 | 0.980 | **0.849** | 0 | 0 assumed |
| design h=12: 0.99999237 | 90,867 | 131 k | ≈1 | 0.883 | 0 (dead heads, then revived) | among the 9? |

Reading: even the repaired model's **median head forgets within ~18 tokens and its best 9 heads within
~700 tokens**. A 16 k-old token is invisible (`γ^16384 ≈ 1e-7`) to every head that is not ≈1. Therefore
the phase needs (a) a small number of **calibrated long heads** and (b) training that makes them useful.
The surgery had already initialised the revived heads with the design formula
(`γ = 1−2^(−5−h) ≥ 0.999992`, `PLAN.md` §3.2 rule 7); at 2 k training they were shortened again (only 9
survive above 0.999), which is exactly what "the data only needs 2 k" predicts.

**Policy — three candidates, one measured decision at P0 (no code change, offline checkpoint edit):**

| candidate | edit (per layer, top-k heads by current γ) | heads | 16 k weight | expected step-0 cost |
|---|---|---:|---:|---|
| C0 | none | 0 | 0 | 0 |
| C1 | top-1 → `max(γ, 0.99995)` | 20 | 0.44 | low [assumption] |
| C2 | top-2 → `max(γ, 0.9999)` | 40 | 0.19 | +0.05…+0.20 [assumption from dose–response] |
| C3 | top-2 → `max(γ, 0.99995)` | 40 | 0.44 | +0.10…+0.30 [assumption] |

Selection rule (measured on the **full 4,454,400-token 2 k criterion**, one model load, base γ restored
between candidates; ~40 s per candidate):
1. measure C0 → C1 → C2 → C3;
2. choose the **most capable candidate with step-0 cost ≤ +0.10 nat**, capacity order
   **C3 (40 heads · w=0.44) > C2 (40 · 0.19) > C1 (20 · 0.44) > C0**;
3. if no candidate is ≤ +0.10, choose the most capable with cost ≤ **+0.20**, set warmup 300 and run the
   step-1,000 recovery watch (the repair's γ2 recovery argument: Adam closes 30–70 % of a γ-injected gap
   in 10²–10³ steps, `PLAN.md` §4.2); if still none, **C0**;
4. never shorten a head (`γ ← max(γ, target)`), exactly as repair γ1/γ2; assert only
   `blocks.*.msr.gamma` differs (`torch.equal` on the other 364 keys) and write `gamma_manifest.json`;
5. record the candidate's `Δ_ablate`/`Δ_marginal` at 2 k (must not lose >0.02 ablation) and its
   within-doc by-position/long-tail loss at 16 k (it should **improve** the long end even at step 0 —
   if it does not, the calibration is not doing what it is for and C0 is used).

**Why not a global reset:** measured +1.60 nat (`PLAN.md` §11.6; `LEAD_MEASUREMENTS.md` §3), i.e. 16–50 B
tokens of recovery — 2–5× the whole Tier-0 budget. **Why not "let γ learn alone":** the gradient to a
head's γ is proportional to the long-range error it would fix; with all decays ≤0.999 the long-range
error cannot be felt at 16 k (the state is gone), so learning is at best very slow. Calibrate-then-train
is the only affordable order.

**During training** γ stays learnable (repair has `--no_decay_1d` default ON, `train.py:594`), the
`GammaGuard` clamps to `[0.05, 1−1e-6]` and logs min/p50/max at every eval. Two monitoring rules:
if the **calibrated** heads' median falls below 0.999 by G2 (mid-run), the data is telling us long memory
is useless — continue but downgrade the claim (§4.5 S7); if a calibrated head goes **above** 0.99999 the
clamp holds it.

### 2.3 What must change, and what must not

| item | repair (2 k) | long-context phase | where |
|---|---|---|---|
| `seq_len` | 2,048 | **16,384** | `plan.seq_len` → `train.py:665` |
| per-GPU batch | 16 | **2** | keeps **32,768 tokens/GPU**; `task.batch_size` |
| tokens/step (2 GPUs) | 65,536 | **65,536** (unchanged) | cost per step unchanged |
| `eval_batch_mult` | 2 | **1** | eval batch = 2 → same compiled shape as training (`train.py:700`) |
| `chunk_size` | 128 | 128 | `L/128 = 128` chunks, kernel any multiple (`retention_fast.py:103`) |
| mode / kernel | chunkwise / fast | same | `RETNET_FAST_CHUNKWISE=1` |
| compile | max-autotune-no-cudagraphs | same + **persistent cache**; fallbacks measured (§2.6) | `train.py:821-869` |
| `val_dir` | `val_pack` (2,049 wide) | **`val_16k_flat`** (16,385 wide) | `PackedChatDataset` asserts `seq+1` (`data.py:24`) |
| in-run eval | 40 batches × 2 = 80 rows | 40 × 2 = 80 rows = 1.31 M tokens | `run_task.py:123` |
| data | `pretrain_v2` flat | long-doc pack + replay + re-sliced chat | §3, new build script |
| γ | learned (+γ1/γ2) | **+ C1–C3 calibration at t=0** | offline checkpoint edit (§2.2) |
| model config | — | **unchanged** (no position table to extend) | `config.json` |
| `retnet_hf/*.py` | — | **no change** | verified against the 4 files above |
| 2 k criterion evaluator | `plan_eval.py` | **unchanged, reused** (`--seq-len` already a flag, `plan_eval.py:200`) | §8 |
| long-context evaluator | — | **new** `scripts/longctx/longctx_eval.py` | §8, §10 |

Two operational notes that the 2026-10-19 attempt got wrong and this plan fixes:
`PackedChatDataset` requires `rows == seq_len+1` (that is the `rows are 2049 wide, expected 16385`
failure of v22 attempt #2) → we build all val packs at 16,385 width; and `_FlatStage` re-slices any
already-tokenised stream to any `seq_len+1` width with no retokenisation (`data.py:158-235`), so the
long-doc pack and the replay pack are plain int16 streams — no 5 GB duplicate packs.

### 2.4 Memory and throughput per configuration (assumption-labelled)

**Memory model (measured fit):** a two-point fit to the v21 report's measured points gives
`peak ≈ 4.8 GiB + 2.176 MiB × (tokens per GPU)`; the points are 76.1 GiB at 32,768 tokens/GPU
(seq 2,048 × batch 16) and 147.4 GiB at 65,536 (`docs/31` §6.5.2, `docs/32` §4). The 2026-10-19 16 k
attempt measured **81 GiB** at 16,384 × batch 2 = 32,768 tokens/GPU — 5 GiB above the fit, still 12 GiB
below the 93.5 GiB usable. [derived] The activation tensors scale with tokens/GPU
(`inner: B·H·L·C`; `S_all: B·H·(L/C)·kd·vd`), not with seq-len at fixed tokens, so the same 76–88 GiB
envelope is expected at **every** length in the table (measured at 16 k; the 32 k row is the riskiest).

| seq | batch/GPU | grad accum | tokens/GPU | tokens/step | peak GiB | assumed tok/s | it/s | ¥/B incl 8 % | steps per 1 B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 16 | 1 | 32,768 | 65,536 | **76.1 [measured]** | **108,760 [measured]** | **1.66** | 38.53 | 15,259 |
| 4,096 | 8 | 1 | 32,768 | 65,536 | 76–81 [derived] | 103,322 (0.95×) [assumption] | 1.58 | 40.56 | 15,259 |
| 8,192 | 4 | 1 | 32,768 | 65,536 | 76–81 [derived] | 97,884 (0.90×) [assumption] | 1.49 | 42.82 | 15,259 |
| **16,384** | **2** | **1** | **32,768** | **65,536** | **76–84** (81 measured on the v22 attempt) | **92,446 (0.85×)** [assumption] | **1.41** | **45.33** | 15,259 |
| 32,768 | 1 | 1 | 32,768 | 65,536 | 81–88 [derived] | 81,570 (0.75×) [assumption] | 1.24 | 51.38 | 15,259 |

Notes: tokens/step is constant, so *steps per token budget never change* — only the cost per token does.
The 0.85×/0.75× ratios are **assumptions**; the only same-family evidence is a 272 M model where
512 → 2,048 dropped per-token throughput 16 % (4,267 → 3,589 tok/s, `docs/11` §6.2), which mixes kernel
and small-batch effects. P0 measures the real rate before any token commitment (§2.6, §6.3).
OOM fallbacks, in order: `eval_batch_mult` already 1; batch 1 + `grad_accum 2` (same tokens/step,
+5–10 % step time, two forwards per optimizer step); `--grad_checkpoint` (+25 % step time); never
reduce `seq_len` (the phase's whole point).

### 2.5 Compute is linear in tokens — the budget risk is *rate*, not FLOPs

[derived] Per-token FLOPs of the retention paths at H = 22, kd = 64, vd = 128, C = 128:
inner chunk `2C(kd+vd) ≈ 49 k`; state update `2·kd·vd ≈ 16 k`; cross-chunk `2·kd·vd ≈ 16 k`; the
inter-chunk closed-form scan `S_all = T @ U` costs `2·nc·kd·vd/C` per token, which at 16 k (nc = 128) is
`≈16 k` and at 2 k `≈2 k`. Total retention ≈ **1.85 MFLOP/token at 2 k → 2.16 MFLOP/token at 16 k**
(+17 % of a 0.2 % cost component), against ≈**1.01 GFLOP/token** for the 504 M-parameter model. The step
FLOPs therefore change by **<0.05 %** between 2 k and 16 k. Any measured throughput loss at 16 k is
kernel/launch/memory-bandwidth efficiency, not arithmetic — which is why the 0.85× assumption is
plausible but must be measured, and why an 8 k fallback does not "save compute" (it only saves risk).

### 2.6 The 16 k compile problem: P0 procedure (this is a paid gate, ≤¥4.2)

The v22 failure chain (`docs/32` §4, `docs/33` §21–23): (1) old `train.py` rejected `--no_decay_1d`;
(2) packed val was 2,049-wide; (3) the run was killed after 2 steps because "393 s for step 1, 120 s for
step 2" looked like training time — the post-mortem re-read `retention_fast.py` and showed the chunkwise
scan has **no per-chunk Python loop** (closed-form `S_all = T[None] @ U`), so the cost was one-time
Inductor compile/autotune; the same notes recommend a persistent `TORCHINDUCTOR_CACHE_DIR`, measuring
`--no_compile` first, and waiting ≥3 compiled steps. P0 executes exactly that:

```
# G0.4 — rate probe (sequence fixed; nothing else changes)
export TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache   # persistent, reuse after restart
python run_task.py --config tasks/longctx_probe_eager.json   # --no-compile, 20 steps
  -> record: step time, nvidia-smi peak, disk
python run_task.py --config tasks/longctx_probe_comp.json    # compile max-autotune-no-cudagraphs, 200 steps
  -> allow <=15 min for compile; steady rate = mean of last 50 steps
```
Decision: compiled steady ≥1.45 it/s → use compiled; 1.25–1.45 → compiled with the §6.3 trim; compile
unstable/failed **or** compiled <1.25 while eager ≥1.25 → run eager (`--no-compile`); both <1.05 → 8 k
fallback (§6.3). The compile cache must be reused by the real run (same cache dir, same env), otherwise
the first 200 steps' compile time is charged twice.

---

## 3. Data plan

### 3.1 What exists, measured (and what cannot be used for long documents)

**(a) `data_cache/pretrain_v2` — the repair corpus (int16, 20 k BPE).** Exact inventory from
`manifest.json` + file sizes (Appendix A.2): CFE-zh 1,013,826,215 tokens / 842,388 docs; wiki_zh
202,958,320 / 119,022; fineweb-edu 504,765,133 / 548,937; cosmopedia 403,355,751 / 435,046;
open-web-math 151,922,835 / 120,048; poetry 30,418,286; skypile 504,097,083 / 710,028. **Its documents
are too short to teach 16 k:** `prepare_pretrain_v2.py` cleans and truncates every document with
`--max_chars 8000` (default, `scripts/prepare_pretrain_v2.py:102`); measured eos-delimited document
lengths over 50–60 M tokens/source are:

| source | p50 | p90 | max | docs ≥8 k tokens (share of tokens) |
|---|---:|---:|---:|---:|
| CFE-zh | 981 | 3,031 | **10,706** | 0.1 % |
| wiki_zh | 1,448 | 6,313 | **10,576** | 16.9 % |
| skypile | 509 | 1,380 | **8,667** | 0.03 % |
| fineweb-edu | 719 | 1,976 | **4,038** | 0 % |
| cosmopedia | 847 | 1,416 | **4,424** | 0 % |
| open-web-math | 977 | 2,582 | **7,509** | 0 % |

So `pretrain_v2` is a **2 k corpus by construction** (and v21 trained at 2 k, which is why the model's
γ collapsed). It is used in this plan **only as replay**, where a 16 k window is a multi-document pack —
useful against forgetting, insufficient for long-range learning.

**(b) Local long-form raw text — measured with the project tokenizer (vocab 20,000, eos id 2).** These
files are tokenised now? No: they are raw JSONL, tokenised on the fly for this table with
`BPETokenizer.load(data_cache/pretrain_merged/bpe_tokenizer.json)` (SHA256 `ABC0EAFA…`, identical to
`chat_pack_v13`'s and `chat_recovery_mix`'s — Appendix A.3). Estimated token counts use the measured
tok/byte of each source (sampled 20–40 MB) applied to the full file bytes; document lengths are exact
per-document token estimates from the same per-document ratio, measured over the **whole file**:

| source (raw JSONL) | docs | MB | est tokens | tok/byte | p50 doc tok | docs ≥16 k → tokens | ≥8 k | ≥4 k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `literature/wikisource_zh.jsonl` | 58,009 | 629.1 | 253.2 M | 0.4128 | 602 | 2,991 → **113.9 M** | 9,218 → 186.0 M | 15,178 → 222.2 M |
| `literature/wikisource_en.jsonl` | 51,998 | 629.2 | 172.9 M | 0.2822 | 1,090 | 1,614 → **51.6 M** | 4,980 → 88.8 M | 12,062 → 130.0 M |
| `a_grade/scholar_novels.jsonl` | 113 | 527.4 | 148.9 M | 0.2843 | 543,779 | 112 → **148.9 M** | 113 → 148.9 M | 113 → 148.9 M |
| `a_grade/moegirlpedia.jsonl` | 153,584 | 780.5 | 238.6 M | 0.3150 | 810 | 851 → **26.6 M** | 3,400 → 55.0 M | 10,086 → 92.6 M |
| `literature/gutenberg_plain.jsonl` | 25 | 3.0 | 0.9 M | 0.2978 | 35,703 | 25 → 0.9 M | 25 → 0.9 M | 25 → 0.9 M |
| **total** | 263,729 | 2,569.2 | **814.5 M** | — | — | **5,593 → 341.9 M** | 17,736 → 479.6 M | 37,464 → 594.6 M |
| `a_grade/chinese_novel_cc0.jsonl` | 20,000 | 8.5 | 3.2 M | 0.4071 | 50 | 2 | 96 | 223 |

CJK-char fraction: wikisource_zh 0.802, scholar_novels 0.841, moegirlpedia 0.653. `gutenberg_plain` is
capped at 120,000 chars/book by its builder (`scripts/download_literature.py`-derived, 25 books → 0.9 M
tokens), so it is negligible and used only for diversity.

These long documents are **new information for the model**: none of the four sources is part of
`pretrain_v2` (the pretraining lineage: CFE, wikipedia_zh, poetry, fineweb, cosmopedia, math, skypile),
and only small capped slices were used in chat SFT (moegirl ≈12 M tokens, scholar_novels cut by
`novels_plain_tokens`, wikisource only as `_rp` mined dialogue pairs — `scripts/build_chat_mix_v9.py`
§199-233). The phase therefore trains on **≈0.54 B unseen long-document tokens, not a replay** of the
repair corpus.

**(c) Incompatible / out-of-scope for the long-doc pack.**
- `skypile` (504 M tokens): R2 already trained on 10 skypile shards (0.504 B unseen tokens,
  `RUN_STATE.md`); keep it out of this phase for licence/hygiene reasons. It would not help anyway: max
  document 8,667 tokens.
- `pretrain_merged` (1.31 B int64 tokens, same BPE `ABC0EAFA…`, 2026-08-20 corpus): usable as replay if
  needed, but `pretrain_v2` already covers replay and is int16. Not used.
- `hf_pack_ctx16k` / `ctx16k_val` (the v22 0.5 B-token pack, 60 % code / 25 % chat / 10 % math / 5 %
  prog) are **not** in the local `data_cache/` listing; the instance may still have them (the 2026-10-26
  clone carried other packs — check at staging). If present they are **code-heavy** and were built from
  boundary-less flat streams — the `docs/33` §1–2/§8 lesson says do not push a chat-repaired model
  further into code. Use at most 20 % as replay, never as the long-doc source.
- `chat_pack_v13` (552.3 M packed tokens, 269,561 × 2,049): incompatible with 16 k as-is, but **re-sliced**
  to 16,385 width it is the only long-context instruction-shaped data we have (§5).
- `roleplay/`, `a_grade/refined_anime`, `r1_110k_sft`, `i_wonder_why`, `novelist_cot`: short
  dialogue/instruction corpora; already in chat_pack_v13; not used for long docs.

**(d) Practical notes.** (i) `literature/wikisource_zh_plain.jsonl` / `wikisource_en_plain.jsonl`
(14 MB / 142 MB) are **derived prose-extraction variants** (`scripts/mine_literature.py`, dialogue
markup stripped, smaller) — not used: the builder takes the full raw `text` field, which preserves the
document boundaries and length that this phase needs. (ii) The two wikisource files were downloaded with
a 150,000-doc / 600 MB cap (`download_literature.py`); re-pulling more is a Tier-1 data-scaling option
(network + CPU only, no GPU cost). (iii) Provenance/licence: wikisource = CC BY-SA, gutenberg = public
domain; `scholar_novels`, `moegirlpedia` are community corpora already used for chat SFT (licence status
to be stated in the result table; open question O5 offers a restricted pool).

### 3.2 What must be built: `scripts/longctx/build_longctx_data.py` (new, ~350 lines; spec + tests in §10)

CPU-only, local (free), deterministic (seed 7). Modes:

```
python scripts/longctx/build_longctx_data.py docs      # tokenise + filter + 2% doc-hash holdout + shards
python scripts/longctx/build_longctx_data.py mixes     # A1/A2/A3 dirs by hardlink (no copy)
python scripts/longctx/build_longctx_data.py valpacks  # val_16k_flat (270 rows) + val_docs index, per seq
python scripts/longctx/build_longctx_data.py chatslice # chat_pack_v13 -> 16,385-wide packed rows
python scripts/longctx/build_longctx_data.py audit     # eos/shard/width/disjointness checks, prints ALL PASS
```

Rules: `tok/byte`-measured tokenizer (`pretrain_merged/bpe_tokenizer.json`); per document `text + eos(2)`
(no bos inside long docs — the pack is a continuous stream; `_FlatStage` requires only eos presence,
`data.py:120-149`); documents with `< 4,096` tokens dropped; **hold-out = `sha1(text)[:8] % 100 < 2`
applied to every document before sharding** (deterministic, ~2 %; the hold-out is written to
`val_docs/*.jsonl` and tokenised into `val_docs/{src}.ids.npy` + `index.json` with `(start, length,
sha1)` per document); train shards ~250 M tokens each, int16, `shard_00000.npy…`; no length cap on a
document (flat streams handle 0.5–8 M-token novels); exact-text dedup by sha1 inside each source.

Build-time estimate [derived from measured tokenizer rate]: full-tokenise 814.5 M tokens at
1.10–3.10 M tok/s (measured on this machine, Appendix A.3) = 4.4–12.4 min, plus JSON parse/IO and
1.16 GB of writes ≈ **30–40 min total**, zero GPU cost. Sanity run on the first 10 M tokens
(`--limit-tokens 10000000`) before the full build.

**Why not `plan_build_data.py`:** it builds only what can be hardlinked from `pretrain_v2` (46/30-shard
mixes + the 2,049-wide `val_pack` + an eos audit); it cannot tokenise raw JSONL, and it has no
document-length filter/hold-out/16 k-wide val pack. This plan **reuses its patterns** (hardlink farms,
`valpack` window arithmetic, eos-id-2 audit, `ALL PASS` gate) inside the new script, and keeps
`plan_build_data.py` untouched so repair results stay reproducible.

### 3.3 Mixes and token arithmetic (target = Tier 0 variant A)

| dir | contents | tokens | long-doc share | used by |
|---|---|---:|---:|---|
| `data_cache/longctx/longdocs` | all long-doc shards, train side (L1 ≥16 k + L2 4–16 k) | **582.7 M** | 100 % | link source |
| `data_cache/longctx/mixA1` | longdocs + 1 CFE + 1 wiki_zh + 1 fineweb replay shards | 734.9 M | **79.3 %** | stage A1 |
| `data_cache/longctx/mixA2` | longdocs + 6 CFE + 2 wiki_zh + 3 fineweb + 3 cosmopedia + 2 math + poetry | 1,423.3 M | **40.9 %** | stage A2 |
| `data_cache/longctx/chat16k` | chat_pack_v13 train re-sliced to 16,385 (32,724 rows) | 536.2 M | — | stage A3 |
| `data_cache/longctx/val_16k_flat` | pretrain_v2 val, 270 × 16,385 int16 + ones wcode | 4.42 M | — | in-run `eval_loss` |
| `data_cache/longctx/val_docs` | 2 % doc-hash hold-out, flat ids + doc index | **11.9 M** | — | by-position & needle (§8) |

Stage token arithmetic (14,600 steps × 65,536 tokens/step = **956,825,600 tokens**):

| stage | steps | tokens | dir share | long-doc tokens | replay tokens | passes |
|---|---:|---:|---:|---:|---:|---|
| A1 long | 7,500 | 491,520,000 | 79.3 % | 389.8 M | 101.7 M | 0.67 pass on 582.7 M |
| A2 mixed | 5,600 | 367,001,600 | 40.9 % | 150.1 M | 216.9 M | 0.26 pass |
| **A1+A2** | **13,100** | **858,521,600** | — | **540.1 M (0.93 pass)** | **318.4 M (0.14 pass of 2.31 B)** | — |
| A3 chat | 1,500 | 98,304,000 | — | — | — | 0.18 epoch of chat16k |
| **total** | **14,600** | **956,825,600** | — | | | |

A2's replay selection is deliberately spread over all six pretrain sources (the v21 forgetting lesson is
composition, not size). The held-out long-doc split (11.9 M tokens) is excluded from `longdocs` before
linking.

### 3.4 Audit, contamination and disjointness

1. **eos audit (adapted band — long docs are sparse by design):** flat-stream eos density must equal
   `docs/tokens` per pack; expected `longdocs` L1 ≈ **0.0017 %** and L2 ≈ **0.0126 %**; acceptance
   `[0.001 %, 0.03 %]` per shard-set, and exactly `#docs` eos counted from the index. (The repair band
   of 0.03–0.15 % is for ≤10 k-token web docs and must **not** be applied here.) Replay packs must keep
   the repair-measured rate 0.104–0.112 %.
2. **Hold-out leak check:** `assert set(holdout_sha1) ∩ set(train_sha1) == ∅` by construction; additionally
   run a 64-token shingle overlap between `val_docs` and `longdocs` (expected 0 because the split is by
   document hash) and between `val_docs` and `pretrain_v2/*_val.npy` (different corpora; expected 0).
3. **2 k criterion untouched:** the criterion reads `data_cache/pretrain_v2/*_val.npy` directly
   (`plan_eval.py:87`); nothing in this plan writes there. `assert_val_disjoint` (`train.py:227`) already
   refuses a val dir equal to a stage dir; all longctx dirs are distinct.
4. **Widths:** `val_16k_flat` must be exactly `(270, 16,385)` int16 + uint8 ones; `chat16k` rows exactly
   16,385 wide, `wcode` per row preserved (only pad tokens removed before re-cutting: 536,204,454 valid
   tokens → 32,724 rows, 21,714 tokens dropped); the 2 k `val_pack` stays the 2,175 × 2,049 file
   (untouched).
5. **Provenance table** in `meta.json`: source file, licence class (CC/PD/community), docs before/after
   filter, holdout count, tok/byte, build command, tokenizer hash. The result table will state the
   Chinese share of the long-doc train pool (≈78 % zh) and of the effective A1+A2 mix (≈66 % zh with
   replay).

### 3.5 Staging and upload (this is what the no-GPU window is for)

The instance already has `pretrain_v2`, `chat_pack_v13`, `val_pack` and the repair exports
(`instance_phase1_evidence.log` / `EXECUTION_CHECKLIST.md` §1b) but, per that staged-state log,
**not** `literature/` or `a_grade/` raw text — verify with `ls data_cache` at staging and adjust the
upload set if any v22 artifact (`hf_pack_ctx16k`, `ctx16k_val`) is still present. Plan:

1. **Build locally** (free CPU, ~30–40 min): `docs`, `mixes` (links stay local; re-link on instance),
   `valpacks`, `chatslice` can run on the instance later, `audit`.
2. **Upload only** what cannot be rebuilt from instance data: `longdocs` shards (**1.16 GB** int16) +
   `val_docs` (24 MB) + `val_16k_flat` (9 MB) ≈ **1.2 GB**. Optionally also `mixA1/mixA2` shard lists
   (a JSON, not the data) so the instance re-links hardlinks itself.
3. **When:** after R2 exports (~01:40), switch the instance to **no-GPU mode (¥0.1/h)** and upload there;
   if the scp rate is <0.2 MB/s after 2 min, stop and use the HF-hub fallback (the repo already has
   `scripts/_hf_upload.py` / `_hf_stage.py` and an HF token file) — a 1.2 GB private dataset repo pull is
   usually much faster than scp on this host. Record the measured rate. Do **not** pay ¥13.97/h while
   uploading.
4. **On the instance** (CPU, minutes): `mixes` (hardlink A1/A2/A3), `valpacks`, `chatslice` (reads
   `chat_pack_v13`, writes 1.07 GB), `audit` → must print ALL PASS before the GPU is switched on.
5. **Disk gate:** require ≥25 GB free (after deleting repair's intermediate checkpoints); the new data is
   ≈2.3 GB and 4 checkpoints × 3.1 GB ≈ 12.4 GB.

---

## 4. Variant A — long-context continued pretraining (the Tier-0 executable plan)

### 4.1 Stages, steps, tokens, LR

One run, one cosine, one optimizer state; data stages hot-switch through `retnet_hf/plan.py` (already
used by repair R1/R2), so there is **no restart between stages**. Base model:
`checkpoints/longctx/base_g16k_<candidate>` = the C-end export with the P0 γ calibration applied
(§2.2; if C0 wins, the base is a byte copy of the export).

| stage | steps | tokens | seq | batch/GPU | grad accum | data | LR | purpose |
|---|---:|---:|---:|---:|---:|---|---:|---|
| A1 long | 7,500 | 491.5 M | 16,384 | 2 | 1 | `mixA1` (79 % long / 21 % replay) | 2e-5→ (cosine) | teach 16 k range on genuine long documents |
| A2 mixed | 5,600 | 367.0 M | 16,384 | 2 | 1 | `mixA2` (41 % long / 59 % replay) | (cosine) → 2.2e-6 | consolidate, defend the 2 k distribution |
| A3 chat | 1,500 | 98.3 M | 16,384 | 2 | 1 | `chat16k` (packed, reply mask) | (cosine) → 2e-6 | B0 damage control: chat style at 16 k |
| **total** | **14,600** | **956.8 M** | | | | | peak 2e-5, min 2e-6, warmup 100 | |

LR: peak **2.0e-5**, min **2.0e-6**, warmup **100** (the repair R2 ended at min 1.0e-5, so 2e-5 is a 2×
controlled warm restart with 100-step warmup; the v22 16 k plan used the same 2e-5→2e-6 shape). Optimizer
`adamw_bnb_8bit`, wd 0.1, `--no_decay_1d` ON (γ excluded from weight decay), max_grad_norm 1.0, bf16,
fused CE OFF (`RETNET_FUSED_CE` unset — the fused backward is wrong in this env, `P0_EVIDENCE.md`),
`RETNET_FAST_CHUNKWISE=1`, chunk 128, compile `max-autotune-no-cudagraphs`, `eval_batch_mult=1`,
`eval_steps=save_steps=1,000`, `save_total_limit=4`, seed 1234, DDP on 2 GPUs, `nproc=2`.

### 4.2 γ calibration procedure (P0, before the run; offline edit, no training)

```
# 1. audit the C-end export's γ (cheap; also writes the candidate manifests)
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \
    --audit-only --out logs/longctx/gamma_audit.json
# 2. build the candidates (each writes model.safetensors + config.json + gamma_manifest.json)
python scripts/longctx/calibrate_gamma.py --src ... --dst checkpoints/longctx/base_c1 --candidate C1
python scripts/longctx/calibrate_gamma.py --src ... --dst checkpoints/longctx/base_c2 --candidate C2
python scripts/longctx/calibrate_gamma.py --src ... --dst checkpoints/longctx/base_c3 --candidate C3
# 3. one process, one model load: 2k criterion + Δ_ablate/Δ_marginal + within-doc bypos at 16k for C0..C3
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c2 --tag g1_gamma_c2 \
    --criterion --bypos --needle --seqs 4096,8192,16384
```
Acceptance: only `blocks.*.msr.gamma` differs from the source (assert `torch.equal` on the other 364
keys); `from_pretrained` loads; 365 clean keys; the 2 k criterion cost is within the §2.2 rule; and the
candidate's **16 k long-tail by-position loss improves vs C0** (the calibration must be doing its job
before it is trained; if it does not, use C0).

### 4.3 Exact configs (written in P0; no `retnet_hf` change needed)

`tasks/longctx_run.json`:
```json
{"name":"longctx_run","model_dir":"checkpoints/longctx/base_g16k",
 "output_dir":"checkpoints/longctx/run1","plan":"tasks/plan_longctx.json",
 "nproc":2,"master_port":29520,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":2,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"no_decay_1d":true,"eval_batch_mult":1,"save_total_limit":4,
 "seed":1234,"resume":false,"auto_restart_max":0,"restart_wait_min":3}
```
`tasks/plan_longctx.json`:
```json
{"plan_version":1,"seq_len":16384,"min_free_gb":25,
 "stages":[
  {"name":"A1_longdocs","data_dir":"data_cache/longctx/mixA1","mode":"flat","steps":7500,"gc":false,"min_shards":2},
  {"name":"A2_mixed","data_dir":"data_cache/longctx/mixA2","mode":"flat","steps":5600,"gc":false,"min_shards":10},
  {"name":"A3_chat16k","data_dir":"data_cache/longctx/chat16k","mode":"packed","steps":1500,"gc":false}],
 "lr":{"peak":2e-05,"min":2e-06,"warmup":100},
 "save_steps":1000,"eval_steps":1000,
 "val_dir":"data_cache/longctx/val_16k_flat"}
```
Probe configs (P0 only, §2.6): same fields, `output_dir=checkpoints/longctx/probe_eager|probe_comp`,
`compile=false|true`, a `tasks/plan_longctx_probe.json` with one stage of 20 (eager) / 200 (compiled)
steps, warmup 5, `save_steps=0` (no saves), `eval_steps=10000` (no eval), `val_dir=val_16k_flat`.

### 4.4 Checkpoints, disk and rollback

- Save every 1,000 steps (3.1 GB each, keep 4) + copy the **gate checkpoints** out of the rotation:
  `gates/a1_7500` (after A1), `gates/a2_13100` (after A2), plus the final root. Export
  `checkpoints/longctx/longctx_16k/` (clean copy, `verify_export` 365 keys, no `_orig_mod.`).
- Disk floor: 25 GB free at start; if <15 GB at any eval, delete `probe_*` and older non-gate
  checkpoints; if <10 GB, `run_task.py --ctrl next-checkpoint` and export.
- **Rollback levels:** (i) `longctx_16k` fails only a late gate → export `gates/a2_13100` as the
  long-context deliverable and label it; (ii) A2 gate fails but A1 passed → export `gates/a1_7500`,
  report 8 k/16 k partial; (iii) catastrophic (NaN, divergence, budget stop) → keep the original C-end
  export as the project deliverable, report the failed LC attempt honestly, and the ¥10 reserve is not
  burned. Resuming: a phase restart resumes from the latest checkpoint with `--resume` only if
  `optimizer.pt` exists (`train.py:184` warns otherwise); after a hard host loss, restart fresh from the
  last exported checkpoint (optimizer reset costs ≈0.02–0.03 nat, `PLAN.md` §6.5).

### 4.5 Gates and stop rules (numeric; all evaluators in §8)

**G0 — pre-spend (CPU, free).**
| # | check | pass |
|---|---|---|
| G0.1 | data build | `build_longctx_data.py audit` prints ALL PASS; sizes/widths exactly as §3.3–3.4 |
| G0.2 | base export | `verify_export` 365 keys; `from_pretrained`; 2 k criterion reproducible from G3/G4 record ±0.02 |
| G0.3 | code | `pytest tests -q` 66 passed; `plan_tests --slow` 10/10; new-data unit tests 6/6; `--dry` parses all four configs |
| G0.4 | instance | 2× PRO 6000, ≥25 GB free, ≤¥14.02/h; `data_cache` check (incl. possible v22 packs) |
| G0.5 | γ audit | candidate table printed; manifests verify only-γ-changed |

**G1 — P0 end (≈0.50 h, ≈¥7.0).**
| # | check | pass condition | fail action |
|---|---|---|---|
| G1.1 | 16 k eager rate (20 steps) | ≥1.05 it/s | stop → 8 k fallback |
| G1.2 | 16 k compiled rate (200 steps, ≤15 min compile) | ≥1.25 it/s (≥1.45 preferred); peak ≤88 GiB; no OOM | compiled <1.25 but eager ≥1.25 → run eager; both <1.25 → §6.3 trim; both <1.05 → 8 k fallback |
| G1.3 | γ calibration cost | the chosen candidate ≤ +0.10 nat (or ≤ +0.20 with warmup 300); `Δ_ablate` loss ≤0.02 | move down the C3→C2→C1→C0 ladder per §2.2 |
| G1.4 | baselines recorded | 2 k criterion; `Δ_ablate`/`Δ_marginal`; bypos 4 k/8 k/16 k; needle 4 k/8 k/16 k; 32 k zero-shot; chat-val | refuse to start without them |
| G1.5 | re-plan | §6.3 row applied from the measured rate `R16` | trim steps pre-launch |

**G2 — A1 end (step 7,500, 0.49 B tokens; ≈1.6 h of training, ≈¥22.3).**
- 2 k criterion **≤ G1 + 0.10** (T1 bound; +0.15 absolute stop). If >+0.15 → stop, restore G1 checkpoint,
  re-plan a replay-heavy version (A2 only) or the 8 k fallback.
- 16 k long-tail by-position loss **≤ G1 − 0.10** (progress); no NaN; liveness 100 %.
- calibrated-head median γ ≥ 0.999; `Δ_ablate` ≥ G1 − 0.05.
- checkpoint copied to `gates/a1_7500`.

**G3 — A2 end (step 13,100, 0.86 B tokens; ≈2.8 h of training, ≈¥38.9).**
| metric | T1 (claim) | T2 (acceptable) |
|---|---|---|
| 2 k criterion Δ vs G1 | ≤ +0.05 | ≤ +0.10 |
| 16 k within-doc long-tail loss Δ vs G1 | **≤ −0.30** | ≤ −0.20 |
| 16 k needle digit accuracy Δ vs G1 | **≥ +0.15 and ≥ 0.22 absolute** | ≥ +0.10 and ≥ 0.18 |
| long-context marginal gain (16 k: 512-token arm vs full window, §8.1) | ≥ +0.05 | ≥ +0.03 |
| NaN / liveness / disk | none / 100 % / ≥15 GB | same |

On fail: **do not run A3**; export `gates/a2_13100`; report 8 k/16 k partial with the honest numbers; if
≥¥10 of the phase budget is unspent, optionally run a 2 k chat recovery (B-only, 1,500 steps, ≈¥3.8)
instead of A3.

**G4 — final (step 14,600, 0.96 B; ≈3.2 h training).** G3 metrics at the final checkpoint, plus:
- chat-val (833-window protocol, §8.1) recorded and compared with G1 (expect improvement; **no hard gate**
  in Tier 0 — chat is a separate export);
- 32 k zero-shot: loss finite at seq 32,768 (134 flat windows / 60 within-doc windows), needle digits at
  32 k recorded (no gate; evidence for the Tier-1 decision);
- 2 k criterion reported for **both** exports (base C-end and LC final); `verify_export` 365 keys;
  by-position/needle matrix at 4 k/8 k/16 k/32 k written to `logs/longctx/final_eval.jsonl`.

**Stop rules (checked every eval; exact semantics like `PLAN.md` §8.6).**
```
S1 divergence:  any loss/eval NaN/Inf, or 2k criterion > G1 + 0.50
                -> ctrl next-checkpoint; restore last good; stop.
S2 regression:  two consecutive 1,000-step evals with 2k criterion > G1 + 0.15
                -> ctrl next-checkpoint; restore G2 checkpoint; stop; do not resume.
S3 rate:        steady it/s < 1.05 at any eval (or < 1.00 for 100 steps)
                -> ctrl next-checkpoint; re-plan per §6.3 (trim or 8k fallback).
S4 budget:      phase spend >= 60.0 CNY  (reserve 10.0 untouched)
                -> ctrl next-checkpoint; export; stop; write the honest table.
S5 disk:        free < 15 GB -> prune; < 10 GB -> ctrl next-checkpoint; export; stop.
S6 data:        a stage is not ready > 200 steps, or audit fails -> stop; fix data; no training through it.
S7 gamma:       calibrated-head median < 0.995 at G2 -> keep training but pre-commit to T2;
                < 0.99 at G3 and needle flat -> mark the context attempt failed; export honestly.
S8 liveness:    live ratio < 0.9999 at any eval -> stop; audit.
S9 compile:     first step > 20 min, or compile crash -> kill; run eager (§2.6).
S10 integrity:  plan parse error or total_steps changed without a written G-reason -> stop.
```
Recovery watch: if the step-1,000 2 k criterion is > G1 + 0.15, hot-reload
`tasks/plan_longctx.json` with `lr.peak = 1e-5` (the watcher accepts LR edits; only `total_steps`
increases are guarded, `plan.py:249-269`), and re-check at step 2,000.

### 4.6 Expected outcome (assumption ranges, not promises)

[assumption, method: the only repo slopes are the repair/v21 curves; long-context literature at 0.5 B
scale is absent from the repo, so these are planning ranges to be compared against pre-registered gates.]

- 16 k within-doc long-tail loss: baseline **B16** (measured at G1; expected 4.0–5.5 nat on
  long-doc hold-out because the model never saw >2 k) → **−0.3…−0.8 nat** after 0.86 B tokens.
- needle digit accuracy at 16 k (chance 0.10): **0.10 → 0.20–0.40**; at 8 k **0.20–0.45**.
- 2 k criterion: **+0.02…+0.10 nat** over C-end (T1/T2 bounds above).
- chat-val: C-end ≈4.3–4.7 [assumed, measured at G1] → **3.2–3.9** after 0.18 epoch A3.
- P(G3 T1 16 k gate) ≈ **0.55**; P(at least T2) ≈ **0.80**; P(2 k regression within T2) ≈ **0.85**
  [assumption].
- The 32 k zero-shot probe is expected to be bad (loss high, needle ≈chance) — that is the evidence that
  32 k needs its own rung (Tier 1).

---

## 5. Variant B — post-training (a tail in Tier 0, a full track in Tiers 1–2)

### 5.1 B0 — the Tier-0 tail (already inside variant A as stage A3)

- **Data:** `data_cache/longctx/chat16k` — `chat_pack_v13` train re-sliced to 16,385-wide packed rows
  with the original `wcode` reply mask (536.2 M valid tokens → 32,724 rows; pads dropped; per-row codes
  preserved; loss weight prompt = config's `prompt_loss_weight=0.1`). This is real long-context
  instruction-shaped data: long histories, loss only on replies, no retokenisation, no upload (built on
  the instance from `chat_pack_v13`).
- **Stage:** 1,500 steps (98.3 M tokens = 0.18 epoch) at 16 k, inside the same run and cosine (A3).
- **What it can and cannot do:** 0.098 B is 27 % of what repair's D used (0.328 B); it recovers chat
  style partially, not to ≤2.46. The **R2 chat export remains the product chat model** in Tier 0; the
  A3 tail exists so the LC model is not a pure pretrain artefact and so Tier 1 can continue from it.
- **Gates:** chat-val (833-window protocol) recorded before/after; report `Δchat`. No hard gate; a
  *negative* Δchat > 0.2 would indicate the tail data is wrong (stop and keep the pretrain checkpoint as
  the deliverable, S2-style).

### 5.2 B1 — Tier 1 (+¥5.9–7.0): long-context SFT continuation

- Data: `chat16k` (0.3 B used over Tier 0+1) + a **long-context conversation pack** built from
  `a_grade/longevorolebench.jsonl` (role `profile_text` ≤9 k chars + `input` dialogue ≤1.4 k → reply
  `output`, wcode reply mask; ~318 MB raw, est 80–100 M tokens) and `a_grade/novelist_cot.jsonl`
  (instruction + long CoT output; 174 MB raw); both packed to 16,385 with wcodes.
- Stage: 2,000 steps (131 M tokens) at 16 k, LR 1e-5 → 2e-6, warmup 50, start from the Tier-0 final.
- Gates: chat-val ≤ **2.60** (T1 ≤2.46 — v21's number), 2 k criterion ≤ C-end + 0.10, 16 k bypos/needle
  no regression (loss ≤ +0.02, accuracy ≥ −0.02). Rollback: Tier-0 export.
- Honest label: "long-context SFT on packed/re-cut conversations", not "a long-context assistant".

### 5.3 B2 — Tier 2 (+¥250 envelope): full post-training track

- 0.5 B tokens at 16 k: `chat16k` (0.3 B) + a **synthetic long-context QA set** generated from
  **train-side** long documents (never the hold-out): 100 k items, each = long document prefix (4–16 k
  tokens) + a factual question + answer, with wcode on the answer; plus the B1 conversation pack.
  Generation is CPU-only (~1 h) and deterministic; the hold-out split stays clean.
- Two stages (0.35 B QA/SFT at 8–16 k, 0.15 B chat anneal at 16 k), LR 1e-5 → 2e-6.
- Gates: chat-val ≤ **2.46** (stretch ≤2.30), 2k criterion ≤ C-end + 0.10, long-context needle at
  8 k/16 k not worse than the A-final, generation battery (`eval_chat_hf.py`) read by a human.
- B2 is **not** a substitute for A; it is only funded after A's 16 k gate passes (T1).

### 5.4 B-alone — the executable post-training variant if the Lead prioritises chat over context

If the answer to O1/O2 is "the product must be a conversation model now", variant B can run **without
variant A**. It is fully specified so the choice is executable:

| stage | steps | seq | batch/GPU | data | tokens | LR | wall / ¥ |
|---|---:|---:|---:|---|---:|---:|---:|
| B1a chat re-anneal at 2 k | 5,000 | 2,048 | 16 | `chat_pack_v13` (packed) | 327.7 M | 1.0e-5 → 2e-6, warmup 100 | 0.90 h / ¥12.63 |
| B1b long-context SFT at 16 k | 2,000 | 16,384 | 2 | `chat16k` (re-sliced, reply mask) | 131.1 M | 5e-6 const | 0.43 h / ¥5.94 |
| **total** | **7,000** | | | | **458.8 M** | | **1.33 h / ¥18.6** |

- Base: the **R2 chat export** (`checkpoints/retnet_500m_chat`), not the C-end export.
- Gates: chat-val ≤ **2.46** after B1a (T1), ≤2.60 acceptable; B1b must not worsen chat-val (≤ +0.05) and
  must not move the 2 k criterion (≤ C-end + 0.10); 16 k bypos/needle are **reported as expected-flat**
  (this variant does not claim long context).
- Rollback: R2 chat export (untouched); stop B1b if chat-val degrades >0.05.
- Cost with P0/eval/export (≈¥5.5): **≈¥24.1**, leaving ≈¥46 of the ¥70 — i.e. B-alone buys a slightly
  better chat model and **no progress on the user's 16 k/32 k goal**. Recommended only if the Lead
  re-orders priorities (O1/O2), otherwise it is the A3 tail + Tier-1 B1 (§5.2).

---

## 6. Budget (tiered to the ¥144.50 balance)

### 6.1 Constants and formulas (so any reviewer can re-derive every row)

| constant | value | source |
|---|---|---|
| price | **¥13.97 / GPU-hour** (2× RTX PRO 6000, the whole box) | `AGENTS.md`; user confirmation 2026-10-27 |
| throughput at 2 k | **108,760 tok/s** = 1.66 it/s × 65,536 tokens/step | `RUN_STATE.md` 10:27 [measured] |
| step | 65,536 tokens (2 GPUs × batch × seq; constant for every seq in §2.4) | [derived] |
| pure compute cost | **¥35.68 / 1 B tokens** at 2 k (`13.97 / (108,760×3600/1e9)`) | [derived] |
| overhead factor | **8 %** for eval/save/restart during a run (repair used 10 %; we save/eval every 1,000 and have no P0.5) | [assumption, conservative] |
| 16 k cost | 92,446 tok/s = 0.85× ⇒ **¥41.98 / 1 B pure, ¥45.33 / 1 B incl 8 %**; **¥0.002972/step** | [assumption × measured] |
| 32 k cost | 81,570 tok/s = 0.75× ⇒ **¥47.57 / 1 B pure, ¥51.38 / 1 B incl 8 %**; **¥0.003367/step** (planning; §2.4) | [assumption] |
| balance after repair | ≈ **¥70** for this phase (of ¥144.50; repair ≈¥70) | Lead / `RUN_STATE.md` 20:07 |
| reserve | **¥10.00**, never spent on training | Lead |

### 6.2 Tier 0 — the recommended, self-contained plan (¥70 total, ¥60 spend cap, ¥10 reserve)

| line | steps | tokens | GPU-h | ¥ | notes |
|---|---:|---:|---:|---:|---|
| A1 long-doc stage (16 k) | 7,500 | 491,520,000 | 1.60 | 22.28 | mixA1 79 % long / 21 % replay |
| A2 mixed stage (16 k) | 5,600 | 367,001,600 | 1.19 | 16.64 | mixA2 41 % long / 59 % replay |
| A3 chat tail (16 k) | 1,500 | 98,304,000 | 0.32 | 4.46 | chat16k, reply mask |
| **training subtotal** | **14,600** | **956,825,600** | **3.11** | **43.38** | at 0.85× / 1.41 it/s; 8 % overhead included |
| staging on no-GPU mode | — | — | — | 0.70 | 2 h × ¥0.1/h + ≈¥0.3 switch overhead |
| P0 rate probe (eager + compiled 200 steps) | — | — | 0.30 | 4.19 | compile ≤15 min; includes memory/disk check |
| P0 baseline + γ candidate matrix | — | — | 0.20 | 2.79 | one model load: 2 k criterion ×4 candidates, bypos 4/8/16 k, needle, 32 k probe, chat-val |
| G2 eval (A1 end) | — | — | 0.10 | 1.40 | 2 k + 16 k bypos + needle |
| G3 eval (A2 end) | — | — | 0.12 | 1.68 | + 8 k/32 k bypos |
| G4 final eval (incl. 32 k zero-shot + chat-val) | — | — | 0.15 | 2.10 | full matrix |
| final export + verify + local pull | — | — | 0.06 | 0.84 | 2 exports, 365-key check, scp local |
| restart/compile reserve (2 cold starts) | — | — | 0.15 | 2.10 | in case of host/compile incident |
| **non-training subtotal** | | | **1.08** | **15.80** | |
| **committed total** | | **956,825,600** | **4.19** | **59.18** | 43.38+15.80 |
| phase contingency (to the ¥60 internal cap) | | | | **0.82** | only for one extra eval/export |
| **phase spend cap** | | | | **60.00** | |
| **reserve (untouched)** | | | | **10.00** | |
| **total against balance** | | | | **70.00** | |

Checks: 7,500+5,600+1,500 = 14,600 steps × 65,536 = 956,825,600 tokens ✓;
956,825,600 × 45.33e-9 = **¥43.37** (rows sum to 43.38; 0.01 rounding) ✓; 4.19 GPU-h × 13.97 = ¥58.53
+ ¥0.70 staging = ¥59.23 (vs 59.18; 0.05 rounding) ✓; 59.18+0.82 = 60.00 ✓; +10.00 = **70.00** ✓.
Elapsed: staging 0.5–1.5 h (depends on upload; §3.5) + P0 0.6 h + training 3.1 h + evaluations 0.7 h +
export 0.2 h ≈ **5.1–6.1 h** wall-clock after the GPU is switched on.

### 6.3 Runtime re-plan by the measured 16 k rate `R16` (applied at G1 before any real step)

Training money available if the plan is committed: **¥44.2** (= 60.00 − 15.80). Per-step cost at 16 k is
`0.004191/R16` ¥ (with 8 % overhead). Max affordable steps = `44.2 × R16 / 0.004191`.

| `R16` measured (it/s) | ¥/step | max affordable steps | plan |
|---:|---:|---:|---|
| ≥1.45 | ≤0.00289 | ≥15,290 | keep **14,600** as planned (A1 7,500 / A2 5,600 / A3 1,500); bank the surplus into reserve |
| 1.35–1.45 | 0.00289–0.00310 | 14,250–15,290 | trim A2 to 5,000 (**14,000** steps) |
| 1.25–1.35 | 0.00310–0.00335 | 13,190–14,250 | trim A2 to 4,500 (**13,500** steps) |
| 1.15–1.25 | 0.00335–0.00364 | 12,140–13,190 | A1 7,000 / A2 4,000 / A3 1,500 (**12,500**); T2 target only |
| 1.05–1.15 | 0.00364–0.00399 | 11,080–12,140 | A1 6,500 / A2 3,500 / A3 1,500 (**11,500**); T2 target only |
| <1.05 | — | — | **stop after P0; 8 k fallback** (below) |

8 k fallback (if 16 k is too slow or compile-unstable): seq 8,192, batch 4/GPU, assumed rate **1.49 it/s**
(0.90× measured) ⇒ ¥0.00281/step ⇒ ¥44.2 buys **15,700 steps = 1.03 B tokens**; run the same A1/A2/A3
structure at the 8 k val/data widths (the long-doc shards are length-agnostic), claim 8 k trained and use
the 16 k/32 k probes as zero-shot evidence. This is decided at G1, not later.

If the Lead wants *more* training tokens inside the same cap, the cheapest trims are: one γ candidate
(−¥0.2), the 32 k P0 probe (−¥0.7) and the G2 eval (−¥1.4) → ≈ **+¥2.3 = +0.05 B tokens / +770 steps**;
the non-training items are 26 % of the ¥60 cap and cannot be removed without losing a gate.

### 6.4 Tier 1 — **+¥100 ≈ +7 GPU-hours** (unfunded; what it buys)

| addition | steps/tokens | GPU-h | ¥ |
|---|---|---:|---:|
| 16 k extension run 2 (A4/A5 from the Tier-0 final; same mix structure) | 23,000 steps / 1.507 B | 4.89 | 68.36 |
| 32 k trained pilot (seq 32,768, batch 1/GPU; P0-style rate probe first) | 4,578 steps / 300.0 M | 1.10 | 15.42 |
| B1 long-context SFT (chat16k + longevorolebench pack) | 2,000 steps / 131.1 M | 0.43 | 5.94 |
| full eval matrix: 32 k bypos/needle, chat-val, 2 exports, 2 restarts | — | 0.65 | 9.08 |
| long-doc re-pull (wikisource beyond the 600 MB cap; CPU only) | +0.2–0.4 B tokens of data | — | 1.00 |
| **Tier-1 additions** | | **7.07** | **99.80** |
| unallocated Tier-1 headroom | | | 0.20 |

Tier 1 reaches **≈2.46 B tokens at 16 k** (0.957 Tier-0 + 1.507 run 2), a **0.3 B-token 32 k pilot**, a
chat run and the full evaluation matrix; it is the "16 k done properly + 32 k opened" tier. It is priced
with the same constants; if the 32 k pilot cannot be fitted, its ¥15.4 moves to 16 k (+0.34 B tokens,
≈5,200 steps).

### 6.5 Tier 2 — **+¥250 ≈ +18 GPU-hours** (unfunded; full 16 k + 32 k + B2)

| addition | tokens | GPU-h | ¥ |
|---|---|---:|---:|
| 16 k total → 4.0 B (add 1.54 B) | 1.54 B | 5.00 | 69.81 |
| 32 k total → 2.0 B (add 1.7 B) | 1.70 B | 6.25 | 87.35 |
| B2 long-context SFT (0.5 B; §5.3) | 0.50 B | 1.62 | 22.67 |
| synthetic long-context QA build (CPU) + full eval expansion + 2 extra exports/restarts | — | 1.80 | 25.00 |
| full long-doc acquisition (wikisource/gutenberg re-pull, more books) | +0.5–1 B tokens of data | — | 2.00 |
| **Tier-2 additions** | | **14.67** | **206.83** |
| unallocated Tier-2 headroom | | | 43.17 |

Tier 2 is the "32 k trained + usable long-context chat" envelope; it is **not** assumed and no gate in
Tier 0 depends on it.

**Tier summary against the Lead's request (seq-len reach, tokens, wall-clock, gates):**

| tier | seq-len reach | tokens trained | GPU wall (total) | gates that become possible |
|---|---|---|---|---|
| **0 (funded)** | **16 k trained; 32 k zero-shot probe** | 0.957 B @16 k (540 M long-doc exposures) | **≈4.2 h** (+0.5–1.5 h staging) | 16 k by-position + needle T1/T2, 2 k regression bound, free 4 k/8 k cross-eval, 32 k probe |
| 1 (+¥100) | **16 k trained 2.46 B; 32 k trained pilot 0.3 B** | +1.51 B @16 k, +0.30 B @32 k | ≈11.3 h (+7.1 h) | 32 k by-position/needle on a trained model; chat-val T1 (B1); 16 k T1 re-run with a second LR leg |
| 2 (+¥250) | **16 k 4.0 B; 32 k 2.0 B; B2 SFT 0.5 B** | +1.54 B @16 k, +1.70 B @32 k, +0.5 B SFT | ≈25.9 h (+14.7 h) | 32 k T1/T2 claim; usable long-context chat; full 4 k/8 k/16 k/32 k matrix and per-domain tables |

(All tiers keep the same ¥10 reserve policy per tier; Tier-2 additions are priced at ¥206.8 of the
¥250 envelope, leaving ¥43.2 headroom to re-plan at execution.)

### 6.6 What is cut, the honest reachability statement, and when to stop the machine

**Funded (Tier 0):** 0.957 B tokens of 16 k training (335 M of the long-doc tokens are in genuine
≥16 k-token documents; 540 M long-doc exposures = 0.93 pass), the γ calibration, the full evaluation
matrix at 4 k/8 k/16 k, the 32 k zero-shot probe, a 0.098 B chat tail, and the exports.

**Cut from Tier 0 (explicitly):**
- **32 k training** (needs ≈¥15 for a 0.3 B pilot — Tier 1). Tier 0 delivers only the zero-shot 32 k
  probe and the scaling argument.
- **A dedicated 4 k/8 k rung** (the 16 k run's checkpoints are evaluated at 8 k/4 k for free; a dedicated
  ladder is Tier 1 if the 16 k gate is marginal).
- **Full post-training / B2** (Tier 2; B1 in Tier 1).
- **GLA-S** (deferred; §1.4, O3).
- **Fresh long-doc acquisition** (Tier 1; Tier 0 uses 814 M local raw tokens).
- **A long-context *chat assistant***: the 0.098 B tail is damage control only.

**Honest statement on 16 k / 32 k with the remaining ¥70:**
- **16 k is reachable in Tier 0 if and only if the P0 rate gate passes** (R16 ≥1.25 it/s ⇒ ≥13,500
  steps/0.885 B tokens). The claim will be *"16 k trained and measurably improved"* on the pre-registered
  metrics (by-position long end, needle retrieval), **not** "16 k parity with 2 k" and not a chat product.
- **32 k is not reachable in Tier 0.** The zero-shot 32 k probe is the minimum honest demonstration; the
  training rung costs **≈¥15** for a 0.3 B pilot (Tier 1) and **≈¥87** for a 1.7 B rung (Tier 2).
- If R16 <1.05 it/s or compile is unstable even in eager mode, the **minimal demonstration** is:
  8 k trained (1.0 B tokens) + zero-shot 16 k/32 k by-position and needle tables, plus the measured
  throughput-vs-length curve — a real, publishable "where the wall is" result, for the same ¥.
- If even the long-doc upload fails (network), the **last-resort demonstration** is 16 k window-processing
  training on `pretrain_v2` replay only (~0.6 B tokens, ≈¥25–30): it can show by-position/needle *does
  not* improve (no long documents) — which is itself the evidence that 16 k ability needs long documents.

**Stop the machine — exactly when and why:**
1. **After R2's exports and G4 (~01:40–02:00 on 2026-10-28): stop GPU billing.** If the long-context plan
   is not yet signed or its data is not staged, `shutdown` the instance (data disk persists) — do **not**
   leave it idle at ¥13.97/h for planning/review. Switch to **no-GPU mode (¥0.1/h)** only for the upload
   window (§3.5); even then, switch it off once the data is on the data disk.
2. **Start GPU billing only at P0**, after G0.1–G0.5 pass.
3. **During the run:** S4 (phase spend ≥¥60) or S1/S2/S3/S5 → `python run_task.py --ctrl
   next-checkpoint` (graceful save), export, **shut down**. The ¥10 reserve is never converted into
   training tokens; it exists for a final evaluation/export window if the run is interrupted.
4. **After the final exports:** verify `TRAINING DONE`, `verify_export` 365 keys, copy both exports
   (~4 GB) to the local machine **before** shutdown (the project has already lost a day to a 1.9 GB
   model left on a shutdown instance, `docs/33` §24), then shut down immediately. If the local copy is
   slow, use no-GPU mode (¥0.1/h), never GPU mode.
5. **If the Lead funds Tier 1/2 later**, the same machine/data can be restarted from the Tier-0 export;
   the long-context data build is reusable (it is deterministic and documented in `meta.json`).

---

## 7. Risk register (probability × impact, mitigation, trigger)

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | **γ too short for 16 k** — calibrated heads are still too few/short, the model cannot attend 16 k even after training | 0.35 | high | decay math (§2.1) + C1/C2/C3 measured candidates + post-run γ audit + T1/T2 gates on by-position/needle; if it fails, the honest result is "16 k window processes, long-range does not" | G1.3, G3 |
| R2 | **16 k throughput/compile much worse than 0.85×** (the v22 failure mode) | 0.35 | high | P0 measures eager + compiled with a persistent cache; default-mode and eager fallbacks; runtime re-plan table (§6.3); 8 k fallback | G1.1–G1.2, S3, S9 |
| R3 | **OOM at 16 k** (train batch 2, eval batch 2, or 32 k probe) | 0.20 | medium | measured memory envelope (76–84 GiB < 93.5); `eval_batch_mult=1`; fallbacks batch 1 + accum 2, grad-checkpoint, `--batch 1` offline eval | G1.2, S7/S8 |
| R4 | **long-doc data too small or too narrow** (582.7 M unique; 0.93 pass; 78 % Chinese prose) | 0.30 | medium | 0.93 pass is inside the repeated-data band; replay **37 %** of pretrain tokens (0.14 pass); Tier-1 re-pull; source/dedup audit | G0.1 |
| R5 | **2 k forgetting** — the LC run erodes the repaired general quality | 0.35 | high | A1 21 % / A2 59 % replay; 2 k criterion gate at every 1,000 steps; S2 stop; base export kept | G2, G3, S2 |
| R6 | **chat degradation** — LC pretraining destroys the repair's chat gain | 0.85 (expected) | medium | A3 tail (0.098 B) for damage control; R2 chat export remains the product; B1/B2 in Tier 1/2 | G4 (reported) |
| R7 | **eval protocol invalid** (flat-val by-position mixes documents; needle too easy/hard) | 0.25 | high | primary metric is **within-document** by-position on a 2 % doc-hash hold-out; needle has a null arm and 10-way chance level; P0 records the whole baseline; two independent metrics must agree | G1.4, §8 |
| R8 | **train/eval contamination** (long docs appear in the hold-out or in repair val) | 0.10 | high | document-hash split, sha1 disjointness assert, 64-token shingle overlap check, provenance tags; criterion val untouched | G0.1 |
| R9 | **budget overrun / repair overruns** (less than ¥70 left) | 0.35 | high | pre-planned scaling: Tier-0-mini at 10,000 steps (¥30 training) and 8 k fallback; S4 hard stop at ¥60 | S4, approval |
| R10 | **upload bandwidth too low** (1.2 GB pack) | 0.30 | medium | build locally; upload in the no-GPU window (¥0.1/h); parallel scp / HF-hub fallback; replay-only last resort | §3.5 step 3 |
| R11 | **host-level failure** (instance stop, disk loss, network) | 0.15 | high | save every 1,000; export + local copy early; deterministic data rebuild; keep base export off-instance | S5, §6.6 |
| R12 | **γ calibration transient is larger than +0.10** and recovery stalls | 0.30 | medium | candidates measured at step 0; C0/C1 fallbacks; LR reduction hot-reload; 2 k regression gates | G1.3, G2 |
| R13 | **data-build bug** (wrong tokenizer, eos, width, holdout) | 0.20 | high | unit tests on a 10 M-token dry run; exact width/eos holds; `ALL PASS` gate before spend | G0.1, G0.3 |
| R14 | **over-claiming from eval noise** (270 windows, 60–100 needle items) | 0.25 | medium | pre-registered thresholds and sample sizes; report CIs; needle ≥100 items at the final gate; both metrics | G3, §8 |
| R15 | **price drift / host unavailable at P0** | 0.10 | medium | price check at P0 (≤¥14.02/h); the data build is portable to another instance | G0.4 |
| R16 | **GLA-S consumes the Tier-0 money** | 0.50 | medium | recommendation: defer GLA-S (§1.4, O3); if funded, deduct its actual cost (¥6–9.5) from training steps via §6.3 | Lead decision |

---

## 8. Evaluation protocol

### 8.1 Metric definitions (pre-registered; every gate in §4.5 uses one of these)

**(a) 2 k criterion — the short-context regression metric (unchanged harness).**
`scripts/repair/plan_eval.py` default 5 files, 4,454,400 tokens, seq 2,048, chunk 128, bf16, fast
chunkwise; the weighted loss and per-file losses are the project's primary metric. Reused **as-is**
(`--seq-len` is an existing flag, `plan_eval.py:200`; the two-arm ctx protocol's tail is `seq−256` and its
P=512 arm is `seq−512`, both valid at any length). Baseline = the G1 measurement on the calibrated base;
gates are **deltas vs G1** (§4.5), because the absolute C-end number can move between G3 and execution.

**(b) Within-document by-position loss — the primary long-context metric.**
Source: the 2 % document-hash hold-out (11.9 M tokens in ~750 documents; 6.8 M of them in documents
≥16 k, §3.2–3.3). For a length `S ∈ {4096, 8192, 16384, 32768}`: for each hold-out document with
`L ≥ S+1`, rows = `floor(L/(S+1))`; window `w` is the token slice `[w(S+1), w(S+1)+S+1)` **from inside one
document** (never across documents — this is the difference from the repair's flat-val by-position);
`x = row[:-1]`, `y = row[1:]`; one chunkwise forward; per-token CE; 8 equal position buckets; report per
bucket, **long-tail** = mean CE over the last 25 % of positions, and **slope** = bucket[7] − bucket[0].
A model that uses long context shows a *decreasing* profile with position; the repaired 2 k model is
expected to be flat or rising at 16 k. Eval caps: 60 windows/source/seq at gates, 150 at final
(deterministic). Primary gate: long-tail loss **Δ vs G1** (§4.5 G3).

**(c) Needle-in-haystack — the primary retrieval metric.**
For each `S` and each depth `d ∈ {0.1, 0.5, 0.9}`: take a hold-out document (≥S tokens), insert a synthetic
needle at absolute position `round(d·(S−len(needle)−len(query)−4))`:
- z h: `【重要提示】保险箱密码是 4 8 3 7 1。` · query `\n问题：保险箱密码是多少？\n答案：保险箱密码是`
- en: `IMPORTANT: the safe passcode is 4 8 3 7 1.` · query `\nQuestion: What is the safe passcode?\nAnswer: The safe passcode is`
Each digit `" 0"…" 9"` maps to **one token id** on this tokenizer (measured: 1907, 378, 752, 918, 1130,
1124, 1357, 1459, 1516, 1525 — Appendix A.3), so scoring is exact: teacher-force the 5-digit answer and at
each of the 5 answer positions take `argmax` over the 10 digit ids.
Metrics: **digit accuracy** (mean over 5 positions), **item accuracy** (all 5 correct), **ΔCE** =
CE(answer digits | needle) − CE(answer digits | null arm, needle absent) — a continuous signal that works
even when accuracy is at chance (0.10 digit, 1e-5 item). Languages: 70 % zh (wiki_zh/novels/moegirl
hold-out), 30 % en (wiki_en hold-out). Sample size: 60 items/depth for P0/G2/G3, **100/depth for the
final gate** (95 % CI half-width ≈0.10/0.07). Null-arm accuracy is reported as the control; a model that
"wins" only through digit priors will show equal accuracy with and without the needle.

**(d) Long-context marginal gain (secondary, existing code).**
`plan_eval.py --seq-len 16384 --ctx-ablation` computes, at seq 16 k: `Δ_ablate` (zero-state tail vs full
window) and `Δ_marginal_long` = CE(512-token pass at offset S−512, CE on the last 256) − CE(full-window
tail). This is the direct 16 k analogue of the repair's 2 k `Δ_marginal` (+0.02 at G2): **do the 15.9 k
tokens before the tail help?** Gate: ≥ +0.05 (T1) / ≥ +0.03 (T2) at G3.

**(e) chat-val (secondary; the repair's protocol).**
`logs/repair_v21_planner/_chat_val.py`: unweighted CE over the 833-window `chat_pack_v13` val split
(`val.ids.npy`, 2,047 targets/window, chunkwise, bf16, batch 4, no wcodes). Sanity anchor: `v21_export`
measures **2.4741** here (0.015 above the published 2.4595). Copy to `scripts/longctx/chat_val.py` so the
phase has a stable, versioned command. Reported at G1/G2/G3/G4; hard gate only in variant B (§5).

**(f) 32 k zero-shot window processing.** At seq 32,768, batch 1, inference only: by-position on the
hold-out documents ≥32,769 tokens (156 available; 60 used) and the needle test at 32 k (60 items,
depths 0.5/0.9). Report loss, slope, digit accuracy. No training gate; this is the Tier-0 evidence about
whether a 32 k rung is worth Tier 1.

**(g) Liveness / export.** Per eval: `[gamma]` line (min/p50/max) and live ratio (existing `GammaGuard`);
at the end: `verify_export` = 365 clean keys, no `_orig_mod.`, `from_pretrained` loads, loss finite.

### 8.2 Exact commands (runbook order; all paths on the instance)

```bash
export PATH=/root/miniconda3/bin:$PATH
export RETNET_FAST_CHUNKWISE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
unset RETNET_FUSED_CE RETNET_ALLOW_FUSED_CE

# 0) data (CPU; before the GPU is switched on) -- §3.2
python scripts/longctx/build_longctx_data.py audit          # must print ALL PASS
# 1) P0 rate probe (§2.6)
python run_task.py --config tasks/longctx_probe_eager.json  # 20 steps, --no-compile
python run_task.py --config tasks/longctx_probe_comp.json   # 200 steps, compile
# 2) P0 baseline + gamma candidate matrix (one model load)
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \
    --audit-only --out logs/longctx/gamma_audit.json
for c in C1 C2 C3; do python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \
    --dst checkpoints/longctx/base_c${c#C} --candidate $c; done
python scripts/longctx/longctx_eval.py --model checkpoints/retnet_500m_repair_heldout --tag g1_c0 \
    --criterion --bypos --needle --seqs 4096,8192,16384,32768 --needle-items 60 --batch 2
python scripts/longctx/chat_val.py checkpoints/retnet_500m_repair_heldout g1_c0
# after the candidate decision: cp -r checkpoints/longctx/base_c<winner> checkpoints/longctx/base_g16k
# 3) the run
python run_task.py --config tasks/longctx_run.json          # 14,600 steps (or the §6.3 trim)
# 4) gates (copy the gate checkpoint out of the rotation first)
cp -r checkpoints/longctx/run1/checkpoint-7500  checkpoints/longctx/gates/a1_7500
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/gates/a1_7500 --tag g2 \
    --criterion --bypos --needle --seqs 4096,8192,16384 --needle-items 60 --batch 2
cp -r checkpoints/longctx/run1/checkpoint-13100 checkpoints/longctx/gates/a2_13100
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/gates/a2_13100 --tag g3 \
    --criterion --bypos --needle --ctx-long --seqs 4096,8192,16384,32768 --needle-items 60 --batch 2
# 5) final: eval + export + verify
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/run1 --tag g4 \
    --criterion --bypos --needle --ctx-long --seqs 4096,8192,16384,32768 --needle-items 100 --batch 2
python scripts/longctx/chat_val.py checkpoints/longctx/run1 g4
python - <<'PY'
import json, struct
for d in ("checkpoints/longctx/longctx_16k",):
    with open(d + "/model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    ks = [k for k in h if k != "__metadata__"]
    print(d, len(ks), "orig_mod:", sum(k.startswith("_orig_mod.") for k in ks))
PY
python run_task.py --ctrl next-checkpoint   # only on a stop rule (S1..S9)
```

### 8.3 New evaluator spec: `scripts/longctx/longctx_eval.py`

- Loader: same as `plan_eval._load` (bf16, `mode=chunkwise`, `chunk_size=128`, `RETNET_FAST_CHUNKWISE=1`);
  supports a GLA-typed checkpoint only if `gla_rank=0` (this phase's models are plain; refuse otherwise).
- `--criterion` reuses `scripts.repair.plan_eval` functions (`_windows`, `eval_file`) with `seq=2048`, so
  the 2 k number is produced by the same code path as every repair gate (single source of truth).
- `--bypos` reads `data_cache/longctx/val_docs/index.json` (`{src: [{sha1, start, length}]}`) + the flat
  `.ids.npy`; builds within-doc windows; reuses a local `_ce_from_logits` identical to `plan_eval`'s.
- `--needle` implements §8.1(c); all randomness from `sha1(doc_sha1 + depth + item_index + seed)`.
- `--ctx-long` calls the same two-arm protocol as `plan_eval` at the requested seq (via its functions).
- Output: one JSON line per (tag, model) to `--out`, plus a human table; keys: `bypos[seq]`,
  `needle[seq][depth]`, `delta_marginal_long`, `chat_val`, `seconds`, `nvidia_peak`.
- Tests in `tests/test_longctx_eval.py` (§10).

### 8.4 Gate numbers (single table; §4.5 is the authoritative action table)

| gate | 2 k criterion Δ vs G1 | 16 k long-tail Δ vs G1 | 16 k needle digit acc | `Δ_marginal_long` | other |
|---|---|---|---|---|---|
| G2 (7,500) | ≤ +0.10 (+0.15 stop) | ≤ −0.10 | ≥ G1 + 0.05 | recorded | γ, liveness |
| G3 (13,100) T1 | ≤ +0.05 | **≤ −0.30** | **≥ +0.15 and ≥ 0.22 abs** | **≥ +0.05** | export-ready |
| G3 (13,100) T2 | ≤ +0.10 | ≤ −0.20 | ≥ +0.10 and ≥ 0.18 abs | ≥ +0.03 | export-ready |
| G4 (14,600) | same as G3 | same | same (100 items) | same | 32 k probe; chat-val |

---

## 9. Execution checklist (gate-by-gate; one-page run sheet)

**0. Pre-flight (CPU, free; no GPU billing).**
- [ ] `git rev-parse HEAD` = `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`; repair patches alive
      (`pytest tests -q` = 66 passed **without** `RETNET_FAST_CHUNKWISE`; `plan_tests --slow` 10/10).
- [ ] `scripts/longctx/*.py` + `tasks/longctx_*.json` + `tests/test_longctx_*.py` present; `pytest tests -q`
      = 66 + 12 new = **78 passed**; `python -m py_compile` clean; `run_task.py --dry` for all four configs.
- [ ] Base export present + `verify_export` 365 keys; SHA256 recorded; C-end number from G3/G4 recorded.
- [ ] `build_longctx_data.py audit` → **ALL PASS** (widths, eos counts, holdout disjoint, chat16k codes).
- [ ] Data on the instance (instance-side `chatslice`/`valpacks`/`mixes` included); `df -h` ≥ **25 GB** free.
- [ ] Instance: 2× PRO 6000 96 GB, driver 580.82.09, ≤¥14.02/h; balance verified with the user.

**1. Data staging (no-GPU or CPU window; ≈¥0.7).** `docs`/`mixes`/`valpacks`/`chatslice`/`audit`; upload
1.2 GB if built locally; record upload MB/s; HF-hub fallback if <0.2 MB/s; `min_shards` checks
(`mixA1≥2`, `mixA2≥10`); `stage_ready` printed by `--dry`/first run.

**2. P0 (GPU on; ≈0.5 h, ≈¥7.0).**
- [ ] G0.5 rate: eager ≥1.05 it/s; compiled steady ≥1.25 it/s (≥1.45 preferred); peak ≤88 GiB; cache set.
- [ ] G1.3 γ: C0–C3 measured; C2 accepted iff ≤+0.10 (else C1/C0); manifest only-γ-changed.
- [ ] G1.4 baselines recorded: 2 k criterion, `Δ_ablate`/`Δ_marginal`, bypos 4/8/16 k, needle 4/8/16 k,
      32 k zero-shot, chat-val.
- [ ] G1.5 trim applied from §6.3 (edit `steps` in `tasks/plan_longctx.json` **before** launch; trimming is
      accepted by the plan watcher, `plan.py:249-269`).

**3. Run A1/A2/A3 (14,600 steps; ≈3.1 h, ¥43.4).**
- [ ] `nohup python run_task.py --config tasks/longctx_run.json > logs/longctx/run1.out 2>&1 &`
- [ ] First 5 min: `[preflight] live params`, `seq_len=16384`, `stage A1`, `[plan] 3 段`, compiled shape,
      first `eval_loss` finite; compiled steady rate ≥ the G0.5 value.
- [ ] **G2 at 7,500**: copy checkpoint, eval, apply §4.5 G2. Pass → continue; fail → `ctrl next-checkpoint`,
      rollback per §4.4.
- [ ] **G3 at 13,100**: copy checkpoint, eval, apply §4.5 G3. T1/T2 → run A3; fail → stop, export A2.
- [ ] S1–S10 checked at every 1,000-step eval; `[gamma]` lines recorded; disk checked.

**4. Final (≈0.4 h, ≈¥3).**
- [ ] A3 completes (14,600), `TRAINING DONE`, export `checkpoints/longctx/longctx_16k/`.
- [ ] G4 matrix (§8.1 a–f) with 100 needle items; chat-val before/after.
- [ ] `verify_export` 365 keys; pull exports + `logs/longctx/*` + eval JSONs to local **before shutdown**.
- [ ] Shut the instance down (or no-GPU mode if a transfer is still running); write the result table.

---

## 10. Code deliverables and ownership (prerequisite for execution; none exist yet)

| file | lines (est.) | what | acceptance |
|---|---:|---|---|
| `scripts/longctx/build_longctx_data.py` | ~350 | tokenise/filter/hold-out/shards/mixes/valpacks/chatslice/audit (§3.2) | `audit` ALL PASS on a 10 M-token dry run and on the full build |
| `scripts/longctx/calibrate_gamma.py` | ~120 | C1/C2/C3 offline γ edits + `gamma_manifest.json`; only-γ-changed assert | manifest verifies; base loads; C0 byte-copy path |
| `scripts/longctx/longctx_eval.py` | ~450 | by-position (within-doc), needle (+null arm, ΔCE), ctx-long, 32 k zero-shot, criterion wrapper (§8.3) | reproduces `plan_eval`'s 2 k number within 1e-6 on the same checkpoint; needle determinism test |
| `scripts/longctx/chat_val.py` | ~50 | the repair executor's 833-window chat-val, versioned | `v21_export` → 2.4741 ±0.002 |
| `tasks/plan_longctx.json`, `tasks/longctx_run.json` | — | §4.3 | `run_task.py --dry` prints the exact command |
| `tasks/plan_longctx_probe.json`, `tasks/longctx_probe_{eager,comp}.json` | — | §2.6 probes | `--dry`; 20/200 steps; no saves/evals |
| `tasks/longctx_8k_fallback.json` + plan | — | §6.3 fallback (seq 8,192, batch 4) | `--dry` |
| `tests/test_longctx_data.py` | ~150 | shard width, eos count = docs, hold-out disjoint, chat16k wcode integrity, val pack shape, mix hardlink identity | 6 passed |
| `tests/test_longctx_eval.py` | ~150 | index consistency, window arithmetic, needle position/answer ids/null arm, determinism, CE math vs a toy logits fixture | 6 passed |

**No changes to `retnet_hf/*.py` or `scripts/repair/*.py`.** The repair code base is the pinned, tested
one (`CODE_BASE.md`); this phase only adds `scripts/longctx/`, `tasks/longctx_*`, tests and docs. Ownership:
one author for all new files (the phase's coder), reviewed by the two reviewers' coding pass; the Lead runs
`pytest`/`--dry`/hash check before authorising the GPU.

---

## 11. Rejected alternatives (with the arithmetic that rejects them)

1. **32 k training in Tier 0.** 0.3 B tokens at 32 k = 4,578 steps × ¥0.003367 ≈ **¥15.4** (at the
   conservative 0.75× rate) plus a 32 k eval pass; it would cut the 16 k run from 0.96 B to ≈0.66 B
   tokens (T1 gate becomes unlikely), and 0.3 B tokens at 32 k is only 0.6 tokens/parameter — not a
   training rung. Rejected: **one rung at a time, 16 k first**; 32 k gets the zero-shot probe now and a
   trained pilot in Tier 1.
2. **Post-training only (B as the main track).** 0.25 B chat tokens at 2 k = **¥9.6** and moves
   chat-val maybe 4.5 → 2.8–3.0; it moves the 16 k metric by **zero** (no loss at positions >2,048).
   Rejected as the main track; kept as the A3 tail and as Tier 1/2 (§5).
3. **Global design-formula γ reset.** Measured **+1.60 nat** at step 0 (`PLAN.md` §11.6) — at the repair's
   late slope (0.05 nat/B) that is 32 B tokens ≈ **¥1,230** of recovery. Rejected; only the measured
   top-k calibration is used.
4. **Fund GLA-S now.** ¥5.7–9.5 for a 2 k `Δ_marginal ≥ +0.02` pilot with P(success) ≈0.3
   (`GLA_FINAL_DECISION.md`); the same money is 0.13–0.21 B of 16 k tokens (**14–22 %** of Tier-0
   training). Rejected for Tier 0; re-evaluate after the 16 k result.
5. **Fresh data acquisition as the long-doc source.** Money is not the blocker (CPU tokenisation ≈¥0.1/h),
   but v21 lost days to ten data-pipeline bugs (`docs/31` §6) and the local pool is measured sufficient
   (582.7 M unique trainable long-doc tokens, 0.93 pass at 0.96 B). Rejected for Tier 0; Tier-1 option.
6. **Progressive 4 k → 8 k → 16 k runs.** Each rung costs one cold start (≈¥2.1 compile/load) + one eval
   (≈¥1.4) + an optimizer reset transient (0.02–0.03 nat); two extra rungs ≈ **¥7** and they only help if
   the direct jump is unstable. Instead, the 16 k run's checkpoints are **evaluated at 8 k/4 k for free**,
   and progressive is the declared fallback if G2 fails. Rejected for Tier 0; kept as a fallback.
7. **`pretrain_v2`-only 16 k training (no upload, no long docs).** Its documents are capped at 10,706
   tokens (`--max_chars 8000`), so every 16 k window is multi-document; this can teach "16 k window
   processing" but not long-range dependence. Rejected as the main track; kept as the last-resort
   demonstration (§6.6).
8. **Use the v22 `hf_pack_ctx16k` (60 % code / 25 % chat) as the long-doc pack.** It would push a
   chat-repaired model back into code — the exact v21 failure (`docs/31` §5.1, `docs/33` §2/§8). Rejected;
   ≤20 % replay only if the pack exists on the instance.
9. **RoPE PI/NTK/YaRN-style position scaling.** Not applicable: the model has **no position table**
   (`config.json` has no position fields); position enters via the relative rotation and the decay, and
   the decay is exactly what §2.1–2.2 calibrates. Rejected as irrelevant.
10. **Best-checkpoint headline.** Selection bias 0.02–0.04 nat at ~40 evals (`PLAN.md` §13.9); headline =
    the final pretrain checkpoint, best-of-N reported as secondary with the caveat.
11. **Start from the R2 chat export.** Its own gate allows 2 k held-out ≤ C-end + 0.10 → weaker pretrain
    base and noisier regression baseline. Rejected (recommended C-end); one-line swap if O1 says otherwise.
12. **Hybrid attention / sparse-attention layers for long range.** No kernel, no data, no budget
    (a 0.5 B-parameter retrain at 16 k with new layer types is ≥¥30–40, `PLAN.md` §10), and unproven at
    this scale. Out of scope.

---

## 12. Open questions for the Lead (max 6; each changes one number, not the structure)

1. **O1 — base checkpoint.** Confirm starting from the **C-end held-out export** (`retnet_500m_repair_heldout`)
   rather than the R2 chat export. Recommendation: C-end (better pretrain base; chat tail restores part of
   the chat). Swap cost: one `model_dir` field; all gates stay deltas.
2. **O2 — Tier-0 chat tail.** Keep A3 (1,500 steps at 16 k, 98.3 M tokens, **¥4.5**) or spend those tokens
   on long docs instead (A2 +2,000 steps, 131 M)? Recommendation: keep A3 — an LC model with no chat
   behaviour is a weaker deliverable, and the tail is inside the same run (no restart).
3. **O3 — GLA-S.** Defer it until after the 16 k result (recommended: it is a 2 k pilot and would take
   0.13–0.21 B tokens from the context goal), or fund it first and accept a smaller 16 k run?
4. **O4 — staging window authorisation.** Approve switching the instance to no-GPU mode (¥0.1/h) after
   R2's exports (~01:40) for the 1.2 GB upload + data build, and switching GPU billing back on only at
   P0? Alternative (not recommended): keep the GPU instance up during staging at ¥13.97/h.
5. **O5 — long-doc licences.** The measured pool is 582.7 M trainable tokens with all four sources
   (wikisource CC BY-SA, gutenberg PD, **scholar_novels / moegirlpedia = community corpora with unclear
   licences**). Option A (recommended): use all four and state the provenance in the result table.
   Option B (publishable-clean): Wikimedia + Gutenberg only → pool shrinks to **352 M** (≥4 k docs) /
   **166 M** (≥16 k docs), so the 0.96 B run would need **1.5–2.8 passes** over the long pool — allowed
   (<4 epochs) but weaker. Which is acceptable?
6. **O6 — Tier-1 priority if money arrives.** Rank: (a) finish the 16 k rung to ~2.3 B tokens, (b) a
   0.3 B 32 k pilot, (c) B1 long-context SFT/chat restore. Recommendation: a → b → c (the 32 k pilot is
   cheap and answers the user's second explicit target; the chat restore is a Tier-2 product concern).

---

## Appendix A — measured evidence used by this plan

All local measurements below were taken read-only on 2026-10-27 with
`C:\Tools\Miniconda3\envs\AI\python.exe`; **no GPU was used**, nothing outside `docs/plans/long_context/`
was written. Cited repo measurements are marked by their document.

### A.1 γ distribution of `checkpoints/retnet_500m_v21_export` [measured locally]

Read from `model.safetensors` (20 tensors `blocks.*.msr.gamma`, shape [22]):
`min 0.105665 · p25 0.21362 · p50 0.56596 · p95 0.989637 · max 0.998853`;
heads `γ≥0.5: 241/440`, `≥0.9: 66`, `≥0.98: 33`, `≥0.99: 22`, `≥0.995: 16`, `≥0.999: 0`,
`≥0.9999: 0`. Config confirmed: 504,179,896 params, 20 layers, 22 heads, d_model 1408, ffn/value 2816,
vocab 20,000, chunk 128, chunkwise, tied embedding, `growth_old_dim 768`, `prompt_loss_weight 0.1`.
Repair G1 distribution (`RUN_STATE.md`): min 0.1275 / p25 0.7476 / p50 0.9613 / p95 0.9970 / max 1.0;
9 heads ≥0.999; 118 ≥0.99; 5 <0.5. G2 (`RESULT.md`) and C-end distributions will be measured in P0
(the audit is part of G0/G1).

### A.2 `data_cache/pretrain_v2` inventory [measured: `manifest.json`, file sizes, eos scan]

| source | files | tokens | docs | max doc tokens (measured 50–60 M-token scan) |
|---|---:|---:|---:|---:|
| chinese_fineweb_edu_v2 | 20 | 1,013,826,215 | 842,388 | 10,706 |
| wikipedia_zh | 4 | 202,958,320 | 119,022 | 10,576 |
| poetry_zh | 1 | 30,418,286 | — | 4,510 |
| fineweb_edu | 10 | 504,765,133 | 548,937 | 4,038 |
| cosmopedia | 8 | 403,355,751 | 435,046 | 4,424 |
| open_web_math | 3 | 151,922,835 | 120,048 | 7,509 |
| skypile | 10 | 504,097,083 | 710,028 | 8,667 |
| val (6 files) | 6 | 5,470,698 | — | — |

Document cap: `scripts/prepare_pretrain_v2.py:102` `--max_chars` default **8,000**. Eos id = 2
(`data.py:126-149` requires it); v21/repair mixes measured 0.104–0.112 % eos.
`data_cache/val_pack` = 2,175 × 2,049 int16 + uint8 ones (repair builder, unchanged).
`chat_pack_v13` = 269,561 × 2,049 train (+833 val), 552,330,489 packed tokens; valid non-pad tokens
536,204,454 (reply 358,896,326 / prompt 144,461,792 / plain 32,846,336; `meta.json`).

### A.3 long-doc raw inventory [measured locally: full-file line scan + tokenizer sampling]

Files: `data_cache/literature/wikisource_zh.jsonl` (58,009 docs, 629,137,737 B),
`wikisource_en.jsonl` (51,998, 629,151,537 B), `gutenberg_plain.jsonl` (25, 2,985,094 B),
`a_grade/scholar_novels.jsonl` (113, 527,358,155 B), `moegirlpedia.jsonl` (153,584, 780,458,101 B),
`chinese_novel_cc0.jsonl` (20,000, 8.5 MB). Token estimates use per-source tok/byte measured on
20–40 MB samples; document-length distributions use the same per-document ratio over the whole file.
Tokeniser: `data_cache/pretrain_merged/bpe_tokenizer.json`, SHA256
`ABC0EAFA2DFE8067741FE1F6430F532DCE1D9FB47182633278E9BD4F674F2DBB` — **byte-identical** to
`chat_pack_v13/bpe_tokenizer.json` and `chat_recovery_mix/bpe_tokenizer.json`; vocab 20,000, pad 0,
bos 1, eos 2. Digit tokens: `" 0"→1907, " 1"→378, " 2"→752, " 3"→918, " 4"→1130, " 5"→1124,
" 6"→1357, " 7"→1459, " 8"→1516, " 9"→1525` (single ids — the needle metric is exact).
Tokenizer throughput on this machine (batch 64, CPU): wikisource_zh **3.10 M tok/s**, scholar_novels
**2.20 M tok/s**, moegirlpedia **1.10 M tok/s**; CJK-char fraction 0.802 / 0.841 / 0.653.
Pool arithmetic (§3.1–3.3): raw 814.5 M → docs ≥4 k: 594.6 M → minus 2 % doc-hash hold-out (11.9 M) =
**582.7 M trainable** (L1 ≥16 k: 335.1 M; L2 4–16 k: 247.6 M); hold-out 11.9 M (6.8 M in ≥16 k docs).

### A.4 Evaluation windows per sequence length [derived from the 5 criterion val files]

| seq | windows (5 files) | evaluated tokens |
|---:|---:|---:|
| 2,048 | 2,175 | 4,454,400 |
| 4,096 | 1,088 | 4,456,448 |
| 8,192 | 543 | 4,448,256 |
| 16,384 | 270 | 4,423,680 |
| 32,768 | 134 | 4,390,912 |

Long-doc hold-out windows: 4 k ≈ 2,904 · 8 k ≈ 1,159 · 16 k ≈ 417 · 32 k ≈ 156 (from the measured
length distribution; caps of 60/150 used in eval).

### A.5 Decay arithmetic (the table in §2.2) [derived: `w(Δ)=γ^Δ`, `H=ln0.5/lnγ`]

`γ=0.999` → `w(16384)=7.5e-8`; `γ=0.9999` → `0.194`; `γ=0.99995` → `0.441`; `γ=0.99999` → `0.849`.
`γ=0.9999` → `H=6,931`; `0.99995` → `13,863`; `0.99999` → `69,315`; design `h=12` (`1−2^−17`) → `90,867`.
So 16 k needs `γ ≥ 0.99986`, 32 k needs `γ ≥ 0.99993` just to let 10 % of a 16 k/32 k-old token through.

### A.6 Repo measurements cited in this plan

- Throughput 1.66 it/s = 108,760 tok/s at 2 k / 65,536 tokens/step (`RUN_STATE.md` 10:27; repair steady
  state after killing the stale eval process); v21 1.69 it/s = 110,756 tok/s (`docs/31` §2).
- Memory fit 4.8 GiB + 2.176 MiB/token, measured 76.1 GiB @ 32,768 tokens/GPU and 147.4 GiB @ 65,536
  (`docs/31` §6.5.2); the 16 k attempt measured 81 GiB (`docs/32` §4).
- 272 M model: 512→2,048 tokens dropped per-token throughput 16 % (4,267→3,589 tok/s, `docs/11` §6.2).
- Context baselines: `Δ_ablate +0.2514 / Δ_marginal +0.0228` on `v21_export` (G0.6 in `P0_EVIDENCE.md`);
  G1 `+0.2011`, G2 `+0.2075 / +0.0202` (`RUN_STATE.md`, `RESULT.md`); the Lead's dose–response
  (`LEAD_MEASUREMENTS.md` §3).
- γ1/γ2 edits and their measured step-0 costs +0.0194 / +0.0931 (`RUN_STATE.md`, `P0_EVIDENCE.md`).
- 16 k attempt post-mortem (`docs/32` §4/§4.1, `docs/33` §21–23); "8 K 从未尝试" (`docs/33` §7).
- `v21` catastrophic forgetting and the mix lesson (`docs/31` §5.1, `docs/32` §2, `docs/33` §1–3).
- Chat-val protocol and anchor: `logs/repair_v21_planner/_chat_val.py`, `v21_export = 2.4741`.
- Budget/balance: `RUN_STATE.md` §Budget reality check (2026-10-27 20:07), user-confirmed ¥144.50.

### A.7 What is still unmeasured (and where it is resolved)

| unknown | resolved at | if it breaks |
|---|---|---|
| steady 16 k rate and compile time on this instance | P0 G0.5 | §6.3 re-plan / 8 k fallback / eager |
| peak memory at 16 k train and 32 k inference | P0 G0.5 | batch 1 + accum 2 / grad-checkpoint / drop 32 k probe |
| C-end γ distribution and its calibrated-candidate costs | P0 G1.3 | C1/C0 fallback |
| the 16 k/8 k/4 k by-position and needle **baselines** | P0 G1.4 | gates are deltas, so a wrong baseline invalidates the claim → refuse to start without them |
| chat-val of the C-end model (expect 4.3–4.7) | P0 G1.4 | report only; A3/B0 has no hard gate |
| upload bandwidth to the instance | staging (§3.5) | HF-hub fallback; last-resort replay-only run |
| G3/G4 repair exports availability/quality | before O4/P0 | re-plan with the Lead; do not spend |

---

## Appendix B — new-code specification (the two riskiest pieces, in executable detail)

### B.1 `build_longctx_data.py` — modes, invariants, audit output

```
sources = [
  {name:"zh_ws",   path:"data_cache/literature/wikisource_zh.jsonl", text_field:"text", lang:"zh"},
  {name:"en_ws",   path:"data_cache/literature/wikisource_en.jsonl", text_field:"text", lang:"en"},
  {name:"zh_nov",  path:"data_cache/a_grade/scholar_novels.jsonl",   text_field:"text", lang:"zh"},
  {name:"zh_moe",  path:"data_cache/a_grade/moegirlpedia.jsonl",     text_field:"text", lang:"zh"},
  {name:"en_gut",  path:"data_cache/literature/gutenberg_plain.jsonl", text_field:"text", lang:"en"},
]
encode(text) -> ids = tok.encode(text) + [2]        # eos, no bos
if len(ids) < 4096: skip
if sha1(text) % 100 < 2: -> val_docs/<name>.jsonl; else -> train/<name> stream
exact-text dedup: set of sha1(text)
write int16 shards of ~250 M tokens: data_cache/longctx/longdocs/shard_%05d.npy
val_docs: per-source flat int16 .ids.npy + index.json {src:[{sha1,start,length}]}
audit prints, per pack and mode:
  [docs] zh_ws: 58,009 docs read, 57,100 >=4096 tok, holdout 1,142 docs / 4.44 M tok, train 56,000 docs / 217.8 M tok
  [eos] longdocs/L1: 5,593 docs, eos/dict = 1/61,100 -> 0.00164% PASS (band 0.001-0.03%)
  [widths] val_16k_flat (270,16385) int16, val.wcode (270,16385) uint8 ones PASS
  [chat] 269,561 rows -> 32,724 rows x 16,385; valid tok 536,204,454 -> 536,182,740; codes off-diagonal 0 PASS
  [disjoint] holdout ∩ train = 0; holdout ∩ pretrain_v2 val 64-gram overlap = 0 PASS
  ALL PASS
```
Hard failures (exit ≠0): a document yields <16 ids (tokenizer mismatch), eos per shard ≠ doc count,
width ≠ seq+1, hold-out overlap, chat code integrity broken, any nan/inf, missing source file.
`mixes` mode: `A1 = longdocs + chinese_fineweb_edu_v2_00000 + wikipedia_zh_00000 + fineweb_edu_00000`;
`A2 = longdocs + 6 CFE + 2 wiki + 3 fineweb + 3 cosmopedia + 2 math + poetry_zh`; hardlinks (no copy),
prints shard counts and long-doc share (must be 79.3 % / 40.9 % ±0.5 %).

### B.2 `calibrate_gamma.py` — candidates and manifest

```
C1: per layer, topk=1 by current gamma -> gamma[idx] = max(gamma[idx], 0.99995)
C2: per layer, topk=2 -> max(..., 0.9999)
C3: per layer, topk=2 -> max(..., 0.99995)
--audit-only: print per-layer gamma and the counts >=0.999/0.9999/0.99995/0.99999
write: model.safetensors (bf16/fp32 as source), config.json, gamma_manifest.json
manifest = {src, dst, candidate, seed:7, n_changed, target, per_layer:[{layer, idx, old, new}],
            assert:"only blocks.*.msr.gamma differs", sha_src, sha_dst}
invariant: load both state dicts; for all 365 keys except gamma: torch.equal -> else SystemExit
verify: RetNetForCausalLM.from_pretrained(dst) and one eval loss is finite
```

### B.3 needle algorithm (deterministic; no external data)

```
for src in holdout, for doc in index[src] with length >= S:
    rng = Random(sha1(doc.sha1 + f"{S}-{depth}-{i}"))
    digits = rng.sample(range(10), 5);          # unique digits, no repeats
    needle = f"【重要提示】保险箱密码是 {' '.join(str(d) for d in digits)}。"   # zh
    q = "\n问题：保险箱密码是多少？\n答案：保险箱密码是"
    hay = ids[doc.start : doc.start + S - len(needle_ids) - len(q_ids)]      # within one doc
    pos = round(depth * (len(hay) - 1)); ctx = hay[:pos] + needle_ids + hay[pos:] + q_ids
    # target positions: the last 5 digit tokens in ctx; teacher-forced CE + argmax over 10 digit ids
    null = same ctx with needle_ids removed (and the same target positions)
    record: accuracy_digit, accuracy_item, ce_needle, ce_null, delta_ce = ce_null - ce_needle
usage: --needle-items n = per (seq, depth); languages drawn 70/30 zh/en from the source mix
```

### B.4 `chat_val.py`

Exact copy of `logs/repair_v21_planner/_chat_val.py` (43 lines of logic): load
`data_cache/chat_pack_v13/val.ids.npy` (833 × 2,049) + wcodes (unused for the loss), bf16 chunkwise,
batch 4, unweighted CE on `ids[:, :-1] → ids[:, 1:]`, append JSON to `logs/longctx/chat_val.jsonl`.
Acceptance: `v21_export` → **2.4741 ±0.002**.

### B.5 Test list (the 12 tests that must exist before the GPU is switched on)

`tests/test_longctx_data.py`: shard width ≡ 0 (mod 1) and npy 1-D int16; eos count == document count;
hold-out set disjoint from train shards by sha1; `chat16k` rows 16,385 wide with wcode∈{1,2,3} and no
pad; `val_16k_flat` shape/dtype; mix dirs are hardlinks (same inode) to the declared shards.
`tests/test_longctx_eval.py`: `index.json` offsets/lengths match the npy sizes; within-doc window count
formula; needle insertion position within ±1 of the requested depth; the 10 digit ids equal Appendix A.3;
null arm differs from needle arm; two runs with the same seed are byte-identical and a different seed
changes the digits; `_ce_from_logits` matches `F.cross_entropy` on a fixed logits fixture; the criterion
wrapper equals `plan_eval`'s function output on a fixed 8-window sample.





