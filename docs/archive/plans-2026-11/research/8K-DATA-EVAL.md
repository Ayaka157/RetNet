# 8K-DATA-EVAL — data, curriculum, evaluation and budget for an 8k rescue of v21.3-chat

Status: **research design only** (task-12). Inspected read-only; no GPU/SSH/training executed; this file is
the only write. Base: released **v21.3-chat**, `downloads/posttrain_20261112/chat_main_v211_replay`
(model sha256 `40a919bca43dfad776203af463598c79cd0f340b40c39a592995e518250fc54e`, verified locally;
2,016,755,680 B; 20 layers, 22 heads, d=1408, chunk 128, no position table). Seed = that checkpoint;
all gates are seed-relative.

## 0. Inspected facts that shape the design

| item | measured value | source |
|---|---|---|
| seed 2k criterion | **2.59136** (seed v21.1-chat 2.58981) | `downloads/posttrain_20261112/posttrain/seed_v211_criterion.jsonl`, `chat_replay_gate.json` |
| seed chat behaviour (concise, n=18) | cap **0/18**, unclosed **0/18**, median **63 tok** (none: 70) | `chat_replay_gate.json` |
| seed γ (440 heads) | min 0.09697 · p50 0.91825 · max **0.99870**; heads with w(8192)≥0.1 = **0** (needs γ≥0.99972) | measured from the seed weights |
| 16k reference (v21.2) | 13,000 steps/0.852B: 2k **+0.0639**, 16k long-tail **−0.690**, needle chance; γ calibration ≈0.01 nat; γ relaxed 0.99995→0.99958 | `docs/RESULTS.md` §2 |
| retrieval failures | pilot 1,500 steps: needle 0.1402 vs null 0.1343 (Δ+0.006), item_acc 0; answer-only: needle 1.0 but 2k→4.56/6.65, two-arm −0.15/−0.106 | `docs/RESULTS.md` §3/§6 |
| measured throughput | 2k **1.66 it/s**, 16k **1.55 it/s** at 65,536 tok/step (13,000 steps in 2:20:00) | repair logs; `logs/longctx/run1.out` |
| long-doc pool (token cache) | docs ≥8193: **274.0 M** train tokens, 13,966 docs, 27,765 full rows; ≥4097: **348.7 M**, 26,632 docs, 73,242 rows; 16k L1: 166.4 M/4,572 docs | `data_cache/longctx/tokens/index.json`, `longdocs_l1/meta.json` |
| eval slice (doc-hash holdout) | 8k: **282 within-doc windows / 174 docs** (2.84 M tokens); 4k: 770/329; 16k: 74/54; dev slice 8k: 247/111 | `tokens/index.json`, `longctx_eval.py::build_doc_windows` |
| needle packs | train_8k 800 rows, train_16k 2,000, val_16k 200; **training builder uses the same fixed zh/en needle+query templates as the evaluator** (`build_needle_data.py:37-40` == `longctx_eval.py:67-69`) → template leakage | files |
| replay data | pretrain_v2 2.811 B tokens (2.307 B excl. skypile); chat_pack_v13 536,204,454 valid tokens (269,561 rows); val_pack 2,175×2,049 | manifests/meta |
| eval tool | `longctx_eval.py` has criterion/bypos/needle/two-arm, null arm, paired bootstrap, Holm; fixed templates, no template-set flag | file |

**Consequence of the γ fact:** the seed has *no head with an 8k memory path* (γ_max ⇒ w(8192)=2.3e-5).
A data-only 8k run can reproduce v21.2's level-shift (long-tail loss ↓, no functional context) but cannot
meet a retrieval gate. Therefore the design has a **γ precondition** (C1_8k calibration, then frozen),
and a C0 fallback with a downgraded claim. Architecture alternatives are task-11's scope; this plan's
gates are written seed-relative so they hold for either C0 or C1_8k.

## 1. Design in one page

1. **Three seq phases (2k→4k→8k), three runs** (plan.py has one global `seq_len`): A = 2k re-anchor
   (chat+pretrain replay only), B = 4k mixed, C = 8k mixed (C1 joint + C2 long-heavy anneal). Root
   export between phases, fresh optimizer, warm Inductor cache (same shapes recompiled once in P0).
2. **Sustained replay:** every phase carries 2k chat and pretrain replay; phase C is 25 % pretrain
   replay + 26–28 % chat replay; no stage is retrieval-only (the prior answer-only run destroyed LM).
3. **Retrieval is ≤23 % of any phase**, always blended with LM rows; needle context tokens keep a
   non-zero LM weight (wcode 2 = 0.1), answer tokens weight 1; template-diverse training, held-out
   templates at eval, null arm mandatory.
4. **γ policy:** optional C1_8k (top-1 head/layer → 0.9999, 20 heads, w(8192)=0.44), step-0 2k cost
   ≤+0.02 accepted; then `freeze_gamma` for all runs (prevents the v21.2 relaxation). If cost >+0.02
   → C0: no retrieval claim, LM gates only.
5. **Total 50,600 steps / 3.316 B tokens** in **10.14 GPU-h / ¥169.52** at ¥16.72/h, hard ceiling
   10.167 GPU-h (=¥170). Pilot ≤0.30 GPU-h. Gates at every phase boundary, early-stop rules §7.

## 2. Data

### 2.1 Builds (CPU, local, zero GPU; all deterministic)

| build | command | output | size |
|---|---|---|---|
| 8k long-doc (within-doc) | `build_longctx_data.py docs --seq-len 8192 --from-tokens` | `data_cache/longctx8k/longdocs_l1_8k` (274.0 M real tokens, 27,765 rows, width 8,193) | ids 0.23 GB |
| 4k long-doc | `... docs --seq-len 4096 --from-tokens` | `longdocs_l1_4k` (348.7 M, 73,242 rows) | ids 0.29 GB |
| monitor packs | `... valpacks --seq-len 8192` / `4096 --monitor-rows-per-file 20` | `val_8k_flat` (100 rows), `val_4k_flat` (100 rows) | 2.5 MB |
| chat re-slice | `... chatslice --seq-len 8192` / `4096` | `chat16k_8k` (~65.4 k rows), `chat16k_4k` (~130.9 k rows) | ids 1.07 GB / 1.07 GB |
| **new** retrieval packs | `scripts/posttrain/build_8k_retrieval.py --seq 8192 --rows 40000` / `--seq 4096 --rows 8000` | `data_cache/8k/retrieval8k` / `retrieval4k` | ids 0.66 / 0.07 GB |
| **new** phase mixes | `scripts/posttrain/build_8k_mix.py` | `data_cache/8k/{mixA,mixB,mixC1,mixC2}` (exact row counts below) | ids 1.99 GB total |
| base model | copy + sha256 verify from `downloads/posttrain_20261112/chat_main_v211_replay` | `checkpoints/posttrain/chat_v213/` | 2.02 GB |

**Retrieval rows** (seed 20261112, contexts from **train** docs only, within-document, width 8,193):
- templates **A_train = 12** (6 zh / 6 en; paraphrase families: "保险箱密码是…", "保险柜的密码为…",
  "the safe passcode is…", "the vault combination is…", quoted/parenthetical, digit-spacing variants);
- **B_dev = 4** templates used only for P0 harness smoke; **C_heldout = 3** templates used **only** by
  the evaluator (never in any training pack);
- composition: single-needle 60 %, multi-needle/distractor 25 % (2–3 codes; query asks for one by
  colour/order/object; distractors carry wrong codes), verbatim **span-QA 15 %** (question → 16–64-token
  answer span copied from the document);
- wcode: context 2 (weight 0.1), query 2, needle/answer 1; answer digits are the 5 final single-token
  digits for needle rows; meta.json records template id, depth, language, answer positions.

**Phase mix packs** (row counts exact; row order shuffled with seed 20261112; meta records counts):

| pack | rows | width | long | retrieval | chat | pretrain | purpose |
|---|---:|---:|---:|---:|---:|---:|---|
| A (2k) | 16,000 | 2,049 | 0 | 0 | 9,600 (60 %) | 6,400 (40 %) | re-anchor chat/2k |
| B (4k) | 35,200 | 4,097 | 14,080 (40 %) | 3,520 (10 %) | 8,800 (25 %) | 8,800 (25 %) | 4k transition |
| C1 (8k) | 100,000 | 8,193 | 26,000 (26 %) | 23,000 (23 %) | 26,000 (26 %) | 25,000 (25 %) | joint 8k |
| C2 (8k) | 31,200 | 8,193 | 10,920 (35 %) | 3,120 (10 %) | 8,736 (28 %) | 8,424 (27 %) | long-heavy anneal |

Chat rows are `chatslice` re-cuts of `chat_pack_v13` train (wcode junk = 0 on the pad token only);
pretrain replay rows are flat re-slices of `pretrain_v2` train shards (criterion val untouched).

### 2.2 Curriculum and token arithmetic (R8 = 1.58 plan; pilot sets the real R8, §4)

| phase | seq | batch/GPU | rows/step | steps | tokens | mixture | LR (peak→min) |
|---|---:|---:|---:|---:|---:|---|---|
| A | 2,048 | 16 | 32 | 500 | 32.77 M | 60 % chat / 40 % pretrain | 5e-6 const, warmup 0 |
| B | 4,096 | 8 | 16 | 2,200 | 144.18 M | 40 / 10 / 25 / 25 | 8e-6→5e-6, warmup 50 |
| C1 | 8,192 | 4 | 8 | 44,000 | 2,883.58 M | 26 / 23 / 26 / 25 | 1.2e-5→1.5e-6 cosine over C, warmup 100 |
| C2 | 8,192 | 4 | 8 | 3,900 | 255.59 M | 35 / 10 / 28 / 27 | (cosine tail → 1.5e-6) |
| **total** | | | | **50,600** | **3,316.12 M** | | |

- tokens/step = 2 GPUs × batch × seq = **65,536** in every phase; no token-budget change at longer seq.
- Exposures (R8=1.58): long **896.9 M** (3.94 passes over 227.5 M packed 8k slots; 3.27 over the 274 M
  unique-token pool), retrieval **703.2 M** (85,840 row-presentations, ≈2.1 epochs of the 40 k pool),
  chat **877.0 M** (1.64 passes of 536 M), pretrain replay **839.1 M** (0.36 pass of 2.307 B).
- Optimizer: AdamW-8bit, wd 0.1, `--no_decay_1d`, grad-clip 1.0, bf16, chunkwise fast kernel, chunk
  128, `freeze_gamma` on, eval_batch_mult 1, save/eval every 1,000 steps, `save_total_limit=2`,
  `eval` on the 100-row monitor pack (`val_8k_flat` / `val_4k_flat`).
- Run mechanics: A/B/C as three configs with `model_dir` = previous root export; the root export
  (not a rotated checkpoint) is the carrier; optimizer state resets between phases (documented cost
  ≈0.02–0.03 nat, inside the gate margin). All shapes compile once in P0 and are reused (persistent
  `TORCHINDUCTOR_CACHE_DIR`).

## 3. Budget — hard ceiling and exact arithmetic

Authority: **¥170 at ¥16.72/h** ⇒ ⚠️ 10.17 GPU-h × 16.72 = **¥170.04 > ¥170**, so the true hard ceiling
is **10.167 GPU-h**. The plan uses **10.14 GPU-h / ¥169.52**, leaving ¥0.48 under the cap.

| line | GPU-h | ¥ at 16.72 |
|---|---:|---:|
| P0 pilot (rate probe + baselines + γ cost + smoke \*§6\*) | 0.30 | 5.02 |
| A: 2k re-anchor (500 steps @1.66 + compile/load) | 0.124 | 2.07 |
| G1 gate (2k criterion + chat behaviour + chat-val) | 0.08 | 1.34 |
| B: 4k (2,200 steps @1.60 + compile/load) | 0.442 | 7.39 |
| G2 gate (2k + 4k bypos/needle + chat) | 0.09 | 1.50 |
| C: 8k joint + anneal (47,900 steps @1.58) | 8.421 | 140.79 |
| G3 mid-C gate (step 20,000: 2k + 8k bypos + quick needle) | 0.10 | 1.67 |
| G4 final gate (full matrix §5) | 0.24 | 4.01 |
| checkpoint copies / export / verify | 0.05 | 0.84 |
| model loads / 3 phase starts | 0.09 | 1.50 |
| reserve (overrun/restart) | 0.20 | 3.34 |
| **GPU subtotal** | **10.137** | **169.48** |
| staging in no-GPU mode (upload ≈5 GB, 0.4 h × ¥0.10/h) | — | 0.04 |
| **total** | | **169.52** |

Checks: 10.137 × 16.72 = ¥169.49 (table ¥169.48, rounding); +0.04 staging = **¥169.52 ≤ 170.00**;
hard stop S6 at **9.90 GPU-h** and at ¥168.00; reserve is spent only on a final export/eval, never on
training. Data/build is local CPU (free); only model+packs are uploaded (no tokenisation on the no-GPU
instance — 0.5-core caveat).

**Rate sensitivity** (C steps = floor(8.434 h × 3600 × R8); C2 fixed 3,900 steps; phases A/B fixed):

| R8 (it/s) | C1 steps | total steps | total tokens | GPU-h / ¥ |
|---:|---:|---:|---:|---:|
| 1.45 | 40,100 | 46,700 | 3.061 B | same 10.14 / ¥169.5 |
| 1.50 | 41,600 | 48,200 | 3.159 B | same |
| 1.55 | 43,100 | 49,700 | 3.257 B | same |
| **1.58** | **44,000** | **50,600** | **3.316 B** | same |
| 1.62 | 45,200 | 51,800 | 3.395 B | same |
| 1.66 | 46,500 | 53,100 | 3.480 B | same |

R8 < 1.40 → S4: cut C1 (formula) and keep the run; R8 < 1.25 → stop after B, export the 4k model.
R8 > 1.58 → bank the extra time as reserve or extend C1 (not both; S6 caps the spend).

## 4. Evaluation protocol and gates

### 4.1 Metrics (all on the seed-relative protocol; evaluator = existing code + one flag)

1. **2k retention:** `scripts/repair/plan_eval.py` default 5-file criterion (4,454,400 tokens, seq 2048,
   bf16, fast chunkwise) → weighted + per-file Δ vs seed; plus the existing `--ctx-ablation` two-arm
   `Δ_ablate`/`Δ_marginal` at 2k (C-min style: no context collapse).
2. **8k by-position:** `longctx_eval.py --bypos --seqs 8192 --eval-slice` — within-document windows
   from the eval slice (282 windows / 174 docs at 8k), 8 position buckets, `long-tail` = mean last 25 %
   of positions, `slope = bucket[7]−bucket[0]`; per-document aggregation + document-cluster bootstrap
   (already implemented).
3. **8k two-arm `Δ_marginal_long`:** `longctx_eval.py` `two_arm` at S=8192 — CE(x[S−512:] @ S−512, last
   256) − CE(full window @0, last 256): do the ~7.7 k tokens before the tail help? Seed-relative gain.
4. **8k needle (held-out templates + null arm):** eval slice docs, 120 items/depth × depths
   0.1/0.5/0.9 = **360 items**, 70 % zh / 30 % en, **template set C_heldout (never trained)**; per item
   the identical no-needle **null arm**; metrics: digit accuracy (10-way argmax over the 10 digit ids),
   `item_acc` (all 5 correct), **null_delta = acc_needle − acc_null**; pooled primary endpoint
   (languages equal-weight); paired item-level bootstrap 95 % CI + document-cluster bootstrap; Holm for
   secondary cells (depth × seq, multi-needle/distractor cells). Template set A (training templates) is
   also evaluated and reported as the leakage diagnostic (large A−C gap ⇒ report template overfit).
5. **chat:** `scripts/chat_behaviour_suite.py` 18 prompts × conditions (concise = gate; none reported):
   cap-hit, unclosed think, median reply; chat-val (833 windows, plain CE); 10-item IF diagnostic.
6. **integrity:** liveness 100 %, 365 clean export keys, `verify_export`, γ audit (calibrated heads
   unchanged when frozen; at least one head with w(8192)≥0.1 for the C1_8k claim), 16k by-position
   report-only (74 windows, cheap; evidence for/longer).

### 4.2 Seed baseline (recorded in P0; expected values)

2k criterion **2.5914**; chat concise **0/18 cap, 0/18 unclosed, median 63**; bypos/needle/two-arm at
4k/8k measured in P0 and written to `logs/8k/baseline.json`. A gate is always `post − seed` on the same
windows/items (paired), never an absolute-only comparison.

### 4.3 Gate table (authoritative; all values are Δ vs seed unless stated)

| gate | when | pass (T2) | T1 | fail/action |
|---|---|---|---|---|
| **G0** | before GPU | audit ALL PASS (widths, row counts, wcode categories, template disjointness, eval-doc/train-doc disjoint, needle positions, seed determinism); `pytest tests -q` green; all configs `--dry` | — | fix data; no spend |
| **P0** | pilot ≤0.30 h | R8 ≥ 1.45; peak ≤88 GiB; baselines recorded; C1_8k cost ≤+0.02 (else C0) | — | <1.45 → trim/re-plan; <1.25 → abort; C0 → no retrieval claim |
| **G1** | A end | 2k Δ ≤ **+0.01**; chat gate (cap ≤1/18, unclosed 0, median 20–150); chat-val Δ ≤+0.05 | — | stop, restore seed |
| **G2** | B end | 2k Δ ≤ **+0.02**; 4k long-tail ≤ seed−0.05; chat gate; 4k needle null_delta ≥0 (report) | 2k Δ ≤+0.01, 4k ≤−0.10 | stop after rolling back to A |
| **G3** | C1 step 20,000 | 2k Δ ≤ **+0.03**; 8k long-tail ≤ seed−0.05; 8k needle null_delta ≥+0.01 (else mark retrieval negative) | — | S2/S5 stop rules |
| **G4** | final | 2k Δ ≤ **+0.03** (fail >+0.05); 8k long-tail ≤ **−0.15** (doc-cluster CI one-sided <0); 8k two-arm gain ≥ **+0.02** and absolute >0; needle@8k **acc ≥0.18 ∧ null_delta ≥+0.05 ∧ item_acc ≥0.01**; chat gate; chat-val Δ ≤+0.10; 2k Δ_ablate ≥ seed−0.03; liveness 100 %, 365 keys, γ audit | 2k ≤+0.02; long-tail ≤−0.25; two-arm gain ≥+0.04; needle acc ≥0.25, null_delta ≥+0.10, item_acc ≥0.05; chat-val ≤+0.05 | label T2/T1 honestly; keep seed as serving model |

**Power / sample size:** 2k criterion 4.45 M tokens → SE ≈0.002, so +0.02 is >10σ (well powered).
8k by-position: 282 windows / 174 docs, paired document-cluster bootstrap; expected v21.2-style gain
0.2–0.4 nat ⇒ well powered for −0.15/−0.25. Two-arm: 282 windows, paired; noise 0.01–0.02, so +0.02 is
borderline — require the point estimate **and** a document-cluster 95 % CI excluding zero for the
improvement, otherwise report "suggestive, not passed". Needle: 360 items (pooled) → SE ≈0.02
(0.03 cluster-adjusted); a true +0.05 is ≈2σ ⇒ **power ≈50–70 %**, so item_acc (stricter) and the
mid-run trend are required; honest P(retrieval T2) ≈ **0.3**. Chat: n=18 is directional (one hit = 5.6 %),
supplemented by chat-val and the IF diagnostic; do not claim chat ability, only no-regression.

### 4.4 Exact commands

```bash
# 2k retention + 2k context
python scripts/repair/plan_eval.py --model <dir> --tag <tag> --by-position --ctx-ablation
# 8k gates (seed baseline first, same command/tag order; --baseline enables paired Δ)
python scripts/longctx/longctx_eval.py --model <dir> --tag <tag> --criterion --bypos --needle \
  --needle-items 120 --needle-template-set C --eval-slice --seqs 4096,8192,16384 \
  --baseline <seed_tag> --out logs/8k/eval.jsonl
# chat
python scripts/chat_behaviour_suite.py --model <dir> --out logs/8k/behaviour_<tag>.jsonl \
  --summary logs/8k/behaviour_<tag>.json
python scripts/longctx/chat_val.py --model <dir> --tag <tag>
# integrity / γ
python scripts/check_export_gamma.py --model <dir> --claim-context 8192   # C1_8k claim only
```

## 5. Pilot (P0, ≤0.30 GPU-h, before any training token)

| step | work | GPU-h |
|---|---|---:|
| P0.1 | load seed, 20 **eager** steps at exact 8k config (B=4/GPU), finite loss, peak memory, disk | 0.03 |
| P0.2 | 200-step **compiled** rate probe at 8k (persistent cache); steady = mean last 100; set C steps | 0.06 |
| P0.3 | seed baselines: 2k criterion; 8k bypos; 8k needle train-template + **held-out** template + null arm; 8k two-arm; 16k bypos (report); chat behaviour; chat-val; IF | 0.13 |
| P0.4 | optional γ C1_8k edit + step-0 2k criterion and 8k bypos cost (accept ≤+0.02) | 0.05 |
| P0.5 | write JSONs, checkpoint SHA, export seed probe, dry-run A/B/C | 0.03 |
| | **total** | **0.30** |

Abort: R8<1.45 → recompute C steps (table §3) and still launch; R8<1.25 or OOM not fixable by
batch 2 + grad_accum 2 (same tokens/step, +5–10 % time) → no-go. Also no-go if eval slice <200 windows,
γ step-0 cost >+0.03 with no C0 fallback, or any audit failure.

## 6. Early-stop rules (checked at every eval and gate)

- **S1 divergence:** any NaN/Inf, or monitor loss > first-eval +0.05 for 2 consecutive evals →
  `ctrl next-checkpoint`, export last good, stop.
- **S2 2k regression:** G1 >+0.01, G2 >+0.02, G3 >+0.03, final >+0.03 → stop; rollback to the last
  gate checkpoint with Δ≤+0.02 (G1/A if needed).
- **S3 chat:** cap-hit >1/18, unclosed >0, or median outside 20–150 at G1/G2/G3 → stop; seed chat model
  remains the release.
- **S4 rate:** measured R8<1.40 → cut C steps by the §3 formula and continue; <1.25 → stop after B,
  export 4k model/claim 4k only.
- **S5 retrieval:** G3 null_delta <+0.01 **and** item_acc = 0 → mark retrieval negative, finish the LM
  run (C2 may be shortened to the next save; use `ctrl next-checkpoint`), do not spend reserve.
- **S6 budget:** meter ≥9.90 GPU-h or ≥¥168 → `ctrl next-checkpoint`, export, stop.
- **S7 disk:** free <10 GB → prune rotated checkpoints; <8 GB → stop and export.
- **S8 γ:** `freeze_gamma` verified at each start; any calibrated-γ drift >1e-6 in the final audit →
  abort and report (should be impossible when frozen).
- **S9 data:** stage not ready >200 steps or audit broken → stop; never train through a bad stage.
- **S10 template-leak alarm:** if train-template needle accuracy ≥0.60 while held-out-template accuracy
  ≤0.15 → stop the retrieval claim at G3 (format overfit), keep LM claim.

Rollback levels: final → C2 root; fail C2 → C1 root; fail C1 → B root; fail B/A → seed v21.3-chat.
The seed and all gate checkpoints are copied out of the save rotation; exports are pulled local before
shutdown.

## 7. Failure modes and mitigations

| # | failure | P | mitigation / detection |
|---|---|---:|---|
| F1 | retrieval stays at chance (no gain) | 0.55 | mixed LM/retrieval data; held-out templates; null arm; G3 early decision; honest negative |
| F2 | format/label overfit → LM collapse (prior answer-only run) | 0.25 | retrieval ≤23 % rows; context wcode 0.1 not 0; blended batches; S1/S2/S10; lr ≤1.2e-5 |
| F3 | 2k regression >0.03 | 0.30 | 51 % replay in C; frozen γ; low LR; G1/G2/G3 gates; rollback |
| F4 | chat behaviour degrades | 0.30 | 26–28 % chat replay every phase incl. A; behaviour gate; seed stays serving model |
| F5 | γ insufficient / not calibratable | 0.35 | C1_8k cost gate; C0 fallback with LM-only claim; γ audited at P0/G4 |
| F6 | long-doc repetition hurts (3.9 passes) | 0.30 | replay share; bypos vs seed at G3; stop if gap widens; Tier-1 re-pull later |
| F7 | 8k throughput/compile worse than plan | 0.30 | P0 200-step probe; adaptive step table; batch 2 + accum 2; eager fallback not needed at 8k (pilot) |
| F8 | OOM at 8k | 0.15 | same tokens/GPU as measured 16k (81 GiB); pilot; fallback batch/accum |
| F9 | eval noise / underpowered needle | 0.35 | 360 items + item_acc + paired CIs; no pass on CI crossing; report CI |
| F10 | data/leakage bug | 0.15 | G0 audit: widths, counts, template disjoint, doc-hash disjoint, null determinism |
| F11 | budget overrun | 0.20 | S6 hard stop; reserve ¥0.48 + 0.20 GPU-h; no metered run without `timeout` |

## 8. Deliverables, code changes, staging

CPU-only, before any GPU session:
1. `scripts/posttrain/build_8k_retrieval.py` (~250 lines): template sets A/B/C, single/multi/distractor/
   span-QA rows, wcode, answer positions, meta; determinism tests.
2. `scripts/posttrain/build_8k_mix.py` (~120 lines): exact phase packs from category rows; shuffle seed;
   meta with counts; audit prints category %.
3. `scripts/longctx/longctx_eval.py`: add `--needle-template-set {A,B,C}` (default A for back-compat;
   **all gates use C**), template id in the JSONL, and keep the existing pooled/paired/Holm logic.
4. `tests/test_8k_data.py` + `tests/test_8k_eval.py` (~8 tests): pack widths/counts, template disjointness,
   eval-doc/train-doc disjoint, wcode semantics, needle answer positions, null arm determinism, CE fixture.
5. `tasks/{8k_run_a,8k_run_b,8k_run_c}.json` + `tasks/plan_8k_{a,b,c}.json` (seqs 2048/4096/8192,
   stages A/B/C1+C2, LR §2.2, `freeze_gamma`, monitor val dirs, save/eval 1,000); `run_task.py --dry`
   for all three.
6. Copy the seed model into `checkpoints/posttrain/chat_v213/` and record the SHA256; stage packs
   (~5 GB) in a no-GPU session (0.4 h, ¥0.04). **No `retnet_hf/` change** is required (freeze_gamma,
   plan stages, seq_len, chunkwise all exist and were exercised in the 2026-10/11 runs).

## 9. Assumptions and limits (explicit)

- 8k throughput is **unmeasured** (16k 1.55, 2k 1.66); planning uses 1.58 and the pilot replaces it; all
  budget rows are hour-based, so a slower rate reduces tokens, not spend.
- γ policy is a precondition; if task-11 chooses a different architecture lever (LoRA, partial freeze,
  GLA), the data/curriculum/gates here still apply, but the C1_8k/retrieval claim depends on a head with
  w(8192)≥0.1 (verify with `check_export_gamma.py`).
- Retrieval is expected to remain a **clean negative with P≈0.3 success**; the plan is built so the LM
  claim (by-position + two-arm) and the 2k/chat retention stand on their own, and a negative is reported
  as such (no release gating on chat serving).
- Long-doc passes are ≈3.9 (edge of the repeated-data band); the pretrain/chat replay and the G3 bypos
  check are the guards. 32k/16k training is out of scope (Tier-1), 16k gets a zero-shot report only.
- 10.17 GPU-h is itself ¥0.04 above the ¥170 cap at 16.72/h; the plan therefore uses 10.14 and hard-stops
  at 9.90, so the stated "10.17" must be read as a ceiling, not an allowance.

**Expected decision:** launch only if P0 passes; stop at G3/G4 on the first failed gate; publish either
"8k LM improvement + retention" (T2) or the honest negative with the measured numbers.
