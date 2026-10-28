# REVIEW-A — long-context phase PLAN_v1 (numerical/empirical reviewer)

Reviewer A (`reviewer-a`), 2026-10-27. Scope: `docs/plans/long_context/PLAN_v1.md` (1,379 lines),
`docs/plans/repair_v21/{RUN_STATE,RESULT}.md`, `tasks/plan_repair_r1.json`,
`tasks/plan_repair_r2.json`, `scripts/repair/plan_eval.py`, `retnet_hf/plan.py`. Read-only; no GPU,
no training, no writes outside this file. I re-derived the arithmetic from the stated constants and
re-measured what is locally reproducible (γ distribution, tokenizer digit ids, data file inventory,
code line citations).

**VERDICT: APPROVE-WITH-FINDINGS.** The route (A: 16 k continued pretraining, γ calibration, long-doc
+ replay mix, pre-registered 2 k regression gate) is the correct decision given the evidence, and the
core budget is within ~¥0.1 of correct. Three blocking-class corrections must land in v2 before the
GPU is switched on (B1–B3), plus six major validity gaps (M1–M6). None requires re-planning the
route; all are fixable on paper or with free CPU checks.

## A. Budget audit (recomputed from constants)

Constants verified: ¥13.97/h; 65,536 tokens/step; 1.66 it/s ⇒ 108,790 tok/s (plan uses 108,760 —
rounding only); ¥35.67/B pure at 2 k; 16 k = 0.85× ⇒ ¥41.97/B pure, ¥45.32/B incl 8 %, ¥0.002970/step;
32 k 0.75× ⇒ ¥51.37/B incl. Training rows: A1 7,500×65,536 = 491.52 M, 1.596 GPU-h = ¥22.29; A2 367.0 M,
1.192 h = ¥16.65; A3 98.3 M, 0.319 h = ¥4.46; total 14,600 steps = 956,825,600 tokens, 3.106 GPU-h =
**¥43.40** (plan 43.38, rounding ✓). Non-training rows sum **¥15.79** (plan 15.80 ✓); committed
**¥59.18** ✓; +0.82 +10.00 = **¥70.00** ✓. Tier-1/Tier-2 rows reproduce within ¥0.05 (Tier-1
68.32+15.41+5.94+9.08+1.00 = 99.75 vs 99.80; Tier-2 206.8 ✓). §6.3 rate rows otherwise correct
(44.2×R/0.004191 ✓).

**B1 (blocker) — §6.3 trim rows exceed the ¥44.2 training money at the low edge of their own rate
bucket.** `PLAN_v1.md:806-813`: 13,500 steps at R16=1.25 costs 13,500×0.004191/1.25 = **¥45.26**;
12,500 at 1.15 = **¥45.55**; 11,500 at 1.05 = **¥45.90** — each over ¥44.2 by ¥1.1–1.7, i.e. over the
¥60 cap once the 0.82 contingency is consumed. Only the 1.35–1.45 row (14,000) fits. Fix: use the
bucket-floor affordable counts (13,000 / 12,000 / 11,000) or move the trim decision to the measured
R16 (not the bucket). Also add the projected wall/¥ sensitivity for a 1.60 it/s (not 1.66) steady rate:
training +2.5 % (+¥1.1) already exceeds the 0.82 contingency; state that S4 will fire earlier.

**Minor budget fixes:** `PLAN_v1.md:780` staging row says "2 h × ¥0.1/h + ≈¥0.3 switch" = ¥0.50, but
lists **¥0.70** (and the committed total depends on it); either justify the 0.4 overhead or adjust to
0.50 (total 58.98). `:796` "4.19 GPU-h × 13.97 = ¥58.53 + 0.70 = ¥59.23 vs 59.18" mixes rounded GPU-h
and staging; reconcile to one table. `:781-782` P0 matrix 0.20 h / ¥2.79 under-counts the work it
lists: 4 candidate models × (full 4.45 M-token 2 k criterion + Δ_ablate/Δ_marginal + 16 k bypos
~6.8 M tokens) + needle 3 seqs × 3 depths × 60 + 32 k probe + chat-val ≈60–90 M forward tokens plus
4 model loads ⇒ ≈0.3–0.4 h (¥4–5.5), not 0.20 h. Raise the line or drop the 32 k probe from the
candidate matrix (the 32 k baseline is needed once, at G1.4).

## B. Data measurements (reproducibility, holdout, passes)

Locally reproducible: tokenizer file exists and SHA-256 starts `ABC0EAFA…` (matches
`PLAN_v1.md:1237-1239`); digit token ids `" 0"…" 9"` = **1907, 378, 752, 918, 1130, 1124, 1357, 1459,
1516, 1525** exactly as `:1240-1241`; all six raw JSONL files exist at the stated sizes (bytes within
~0.1 % of `:1232-1235`); `pretrain_v2` train arrays sum to **2,811,347,207** int16 tokens = 2.811 B,
and **excluding skypile 504.10 M ⇒ 2.307 B**, which is the plan's 2.31 B replay pool — the plan should
say "pretrain_v2 excluding skypile" explicitly (`:49-51`, `:366-367`), since A.2 lists 2.81 B including
skypile. The chain **814.5 M raw → 594.6 M (≥4 k) → 11.9 M holdout (2 %) → 582.7 M trainable
(L1 335.1 M / L2 247.6 M)** re-adds exactly (`:383`, `:1244-1245`); A.4's window counts reconcile
(2,175→1,088→543→270→134; 270×16,384 = 4,423,680; 417 16 k holdout windows ≈6.8 M/16,384 ✓), and the
holdout is ~749 ≥4 k documents (the "~750" at `:959` ✓). eos densities recompute to 0.00167 % (L1) and
0.0129 % (L2), inside the stated band (`:480-484`). `chat_pack_v13` valid tokens 536,204,454 verified
from `meta.json` ✓.

**B2 (blocker) — the holdout leak check does not cover the replay corpora, so contamination of the
primary eval is unverified.** `:485-487` and Appendix B.1 `:1319` assert holdout ∩ longdocs = ∅ and
holdout ∩ `pretrain_v2/*_val` = ∅, but the model is trained on `pretrain_v2` **train** shards
(2.31 B tokens) during repair, and wikisource/moegirl content plausibly exists inside Chinese-web/
fineweb crawls (both are web corpora). If so, by-position long-tail loss is measured on documents the
model has already read, inflating the gate; the synthetic passcode protects needle accuracy from
memorisation, but not the loss metric. Required for v2: sample-based 64-gram/minhash overlap between
`val_docs` ids and (a) `pretrain_v2` train shards, (b) skypile shards used by R2, (c) chat packs
(30–60 min CPU, no GPU), report overlap %, and either exclude overlapping holdout docs or quantify the
bias. Add this to G0.1.

**B3 (blocker, data-spec arithmetic) — the `chat16k` numbers contradict each other.**
`:492` says 536,204,454 valid tokens → **32,724 rows, 21,714 tokens dropped**; 32,724×16,384 =
536,150,016 ⇒ 54,438 dropped, not 21,714; and B.1 `:1318` says 536,204,454 → **536,182,740**, which
is not divisible by 16,384 (remainder 16,340). Actual floors: 32,727 rows (drop 5,286) or 32,726 rows
from the 536,182,740 figure. Fix the row count/drop numbers and make the audit test assert
`rows×16,384 == valid − dropped`; the 0.18-epoch A3 arithmetic itself is insensitive (±0.02 %).

**Major data finding — training windows are not guaranteed to be within-document.** `:434-440` writes
shards as *flat* token streams and `_FlatStage` re-slices them at arbitrary offsets (`:278-281`), while
the primary metric is explicitly *within-document* by-position (`:948-957`). L2 documents (4–16 k)
can never fill a 16 k window, and they are 247.6 M of the 582.7 M long pool (42 %); the A1 mix
therefore delivers many cross-document 16 k windows that teach spurious long-range structure. Required:
build A1's long component from L1-only documents (docs ≥16 k; 335.1 M pool, 389.8 M A1-long tokens =
1.16 passes — inside the repeated-data band) or add a document-boundary-aligned packing mode and state
the single-doc window fraction per stage. This directly affects the claimed mechanism, not just
hygiene.

## C. Statistical validity of the gates

**M1 (major) — needle gates are underpowered and the aggregation is undefined.** `:959-972` gives
60 items/depth at P0/G2/G3 with "95 % CI half-width ≈0.10/0.07" for 60/100 items, while the G3 T2 gate
is **Δ ≥ +0.10** (`:640-641`, `:1059`) — the gate equals one CI half-width, so a true +0.10 is a coin
flip at G3. The gate tables also never say which seq/depth/language the accuracy is taken over
(3 seqs × 3 depths × 2 languages = 18 cells; no multiplicity rule). Fix: ≥120–150 items/depth at all
gates (16 k×150×3 = 7.4 M tokens ≈1–2 min of eval), pre-register **one** primary endpoint (e.g.,
16 k pooled over depths, languages equal weight), report 95 % CI of the paired difference, and apply
Holm to the secondary cells. Keep the null arm (good idea) and report both digit and item accuracy.

**M2 (major) — candidate selection uses the evaluation holdout, then the gates use the same data.**
The C1–C3 selection rule (`:231-243`) picks the candidate whose 16 k long-tail by-position "should
improve vs C0" — measured on the 2 % holdout — and G3/G4 then test that same holdout. This conditions
the gate on the eval set (optimistic bias), and the same applies to using the 2 k criterion for
candidate choice (`:231`, `:181`). Fix: split the holdout by document hash into a **dev slice**
(~40 %, candidate choice + warmup decisions) and an **eval slice** (gates, touched once at G3/G4), and
select primarily on step-0 2 k cost (C3>C2>C1>C0).

**M3 (major) — the 2 k regression bound is defined twice, differently.** Exec summary says the 2 k
criterion "may rise ≤ +0.05 (T1) / ≤ +0.10 (T2) **over the C-end value**" (`:52-54`); G2/G3 gates say
"Δ **vs G1**" (`:629`, `:638`), and §8.1a explicitly makes G1 the baseline (`:946`). Since the
calibration itself costs +0.0?–0.20 nat at step 0 (`:226-238`), "vs G1" can hide up to the calibration
cost; the published claim would be ambiguous. Fix: pre-register **both** — total vs C-end ≤ +0.10
(T2)/+0.05 (T1), and incremental vs G1 ≤ +0.05/+0.02 with the decomposition shown at G1.

**M4 (major) — the stop rules and the recovery watch reference a metric that is not measured in-run.**
S2 and the recovery watch (`:658-676`) are keyed on "2 k criterion > G1+0.15", but the in-run eval is
`val_16k_flat` at 16 k (`:269`, `:580-587`); the 2 k criterion is only run offline at gates (P0/G2/G3).
As written S2 cannot fire during the run. Fix: either evaluate the 2 k criterion offline every 2,000
steps (≈4.45 M tokens ×7 evals ≈10–15 min within the 8 % overhead — check whether it fits) or define
an in-run proxy on `val_16k_flat` and reserve the 2 k criterion for gates, with explicit stop logic.

**M5 (major) — no control arm isolates the γ-calibration mechanism.** The claim is 16 k ability via
calibrating 1–2 heads/layer to 0.9999–0.99995 (`:34-39`, `:222-255`), but every trained run uses the
calibrated base; nothing separates "calibration enabled 16 k" from "extra 16 k tokens helped anyway".
A trained C0 control is unaffordable, but a **zero-GPU diagnostic** is not: at G4, load the final
export, revert only the calibrated heads' γ to their C-end values (existing `calibrate_gamma.py`
machinery, no training) and re-run 16 k bypos + 60 needle items. The Δ between the two models at the
same weights is the calibration contribution; report it in the T1/T2 table. Also quantify the capacity
ceiling: 20–40 of 440 heads = 9–18 % of value width, and C1 may change few heads if the C-end already
has ≈0.999999 heads (G1 max γ = 1.0, `RUN_STATE.md:46-47`) — the P0 audit must print `n_changed` per
candidate and the plan should make C1 (not C2/C3) the expected winner.

**M6 (major) — the expected probabilities are unsupported and likely optimistic.** `:688` gives
P(G3 T1)=0.55 / P(T2)=0.80; the only prior is the plan's own R1=0.35 risk and the γ1/γ2 step-0 costs
(+0.0194 for 4 heads→0.98; +0.0931 for 6 heads→0.99, `RUN_STATE.md`) — extrapolating to 20–40 heads at
0.9999–0.99995 is not derived and could exceed the +0.10 acceptance (then C0 wins and the mechanism is
absent). Also a softmax-free linear retriever has weaker needle SNR: a 16 k-old token weighs 0.19–0.44
against ~11 k effective recent tokens, so retrieval must be learned. Recommend: state P(T1 16 k needle)
≈0.35–0.45, make T2 the pre-registered success criterion (T1 stretch), and add the M5 diagnostic so
the result decomposes into "window processed" / "long memory used" / "calibration effect".

**Minor statistical points.** (i) By-position windows within one document are correlated: report a
document-cluster bootstrap CI (or aggregate per document first), not a plain window mean over 60
windows/source. (ii) `:956-957` caps 60 windows/source/seq, but some holdout sources (gutenberg, 25
books / 0.9 M raw tokens) cannot supply any 16 k windows; print per-source available n and reweight or
pool. (iii) 2 k criterion gating is well-powered (full 4.45 M tokens, paired; SE ≈0.002–0.005), so
+0.05 is ~10σ — no change needed. (iv) `:974-978` defines `Δ_marginal_long` as CE(512-token pass) −
CE(**full-window tail**), but the reused `plan_eval` implementation's long arm is `x[256:]` (S−256
tokens, `plan_eval.py:136-150`), i.e. full window minus its first 256 tokens, not the full window;
and the +0.05/+0.03 thresholds were calibrated at 2 k against a different arm pair. Pre-register the
16 k arm pair explicitly and record its P0 baseline before using it as a gate.

## D. 16 k mechanism and Appendix A evidence

- The decay arithmetic is correct: w(16384|γ=0.9999) = 0.194, γ=0.99995 → 0.441, half-lives
  6,931/13,863, design h=12 → 90,867; γ ≥ 0.99986 for w≥0.1 at 16 k, 0.99993 at 32 k (`:190-191`,
  `:1260-1264`) — I re-derived every value.
- Appendix A.1 is **exactly reproducible locally**: min 0.105665, p25 0.21362, p50 0.56596,
  p95 0.989637, max 0.998853; counts ≥0.5: 241, ≥0.9: 66, ≥0.98: 33, ≥0.99: 22, ≥0.995: 16,
  ≥0.999: 0, ≥0.9999: 0 — matches `:1203-1205` and §2.2's v21 column.
- **E1 (major evidence) — the "at G2 only 9/440 heads ≥0.999" claim is misattributed.** The 9-head
  distribution is the **G1** measurement (`RUN_STATE.md:44-47`, 13:07–13:30); neither `RESULT.md` nor
  `RUN_STATE.md` records a G2 γ distribution. The C-end distribution is measured at P0 (§4.2), so the
  plan should say "G1: 9/440; C-end audited at P0" and the candidate table (`:202-213`) should mark
  the "repair G1 heads" column accordingly. Same for "chat pre-chat C-end expected 4.3–4.7 [assumption,
  measured at G1]" (`:85`): no G1 chat-val is recorded in RUN_STATE; cite the actual source or mark
  unmeasured.
- P0_EVIDENCE quotes check out: baseline Δ_ablate +0.2514 / Δ_marginal +0.0228
  (`P0_EVIDENCE.md:15`) is what `:1273` cites; the 868-slab cascade (`RUN_STATE`) is consistent with
  the plan's evidence chain.
- Two minor data-evidence notes: A.2's per-source token numbers are reproducible from array sizes
  minus val (differences <1.5 k tokens after adjustment) but the **manifest.json does not contain the
  per-source token/doc counts** (it stores `runs`/`next_skip_docs`); cite the exact scan command/artifact
  so the reviewer/lead can reproduce them. The raw-file byte sizes in A.3 differ from the current files
  by 0.05–0.15 MB (e.g. wikisource_zh 629,195,746 vs cited 629,137,737) — refresh the numbers.

## E. Other numeric/undefined assumptions

1. `:34` says "At G2 only 9/440" (E1 above); `:200-220` table's "repair G1 heads" is G1 by source.
2. `:796` and `:780` staging/own-row rounding (see minor budget fixes).
3. `:1186-1187` "the 0.96 B run would need 1.5–2.8 passes" over the restricted 352 M pool: 540.1/352 =
   1.53 ✓, but 2.8 is not derived — either say 1.5 (≥4 k pool) or show the L1-only 3.25-pass variant.
4. `:1221-1222` A.2 skypile count: bytes/2 gives 504.10 M ✓; the table's 504,097,083 is within 0.01 %.
5. `:269` "in-run eval 40 batches × 2 = 80 rows = 1.31 M tokens" — 80×16,384 = 1,310,720 ✓, but the
   dataset has 270 rows and eval batch is 2/GPU ⇒ 135 steps on 2 GPUs, not "40 batches" from repair's
   2 k config; state the 16 k batch/step count to avoid an operational surprise (it is only 2.5 min
   of eval anyway).
6. `:613` "2 k criterion reproducible from G3/G4 record ±0.02": G3/G4 numbers are pending; make the
   check conditional on the repair record existing at P0 time.
7. `:1057-1060` gate tables omit the sequence(s) and depth aggregation for needle (M1).
8. `:281` `_FlatStage` re-slice claim verified in `data.py:158-235`; the doc-boundary consequence is
   the major finding above.
9. The plan says "no changes to `retnet_hf/*.py`" — verified relevant hooks (`plan.seq_len` at
   `train.py:665`, `--no_decay_1d` at `train.py:594`, eval batch, reschedule guard at `plan.py:249-269`,
   row-width assert at `data.py:24`, any-multiple seq at `retention_fast.py:104`, `--seq-len` flag at
   `plan_eval.py:200`); citations are accurate except the minor note in 8/above.

## Required changes for v2 (acceptance for this reviewer)

1. **B1**: fix §6.3 trim rows to the affordable counts at each bucket floor; add rate sensitivity
   (1.60 vs 1.66 it/s) and the resulting S4 trigger point.
2. **B2**: add the replay-corpus contamination check (64-gram/minhash `val_docs` vs `pretrain_v2`
   train + skypile + chat packs) to G0.1 and report overlap; exclude or quantify.
3. **B3**: make `chat16k` row/drop arithmetic self-consistent and assert it in the test.
4. **M1**: raise needle items to ≥120/depth at all gates; pre-register the primary needle endpoint,
   paired 95 % CI, and multiplicity handling.
5. **M2**: split the holdout into dev/eval slices; candidate selection on dev + step-0 2 k cost only.
6. **M3**: define the 2 k regression bound both vs C-end (total) and vs G1 (incremental).
7. **M4**: make S2/recovery watch executable (offline 2 k every 2,000 steps or a defined in-run proxy).
8. **M5**: add the zero-GPU γ-revert diagnostic at G4; require `n_changed` per candidate at P0; make
   C1 the expected winner.
9. **M6**: restate P(T1)/P(T2) with the γ-prior derivation; make T2 the registered success criterion.
10. **Data**: A1's long component = L1-only (or document-aligned packing) with the single-doc window
    fraction reported per stage; refresh A.2/A.3 numbers/citations; clarify 2.31 B = pretrain_v2 minus
    skypile; fix staging 0.70 vs 0.50 and the P0-matrix 0.20 h/¥2.79 row.
