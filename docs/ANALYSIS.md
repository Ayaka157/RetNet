# ANALYSIS — why the 504M chat and long-context ability fell short of the goals

**Date:** 2026-10-29 · **Scope:** the 504M RetNet line (`v21.0 → v21.1 → v21.1-chat → v21.2`), using all
training logs that exist locally (current and archived), the four exported checkpoints, and a set of new
local behavioural and long-context measurements on the RTX 3070.
**Working evidence reports** (gitignored, raw recomputes): `logs/analysis/chat-evidence.md`,
`logs/analysis/longctx-evidence.md`, `logs/analysis/train-curves.md`. Their contradictions with the current
docs are consolidated in §8 here.

---

## 0. Answer in one page

Both rounds **met their registered gates on the metric that was gated, and failed the ability those gates
were supposed to stand for.** The gap is not a remaining tuning bug; the logs show that the objective,
data and (for 16k) the RetNet decay mechanism produced exactly what was optimised.

1. **Chat — the gate is met, the ability is not.** The repair-round gate was chat-val ≤ 2.46 on
   `chat_pack_v13`; the chat export scored **2.2573** (pass). But that number is plain teacher-forced CE on
   windows of the same pack — it cannot see stopping, length, CoT leakage or correctness. A new local
   behavioural benchmark shows the served model, with the product's default (no system prompt), **hits the
   200-token cap on 17 of 18 prompts, leaves 15 of 18 `<think>` blocks unclosed, and finishes on a turn
   boundary on 0 of 18**. The SFT data explains it: 48.4 % of rows are re-sliced continuation windows
   (no prompt→answer structure), 71.3 % of reply tokens are long-form, 23.7 % are inside `<think>` blocks,
   and the stage was only 0.328 B tokens (0.59 epoch, 6.2 % of the repair round). The data prior is
   steerable — with a "concise answer" system prompt the *same* model drops to **3–6/18 cap-hits and
   1–2/18 unclosed-think across two runs** — but correctness stays low (2/10 graded items; 0/4 arithmetic).
   The historical chat model `v15b_ep3` has better chat-val (1.9459) and, with the concise prompt, better
   style control (1/18 cap-hits vs 3–6/18); on the frozen bench's default condition the current model
   scores higher (0.165 vs 0.092, paired p = 0.003) mainly by leaking less — **neither is a usable
   assistant, and the repair round beat v21, not the project's best chat state.**

2. **Long context — the 16k run optimised away the memory it installed.** C1 gave 20 heads a 16k memory
   path (`γ = 0.99995`, weight at 16k ≥ 0.44, step-0 cost only +0.0243 nat). After 13,000 steps the
   exported `longctx_16k` has **γ_max = 0.99957979 (half-life 1,649 tokens), zero heads with half-life
   ≥ 2,048, and max weight at 16k = 0.00102**; all 19 calibrated heads were pulled down by the plain-LM
   gradient (`no_decay_1d` excluded γ from weight decay). The headline −0.69 nat "16k long-tail" gain is a
   **uniform level shift at every position bucket and equally at 4k/8k** — domain adaptation to
   Wikisource/Gutenberg prose, not long-range conditioning. Effective context measured by the two-arm test
   is unchanged (+0.0418 → +0.0407), and needle retrieval at 16k is **0.0978 against a 0.1024 null arm and
   a 0.10 chance floor (item_acc 0/360)**. The local benchmark maps the actual retrieval range: digit
   accuracy 0.95 at ≤128-token distance, 0.34/0.27 at 2k/4k, chance at 8k/16k — and **identical for the
   C-end and 16k models at every length**. The 1,500-step retrieval pilot then showed the clean
   separation: natural LM loss kept improving while retrieval stayed at chance (0.1402 vs 0.1343 null,
   item_acc 0). Loss ≠ retrieval.

3. **The base model constrains both.** v21 pretraining peaked at criterion **2.8471 @ step 17.5k** and then
   regressed to **3.5023** (+0.655 nat) by step 159,857; the export also carried **207,618,048 declared-zero
   parameters (41.18 %)**. The repair round (5.31 B tokens, 81k steps) un-forgot the model and made
   **504,179,896/504,179,896 parameters live (100 %)**, but it cannot add the knowledge the base lacked
   (v21's 10.48 B-token mix was **58.6 % code**). Arithmetic/factual ability stays at the 0.5B floor.

**What this means.** The goals were written as loss thresholds because those were measurable; the
abilities the user asked about require different objectives (termination/brevity for chat; retrieval for
16k), different data (prompt→answer and long-range supervision), and a larger budget. More of the same
training will not close either gap — §6 lists what would, with logged cost estimates.

---

## 1. Goal vs measurement — what was actually gated

| Goal (user-facing) | Registered proxy / gate | Measured | Verdict |
| --- | --- | --- | --- |
| Dead 67 % of parameters must train; quality restored | 100 % live params; 5-file held-out criterion T1 ≤ 2.85 | **504,179,896/504,179,896 non-zero (100 %)**; **2.4885** (−1.014 nat vs 3.5027) | **met** |
| Chat must work | G4: chat-val T1 ≤ 2.46 (stretch ≤ 2.30); post-chat held-out ≤ C-end + 0.10 | chat-val **2.2573** (pass both); post-chat held-out **2.5898 = +0.1013** | gate pass; **+0.0013 over the trade bound** → export labelled a variant, headline kept as C-end |
| 16k usable context | T2: 2k criterion ≤ +0.10; 16k within-doc long-tail ≤ −0.20; **needle@16k Δ ≥ +0.10 and absolute ≥ 0.18** | 2k **2.5524 (+0.064)** pass; 16k long-tail **2.5942 (−0.690)** pass; needle **0.0978** (null 0.1024, chance 0.10) | **T2 not met** (needle); LM metric met |
| 32k context | not trained; zero-shot probe only | 16k-trained model at 32k: long-tail **3.0214**, slope **+0.231** | **not delivered** (expected; Tier 1 was unfunded) |

Two structural observations follow from the table and are developed below:

- **The chat gate measures in-domain distribution fit, not chat behaviour.** A model can lower this number
  by becoming a better imitator of the SFT pack — including its long-form and CoT habits — while becoming
  a worse default assistant.
- **The long-context gate mixed one honest ability metric (needle) with one domain metric (within-doc
  long-tail).** The domain metric passed, the ability metric failed, and the report kept both — correct
  reporting, but only the needle result answers "can the model use 16k?".

**Local benchmark used in this analysis.** RTX 3070 8 GB, bf16, `γ` pinned fp32 exactly as the official
evaluator; 180 held-out needle items per length (60/depth × 3 depths, eval slice), official hold-out
document by-position windows, and a ≈340-generation chat suite (18 bilingual prompts × 3 system conditions ×
4 models + 10 graded items + 4 multi-turn scenarios + 384/512-token cap tests, plus a graded re-run under
each system condition). The long-context numbers
reproduce the published eval exactly where comparable: C-end 4k needle 0.2667 vs 0.2678 published, 8k 0.1089
vs 0.1161, by-position 16k 3.2841 vs 3.2841, two-arm 16k +0.0413 vs +0.0418; `longctx_16k` by-position
2.5942 vs 2.5942. This makes the new cells (1k/2k/512 needle, distance bins, chat behaviour) trustworthy.

---

## 2. The model all of this runs on — training history from the raw logs

Every ability limit below sits on top of one lineage. Numbers are from the parsed logs
(`v15b` epochs, `v21_ddp.out` 155,573 lines / 6,367 loss records, `curves/full_history.csv`, trainer states);
gate numbers for the repair round are doc-only because `run1.out`/`run2.out` were never pulled (§7).

| Stage | Steps / tokens | What the logs show | Consequence |
| --- | --- | --- | --- |
| `v15b` chat-corpus pretraining (ep1–ep3) | 3 × 16,848–67,390 steps ≈ 1.66 B tokens | eval loss 2.6358 → 2.1036 → 1.9865 → **1.9459**; third epoch buys only −0.0406 nat; each fresh-cosine restart costs +0.13…+0.22 | the chat corpus saturates after ~2 epochs; ep3 is the best chat state the project ever measured |
| `v21` new-corpus pretraining | 159,857 steps × 65,536 = **10.48 B tokens** (12.13 B seen incl. attempt 1) | criterion **2.8471 @17.5k** → **3.5023 @159,857 (+0.655 nat)**; mix **58.6 % code**, 22.0 % pretrain, 8.8 % SFT; trainer epoch 4.41; in-run chat-val peaked at 4.576 @126k and recovered to 2.445 only in the final SFT stage | the v21.0 "baseline" was a late, code-shifted, self-forgotten checkpoint; 41.18 % of its parameters were declared zero |
| repair R1+R2 | 81,000 steps × 65,536 = **5.31 B tokens** | P0.5 A/B: revived −0.5278 nat vs control −0.4927 in 2,000 steps; gates 3.5027 → **2.7270** (14k) → **2.5209** (54k) → **2.4885** (76k); liveness **100 %**; chat stage 5,000 steps (0.328 B) | un-forgetting + liveness fix; the base is now healthy but still a 0.5B model with a code-heavy ancestry and no new knowledge |
| long-context Tier 0 (`v21.2`) | 13,000 steps × 65,536 = **0.852 B tokens** | 2k **2.5524** (+0.064); 16k within-doc long-tail **2.5942** (−0.690); needle **0.0978**; γ collapses (§4) | one domain-adaptation round; no functional context extension |
| retrieval pilot | 1,500 steps = **0.098 B tokens** | official needle 0.1402 vs null 0.1343; item_acc 0; natural loss improved | 1.8 % of the lifetime token budget cannot install retrieval |

Lifetime token accounting (derived from the logs): **18.39 B seen tokens / ≈5.5 × 10¹⁹ FLOPs**, of which
v21.0 = 12.13 B, repair = 5.31 B, long-context = 0.85 B, pilot = 0.10 B. That is ~24 tokens/parameter for
the lineage — Chinchilla-scale in token count, but far from enough for the abilities asked of it, and the
mix was dominated by code. The two most important curve facts are:

1. **v21 was better in the middle than at the end.** The final export (3.5023) is worse than its own
   17,500-step checkpoint (2.8471) on all five criterion files — the "3.50 baseline" the repair round
   fixed is partly a self-inflicted regression, not a capacity limit.
2. **The repair round recovered loss, not capability.** Two 2,000-step arms recovered ≈0.49–0.53 nat,
   showing how much of the deficit was defect/un-forgetting; the remaining chat/16k shortfalls are
   data/objective/capacity limits (§3.6, §4.8).

![criterion trajectory](../figures/fig-analysis-criterion.png)

---

## 3. Chat: the gate was met on a metric that cannot see the failure

### 3.1 The metric, its provenance, and why 2.2573 is not "good chat"

`chat-val` is **plain, unweighted teacher-forced CE over 833 validation windows of `chat_pack_v13`**
(`scripts/longctx/chat_val.py`); it includes prompt tokens at full weight, pad positions, and 45.7 %
mid-conversation continuation windows. It rewards fitting the pack's distribution — replies, prompts,
roleplay prose and `<think>` blocks alike. It assigns no cost to not stopping, to thinking out loud, to
long-windedness, or to answering the wrong thing.

Its threshold was inherited from a *different* number: the plan's T1 = 2.46 came from v21's in-run
**2.4595**, a **wcode-weighted, in-domain trainer eval whose validation corpus was also a training stage**
(the current trainer code comments flag this configuration as untrustworthy). On the plain-CE
implementation that the repair round actually used, v21_export measures **2.4741** — the protocol gap is
≈ +0.029 nat. So 2.2573 is a clean-ish number compared against an optimistic bar. More importantly, the
bar is low: the historical 3-epoch chat model `v15b_ep3` scored **1.9459 weighted ≈ 1.975 plain**
(**≈ 0.28 nat better than the product model**), and the new benchmark (§3.4) shows it is also behaviourally
better. The repair round **beat v21, not the project's best chat state.**

The G4 rule was followed honestly — post-chat held-out 2.5898 = C-end + 0.1013 exceeded the +0.10 bound by
0.0013, so the headline stayed the C-end export and the chat model was shipped as a labelled variant. That
is a correct process decision; it does not make the chat model good.

### 3.2 What the chat SFT data actually teaches

`chat_pack_v13` is 269,561 rows × 2,049 tokens = **552.3 M slots**, 64.98 % reply / 26.15 % prompt /
5.95 % plain / 2.92 % pad. Its composition (measured from the arrays, not from the build logs):

| Component | Share of real tokens | What it teaches |
| --- | --- | --- |
| v9 base re-sliced (50.2 % of real tokens) | roleplay **24.4 %**, instruct 9.7 %, casual 6.1 %, plain 6.1 %, novel 3.8 % | character voice, kaomoji/roleplay style, casual chat; **48.4 % of all rows (130,555) are arbitrary 2,049-token cuts with no BOS at position 0 — continuation, not prompt→answer** |
| R1 distilled CoT (`r1_110k_sft`) | **27.6 %** | long `<think>`-style reasoning; 14.6 % of its docs exceed 2,048 tokens and are truncated mid-CoT with a synthetic EOS |
| `i_wonder_why` Chinese wiki QA | **22.2 %** | factual QA, but also long answers |
| `better_ruozhiba` | 0.02 % | negligible |

Measured consequences of that mix:

- **Reply-token mass is long-form, not short-answer.** Per reply turn: median 22 tokens, mean 128, p90 382,
  p95 499, p99 1,676; token-weighted median **458**. For the fresh, prompt-aligned rows (R1/wiki/ruozhiba):
  median 402, mean **587**, p90 1,447, token-weighted median 842. Those fresh rows contribute **71.3 % of
  all reply tokens**. The old doc sentence "training reply median ≈ 570" is wrong as a median — 587 is the
  *mean* of fresh turns.
- **CoT is a large minority of the supervision.** 29.9 % of rows contain `<think>`; **23.7 % of all reply
  tokens (84.9 M) are inside think blocks**; 14.0 % of think-containing rows never close. The model is
  explicitly trained to produce open-ended reasoning text.
- **Non-termination is in-distribution.** In addition to the unclosed think rows, long R1 documents are cut
  at the window and given a synthetic EOS; "stop mid-CoT" is something the pack demonstrates.
- **Only 44.7 % of rows were ever visited**: 5,000 steps × 65,536 = 327.68 M tokens = **0.593 epoch**.
  Reply tokens were 88.4 % of the loss-weight mass (~212.9 M reply / 85.7 M prompt at weight 0.1 / 19.5 M
  plain), including ≈ 50.4 M think-token supervision.

### 3.3 The chat stage was small, late and unmonitored

- 5,000 steps = **0.328 B tokens = 6.17 % of the repair round's 5.31 B**, at the cosine tail of R2
  (lr 1.207e-5 → 1.0e-5). The historical chat model got **1.66 B chat tokens (3 epochs, lr 1.1e-4)** —
  ≈ 9 × more LR-weighted exposure than the repair chat stage, ≈ 28 × for the full 3-epoch line.
- No in-run chat validation existed: the repair run's eval callback evaluates the pretrain `val_pack`, so
  chat was measured **once, post hoc**, at G4. There is no chat-val curve and no checkpoint selection for
  chat quality.
- The general-data repair (R1/R2 anneal) was necessary for the criterion but moved the model away from the
  chat-heavy v15b state; the 0.328 B chat stage could not move it back.

### 3.4 Behavioural benchmark — what the served model actually does

**Setup.** 18 bilingual prompts (greeting, factual, arithmetic, explanation, code, translation, creative,
logic, unknown, persona), three system conditions (`none` = product default, `concise` = the UI's
"简洁：直接回答" preset, `teacher` = the "老师" preset), four models (`v21.1-chat` = product,
`v21.2` = long-context export, C-end = pre-chat repair export, `v15b_ep3` = historical best chat-val),
200 new tokens, serve defaults (T = 0.7, top-p 0.9, top-k 40, rep 1.1, no-repeat-4). Plus 10 graded items,
4 multi-turn scenarios, and cap tests at 384/512 tokens (the UI default/hard cap). ≈400 generations in
total. Files: `logs/analysis/chat_bench*_results.jsonl`, `chat_bench_ext.jsonl`.

**Default behaviour (no system prompt, cap 200):**

| Model | chat-val (plain ≈) | cap-hit 200 | `<think>` emitted | unclosed `<think>` | stops on turn boundary | median tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v21.1-chat (product)** | 2.257 | **17/18 (94 %)** | 15/18 (83 %) | **15/18 (83 %)** | **0/18** | **200** |
| v15b_ep3 (historical) | ≈1.975 | 13/18 (72 %) | 12/18 (67 %) | 12/18 (67 %) | 0/18 | 200 |
| longctx_16k (v21.2) | 2.619 | 11/18 (61 %) | 1/18 | 1/18 | 1/18 | 200 |
| C-end (no chat SFT) | 3.106 | 9/18 (50 %) | 0/18 | 0/18 | 1/18 | 200 |

The product model's default is the worst of the four: it almost never stops, and when it emits `<think>`
it almost never closes it. With the "concise" preset the **same weights** change completely:
cap-hits 6/18, unclosed think 2/18, median **62 tokens** (run 1); a second run of the same suite with the
same settings gave 3/18 cap-hits, 1/18 unclosed, median **36 tokens** (run 2) — treat **3–6/18 / 1–2/18**
as the range. The teacher preset gives 6/18 cap-hits, 0/18 think, median 59 tokens. So the failure is
**not a fixed capability of the weights** — it is the interaction of the data prior (long CoT / roleplay),
the *absence* of a default instruction, and the cap.

![chat behaviour with and without a system prompt](../figures/fig-analysis-chat-bench.png)

**Even with a good prompt, correctness is poor.** 10 graded items (capitals, arithmetic, translation, week
days, self-intro), graded only on the answer after a closed `<think>` block (strict) with a language-aware
matcher; truncation reported to keep the failure mode visible. Two independent runs with T = 0.7 differ on a
few items, so the reference range is given where it is wider than one point:

| Condition | v21.1-chat | v15b_ep3 |
| --- | --- | --- |
| no system | 2/10 correct, 9/10 cap-hit | 2–5/10 across runs, 8/10 cap-hit |
| concise prompt | **4/10 correct**, 1/10 cap-hit | 2/10 correct, 0/10 cap-hit |
| teacher prompt | 3/10 correct, 2/10 cap-hit | **5/10 correct**, 0/10 cap-hit |
| arithmetic only (4 items) | **0/4 in every condition** | 0/4, except 1/4 with the teacher prompt |
| multi-turn recall (name / number / language / persona) | 2/2 / 2/2 / 0/1 / 0/1 | 2/2 / 0/2 / 0/1 / 0/1 |

The correct items are factual/translation ones whose answer appears after the think block; arithmetic is the
consistent floor (the failure examples below are representative, not cherry-picked: every arithmetic answer
in the logged set is wrong).

Representative failures (product model):

- default: `中国的首都是哪里？请直接回答。` → a 200-token `<think>` that discusses "北京、上海、广州" but is
  cut before an answer; 128 ÷ 4 → 9; 17 × 23 → "…540?…"; translation requested into Chinese returns English.
- concise: still 2/18 open `<think>`; 128 ÷ 4 → **9**; `Romeo and Lucius are married…`; "catgirl" persona
  ignored.
- teacher: capital correct ("中国的首都是北京。") but 17 × 23 → 210; code prompt hits the cap without code.

**Raising the cap does not fix it.** At 384 and 512 tokens (UI default/hard limit) the product model still
hit the cap on **7/8** prompts, and ep3 on **6/8**; only a long summarisation prompt terminated. Extra
tokens buy more thinking, not an answer. This is the mechanism behind the legacy bench result
(72.94 % truncation / 59.61 % think leakage for ep3; the leak occurs only among truncated items, and a
1,024-token cap run drops truncation to ~14 %). The serving caps are below **54.9 % / 30.2 %** of fresh
training turns (token-weighted median reply 458, fresh 842), so the default is guaranteed to cut the
learned distribution.

**Bench v3 paired subset (new, first score for the current model).** 204 of the 1,020 frozen items
(stride 5, item-defined caps 16–160, one seed) run on the same harness as the legacy ep3 number, both
models on the identical items:

| metric | v21.1-chat | v15b_ep3 |
| --- | ---: | ---: |
| weighted total (95 % CI) | **0.1645** (0.090–0.218) | **0.0923** (0.013–0.139) |
| cap-hit rate | 70.1 % | 77.5 % |
| `<think>` leakage | 38.2 % | 63.7 % |
| score on untruncated items | 0.262 (n=61) | 0.152 (n=46) |
| mean generated length | 106.6 tok | 107.3 tok |
| paired McNemar (same 204 items) | — | chat better: 26 wins vs 8, **p = 0.003** |

Category scores (chat / ep3): roleplay 0.35/0.30, robustness 0.40/0.10, continuation 0.33/0.00,
bilingual 0.22/0.00, multi-turn 0.17/0.17, instruction-following 0.06/0.00, QA 0.13/0.00,
cloze 0.08/0.04, **long-context 0.00/0.00 (9–10 of 10 items truncated)**, **code 0.00/0.00,
math 0.00/0.00**. This is a subset and not comparable to the legacy full-1,020 number, but it shows the
same disease on both models: item caps cut the learned reply distribution, thinking leaks, and the
long-context/math/code floors are zero. The current chat model wins the default bench mainly by leaking
less; with an explicit concise prompt (§3.4) the older model actually controls style better. Neither is a
usable assistant.

**Chat-val does not predict default behaviour:** the model with the best chat-val (ep3, 1.975) has 72 %
default cap-hits; the product (2.257) has 94 %; the worst chat-val model (C-end, 3.106) has 50 % and zero
think leakage. Under the concise prompt the ordering also does not follow chat-val (ep3 1/18 cap-hits,
C-end 3/18, v21.2 5/18, product 3–6/18). The metric is orthogonal to the user-visible failure.

### 3.5 Why the repaired model is worse at chat than the old one

- **Chat-domain exposure:** ep3 had 3 epochs (1.66 B tokens) of chat-corpus training and chat-val 1.9459;
  the repaired model had 0.33 B tokens at 9–28 × lower LR-weighted exposure after a 5.31 B general-data
  repair. The repair fixed the criterion but moved the model *away* from the chat-heavy v15b state.
- **Instruction following tracks chat training:** under the concise prompt ep3 truncates 1/18 vs the
  product's 3–6/18; graded correctness ranges 2–6/10 vs 2–4/10 across runs. The repair+small-SFT did not
  recover v15b's chat conditioning.
- **The base is knowledge-poor:** v21's mix was 58.6 % code; the export had 41.18 % dead parameters; the
  repair replayed general data but cannot add knowledge. Arithmetic/code/facts sit at the 0.5B floor
  (legacy bench: math/code/structured ≈ 0; local: 0/4 arithmetic).
- **Practical fallback:** the historical `v15b_ep3` export still exists locally (archived under
  `archive/20261028_reorg/checkpoints_legacy/`) and wins on chat-val (1.9459 ≈ 0.28 nat better) and, with
  the concise prompt, on style control (1/18 cap-hits vs 6/18) and some factual items — but it leaks more
  under default conditions (bench subset 0.092 vs 0.165, leak 63.7 % vs 38.2 %) and has an older
  pretraining lineage. A/B it with a fixed concise system prompt before switching the product model; it is
  a candidate for chat UX, not a fix for knowledge.

### 3.6 Ranked causes (chat)

| Rank | Cause | Evidence | Class |
| --- | --- | --- | --- |
| 1 | **No default instruction + data prior**: with no system prompt the pack's long CoT/roleplay prior wins; the UI default was empty | 94 % cap-hit, 83 % unclosed think, 0 turn-stops at default; same model 3–6/18 / 1–2/18 with the concise preset | **proven**, fixable |
| 2 | **Data composition**: 48.4 % continuation windows, 71.3 % of reply tokens long-form, 23.7 % think tokens, 14 % unclosed think, 14.6 % truncated R1 docs | composition + per-turn length tables; leak only among truncated items | **proven**, fixable by data surgery |
| 3 | **Chat stage too small/unmonitored**: 0.328 B = 6.2 % of repair, 0.59 epoch, no in-run chat eval | stage config + logs; ep3 comparison (0.33 B vs 1.66 B) | **proven**, budget-limited |
| 4 | **Gate construct**: plain in-domain CE; T1 from a contaminated weighted number; no behavioural gate | §3.1; ep3 chat-val 1.9459 with 72.9 % legacy truncation | **proven**, methodology |
| 5 | **Serving caps and defaults**: 384 default / 512 hard vs learned reply lengths; no default system prompt | cap tests (7/8 still capped); 54.9 %/30.2 % of fresh turns exceed | **proven**, free/cheap fix |
| 6 | **Capacity/knowledge**: arithmetic 0/4, facts/code weak; 0.5B, 20k vocab, code-heavy ancestry | graded results; legacy bench math/code ≈ 0 | **proven floor**, not fixable by this SFT |
| 7 | **Context**: trained 2k, effective context small (§4.4); multi-turn drift | Δ_marginal ≈ 0.01–0.02; multi-turn language/persona 0/2 | **suggested**, needs eval |

### 3.7 What more chat SFT would and would not fix

- **Would:** lower chat-val (diminishing), improve style fit and some prompt/format fidelity; the
  extrapolation from the observed trade is +5k steps → roughly +0.05…+0.10 more held-out criterion
  (breaching the +0.10 bound by 1.5–2 ×), +20k steps → ≈ +0.40 (criterion ≈ 2.89), while ep3 proves a lower
  chat-val does not fix default behaviour by itself.
- **Would not:** fix continuation-window pollution, the long-form/CoT length prior, unclosed thinking,
  truncation under UI caps, arithmetic/factual correctness, or the eval construct.
- **What actually fixes chat UX, in order of cost-effectiveness:** (1) ship the concise preset as the
  default system prompt (free; measured 94 % → 17–33 % cap-hit on the same model); (2) add a behavioural gate
  to CI (free); (3) rebuild the SFT set — prompt-aligned rows only, cap/filter long replies, strip or budget
  `<think>`, add explicit termination and concise targets, then SFT/DPO ≈ 5–10k steps (≈ ¥40–80);
  (4) treat knowledge/arithmetic as a scale limit, not an SFT problem.

---

## 4. Long context: the 16k run removed the memory it installed

### 4.1 What RetNet gives and what 16k requires

RetNet has no attention over the whole context and no positional embedding: the only route to a token Δ
positions back is the per-head decay `γ^Δ`. A head with `γ = 0.99995` puts weight **0.44** on a token 16k
back; `γ = 0.99986` gives 0.10; `γ = 0.99958` gives **0.001**, i.e. no memory. Half-life is
`ln(0.5)/ln(γ)`; the requirement for a 16k path is therefore `γ ≥ 0.99986` on enough heads, and — crucially —
keeping it there during training.

Measured from the four exported `model.safetensors` (`blocks.*.msr.gamma`, all 440 heads; verified
independently for this report):

| Export | max γ | max half-life | heads H ≥ 2,048 | heads with w(16k) ≥ 0.1 | max w(16k) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v21.0 (before repair) | 0.998853 | 604 | **0** | **0** | 1.4e-9 |
| v21.1 C-end (repair headline) | 0.99999869 | 528,594 | **2** | 2 | **0.979** |
| v21.1-chat (product) | 0.99998707 | 53,590 | 3 | 3 | 0.809 |
| **v21.2 longctx_16k** | **0.99957979** | **1,649** | **0** | **0** | **0.00102** |

The repair round itself created two genuinely long-memory heads in the C-end model (a side effect of
re-opening the frozen γ). The long-context round **destroyed them**: its export has no path to 16k at all.

![decay half-life distribution](../figures/fig-analysis-gamma.png)

### 4.2 The run: install the memory, then optimise it away

The plan's P0 calibrated the top-1 head of every layer to `γ = 0.99995` (`max(before, target)`; 19 values
changed + 1 head already longer from the repair, so 20 heads had w(16k) ≥ 0.44), at a measured criterion
cost of only **+0.0243 nat** (`g1_gamma_selection.json`: base 2.4885 → C1 2.5128; C3 2.5345). It then ran
13,000 steps of plain next-token LM at 16k on within-document Wikimedia/Gutenberg text.

The final export shows what the gradient did:

- γ_max fell from the installed 0.99995 to **0.99957979** (half-life 1,649 tokens);
- **all 19 calibrated heads were pulled down** (mean Δγ = −0.00754); e.g. layer 13/head 15
  0.99995 → 0.98179 (half-life ≈ 38), layer 14/head 13 → 0.97843 (≈ 32); the best survivor is
  layer 0/head 15 at 0.99943 (half-life 1,224);
- no head has half-life ≥ 2,048; max w(16k) = 0.00102.

γ was **not** weight-decayed (`no_decay_1d: true` in the plan), so this is the plain-LM gradient, not
regularisation. The explanation is mundane: within-document language modelling is mostly locally
predictable, so attending to tokens thousands of positions back contributes noise to the loss; the cheapest
way to reduce loss is a shorter memory. Nothing in the objective rewards a far token, and there is no
retrieval supervision. The run also raised some heads that were already moderately long (e.g. layer 0/head 13
0.99876 → 0.99958) — the optimiser's preferred horizon is ≈ 1.2–1.6 k tokens at this data/objective, not 16k.

### 4.3 Why the 16k LM gate passed anyway: a level shift, not context use

The 16k within-document "long-tail" loss (mean CE of the last 25 % positions of 16k windows) fell
**3.2841 → 2.5942 (−0.690 nat)** and the 4k/8k numbers fell equally (−0.618 / −0.633). Decomposing the 16k
window into its 8 position buckets shows the gain is **the same at every position**:

| position bucket (16k window) | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C-end | 3.2975 | 3.2758 | 3.2862 | 3.2909 | 3.2908 | 3.2844 | 3.3016 | 3.2666 |
| v21.2 | 2.5791 | 2.5609 | 2.6026 | 2.5947 | 2.5984 | 2.5791 | 2.6064 | 2.5821 |
| Δ | −0.718 | −0.715 | −0.684 | −0.696 | −0.692 | −0.705 | −0.695 | −0.684 |

Per-bucket Δ = −0.72…−0.68 (mean −0.699, sd 0.012), largest in the **first** bucket, and the position slope
stays flat (−0.031 → +0.003). The two-arm effective-context metric
`Δ_marginal_long = CE(last-512 arm) − CE(full-context arm)` is unchanged: **+0.0418 (C-end) → +0.0407
(v21.2)** at 16k, and flat at 4k/8k (pre-calibration C1 even made it negative at 16k). The γ-revert control
— the same final weights with the calibrated decays restored — changes the 16k long-tail by only
**+0.0094 nat** and the needle by −0.0048. Conclusion: the −0.69 is **domain adaptation** to
Wikisource/Gutenberg prose plus 0.85 B extra tokens, not an ability to condition on far context. The metric
was named "long-tail" but in this run it measured domain fit.

![by-position level shift](../figures/fig-analysis-bypos.png)

### 4.4 Retrieval: what the model can actually do at distance

Local needle-in-haystack, eval-slice holdout documents, 60 items/depth (0.1/0.5/0.9), 10-way digits,
mandatory null arm. Digit accuracy (pooled over depths) by sequence length:

| seq length | 512 | 1k | 2k | 4k | 8k | 16k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C-end (v21.1) | **0.803** | 0.474 | 0.342 | 0.267 | 0.109 | 0.108 |
| longctx_16k (v21.2) | **0.824** | 0.478 | 0.333 | 0.257 | 0.116 | 0.101 |
| null arm | — | 0.09–0.10 | 0.09 | 0.10 | 0.10 | 0.10 |

The two models are identical within noise at every length: the 16k training added **no** retrieval. Binning
by the true needle→answer distance is sharper:

| distance (tokens) | 0–128 | 128–256 | 256–512 | 512–1k | 1k–2k | 2k–4k | 4k–8k | 8k–16k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C-end digit | **0.947** | 0.827 | 0.587 | 0.207 | 0.106 | 0.107 | 0.092 | 0.103 |
| v21.2 digit | **0.930** | 0.780 | 0.563 | 0.217 | 0.109 | 0.103 | 0.100 | 0.098 |
| item_acc (all 5 digits, C-end) | 0.767 | 0.383 | 0.083 | 0 | 0 | 0 | 0 | 0 |

The model can **copy** a 5-digit number from the last ~100–400 tokens almost perfectly, decays to chance by
≈ 1k, and has **no usable retrieval** beyond that. The published depth breakdown agrees: only the depth-0.9
cell (410 tokens away) is above chance at 4k (digit 0.58, item 8.3 %); at 819 tokens it is 0.135, at 1,638
tokens 0.113 (chance), item_acc 0. The C-end model already had one head with w(16k) = 0.98, yet at 1,638
tokens distance it is at chance — **a long decay path alone is not enough; the model has not learned the
key→value binding that retrieval needs.** The chat export (which kept 3 long-decay heads) scores 0.242 at 4k,
slightly *below* C-end, confirming the same point.

![needle accuracy vs distance](../figures/fig-analysis-needle-distance.png)

**γ-restore experiment (new).** To separate "the decay collapsed" from "the weights cannot use long memory",
a copy of `longctx_16k` was rebuilt with the C1 decays restored on the 20 calibrated heads (values:
0.99995, plus the pre-existing 0.99999869), leaving every other weight untouched. On this patched export
the 16k numbers are: **needle 0.0900 (60 items; null arm 0.0817 ⇒ chance), 16k long-tail 2.6576**
(vs 2.5942 unpatched, 3.2841 for C-end) **with position slope +0.059, and two-arm Δ_marginal_long
−0.0329** (vs +0.0409 unpatched). Restoring the decay makes the loss *worse* and leaves retrieval at
chance: the trained weights are adapted to a short memory, so this is not an inference-time fix. The γ has
to be held **during** training, and retrieval still needs supervision — decay is necessary, not sufficient.

![gamma-restore control](../figures/fig-analysis-gamma-restore.png)

### 4.5 The pilot: loss and retrieval are decoupled

The 1,500-step retrieval pilot (2,000 needle rows, 3 epochs, 0.098 B tokens, lr 5e-6 → 1e-6) is the cleanest
control in the project: the natural 16k long-tail loss improved (2.5942 → 2.5667) while the official needle
metric moved 0.1402 against a **null arm of 0.1343** (Δ +0.006, within noise) and `item_acc` stayed **0**.
Teacher-forced digit accuracy on fixed rows moved 0.107 → 0.111 → 0.111. The apparent "+0.04 over baseline"
was answer-digit bias, which is exactly what the null arm exists to detect. 0.098 B tokens (1.8 % of the
lifetime budget) cannot install a new algorithmic skill, and the pilot inherited the collapsed γ so the far
depths were structurally unreachable. Note also that the natural LM loss kept improving during the pilot:
good LM numbers say nothing about retrieval.

### 4.6 32k

32k was not trained (Tier 1 was unfunded). The zero-shot probe on `v21.2` gives within-document long-tail
**3.0214** with a **position slope of +0.231** (95 % CI +0.095…+0.379, 12 windows / 8 docs): beyond the
training length the loss degrades with position, as expected. This is not a context capability and should
not be presented as one.

### 4.7 Ranked mechanisms (proven vs suggested)

| Rank | Mechanism | Evidence | Status |
| --- | --- | --- | --- |
| 1 | **Plain-LM gradient collapses the decay horizon** | installed 20 heads w(16k) ≥ 0.44 → final max w(16k) = 0.00102, 19/19 heads down, `no_decay_1d` on; the optimiser's preferred horizon ≈ 1.2–1.6k | **proven** (measured in the export) |
| 2 | **The −0.69 nat LM gain is a level shift (domain adaptation), not context use** | per-bucket Δ −0.68…−0.72 at all 8 positions, same at 4k/8k, slope flat; two-arm unchanged; γ-revert ≈ 0.009 nat | **proven** |
| 3 | **LM loss ≠ functional retrieval** | main run: needle 0.0978 vs null 0.1024, item_acc 0; pilot: LM improved while retrieval stayed at chance | **proven** |
| 4 | **Data/compute scale is too small to pressure long-range learning** | 166.4 M real ≥16k-doc tokens, 0.852 B = 2.76 passes, 13 % of ≈6.4 B lifetime tokens; 2k criterion regressed uniformly +0.043…+0.079 | **suggested** (no scale arm ran) |
| 5 | **Binding/capacity**: decay path alone is insufficient; 0.5 B may lack the mechanism | one head with w(16k) = 0.98 still chance at 1,638 tokens; `item_acc` 0 in every arm; no width/head ablation | **suggested** |
| 6 | Evaluator/task artefacts / contamination | null arm at chance, 4k positive control works, identical items across models, minhash/audit PASS | **rejected as causes** |

### 4.8 What would be needed to pass the needle gate

1. **Hold the decay at test time.** Install C1 (cheap, +0.0243 nat) and then freeze `msr.gamma` (or use a
   hard-low LR / a γ-keep penalty) during long-context *and* retrieval training. Without this the next 13k
   steps reproduce the collapse.
2. **Retrieval-targeted supervision at real scale.** The only attempt (0.098 B tokens, 3 epochs, 2,000 rows)
   gave Δ +0.006 vs null and item_acc 0. The logged plan is ≥ 10 × the pilot data (≥ 20k needle rows,
   multiple needles, varied templates/positions) and **20k–50k steps @16k = 1.3–3.3 B tokens**. At the
   measured 1.66 it/s and ¥13.97/h that is ≈ **¥47–117** training, plus gates. Gate every ~5k steps on the
   null-arm Δ and item_acc ≥ 0.2; do not accept a needle number without its null arm.
3. **Binding, not only decay.** The evidence says a long γ is necessary but not sufficient. Either the
   retrieval objective must be strong enough to learn the read/write binding, or an architectural
   selection/gate mechanism is needed (the deferred GLA-S option; `gla_rank = 0` in all current exports).
   Whether 0.5 B / 440 heads can learn this is untested.
4. **More distinct long documents** (Tier-1 re-pull, ≥ 0.6 B new ≥16k tokens) so the LM signal also contains
   long-range dependencies.
5. **32k only after 16k retrieval works.**

---

## 5. Why the gates did not catch either failure

Both rounds used **loss thresholds on distributions the model was trained on**. That is a reasonable
screening device — it caught the real defects (dead parameters, fused-CE wrong backward, evaluator bugs) and
prevented a broken model from being shipped. It is not an ability measurement, and the two teams (planner,
reviewers) were explicit about it in the plans: the long-context plan even wrote "P(T2) 0.60–0.70" and knew
that the needle gate was the uncertain part. What the gates could not do:

- **Chat:** `chat-val` is the same distribution the SFT stage trains on. It is minimised by becoming a
  better imitator of that pack — and the pack teaches long-form, CoT-heavy, roleplay replies.
  A model can improve this metric while its default behaviour gets worse (ep3 has the best chat-val and
  ≈72 % default cap-hits; the repaired product has 2.257 and 94 %). There was no behavioural gate, no
  served-configuration test, no termination/answer-rate metric, and the threshold came from a contaminated
  in-domain reference.
- **Long context:** the gate combined a domain metric (within-doc long-tail) with an ability metric
  (needle), but did not require the domain metric to be *positionally flat* or the two-arm effective context
  to move. Both would have flagged the level shift immediately. The needle gate did fail and the report said
  so — which is the system working as designed; the failure was in the plan's hypothesis that long-document
  LM would create 16k ability.
- **Missing gate:** neither round had a "hold the mechanism" gate. For 16k the mechanism is the decay; a
  post-training check of γ (or a re-measured w(16k)) would have shown the export has no 16k path **before**
  the release was labelled a 16k model.

**Regression tests for the future** (cheap, local, no GPU rental): a 320-generation behavioural suite as in
§3.4; a "γ retained" check on every long-context export (e.g. ≥ N heads with w(16k) ≥ 0.1); a
positional-flatness check on every "long-tail" claim; a null-arm `item_acc` check for every retrieval claim.

---

## 6. What would actually move the ability (ordered, with logged cost estimates)

| # | Action | Cost (logged rates) | Expected effect | Gate |
| --- | --- | --- | --- | --- |
| 1 | **Make the concise preset the serving default**; keep 384/512 caps but show preset first | ¥0 | own benchmark: same model 94 % → 17–33 % cap-hit; 83 % → 6–11 % unclosed think | behavioural suite in CI |
| 1b | **A/B the historical `v15b_ep3` export as the chat product model, with a concise default prompt** | ¥0 | with concise prompt ep3 1/18 cap-hit vs product 6/18, chat-val 0.28 nat better; but default bench 0.092 vs 0.165 and older lineage | behavioural suite + user preference |
| 2 | **Add the behavioural suite to the repo's verification** (`logs/analysis/chat_bench.py`, prompots/suites) | ¥0, ~10 min CPU/GPU | makes chat regressions visible; stops quoting chat-val as chat quality | suite thresholds |
| 3 | **Chat data surgery + brevity/termination SFT**: prompt-aligned rows only, cap/filter long replies, strip or budget `<think>`, explicit terminate/answer targets; 5–10k steps @2k from v21.1-chat | data build free/local; 10k steps ≈ 2 h on 2×PRO 6000 ≈ **¥28** + eval ≈ **¥40–80** | fixes default style/length; some correctness via cleaner answers; must watch held-out trade | chat-val ≤ 2.26, cap-hit ≤ 20 %, answer-rate ≥ 80 %, held-out ≤ +0.05 |
| 4 | **Optional DPO/ORPO on concise-vs-verbose pairs** | similar to (3) | length/style beyond SFT | same + preference win-rate |
| 5 | **Long-context: freeze γ + retrieval SFT** ≥ 10× pilot data (≥ 20k needle rows), 20k–50k steps @16k from v21.2 | 20k steps ≈ 3.35 h ≈ **¥47** train; 50k ≈ 8.4 h ≈ **¥117** + eval | first honest test of "can 0.5B learn retrieval?"; null-arm Δ and item_acc are decisive | null-arm Δ ≥ +0.02, item_acc ≥ 0.2; 2k ≤ +0.10 |
| 6 | **Tier-1 long-doc re-pull** (≥ 0.6 B new ≥16k tokens) | +¥100 envelope per PLAN_v2 | more long-range LM signal; needed if (5) plateaus on data | by-pos slope, two-arm |
| 7 | **Architecture (GLA-S / selection)** only if (5) plateaus with item_acc > 0 but low | ≈ ¥5–15 for first rungs (plan) | adds a learned selection path | GC0 identity, then retrieval gates |
| 8 | **32k** | after (5) works; Tier 1/2 | — | 16k retrieval first |
| 9 | **Knowledge/arithmetic/code** | scale limit at 0.5 B/20k vocab | not fixable by more of this SFT; would need a larger model or much more diverse data | state as limit, not a task |

The ordering matters: (1)–(2) are free and fix the majority of the user-visible chat complaint; (5) is the
only experiment that can answer the 16k question, and it is ≈ ¥50–120 — cheaper than the last round because
it does not need a new data pull. The balance after the last round was ≈ ¥18, so anything beyond (1)–(2)
needs a recharge decision.

**Free fixes applied 2026-10-29:** the play page now defaults to the concise system prompt (the same model
goes 17/18 → 3–6/18 cap-hits and 16/18 → 1–2/18 unclosed think on the local suite), remembers the user's
edits, and exposes "清空" to restore no-instruction; the canonical regression checks live in
`scripts/chat_behaviour_suite.py` (cap-hits / unclosed think / stop reasons / length) and
`scripts/check_export_gamma.py` (fails a "16k" export with no retained decay path). Both are documented in
`RUNBOOK.md` §4b; no training, no GPU rental. The page is read per request, so a browser refresh picks the
change up without restarting the service; the 16k export is deliberately **not** served.

---

## 7. Evidence coverage, gaps, and what would change the conclusions

**What exists and was re-derived:** the four canonical exports (weights, γ); the long-context eval JSONL
with per-item needle records; all gate JSONs; the v15b/v21 raw training logs and trainer states; the chat
pack arrays; the chat-val history where it was pulled; the legacy bench v3 run (ep3); and the new local
benchmarks described above. Headline numbers in `docs/RESULTS.md` were re-checked against the raw files and
match where the raw file exists (2.4885, 2.5524, 2.5942, 0.0978, 2.2573 partially, 2.6193, γ-revert).

**Gaps that constrain claims** (all documented rather than guessed):

- **Repair `run1.out` / `run2.out` and the per-gate eval logs are not in the repo.** Repair gate numbers
  (2.7270 / 2.5209 / 2.4885 / chat-val 2.2573) are docs-only; the C-end criterion 2.4885 is corroborated by
  `gates_baseline.json`, chat-val C-end 3.106365 by the pulled `chat_val.jsonl`.
- **No long-context training log or in-run γ trajectory was pulled** (`val_16k_flat` monitor and the
  "γ 0.99995 → 0.99945" trajectory are doc-only). The final export γ is measured directly, so the
  conclusion does not depend on the trajectory.
- **Retrieval-pilot raw logs/checkpoint were not pulled**; its numbers are doc-only.
- **G2/G3 intermediate long-context gates are null** (checkpoints pruned by `save_total_limit=4`).
- **No v21.1-chat bench-v3 score existed before this analysis.** A paired 204-item subset is reported in
  Appendix A.5: chat 0.1645 vs ep3 0.0923 (paired McNemar p = 0.003). It is a *subset* and not comparable
  to the legacy full-1,020 number.
- **Local benchmark limits:** one seed, 18 prompts (not a psychometric instrument), containment grading,
  single RTX 3070, and the needle eval uses 180 items/length (the official gate used 360; the local 16k
  C-end value 0.108 vs official 0.100 is within its ±0.02 binomial error). The distance curve is robust
  because the effect size (0.95 → chance) is enormous.
- **Budget documentation is internally inconsistent** (repair "≈¥70" is the remaining balance / last
  segment, log-derived spend ≈ ¥254; see §8). This does not affect the ability conclusions.

**What would change the conclusions:** a frozen-γ retrieval run that reaches null-arm Δ ≥ +0.02 and
item_acc ≥ 0.2 would falsify "binding is missing at 0.5 B"; a chat SFT/DPO run that fixes default
termination/length without a behavioural gate would show the gate was adequate (it is not, on this
evidence); a larger base model with the same data would separate capacity from data.

---

## 8. Corrections to the current documentation

These are factual mismatches found while re-deriving the numbers; they should be fixed or labelled. None
changes a headline result, but several are load-bearing for the interpretation above.

1. `docs/EVAL.md` §5: chat-val is described as "reply/prompt masking intact". **It is not** —
   `scripts/longctx/chat_val.py` does not pass `wcodes`; it is plain unweighted CE over all positions
   (including pad and 45.7 % continuation windows). Fix the sentence; the metric is a distribution-fit
   number.
2. `docs/EVAL.md` §5: "training reply median ~570" is wrong as a median. Measured: per-turn median 22,
   token-weighted median 458, fresh-row median 402, fresh **mean** 587. Replace with the measured
   distribution.
3. `docs/EVAL.md` §5 / `docs/RESULTS.md` §1: 2.4595 (weighted, in-domain, contaminated `val_dir`) is listed
   next to 2.2573/3.1064/2.6193 (plain CE) without a protocol column. Add the protocol; note the plain-CE
   v21_export anchor is 2.4741 and the historical ep3 reference is 1.9459 weighted ≈ 1.975 plain.
4. `FEATURES.md` chat row: "sample-aligned packing, reply-only loss masking" is half wrong — 48.4 % of
   rows are arbitrary continuation windows and prompt tokens are down-weighted to 0.1, not masked.
5. `ROADMAP.md` §1: "the model still writes long `<think>` blocks" was unverified for the current model;
   this report verifies it (83 % of default generations open an unclosed `<think>`), so the statement can
   stay but should cite the behavioural measurement and the concise-prompt contrast.
6. `docs/RESULTS.md` §2: "20 heads' γ calibrated" — 19 values change (top-1/layer, one head already longer).
   "max γ 0.99995 → 0.99945" is doc-only for the trajectory; the verified end state is γ_max = 0.99957979
   and **no head with w(16k) ≥ 0.1**, which is the stronger and more important fact.
7. `docs/RESULTS.md` §7: paths for the long-context evidence are wrong (`logs/longctx/` does not contain
   `gates_final.json` / `longctx_eval.jsonl`; they are in `archive/20261028_longctx_pull/logs/longctx/`).
8. `docs/RESULTS.md` §6 budget: "repair ≈ ¥70" is the remaining balance / last segment, not the repair
   spend (log-derived ≈ ¥254 for the 18.17 h instance day); the long-context "≈¥59" is ≈ ¥33 training +
   ≈ ¥3 post-eval by the log timestamps. Recheck the whole budget table or label it as a planning envelope.
9. `docs/RESULTS.md` §2 needle table mixes aggregations: baseline "0.1000" is item-weighted while v21.2
   "0.0978" is the language-equal endpoint; use one column and keep the null arm.
10. Two copies of the long-context `RESULT.md` exist; the one under `archive/20261028_longctx_pull/docs/` is
    a stale "in progress" version. Point readers at `docs/archive/plans-2026-10/long_context/RESULT.md`.

---

## Appendix A — supporting tables

### A.1 Chat data composition (measured)

| metric | value |
| --- | ---: |
| rows / tokens | 269,561 × 2,049 = 552,330,489 |
| reply / prompt / plain / pad | 64.98 % / 26.15 % / 5.95 % / 2.92 % |
| continuation rows (no BOS at position 0) | 130,555 (48.4 %) = 48.7 % of real tokens |
| fresh prompt-aligned rows | 139,006 (51.6 %) = 71.3 % of reply tokens |
| source shares (real tokens) | v9 base 50.2 % (rp 24.4, instruct 9.7, casual 6.1, plain 6.1, novel 3.8); R1 CoT 27.6 %; wiki 22.2 % |
| per-turn reply length | median 22 / mean 128 / p90 382 / p95 499 / p99 1,676 / token-weighted median 458 |
| fresh-turn reply length | median 402 / mean 587 / p90 1,447 / token-weighted median 842 |
| rows containing `<think>`; reply tokens inside think | 29.9 %; 23.7 % (84.9 M) |
| think closure | 86.0 % of rows; 14.0 % of think rows never close |
| R1 docs truncated at 2,048 | 14.6 % |
| chat stage | 5,000 steps = 327.68 M tokens = 6.17 % of repair, 0.593 epoch, lr 1.207e-5 → 1.0e-5 |
| chat loss-weight mass | 241.0 M (reply 88.4 %, prompt 3.6 % at weight 0.1, plain 8.1 %) |

### A.2 Chat behaviour, all measurements (local, RTX 3070)

Main suite, cap 200 (18 prompts; numbers are counts of prompts):

| model | system | cap-hit | think | unclosed | turn-stop | eos-stop | median tok | graded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v21.1-chat | none | 17/18 | 15/18 | 15/18 | 0/18 | 1/18 | 200 | 6/9 (containment) |
| v21.1-chat | concise | 6/18 | 2/18 | 2/18 | 1/18 | 11/18 | 62 | 4/9 |
| v21.1-chat | teacher | 6/18 | 0/18 | 0/18 | 3/18 | 9/18 | 59 | 4/9 |
| v15b_ep3 | none | 13/18 | 12/18 | 12/18 | 0/18 | 5/18 | 200 | 5/9 |
| v15b_ep3 | concise | 1/18 | 0/18 | 0/18 | 1/18 | 16/18 | 23 | 6/9 |
| v15b_ep3 | teacher | 3/18 | 0/18 | 0/18 | 1/18 | 14/18 | 28 | 5/9 |
| longctx_16k | none | 11/18 | 1/18 | 1/18 | 1/18 | 6/18 | 200 | 5/9 |
| C-end | none | 9/18 | 0/18 | 0/18 | 1/18 | 8/18 | 200 | 3/9 |
| C-end | concise | 3/18 | 0/18 | 0/18 | 4/18 | 11/18 | 58 | 4/9 |

Graded 10 items (no system): v21.1-chat **2/10**, v15b_ep3 **2–5/10** across runs; per item, arithmetic is
the consistent floor (0–1/4 correct on both). Note the main-suite "graded" column above is
containment-graded on 200-token replies (a match anywhere counts, which is generous when the model
rambles); the 10-item ext set is the stricter comparison. Cap test at UI limits (8 prompts): v21.1-chat
**7/8 still capped at 384 and at 512**; ep3 6/8 at both. Multi-turn (no system): v21.1-chat 2/2 name, 2/2
number, 0/1 language instruction, 0/1 persona; ep3 2/2, 0/2, 0/1, 0/1. Every count is from
`logs/analysis/chat_bench*_results.jsonl` (≈400 generations); a second identical default run reproduced
16/18 cap-hits. A second run of the same 18-prompt suite on the product model (after the default-prompt
change) gave no-system 17/18 cap-hits / 16/18 unclosed think, concise 3/18 and 1/18, teacher 5/18 and 0/18
— the ranges quoted in §3.4.

### A.3 Long-context local benchmark, all cells

Needle digit accuracy by length and depth (180 items/length, eval slice, null arm 0.09–0.10):

| model | 512 | 1k | 2k | 4k | 8k | 16k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C-end pooled | 0.803 | 0.474 | 0.342 | 0.267 | 0.109 | 0.108 |
| v21.2 pooled | 0.824 | 0.478 | 0.333 | 0.257 | 0.116 | 0.101 |

Distance-binned digit accuracy (both models indistinguishable; table is C-end/v21.2): 0–128 tokens
0.947/0.930, 128–256 0.827/0.780, 256–512 0.587/0.563, 512–1k 0.207/0.217, 1–2k 0.106/0.109, 2–4k 0.107/0.103,
4–8k 0.092/0.100, 8–16k 0.103/0.098. By-position 16k long-tail: C-end **3.2841**, v21.2 **2.5942**
(published match); two-arm 16k: +0.0413 / +0.0409. Context ablation at 2k (8 windows/file subsample):
Δ_marginal 0.004–0.019 on all three chat-line models (C-end, chat, v21.2) — effective context is small in
all of them, including the 16k-trained one.

### A.5 Bench v3 paired subset (new)

204 items (every 5th of the 1,020), one seed, item caps 16–160, same harness as the legacy full run.
`chat` = v21.1-chat, `ep3` = historical v15b_ep3; identical items and seed.

| metric | chat (v21.1-chat) | ep3 (v15b_ep3) |
| --- | ---: | ---: |
| weighted total (95 % CI) | **0.1645** (0.090–0.218) | **0.0923** (0.013–0.139) |
| cap-hit rate | 70.1 % | 77.5 % |
| `<think>` leakage | 38.2 % | 63.7 % |
| score on untruncated items | 0.262 (n=61) | 0.152 (n=46) |
| mean generated length | 106.6 tok | 107.3 tok |
| paired McNemar | chat 26 wins / ep3 8, ties 170, **p = 0.003** | — |
| roleplay / robustness / continuation / bilingual | 0.35 / 0.40 / 0.33 / 0.22 | 0.30 / 0.10 / 0.00 / 0.00 |
| multi-turn / instruction / QA / cloze | 0.17 / 0.06 / 0.13 / 0.08 | 0.17 / 0.00 / 0.00 / 0.04 |
| long-context / code / math | **0.00 / 0.00 / 0.00** | **0.00 / 0.00 / 0.00** |

Not comparable to the legacy full-1,020 ep3 number (0.1037) because the item subset and caps differ; it
is the first behavioural benchmark of the current product model on the frozen bench and a paired
comparison with the historical best chat-val model. Both models sit at the long-context/math/code floor
and both are dominated by cap hits; the current model wins mainly by leaking less.

### A.6 Evidence paths

| Item | Path |
| --- | --- |
| raw long-context eval (per-item needle, bypos, two-arm, γ-revert) | `archive/20261028_longctx_pull/logs/longctx/longctx_eval.jsonl` |
| long-context gates / γ selection | `archive/20261028_longctx_pull/logs/longctx/{gates_final,gates_baseline,g1_gamma_selection}.json` |
| γ audits (v21.0, C-end) | `archive/20261028_longctx_pull/logs/longctx/gamma_audit_{v21,cend}.json` |
| model exports + γ tensors | `checkpoints/{retnet_500m_v21_export,retnet_500m_repair_heldout,retnet_500m_repair_chat,longctx_16k}` |
| raw v21 training log / curves | `archive/20261028_recover/extracted/C/logs/linux/v21_ddp.out`; `archive/20261028_reorg/logs_legacy/curves/*.csv` |
| repair gate numbers | `docs/archive/plans-2026-10/repair_v21/RESULT.md` (doc-only; run logs missing) |
| long-context plan/result | `docs/archive/plans-2026-10/long_context/{PLAN_v2,RESULT,SUMMARY}.md` |
| chat pack | `data_cache/chat_pack_v13/{train,val}.{ids,wcode}.npy`, `meta.json`; builder `scripts/build_chat_mix_v13.py` |
| chat evidence report (working) | `logs/analysis/chat-evidence.md` |
| long-context evidence report (working) | `logs/analysis/longctx-evidence.md` |
| training-history report (working) | `logs/analysis/train-curves.md` |
| local benchmark scripts / results | `logs/analysis/{chat_bench.py,chat_bench_ext.py,chat_bench_summary.json,chat_bench_results.jsonl,chat_bench_ext.jsonl,chat_graded_sys.jsonl,bench_longctx.jsonl,bench_needle_distance.json,longctx_ctx.jsonl}` |
| new experiment: γ-restore patch | `logs/analysis/{make_gamma_restore.py,tmp_gamma_restore/,gamma_restore_run.log}` |
| bench v3 paired subset (chat vs ep3) | `logs/analysis/bench_v3_subset/` (204 items, 1 seed, stride 5) |
| free regression checks + 2026-10-29 suite run | `scripts/chat_behaviour_suite.py`, `scripts/check_export_gamma.py`; `logs/behaviour/` |

## Appendix B — reproduction of the local benchmark

```powershell
$py = 'C:\Tools\Miniconda3\envs\AI\python.exe'
# long-context: official evaluator on the local 3070 (γ pinned fp32, eval slice)
& $py scripts/longctx/longctx_eval.py --model checkpoints/retnet_500m_repair_heldout `
    --tag local_cend --needle --seqs 512,1024,2048,4096,8192,16384 --needle-items 60 --eval-slice `
    --batch 1 --out logs/analysis/bench_longctx.jsonl
& $py scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k `
    --tag local_v212 --needle --seqs 512,1024,2048,4096,8192,16384 --needle-items 60 --eval-slice `
    --batch 1 --out logs/analysis/bench_longctx.jsonl
& $py scripts/longctx/longctx_eval.py --model checkpoints/retnet_500m_repair_heldout `
    --tag local_cend_bypos --bypos --seqs 4096,16384 --eval-slice --batch 1 --out logs/analysis/bench_longctx.jsonl
# chat: 18 prompts x 3 system conditions x models; then ep3/graded/multi-turn/caps
& $py logs/analysis/chat_bench.py --models chat_v211,longctx_v212,cend_v211 --conditions none,concise,teacher
& $py logs/analysis/chat_bench_ext.py --models ep3,chat_v211 --tasks main,graded,multiturn,cap
# summaries
& $py logs/analysis/bench_report.py; & $py logs/analysis/chat_full_analysis.py
```

The official evaluator appends JSON records to the `--out` file; the chat scripts print per-generation lines
and write one JSON record each. Total local cost: ¥0 (RTX 3070), ≈ 25 min long-context + ≈ 35 min chat.

## Appendix C — one-paragraph answer to each original question

- *"Why is chat still weak when chat-val says the gate passed?"* — Because chat-val is in-domain
  teacher-forced CE, the pack it measures teaches long-form CoT/roleplay replies and half the pack is
  continuation text, and the product serves the model with no system prompt: the measured default is 94 %
  cap-hit / 83 % unclosed think, and only explicit instructions recover the behaviour. The threshold also
  came from a contaminated v21 number, so the "pass" compares against a bad reference; the historical
  ep3 model is 0.28 nat better on chat-val and measurably better-behaved.
- *"Why does 16k still not work when the long-tail number improved by 0.69?"* — Because the 16k run trained
  a plain LM objective that optimises the decay horizon down to ≈1.2–1.6k; the exported model has no head
  with a 16k path (γ_max 0.99957979), so the −0.69 is a domain shift at every position, not context use.
  The model's only measurable retrieval is a ~0.1–0.4k-token copy window; at 16k it is at chance, exactly
  like the baseline.
- *"What is the one thing to do next?"* — For chat, ship the concise preset as the default and add the
  behavioural suite (free). For long context, the cheapest decisive experiment is γ-frozen retrieval SFT
  (≈ ¥50–120); do not fund 32k before it.



