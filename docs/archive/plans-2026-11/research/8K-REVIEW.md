# 8K-REVIEW — adversarial review of the 8k rescue direction

Status: independent red-team review (task-13). Read-only; no GPU, no SSH, no training. New local
measurement: γ distributions read from `model.safetensors` (CPU) for the four canonical exports plus the
v21.3-chat release. Date 2026-11-12.

## Verdict

**NO-GO as stated** ("extend completed 2k-chat v21.3 to *effective* 8k within ¥170 / 10.17 GPU-hours") if
the method is a re-run of either prior recipe — long-document LM at long seq (`v21.2`) or answer-only
needle training (`2026-11-12`). Both are already falsified at this scale, with measured mechanisms.
**Conditional GO only for a ≈¥40–55 falsification pilot (2.5–3 GPU-h)** that changes the objective and
pre-registers an 8k gate; the remaining ≈¥110 is released only if the pilot shows a *learned, template-
general* retrieval signal with 2k and chat retention.

## Blocking findings

**B1 — the v21.3 base has no 8k decay path at all (measured).** v21.3-chat γ_max = **0.99869657**
(half-life 531 tokens): **0/440 heads have w(8k) ≥ 0.1** (`γ ≥ 0.999719`); 0 heads even w(16k) ≥ 0.1.
For reference: v21.1-chat 3/440, C-end 2/440, `longctx_16k` 0/440. Installing the decay is therefore
mandatory, and it costs ≈+0.024 nat at 2k (measured C1 at C-end). It must then be **frozen**: the 16k run
showed the plain-LM gradient pulls 19/19 calibrated heads down (γ_max 0.99995 → 0.99958, half-life
1,649). A frozen handful of heads (e.g. 20/440 ≈ 4.5 % of value width) then carries *all* 8k memory — an
artificial bottleneck, and the "8k needs less decay stiffness than 16k" argument only relaxes the
threshold (γ ≥ 0.99972 vs 0.99986), not the bottleneck.

**B2 — decay is not the missing mechanism; key→value binding is.** Local benchmark (ANALYSIS §4.4):
digit accuracy 0.803 @512, 0.474 @1k, 0.342 @2k, 0.267 @4k, **0.109 @8k = chance**; `item_acc` is
already 0 beyond the 256–512-token distance band, and identical for the 2k, 16k and chat exports. A head
with w(16k)=0.98 still scored at chance at 1,638 tokens. The missing capability is a trained retrieval
skill, not a decay parameter. 10.17 GPU-h buys **≤2.6–2.9 B tokens** (§arithmetic) = 0.5–1.5 % of the
18.4 B lifetime budget. The only retrieval attempt at scale (1.05 B tokens, answer-only) destroyed LM
(2k criterion **4.56 @8k / 6.65 @16k**, negative two-arm); the 0.098 B pilot gave null-arm Δ **+0.006**
and item_acc **0**. Expecting a new binding skill from ≤2.9 B tokens on a 0.5 B model is a strong bet,
and it is the main uncertainty — not 8k-vs-16k.

**B3 — the 8k data does not exist yet, and 8k does not buy more tokens.** `data_cache/posttrain/
needle20k/train_8k/` is **empty (0 bytes)**; the only 8k needle pack is 800 rows
(`data_cache/needle/train_8k`, 6.5 M tokens); `retrieval_replay` is 16k-only; there is no 8k val pack.
The 20k-needle recipe must be rebuilt at width 8,193 (CPU/local, feasible — `build_needle_data.py` has
`--seq8k` and `build_longctx_data.py` has `--seq-len 8192`) and audited. Token accounting: tokens/step is
65,536 at every length, so 8k buys **no more training tokens** than 16k for the same ¥; its real
advantages are the easier decay threshold and **1.66× more within-document data** (measured ≥8k pool
275.7 M tokens vs 166.4 M ≥16k). At 8k a 2.6 B-token run cannot exceed ≈42 % long-doc share or it breaks
the 4-epoch repeated-data rule (275.7 M × 4 = 1.10 B long-doc tokens).

**B4 — the evaluator is circular.** `scripts/longctx/build_needle_data.py` states in its docstring: "the
protocol matches `longctx_eval.py` exactly (same needle sentence, query and 5-digit answer …), so training
and evaluation share a distribution". The measured consequence is the previous "template 1.0" run
(official 0.1402 vs null 0.1343, item_acc 0). Any 8k claim trained on that pack is self-graded; training
and evaluation must use **disjoint templates**, lengths, languages and positions, with null arm and
`item_acc`.

**B5 — no registered 8k gate exists; the 16k gate is hard-coded and seed-mismatched.** `docs/EVAL.md`
registers T2 only at 16k; `scripts/posttrain/gate_retrieval.py` hard-codes `CEND_CRITERION = 2.4885` and
`needle["16384"]`, while the v21.3-chat seed criterion is **2.5914** — reusing it fails the criterion by
construction (2.5914 > 2.5885) or silently compares the wrong seed; `longctx_eval.needle_endpoint()`
hard-codes `seq_len: 16384`. A pre-registered 8k gate with v21.3-seed baselines and a parameterised
endpoint is a condition of any spend.

## Token/price arithmetic (attack on "10.17 h")

- Price conflict: the task uses **16.72 CNY/h** (→10.17 h); `AGENTS.md` still says **13.97 CNY/h**
  (→12.17 h, ≈+2 h ≈ +0.7 B tokens). Resolve before budgeting; use the worse number until confirmed.
- At 8k assume 1.49 it/s (0.90× the measured 2k 1.66) = 352 M tokens/h. 10.17 h = **3.58 B gross**.
  Mandatory overhead: rate probe 0.2 h, baseline + final gates (2k criterion, behaviour suite, needle at
  2k/4k/8k, two-arm) ≈1.0–1.5 h, export/pull/staging 0.4 h, restart reserve 0.3–0.5 h → **training
  7.5–8.2 h = 2.6–2.9 B tokens**. That is ≈2.5–2.8× the failed retrieval run — meaningful but not
  obviously enough for a new skill, and it is the whole budget.

## Chat retention

v21.3-chat is the released demo (0/18 cap, 0 unclosed, median 63, criterion 2.5914, SHA
`40a919bc…`). The 16k long-doc round raised 2k criterion +0.064 and dropped chat-val
3.1064→2.6193; the answer-only round destroyed LM. Any 8k run must include a 2k chat replay
(≤2 k steps ≈0.13 B ≈¥5–8), the behaviour suite before/after (cap ≤10 %, unclosed ≤2 %, median
20–150, answer rate), criterion ≤ seed + 0.02, and must not overwrite the v21.3 release unless all gates
pass. Also state the seed: from v21.3 (chat) the criterion/needle baselines differ from C-end; from
C-end/`base_C1` retrieval starts better but chat is lost and a chat stage is added cost.

## Minimum falsifying experiment (the cheap test)

Base v21.3-chat (verify SHA; actual path is `downloads/posttrain_20261112/chat_main_v211_replay` — the
path in `VERSIONS.md` is stale). Calibrate top-4/layer to γ ≥0.99995 and **freeze γ** (step-0 criterion
Δ ≤ +0.03). Data: 8k rows, ≈60 % within-document LM (longdocs re-cut at 8,193) + ≈40 % retrieval
supervision with **4–6 training templates** (paraphrase, zh/en, 4–6 digit lengths, random depths) and
**disjoint eval templates**; **mixed LM+retrieval loss**, not answer-only. 6,000 steps = 0.393 B tokens
≈1.1 h training + ≈1.3 h gates ≈ **¥40–50** (16.72) / ¥35–42 (13.97).
Gates: (i) held-out-template needle@8k digit ≥0.18 with null Δ ≥ +0.02 and item_acc ≥0.10; (ii) two-arm
`Δ_marginal_long@8k` ≥ +0.03; (iii) 2k criterion ≤ seed + 0.10 hard / +0.02 target; (iv) behaviour suite
pass; (v) exported γ retained (≥1 head w(8k) ≥ 0.1). **Falsification**: held-in templates rise while
held-out-template item_acc stays 0 and null Δ < 0.02, or 2k/chat gates fail → stop, publish the negative.
If it passes, release the remaining ≈¥110 as two ~2 h rungs gated every 2 k steps (total ≤170).

## Conditions before spending GPU

1. Price and cap resolved (16.72 vs 13.97); ≥20 % reserve and hard stop scripted.
2. 8k gate pre-registered in `docs/EVAL.md` on v21.3-seed baselines; `gate_retrieval.py` and
   `longctx_eval.needle_endpoint()` parameterised to 8192 (currently hard-coded 16384).
3. 8k packs rebuilt and audited: longdocs at 8,193, needle 20 k rows with held-out templates, `val_8k`,
   train/eval document disjointness; 4-pass accounting for the long-doc pool.
4. Checkpoint path/SHA fixed; `check_export_gamma.py` extended to the 8k claim.
5. γ calibration + freeze code path verified (`freeze_gamma`, optimizer built after freeze).
6. Chat replay + behaviour suite staged; rollback is the untouched v21.3 release.

## Go/no-go line

**NO-GO for "effective 8k in ¥170" as currently framed** (either prior recipe, same data, same template).
**CONDITIONAL GO for the ≈¥50 falsification pilot above**; spend the remaining ≈¥110 only if the pilot
clears the held-out-template retrieval gate while keeping 2k and chat. Without a changed retrieval
objective and a disjoint-template evaluator, the most likely outcome is a costly third repetition of
"LM metric moves, retrieval stays at chance".
