# Repair `v21_export` — team charter and shared fact base

Written by the Lead, 2026-10-25 01:20 Asia/Shanghai. This file is the common ground for the
planner and the two reviewers. **Do not trust it blindly**: every fact below names where it came
from. Re-derive anything you use in a calculation, and mark disagreements.

## 0. Mission

Produce an execution-ready plan to repair `checkpoints/retnet_500m_v21_export` so that the model

1. uses all **504,179,896** parameters (today only 165,983,160 are non-zero),
2. handles **2,048-token** context (today the learned decays have a ~1–2 token half-life),
3. recovers quality across text types (today general Chinese is worse than the `ep3` base),
4. lowers held-out loss / PPL relative to the current best (`v21_export` 3.5023, `ep3` 3.6287),

with a hard cash budget of **¥250** on **2× RTX PRO 6000** (¥13.97/h), and an *additional*,
strictly optional goal: replace the scalar per-head decay γ with full GLA (per-channel diagonal
gating) or a defensible variant — only if the main goal's quality is guaranteed.

The plan is for **execution later**. No cloud spend is authorised during this planning work.
The local RTX 3070 (8 GB, free) may be used for runtime verification. The remote `autodl6000`
instance was sampled at 01:15 and is **off** (SSH connection refused).

## 1. Deadline and process

- **Hard deadline: 2026-10-25 08:00 Asia/Shanghai.** The Lead must deliver the final decision and
  the approved plan by then.
- Round 1 draft due 03:00; round-2 convergence due 04:30; final consensus due 05:30.
- Workflow: planner proposes → both reviewers independently verify/calculate/criticise →
  planner revises and answers every blocking finding → repeat until **both reviewers explicitly
  APPROVE** and the planner records acceptance. The Lead makes the final call and may override.
- Team token budget: **500M tokens total**. Keep documents dense; do not paste raw logs.

## 2. Verified fact base

### F1 — architecture and parameter count

`checkpoints/retnet_500m_v21_export/config.json`: `d_model=1408`, 20 layers, 22 heads,
`value_dim=ffn_dim=2816`, vocab 20,000, tied embeddings, `use_gla=true`, `use_growth_ln=true`,
`growth_old_dim=768`, `chunk_size=128`, `mode=chunkwise`, `embed_scale=27.712812921102035`.
365 state-dict keys. Total parameters **504,179,896**.

### F2 — the live/dead structure (measured by the Lead)

`python scripts/repair/analyze_weights.py checkpoints/retnet_500m_v21_export` →
`docs/plans/repair_v21/evidence/v21_export_analysis.json` (copy of `logs/v21_export_analysis.json`).

- Non-zero parameters: **165,983,160 (32.92%)**. Exactly zero: **338,196,736 (67.08%)**.
- Layers 0–17 have live hidden width **768** and **12 of 22 heads**; layers 18–19 have live input
  width **1024** and **16 of 22 heads**, but every layer's residual write width is **768**
  (`out_proj`/`ffn2` output rows are zero above 768). Live heads total 248 of 440. (Corrected by
  Reviewer A 01:30; the BRIEF's first version said "12 of 22" for all layers.)
- Every one of the 82 `gamma_new` tensors is exactly zero. **Correction (Lead, 01:55):** 78 of
  the 82 growth-affine tensors are zero; the four non-zero ones are `beta_new[0:256]` of
  `norm1`/`norm2` at layers 18/19 (a *trained* constant bias inherited from the inserted 272M
  layers, absmax 0.028 / 0.252 / 0.041 / 0.210). So the 768:1024 block of layers 18/19 is not
  fully dead: it contributes a constant offset. Any surgery that zeroes `beta_new` changes the
  forward and is wrong; preserve it.
- `embedding.weight` live columns 768 (tied `lm_head` therefore only reads 768 dims);
  `final_norm.gamma_new` all zero.

### F3 — why the capacity is dead (documented + code)

Growth chain: 143M (d768/H12) → 272M (d1024/H16, with **two newly inserted full-width layers
18/19**) → 500M (d1408/H22). The shipped 500M growth set new input columns to zero *and*
`gamma_new=0` in the two-segment `GrowthLayerNorm`, so the new columns and new rows received
exactly zero gradient forever. `checkpoints/retnet_500m/` (the growth product) and all later
checkpoints have the identical zero pattern, and `blocks.18.msr.q_proj.weight[:, 768:1024]`
is non-zero only because layers 18/19 were full-width in the 272M model.

`scripts/grow_500m.py` has since been **fixed** (middle `gamma_new=1.0`, final `gamma_new=0.0`,
new rows random, new columns zero, embedding new columns N(0,0.02), 5-step gradient audit). That
fixed recipe is a candidate surgery for the repair, not yet applied to any checkpoint.

### F4 — γ decay (documented, measured)

`blocks.*.msr.gamma` has 22 entries per layer. In `v21_export` the live heads have an aggregate
median **0.685** (per-layer medians ≈0.55–0.70; min 0.106, max 0.999), the 10 dead heads per layer
are at exactly 0.213622 in v21 (only weight decay, no gradient). `ep3` live-head median was
**0.840**. Root cause: γ is a bare
`nn.Parameter`, so AdamW's decoupled weight decay (wd=0.1) ate it every step. `main` now has
`--no_decay_1d` **on by default** (`retnet_hf/train.py`), so a new run stops the bleeding, but the
existing values stay damaged. `scripts/reinit_gamma.py` is known to be wrong (it writes one value
per layer, not per head) — see `docs/02_续训恢复计划_220元.md` N01.

### F5 — quality baselines (documented in `docs/archive/restored-2026-10-24/31,32`)

| metric | ep3 | v21_export |
|---|---:|---:|
| 5-file held-out (weighted) | 3.6287 | **3.5023** |
| chinese_fineweb_edu_v2 | 3.852 | 3.861 (worse) |
| wikipedia_zh | 3.647 | 3.732 (worse) |
| cosmopedia | 3.056 | 2.839 |
| fineweb_edu | 3.722 | 3.500 |
| open_web_math | 3.398 | 2.747 |
| chat-val | 1.9459 | 2.4595 |

So `v21_export` is better overall but has *lost* general Chinese relative to ep3. The earlier
rescue plan used a criterion of **3.2659** (10% below ep3); the current task states the goals
qualitatively, so the plan must propose its own numeric success criteria and defend them.

### F6 — local data inventory (measured; re-count if you use it)

`data_cache/pretrain_v2/` — 62 `.npy` shards, 5.25 GB, **2,811,343,623 tokens** total including
`skypile` (504,097,083). Excluding skypile: **2,307,246,540 tokens**, of which Chinese
**1,247,202,821** (CFE-v2 1,013,826,215 + wikipedia_zh 202,958,320 + poetry_zh 30,418,286);
English/math 1,060,043,719 (fineweb 504,765,133 + cosmopedia 403,355,751 + open_web_math
151,922,835). `skypile` must stay out of training (licence + one of the held-out shards).
`data_cache/chat_pack_v13/` — 552,330,489 tokens of chat/SFT data (packed 2049-wide + wcodes).
**No code corpus survives** (`hf_pack_code*`, `hf_pack_prog` and their parquet sources were
deleted by the v21 GC). `val` shards: 6 files, 5,470,698 tokens; the criterion val_pack is the 5
non-skypile ones (4,463,629 tokens).

### F7 — cost model (documented, from measured v21 run)

2× RTX PRO 6000, ¥13.97/h, measured 1.69 it/s at 2×16×2048 = 65,536 token/step → **110,756 tok/s**.
Pure compute: **¥35.28 / 1B tokens**. With 10% eval/save/restart overhead: **¥38.81 / 1B tokens**;
¥250 therefore buys **≈6.44B tokens** and **≈17.9 h** on 2 cards. Eval pass over 4.46M tokens costs
≈¥0.16 of compute but setup/restart overhead is what actually costs money; assume ¥0.3–1.0 per
eval point. 1,000 steps = 65.5M tokens = ¥2.58 including overhead.

### F8 — local runtime

Windows 11, RTX 3070 8 GB (746 MiB used at sample time), 32 GB RAM, 205 GB free on E:.
`C:\Tools\Miniconda3\envs\AI\python.exe` has torch 2.10.0+cu128, transformers 4.57.6, safetensors.
The remote `autodl6000` is off. 3070 throughput for this 504M model is roughly 10–20k tok/s in
bf16 with batch 1–2 at 2k context — measure it, don't assume.

### F9 — code state (`main`, HEAD f378a1d, 2026-10-25 00:39)

Working tree is the executable reference; `20261024_Submit_pre-audit/` and
`20261024_verification/` are **immutable snapshots** (do not edit). Many fixes from
`docs/00_错误总表.md` (E01–E22) already landed in `main`: `--no_decay_1d` default on,
live-parameter preflight (`retnet_hf/train.py:191,226`), `save_total_limit` from config,
E16 double-normalisation removed from `modeling_retnet.py`, `chunk_size` plumbed from config,
fused CE (`RETNET_FUSED_CE=1`), resume-state sync. **Gaps to check**: `scripts/reinit_gamma.py`
per-head rewrite, `eval_holdout.py` has no `--by-position` / `--ctx-ablation` probe yet,
`val_pack` is not built, the growth-trainability check is not a pytest test, and the
mixed-width (18×768 + 2×1024) model is not representable by a plain per-layer config.

### F10 — GLA status

`config.use_gla=true` only makes the **scalar per-head γ** learnable
(`modeling_retnet.py:99-103`). The `g_proj` output is used as a SiLU gate on the retention output,
not as a decay gate. Full GLA means a per-channel (or per-group) log-decay `g_t`, state update
`S_t = diag(exp(g_t)) S_{t-1} + k_t v_t^T`, and a chunkwise kernel that supports it; the scalar
closed-form in `retention_fast.py` does not. A function-preserving start is possible (gate
projection zero + bias = log γ_h). Throughput and quality benefit are unmeasured.

### F11 — what the earlier rescue plan did and did not do

`docs/02_续训恢复计划_220元.md` is a rigorous ¥187 plan on the same checkpoint, but it
**accepts the dead 338M** (it calls shrinking infeasible and never revives them), uses a
Chinese-heavy 4.65B mix, and its stated criterion is 3.2659. The present task adds the full-504M,
2k-context and GLA goals, so that plan can be reused for its cost model, stop rules and data
inventory, but not adopted as-is.

## 3. The questions the plan must answer

- **Q1 Revival.** Is reviving 338M parameters from (near-)random within ~5–6B tokens better than
  keeping the 166M live core and spending the same money on more tokens? What exact tensor-level
  surgery, initialisation scale, gating, LR and staging maximises the final held-out? What is the
  evidence (local 3070 step-loss, gradient audit, growth literature, scaling arithmetic)?
- **Q2 Context.** Which per-head γ schedule restores 2k, and how do you get there without a
  multi-nat loss spike that eats the budget? How is Δ_ctx measured and what threshold counts as
  "2k capable"?
- **Q3 Data.** With only 1.25B unique Chinese tokens, what mix/passes for 5–6B tokens? Is fresh
  data acquisition (CPU-priced instance, HF datasets, the 20k BPE) worth the wall-clock, and
  which sources? What is the exact packing/validation procedure?
- **Q4 Budget and gates.** Stage table in ¥, tokens and GPU-hours that sums to ≤¥250; numeric
  go/no-go gates with formulas; what minimal deliverable survives a failed gate.
- **Q5 GLA.** Full vs grouped vs input-dependent-scalar; kernel and throughput feasibility; a
  go/no-go rule that protects the main goal.
- **Q6 Success criteria and evaluation.** Exact primary/secondary metrics, evaluation protocol
  (chunkwise, 2048, 5-file + per-domain, by-position, Δ_ctx, chat-val), and the export gate.

## 4. Deliverable specification

`PLAN_v1.md` (then `PLAN_v2.md`, …) must contain, in this order:

0. Executive summary: the recommended plan in 10 lines, expected final numbers with uncertainty.
1. Diagnosis, with evidence pointers.
2. Target state and numeric success criteria (primary + secondary + stretch).
3. **Weight surgery spec**: every tensor family touched, the exact init/gate rule, why the
   forward is (or is not) preserved, the tests that fail if it is wrong.
4. γ / context plan with the transition schedule.
5. Data plan: mix table (tokens, unique tokens, passes, Chinese share), acquisition, packing,
   validation, eos audit.
6. Training plan: stages, steps, tokens, LR schedule, batch/seq/precision/compile/optimizer,
   checkpoints, resume semantics.
7. Budget table: per-stage ¥, tokens, GPU-h; arithmetic shown; total ≤¥250; contingency.
8. Gates and stop rules: numeric thresholds, measurement cadence, action on failure.
9. Risk register: probability × impact × mitigation × trigger.
10. GLA annex: design, kernel, tests, cost, go/no-go.
11. Local verification: what was actually executed on the 3070, exact commands, observed output.
12. Execution runbook: step-by-step commands, in order, from a cold off instance.
13. Rejected alternatives, with the arithmetic that rejects them.
14. Residual uncertainties and how the first hour of execution resolves them.

Every number must carry one of: `[measured]` (command + output), `[file]` (path:line),
`[derived]` (formula), `[assumption]` (with justification). No number without a tag.

## 5. File ownership (avoid write collisions)

| Owner | May write |
|---|---|
| Planner | `docs/plans/repair_v21/PLAN_v*.md`, `RESPONSE_*.md`, `CONSENSUS.md`, `scripts/repair/plan_*.py` |
| Reviewer A | `docs/plans/repair_v21/REVIEW_A_*.md`, `scripts/repair/verify_a_*.py` |
| Reviewer B | `docs/plans/repair_v21/REVIEW_B_*.md`, `scripts/repair/verify_b_*.py` |
| Lead | `BRIEF.md`, `evidence/**`, `FINAL_*.md`, `scripts/repair/common_*.py`, `scripts/repair/analyze_weights.py` |

Do not edit `20261024_Submit_pre-audit/**` or `20261024_verification/**`. Do not edit live
`retnet_hf/**`, `retnet/**`, `train.py`, `run_task.py` during planning — propose exact patches
(diff or file:line replacement) in the plan instead. Local experiments may copy code into
`scripts/repair/` or use `PYTHONPATH`.

## 6. Reviewer verdict format

Each review starts with one line: `VERDICT: APPROVE` / `APPROVE WITH CONDITIONS` / `REJECT`.
Then:
- **Blocking findings** (B1, B2, …): claim → evidence → why it changes the plan → required fix.
- **Corrections**: wrong numbers, with the re-derived value and arithmetic.
- **Independent calculations**: tables of anything you recomputed (budget, tokens, passes,
  capacity, loss deltas).
- **Non-blocking suggestions**.
- **What you verified yourself** (commands + outputs), and **what you could not verify**.

Approval is not politeness: a reviewer may only APPROVE when every blocking finding is resolved
in the current plan version or explicitly accepted by the Lead with a written reason.

## 7. Reference map

- `README.md` — model overview, the 78/82 zero-tensor note.
- `CANONICAL.md` — what is authoritative, checkpoint roles, dead routes.
- `docs/00_错误总表.md`, `docs/00F1_修复对照.md` — E01–E22 bug table and fixes.
- `docs/02_续训恢复计划_220元.md` — prior ¥220 rescue plan, cost model, gates.
- `docs/03_模型结构变更.md`, `docs/04_模型数学与损失.md` — architecture/maths.
- `docs/archive/restored-2026-10-24/31_v21训练报告.md`, `32_当前状态与接手须知.md`,
  `33_失败合集.md` — v21 results and failure record.
- `docs/archive/restored-2026-10-24/23_0.5B扩容方案.md` — growth design and measured step times.
- `retnet_hf/modeling_retnet.py` — model + `GrowthLayerNorm` + retention paths.
- `retnet_hf/retention_fast.py` — closed-form chunkwise scan.
- `retnet_hf/train.py`, `retnet_hf/plan.py`, `run_task.py`, `tasks/plan_ddp2.json` — training.
- `scripts/grow_500m.py` — the fixed growth recipe + trainability audit.
- `scripts/eval_holdout.py` — held-out evaluation (needs the two probes added).
- `Papers/03_Gated-Linear-Attention_2312.06635.pdf` — GLA.
