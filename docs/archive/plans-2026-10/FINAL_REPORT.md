# FINAL REPORT — repair_v21 + long-context Tier 0 (session 2026-10-27/28)

Machine `autodl2` (2× RTX PRO 6000 96 GB, ¥13.97/h) **stopped 2026-10-28 04:20**. Everything below was
measured; the raw logs/JSONL are pulled to `archive/20261028_longctx_pull/` and remain on the instance
data disk (`/root/autodl-tmp/RetNet/checkpoints/`).

## 1. Repair of `v21_export` — DELIVERED (main goal met)

| item | result |
|---|---|
| held-out 5-file criterion | baseline **3.5027** → **2.4885** (−1.014 nats); T1 target ≤2.85 **met** |
| per-file | 3.8609→2.8187 · 2.8393→1.6407 · 3.5005→2.6485 · 2.7466→2.2485 · 3.7320→2.3742 |
| chat-val | **2.2573** (chat export) vs C-end 3.1064 — T1 ≤2.46 and stretch ≤2.30 met |
| liveness | **504,179,896 / 504,179,896 = 100 %** non-zero at C-end; revival trained every parameter |
| context 2k | C-min PASS (Δ_ablate +0.2105, Δ_marginal +0.0211); C-T1 not met (as planned) |
| exports | 365 clean keys, 0 `_orig_mod.`, `from_pretrained` loads, finite loss |
| gates | P0 baseline/identity/slab/preflight all at plan values; P0.5 gap −0.0351 → GO revive-first; G1 2.7270; G2 2.5209; G3 2.4885; G4 chat 2.5898 (+0.1013 vs C-end → chat labelled variant) |

Incidents found and fixed (all documented in `docs/plans/repair_v21/P0_EVIDENCE.md`, `CODE_BASE.md`):
slab-audit gradient timing, freeze gradient timing, **fused-CE wrong backward** (root cause of all early
divergence), plus three long-context evaluator bugs.

## 2. Long-context Tier 0 (16 k) — EXECUTED, T2 PARTIAL

13,000 steps = 0.852 B tokens at seq 16,384 (A1 long docs 7,000 → A2 mixed 4,500 → A3 chat 1,500),
1.66 it/s; γ-calibrated C1 base; export `checkpoints/longctx_16k` verified.

| metric | baseline | final | gate | result |
|---|---|---|---|---|
| 2 k criterion | 2.4885 | 2.5524 | T2 ≤ +0.10 | **PASS** (+0.0639); T1 (+0.05) fail |
| 16 k within-doc long-tail | 3.2841 | **2.5942** | T2 ≤ −0.20 | **PASS** (−0.690; T1 −0.30 also) |
| needle @16 k (120/depth, eval) | 0.1000 | 0.0978 | T2 Δ≥+0.10 & abs≥0.18 | **FAIL** (chance) |
| two-arm Δ_marginal_long @16 k | +0.0418 | +0.0407 | T2 ≥ +0.03 | PASS absolute, no gain |
| γ-revert control | — | long-tail 2.6036 vs 2.5942 | — | calibration ≈0.01 nat only |
| 32 k zero-shot | not trained | long-tail 3.0214, slope +0.231 | report only | degraded |

**Honest verdict:** the long-context phase improves long-range *language modelling* substantially
(−0.69 nat at 16 k, 4 k and 8 k alike) with an acceptable +0.064 regression at 2 k, but **does not
increase functional retrieval at 16 k** (needle stays at chance). The plan's registered success (T2)
is therefore **not fully met**. The γ-calibration hypothesis is falsified as the driver: reversing the
calibrated γ changes the result by ≈0.01 nat; training on long documents did the work. 32 k remains a
goal for a funded follow-up with a retrieval-oriented objective.
G2/G3 intermediate checkpoint gates could not be recomputed (checkpoints pruned by `save_total_limit=4`);
in-run monitor was flat (no S2 trigger) and the final G4 numbers stand.

## 3. GLA-S — NOT RUN (documented budget decision O3)

The actual balance (¥144.50 after recharge) could not fund both the GLA ladder and the user-requested
long-context phase. Per `docs/plans/long_context/DECISION.md`, GLA-S training was deferred; conversion +
GC0 identity checks were contingent on post-repair balance ≥¥80 (it was ≈¥70). No GLA spend occurred.

## 4. Budget (actual)

- Balance ¥144.50 at 2026-10-27 20:07 (user screenshot; price ¥13.97/h confirmed).
- Machine stopped 04:20 → ≈8.2 h of the new clone's remaining billing after that point ≈ **¥114**;
  **balance ≈ ¥30 left** (reserve intact, better than the ¥10 target).
- Repair + long-context phases both inside the §6.3 cap rule (G0.0 cap ¥60 for the long-context phase).

## 5. Where things are

- Plans/reviews/results: `docs/plans/repair_v21/{PLAN,RESULT,P0_EVIDENCE,CODE_BASE,RUN_STATE}.md`,
  `docs/plans/long_context/{PLAN_v2,SUMMARY,DECISION,REVIEW-A,REVIEW-B,RESULT,EXECUTION_STATE}.md`.
- Code: `retnet_hf/{train,modeling_retnet,plan}.py` (+ GLA files), `scripts/longctx/*`, `scripts/repair/*`;
  instance `pytest 84/84`.
- Models (on the stopped instance data disk, download via AutoDL console or 无卡 mode):
  `checkpoints/longctx_16k`, `checkpoints/retnet_500m_repair_heldout` (headline), `checkpoints/retnet_500m_repair_chat`.
- Local artifact bundle: `archive/20261028_longctx_pull/lc_artifacts.tgz` (logs, JSONL, plans; models are
  too large to pull over this link — a 2.5-min test transferred 0 MB).

## 6. Open items / recommended next steps

1. **GLA-S**: run R1 50 M → R2 100 M when funded (~¥6–10), conversion + GC0 checks first.
2. **16 k retrieval**: the needle failure needs a retrieval-oriented objective (needle/passkey-style
   training or an attention-like selection mechanism) — plain long-document LM is not sufficient at 0.5 B.
3. **32 k**: only after 16 k retrieval is demonstrated; needs ≥Tier 1 budget.
4. Chat product model = `retnet_500m_repair_chat` (chat-val 2.2573); the long-context chat tail is worse.
5. Pull the three model dirs from the instance when convenient (no-GPU mode ¥0.1/h).

---

## Addendum (2026-10-28 07:25): retrieval pilot + play service

### Retrieval pilot (1,500 steps, longctx_16k → needle packs)

- Data: 2,000 × 16,385 within-document rows, one needle per row (depth 0.1/0.5/0.9, exact evaluator
  template), query+5-digit answer at the end; wcode = 0.1 for context, 1.0 for needle/answer.
- Run: 1,500 steps = 98.3 M tokens from `longctx_16k`, lr 5e-6→1e-6, 16 k seq, compiled, 21:59 wall.
- No forgetting: natural `val_16k_flat` eval 2.3698 → 2.3748 (+0.005 over the run).
- Teacher-forced probe (200 fixed dev-slice rows): digit_acc 0.107 → 0.111 → 0.111 at steps 500/1000/1500;
  **item_acc 0.000** (never all 5 digits right).
- Official evaluator (eval-slice holdout docs, 120/depth): 16 k pooled digit_acc **0.1402**, **null arm
  0.1343** → the apparent +0.04 over the 0.1000 baseline is mostly an answer-digit bias, **not retrieval**
  (Δ vs null ≈ +0.006); 8 k 0.1394. Natural criterion 2.5496, bypos 16 k long-tail 2.5667.
- Verdict: 1,500 steps of needle-style fine-tuning do **not** create retrieval in this model; the
  null-arm comparison is the honest metric. A real retrieval objective needs much more data/steps and
  probably architectural help — not funded by the remaining balance (~¥18).

### Play service (local RTX 3070, best chat checkpoint)

- Model: `checkpoints/retnet_500m_repair_chat` (chat-val **2.2573**, 504,179,896 params, 100 % non-zero).
- Backend: `serve/retnet_play_server.py` via `serve/start_play.ps1`, port 8077, dtype bf16, context 2048.
- Local: `http://127.0.0.1:8077/play/`; public: `https://retnet.ayaka157.icu/play/` (tunnel connector
  registered). Health verified on both; a 48-token chat request returned 200 with 46 delta events
  (17.6 tok/s during the think block).
- Start/stop: `.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat` / `-Status` / `-Stop`.
- AutoDL instance was shut down after the pilot (GPU idle) to protect the remaining balance; the three
  model exports + needle_run remain on its data disk.
