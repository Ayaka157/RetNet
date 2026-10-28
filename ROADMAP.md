# ROADMAP

Status: 2026-10-28. This is the current plan, not a wish list. Every item states what would be needed,
an honest budget, and the gate that decides success. Numbers quoted as "done" are measured; estimates
are labelled as such.

Current position: v21.1 (headline), v21.1-chat (served), v21.2 (16k long-context export) are delivered;
the 16k retrieval question is open and the current balance does not fund another training round.

## Where training runs (AutoDL mainline)

Training happens on **rented AutoDL GPU instances**, not on the local workstation. The canonical
workflow: build tokens/data (CPU, local/instance) → rent an instance and stage packs/code/base model →
`run_task.py --config tasks/<run>.json` → evaluate gates and export on the instance → pull checkpoints
and the small log set → stop the instance → serve the chat model locally. The local RTX 3070 is
dev/inference/serve only. Every "what would be needed" below assumes this workflow and the prices in the
table.

| Hardware | Price | Use in the mainline |
| --- | --- | --- |
| 2 × RTX PRO 6000 Blackwell 96 GB | ¥13.97 /h | mainline training runs (repair, long-context) |
| 1 × RTX PRO 6000 96 GB | ¥6.98 /h | smaller single-card runs (not rented so far) |
| 1 × RTX 3090 24 GB | ¥1.48 /h | probes/small experiments (not rented so far) |
| RTX 3070 8 GB (local) | free | dev, tests, serving the play UI |
| RTX 4090 Laptop (local) | free | local training/eval via SSH (not part of the mainline runs) |
| No-GPU instance | ¥0.10 /h | uploads/transfers only; 0.5 CPU core — never tokenise/train there |

## Done (measured)

| Milestone | Artifact | Number | Evidence |
| --- | --- | --- | --- |
| 0.5B pretraining `v15b` (3 epochs on `chat_pack_v13`) | legacy `retnet_500m_v15b_ep3`, published to HF | val loss 2.6358 → **1.9459** | archived lineage notes (`docs/archive/restored-2026-10-24/12_训练状态盘点.md`) |
| `v21` new-corpus pretraining (159,857 steps, 10.23 B tokens, 9.81 B unique) | `retnet_500m_v21_export` (v21.0) | best **2.8471** at 17.5k, final **3.5027** (catastrophic forgetting) | `docs/archive/plans-2026-10/repair_v21/PLAN.md` §1 |
| Repair R1/R2, 81,000 steps (heal 14k + main 40k + anneal 22k + chat 5k) | **v21.1** `retnet_500m_repair_heldout`, **v21.1-chat** `retnet_500m_repair_chat` | criterion **2.4885** (−1.014), **100 % live params**, chat-val **2.2573** | `docs/archive/plans-2026-10/repair_v21/RESULT.md` |
| Long-context Tier 0, 13,000 steps @16k | **v21.2** `longctx_16k` | 2k **2.5524**; 16k long-tail **2.5942** (−0.690); needle **0.0978 ≈ chance** (T2 partial) | `docs/archive/plans-2026-10/long_context/RESULT.md` |
| Retrieval pilot, 1,500 steps @16k | `needle_run` (not a release) | official needle 0.1402 vs null **0.1343**; `item_acc` 0 → **negative result** | `docs/archive/plans-2026-10/FINAL_REPORT.md` addendum |
| Chat UI + local/public serving | `serve/` (serve v2) | live at `127.0.0.1:8077/play/` and `https://retnet.ayaka157.icu/play/`; 25.5 tok/s last logged | `docs/DEPLOY.md`; `/play/api/health` |

## Next — in priority order

### 1. Concise-answer SFT / DPO for chat UX

**Problem.** chat-val is 2.2573 (T1 and stretch met), but the model still writes long `<think>` blocks
and long replies; the configured default is 384 new tokens and truncation is a known failure mode. The
repair round never trained for brevity — it trained for held-out loss.

**What would be needed.**
- Build a concise-reply dataset: rewrite/condense a slice of `chat_pack_v13` replies (local, CPU), filter
  by length and closure rate (`</think>` closure, EOS presence), keep the existing wcode scheme.
- SFT: ~5,000–10,000 steps at 2k from v21.1-chat (0.33–0.65 B tokens), lr ≈1e-5 → 1e-6, same
  DDP/bf16/chunkwise stack.
- Optional DPO on preference pairs (concise chosen vs verbose rejected) if SFT alone does not move
  length enough.
- Gates: chat-val must stay ≤2.26 (no regression); median reply length and truncation rate measured on
  the bench prompts; held-out criterion must not regress more than +0.05.

**Rough budget.** Data build free and local; 10k steps ≈ 2 h on 2× PRO 6000 ≈ **¥28** training + ≈¥10
eval/staging → **≈¥40**. DPO roughly the same. **≈¥40–80 total**, plus one day of engineering.

### 2. Retrieval-objective training at 16k

**Problem.** The Tier-0 result is clear: long-document LM does not create retrieval at 0.5 B. The
1,500-step pilot moved `item_acc` from 0 to 0; its apparent needle gain (0.1402 vs 0.1000 baseline) was
digit bias, exposed by the null arm at 0.1343.

**What would be needed.**
- ≥10× the pilot data: ≥20k needle rows across more documents, multiple needles per sequence, varied
  query templates and answer formats; a held-out eval slice and a mandatory null arm in every report.
- 20k–50k steps @16k from v21.2 (1.3–3.3 B tokens), with intermediate null-arm gates every ~5k steps.
- If plain data scaling plateaus, architectural help is required — e.g. a trained selection/gate
  mechanism (the GLA-S files already exist as an unfinished option).
- Gates: null-arm delta ≥ +0.02 and `item_acc` ≥ 0.2 before claiming retrieval; 2k criterion must stay
  within +0.10.

**Rough budget.** 20k steps ≈ 3.6 h ≈ **¥50**; 50k steps ≈ 9 h ≈ **¥126**; add 30–50 % for repeats,
evaluation and a failed attempt → **≈¥150–250**. Not fundable from the current balance; requires a
recharge decision.

### 3. 16k serving endpoint

**Problem.** v21.2 exists but is not served: the play service still runs v21.1-chat at context 2048.

**What would be needed.**
- Measure 16k prefill/decode memory and latency on the local RTX 3070 (recurrent decode state is
  O(1) per layer, but the chunkwise prefill at 16k is the cost).
- Add a context selector / model switch to `serve/` (the server already takes `--model_dir`,
  `--context`); keep 2048 as the default for chat quality.
- Decide the UX disclaimer: v21.2's chat-val is 2.6193, worse than the product model 2.2573.

**Rough budget.** **¥0 rental** (local GPU); ≈0.5–1 engineering day. Risk: 3070 may be too slow for
16k prefill — measure before promising an endpoint.

### 4. Optional GLA-S (architecture probe)

**Status.** Not trained. Deferred on 2026-10-28 because the Tier-0 long-context phase took the remaining
budget (documented decision `docs/archive/plans-2026-10/long_context/DECISION.md`).

**What would be needed.** Convert the C-end checkpoint (`scripts/repair/gla_convert.py --rank 8`), pass
GC0a/b/c identity checks, then R1 50 M → R2 100 M steps, adopting only if GC2–GC5 pass. This is an
additional goal, not a fix for a known defect.

**Rough budget.** Conversion + identity checks **≈¥2.5**; R1 50 M **≈¥5.9**; R2 100 M **≈¥9.5**;
R3 150 M **≈¥12.3** — **≈¥5–15** for the useful first two rungs.

## Explicit non-goals for now

- **32k training.** Not trained in Tier 0; zero-shot 32k is degraded (long-tail 3.0214, slope +0.231).
  It needs Tier 1+ money and, more importantly, a demonstrated 16k retrieval result first.
- **Pretraining from scratch / 20× Chinchilla.** The current model is ~2.5 Chinese passes past its
  balanced corpus; more data needs a new corpus and a much larger budget.
- **Full RLHF / DPO pipeline, multi-user or production serving.** The play service is a demo: one
  worker, one generation at a time, no accounts, no billing.
- **General assistant capability at 0.5 B.** Factual recall, arithmetic, code and structured output are
  near zero on bench v3; that is a scale/data result, not a tuning gap.
- **A second architecture / MoE / larger model.** Not without a funded decision and a new plan round.
