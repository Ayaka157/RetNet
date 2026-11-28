# 8K-METHOD — what to do, what not to do, and why

Status: Lead synthesis of the three independent research reports
([8K-ARCH](8K-ARCH.md), [8K-DATA-EVAL](8K-DATA-EVAL.md), [8K-REVIEW](8K-REVIEW.md)).
Date: 2026-11-12. No GPU/SSH/training has been run for this plan. Executable contract:
[`docs/PLAN-8k-2026-11.md`](../PLAN-8k-2026-11.md).

## Decision

**Conditional GO for a safe-first 8k long-document adaptation of v21.3-chat.**
**NO-GO for spending the whole ¥170 on the previous recipes** (plain long-doc LM at 8k, or answer-only
needle training). **Retrieval is a stretch after the safe gates, not the primary deliverable.**

Reasons, all measured in this project:

1. **v21.3 has no 8k memory path.** Its γ_max is 0.99869657: **0/440 heads** have weight ≥0.1 at 8k
   (need γ ≥ 0.99972). A calibrated frozen precondition is mandatory.
2. **v21.2 showed the LM lever works but the decay mechanism was destroyed.** 13k steps at 16k improved
   within-document long-tail by −0.69 nat, but the gain was uniform at 4k/8k/16k, two-arm effective
   context was flat (+0.0418→+0.0407), needle was chance, and plain-LM gradients pulled every calibrated
   γ down (0.99995→0.99958). Freezing γ is the direct fix; it was not present in v21.2.
3. **Answer-only retrieval failed catastrophically.** It produced template-perfect 1.0 needle accuracy
   but collapsed 2k criterion to 4.56/6.65 and made the two-arm metric negative. Supervising five answer
   tokens without sustained LM replay is a known-bad objective for this model.
4. **8k is a smaller, more honest target than 16k.** The 8k width needs γ ≥0.99972 (easier), the
   within-document pool is 274 M tokens rather than 166 M, and 8k by-position/two-arm metrics already
   exist. Functional retrieval at 0.5B within 10 GPU-hours remains unlikely (review P(success) ≈0.3).

## Selected method — A: frozen-decay 8k continuation + replay + repair

No architectural change for the primary route. Scalar γ keeps training (chunkwise) and serving
(recurrent/parallel) on the same function; GLA-S is training-only in this codebase and cannot serve chat.

1. **Base:** v21.3-chat, `checkpoints/posttrain/chat_main_v211_replay`, SHA
   `40a919bca43dfad776203af463598c79cd0f340b40c39a592995e518250fc54e`.
2. **Decay:** C1_8K = top-1 head/layer → max(γ, 0.99975), 20 heads, w(8192)=0.13. Freeze γ before the
   optimizer. If the step-0 2k criterion cost is >+0.02 nat, fall back to C0 and give up the 8k-decay
   claim (LM/adaptation claim only).
3. **Data:** 100,000 × 8,193 rows, 70/20/10 within-document long / pretrain replay / chat:
   - 70,000 sampled from 41,734 audited within-document 8k rows (274.0 M real tokens);
   - 20,000 random 8,193-token windows from `pretrain_v2`;
   - 10,000 sampled from the 65,446-row chat re-cut.
4. **Training:** 13,000 steps @ seq 8,192 × batch 4/GPU × 2 GPUs = 65,536 tokens/step =
   **0.852 B tokens**, LR 5e-6→1e-6, warmup 100, frozen γ, 1k-step monitor evals.
5. **Repair:** 1,000 steps @ 2k on `chat_replay_repair` (20% pretrain replay), LR 2e-6 constant,
   frozen γ — the same recipe that restored v21.3 from +0.108 to +0.0016 criterion regression.
6. **Serve:** scalar recurrent path at `context=8192`; no GLA; keep v21.3 serving until the new model
   passes the gates.

Expected: 8k within-doc long-tail improvement of roughly −0.2…−0.5 nat and no chat regression; two-arm
effective context may stay flat (v21.2 evidence); needles are diagnostic, not the release gate.

## Why not the alternatives as primary

- **GLA-S:** implemented but +14.7 % kernel cost and **chunkwise-only**; recurrent/parallel serving paths
  stay scalar, so a GLA export cannot serve the 8k chat demo without new decode work. Its marginal gain
  over frozen calibrated γ is unproven at 0.5B. Deferred until a probe shows decay is the binding lever.
- **LoRA/adapters:** no PEFT code in-tree and adapters cannot extend the memory horizon without a decay
  precondition; would add engineering for an uncertain gain.
- **Partial freezing:** useful fallback if chat is damaged, but not more capable than A.
- **Chunk/state capacity:** chunk size does not add a new memory path.
- **RAG:** complementary product feature, not in-model 8k context.
- **Full 3.3 B-token retrieval curriculum:** executable (data/PLAN document) but consumes essentially
  all of ¥170 with no reserve and a likely negative retrieval result. It is a **stretch**, not the safe
  deliverable.

## What would count as success

| Claim | Gate |
|---|---|
| 2k retention | 5-file criterion Δ vs seed ≤ **+0.03** (T2), ≤+0.02 T1 |
| 8k within-doc LM | 8k long-tail Δ vs seed ≤ **−0.15** (T2), ≤−0.25 T1 |
| Effective 8k context | 8k two-arm Δ_marginal gain ≥ **+0.02** (T2) and positive CI; +0.04 T1 |
| Chat retention | cap ≤10 %, unclosed ≤2 %, median 20–150; no worse than seed |
| Decay integrity | 20 heads with w(8192)≥0.1; only γ changed; frozen equality |
| Retrieval (optional stretch) | held-out-template needle acc ≥0.18, null Δ ≥+0.05, item_acc ≥0.01; 2k/chat retained |

If long-tail passes but two-arm does not, the honest release is **“8k long-document adaptation”**, not
“effective 8k context”. If 2k or chat fails, nothing is released and v21.3-chat stays serving.

## Open prerequisites before spending

1. Build/audit 8k data and mix (done locally: `data_cache/longctx8k`, `data_cache/8k/mix8k`; 4.74 GB).
2. Verify C1_8K step-0 cost ≤+0.02 and 8k throughput ≥1.45 it/s in P0.
3. Pre-register the 8k gates in `docs/EVAL.md`; parameterise `longctx_eval` needle endpoint for 8k if
   the optional stretch is attempted.
4. Fix `check_export_gamma.py` for a `--claim-context 8192` check (it currently only enforces ≥16384).
5. Stage seed/C1/data in a no-GPU session; hard-stop at 9.90 GPU-h / ¥168.

## Deferred

- GLA-S / input-dependent gates (needs recurrent serving path and a probe).
- Template-diverse retrieval stretch (needs new builder + evaluator; only after safe gates).
- 4k transition phase, 16k/32k extension, code/math work.


## P0 local measurement (2026-11-12) — scalar calibration is not enough

A CPU/GPU-only local probe measured the C1_8K step-0 cost and 8k baselines (no paid GPU):

- C1_8K at γ=0.99975: 2k criterion **2.61058**, Δ **+0.01922** (passes the +0.02 cost gate).
- 8k by-position/two-arm on the 120-window/80-window eval slice:
  - seed v21.3: long_tail **3.2432**, two-arm **+0.0491**
  - C1_8K: long_tail **3.2835** (worse by .0403), two-arm **+0.0088** (gain **−0.0403**)
- C1 at γ=0.9999 was worse again (two-arm **−0.0104** on 60 windows).

Installing the frozen decay therefore **does not improve effective 8k** at step 0, and v21.2’s
LM-only training did not fix two-arm. The scalar route can support a **long-document adaptation**
claim, not an effective-context claim. It is retained as a fallback, not the primary route.

## Revised primary — GLA-S input-dependent decay + core/gate training

The architecture-appropriate lever is the existing GLA-S branch:

- Convert C1_8K to `base_8k_c1_gla8`: rank 8, all 20 layers, **+229,240 gate parameters**;
  function-preserving init; measured max|Δlogits| = **1.2e-5** against the scalar reference.
- Training plumbing was exercised locally: a tiny GLA model trained one step on CPU with frozen γ, separate gate/core LRs, GateStatCheck and a clean export; this required fixing transformers 4.57 optimizer-helper/callback compatibility in the GLA path.
- Full-model GLA 8k serving smoke: an 8,191-token prompt generated one token successfully on the local 3070 via chunkwise prefill + recurrent decode.
- Native serving support was implemented: chunkwise prefill (padded kernel), recurrent decode with the
  same gates; chunkwise/recurrent parity is **≈3e-7**, and full-model generation was exercised on the
  local 3070. `play_v2` and the play server now pin gates fp32 after the bf16 cast.
- Training: 13k steps at 8k on the same 70/20/10 mix, gates at 2e-4 and core at 5e-6; then a 1k-step
  2k repair with gate 1e-4 / core 2e-6. Gate params are tiny; the cost is the GLA kernel (+~15%).
- Cost: P0 .30 + GLA 2.87 + repair .27 + gates .25 + export .10 + staging .04 + reserve .50
  = **4.33 GPU-h / ~¥72.4**, within ¥170.
- Gate remains the same: 2k Δ≤+0.03, 8k long_tail Δ≤−0.15, 8k two-arm gain≥+0.02, chat. If GLA does
  not improve two-arm, report the negative; do not call scalar LM-only “effective 8k”.
- Full 0.5B GLA training smoke on the local 3070: one 2,048-token step with frozen γ, fp32 gates,
  gate/core LRs, AdamW-8bit and gradient checkpointing completed in **4.59 s**, then exported cleanly
  (425 keys). This validates the actual model/training path, not 8k ability.
