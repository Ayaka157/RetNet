# PLAN_v2 — long-context phase: 2 k → 16 k on the repaired RetNet-0.5B

> **Status:** v2 for Lead sign-off. Supersedes `PLAN_v1.md` (kept intact). Two independent reviews were
> integrated: `REVIEW-A.md` (numerical; APPROVE-WITH-FINDINGS) and `REVIEW-B.md` (systems;
> APPROVE-WITH-FINDINGS). Every blocker/major/minor finding is mapped to its v2 fix in §0.1.
> Planner `planner-next`, 2026-10-27 ~21:0x Asia/Shanghai. **No cloud spend; no training/eval was run
> for this document.** GPU numbers are repo measurements (cited) or labelled assumptions measured in P0.
>
> **Inputs:** `docs/plans/repair_v21/*`, `evidence/LEAD_MEASUREMENTS.md`,
> `docs/archive/restored-2026-10-24/{11,30–34}_*.md`, the working tree at commit
> `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb` + repair patches, and local read-only measurements
> (Appendix A). **Write scope:** `docs/plans/long_context/` only. No `retnet_hf/` change needed.
>
> **Budget authority:** AutoDL balance **¥144.50 at 20:07 on 2026-10-27** (user-confirmed; the older
> ¥267.76 figure is obsolete), price **¥13.97/h**. Repair completion (R2 + exports ≈01:40) consumes
> ≈¥70 → **Tier 0 = ¥70 with a ¥10 reserve**, `spend cap ¥60`.

## 0.1 Review integration — every finding and where it is fixed in v2

| finding (reviewer) | v2 fix |
|---|---|
| **B1 (B)** flat long-doc stream → 16 k windows straddle documents | **§3.2–3.3**: long-doc training data is now **packed, window-aligned per document** — each document ≥16,385 tokens is split into rows of 16,385 tokens starting at the document start (last row padded with eos/`wcode=0`); A1/A2 are `mode:"packed"` row packs. **A1 = 90 % L1 rows / 10 % replay; A2 = 60 % / 40 %** (gate at G0.1 prints the single-document window fraction: 90 % / 60 %). L2 docs (4–16 k) are **not** used in Tier 0 (they cannot fill a 16 k window); replay stays flat inside packed rows. |
| **B2 (B)** γ calibration measured in bf16 vs fp32 training | **§8.0**: every evaluator loads bf16 weights then **reloads `blocks.*.msr.gamma` as fp32 from `model.safetensors` and pins it** (the `reload_gates_fp32` pattern; assert γ == manifest values) before `.to(device)`; `calibrate_gamma.py` asserts `use_gla=true`; G0/G1 record the training model's γ dtype (fp32, `from_pretrained` without dtype) and the evaluator's pinned dtype. |
| **B1 (A)** §6.3 trim rows exceed training money at bucket floors | **§6.3**: trim rows use the **affordable counts computed at each bucket floor** (13,000 / 12,000 / 11,100 / 10,100), each ≤ the ¥40.72 training line; 1.60-it/s-baseline sensitivity stated. |
| **B2 (A)** leak check omits replay corpora | **§3.4**: G0.1 adds a **64-gram/minhash overlap check** between `val_docs` and (a) `pretrain_v2` train shards (sampled 300 M tokens), (b) the 10 skypile shards used by R2, (c) chat packs; report overlap %, exclude overlapping hold-out docs if >20 % containment, and report the residual bias. |
| **B3 (A)** chat16k row arithmetic | **§3.3**: explicit contract `(32,724 × 16,385)` = 536,182,740 tokens, drop 21,714 (0.004 %); audit asserts `rows×16,385 == valid−dropped` and reply share 66.93 % (≥55 % gate). |
| **M1 (A)** needle underpowered / no endpoint | **§8.2**: **120 items/depth at every gate**, one pre-registered primary endpoint (**16 k digit accuracy, pooled over the 3 depths and equal-weight languages, eval slice, paired 95 % CI must exclude 0**), Holm for secondary cells, null arm kept; document-cluster bootstrap for by-position. |
| **M2 (A) / M5 (B)** candidate selection on the eval holdout | **§3.2–3.4 + §4.2**: hold-out is split by a second hash into **dev 40 % / eval 60 %**; candidate choice uses **step-0 2 k cost only (dev)**; gates use the eval slice, touched at G3/G4 (P0 measures the paired baseline). |
| **M3 (A)** 2 k regression defined twice | **§4.5**: both quantities are pre-registered and shown separately: **total vs C-end ≤ +0.10 (T2)/+0.05 (T1)** and **incremental vs calibrated base G1 ≤ +0.05/+0.02**; the calibration cost (C-end→G1) is the separate G1.3 number. |
| **M4 (A)** S2/recovery watch references an unmeasured metric | **§4.5 S2**: the in-run monitor is the 100-row/1.64 M-token `val_16k_flat` pack; S2 fires on **two consecutive monitor evals** +0.10 above the step-1,000 value, then runs an **offline dev-slice 2 k criterion** and stops if it is > C-end + 0.15. |
| **M5 (A)** no γ-calibration control | **§4.5 G4 + §8.2(g)**: **zero-GPU γ-revert diagnostic** at G4 — final weights, calibrated γ reverted to C-end values, re-run 16 k by-position + 120 needles; Δ = calibration contribution, reported in the result table. P0 also prints `n_changed` per candidate (M5 expects **C1** to win because the C-end already has heads at γ≈1.0). |
| **M6 (A)** probabilities optimistic | **§4.6**: **T2 is the registered success criterion, T1 is stretch**; P(T2) 0.60–0.70, P(T1) 0.35–0.45, derived from the measured γ1/γ2 costs and the 2.8-pass data budget; result table decomposes "window processed / long memory used / calibration effect". |
| **E1 (A)** "G2 9/440 heads" misattributed | **§1.1/§2.2**: the 9-head statistic is **G1 (step 14,000)**; the **C-end γ distribution is measured at P0** (audit), and the candidate table marks "C-end: audited at P0". Chat-val at C-end is unmeasured (v21 pre-SFT 4.546 is the only anchor). |
| **M1 (B)** calibration assert 364 keys | **§4.2/B.2**: 365 keys = **20 γ + 345 others**; assert only the 20 γ tensors changed. |
| **M2 (B)** val/chat file contracts | **§3.2–3.3**: exact names/shapes/dtypes: `val_16k_flat/{val.ids.npy (100,16385) int16, val.wcode.npy same uint8}`; `chat16k/{train.ids.npy (32724,16385) int16, train.wcode.npy same uint8}`; probe plan uses the same contract; add to `audit` and `--dry`. |
| **M3 (B)** eval-batch accounting | **§2.3/§6**: `--eval_batches` is **a dead flag** (only parsed, `train.py:543`; never used) → in-run eval covers the **whole val dir**. Tier 0 therefore uses a purpose-built **100-row monitor pack** (1.64 M tokens = 2.5 % of a 1,000-step interval) and keeps `eval_steps=1,000`. |
| **M4 (B)** probe `save_steps=0` | **§4.3**: probe plans use `save_steps=1,000,000` sentinel and `save_total_limit=1`; G0.2 includes `--dry` + a 3-step smoke that must write no checkpoint. |
| **M5 (B)** 16 k ctx-ablation is a proxy | **§8.2(d)**: gates use a **within-document two-arm marginal** implemented in `longctx_eval`; the `plan_eval` flat-window version is reported as a labelled proxy only. |
| **M6 (B)** budget basis | **§6.1/G0.0**: the authoritative balance is ¥144.50; **G0.0** re-reads the meter after repair's final bill and enforces `spend cap = min(60, R−10)`; the ¥60 cap is armed only after repair's G3/G4 are billed. |
| **M7 (B)** chat re-slice semantics | **§3.3**: per-token `wcode` preserved across junctions; window may start mid-prompt; achieved reply share 66.93 % (gate ≥55 %), printed by `audit`. |
| **A minor budget** staging/P0 rows | **§6.2**: staging is now **GPU-instance time** (O4): 15 min = ¥3.49; P0 baseline matrix raised to 0.30 h = ¥4.19 (4 candidate loads + the full suite); all rows reconcile in one table. |
| **A data minor** A.2/A.3 refresh; pretrain_v2 = minus skypile | **Appendix A.2/A.3**: refreshed measured byte counts and doc counts; replay pool stated explicitly as **`pretrain_v2` excluding skypile = 2,307,246,540 tokens**. |
| **A minor** by-position window clustering / gutenberg | **§8.2(b)**: per-document aggregation first, then document-cluster bootstrap CI; per-source available-n printed; sources with <10 windows pooled. |
| **A minor** Δ_marginal arm pair | **§8.2(d)**: arm pair defined explicitly (512-token arm vs S−256 arm, both within-document), P0 records its baseline before it can gate. |
| **A minor** 1.60 it/s sensitivity | **§6.3**: if the *2 k* steady rate is 1.60 (not 1.66), the 0.85× projection falls to 1.36 it/s → the 1.25–1.35 trim row (12,000 steps) applies; S4 fires ≈300 steps early. |

## 0. Lead decisions (final, 2026-10-27) — binding on this plan

- **O1:** base = **C-end held-out export** `checkpoints/retnet_500m_repair_heldout`.
- **O2:** keep the **A3 16 k chat tail** (1,500 steps, ¥4.5).
- **O3:** **no GLA-S training rung** from Tier 0. Only the cheap conversion+GC0a/b/c identity checks
  (**¥2–3**) at G4 **if** the meter after repair leaves **≥¥80**; otherwise no GLA spend. Deduction rule
  §6.4.
- **O4:** **no no-GPU staging** (AutoDL 无卡 CPU quota `cpu.max = 50000 100000` = 0.5 core). Staging and
  the instance-side build are **GPU-instance time**, budgeted at ¥3.5–4.0 for ~15 min (upload is only
  0.44 GB now; local build is free).
- **O5:** **publishable-clean pool = Wikimedia + Gutenberg only** (353.0 M in ≥4 k docs, 166.4 M in
  ≥16 k docs, measured). `scholar_novels`/`moegirlpedia` are excluded from the published-export lineage;
  they may be added later under a research-only label.
- **O6:** Tier-1 order **a → b → c** (finish 16 k, then 32 k pilot, then B1 chat restore).

---

## 0. Executive summary (ten lines)

1. **Route: variant A — long-context continued pretraining at 16 k — from the repaired C-end model,
   with the γ calibration, a 90/10→60/40 long-doc/replay curriculum and a 1,500-step 16 k chat tail
   (B0).** Post-training beyond B0 and GLA-S are deferred (§1, O1–O6).
2. **The blocker is decay, not data or FLOPs.** At **G1** (step 14,000) only 9/440 heads have γ ≥ 0.999,
   and a 16 k-old token contributes `γ^16384 ≈ 1e-7` to such a head; the C-end distribution is measured
   at P0. P0 calibrates a small set of heads (top-1/2 per layer) to **γ ≈ 0.9999–0.99995**, chosen on the
   **step-0 2 k cost** with a hard ≤ +0.10 gate, and reports the **zero-GPU γ-revert control** at G4.
3. **The training data is now within-document.** The publishable-clean pool is **353.0 M tokens in
   27,266 docs ≥4 k, and 166.4 M in 4,531 docs ≥16 k**. Each ≥16 k document becomes **window-aligned
   rows of 16,385 tokens starting at the document start** (pad tail with `wcode=0`), so **90 % of A1
   and 60 % of A2 windows are single-document**; the audit prints the fraction. L2 (4–16 k, 183.0 M) is
   not used in Tier 0.
4. **Tier 0 trains 13,000 steps = 0.852 B tokens** at tokens/step 65,536 (batch 2/GPU × 16,384 × 2),
   A1 7,000 / A2 4,500 / A3 1,500, at the measured 1.66 it/s × 0.85 → **≈2.8 h of GPU time**.
5. **Budget: training ¥38.62 + non-training ¥19.28 = ¥57.90 committed, ¥2.10 contingency, ¥10.00
   reserve** of the ¥70 (§6). The staging/build is GPU-instance time (O4). The balance and the ¥60 cap
   are re-checked at **G0.0** after repair's final bill.
6. **The data budget is the honest constraint:** 0.852 B training tokens with a 90/60 long-share gives
   **2.8 passes over a 209.9 M-slot L1 row pool** (real tokens 163.3 M, pad 22 %). Above 4 passes the
   plan stops; Tier 1 is gated on a **wikisource re-pull** adding ≥0.6 B new ≥16 k tokens.
7. **Primary gates:** 2 k criterion regression **total vs C-end ≤ +0.10 (T2)/+0.05 (T1)** and
   **incremental vs calibrated G1 ≤ +0.05/+0.02**; 16 k within-doc long-tail by-position loss
   **≤ −0.20 (T2)/−0.30 (T1)**; **needle digit accuracy at 16 k (120 items/depth, pooled endpoint)**
   **Δ ≥ +0.10 and ≥0.18 absolute (T2)**, T1 Δ ≥ +0.15 and ≥0.22; **T2 is the registered success**,
   T1 is stretch (P(T2) 0.60–0.70, P(T1) 0.35–0.45).
8. **Eval integrity:** all evaluators pin **γ fp32** (training is fp32); the 2 % hold-out is split into
   **dev 40 % / eval 60 %** — candidate selection on dev + step-0 cost only; gates on eval, touched once
   at G3/G4; leak check covers the **replay corpora** too (64-gram/minhash).
9. **32 k is not trained in Tier 0** (zero-shot window-processing + needle probe only). Tier 1 (+¥100)
   buys a 0.3 B 32 k pilot plus 16 k → 2.3 B (gated on the re-pull); Tier 2 (+¥250) the 4.0 B/2.0 B
   envelope + B2. Tiers are specified, **unfunded**.
10. **The plan ends with** (§13): the execution timeline anchored at repair exports (~01:40), a single
    **go/no-go line**, and the **exact first-60-minutes command sequence (≤¥8)** through the rate gate.

---

## 1. Decision analysis (route confirmed; unchanged by review)

### 1.1 State inherited (measured)

| item | value | source |
|---|---|---|
| base checkpoint (O1) | `retnet_500m_repair_heldout` = R2 `checkpoint-22000` (post-anneal, pre-chat) | `RESULT.md` |
| 5-file 2 k criterion | **2.5209** at G2 (baseline 3.5027); G3/G4 pending | `RESULT.md`/`RUN_STATE.md` |
| liveness | 504,179,896 non-zero; γ no longer weight-decayed | `RUN_STATE.md` |
| γ at **G1** | p50 0.9613, p95 0.9970, max 1.0; **9/440 ≥0.999**; 118 ≥0.99 | `RUN_STATE.md` (G1, 13:07–13:30) |
| γ in `v21_export` | p50 0.5660, max 0.9989, **0 ≥0.999** | [measured] Appendix A.1 |
| context at G2 | `Δ_ablate +0.2075`, **`Δ_marginal +0.0202`** (effective context ≈256–512) | `RESULT.md` |
| chat | D target ≤2.46; C-end chat-val **unmeasured** (v21 pre-SFT 4.546 is the only anchor) | `PLAN.md`; `docs/31` |
| throughput | **108,760 tok/s** = 1.66 it/s × 65,536; ¥13.97/h | `RUN_STATE.md` 10:27 |
| instance data | pretrain_v2, chat packs, val_pack, repair exports; **no literature/a_grade raw** | `instance_phase1_evidence.log` |

### 1.2 Why continued pretraining, not post-training (condensed; full argument in v1 §1)

- **Capacity argument:** RetNet's only memory is `γ^Δ` (no position table; rotation is relative).
  Post-training at 2 k never optimises positions >2 k, so no gradient reaches long-range weights/γ.
  A chat-only round spends the ¥70 on a distribution repair just covered (0.328 B) and leaves the
  explicit goal untouched.
- **Data argument:** no long-context instruction corpus exists locally; the only genuine long text is
  prose (the O5 clean pool). A 16 k "SFT" without A would be re-cut chat — a weaker version of A3.
- **Budget argument:** Tier 0 is ~4.3 GPU-hours; A (context) + B0 (tail) is the only sequencing that
  uses them on the stated objective. GLA-S is a 2 k pilot (O3 defers it).
- **Evidence against cheap alternatives:** global γ reset +1.60 nat (`PLAN.md` §11.6);
  a +2 % decay raise costs +0.177 nat and flips `Δ_ctx` negative (`LEAD_MEASUREMENTS` §3); the repair's
  own context goal was deferred and left "partial" (`FINAL_DECISION.md`).

### 1.3 What would change the decision

- G3/G4 repair result much worse than a ≤2.85-class base, or a broken C-end export → re-plan with Lead.
- P0 rate gate <1.05 it/s → 8 k fallback (§6.3); <¥60 remaining at G0.0 → Tier-0-mini or no run.
- O5 pool must be *both* publishable-clean and large enough: if the re-pull cannot be done in Tier 1,
  Tier 1's 16 k extension is capped at ~5,000 steps (4-pass limit), and the plan says so.

---

## 2. Technical route

### 2.1 Decay is the memory; 16 k/32 k requirements

Position enters only via the relative rotation (`modeling_retnet.py:166-190`) and `γ^Δ`
(`retention_fast.py:121-171`). A token Δ back contributes `w(Δ)=γ^Δ`; half-life `H=ln0.5/lnγ`;
span `1/(1−γ)`. **16 k needs γ ≥ 0.99986 for w≥0.1, γ ≥ 0.99994 for w≥0.4; 32 k needs
γ ≥ 0.99993 / 0.99997.** The chunkwise kernel accepts any `L % 128 == 0` (`retention_fast.py:103`);
16,384 = 128 chunks, 32,768 = 256 chunks. No model code changes.

### 2.2 γ half-life table (measured) and the calibration policy (v2)

| γ | half-life | span | w(2048) | w(16384) | `v21_export` | repair **G1** | C-end |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.9 | 6.6 | 10 | ≈0 | ≈0 | 66 ≥0.9 | — | P0 |
| 0.9613 | 17.6 | 26 | 1e-35 | 0 | **p50** | **p50** | P0 |
| 0.98 | 34.3 | 50 | ≈0 | 0 | 33 ≥0.98 | — | P0 |
| 0.99 | 69.0 | 100 | 1e-9 | 0 | 22 | 118 | P0 |
| 0.997 | 230.8 | 333 | 2.1e-3 | 5e-22 | p95 0.9896 | p95 **0.9970** | P0 |
| 0.999 | 692.8 | 1,000 | 0.129 | 7.5e-8 | 0 | **9** | P0 audit |
| 0.9999 | 6,931 | 10,000 | 0.815 | **0.194** | 0 | ≤9? | P0 audit |
| 0.99995 | 13,863 | 20,000 | 0.902 | **0.441** | 0 | 0 assumed | P0 audit |
| design h=12 | 90,867 | 131 k | ≈1 | 0.883 | 0 (dead, revived) | among 9? | P0 audit |

**Candidates (offline edit; `calibrate_gamma.py`; only `blocks.*.msr.gamma` changes — 20 of 365 keys;
the other **345** must be `torch.equal`; manifest has sha256 of source, `use_gla=true` assert,
per-head before/after γ and effective inter-chunk decay `γ^128`, and **`n_changed` per layer**):**

| cand. | edit | heads | w(16k) | expected step-0 cost |
|---|---|---:|---:|---|
| C0 | none | 0 | 0 | 0 (control) |
| **C1** | top-1/layer → `max(γ,0.99995)` | 20 | 0.44 | **expected winner** (M5: the C-end already has near-1 heads) |
| C2 | top-2 → `max(γ,0.9999)` | 40 | 0.19 | +0.05…+0.20 |
| C3 | top-2 → `max(γ,0.99995)` | 40 | 0.44 | +0.10…+0.30 |

**Selection rule (v2):** measure **step-0 2 k cost only, on the dev slice** (C0, C1, C3 at P0; C2 only
if C1/C3 are both > +0.10). Rank by capability C3 > C2 > C1 > C0 subject to cost ≤ **+0.10**; if none,
the best with cost ≤ +0.20 (warmup 300 + recovery watch); else C0. Report all measured deltas with a
**±0.01 tolerance** (M1-B) and `n_changed`; C1 is the expected selection (fewer heads, highest per-head
weight). The by-position "does calibration help" check is a **dev-slice** diagnostic, never an eval-slice
gate.

### 2.3 What must change (and what must not)

| item | repair | this phase | where |
|---|---|---|---|
| `seq_len` | 2,048 | **16,384** | `plan.seq_len` → `train.py:665` |
| per-GPU batch | 16 | **2** (32,768 tokens/GPU) | task json |
| tokens/step | 65,536 | 65,536 | invariant |
| `eval_batch_mult` | 2 | **1** (eval batch 2) | `train.py:700` |
| in-run eval | full val dir (`--eval_batches` **is parsed but never used**, `train.py:543`) | **100-row monitor pack** at 16 k (1.64 M tokens, 2.5 %/1,000 steps) | new val pack |
| `chunk_size` | 128 | 128 | kernel any multiple |
| mode/data | flat/packed mix | **A1/A2 `mode:"packed"` row packs**, A3 packed chat16k | §3–4 |
| γ precision | fp32 training | **fp32 training + fp32-pinned eval** (B2) | evaluators |
| γ policy | γ1/γ2 edits | **C1/C2/C3 calibration at P0** | §2.2 |
| 2 k criterion | `plan_eval.py` bf16 | **`longctx_eval --criterion` with fp32-pinned γ** (repair-comparable number also reported) | §8.0 |
| compile | max-autotune-no-cudagraphs | same + **persistent cache reuse check** (mtime/size) | §2.6 |
| `retnet_hf/*.py` | — | **no change** | verified |

### 2.4 Memory & throughput per configuration (assumptions labelled)

Memory fit `peak ≈ 4.8 GiB + 2.176 MiB × tokens/GPU` (fit to measured 76.1 GiB @ 32,768 tokens/GPU and
147.4 @ 65,536, `docs/31` §6.5.2); the 2026-10-19 16 k attempt measured **81 GiB** at 16,384×2.
Activation tensors are token-linear for this kernel (`inner = B·H·L·C`, `S_all = B·H·(L/C)·kd·vd`), so a
fixed tokens/GPU fixes the envelope. P0 records `torch.cuda.max_memory_allocated` and **measures** the
OOM fallback order (batch 1 + grad_accum 2, then `--grad_checkpoint`).

| seq | batch/GPU | tokens/GPU | tokens/step | peak GiB | assumed tok/s | it/s | ¥/B incl 8 % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 16 | 32,768 | 65,536 | **76.1 [measured]** | **108,760 [measured]** | **1.66** | 38.53 |
| 4,096 | 8 | 32,768 | 65,536 | 76–81 [derived] | 103,322 (0.95×) | 1.58 | 40.56 |
| 8,192 | 4 | 32,768 | 65,536 | 76–81 | 97,884 (0.90×) | 1.49 | 42.82 |
| **16,384** | **2** | **32,768** | **65,536** | **81 [measured v22]** | **92,446 (0.85×)** | **1.41** | **45.33** |
| 32,768 | 1 | 32,768 | 65,536 | 81–88 | 81,570 (0.75×) | 1.24 | 51.38 |

[derived] Retention FLOPs/token 1.85 M at 2 k → 2.16 M at 16 k against ≈1.01 GFLOP/token for the model
(<0.05 % change): the budget risk is *kernel efficiency*, not arithmetic.

### 2.5 Compile / memory P0 procedure (the v22 failure mode)

`export TORCHINDUCTOR_CACHE_DIR=…/inductor_cache`; (1) `--no-compile` 20 steps → eager rate;
(2) compiled 60–200 steps (allow ≤15 min compile; kill at 15 min → eager); (3) steady rate = last 50
steps; (4) record `max_memory_allocated`, peak `nvidia-smi`, disk; (5) **before the real run, verify the
run reuses the same cache dir** (mtime/size comparison). Decision: compiled ≥1.45 → compiled;
1.25–1.45 → compiled with §6.3 trim; <1.25 with eager ≥1.25 → eager; both <1.05 → 8 k fallback.

---

## 3. Data plan (O5 publishable-clean, B1 within-document)

### 3.1 Measured clean pool (`wikisource_zh`, `wikisource_en`, `gutenberg_plain` only)

Measured locally with the project tokenizer (full-file scan; tok/byte 0.4128 / 0.2822 / 0.2978):

| item | docs | tokens |
|---|---:|---:|
| all docs ≥4 k tokens (the **clean pool**) | **27,266** | **353.0 M** |
| L1 = docs ≥16,385 tokens → **used in Tier 0 (packed rows)** | **4,531** | **163.27 M** |
| L2 = docs 4,096–16,384 → **not used in Tier 0** (cannot fill a 16 k window) | 22,198 | 183.02 M |
| raw text incl. docs <4 k | — | 427.0 M |
| 2 % hold-out (sha1(text)[:8] % 100 < 2) | **537** | **6.73 M** |
| — of which L1 hold-out | 99 | 3.12 M |
| hold-out L1 packed rows / slots (eval only) | 256 rows | 4.19 M slots |
| hold-out within-doc windows: 4 k / 8 k / 16 k / 32 k | — | 1,399 / 530 / **157** / 37 |
| hold-out needle-capable docs: 16 k / 32 k | — | 99 / 24 |
| hold-out split: **dev 40 % / eval 60 %** (sha1[8:16] % 100 < 40 = dev) | — | L1 eval ≈59 docs / ≈94 windows @16 k |

L1 packed rows: `rows = ceil((n−1)/16384)` per document, **row width 16,385 tokens, every row starts at
a document start** (`row_k = doc[16384k : 16384k+16385]`; the last row is padded with eos then pad 0 and
`wcode=0` for pad positions). Train L1: **12,812 rows = 209.92 M slots** (real tokens 163.27 M = 77.8 %,
pad 46.66 M = 22.2 %). This is the B1 fix: 100 % of A1/A2 long-doc rows are **single-document** windows.

Why L2 is unused: a 4–16 k document cannot fill a 16 k window; padded to 16 k it wastes 50–75 % of the
compute, and as flat multi-doc text it would recreate the B1 problem. L2 (183.0 M) is kept on disk for a
Tier-1 8 k-style rung / multi-doc replay; Tier 0 does not use it. The replay component is
**`pretrain_v2` minus skypile = 2,307,246,540 tokens** (explicit; skypile 504.10 M excluded).

### 3.2 What must be built: `scripts/longctx/build_longctx_data.py` (new, ~400 lines; specs §10, B.1)

Modes (CPU-only, local, free; deterministic seed 7):

- `docs` → `longdocs_l1/train.ids.npy` **(12,812 × 16,385) int16**, `train.wcode.npy` **(12,812 × 16,385)
  uint8** (1 for labels of real tokens incl. eos; 0 for pad), `row_doc.npy` int32, `doc_index.json`
  (sha1, source, length, split); `val_docs/{src}.ids.npy` flat int16 + `index.json` (start, length,
  sha1, split); no length cap; exact-text dedup by sha1.
- `mixes` → `mixA1/` = **12,812 L1 rows + 1,424 replay rows = 14,236 rows** (90.0 / 10.0 by rows) and
  `mixA2/` = **12,812 + 8,541 = 21,353 rows** (60.0 / 40.0), each as `train.ids.npy`/`train.wcode.npy`
  int16/uint8 packed rows of width 16,385, shuffled with seed 7, `meta.json` with row provenance counts.
  Replay rows are 16,385-token slices of `pretrain_v2` non-skypile train shards (flat streams are correct
  for replay).
- `valpacks` → `val_16k_flat/val.ids.npy` **(100 × 16,385) int16**, `val.wcode.npy` same shape uint8
  (20 rows/file × 5 criterion files; the in-run monitor, 1.64 M tokens = 2.5 % of a 1,000-step interval).
- All modes take `--seq-len` (default 16,384, i.e. row width `seq_len+1`); the **8 k fallback** rebuilds
  the same packs at width 8,193 (`longdocs_l1_8k`, `mixA1_8k`, `mixA2_8k`, `chat16k_8k`,
  `val_8k_flat/val.ids.npy (…,8193)`) from the same tokenised docs — instance CPU 5–8 min, covered by
  the restart reserve; every pack satisfies `rows == seq_len+1` (`data.py:24`).
- `chatslice` → `chat16k/train.ids.npy` **(32,724 × 16,385) int16**, `train.wcode.npy` same uint8:
  flatten `chat_pack_v13` train rows dropping pad (`wcode==0`), re-cut at width 16,385 → 32,724 rows =
  536,182,740 tokens, **21,714 dropped (0.004 %)**; per-token codes preserved across junctions; achieved
  **reply share 66.93 % ≥ gate 55 %** (B3/M7).
- `audit` → must print `ALL PASS`: widths/dtypes; L1 `rows×16,385` = slots; **single-doc window fraction
  A1 = 90.0 %, A2 = 60.0 %** (from provenance); L1 eos density 0.00216 % (band 0.001–0.03 %); chat
  `rows×16,385 == 536,204,454 − 21,714` (B3 assert); reply share; `val_16k_flat` shape; hold-out ∩
  train = ∅ and dev ∩ eval = ∅; **minhash leak check** (§3.4).

### 3.3 Token arithmetic and passes (Tier 0: 13,000 steps = 851,968,000 tokens)

| stage | steps | tokens | data | long-doc rows drawn | long-doc slots | replay tokens |
|---|---:|---:|---|---:|---:|---:|
| A1 long | 7,000 | 458,752,000 | mixA1 (90/10) | 25,200 | 412.9 M | 45.9 M |
| A2 mixed | 4,500 | 294,912,000 | mixA2 (60/40) | 10,800 | 177.0 M | 118.0 M |
| A3 chat | 1,500 | 98,304,000 | chat16k packed | — | — | 98.3 M (0.183 epoch) |
| **total** | **13,000** | **851,968,000** | | **36,000** | **589.9 M** | **163.8 M (0.071 pass)** |

L1 passes = **589.9 M / 209.92 M = 2.81** (≤4, inside the repeated-data band). **This is the Tier-0
quality constraint and it is stated as such**: the clean pool supports ≈0.85 B tokens at 2.8 passes; the
plan stops at 4 passes by rule (§6.4).

### 3.4 Audit, contamination and disjointness (A-B2, B-M2/M7 fixes)

1. Hold-out disjoint from train by construction (sha1) and dev ⟂ eval by construction; assert both.
2. **Replay-corpus contamination check (new, G0.1):** sample 200 hold-out documents; compute 64-gram
   containment (minhash, 128 permutations) against (a) a 300 M-token sample of `pretrain_v2` train shards,
   (b) a 100 M-token sample of the 10 skypile shards R2 used, (c) a 100 M-token sample of `chat_pack_v13` +
   `chat_pack_v9`; CPU 30–60 min. PASS if ≥95 % of hold-out documents have containment <20 %; otherwise
   **exclude the overlapping documents, rebuild the eval slice, re-measure the baseline**, and report the
   overlap % and excluded count.
3. Criterion val untouched (`data_cache/pretrain_v2/*_val.npy`; `plan_eval` reads it directly);
   `assert_val_disjoint` (`train.py:227`) passes (all longctx dirs are distinct).
4. Exact widths: `_PackedStage`/`PackedChatDataset` assert `rows == seq_len+1` (`data.py:24-25`) — v22
   attempt #2's failure; monitor/chat/probe val packs all satisfy 16,385.
5. Provenance in `meta.json`: source, licence (wikisource CC BY-SA, gutenberg PD), docs before/after,
   hold-out/dev/eval counts, tok/byte, build command, tokenizer SHA256 `ABC0EAFA…` (Appendix A.3).
   `scholar_novels`/`moegirlpedia` are **excluded** (O5); research-only, non-published label if added later.

### 3.5 Staging (O4: GPU-instance time, no no-GPU mode)

Local build free (~20–30 min; tokenizer measured 1.1–3.1 M tok/s on 353 M tokens + row building/IO).
Upload only what cannot be rebuilt: **L1 train pack 419.9 MB** + `val_docs` 13.5 MB + `val_16k_flat`
3.3 MB ≈ **0.44 GB** (vs 1.2 GB in v1). On the **GPU instance** (stays up; O4): upload (0.4–4 min at
2–20 MB/s) + `mixes` + `chatslice` (reads 1.6 GB writes 1.07 GB, 3–5 min) + `valpacks` + `audit` →
**15 min ≈ ¥3.49** GPU-instance time. Disk ≥25 GB free; new data ≈1.5 GB; checkpoints 4×3.1 GB.

---

## 4. Variant A — long-context continued pretraining (Tier-0 executable plan)

### 4.1 Stages

| stage | steps | tokens | seq | batch/GPU | data | LR | purpose |
|---|---:|---:|---:|---:|---|---:|---|
| A1 long | 7,000 | 458,752,000 | 16,384 | 2 | `mixA1` packed (90 % single-doc L1 / 10 % replay) | 2e-5 → cosine | learn 16 k within-document range |
| A2 mixed | 4,500 | 294,912,000 | 16,384 | 2 | `mixA2` packed (60 % / 40 %) | cosine → 2.2e-6 | consolidate, defend the 2 k distribution |
| A3 chat | 1,500 | 98,304,000 | 16,384 | 2 | `chat16k` packed, reply mask | cosine → 2e-6 | B0 chat tail (O2) |
| **total** | **13,000** | **851,968,000** | | | | peak 2e-5, min 2e-6, warmup 100 | |

AdamW-8bit, wd 0.1, `--no_decay_1d` ON (fp32 γ), max_grad_norm 1.0, bf16, fused CE OFF,
`RETNET_FAST_CHUNKWISE=1`, chunk 128, compile max-autotune-no-cudagraphs, `eval_batch_mult=1`,
`eval_steps=save_steps=1,000`, `save_total_limit=4`, seed 1234, DDP 2 GPUs.

### 4.2 γ calibration procedure (P0; offline edit; no training)

```
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \
    --audit-only --out logs/longctx/gamma_audit.json        # fails if the C-end export is absent
python scripts/longctx/calibrate_gamma.py --src ... --dst checkpoints/longctx/base_c1 --candidate C1
python scripts/longctx/calibrate_gamma.py --src ... --dst checkpoints/longctx/base_c3 --candidate C3
# step-0 2k criterion on the DEV slice only, one process, fp32-pinned gamma:
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c1 --tag g1_cal_c1 \
    --criterion --dev-slice --gamma-fp32
```
Acceptance: source SHA256 matches the G3/G4 export record (`calibrate_gamma.py` refuses otherwise);
`use_gla=true`; only the 20 γ tensors changed (345 others `torch.equal`); `from_pretrained` loads; cost per
§2.2 selection rule (≤+0.10 preferred; `n_changed` printed; C1 expected); by-position improvement check
**dev-slice only**.

### 4.3 Exact configs

`tasks/plan_longctx.json`:
```json
{"plan_version":1,"seq_len":16384,"min_free_gb":25,
 "stages":[
  {"name":"A1_longdocs","data_dir":"data_cache/longctx/mixA1","mode":"packed","steps":7000,"gc":false},
  {"name":"A2_mixed","data_dir":"data_cache/longctx/mixA2","mode":"packed","steps":4500,"gc":false},
  {"name":"A3_chat16k","data_dir":"data_cache/longctx/chat16k","mode":"packed","steps":1500,"gc":false}],
 "lr":{"peak":2e-05,"min":2e-06,"warmup":100},
 "save_steps":1000,"eval_steps":1000,
 "val_dir":"data_cache/longctx/val_16k_flat"}
```
`tasks/longctx_run.json`: `model_dir=checkpoints/longctx/base_g16k`, `output_dir=checkpoints/longctx/run1`,
`nproc=2`, `master_port=29520`, `precision=bf16`, `mode=chunkwise`, `chunk_size=128`, `batch_size=2`,
`grad_accum=1`, `dataloader_workers=0`, `optim=adamw_bnb_8bit`, `grad_checkpoint=false`, `compile=true`,
`compile_mode=max-autotune-no-cudagraphs`, `fast_chunkwise=true`, `no_decay_1d=true`,
`eval_batch_mult=1`, `save_total_limit=4`, `seed=1234`, `resume=false`.
Probe configs: `tasks/longctx_probe_{eager,comp}.json` + `tasks/plan_longctx_probe.json` (one stage,
20/60 steps, warmup 5, **`save_steps=1000000`, `save_total_limit=1`**, `eval_steps=1000000`, val = monitor
pack) — M4-B fix; `--dry` + 3-step smoke at G0.2 must produce no `checkpoint-*`.

### 4.4 Checkpoints, disk, rollback

Save every 1,000 (3.1 GB, limit 4); copy gates `g2_7000` (A1 end) and `g3_10800` (A2 end) out of rotation;
final export `checkpoints/longctx/longctx_16k/` (`verify_export`: exactly **365 keys**, 20 γ, 0
`_orig_mod.` — asserted). Disk floor 25 GB; prune probe/older checkpoints; <10 GB → S5. Rollback:
(i) late gate fails → export `g3_10800`; (ii) G2 fails → export `g2_7000`, report partial; (iii)
divergence/budget → keep the C-end export as the project deliverable, report honestly.

### 4.5 Gates and stop rules

**G0.0 (balance, new).** After repair's final bill read remaining balance `R`; Tier-0 spend cap
`= min(60, R−10)`. `R ≥ 70` → plan as written; `60 ≤ R < 70` → trim steps by the §6.3 formula;
`R < 60` → Tier-0-mini; `R < 40` → do not rent; deliver the plan/analysis only. The ¥60 cap is armed
**only after** repair's G3/G4 are billed (M6-B).

**G0.1 (data, CPU)** audit ALL PASS (§3.2–3.4, incl. minhash). **G0.2 (code)** `pytest tests -q` ≥78;
`plan_tests --slow` 10/10; `--dry` all configs; 3-step probe smoke writes no checkpoint. **G0.3 (base)**
C-end export present, SHA256 recorded, `verify_export` 365/20/0; γ audit prints per-layer table and
`n_changed`. **G0.4 (instance)** 2× PRO 6000, ≥25 GB free, ≤¥14.02/h, cache dir writable.

**G1 (P0; ≈0.6 h, ≈¥9).** γ candidates measured + selected (§2.2); rate gate (§2.5; measured `R16`,
`max_memory_allocated`, OOM fallback measured); baseline tables recorded **fp32-pinned**: 2 k criterion
on C-end and calibrated base, `Δ_ablate`/`Δ_marginal`, within-doc by-position on the **dev** slice
(4/8/16 k), needle on **dev** (120/depth @16 k, 60/depth @8 k/4 k), 32 k zero-shot once, chat-val;
γ dtype check; within-doc `Δ_marginal_long` baseline.

**G2 (A1 end, step 7,000).** Dev slice: 2 k total vs C-end **≤ +0.10**; incremental vs calibrated base
**≤ +0.05**; 16 k long-tail by-position **≤ P0 dev − 0.10**; NaN none; liveness 100 %; calibrated-head
median γ (in-run fp32 `[gamma]`) ≥0.999; copy `g2_7000`. Fail >+0.15 total → ctrl next-checkpoint,
restore, stop (or 8 k fallback).

**G3 (A2 end, step 10,800) — eval slice, touched here for the first time:**
| metric | T2 (registered success) | T1 (stretch) |
|---|---|---|
| 2 k criterion, total vs C-end | **≤ +0.10** | ≤ +0.05 |
| 2 k criterion, incremental vs calibrated G1 | ≤ +0.05 | ≤ +0.02 |
| 16 k within-doc long-tail loss vs P0 eval baseline | **≤ −0.20** | ≤ −0.30 |
| **needle digit acc @16 k — primary endpoint: pooled depths, equal-weight zh/en, eval slice, ≥120/depth** | **Δ ≥ +0.10 and ≥0.18 absolute; paired 95 % CI > 0** | Δ ≥ +0.15 and ≥0.22 |
| within-doc two-arm `Δ_marginal_long` (16 k) | ≥ +0.03 | ≥ +0.05 |
| NaN / liveness / disk | none / 100 % / ≥15 GB | same |
Secondary needle cells (per-depth, per-language, 8 k/32 k) Holm-adjusted; item accuracy and null arm reported.

**G4 (final, step 13,000).** G3 metrics at the final checkpoint + chat-val before/after A3 + 32 k
zero-shot + **γ-revert diagnostic** (same weights, calibrated γ reverted to C-end values → bypos 16 k +
120 needles @16 k; Δ_calibration reported) + `verify_export` + both exports (C-end, LC) evaluated;
`logs/longctx/final_eval.jsonl`.

**Stop rules (S2 executable in-run, M4-A):**
```
S1 divergence:  NaN/Inf loss or eval, or 2k(total) > C-end + 0.50 -> ctrl next-checkpoint; restore; stop.
S2 regression:  two consecutive 1,000-step monitor evals (val_16k_flat, 100 rows) rise > 0.10 above the
                step-1,000 value -> ctrl next-checkpoint; run the offline DEV 2k criterion; stop if
                > C-end + 0.15; else resume with lr.peak=1e-5 and re-check at +1,000 steps.
S3 rate:        steady it/s < 1.05 at any eval, or < 1.00 for 100 steps -> ctrl next-checkpoint;
                re-plan per §6.3.
S4 budget:      phase spend >= 60.0 CNY (reserve 10.0 untouched) -> ctrl next-checkpoint; export; stop.
S5 disk:        free < 15 GB -> prune; < 10 GB -> ctrl next-checkpoint; export; stop.
S6 data:        a stage not ready > 200 steps, or audit fails -> stop; no training through it.
S7 gamma:       in-run fp32 median of calibrated heads < 0.995 at G2 -> keep training, pre-commit T2;
                < 0.99 at G3 and needle flat -> mark the context attempt failed; export honestly.
S8 liveness:    live ratio < 0.9999 -> stop; audit.
S9 compile:     first step > 20 min or compile crash -> kill; run eager.
S10 integrity:  plan parse error or total_steps changed without a written reason -> stop.
```
Recovery watch: step-1,000 dev 2 k criterion > C-end + 0.15 → hot-reload `lr.peak=1e-5` (LR edits are
accepted by the plan watcher; only `total_steps` increases are guarded, `plan.py:249-269`).

### 4.6 Expected outcome (T2 is the registered success; M6-A)

[assumption; method: γ1/γ2 measured costs +0.0194/+0.0931 for 4/6 heads at 0.98/0.99 (`RUN_STATE.md`)
extrapolated to 20–40 heads at 0.9999–0.99995 with a ≤+0.10 acceptance; 2.81 data passes; no repo
precedent for 16 k at 0.5 B.]

- 16 k within-doc long-tail loss: P0 baseline B16 (expected 3.5–5.0 nat) → **−0.2…−0.6 nat**.
- needle primary endpoint @16 k (chance 0.10): **0.10 → 0.16–0.30**; at 8 k **0.18–0.40**.
- 2 k total regression: **+0.02…+0.10**.
- chat-val: only measurable at P0 (v21 pre-SFT 4.546 is a rough anchor); A3 improves it partially; no hard
  gate in Tier 0 (O2 keeps the tail for damage control).
- **P(T2) 0.60–0.70; P(T1) 0.35–0.45; P(2 k regression within T2) 0.85**; the report decomposes
  "window processed / long memory used / calibration effect (γ-revert Δ)".
- 32 k zero-shot is expected to be poor (that is the Tier-1 argument).

---

## 5. Variant B — post-training (tail in Tier 0; full track only in Tiers 1–2)

- **B0 = A3** (inside variant A): 1,500 steps, 98.3 M tokens (0.183 epoch) on `chat16k`, reply mask;
  chat-val recorded before/after (no hard gate); a degradation >0.20 indicates bad data → keep the
  pretrain checkpoint and stop the tail. The R2 chat export remains the product chat model in Tier 0.
- **B1 (Tier 1, ≈¥5.9–7.0):** 2,000 steps (131.1 M tokens) at 16 k from the Tier-0 final, on `chat16k` +
  a long-context conversation pack from `a_grade/longevorolebench.jsonl` (profile ≤9 k chars + input
  dialogue → reply, wcode reply mask; community corpus ⇒ **research-only label, never the published
  export**) and `novelist_cot` (same rule). Gates: chat-val ≤2.60 (T1 ≤2.46), 2 k total ≤ C-end + 0.10,
  16 k bypos/needle no regression (Δloss ≤ +0.02, Δacc ≥ −0.02). Rollback: Tier-0 export.
- **B2 (Tier 2, 0.5 B tokens):** `chat16k` + synthetic long-context QA generated from **train-side** L1
  documents (never the hold-out; research-only if derived from excluded corpora) + the B1 pack; gates
  chat-val ≤2.46 (stretch 2.30), 2 k ≤ C-end + 0.10, 16 k needle not worse than A-final, human-read
  generation battery.
- **B-alone (executable, unfunded):** from the R2 chat export: 5,000 steps at 2 k on `chat_pack_v13`
  (327.7 M, ¥12.63, 0.90 h) then 2,000 steps at 16 k on `chat16k` (131.1 M, ¥5.94, 0.43 h) = 458.8 M /
  1.33 h / ¥18.6 + ≈¥5.5 P0/eval ≈ **¥24.1**; improves chat, **no 16 k claim**. Only if the Lead re-orders
  priorities (O1/O2); otherwise it is B0 + Tier-1 B1.

---

## 6. Budget (tiered; Tier 0 funded at ¥70 with ¥10 reserve)

### 6.1 Constants and the balance gate

| constant | value | source |
|---|---|---|
| price | **¥13.97/GPU-hour** (2× RTX PRO 6000, whole box) | `AGENTS.md`; user confirmation |
| 2 k throughput | **108,760 tok/s** = 1.66 it/s × 65,536 | `RUN_STATE.md` 10:27 [measured] |
| step | 65,536 tokens (constant at every seq, §2.4) | [derived] |
| pure cost | ¥35.68/B @2 k; 16 k = 0.85× ⇒ **¥45.33/B incl 8 %** (`¥0.002972/step`); 32 k 0.75× ⇒ ¥51.38/B | [assumption × measured] |
| balance | **¥144.50 @20:07 2026-10-27** (authoritative; ¥267.76 is obsolete) | Lead |
| **G0.0 rule** | spend cap `= min(60, R − 10)` where `R` = balance **after repair's final bill**; ¥60 cap armed only after G3/G4 are billed | this plan |

### 6.2 Tier 0 — funded plan (¥70 total, ¥10 reserve, ¥60 cap)

| line | steps | tokens | GPU-h | ¥ | notes |
|---|---:|---:|---:|---:|---|
| A1 long-doc (16 k, packed mixA1) | 7,000 | 458,752,000 | 1.49 | 20.80 | 90 % single-doc L1 / 10 % replay |
| A2 mixed (16 k, packed mixA2) | 4,500 | 294,912,000 | 0.96 | 13.37 | 60 % / 40 % |
| A3 chat tail (16 k, chat16k) | 1,500 | 98,304,000 | 0.32 | 4.46 | reply mask (O2) |
| **training subtotal** | **13,000** | **851,968,000** | **2.77** | **38.62** | at 1.41 it/s (0.85× measured) |
| staging + instance-side build (GPU time, O4) | — | — | 0.25 | 3.49 | 15 min: upload 0.44 GB + mixes/chatslice/valpacks/audit |
| P0 rate probe (eager 20 + compiled 60–200 steps) | — | — | 0.25 | 3.49 | compile ≤15 min; memory/disk/cache recorded |
| P0 baseline + γ C0/C1/C3 matrix (fp32 γ) | — | — | 0.30 | 4.19 | one/two loads: dev 2 k criterion, bypos dev, needle dev, 32 k once, chat-val |
| G2 eval (A1 end) | — | — | 0.10 | 1.40 | dev slice + monitor |
| G3 eval (A2 end) | — | — | 0.12 | 1.68 | eval slice: 2 k, bypos, needle 120/depth, 2-arm |
| G4 final + γ-revert diagnostic | — | — | 0.20 | 2.79 | + chat-val, 32 k, export checks |
| export + verify + local pull | — | — | 0.06 | 0.84 | 2 exports, 365-key assert, scp |
| restart/compile reserve | — | — | 0.10 | 1.40 | one cold start |
| **non-training subtotal** | | | **1.38** | **19.28** | |
| **committed total** | | **851,968,000** | **4.15** | **57.90** | 38.62+19.28 |
| contingency | | | | **2.10** | to reach the ¥60 cap |
| **spend cap** | | | | **60.00** | |
| **reserve (untouched)** | | | | **10.00** | |
| **total vs balance** | | | | **70.00** | |

Checks: 13,000×65,536 = 851,968,000 ✓; ×45.33e-9 = **¥38.62** ✓; 19.28+38.62 = **57.90** ✓;
57.90+2.10 = 60.00 ✓; +10.00 = **70.00** ✓. GPU wall = 2.77+1.38 = 4.15 h × 13.97 = ¥57.98 (vs 57.90,
0.08 rounding across rows). Elapsed: staging 0.25 h + P0 0.55 h + training 2.77 h + gates 0.42 h +
export 0.2 h ≈ **4.2 h** after the GPU work starts.

### 6.3 Runtime re-plan by the measured 16 k rate `R16` (training money ¥40.72)

`¥/step = 0.004191/R16`; max affordable steps `= 40.72 × R16 / 0.004191`. Rows below use the **affordable
count at each bucket floor** (A-B1 fix), and each is ≤ ¥40.72:

| `R16` (it/s) | max steps | plan | cost at bucket floor |
|---:|---:|---|---:|
| ≥1.45 | ≥14,090 | keep **13,000** (bank the surplus) | 13,000 @1.45 = ¥37.58 |
| 1.35–1.45 | 13,120–14,090 | keep **13,000** | 13,000 @1.35 = ¥40.36 |
| 1.25–1.35 | 12,150–13,120 | **12,000** (A1 6,800 / A2 3,700 / A3 1,500) | 12,000 @1.25 = ¥40.23 |
| 1.15–1.25 | 11,180–12,150 | **11,100** (A1 6,400 / A2 3,200 / A3 1,500) | 11,100 @1.15 = ¥40.45 |
| 1.05–1.15 | 10,210–11,180 | **10,100** (A1 5,900 / A2 2,700 / A3 1,500) | 10,100 @1.05 = ¥40.31 |
| <1.05 | — | **8 k fallback**: seq 8,192, batch 4/GPU, assumed 1.49 it/s ⇒ ¥0.00281/step ⇒ **14,480 steps = 0.949 B**, same A1/A2/A3 shape, claim 8 k + zero-shot 16 k/32 k; requires rebuilding the packs at width 8,193 (instance CPU 5–8 min, restart reserve) | — |

**Sensitivity (A-B1):** if the *2 k* steady rate is 1.60 (not 1.66), the 0.85× projection is **1.36 it/s**;
13,000 steps then cost **¥40.07 ≤ ¥40.72** (still inside the line); only below `R16 ≈ 1.34` does the trim
start (`13,000 × 0.004191 / 40.72`), and the 2 k criterion is measured offline at G2/G3/G4 (not from a
rate assumption).

### 6.4 O3/GLA rule, Tier 1 (+¥100) and Tier 2 (+¥250) — contingent, unfunded

**O3 (GLA-S):** no GLA training rung is funded from Tier 0. If `R` (post-repair balance) is **≥ ¥80**,
authorise only the **conversion + GC0a/b/c identity checks ≈ ¥2.5** at G4, charged **outside** the ¥60 cap
(the ≥¥10 headroom exists exactly then); otherwise no GLA spend. If the Lead prefers it inside the cap,
deduct **840 steps** (≈0.055 B) from A2 and re-baseline the trim table. GLA artifacts remain
training-only/heldout-only.

**Tier 1 (O6 order a→b→c), additions ¥100.2 / 7.17 GPU-h:**
| addition | steps/tokens | GPU-h | ¥ | gate |
|---|---|---:|---:|---|
| a) 16 k run 2 | 23,000 / 1.507 B | 4.89 | 68.36 | **data gate:** wikisource re-pull adds **≥0.6 B new ≥16 k tokens** (local build free; extra upload ~0.8–1.2 GB during GPU staging ≈¥2.5); without it, cap run 2 at the 4-pass limit (~5,000 steps) and return the rest |
| b) 32 k trained pilot | 4,578 / 0.300 B | 1.10 | 15.42 | 32 k row pool 118 M slots → ≈1.5 passes ✓; probe rate first (81 GiB envelope) |
| c) B1 chat restore | 2,000 / 0.131 B | 0.43 | 5.94 | chat-val ≤2.60; 2 k ≤C-end+0.10 |
| eval/export matrix | — | 0.57 | 7.96 | 32 k bypos/needle, 2 exports, restarts |
| data staging (re-pull upload) | — | 0.18 | 2.50 | G0.1 re-run |
| **Tier-1 additions** | | **7.17** | **100.18** | |

**Tier 2 (+¥250 envelope, additions ¥209.4 / 14.0 h, ¥40.6 headroom):** 16 k → 4.0 B (+1.64 B, ¥74.34);
32 k → 2.0 B (+1.70 B, ¥87.35); B2 0.5 B (¥22.67); QA build/eval/data ¥25. **Data gate:** re-pull
≥1.5 B new ≥16 k tokens; otherwise the 4-pass rule caps the tokens and the remainder is returned.

### 6.5 What is cut, honest reachability, and when to stop the machine

**Funded:** 0.852 B tokens of 16 k training (**2.81 passes** over a 209.9 M-slot single-document row
pool), γ calibration + γ-revert control, the full eval matrix on dev/eval slices, 32 k zero-shot probe,
a 0.098 B chat tail, exports.
**Cut:** 32 k training (Tier 1; ¥15.4 pilot / ¥87 rung); a dedicated 4 k/8 k rung (free cross-eval of the
16 k run instead); full post-training (B1 Tier 1, B2 Tier 2); GLA-S (O3); fresh data (Tier 1 re-pull);
L2 (4–16 k, 183 M) docs; a usable long-context chat model (the tail is damage control only).

**Honest statement:** with ¥70 the clean pool supports **≈0.85 B tokens at 2.8 passes**, i.e. 16 k can be
**trained and measured**, but it cannot be trained to parity with 2 k, and the data diversity is the
limiting factor (O5). 32 k is **not trained** in Tier 0; the zero-shot probe is the honest minimum.
If `R16 <1.05` → 8 k trained (0.95 B) + zero-shot 16 k/32 k. If upload fails → HF-hub fallback; the
last resort is replay-only 16 k window training (no long-range claim).

**Stop the machine — exactly when and why:** (1) after repair's exports/G4 (~01:40) the GPU box **stays
up** for the O4 staging (15 min, ¥3.49) and P0; there is no no-GPU window; (2) if the long-context plan is
**not approved** by the time repair's exports are done, `shutdown` immediately (never idle at ¥13.97/h);
(3) S4 (phase spend ≥¥60) or S1/S2/S3/S5 → `run_task.py --ctrl next-checkpoint`, export, **shut down**;
(4) after final exports: verify, copy both exports (~4 GB) + logs to the local machine **before** shutdown
(project lesson, `docs/33` §24), then shut down; if a transfer is slow, keep the instance up only as long
as the transfer needs (GPU idles) — the ¥2.10 contingency covers ≤9 min.

---

## 7. Risk register (updated for v2)

| # | risk | P | impact | mitigation | trigger |
|---|---|---|---|---|---|
| R1 | γ cannot carry 16 k (calibrated heads too few/short; C-end may already have ≈1 heads → C1 wins and changes little) | 0.35 | high | decay math + C0/C1/C3 measured candidates + `n_changed` + **γ-revert control at G4** + T2/T1 gates; honest downgrade if flat | G1, G3, S7 |
| R2 | 16 k compile/throughput worse than 0.85× (v22 failure mode) | 0.35 | high | P0 eager+compiled, persistent cache **reuse check**, trims (§6.3), eager/default-mode fallback, 8 k fallback | G1 rate, S3, S9 |
| R3 | OOM at 16 k (train/eval/32 k probe) | 0.20 | medium | 81 GiB measured envelope at 32,768 tokens/GPU; eval batch 2; **measured** fallbacks batch1+accum2 / grad-checkpoint / batch1 offline | G1, S3 |
| R4 | **data: 2.81 passes is near the 4-pass rule and the clean pool is only 166 M ≥16 k tokens** | 0.45 | high | pass accounting printed; 4-pass hard rule; Tier-1 re-pull gate; honest T2-first claim; L2 held in reserve | G0.1, §6.4 |
| R5 | 2 k forgetting | 0.35 | high | A1 90/10, A2 60/40 (replay 19 % overall, 0.071 pass); total+incremental regression gates; S2 (executable proxy); rollback | G2, G3, S2 |
| R6 | chat degradation | 0.85 (expected) | medium | A3 tail (O2); R2 chat export stays the product; B1 in Tier 1 | G4 reported |
| R7 | eval protocol invalid (within-doc windows now correct; needle underpowered → fixed at 120/depth + single endpoint + CI; by-position doc-cluster bootstrap) | 0.20 | high | dev/eval split, pre-registered endpoints, null arm, two independent metrics, γ-revert control | G1, G3 |
| R8 | train/eval contamination (replay corpora possibly contain wikisource prose) | 0.25 | high | **minhash 64-gram check in G0.1**, exclude/quantify; synthetic passcode mitigates needle memorisation | G0.1 |
| R9 | budget overrun / repair spends more than expected | 0.35 | high | G0.0 balance gate (`min(60,R−10)`), §6.3 trims, S4; Tier-0-mini at R<60 | G0.0, S4 |
| R10 | staging upload too slow (0.44 GB) | 0.20 | medium | 15-min budget; parallel scp; HF-hub fallback; replay-only last resort | staging |
| R11 | host-level failure | 0.15 | high | save every 1,000; gate copies; early local pull; deterministic rebuild | S5 |
| R12 | γ calibration transient > +0.10 / recovery stalls | 0.30 | medium | C0/C1 fallback; warmup 300 if >+0.10; LR hot-reload; dev-slice monitoring | G1, G2 |
| R13 | data-build bug (row width, wcode/pad, chat arithmetic, split) | 0.20 | high | G0.1 `ALL PASS` + unit tests (width/pad/eos/single-doc fraction/chat assert/dev-eval disjoint) before spend | G0.1–G0.2 |
| R14 | eval noise / over-claim | 0.20 | medium | 120 needles/depth, paired CI, Holm, doc-cluster bootstrap, pre-registered T2 | G3 |
| R15 | price drift / host unavailable | 0.10 | medium | G0.4 price check; data is portable | G0.4 |

---

## 8. Evaluation protocol (single source of truth)

### 8.0 γ precision (B2 fix) and loaders

Every evaluator loads the model bf16, then **reloads each `blocks.*.msr.gamma` from `model.safetensors`
as `torch.float32`, copies it into the parameter and pins it (`requires_grad=False`) before
`.to(device)`**; it asserts the reloaded values equal the checkpoint/manifest values and prints the dtype.
`calibrate_gamma.py` asserts `config.use_gla == true` (γ is an `nn.Parameter`) and refuses a source whose
SHA256 differs from the G3/G4 export record. G0/G1 record both dtypes: training model = **fp32**
(`from_pretrained(model_dir)` has no dtype arg, `train.py:642`; `TrainingArguments(bf16=True)` keeps
master weights fp32), evaluator = **fp32 pinned**. bf16 γ (0.9999→1.0 at ulp 0.0039) is used **only** for
the explicitly labelled "repair-comparable" 2 k number.

### 8.1 Metrics

**(a) 2 k criterion (short-context regression).** `longctx_eval --criterion` (fp32-γ), 5 files,
4,454,400 tokens, seq 2,048, chunk 128, fast chunkwise. Pre-registered **both**: total vs C-end
(`≤ +0.10` T2 / `+0.05` T1) and incremental vs calibrated base G1 (`≤ +0.05`/`+0.02`); the
C-end→G1 decomposition (calibration cost) is reported separately. The repair-comparable bf16 number is
printed alongside.

**(b) Within-document by-position loss (primary).** From `val_docs` (window inside one document):
for S ∈ {4,096, 8,192, 16,384, 32,768}, windows = floor(n/(S+1)) per doc; 8 buckets; long-tail = last
25 %; slope = last−first. **Aggregate per document first**, then a **document-cluster bootstrap** 95 % CI
(A-minor); sources with <10 windows are pooled and available-n printed (gutenberg is small). Gates use
the **eval slice**, ≤60 windows/source at G3/G4; dev slice at P0/G2 ≤60 windows/source.

**(c) Needle-in-haystack (primary retrieval; A-M1 fix).** 120 items/depth at every gate (16 k; 60/depth
for 8 k/4 k), depths {0.1, 0.5, 0.9}, haystack = held-out L1 docs (dev/eval slice respected), 70 % zh /
30 % en. Needle text and digit ids as in v1 (ids measured: `" 0"…" 9"` = 1907, 378, 752, 918, 1130,
1124, 1357, 1459, 1516, 1525). **Pre-registered primary endpoint: digit accuracy at 16 k, pooled over the
3 depths, languages equal-weighted, eval slice; paired 95 % CI (item-level) must exclude 0.** Secondary
cells (per-depth, per-language, 8 k/32 k) are Holm-adjusted. Null arm (needle absent) and item accuracy
reported; digit priors controlled by the null arm.

**(d) Within-document two-arm marginal (replaces the flat proxy as the gate; A-minor fix).** From a
within-doc window of S tokens: **arm A** = `forward(x[S−512:], offset=S−512)`, CE on the last 256;
**arm B** = `forward(x[256:S], offset=256)`, CE on the last 256; `Δ_marginal_long = CE_A − CE_B` (do the
extra S−768 tokens help?). P0 records the baseline; thresholds +0.03 (T2)/+0.05 (T1) are provisional
until that baseline exists. The `plan_eval --seq-len 16384 --ctx-ablation` number is reported as a
**labelled flat-window proxy** only.

**(e) chat-val.** `scripts/longctx/chat_val.py` = the repair executor's 833-window protocol
(unweighted CE on `chat_pack_v13` val, chunkwise, bf16, batch 4); anchor `v21_export = 2.4741 ±0.002`.

**(f) 32 k zero-shot.** seq 32,768, batch 1, inference only: within-doc by-position (37 hold-out
windows available; 30 used) + needle (60 items, depths 0.5/0.9). No training gate.

**(g) γ-revert diagnostic (A-M5).** At G4 on the final export: copy the checkpoint, revert **only** the
calibrated heads' γ to their C-end values (same script machinery, no training), run 16 k bypos (eval
slice) + 120 needles @16 k; Δ = calibrated-model metric − reverted-model metric; report as the
calibration contribution.

**(h) Liveness/export.** In-run fp32 `[gamma]` lines + live ratio; final `verify_export`: exactly
**365 keys (20 γ)**, 0 `_orig_mod.`, `from_pretrained` loads (asserted, not printed).

### 8.2 Exact commands (runbook; first-60-min block in §13)

```bash
export PATH=/root/miniconda3/bin:$PATH
export RETNET_FAST_CHUNKWISE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
unset RETNET_FUSED_CE RETNET_ALLOW_FUSED_CE
# 0) data (instance CPU; GPU box stays up, O4)
python scripts/longctx/build_longctx_data.py audit          # ALL PASS incl. minhash + single-doc fraction
# 1) P0 rate gate
python run_task.py --config tasks/longctx_probe_eager.json  # 20 steps
python run_task.py --config tasks/longctx_probe_comp.json   # 60-200 steps, compile
# 2) gamma calibration (dev slice, fp32-pinned evaluator)
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout --audit-only --out logs/longctx/gamma_audit.json
for c in C1 C3; do python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \
  --dst checkpoints/longctx/base_c${c#C} --candidate $c; done
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c1 --tag g1_cal_c1 \
  --criterion --dev-slice --gamma-fp32
# 3) baseline suite on the selected base (dev slice; 32k once; chat-val)
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_g16k --tag g1_base \
  --criterion --ctx --bypos --seqs 4096,8192,16384 --needle --needle-items 120 --dev-slice --gamma-fp32
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_g16k --tag g1_32k \
  --bypos --seqs 32768 --needle --needle-items 60 --gamma-fp32
python scripts/longctx/chat_val.py checkpoints/longctx/base_g16k g1_base
# 4) the run (or the §6.3 trim)
nohup python run_task.py --config tasks/longctx_run.json > logs/longctx/run1.out 2>&1 &
# 5) gates: copy checkpoints out of rotation first, then eval the right slice
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/gates/g2_7000 --tag g2 --dev-slice \
  --criterion --bypos --seqs 16384 --needle --needle-items 120 --gamma-fp32
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/gates/g3_10800 --tag g3 --eval-slice \
  --criterion --bypos --ctx --seqs 4096,8192,16384 --needle --needle-items 120 --gamma-fp32
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/run1 --tag g4 --eval-slice \
  --criterion --bypos --ctx --seqs 4096,8192,16384,32768 --needle --needle-items 120 --gamma-fp32
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/run1 --tag g4_gamma_revert \
  --gamma-revert-to checkpoints/retnet_500m_repair_heldout --bypos --seqs 16384 --needle --needle-items 120
python scripts/longctx/chat_val.py checkpoints/longctx/run1 g4
python run_task.py --ctrl next-checkpoint   # only on a stop rule
```

### 8.3 New evaluator (`scripts/longctx/longctx_eval.py`, ~500 lines) and tests

Args: `--model`, `--tag`, `--criterion`, `--ctx`, `--bypos`, `--needle`, `--seqs`, `--needle-items`,
`--needle-depths`, `--dev-slice|--eval-slice|--all`, `--gamma-fp32` (default), `--gamma-revert-to DIR`,
`--batch 2`, `--out`. It reuses `scripts.repair.plan_eval._windows/_ce_from_logits` for the 2 k criterion
(single source of truth) and implements within-doc windows, needle, 2-arm marginal and the revert mode.
Tests (`tests/test_longctx_eval.py`, 8): fp32 pin restores exact manifest values; index/window
arithmetic; needle insertion position and answer ids; deterministic with seed; null arm differs; 2-arm
geometry; revert mode changes only γ; criterion wrapper equals `plan_eval` on a fixed sample.

---

## 9. Execution checklist (gate-by-gate)

**0 — pre-flight (CPU, free).** `git rev-parse HEAD` = f378a1d; `pytest tests -q` ≥**82** (66 repair +
16 new); `plan_tests --slow` 10/10; `--dry` all configs; `python -m py_compile`; C-end export present +
SHA256; local data build sanity (`--limit-tokens 10M`); **G0.0 balance read** after repair's bill.
**1 — staging (GPU box up, 15 min ≈¥3.49).** Upload 0.44 GB; instance-side `mixes`/`chatslice`/`valpacks`;
`audit` **ALL PASS** (single-doc 90/60, chat arithmetic, reply share, minhash); `df -h` ≥25 GB.
**2 — P0 first hour (≤¥8, §13).** Rate gate (§2.5) + γ C1/C3 step-0 costs (dev, fp32) → candidate;
record `R16`, memory, cache.
**3 — P0 baseline (≈15 min, ≈¥4.2).** Full baseline suite on `base_g16k` (dev slice, 32 k once, chat-val);
γ dtype check; `Δ_marginal_long` baseline; §6.3 trim applied to `plan_longctx.json` **before** launch.
**4 — run.** Launch; first 5 min: `[preflight]`, `seq_len=16384`, `stage A1`, compiled steady rate,
finite eval; G2 at 7,000 (copy `g2_7000`); G3 at 10,800 (copy `g3_10800`, eval slice); G4 at 13,000;
check S1–S10 at every 1,000-step eval; `[gamma]` and disk recorded.
**5 — final (≈0.6 h).** Export `longctx_16k`; `verify_export` 365/20/0; γ-revert diagnostic; chat-val;
32 k probe; pull exports + logs local **before** shutdown; shut down; write the result table
(T2/T1, decomposition, passes, spend) and `RESULT.md` for the phase.

---

## 10. Code deliverables (prerequisite; none exist yet)

| file | lines | acceptance |
|---|---:|---|
| `scripts/longctx/build_longctx_data.py` | ~400 | `audit` ALL PASS on 10 M-token dry run + full build; single-doc fraction 90/60; chat assert; minhash |
| `scripts/longctx/calibrate_gamma.py` | ~160 | 365 keys = 20 γ + 345 equal; `use_gla=true`; sha256 chain; `n_changed`; manifest |
| `scripts/longctx/longctx_eval.py` | ~500 | fp32 pin; dev/eval slices; within-doc bypos; needle 120/depth + primary endpoint; 2-arm marginal; γ-revert; criterion wrapper equals `plan_eval` |
| `scripts/longctx/chat_val.py` | ~50 | `v21_export` = 2.4741 ±0.002 |
| `tasks/plan_longctx.json`, `tasks/longctx_run.json` | — | `--dry` prints exact command; packed stages |
| `tasks/plan_longctx_probe.json`, `tasks/longctx_probe_{eager,comp}.json` | — | 20/60 steps; `save_steps=1e6`; no checkpoint from smoke |
| `tasks/plan_longctx_8k.json`, `tasks/longctx_8k_fallback.json` | — | seq 8,192, batch 4; `--dry` |
| `tests/test_longctx_data.py` | ~180 | 8 tests: width/dtype, eos count, single-doc fraction, chat arithmetic+reply share, hold-out disjoint, dev/eval disjoint, minhash stub, L2 exclusion |
| `tests/test_longctx_eval.py` | ~180 | 8 tests: §8.3 |

**No changes to `retnet_hf/*.py` or `scripts/repair/*.py`** (verified list in v1 §10 / A.6). Owned by one
author; Lead runs `pytest`/`--dry`/hash check before authorising GPU time.

---

## 11. Rejected alternatives (updated)

1. **32 k training in Tier 0** — ¥15.4 for 0.3 B + would cut the 16 k run below the T2 line; one rung at
   a time (Tier 1).
2. **Post-training only** — moves chat, not the window; §5 B-alone priced at ¥24.1 and makes no 16 k claim.
3. **Global γ reset** — measured +1.60 nat ⇒ 32 B tokens ≈ ¥1,230 of recovery.
4. **GLA-S training now** — ¥5.7–9.5 for a 2 k pilot; O3 defers it (identity checks only if R≥¥80).
5. **Fresh data acquisition as the main source** — pipeline risk (v21: ten data bugs); O5 clean local
   pool measured sufficient for 0.85 B at 2.8 passes.
6. **Progressive 4 k→8 k→16 k runs** — 2 cold starts ≈¥4.6 + transients; the 16 k run is cross-evaluated
   at 4 k/8 k for free; progressive is the declared fallback.
7. **`pretrain_v2`-only 16 k (no long docs)** — docs capped at 8,000 chars (`prepare_pretrain_v2.py:102`),
   so it can only teach multi-doc windows; last-resort demonstration only.
8. **v22 `hf_pack_ctx16k` (60 % code)** — would push a chat-repaired model back into code; ≤20 % replay
   only if found on the instance.
9. **RoPE PI/NTK/YaRN** — no position table; the analogue is decay calibration (§2).
10. **No-GPU staging (O4)** — **rejected by measurement**: AutoDL 无卡 CPU quota `cpu.max = 50000
    100000` (0.5 core) makes the build ~2 orders of magnitude slower; staging is GPU-instance time.
11. **Community corpora in the published lineage (O5)** — `scholar_novels`/`moegirlpedia` excluded from
    the published-export data; research-only label if used later.
12. **Best-checkpoint headline** — selection bias 0.02–0.04 nat; headline = final checkpoint.
13. **Start from the chat export** — weaker pretrain base; O1 fixed C-end.

---

## 12. Lead decisions recorded (final) and residual confirmations

| id | decision | effect in v2 |
|---|---|---|
| O1 | base = C-end held-out export | §1.1, §4.3 |
| O2 | keep A3 chat tail | §4.1, §5 |
| O3 | no GLA training from Tier 0; identity checks only if `R ≥ ¥80` | §6.4 |
| O4 | no no-GPU staging; staging = GPU-instance time (0.5-core measured) | §3.5, §6.2 |
| O5 | publishable-clean pool (Wikimedia+Gutenberg) | §3.1–3.4, §6.5 |
| O6 | Tier-1 order a→b→c | §6.4 |

Residual confirmations only: (i) if `R` at G0.0 is in [60,70), the §6.3 trim formula applies automatically;
(ii) if the Lead prefers the O3 identity block inside the ¥60 cap, A2 drops by 840 steps.

---

## 13. Execution timeline, go/no-go line, and the first 60 minutes (≤¥8)

**Timeline (anchored to repair).**
- **01:00** R2 training done; **01:00–01:40** repair exports + G3/G4 verdict; **G0.0** balance read.
- **01:40–01:55** staging (GPU box stays up; upload 0.44 GB + instance build, ¥3.49); `audit` ALL PASS.
- **01:55–02:40** **first-60-min block** (below, ≤¥8): rate gate + γ C1/C3 step-0 costs → candidate.
- **02:40–03:00** baseline suite (dev slice + 32 k once + chat-val, ≈¥4.2); apply §6.3 trim; select
  `base_g16k`.
- **03:00** **GO/NO-GO** (line below); launch `nohup python run_task.py --config tasks/longctx_run.json`.
- **03:00–05:50** run (13,000 steps ≈2.8 h); G2 at 7,000 (~04:30), G3 at 10,800 (~05:20).
- **05:50–06:30** G4 + γ-revert + chat-val + 32 k probe + export/verify + local pull; shutdown.

**Single go/no-go line (Lead signs):**
> **GO iff** (G0.0 `R ≥ 60` and spend cap armed) **and** (G0.1 `audit` ALL PASS incl. single-doc fraction
> 90/60 and minhash PASS) **and** (G1 candidate cost ≤ +0.10 and fp32-γ dtype verified) **and**
> (`R16 ≥ 1.25 it/s` compiled-or-eager, peak ≤88 GiB) — otherwise apply the §6.3 trim (R16 1.05–1.25) or
> run the 8 k fallback (R16 < 1.05) or stop.

**First 60 minutes — exact commands, ≤¥8 (target ¥7.5; the ¥2.10 contingency absorbs a slow compile):**
```bash
# T+0 (staging, 15 min, ¥3.49): upload the locally built pack, then on the instance:
python scripts/longctx/build_longctx_data.py mixes
python scripts/longctx/build_longctx_data.py valpacks
python scripts/longctx/build_longctx_data.py chatslice
python scripts/longctx/build_longctx_data.py audit        # ALL PASS, else STOP (no spend beyond staging)
# T+15 (gamma step-0 costs, dev slice, fp32, 5 min, ¥0.93):
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout --audit-only --out logs/longctx/gamma_audit.json
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout --dst checkpoints/longctx/base_c1 --candidate C1
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout --dst checkpoints/longctx/base_c3 --candidate C3
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c1 --tag g1_cal_c1 --criterion --dev-slice --gamma-fp32
python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c3 --tag g1_cal_c3 --criterion --dev-slice --gamma-fp32
# T+20 (rate gate, 12-16 min, ¥2.8-3.7): eager 20 steps, then compiled 60 steps; hard abort at 15 min compile
python run_task.py --config tasks/longctx_probe_eager.json
python run_task.py --config tasks/longctx_probe_comp.json
# T+36..60: record R16/memory; run the baseline suite (≈15 min, ≈¥4.2); pick base_g16k; GO/NO-GO line.
```
Block cost: ¥3.49 (staging) + ¥0.93 (γ) + ¥2.8–3.7 (rate) = **¥7.2–8.1**, within the ≤¥8 target (the
¥2.10 contingency covers the compile-time tail). **No long training starts before the GO line.**

---

## Appendix A — measured evidence (refreshed for v2)

### A.1 γ of `v21_export` [measured locally] and the G1 attribution (E1-A fix)
`min 0.105665 · p25 0.21362 · p50 0.56596 · p95 0.989637 · max 0.998853`; heads `≥0.5: 241/440`, `≥0.9: 66`,
`≥0.98: 33`, `≥0.99: 22`, `≥0.995: 16`, `≥0.999: 0`, `≥0.9999: 0`. Config: 504,179,896 params, 20 layers,
22 heads, d_model 1408, ffn/value 2816, vocab 20,000, chunk 128, chunkwise, tied embeddings,
`growth_old_dim 768`, `prompt_loss_weight 0.1`. The **"9/440 ≥0.999"** figure is **G1** (step 14,000,
`RUN_STATE.md` 13:07–13:30), not G2; the C-end distribution is measured at P0 (§4.2).

### A.2 `pretrain_v2` (replay pool)
62 files: CFE-zh 1,013,826,215 / 842,388 docs (max doc 10,706 tokens); wiki_zh 202,958,320 / 119,022;
fineweb 504,765,133 / 548,937; cosmopedia 403,355,751 / 435,046; math 151,922,835 / 120,048; poetry
30,418,286; **skypile 504,097,083 / 710,028 (excluded)**; val 5,470,698. Train total incl. skypile
2,811,343,623 → **replay = 2,307,246,540 (minus skypile)**. Doc cap `--max_chars 8000`
(`prepare_pretrain_v2.py:102`). Eos id 2; v21 mixes 0.104–0.112 %. `val_pack` 2,175×2,049;
`chat_pack_v13` 269,561×2,049 train + 833 val, 552,330,489 packed / 536,204,454 valid (reply
358,896,326 / prompt 144,461,792 / plain 32,846,336).

### A.3 Clean long-doc pool + tokenizer [measured locally, full-file scan 2026-10-27]
Sources: `wikisource_zh.jsonl` (58,009 raw docs), `wikisource_en.jsonl` (51,998),
`gutenberg_plain.jsonl` (25). Measured: **27,266 docs ≥4 k / 353.0 M tokens**; **L1 4,531 docs /
163.27 M**; L2 22,198 / 183.02 M; hold-out 537 docs / 6.73 M (L1 99 / 3.12 M); L1 packed rows 12,812 /
209.92 M slots (real 77.8 %); real-token fractions per source (tok/byte): zh 0.4128, en 0.2822,
gutenberg 0.2978; CJK char fraction 0.802 / (en) / 0.653-analogue measured previously on moegirl only.
Tokenizer `data_cache/pretrain_merged/bpe_tokenizer.json` SHA256
`ABC0EAFA2DFE8067741FE1F6430F532DCE1D9FB47182633278E9BD4F674F2DBB` (identical to `chat_pack_v13`);
vocab 20,000, pad 0, bos 1, eos 2; digit ids `" 0"…" 9"` = 1907, 378, 752, 918, 1130, 1124, 1357, 1459,
1516, 1525; tokenizer throughput measured 1.10–3.10 M tok/s (CPU). Hold-out within-doc windows:
1,399 / 530 / 157 / 37 at 4 k / 8 k / 16 k / 32 k; needle-capable docs 99 @16 k, 24 @32 k.
*(v1 Appendix A.3's raw-byte figures were within 0.1 % of the current files; v2 uses the doc/token
measurements above, which are the quantities the plan depends on.)*

### A.4 Evaluation windows
Flat criterion val (5 files, `*_val.npy`): 2,175 / 1,088 / 543 / 270 / 134 windows at 2 k / 4 k / 8 k /
16 k / 32 k (4.45 M / 4.46 M / 4.45 M / 4.42 M / 4.39 M tokens). Within-doc hold-out windows as A.3.
Monitor pack 100 × 16,385 = 1.64 M tokens.

### A.5 Decay arithmetic
`w(16384)=γ^16384`: 0.9999→0.194; 0.99995→0.441; 0.99999→0.849; half-lives 6,931 / 13,863 / 69,315;
design h=12 (`1−2^−17`) → 90,867; 16 k needs γ ≥ 0.99986 (w≥0.1), 32 k γ ≥ 0.99993.

### A.6 Repo measurements cited
Throughput 1.66 it/s = 108,760 tok/s (`RUN_STATE.md`); memory 76.1 GiB @32,768 tokens/GPU and 147.4 @65,536
(`docs/31` §6.5.2); v22 16 k attempt 81 GiB, killed at step 2 on compile time (`docs/32` §4,
`docs/33` §21–23); 272 M 512→2,048 tok/s drop 16 % (`docs/11` §6.2); Δ_ablate +0.2514 / Δ_marginal
+0.0228 (G0.6 `P0_EVIDENCE.md`), G1 +0.2011, G2 +0.2075/+0.0202 (`RUN_STATE.md`/`RESULT.md`); γ1/γ2
step-0 costs +0.0194/+0.0931; dose–response (`LEAD_MEASUREMENTS.md` §3); chat-val anchor
`_chat_val.py` v21_export 2.4741; GLA-S costs/decision (`GLA_FINAL_DECISION.md`); balance ¥144.50
(user-confirmed via Lead, 20:07 2026-10-27).

### A.7 Still unmeasured (resolved at/ before P0)
C-end γ distribution + candidate costs; 16 k steady rate/compile/`max_memory_allocated`; dev/eval
by-position and needle baselines; chat-val of the C-end; upload rate; minhash overlap result. **The plan
refuses to start the long run without every G1 baseline.**

---

## Appendix B — new-code specifications (updated)

### B.1 `build_longctx_data.py` invariants and `audit` output
```
docs:      L1 rows = ceil((n-1)/16384) per doc>=16385, width 16,385, doc-start aligned, tail pad id 0 + wcode 0
mixes:     mixA1 rows = 12,812 L1 + 1,424 replay (90.00/10.00); mixA2 = 12,812 + 8,541 (60.00/40.00)
chat:      flatten(wcode!=0) -> 32,724 x 16,385 = 536,182,740; dropped 21,714; reply share 66.93 %
valpacks:  val_16k_flat/val.ids.npy (100,16385) int16 + val.wcode.npy (100,16385) uint8
audit:     [widths] [eos L1 0.00216% PASS] [single-doc A1 90.00% A2 60.00% PASS]
           [chat rows*16385 == valid-dropped PASS; reply 66.93% >=55% PASS]
           [holdout & train disjoint PASS; dev & eval disjoint PASS]
           [minhash vs pretrain_v2/skypile/chat: max containment X%, docs>20%: N -> PASS/EXCLUDE]
           ALL PASS
```
Hard failures: missing source; tokenizer mismatch; row width; wcode/pad invariant; arithmetic assert;
disjointness; minhash PASS rule.

### B.2 `calibrate_gamma.py`
Candidates as §2.2; source SHA256 checked against `logs/longctx/cend_export.sha256` (written at G0.3);
`config.use_gla == true`; writes `model.safetensors`/`config.json`/`gamma_manifest.json` with per-head
before/after γ, `γ^128`, `n_changed`; assert **365 keys: exactly the 20 γ tensors differ, 345
`torch.equal`**; `--audit-only` fails if the C-end export is absent.

### B.3 Needle generation (deterministic)
For each (eval-slice doc ≥ S+128, depth d, item i): `digits = Random(sha1(doc_sha1 + f"{S}-{d}-{i}"))`
sample 5 distinct digits; needle zh `【重要提示】保险箱密码是 4 8 3 7 1。`, en `IMPORTANT: the safe
passcode is 4 8 3 7 1.`; haystack = first `S − len(needle) − len(query) − 2` tokens **of one document**;
insert at `round(d·(len(haystack)−1))`; query as v1; score teacher-forced CE on the 5 digit tokens +
argmax over 10 digit ids at each answer position; null arm = needle absent; forward uses exactly S+1
tokens (test m5-B); 120 items/depth at gates (60 @8 k/4 k, 60 @32 k), 70 % zh / 30 % en.

### B.4 `chat_val.py`
Copy of the repair executor's script: 833 windows, unweighted CE on `ids[:, :-1]→ids[:, 1:]`, bf16
chunkwise, batch 4; anchor `v21_export = 2.4741 ±0.002`.

### B.5 Test list (16 new tests)
Data (8): L1 row width/pad/wcode; eos count; single-doc fraction 90/60 from provenance; chat arithmetic
& reply share; hold-out/train disjoint; dev/eval disjoint; L2 not referenced by any mix; minhash stub on
synthetic docs. Eval (8): fp32 pin exactness; val_docs index/window arithmetic; needle position/ids;
determinism; null arm; 2-arm geometry; γ-revert changes only γ; criterion wrapper equality.

---

## Closing — the go/no-go line the Lead signs

> **GO iff** `R ≥ 60` at G0.0 (spend cap armed) **and** G0.1 `audit` ALL PASS (single-doc fraction
> 90/60, chat arithmetic, minhash PASS) **and** G1 candidate step-0 cost ≤ +0.10 with fp32-γ dtype
> verified **and** the measured 16 k rate `R16 ≥ 1.25 it/s` at ≤88 GiB peak.
> **Else:** trim per §6.3 (1.05 ≤ R16 < 1.25), run the 8 k fallback (R16 < 1.05), or stop and report.
> Execution order and the ≤¥8 first hour are §13; nothing long-running starts before this line.


