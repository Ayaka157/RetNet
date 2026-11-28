# 8K-ARCH — extending the completed 2k-chat v21.3 RetNet-0.5B to effective 8k (≤¥170 / ≤10.17 GPU-h)

Status: proposal for task-11. Read-only: no GPU, no SSH, no training, no file changes outside this
document. All quoted code/doc lines are from the current mainline (2026-11-12).

## 0. Constraints and current facts

- Budget: **¥170 = 10.17 GPU-h at ¥16.72/h** (task statement). The repo's listed AutoDL price is
  ¥13.97/h (AGENTS.md/Hardware); at that price the same ¥170 is 12.2 h. Use the task's ¥16.72/h as
  the planning ceiling and verify billing before starting.
- Base model: **v21.3-chat**, released demo: behaviour 0/18 cap-hit, median 63 tokens, held-out
  2,5914 (=seed +0.0016), weights documented at `checkpoints/posttrain/chat_main_v211_replay`,
  SHA256 `40a919bc…`, HF commit `1cdd244` (`docs/RESULTS.md:151-172`; `docs/VERSIONS.md:37`).
  **The local tree does not contain that checkpoint** (only `base_C1`, `chat_main_v211_4k_preview`,
  `chat_merge_a50` exist locally) — staging must fetch it from the HF hub and verify the SHA. This is
  a hard prerequisite, not an assumption.
- Prior evidence that defines what is realistic:
  - v21.2 long-context run (13,000 steps @16k, 0.852 B tokens, full FT): 2k criterion **+0.064**,
    16k within-doc long-tail **−0.690**, needle@16k 0.0978 ≈ chance 0.10 (`RESULTS.md:47-76`).
  - The gain is a **level shift, uniform over positions**, not context use; the plain-LM gradient
    **shortened every calibrated γ** (max 0.99995→0.99958, all 19 heads down) and destroyed the memory
    it was given (`ANALYSIS.md:316-362`; `RESULTS.md:64-70`).
  - γ calibration alone contributed ≈**0.01 nat** (γ-revert control, `RESULTS.md:64-66`).
  - Retrieval pilot: 1,500 steps needle SFT gave digit 0.1402 vs null 0.1343 (Δ+0.006), item_acc 0.000
    (`RESULTS.md:82-100`); the 2026-11-12 answer-only 16k run overfitted (needle 1.0 but 2k collapsed
    to 4.56 @8k and 6.65 @16k, marginal −0.150/−0.106, `RESULTS.md:175-182`).
  - Therefore the honest target is **8k long-document LM adaptation with chat retained**, not
    functional/retrieval 8k; a true 8k retrieval objective is outside this budget with the current
    evidence.

## 1. Candidate comparison (for the same base and budget)

| method | expected ability | chat-retention risk | code/config work | data need | GPU-h (main) | verdict |
|---|---|---|---|---|---|---|
| **A. Calibrated-frozen γ + 8k within-doc LM + replay repair** (primary) | long-tail 8k **−0.2…−0.5 nat** (level shift), no retrieval; serveable | **medium** (fixed by 30% replay + 1k-step repair, v21.3 recipe) | **none in `retnet_hf/`**: `freeze_gamma` exists (`train.py:604,662-671`), plan/seq support (`plan.py`), `_FlatStage`/`_PackedStage` re-slice any `seq_len` (`data.py:51-97`), rotation is generated per forward (`modeling_retnet.py:166-169`), kernel accepts 8192 (`retention_fast.py:103-104`) | rebuild 8k packs from existing `data_cache/longctx/tokens`; replay `pretrain_v2`; chat `chat_pack_v13` | 2.4 | **recommended** |
| B. GLA-S input-dependent gates (`gla_rank=8`) on top of A | per-token decay could hold 8k beyond the static horizon; unproven at 0.5B/this token budget; kernel +14.7% at 2k (earlier measurement) | low at init (function-preserving) but core unfreeze = A's risk + kernel | code exists: `retnet_hf/gla_kernel.py` (HeadGate, G=1; G>1 raises `NotImplementedError`), `modeling_retnet.py` gla_rank wiring, `train.py:626-644` P8.2 load, conversion `scripts/repair/gla_convert.py`; **export is training-only** (recurrent/parallel stay scalar) → not a serveable chat model | same as A | 1.2–1.6 (+eval) | optional stage-2 experiment, not primary |
| C. LoRA/adapters | adapters can fit 8k data but **cannot extend the memory horizon** unless combined with γ calibration; expected long-tail −0.1…−0.3 | **lowest** (base frozen) | no PEFT/LoRA code in repo; add dependency + wrapper + tests (local, free) | same as A | 1.5–2 | fallback if A damages chat |
| D. Partial freezing (layers 0-11 frozen, 12-19 + γ frozen) | long-tail −0.2…−0.4, less forgetting | **lower than A** | add `--freeze_layers` (~15 lines in `train.py`) or a pre-trainer script; test | same as A | 2.4 | fallback for chat safety |
| E. Chunk/state capacity | none: state is fixed `[kd,vd]` per head; chunk 128→256 only trades launch overhead for double `inner` memory `[B,H,L,C]` (dominant term); **not a context mechanism** | none | chunk_size config only | none | — | reject |
| F. Hybrid/RAG (no training) | retrieved passages into the existing 2k window; works for document QA, **not** in-model 8k LM; chat unchanged | **none** | serve-side retrieval index + prompt packing | long-doc corpus (exists) | ~0 GPU | complement/product option, not the model extension |

## 2. Primary recommendation — A, with B as an optional second stage

**Do A: start from v21.3-chat, install 8k-capable decays, then train 8k within-document LM with
replay, then repair chat at 2k.** Rationale: the project has already measured that (i) γ calibration
is cheap but contributes only ≈0.01 nat, (ii) the LM/data is the real lever (v21.2 −0.69 at 16k), and
(iii) the plain-LM gradient shortens γ unless it is frozen; A fixes exactly that failure (freeze),
keeps chat with the proven v21.3 recipe, needs **no `retnet_hf` changes**, and produces a model whose
chunkwise training function equals its recurrent inference function (scalar γ) — so it is serveable.
GLA (B) is the only option that changes the decay *mechanism*, but its expected marginal gain over a
frozen-calibrated-γ model is unproven at this scale, its kernel is slower, and its export cannot be
served without additional decode-path work; spend on B only if the probe shows the static horizon is
the binding constraint and the budget still allows a second stage.

### 2.1 Decay preparation (CPU/free)

1. Fetch/verify base: `checkpoints/posttrain/chat_main_v211_replay` from HF
   `Ayaka157/RetNet-0.5B-v21.3-chat` commit `1cdd244`, assert SHA256 `40a919bc…` (`RESULTS.md:169-171`).
2. Calibrate (C1, 20 heads): `python scripts/longctx/calibrate_gamma.py --src <v21.3> \
   --dst checkpoints/posttrain/base_8k_c1 --candidate C1` — top-1/layer → `max(γ,0.99995)`;
   w(8192)=0.66 per calibrated head; 2k step-0 cost of C1 in the 16k round was +0.0243 nat
   (`ANALYSIS.md:343-346`), re-measure at 8k in the probe. Keep `gamma_manifest.json` (365 keys, 20 γ,
   345 others; assert only γ changed).
3. Freeze γ **before** the optimizer: task config `"freeze_gamma": true`; implementation is
   `train.py:662-671` (sets `requires_grad=False` after load/preflight, before Trainer/optimizer),
   forwarded by `run_task.py` in both branches. This is the fix for v21.2's memory destruction.

### 2.2 Data (local CPU, free; reuse existing packs)

Existing `data_cache/longctx/tokens/{wikisource_zh,wikisource_en,gutenberg}.ids.npy` are the raw
per-document streams; `build_longctx_data.py` explicitly supports an 8k rebuild
(`--seq-len 8192 --from-tokens`, docstring lines 8-35) and every mode takes `--seq-len`. Build:

```bash
python scripts/longctx/build_longctx_data.py docs      --seq-len 8192 --from-tokens --out-root data_cache/longctx8k --force
python scripts/longctx/build_longctx_data.py valpacks  --seq-len 8192 --out-root data_cache/longctx8k   # 100-row 8k monitor pack
python scripts/longctx/build_longctx_data.py chatslice --seq-len 8192 --out-root data_cache/longctx8k   # chat rows re-cut to 8,193
python scripts/longctx/build_longctx_data.py audit     --seq-len 8192 --out-root data_cache/longctx8k   # requires PASS
```

Long-doc data: L1 packs are (rows, seq_len+1) packed rows with `wcode` 1=real/0=pad and every row
starts at a document offset (`build_longctx_data.py:8-10,121-160`), i.e. windows are within-document —
this is the data the 8k run must use (do **not** flatten it back to a cross-document stream).
Replay: `data_cache/pretrain_v2` flat int16 shards, used with `mode:"flat"` (re-sliced by `_FlatStage`,
`data.py:89-97`). Chat replay: `data_cache/chat_pack_v13` re-cut by `chatslice` (2-D packed rows,
`_PackedStage` assert `rows == seq_len+1`, `data.py:64-65`).

### 2.3 Configs (new files only)

`tasks/post_8k_lm.json`:
```json
{"name":"post_8k_lm","model_dir":"checkpoints/posttrain/base_8k_c1",
 "output_dir":"checkpoints/posttrain/lm8k","plan":"tasks/plan_8k_lm.json",
 "nproc":2,"master_port":29541,"precision":"bf16","mode":"chunkwise","chunk_size":128,
 "batch_size":4,"grad_accum":1,"dataloader_workers":0,"optim":"adamw_bnb_8bit",
 "grad_checkpoint":false,"compile":true,"compile_mode":"max-autotune-no-cudagraphs",
 "fast_chunkwise":true,"no_decay_1d":true,"freeze_gamma":true,"eval_batch_mult":1,
 "save_total_limit":4,"save_steps":1000,"eval_steps":1000,"seed":20261112,
 "resume":false,"auto_restart_max":0,"restart_wait_min":3}
```
`tasks/plan_8k_lm.json`: `seq_len 8192`, `min_free_gb 20`, `lr {peak 5e-6, min 1e-6, warmup 100}`,
`save_steps=eval_steps=1000`, `val_dir data_cache/longctx8k/val_8k_flat`, and 13 repeated
3-stage cycles (stage granularity is how the plan runner mixes data without a new pack format):

| stage | data_dir | mode | steps × cycles | share |
|---|---|---|---:|---:|
| long8k | `data_cache/longctx8k/longdocs_l1` | packed | 700 × 13 = 9,100 | 70% |
| replay2k | `data_cache/pretrain_v2` | flat | 200 × 13 = 2,600 | 20% |
| chat8k | `data_cache/longctx8k/chat8k` | packed | 100 × 13 = 1,300 | 10% |
| **total** | | | **13,000 steps = 0.852 B tokens** | |

At 65,536 tokens/step this equals v21.2's token budget; 8k rows are cheaper per token than 16k. A
single mixed packed dir can replace the 3-stage cycles if preferred (same ratios); the stage route
avoids new pack-format code.

Repair config `tasks/post_8k_repair.json` + `tasks/plan_8k_repair.json`: from `lm8k` final export,
1,000 steps, seq 2048, batch 16/GPU, lr 2e-6 constant/warmup 50, `freeze_gamma: true`, stages
`chat_if_surgical` 500 packed + `pretrain_v2` 500 flat, `val_dir data_cache/val_pack`. This is the
v21.3 recipe that restored an 8k-SFT criterion from +0.108 to +0.0016 (`RESULTS.md:155-171`).

### 2.4 8k training sketch, gates, and stop rules

| phase | steps | GPU-h @1.5 it/s | ¥ @16.72/h | gate |
|---|---:|---:|---:|---|
| probe §3 | — | ≤0.30 | ≤5 | rate/memory/γ/8k baseline |
| 8k LM + replay | 13,000 | 2.4 + 0.2 compile | 43 | loss decreasing; 2k criterion after 1k-step evals ≤ seed+0.05 (else stop) |
| repair 2k | 1,000 | 0.35 | 5 | chat/criterion recovered |
| gates/export | — | 0.5 | 8 | below |
| staging (GPU if not no-GPU) | — | 0.4 | 7 | data/model SHA |
| **total core** | | **≈3.9** | **≈68** | leaves ≈6.3 h / ¥102 for one retry |

Gates (all measured, `longctx_eval.py` / `plan_eval.py` / `chat_behaviour_suite.py`;
`check_export_gamma.py`):
1. **8k within-doc long-tail** (val_docs hold-out, ≥60 windows/family, `--bypos --seqs 8192`):
   Δ vs v21.3 seed **≤ −0.20** (T1) / ≤ −0.10 (T2). This is the primary deliverable claim.
2. 8k two-arm `Δmarginal` (plan_eval flat proxy at `--seq-len 8192 --ctx-ablation`): **report only**
   (v21.2 showed no gain: +0.0418→+0.0407 at 16k).
3. 2k held-out criterion (5 files): ≤ seed **+0.02**.
4. Chat behaviour on **≥50 prompts** (18 is underpowered; cap≤10% ⇒ ≤1/18 vs 2/18=11.1% is noise):
   cap ≤10%, unclosed think ≤2%, median 20–150.
5. γ integrity: `check_export_gamma.py --claim-context 8192 --min-w 0.1 --min-heads 20` and
   `check_gamma_equal.py` (exported γ == base_8k_c1, no drift); export = 365 keys, no `_orig_mod.`,
   `from_pretrained` loads.
6. Chat-val (secondary) and 8k needle (diagnostic only; chance 0.1161 @8k, do not gate).
Rollback: v21.3-chat remains the production/demo model in all cases; label the new export
`v21.4-8k-lab` and release to HF only if gates 1/3/4 pass.

## 3. Falsification probe (≤0.3 GPU-h ≈ 18 min, ¥5) — run before the 13k main

Purpose: kill the cheap-lie versions of the plan before spending ¥40+.

1. (local, free) build v21.3+γ-C1 base and 8k val packs; verify 20 heads with w(8192)≥0.44.
2. (GPU) load base_8k_c1 at 8k, compile, 100 optimizer steps on the mix (batch 4/GPU): record steady
   it/s, peak memory, loss slope. **Decision:** <1.2 it/s → scale the sketch to 6,000 steps
   (0.39 B tokens, 1.5 h) and/or drop batch to 2 + grad_accum 2; compile crash → `--no-compile`
   fallback and re-measure.
3. (GPU) step-0 evals, 2 models × 3 measurements (~4 min): 8k within-doc long-tail (60 val_docs
   windows), 2k criterion (plan_eval), 2k `Δmarginal`. Compare v21.3 vs base_8k_c1.
   **Decision:** if calibration changes 8k long-tail by >0.05, the decay is binding → consider GLA-S
   (B) after A; if ≈0.01–0.02 (expected from `RESULTS.md:64-66`), the LM/data is the only lever →
   spend everything on A and skip B.
4. (GPU) 200-step smoke from base_8k_c1 with the real config: loss must fall and γ must remain
   bit-identical (frozen); abort if NaN/γ drift.

## 4. B — GLA-S second stage (only if the probe says decay is binding)

- What it is: convert a frozen-calibrated base to input-dependent scalar gate (rank 8, 229,240 params
  = 0.045 %): `scripts/repair/gla_convert.py` (in-tree), kernel `gla_kernel.py` (HeadGate; G=1 only;
  G>1 raises `NotImplementedError`, line 22), wiring `modeling_retnet.py` (gla_rank>0 builds gate,
  chunkwise routes to kernel), `train.py:626-644` (GLA-aware bf16 core + fp32 gate load),
  `train.py:787+` (absolute-LR groups). Conversion is function-preserving (fp32 identity ≤1e-4).
- Sketch: gates-only 500 steps at lr 2e-4 (core lr 0, frozen), then unfreeze last 8 layers at 5e-6
  for 3,000–5,000 steps on the same 8k mix; repair 2k 1,000 steps. Kernel overhead measured +14.7 %
  at 2k (eager) → budget 1.2–1.6 h + evals ≈ **¥42–59**.
- Expected: per-token decay can exceed the static horizon, but the LM objective previously shortened
  every decay; P(extra gain over A) ≈0.3–0.5. **Export is training-only** (recurrent/parallel stay
  scalar) → cannot be the served chat model; it is a research artifact only. Do **not** make it the
  primary spend.

## 5. Failure modes and mitigations

- **Chat forgetting** (long-doc LM erodes stopping/style): 30 % replay, LR ≤5e-6, γ frozen, then the
  1k-step 2k repair; gate on behaviour with n≥50; fallback D (partial freezing) then C (LoRA).
- **γ destroyed again**: freeze (`train.py:662-671`) + `check_gamma_equal.py` at every export; the
  v21.2 failure was exactly this (`ANALYSIS.md:341-362`).
- **Data overfit / cross-doc windows**: use the packed within-document 8k packs; long share 70 % = 596 M long tokens ≈3.6 epochs over the 166 M real long tokens (v21.2 did the same at 16k); replay/chat keep it honest.
- **Rate/compile at 8k**: probe first; keep `TORCHINDUCTOR_CACHE_DIR`; fallbacks: no-compile,
  batch 2 + grad_accum 2; long-context runs showed one-time compile, not per-step cost
  (`RESULTS.md` v22 post-mortem noted in 2026-10 plan).
- **Retrieval overfit** (the 2026-11-12 failure): do **not** gate on needle; no answer-only training;
  needle@8k is diagnostic only.
- **Base missing**: v21.3 checkpoint is not in the local tree — fetch and SHA-verify before paying.
- **Price assumption**: ¥16.72/h vs repo's ¥13.97/h; verify instance price; hard stop at ¥150 spend
  or 9.5 GPU-h, keep ≥¥20 unspent until the report.

## 6. Deliverables

New files only: `scripts/longctx8k/` (thin wrappers: `build_packs.sh`, `gate_8k.py`),
`tasks/{post_8k_probe,plan_8k_probe,post_8k_lm,plan_8k_lm,post_8k_repair,plan_8k_repair}.json`,
`docs/research/8K-ARCH.md` (this). **No `retnet_hf/` change** for the primary route; GLA stage uses
the existing GLA code plus a small `--freeze_gate_bias`/freeze-list extension if calibrated bias must
stay frozen (≈10 lines, only for B). Production/demo model stays v21.3-chat; the 8k result is a
labelled lab release with its own eval JSONL/SHA.
