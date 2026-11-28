# TRAINING — stages, plans, gates and the "correct training" checklist

How training is composed and what must be true before, during and after a run. Command reference:
[`../RUNBOOK.md`](../RUNBOOK.md) §3. Criteria definitions: [`EVAL.md`](EVAL.md). Reproduced numbers:
[`RESULTS.md`](RESULTS.md). Data: [`DATA.md`](DATA.md).

## 1. How a run is composed

```
tasks/<run>.json          run config: model_dir, output_dir, plan, nproc, batch, precision, compile,
                          optim, save_total_limit, seed, resume, auto_restart_max
tasks/plan_<run>.json     stage plan: seq_len, stages[] {name, data_dir, mode: flat|packed, steps,
                          min_shards}, lr {peak, min, warmup}, save_steps, eval_steps, val_dir
run_task.py               launcher: validates, builds the per-GPU command, runs DDP, auto-restarts,
                          offers --status/--dry/--monitor
retnet_hf/train.py        one process per GPU; builds the model/data/callbacks from the plan
retnet_hf/plan.py         reads/reloads the stage plan at stage boundaries (hot-reloadable budgets)
```

Legacy released-line training configuration: **2 × RTX PRO 6000 96 GB, DDP (`nproc: 2`), bf16, chunkwise,
chunk 128, AdamW-8bit, batch 16/GPU × seq 2048 = 65,536 tokens/step** (at 16k: batch 2/GPU × 16,384 =
65,536 tokens/step). Measured throughput: 1.56–1.70 it/s (`≈110k tok/s`) at 2k; 1.55–1.67 it/s at 16k.

For GLA training, `gla_core_dtype: fp32` is a default-off task option that keeps
optimizer parameters in FP32; `precision: bf16` independently enables BF16
compute autocast. The legacy default core storage is BF16. Do not assume the
8-bit optimizer supplies FP32 master parameters. Verify that an update at the
actual learning rate survives storage rounding, in addition to checking finite
loss/gradients. The 2026-11-15 pilot ran this option successfully but failed its
behavioural and retention gates; see the [pilot report](research/LONG-DIALOGUE-PILOT-2026-11-15.md).

## 2. Canonical stages

| Run | Config / plan | Stage | Steps | Data | Tokens | LR |
| --- | --- | --- | --- | --- | --- | --- |
| Repair R1 | `tasks/repair_v21_r1.json` / `plan_repair_r1.json` | heal | 14,000 | `repair_main` (flat) | 0.917 B | 1e-4 peak, warmup 300 |
| | | main | 40,000 | `repair_main` | 2.621 B | cosine to 3.5e-5 |
| Repair R2 | `tasks/repair_v21_r2.json` / `plan_repair_r2.json` | anneal | 22,000 | `repair_anneal` (flat, 83.2 % zh) | 1.442 B | 3.5e-5 → 1e-5, warmup 100 |
| | | chat_sft | 5,000 | `chat_pack_v13` (packed) | 0.328 B | cosine 3.5e-5 → 1e-5 |
| Long-context | `tasks/longctx_run.json` / `plan_longctx.json` | A1_longdocs | 7,000 | `longctx/mixA1` (90 % single-doc) | 0.459 B | 2e-5 → 2e-6, warmup 100 |
| | | A2_mixed | 4,500 | `longctx/mixA2` (60 % single-doc) | 0.295 B | |
| | | A3_chat16k | 1,500 | `longctx/chat16k` | 0.098 B | |
| Retrieval pilot | `tasks/needle_run.json` / `plan_needle.json` | needle16k | 1,500 | `needle/train_16k` | 0.098 B | 5e-6 → 1e-6, warmup 50 |

Totals: repair **81,000 steps ≈ 5.31 B tokens**; long-context **13,000 steps = 0.852 B tokens**;
pilot 1,500 steps = 0.098 B tokens. The repair run also had a mandatory non-canonical P0.5 A/B
(2 × 2,000 steps) and the long-context phase had a P0 staging/probe block — both executed, not optional.

## 3. Gates (summary; full definitions in EVAL.md)

Repair round: G0.1–G0.10 preflight (hardware, data audit, identity, 5-step liveness, manifest preflight,
baseline reproducibility, EOS/data audit, disk) → P0.5 A/B decision (GO if revived−control gap ≤ +0.02)
→ **G1**@14k (≤3.08 continue) → **G2**@54k (≤2.95 continue) → **G3** C-end@76k (T1 ≤2.85) → **G4** chat
(chat-val T1 ≤2.46, post-chat held-out ≤ C-end+0.10).

Long-context: P0 staging/rate gate (16k rate ≥1.05 it/s, else 8k fallback) → GO/NO-GO line → in-run
monitor (val_16k_flat, S2 stop rule) → **G4** final (2k criterion T2 ≤+0.10; 16k long-tail T2 ≤−0.20;
needle T2 Δ≥+0.10 and abs ≥0.18; γ-revert control).

Hard stops (from the executed plans): throughput below floor, NaN/divergence, liveness < 99.99 %,
disk < 15–25 GB free, spend ≥ cap, two-window monitor regression. When a gate fails, the documented
fallback is export-best-and-report, not "keep training and hope".

## 4. What "correct training" means here — checklist

Before a run:

- [ ] `python -m pytest tests -q` green (without `RETNET_FAST_CHUNKWISE`); import smoke OK.
- [ ] Data present with the expected shapes; `plan_build_data.py --mode audit` → `ALL PASS`; val dir
      disjoint from train (tests cover this).
- [ ] Model dir matches the intended version and loads (`from_pretrained`, 365 keys).
- [ ] Plan/run JSON parse; stage step sums match the intended budget; `min_shards` correct.
- [ ] Disk space ≥ plan branch (100 GB disk: `save_total_limit=4` on ≥70 GB free, else 3/2).
- [ ] Paid-run authorisation recorded; spend cap and reserve agreed.

During a run — the five mechanisms that must be live (all added/fixed in the repair round):

1. **Liveness / slab audit.** `SlabAudit` samples gradients with backward hooks (DDP-safe, 1,920 slabs)
   and log/exits on dead slabs after step ≥5. Step-1 read-side cascade (868 slabs) is expected once after
   revival; from step 2 it must be 0. In-run `[gamma] live=100.000000 %` must hold.
2. **Fused-CE interlock.** Training must **not** export `RETNET_FUSED_CE`; the code additionally requires
   `RETNET_ALLOW_FUSED_CE=1`. The chunked weighted CE is the default and the only correct path in this
   environment (torch 2.8.0+cu128 / bf16 / driver 580.82).
3. **`no_decay_1d`.** 1-D parameters (per-head γ, gate vectors) are excluded from weight decay; the
   long-context run sets `"no_decay_1d": true`. fp32 γ must be pinned/reloaded across bf16 loads.
4. **Surgery-manifest preflight.** A revived checkpoint must be accompanied by its manifest; the
   preflight validates declared-zero vs live parameter counts instead of trusting a checkpoint name.
5. **Freeze fallback is available but not default.** `scripts/repair/plan_freeze.py` can hold the
   L18/19 768:1024 gates at zero and mask new read-side columns; used only if the P0.5 gap says the
   self-opening block is net-negative.

After a run:

- [ ] Export stripped of `_orig_mod.` prefixes (365 keys, 0 prefixed), finite loss on real val tokens,
      `from_pretrained` loads.
- [ ] Final gate table measured offline on the saved checkpoints (not only in-run eval).
- [ ] Honest report: per-file criterion, Δ_ablate/Δ_marginal, chat-val, γ statistics, spend; negative
      results kept.

## 5. Incidents that shaped the checklist (2026-10-27)

1. **`SlabAudit` sampled gradients in an `on_step_end` callback** — transformers 4.5x zeroes gradients
   before that callback, so it saw `grad is None` for all 365 params and false-alarmed "1,920 dead
   slabs". Fixed with backward hooks that snapshot at `on_optimizer_step`.
2. **`FreezeReadSide` had the same grad-timing bug** — rewritten as a gradient-mask hook and wired behind
   `RETNET_FREEZE_READ_STEPS` (+`RETNET_FREEZE_L1819`).
3. **Fused linear CE has a wrong backward in this environment** — a controlled 60-step probe raised val
   3.595→3.871 with the fused path vs 3.595→3.568 with chunked CE. This was the root cause of every
   early divergence. The interlock (both env vars required, default off) is the permanent fix.
4. **Evaluator bugs in the long-context P0** (flat-window proxy, needle template drift) were fixed before
   the final gates; the final table is measured with the corrected evaluator (`--eval-slice`, fp32 γ).

## 6. Environment / run-config reference

| Setting | Value | Why |
| --- | --- | --- |
| `RETNET_FAST_CHUNKWISE` | `1` for training, unset for tests | closed-form chunkwise scan; test path has a torch-2.8 cache issue |
| `RETNET_FUSED_CE` / `RETNET_ALLOW_FUSED_CE` | never set for training | fused backward wrong in this env |
| `TORCHINDUCTOR_CACHE_DIR` | e.g. `/root/autodl-tmp/inductor_cache` | compile/autotune cache; avoids recompiling on restart |
| `precision` | `bf16` | fp16 is a documented dead route (NaN gradients) |
| `optim` | `adamw_bnb_8bit` | fp32 optimizer state does not fit at this size |
| `compile` | `max-autotune-no-cudagraphs` | the 16k runs and the repair runs used it |
| `save_total_limit` | 3–4 | each checkpoint ≈2.7–3 GB; plan offline gates before the run |
| `nproc` | 2 | DDP over PCIe (2 cards are `SYS` topology, ~1.93× single-card throughput) |
| `auto_restart_max` | 0 on the canonical runs | restarts were managed; do not auto-restart a diverging run |

Budget rules used: a phase spend cap is agreed before renting; a reserve (¥10) stays untouched; the
plan's hard stops are executed, not negotiated mid-run. See [`RESULTS.md`](RESULTS.md) §6.
