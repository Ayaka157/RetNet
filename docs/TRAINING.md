# Training

How training is set up and checked for SWA-RetNet-v2 / Tide (SFT v3) and for the legacy v21 line. Copy-paste commands are in [`../RUNBOOK.md`](../RUNBOOK.md); dataset details are in [`DATA.md`](DATA.md); numbers are in [`RESULTS.md`](RESULTS.md).

## 1. SWA-RetNet-v2 pretraining (`scripts/retnet_v2/train_v2.py`)

Pretraining runs under `torchrun` DDP (2× RTX PRO 6000 96 GB, BF16 compute autocast, **FP32 master weights and AdamW states**, FP32 retention gates/states, `dropout=0.0`).

| Stage | Steps | Context | Global batch | Tokens | LR schedule | Throughput | Val CE mean |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| Stage 3A (`v2-wsd-2k`) | `0 -> 18,000` | `2,048` | `262,144` tok (`16×4×2`) | `4.719B` | warmup 500, flat `6e-4` | `85.8k tok/s` (`15.41h`) | **2.7649** (2k) |
| Stage 3B (`v2-0.5B-Base`) | `18,000 -> 20,800` | `4,096` | `262,144` tok (`8×4×2`) | `+0.734B` (`5.453B` total) | cosine `6e-4 -> 6e-5` | `85.7k tok/s` (`2.40h`) | **2.6035** (4k) |

A few choices mattered a lot in practice:

Saving `milestone_wsd_stable_2k` on the flat WSD plateau (`lr=6e-4`) with full FP32 AdamW and RNG state lets future continual-pretraining runs pick up smoothly without a cosine-restart spike. Window sampling is deterministic (`seed + step * 1009 + micro_idx * 37 + rank * 7919`, `seed=20261127`), so resumes never double-count shards. Keeping the log-decay gate in FP32 prevented the decay collapse we hit in v21 (`α_max = 0.999948` after 4k annealing, half-life `13,330` tokens). On Linux CUDA the loss uses `liger-kernel` fused linear CE (with standard PyTorch chunked CE as fallback), completely bypassing the legacy v21 fused-CE backward bug.

## 2. Tide SFT v3 (`scripts/retnet_v2/train_sft_v3.py`)

Tide is trained fresh from `SWA-RetNet-v2-0.5B-Base` (`step 20,800`) for `5,600` steps (`batch_size=8 × grad_accum=4 × 2 GPUs = 64 seq/step = 262,144 tok/step`, `warmup=200`, cosine `3e-5 -> 2.5e-6`, `85.9k tok/s`, `4.58h`).

Each optimizer step rotates micro-batch slots across five pools (`zh_chat 22`, `en_chat 12`, `tide 14`, `memory 8`, `lm 8`) and combines four weighted objectives: `dialogue 0.44`, `tide 0.28`, `memory 0.14`, and `lm 0.14`. Every prompt, system block, and memory-trajectory filler turn is tagged `wcode=2` (zero loss) so filler dialogue cannot leak into chat replies. Both `best` and `final` landed at `step 5,600` (`weighted 1.6366`, `dialogue 1.7677`, `tide 1.7376`, `memory 0.0168`, `lm 2.6420`).

## 3. Pre-run and post-run checklist

Before launching a run:
- [ ] `python -m pytest tests -q` passes (with `RETNET_FAST_CHUNKWISE` and `RETNET_FUSED_CE` unset).
- [ ] `python -c "import retnet, retnet_hf, serve, bench; print('ok')"` succeeds.
- [ ] Shard shapes, tokenizer SHA-256, and train/val splits check out. For SFT v3, verify 100% `<|think|>` / `<|/think|>` balance and `code=2` filler masking.
- [ ] Starting checkpoint loads via `from_pretrained` with finite step-0 val loss.
- [ ] Local disk has enough headroom for checkpoints and `TORCHINDUCTOR_CACHE_DIR`.

After a run finishes:
- [ ] Strip any `torch.compile` (`_orig_mod.`) prefixes on export and record SHA-256 checksums.
- [ ] Run offline evals on the exported weights (4k val CE, 4k two-arm `Δ_marginal`, 14-item local comparison + O(1) scaling, short-turn anti-echo, 5-mode thinking).
- [ ] Record both gains and regressions in [`RESULTS.md`](RESULTS.md).

## 4. Legacy v21 training (`run_task.py` + `tasks/`)

The earlier v21 runs (`v21.1`, `v21.2`, `v21.3-chat`) ran on 2× RTX PRO 6000 in BF16 with `adamw_bnb_8bit`, `chunk=128`, and `65,536 tok/step`:
- Repair R1 (`tasks/repair_v21_r1.json`): `heal 14k + main 40k` on `repair_main` (`3.54B` tok).
- Repair R2 (`tasks/repair_v21_r2.json`): `anneal 22k` on `repair_anneal` (`1.44B` tok) + `chat_sft 5k` on `chat_pack_v13` (`0.33B` tok).
- Long-context 16k (`tasks/longctx_run.json`): `A1 7k + A2 4.5k + A3 1.5k = 13k` steps (`0.852B` tok).
- Retrieval pilot (`tasks/needle_run.json`): `1.5k` steps at 16k (negative result).
- `v21.3-chat` post-training: `8k` concise/IF SFT + `2k` low-LR replay repair.

If you ever re-run a legacy v21 task, keep these rules in mind:

| Setting | Rule | Why |
| --- | --- | --- |
| `RETNET_FAST_CHUNKWISE` | `1` for v21 training; unset for `pytest` | Closed-form chunkwise scan; breaks a legacy test cache under PyTorch 2.8 if set |
| `RETNET_FUSED_CE` / `RETNET_ALLOW_FUSED_CE` | Never set | Legacy fused CE has a broken backward in PyTorch 2.8 and is interlocked off |
| `no_decay_1d` | `true` | Keeps AdamW weight decay off 1-D decay parameters ($\gamma$); $\gamma$ stays FP32 |
| `SlabAudit` & `GammaGuard` | Active in `retnet_hf/train.py` | Backward-hook liveness check (1,920 slabs) and FP32 $\gamma$ pinning |
| `retnet_hf/control.py` | Stop/save via control flags | Stops cleanly at a step boundary instead of triggering launcher auto-restart |

Three bugs from the v21 runs shaped the v2 stack: `transformers` zeroing grads before `on_step_end` (fixed with backward hooks), the fused-CE backward bug (fixed via interlock and replaced in v2), and BF16 weight rounding at low learning rates during the 2026-11 GLA-S pilot (which is why SWA-RetNet-v2 uses FP32 master weights in AdamW).
