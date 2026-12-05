# TRAINING — mainline & legacy training protocols and checklists

How training is configured and verified for the current **SWA-RetNet-v2 / Tide (SFT v3)** mainline and the legacy **v21** line.
Commands: [`../RUNBOOK.md`](../RUNBOOK.md) · Data formats: [`DATA.md`](DATA.md) · Evaluation: [`EVAL.md`](EVAL.md) · Measured results: [`RESULTS.md`](RESULTS.md).

---

## 1. Current mainline — SWA-RetNet-v2 & Tide (SFT v3)

All mainline training scripts live in `scripts/retnet_v2/` and run under PyTorch `torchrun` DDP (tested on 2× RTX PRO 6000 96 GB, BF16 autocast compute + **FP32 master AdamW weights/states** + FP32 retention gates/states, `dropout=0.0` in pretraining).

### 1.1 Pretraining (`scripts/retnet_v2/train_v2.py` — WSD 2k → 4k)

| Stage | Steps | Context | Global batch | Tokens | LR schedule | Throughput | Held-out val CE mean |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| Stage 3A (`v2-wsd-2k`) | `0 → 18,000` | `2,048` | `262,144` tok (`16×4×2`) | `4.719B` | warmup 500 → flat `6e-4` (WSD stable) | `85.8k tok/s` (`15.41h`) | **2.7649** (2k) |
| Stage 3B (`SWA-RetNet-v2-0.5B-Base`) | `18,000 → 20,800` | `4,096` | `262,144` tok (`8×4×2`) | `+0.734B` (`5.453B` total) | cosine decay `6e-4 → 6e-5` | `85.7k tok/s` (`2.40h`) | **2.6035** (4k) |

Key design invariants:
- **WSD (Warmup-Stable-Decay):** Saving `milestone_wsd_stable_2k` at peak LR `6e-4` with full FP32 AdamW + RNG state allows lossless continual pretraining without cosine-restart spikes.
- **Deterministic window sampling:** `seed + step * 1009 + micro_idx * 37 + rank * 7919` (`seed = 20261127`), guaranteeing reproducible stream consumption across resumptions.
- **Zero decay collapse:** FP32 input-dependent log-decay gates keep slowest head $\alpha_{\max} = 0.999948$ (half-life `13,330` tokens) through 4k annealing.
- **No `RETNET_FUSED_CE`:** Uses `liger-kernel` fused linear CE on Linux CUDA (or standard PyTorch chunked CE fallback), avoiding the legacy v21 fused-CE backward bug.

### 1.2 SFT v3 — Tide (汐) (`scripts/retnet_v2/train_sft_v3.py`)

Trained fresh from clean `SWA-RetNet-v2-0.5B-Base` (`step 20,800`):

- **Schedule:** `5,600` steps (`batch_size=8 × grad_accum=4 × 2 GPUs = 64 seq/step = 262,144 tok/step`), `warmup=200`, cosine `3e-5 → 2.5e-6`, steady `85.9k tok/s` (`4.58h`).
- **Micro-step pool slot rotation (64 sequences/step):** `zh_chat 22`, `en_chat 12`, `tide 14`, `memory 8`, `lm 8`.
- **Multi-objective loss weights (`wcode`):** `dialogue (1): 0.44`, `tide (5): 0.28`, `memory (4): 0.14`, `lm (3): 0.14`. All prompt, system, and memory-trajectory filler turns carry `wcode = 2` (strict `0.0` loss) so filler dialogue can never be memorized.
- **Checkpointing:** `best` and `final` both landed at `step 5,600` (`weighted 1.6366`, `dialogue 1.7677`, `tide 1.7376`, `memory 0.0168`, `lm 2.6420`).

---

## 2. Pre-run & post-run engineering checklist

Before starting a training run:
- [ ] `python -m pytest tests -q` passes cleanly (run **without** `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE`).
- [ ] Import smoke check passes (`python -c "import retnet, retnet_hf, serve, bench; print('ok')"`).
- [ ] Data shards / packed `.npy` shapes, tokenizer SHA-256, and train/val disjointness verified (for SFT v3, confirm `<|think|>` / `<|/think|>` balance is 100% and `code=2` filler masking is active).
- [ ] Base checkpoint loads via `from_pretrained` with finite validation loss at step 0.
- [ ] Adequate local disk headroom for checkpoints and compile cache (`TORCHINDUCTOR_CACHE_DIR`).

After a run:
- [ ] Exported weights stripped of any `torch.compile` (`_orig_mod.`) prefixes and verified with SHA-256 checksums.
- [ ] Offline evaluations run on saved exports (4k val CE, 4k two-arm `Δ_marginal`, 14-item comparison + O(1) scaling, short-turn anti-echo, 5-mode thinking checks).
- [ ] Results recorded with both gains and caveats in [`RESULTS.md`](RESULTS.md).

---

## 3. Legacy v21 training stack (`run_task.py` + `tasks/` + `retnet_hf/train.py`)

Retained for reproducibility of `v21.1`, `v21.2`, and `v21.3-chat`:

- **Configuration:** 2× RTX PRO 6000 96 GB, DDP (`nproc=2`), BF16, chunkwise (`chunk=128`), `adamw_bnb_8bit`, `65,536 tok/step` (`16/GPU × 2048` or `2/GPU × 16384`).
- **Executed legacy stages:**
  - Repair R1 (`tasks/repair_v21_r1.json`): `heal 14k + main 40k` on `repair_main` (`3.54B` tok).
  - Repair R2 (`tasks/repair_v21_r2.json`): `anneal 22k` on `repair_anneal` (`1.44B` tok) + `chat_sft 5k` on `chat_pack_v13` (`0.33B` tok).
  - Long-context 16k (`tasks/longctx_run.json`): `A1 7k + A2 4.5k + A3 1.5k = 13k` steps (`0.852B` tok).
  - Retrieval pilot (`tasks/needle_run.json`): `1.5k` steps @ 16k (negative result).
  - Post-training `v21.3-chat`: `8k` concise/IF SFT + `2k` low-LR replay repair.

### Legacy v21 mandatory guards & environment rules

| Setting / Mechanism | Requirement | Reason |
| --- | --- | --- |
| `RETNET_FAST_CHUNKWISE` | `1` for v21 training; **unset** for `pytest` | Closed-form chunkwise scan; test path hits PyTorch 2.8 cache issue if set |
| `RETNET_FUSED_CE` / `RETNET_ALLOW_FUSED_CE` | **Never set** | Legacy fused CE has a wrong backward in PyTorch 2.8; interlocked off by default |
| `no_decay_1d` | `true` | Excludes 1-D decay parameters ($\gamma$) from AdamW weight decay; $\gamma$ stays FP32 |
| `SlabAudit` & `GammaGuard` | Active in `retnet_hf/train.py` | Backward-hook gradient liveness audit (1,920 slabs) and FP32 $\gamma$ pinning |
| `retnet_hf/control.py` | Use control flags to stop/save | Clean step-boundary stop without triggering launcher auto-restart |

Historical incidents that created these guards (2026-10): `on_step_end` gradient-zeroing timing in `transformers` (fixed via backward hooks), the fused-CE wrong backward (fixed via dual env-var interlock), and BF16 storage rounding at low LR in the 2026-11 GLA-S pilot (which motivated switching to FP32 master AdamW in SWA-RetNet-v2).
