# Reproducing Results

Commands, hardware setup, and expected outputs for reproducing SWA-RetNet-v2 / Tide and the legacy v21 runs. If you only want to run evaluations or the local web UI, you can download the published weights directly from Hugging Face (see [`../README.md`](../README.md)).

## 1. Environment

| Role | Setup |
| --- | --- |
| Local dev, tests, evals, serving | Python 3.12, PyTorch + CUDA on an 8 GB GPU (e.g. RTX 3070); CPU is fine for pytest and data builders |
| Multi-GPU training (Linux) | Python 3.12, 2× RTX PRO 6000 96 GB (DDP, BF16), `flash-linear-attention` (`fla`), `liger-kernel`, PyTorch `FlexAttention` |

Install packages and verify the repo first (without `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE` set):

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Set `TORCHINDUCTOR_CACHE_DIR` on Linux training hosts so Inductor autotune caches persist across restarts.

## 2. SWA-RetNet-v2 and Tide (SFT v3)

### Architecture ablation (single GPU, a few minutes)

```bash
python scripts/retnet_v2/ablation_gate0.py
```

Expected: `swa_retnet` reaches loss `~0.46`, MQAR `~99.7%`, Overwrite `100.0%` (scalar `retnet_vanilla` stalls around `37.4% / 49.5%`).

### Pretraining (`SWA-RetNet-v2-0.5B-Base`, 5.45B tokens)

```bash
# Build 32k tokenizer and 7.58B tokenized corpus + 10M disjoint val
python scripts/retnet_v2/build_pretrain_data.py --out-dir ./data/retnet_v2_data

# Stage 3A: 2k WSD plateau (18,000 steps, 4.719B tok, 262,144 tok/step)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_2k \
  --seq-len 2048 --batch-size 16 --grad-accum 4 --max-steps 18000 \
  --warmup-steps 500 --peak-lr 6e-4 --min-lr 6e-5 --seed 20261127

# Stage 3B: 4k WSD cosine decay (+2,800 steps, 5.453B total tok)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_4k \
  --resume ./runs/v2_2k/milestone_wsd_stable_2k \
  --seq-len 4096 --batch-size 8 --grad-accum 4 --max-steps 20800 \
  --decay-start 18000 --peak-lr 6e-4 --min-lr 6e-5 --seed 20261127
```

On 2× RTX PRO 6000 (`~85.7k tok/s`), Stage 3A takes `15.41h` and reaches 2k val CE mean **`2.7649`**; Stage 3B takes `2.40h` and reaches 4k val CE mean **`2.6035`** (`α_max ≈ 0.999948`).

### SFT v3 — Tide (`SWA-RetNet-v2-0.5B-Tide`, 5,600 steps)

```bash
# Build 132,919 train / 2,612 val 4k packed rows
python scripts/retnet_v2/build_sft_v3.py \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --pretrain-dir ./data/retnet_v2_data \
  --out-dir ./data/retnet_v2_sft_v3

# Train 5,600 steps DDP from clean 4k base
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_sft_v3.py \
  --base-model ./runs/v2_4k/milestone_base_4k \
  --sft-dir ./data/retnet_v2_sft_v3 \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --out-dir ./runs/sft_v3_tide \
  --batch-size 8 --grad-accum 4 --max-steps 5600 \
  --warmup-steps 200 --peak-lr 3e-5 --min-lr 2.5e-6
```

Takes `4.58h` at `~85.9k tok/s`. Expected held-out SFT v3 validation at step 5,600: `weighted 1.6366`, `dialogue 1.7677`, `tide 1.7376`, `memory 0.0168`, `lm 2.6420`.

### Evaluation only (single 8 GB GPU, < 15 min)

```powershell
# 4k beyond-SWA two-arm context gain
python scripts/retnet_v2/eval_context_v2.py --model <ckpt-dir> --tokenizer <tokenizer_32k.json> --val-en <en_edu.bin> --val-zh <zh_edu.bin> --windows 24

# 14-item local comparison + O(1) VRAM and throughput scaling
python scripts/retnet_v2/eval_full_comparison.py
```

Expected two-arm gain at 4k: Base EN `+0.0480` / ZH `+0.0332`; Tide EN `+0.0565` / ZH `+0.0254`.

## 3. Legacy v21 runs (`v21.1`, `v21.2`, `v21.3-chat`)

Export `RETNET_FAST_CHUNKWISE=1` for legacy v21 training and never export `RETNET_FUSED_CE`.

```powershell
# Prepare legacy 20k BPE mixes and audit
python scripts/repair/plan_build_data.py --mode mixes
python scripts/repair/plan_build_data.py --mode valpack
python scripts/repair/plan_build_data.py --mode audit

# Repair round (v21.1: 81k steps, ~5h on 2x PRO 6000; criterion 3.5027 -> 2.4885)
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python run_task.py --config tasks/repair_v21_r1.json
python run_task.py --config tasks/repair_v21_r2.json

# 16k long-context round (v21.2: 13k steps, ~2.8h; 2k 2.5524, 16k long-tail 2.5942, needle 0.0978)
python scripts/longctx/build_longctx_data.py docs --seq-len 16384
python scripts/longctx/build_longctx_data.py mixes --seq-len 16384
python run_task.py --config tasks/longctx_run.json

# Eval-only reproduction on legacy checkpoints
python scripts/repair/plan_eval.py --model <v21-ckpt> --tag eval --by-position --ctx-ablation
python scripts/longctx/chat_val.py --model <v21-chat-ckpt> --tag chat
python scripts/longctx/longctx_eval.py --model <v21-16k-ckpt> --tag g4 --all
```

## 4. Notes on reproducibility

BF16 + DDP + `torch.compile` is not bit-identical across driver or Triton versions; expect held-out CE to repeat within `±0.01–0.02`. All evaluation scripts keep retention decay gates (`α_t` in v2, `γ` in v21) in FP32, because casting them to BF16 shifts long-context numbers noticeably.
