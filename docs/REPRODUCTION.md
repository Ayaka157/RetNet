# REPRODUCTION — reproducing SWA-RetNet-v2 / Tide and legacy v21 results

Exact commands, hardware profiles, and expected measured outputs for reproducing the current **SWA-RetNet-v2 / Tide (SFT v3)** mainline and the legacy **v21** line.
Versions: [`../VERSIONS.md`](../VERSIONS.md) · Data specs: [`DATA.md`](DATA.md) · Results: [`RESULTS.md`](RESULTS.md).

---

## 1. Environment

| Component | Local workstation (dev / eval / serve) | Multi-GPU training host (Linux) |
| --- | --- | --- |
| Python | Python 3.12 | Python 3.12 |
| GPU | 1× RTX 3070 8 GB (or any CUDA GPU for eval/serve; CPU suffices for tests and data builders) | 2× RTX PRO 6000 96 GB (DDP, BF16) |
| Core packages | `torch`, `transformers`, `safetensors`, `tokenizers`, `fastapi`, `uvicorn`, `pytest` (`requirements.txt`) | Above + `flash-linear-attention` (`fla`), `liger-kernel`, PyTorch `FlexAttention` |
| Compile cache | — | Set `TORCHINDUCTOR_CACHE_DIR` to reuse Inductor autotune across restarts |

Install dependencies and run the verification suite from the repository root (without `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE` exported):

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
```

---

## 2. Reproducing SWA-RetNet-v2 & Tide (SFT v3)

### 2.1 Architecture ablation (local GPU, ~minutes)

```bash
python scripts/retnet_v2/ablation_gate0.py
```
Expected: `swa_retnet` achieves loss `~0.46`, Overwrite-MQAR `~99.7%`, Overwrite `100.0%` (vs scalar `retnet_vanilla` `~37.4% / 49.5%`).

### 2.2 Pretraining (`SWA-RetNet-v2-0.5B-Base`, 5.45B tokens)

```bash
# 1. Build 32k bilingual BPE tokenizer and 7.58B tokenized sharded corpus + 10M disjoint val
python scripts/retnet_v2/build_pretrain_data.py --out-dir ./data/retnet_v2_data

# 2. Stage 3A — 2k WSD Stable (18,000 steps, 4.719B tok, 262,144 tok/step)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_2k \
  --seq-len 2048 --batch-size 16 --grad-accum 4 --max-steps 18000 \
  --warmup-steps 500 --peak-lr 6e-4 --min-lr 6e-5 --seed 20261127

# 3. Stage 3B — 4k WSD Cosine Decay (+2,800 steps, 5.453B cumulative tok)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_4k \
  --resume ./runs/v2_2k/milestone_wsd_stable_2k \
  --seq-len 4096 --batch-size 8 --grad-accum 4 --max-steps 20800 \
  --decay-start 18000 --peak-lr 6e-4 --min-lr 6e-5 --seed 20261127
```

Expected on 2× RTX PRO 6000 (`~85.7k tok/s`):
- Stage 3A (`15.41h`): 2k val CE mean **`2.7649`** (`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`).
- Stage 3B (`2.40h`): 4k val CE mean **`2.6035`** (`2.844 / 2.830 / 2.801 / 1.939`), `α_max ≈ 0.999948`.

### 2.3 SFT v3 — Tide (`SWA-RetNet-v2-0.5B-Tide`, 5,600 steps)

```bash
# 1. Build clean bilingual 4k SFT v3 dataset (132,919 train / 2,612 val rows)
python scripts/retnet_v2/build_sft_v3.py \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --pretrain-dir ./data/retnet_v2_data \
  --out-dir ./data/retnet_v2_sft_v3

# 2. Train 5,600 steps DDP from clean 4k Base
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_sft_v3.py \
  --base-model ./runs/v2_4k/milestone_base_4k \
  --sft-dir ./data/retnet_v2_sft_v3 \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --out-dir ./runs/sft_v3_tide \
  --batch-size 8 --grad-accum 4 --max-steps 5600 \
  --warmup-steps 200 --peak-lr 3e-5 --min-lr 2.5e-6
```

Expected on 2× RTX PRO 6000 (`~85.9k tok/s`, `4.58h`):
- Held-out SFT v3 val (`step 5,600`): `weighted 1.6366`, `dialogue 1.7677`, `tide 1.7376`, `memory 0.0168`, `lm 2.6420`.

### 2.4 Evaluation-only reproduction (single 8 GB GPU)

Download published weights from Hugging Face (`Ayaka157/SWA-RetNet-v2-0.5B-Base`, `Ayaka157/SWA-RetNet-v2-0.5B-Tide`) and run:

```powershell
# 4k beyond-SWA two-arm context gain (expect Tide EN +0.0565, ZH +0.0254; Base EN +0.0480, ZH +0.0332)
python scripts/retnet_v2/eval_context_v2.py --model <ckpt-dir> --tokenizer <tokenizer_32k.json> --val-en <en_edu.bin> --val-zh <zh_edu.bin> --windows 24

# Head-to-head 14-item structured suite + O(1) VRAM & throughput scaling
python scripts/retnet_v2/eval_full_comparison.py
```

### 2.5 Compute profile (SWA-RetNet-v2 mainline, 2× RTX PRO 6000)

| Phase | Wall clock | Throughput |
| --- | :---: | :---: |
| Pretrain Stage 3A (2k WSD Stable, 18,000 steps, 4.72B tok) | `15.41 h` | `85.8k tok/s` |
| Pretrain Stage 3B (4k WSD Decay, +2,800 steps, +0.73B tok) | `2.40 h` | `85.7k tok/s` |
| SFT v3 Tide (5,600 steps, 4k packed, 132.9k rows) | `4.58 h` | `85.9k tok/s` |
| Local evals (4k two-arm + 14-item + O(1) scaling on RTX 3070) | `< 15 min` | `18–20 tok/s` |

---

## 3. Reproducing legacy v21 results (`v21.1`, `v21.2`, `v21.3-chat`)

For legacy v21 training runs (`run_task.py --config tasks/<run>.json`), export `RETNET_FAST_CHUNKWISE=1` and **never export `RETNET_FUSED_CE`**.

```powershell
# Legacy v21 data preparation & audit (20k BPE packs)
python scripts/repair/plan_build_data.py --mode mixes
python scripts/repair/plan_build_data.py --mode valpack
python scripts/repair/plan_build_data.py --mode audit

# Repair round (v21.1: surgery -> R1 54k -> R2 27k; expect criterion 3.5027 -> 2.4885)
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python run_task.py --config tasks/repair_v21_r1.json
python run_task.py --config tasks/repair_v21_r2.json

# 16k long-context round (v21.2: 13k steps @ 16k; expect 2k 2.5524, 16k long-tail 2.5942, needle 0.0978)
python scripts/longctx/build_longctx_data.py docs --seq-len 16384
python scripts/longctx/build_longctx_data.py mixes --seq-len 16384
python run_task.py --config tasks/longctx_run.json

# Legacy eval-only checks
python scripts/repair/plan_eval.py --model <v21-ckpt> --tag eval --by-position --ctx-ablation
python scripts/longctx/chat_val.py --model <v21-chat-ckpt> --tag chat
python scripts/longctx/longctx_eval.py --model <v21-16k-ckpt> --tag g4 --all
```

Legacy compute profile (2× RTX PRO 6000): Repair R1+R2 (81k steps) `≈ 5h`; Long-context 16k (13k steps) `≈ 2.8h`; Retrieval pilot (1.5k steps) `≈ 22 min`.

---

## 4. Known caveats & reproducibility notes

1. **BF16 / DDP / `torch.compile` non-determinism:** Bit-exact replay is not expected across hardware or Triton versions; held-out CE repeats within typical BF16 noise (`±0.01–0.02`).
2. **Legacy fused-CE interlock:** Never export `RETNET_FUSED_CE` on legacy v21 runs (wrong backward in PyTorch 2.8; interlocked off by default).
3. **FP32 decay precision:** All evaluation scripts pin retention decay parameters in FP32 (`α_t` in v2, `γ` in v21).
4. **Public weights available:** Full pretrained and chat weights for both `SWA-RetNet-v2` and legacy `v21` are hosted in the Hugging Face collection linked from [`../README.md`](../README.md) so evaluations and serving can be reproduced without re-training.
