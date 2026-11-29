# RUNBOOK — operating the mainline

Scope: how to test, build data, train, evaluate, and serve this repository.
Authority: [`CANONICAL.md`](CANONICAL.md) · versions: [`VERSIONS.md`](VERSIONS.md) · docs index: [`docs/INDEX.md`](docs/INDEX.md).
Detailed specs: [`docs/RETNET_V2_DESIGN.md`](docs/RETNET_V2_DESIGN.md), [`docs/TIDE_SFT_V3.md`](docs/TIDE_SFT_V3.md), [`docs/TRAINING.md`](docs/TRAINING.md), [`docs/EVAL.md`](docs/EVAL.md), [`docs/DEPLOY.md`](docs/DEPLOY.md).

## 0. Environment

- **Local dev & serving:** Python 3.12, PyTorch with CUDA on an 8 GB GPU (e.g., RTX 3070) for unit tests, local evaluations, and the play UI (`127.0.0.1:8077/play/`).
- **Multi-GPU training:** Linux CUDA with 2× RTX PRO 6000 (96 GB, DDP, BF16 autocast + FP32 master AdamW), `flash-linear-attention` (`fla`), PyTorch `FlexAttention`, and `liger-kernel`.
- Run all commands from the repository root.

## 1. Tests and smoke checks

```powershell
python -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py tests/test_play_accounts.py tests/test_play_titles.py -q
python -c "import retnet, retnet_hf, serve, bench, run_task, play_v2; print('ok')"
```

- Run `pytest` **without** `RETNET_FAST_CHUNKWISE` or `RETNET_FUSED_CE` exported.

## 2. SWA-RetNet-v2 & Tide (SFT v3) pipeline

### Pretraining (2k WSD Stable → 4k Cosine Decay)

```bash
# 1. Build 32k bilingual tokenizer and sharded pretraining corpora
python scripts/retnet_v2/build_pretrain_data.py --out-dir ./data/retnet_v2_data

# 2. Stage 3A: 2k WSD Stable (18,000 steps, 262,144 tok/step)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_2k \
  --seq-len 2048 --batch-size 16 --grad-accum 4 --max-steps 18000 \
  --warmup-steps 500 --peak-lr 6e-4 --min-lr 6e-5

# 3. Stage 3B: 4k WSD Cosine Decay (+2,800 steps)
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_4k \
  --resume ./runs/v2_2k/milestone_wsd_stable_2k \
  --seq-len 4096 --batch-size 8 --grad-accum 4 --max-steps 20800 \
  --decay-start 18000 --peak-lr 6e-4 --min-lr 6e-5
```

### SFT v3 — Tide (汐)

```bash
# 1. Build bilingual 4k SFT v3 dataset (with strict code=2 filler masking & 5-mode thinking)
python scripts/retnet_v2/build_sft_v3.py \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --pretrain-dir ./data/retnet_v2_data \
  --out-dir ./data/retnet_v2_sft_v3

# 2. Train 5,600 steps DDP from clean 4k pre-SFT base
torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_sft_v3.py \
  --base-model ./runs/v2_4k/milestone_base_4k \
  --sft-dir ./data/retnet_v2_sft_v3 \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --out-dir ./runs/sft_v3_tide \
  --batch-size 8 --grad-accum 4 --max-steps 5600 \
  --warmup-steps 200 --peak-lr 3e-5 --min-lr 2.5e-6
```

### Evaluation

```powershell
# 4k beyond-SWA two-arm context gain & position buckets
python scripts/retnet_v2/eval_context_v2.py --model <ckpt-dir> --tokenizer <tokenizer_32k.json> --val-en <en_edu.bin> --val-zh <zh_edu.bin> --windows 24

# Local 14-item multi-turn update/chat comparison + O(1) scaling benchmark
python scripts/retnet_v2/eval_full_comparison.py
```

## 3. Legacy v21 training notes

For legacy `v21` runs using `run_task.py --config tasks/<run>.json`:
- Export `RETNET_FAST_CHUNKWISE=1` and **never export `RETNET_FUSED_CE`** (wrong backward in PyTorch 2.8; the interlock additionally requires `RETNET_ALLOW_FUSED_CE=1`).
- Keep `"no_decay_1d": true` so 1-D decay parameters (`γ`) are excluded from AdamW weight decay.
- Stop runs cleanly via `retnet_hf/control.py` control flags rather than killing `train.py` directly.

## 4. Serve — start / stop / status

```powershell
.\serve\start_play.ps1 -NoTunnel -V2Model <tide-dir> -V2Tokenizer <tokenizer_32k.json>
.\serve\start_play.ps1 -PublicHost <your-domain> -TunnelTokenFile <token-file>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean
```

- Local endpoint: `http://127.0.0.1:8077/play/` (binds `127.0.0.1` only; public access is optional via `cloudflared` tunnel).
- Health check: `GET /play/api/health` reports active `models`, `default_model`, `supports_thinking`, `context_max`, `params`, and `accounts`.
- Account and conversation history live in SQLite (`logs/play_accounts.db` by default; override with `-AccountsDb`).
- See [`docs/DEPLOY.md`](docs/DEPLOY.md) for full serving architecture, thinking guardrails, and API details.

## 5. Quick troubleshooting

| Symptom | Cause / action |
| --- | --- |
| Legacy v21 eval loss diverges early | `RETNET_FUSED_CE` exported; unset it |
| `pytest` fails in `test_growth_trainable` | `RETNET_FAST_CHUNKWISE` exported; run tests without it |
| First `FlexAttention` / `torch.compile` step is slow | Inductor autotune; set `TORCHINDUCTOR_CACHE_DIR` to persist compile cache |
| Serve page returns 502 while process is running | Run `.\serve\start_play.ps1 -Status`, then `-Clean` and restart |
| Machine sleep stops the local service | Set AC standby timeout to 0 (`powercfg /change standby-timeout-ac 0`) |
