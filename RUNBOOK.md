# Runbook

Day-to-day commands for running tests, building data, training, evaluating, and operating the local play service. Run everything from the repository root.

## 1. Environment

Local development, tests, evaluation, and serving run on Python 3.12 with PyTorch + CUDA on an 8 GB GPU (RTX 3070); CPU is fine for pytest and data builders. Multi-GPU training runs on Linux with 2× RTX PRO 6000 (96 GB, DDP, BF16), `flash-linear-attention` (`fla`), `liger-kernel`, and PyTorch `FlexAttention`.

## 2. Tests and smoke check

Leave `RETNET_FAST_CHUNKWISE` and `RETNET_FUSED_CE` unset when running pytest:

```powershell
python -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py tests/test_play_accounts.py tests/test_play_titles.py -q
python -m pytest tests -q
python -c "import retnet, retnet_hf, serve, bench, run_task, play_v2; print('ok')"
```

## 3. SWA-RetNet-v2 and Tide (SFT v3)

### Pretraining (2k WSD plateau -> 4k cosine decay)

```bash
python scripts/retnet_v2/build_pretrain_data.py --out-dir ./data/retnet_v2_data

torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_2k \
  --seq-len 2048 --batch-size 16 --grad-accum 4 --max-steps 18000 \
  --warmup-steps 500 --peak-lr 6e-4 --min-lr 6e-5

torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_v2.py \
  --data-dir ./data/retnet_v2_data --out-dir ./runs/v2_4k \
  --resume ./runs/v2_2k/milestone_wsd_stable_2k \
  --seq-len 4096 --batch-size 8 --grad-accum 4 --max-steps 20800 \
  --decay-start 18000 --peak-lr 6e-4 --min-lr 6e-5
```

### Tide SFT v3

```bash
python scripts/retnet_v2/build_sft_v3.py \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --pretrain-dir ./data/retnet_v2_data \
  --out-dir ./data/retnet_v2_sft_v3

torchrun --standalone --nproc_per_node=2 scripts/retnet_v2/train_sft_v3.py \
  --base-model ./runs/v2_4k/milestone_base_4k \
  --sft-dir ./data/retnet_v2_sft_v3 \
  --tokenizer ./data/retnet_v2_data/tokenizer_32k.json \
  --out-dir ./runs/sft_v3_tide \
  --batch-size 8 --grad-accum 4 --max-steps 5600 \
  --warmup-steps 200 --peak-lr 3e-5 --min-lr 2.5e-6
```

### Local evaluations

```powershell
python scripts/retnet_v2/eval_context_v2.py --model <ckpt-dir> --tokenizer <tokenizer_32k.json> --val-en <en_edu.bin> --val-zh <zh_edu.bin> --windows 24
python scripts/retnet_v2/eval_full_comparison.py
```

## 4. Legacy v21 training notes

When running legacy v21 tasks via `run_task.py --config tasks/<run>.json`:
- Set `RETNET_FAST_CHUNKWISE=1` and never export `RETNET_FUSED_CE` (broken backward in PyTorch 2.8; interlocked off unless `RETNET_ALLOW_FUSED_CE=1` is also set).
- Keep `"no_decay_1d": true` so 1-D decay parameters ($\gamma$) stay out of AdamW weight decay.
- Stop or trigger checkpoints via `retnet_hf/control.py` flags rather than killing `train.py` directly.

## 5. Local play service (`serve/`)

```powershell
.\serve\start_play.ps1 -NoTunnel -V2Model <tide-dir> -V2Tokenizer <tokenizer_32k.json>
.\serve\start_play.ps1 -PublicHost <your-domain> -TunnelTokenFile <token-file>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
.\serve\start_play.ps1 -Clean
```

The server binds `http://127.0.0.1:8077/play/` only (public exposure is optional via `cloudflared`). Check `GET /play/api/health` for loaded models and status. Accounts and chat history are stored in `logs/play_accounts.db` (override with `-AccountsDb`). Full details are in [`docs/DEPLOY.md`](docs/DEPLOY.md).

## 6. Common issues

| Symptom | What to do |
| --- | --- |
| Legacy v21 eval loss diverges early | Unset `RETNET_FUSED_CE` |
| `pytest` fails in `test_growth_trainable` | Unset `RETNET_FAST_CHUNKWISE` before running pytest |
| First `FlexAttention` / `torch.compile` step is slow | Normal Inductor autotune; set `TORCHINDUCTOR_CACHE_DIR` to cache it |
| Play page returns 502 while running | Check `.\serve\start_play.ps1 -Status`, then run `-Clean` and restart |
| Windows sleep kills the local demo | Disable AC standby (`powercfg /change standby-timeout-ac 0`) |
