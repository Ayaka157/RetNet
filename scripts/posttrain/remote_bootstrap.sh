#!/usr/bin/env bash
# Remote bootstrap/readiness check for the 2026-11 post-training round.
set -euo pipefail
cd /root/autodl-tmp/RetNet
export PATH=/root/miniconda3/bin:$PATH

echo "===== host/GPU ====="
hostname
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h | head -2
df -h /root/autodl-tmp | tail -1

echo "===== python/torch ====="
python -V
python - <<'PY'
import torch, transformers, bitsandbytes
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())
print('transformers', transformers.__version__, 'bnb', bitsandbytes.__version__)
assert torch.cuda.device_count() == 2, 'expected 2 GPUs'
PY

echo "===== staged data ====="
python - <<'PY'
from pathlib import Path
import numpy as np
checks = {
 'chat_if': ('data_cache/posttrain/chat_if_surgical/train.ids.npy', (117712, 2049)),
 'needle_answer': ('data_cache/posttrain/needle_answer/train.ids.npy', (20000, 16385)),
 'retrieval_replay': ('data_cache/posttrain/retrieval_replay/train.ids.npy', (8000, 16385)),
 'val_pack': ('data_cache/val_pack/val.ids.npy', (2175, 2049)),
 'val_16k_flat': ('data_cache/longctx/val_16k_flat/val.ids.npy', (100, 16385)),
}
for name, (p, shape) in checks.items():
    a = np.load(p, mmap_mode='r')
    print(name, a.shape, a.dtype)
    assert tuple(a.shape) == shape, (name, a.shape, shape)
vals = sorted(Path('data_cache/pretrain_v2').glob('*_val.npy'))
print('pretrain val shards', [v.name for v in vals])
assert len(vals) >= 6, f'expected >=6 *_val.npy, got {len(vals)}'
print('all staged data shapes OK')
PY

echo "===== data contract ====="
python scripts/posttrain/check_data.py

echo "===== disk ====="
python - <<'PY'
import shutil
free = shutil.disk_usage('/root/autodl-tmp').free
print(f'free {free/2**30:.1f} GiB on /root/autodl-tmp')
assert free > 60 * 2**30, 'need >60 GiB free for checkpoints/logs'
PY

if [ -f logs/ctrl.txt ]; then echo "stale control flag:"; cat logs/ctrl.txt; exit 1; fi

echo "===== staged models ====="
check_sha() {
  local path="$1" want="$2"
  test -f "$path" || { echo "MISSING $path"; exit 1; }
  got=$(sha256sum "$path" | awk '{print $1}')
  [ "$got" = "$want" ] || { echo "SHA MISMATCH $path"; echo " got $got"; echo "want $want"; exit 1; }
  echo "sha OK $path"
}
check_sha checkpoints/posttrain/base_C1/model.safetensors 077c495e4d604efcd4badd899f945ce5dd24646bc49934e4309f7387c52d6f29
check_sha checkpoints/retnet_500m_repair_heldout/model.safetensors 71c1306d981f7ee1d461e6ad3ff7c742fc473750c63021dd714ea2235c057b23
check_sha checkpoints/retnet_500m_repair_chat/model.safetensors 339a25e0b5b8a8662ddb6c3caefecea72dc2f7a968ce86c53c928e4442598539

echo "===== task configs ====="
for c in tasks/post_chat_main_v211.json \
         tasks/post_retrieval_gammafreeze.json \
         tasks/post_retrieval_rate.json \
         tasks/post_math_probe.json; do
  python run_task.py --config "$c" --dry >/dev/null
  echo "dry OK $c"
done

echo "READY"
