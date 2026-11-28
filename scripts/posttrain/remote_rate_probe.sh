#!/usr/bin/env bash
# 500-step 16k throughput probe before the paid retrieval run.
set -euo pipefail
cd /root/autodl-tmp/RetNet
source scripts/posttrain/remote_env.sh
rm -rf checkpoints/posttrain/_rate_probe
start=$(date +%s)
timeout 20m python run_task.py --config tasks/post_retrieval_rate.json
secs=$(( $(date +%s) - start ))
python - "$secs" <<'PY'
import sys
steps, secs = 500, int(sys.argv[1])
rate = steps / max(secs, 1)
print(f'[rate] {steps} steps in {secs}s = {rate:.3f} it/s')
if rate < 1.11:
    print('[rate] WARNING below 1.11 it/s: cut retrieval to 12,000 steps or abort')
    raise SystemExit(1)
print('[rate] OK')
PY
