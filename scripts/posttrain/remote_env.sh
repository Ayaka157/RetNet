#!/usr/bin/env bash
# Common environment for the post-training runs on a 2×PRO 6000 instance.
set -euo pipefail
cd /root/autodl-tmp/RetNet
export PATH=/root/miniconda3/bin:$PATH
export RETNET_FAST_CHUNKWISE=1
export TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache
unset RETNET_FUSED_CE
unset RETNET_ALLOW_FUSED_CE
mkdir -p logs/posttrain checkpoints/posttrain
echo "env: RETNET_FAST_CHUNKWISE=$RETNET_FAST_CHUNKWISE torchinductor=$TORCHINDUCTOR_CACHE_DIR"
