#!/usr/bin/env bash
# Gamma-frozen retrieval run; mid-run 8k gate and final 16k gate.
set -euo pipefail
cd /root/autodl-tmp/RetNet
source scripts/posttrain/remote_env.sh

# C-end reference for the registered needle Delta.
if [ ! -f logs/posttrain/baseline_cend_eval.jsonl ]; then
  timeout 20m python scripts/longctx/longctx_eval.py \
    --model checkpoints/retnet_500m_repair_heldout \
    --tag baseline_cend --eval-slice --criterion --needle \
    --seqs 16384 --needle-items 120 \
    --out logs/posttrain/baseline_cend_eval.jsonl
fi

timeout 4h python run_task.py --config tasks/post_retrieval_gammafreeze.json

# Mid-run gate: checkpoint-8000 is kept by save_total_limit=10.
timeout 30m python scripts/longctx/longctx_eval.py \
  --model checkpoints/posttrain/retrieval_gammafreeze/checkpoint-8000 \
  --tag post_retrieval_8k --eval-slice --criterion --bypos --needle \
  --seqs 8192,16384 --needle-items 120 \
  --out logs/posttrain/retrieval_eval_8k.jsonl
status=0
python scripts/posttrain/gate_retrieval.py --label post_retrieval_8k \
  --eval logs/posttrain/retrieval_eval_8k.jsonl \
  --baseline logs/posttrain/baseline_cend_eval.jsonl \
  --out logs/posttrain/retrieval_gate_8k.json || status=1

FINAL=checkpoints/posttrain/retrieval_gammafreeze
if [ ! -f "$FINAL/model.safetensors" ]; then
  FINAL=$(ls -d checkpoints/posttrain/retrieval_gammafreeze/checkpoint-* 2>/dev/null | sort -V | tail -1)
  echo "root export missing; evaluating latest checkpoint $FINAL" | tee logs/posttrain/retrieval_fallback.log
fi
timeout 30m python scripts/longctx/longctx_eval.py \
  --model "$FINAL" \
  --tag post_retrieval_16k --eval-slice --criterion --bypos --needle \
  --seqs 4096,8192,16384 --needle-items 120 \
  --out logs/posttrain/retrieval_eval_16k.jsonl
python scripts/check_export_gamma.py --model "" \
  --claim-context 16384 --min-w 0.1 | tee logs/posttrain/retrieval_gamma_check.log || status=1
python scripts/posttrain/check_gamma_equal.py --base checkpoints/posttrain/base_C1 \
  --model "$FINAL" | tee logs/posttrain/retrieval_gamma_equal.log || status=1
python scripts/posttrain/gate_retrieval.py --label post_retrieval_16k \
  --eval logs/posttrain/retrieval_eval_16k.jsonl \
  --baseline logs/posttrain/baseline_cend_eval.jsonl \
  --out logs/posttrain/retrieval_gate_16k.json || status=1
echo "RETRIEVAL_DONE status=$status"
exit $status
