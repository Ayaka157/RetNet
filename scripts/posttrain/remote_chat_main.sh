#!/usr/bin/env bash
# Chat main + gate evaluation. Pass the chosen base: cend or v211.
set -euo pipefail
cd /root/autodl-tmp/RetNet
source scripts/posttrain/remote_env.sh
base="${1:?usage: remote_chat_main.sh cend|v211}"
case "$base" in
  cend) cfg=tasks/post_chat_main_cend.json; out=checkpoints/posttrain/chat_main_cend; seed=seed_cend; seed_model=checkpoints/retnet_500m_repair_heldout ;;
  v211) cfg=tasks/post_chat_main_v211.json; out=checkpoints/posttrain/chat_main_v211; seed=seed_v211; seed_model=checkpoints/retnet_500m_repair_chat ;;
  *) echo "unknown base $base"; exit 2 ;;
esac
# Seed gate references (idempotent; the main run must compare against its own seed).
if [ ! -f "logs/posttrain/${seed}_behaviour_summary.json" ]; then
  timeout 20m python scripts/chat_behaviour_suite.py --model "$seed_model" --max-new 200 \
      --out "logs/posttrain/${seed}_behaviour.jsonl" \
      --summary "logs/posttrain/${seed}_behaviour_summary.json"
fi
if [ ! -f "logs/posttrain/${seed}_criterion.jsonl" ]; then
  timeout 20m python scripts/repair/plan_eval.py --model "$seed_model" --tag "$seed" \
      --out "logs/posttrain/${seed}_criterion.jsonl"
fi
timeout 150m python run_task.py --config "$cfg"
timeout 20m python scripts/chat_behaviour_suite.py --model "$out" --max-new 200 \
    --out logs/posttrain/chat_main_behaviour.jsonl \
    --summary logs/posttrain/chat_main_behaviour_summary.json
timeout 20m python scripts/repair/plan_eval.py --model "$out" --tag "chat_main_${base}" \
    --out "logs/posttrain/chat_main_${base}_criterion.jsonl"
timeout 20m python scripts/posttrain/if_eval.py --model "$out" \
    --out logs/posttrain/chat_main_if.jsonl --summary logs/posttrain/chat_main_if_summary.json
python scripts/posttrain/gate_report.py --label "chat_main_${base}" \
    --behaviour logs/posttrain/chat_main_behaviour_summary.json \
    --seed-behaviour "logs/posttrain/${seed}_behaviour_summary.json" \
    --criterion "logs/posttrain/chat_main_${base}_criterion.jsonl" \
    --seed-criterion "logs/posttrain/${seed}_criterion.jsonl" \
    --out "logs/posttrain/chat_main_${base}_gate.json"
echo "CHAT_MAIN_DONE $out"
