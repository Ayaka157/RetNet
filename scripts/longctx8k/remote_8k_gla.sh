#!/usr/bin/env bash
# 8k GLA-S route: P0 baselines -> GLA 8k LM -> 2k repair -> gates.
# Run only on a 2xPRO instance with staged data/models. Hard-stops on gate failure.
set -euo pipefail
cd /root/autodl-tmp/RetNet
export PATH=/root/miniconda3/bin:$PATH
source scripts/posttrain/remote_env.sh
mkdir -p logs/8k
rm -rf checkpoints/posttrain/_8k_probe

echo "===== 8k data/gamma audit ====="
python scripts/longctx8k/check_data_8k.py --training-only

echo "===== P0.1/P0.2 rate + memory probe (200 steps @8k) ====="
start=$(date +%s)
timeout 20m python run_task.py --config tasks/post_8k_gla_probe.json
secs=$(( $(date +%s) - start ))
python - "$secs" <<'PY'
import sys
s, sec = 200, int(sys.argv[1])
r = s / max(sec, 1)
print(f'[8k-probe] {s} steps {sec}s = {r:.3f} it/s (includes compile)')
if r < 0.5:
    raise SystemExit('[8k-probe] below 0.5 it/s total including compile: abort')
if r < 1.25:
    print('[8k-probe] WARNING total rate includes one-time compile; inspect tqdm steady rate before accepting the budget')
PY

echo "===== P0.3 seed and C1_8K baselines (2k + 8k bypos/two-arm) ====="
python scripts/repair/plan_eval.py --model checkpoints/posttrain/chat_main_v211_replay --tag 8k_seed --out logs/8k/seed_criterion.jsonl
python scripts/repair/plan_eval.py --model checkpoints/posttrain/base_8k_c1_99975 --tag 8k_c1 --out logs/8k/c1_criterion.jsonl
python scripts/longctx/longctx_eval.py --model checkpoints/posttrain/chat_main_v211_replay --tag 8k_seed --eval-slice --bypos --seqs 8192 --out logs/8k/seed_eval.jsonl
python scripts/longctx/longctx_eval.py --model checkpoints/posttrain/base_8k_c1_99975 --tag 8k_c1 --eval-slice --bypos --seqs 8192 --out logs/8k/c1_eval.jsonl
python scripts/chat_behaviour_suite.py --model checkpoints/posttrain/chat_main_v211_replay --max-new 200 --out logs/8k/seed_behaviour.jsonl --summary logs/8k/seed_behaviour_summary.json
python - <<'PY'
import json,sys
from pathlib import Path
sys.path.insert(0,'.')
def last(p):
    return json.loads([l for l in Path(p).read_text().splitlines() if l.strip()][-1])
a,b=last('logs/8k/seed_criterion.jsonl'),last('logs/8k/c1_criterion.jsonl')
d=b['loss']-a['loss']
print(f'[8k-p0] C1_8K 2k criterion delta {d:+.4f}')
if d > 0.02:
    raise SystemExit('[8k-p0] C1 cost >+0.02: fall back to C0; no decay claim')
print('[8k-p0] C1 cost OK')
PY

echo "===== 8k GLA continuation ====="
export GLA_CORE_LR=5e-6 GLA_GATE_LR=2e-4
timeout 3h python run_task.py --config tasks/post_8k_gla.json

echo "===== 2k GLA repair ====="
export GLA_CORE_LR=2e-6 GLA_GATE_LR=1e-4
timeout 1h python run_task.py --config tasks/post_8k_gla_repair.json

echo "===== final evaluation ====="
python scripts/repair/plan_eval.py --model checkpoints/posttrain/lm8k_gla_chat --tag 8k_final --out logs/8k/final_criterion.jsonl
python scripts/longctx/longctx_eval.py --model checkpoints/posttrain/lm8k_gla_chat --tag 8k_final --eval-slice --bypos --seqs 8192 --out logs/8k/final_eval.jsonl
python scripts/chat_behaviour_suite.py --model checkpoints/posttrain/lm8k_gla_chat --max-new 200 --out logs/8k/final_behaviour.jsonl --summary logs/8k/final_behaviour_summary.json
python scripts/posttrain/gate_report.py --label 8k_chat --behaviour logs/8k/final_behaviour_summary.json \
  --seed-behaviour logs/8k/seed_behaviour_summary.json \
  --criterion logs/8k/final_criterion.jsonl --seed-criterion logs/8k/seed_criterion.jsonl \
  --out logs/8k/chat_gate.json || true
python scripts/longctx8k/gate_8k.py --eval logs/8k/final_eval.jsonl --seed-eval logs/8k/seed_eval.jsonl \
  --criterion logs/8k/final_criterion.jsonl --seed-criterion logs/8k/seed_criterion.jsonl \
  --label 8k_safe --out logs/8k/gate_8k.json
python scripts/check_export_gamma.py --model checkpoints/posttrain/lm8k_gla_chat --claim-context 8192 \
  --min-heads 20 --json logs/8k/gamma_check.json
python scripts/posttrain/check_gamma_equal.py --base checkpoints/posttrain/base_8k_c1_99975 \
  --model checkpoints/posttrain/lm8k_gla_chat
echo "8K_GLA_DONE"
