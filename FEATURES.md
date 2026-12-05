# Features

A quick map of what lives in this repo, which folder owns it, and where to verify it. For numbers see [`docs/RESULTS.md`](docs/RESULTS.md); for canonical paths see [`CANONICAL.md`](CANONICAL.md) and [`VERSIONS.md`](VERSIONS.md).

## SWA-RetNet-v2 & Tide (active)

| Capability | Location | Status | Notes / entry point |
| --- | --- | --- | --- |
| SWA-RetNet-v2 model (`513M`) | `retnet_hf/modeling_retnet_v2.py`, `delta_kernel.py` | live | 19 gated Delta-Retention + 5 local SWA (`W=512`), 32k tied BPE, `14.79 MiB` O(1) decode state ([`docs/RETNET_V2_DESIGN.md`](docs/RETNET_V2_DESIGN.md)) |
| 2k -> 4k WSD pretraining | `scripts/retnet_v2/build_pretrain_data.py`, `train_v2.py` | live | `7.58B` clean EN/ZH/Math shards, DDP BF16 + FP32 master AdamW ([`docs/TRAINING.md`](docs/TRAINING.md)) |
| Tide SFT v3 & 5-mode thinking | `scripts/retnet_v2/build_sft_v3.py`, `train_sft_v3.py` | live | `132.9k` bilingual rows, `code=2` filler masking, `16.4k` balanced CoT rows on tokens `8/9` ([`docs/TIDE_SFT_V3.md`](docs/TIDE_SFT_V3.md)) |
| Dual-model local play service | `serve/` (`serve v4`) | live | FastAPI + SSE on `127.0.0.1:8077/play/`, Tide 4k default + `v21.3-chat` comparison, 5-mode thinking guardrails, SQLite accounts & history ([`docs/DEPLOY.md`](docs/DEPLOY.md)) |
| v2 evaluations & scaling bench | `scripts/retnet_v2/eval_context_v2.py`, `eval_full_comparison.py`, `ablation_gate0.py` | live | 4k beyond-SWA two-arm gain, 14-item comparison suite, O(1) VRAM/speed benchmark ([`docs/EVAL.md`](docs/EVAL.md)) |
| Automated test suite | `tests/` (`v3`) | live | `462 passed, 2 skipped` via `python -m pytest tests -q` ([`tests/README.md`](tests/README.md)) |
| Bilingual technical reports | `docs/papers/`, `docs/latex/` | live | EN-US & ZH-CN PDFs built with XeLaTeX and vector figures ([`docs/papers/README.md`](docs/papers/README.md)) |

## Legacy v21 line (kept for comparison)

| Capability | Location | Status | Notes / entry point |
| --- | --- | --- | --- |
| Scalar RetNet runtime & HF Trainer | `retnet/`, `retnet_hf/modeling_retnet.py`, `run_task.py`, `tasks/` | legacy | `504M`, 20 layers, 20k BPE, `SlabAudit`, `GammaGuard`, fused-CE interlock ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)) |
| Repair & 16k long-context tooling | `scripts/repair/`, `scripts/longctx/`, `scripts/chat_behaviour_suite.py` | legacy | Weight revival, 5-file criterion, 16k packs, γ calibration, null-arm needle probes ([`docs/ANALYSIS.md`](docs/ANALYSIS.md)) |
| Frozen `bench/` harness | `bench/`, `scripts/bench_v3.py` | legacy basis | 1,020 items, 44-predicate grading DSL, bit-exact decoder ([`bench/CONTRACT.md`](bench/CONTRACT.md)) |

## Known limits

- At `0.5B` parameters and `5.45B` pretraining tokens, multi-step arithmetic, niche trivia, and rigorous proofs are still weak without external tools.
- Exact-digit needle retrieval past the `W=512` SWA window stays near chance on raw completion templates, while semantic multi-turn updates work across `1k–2.5k` tokens.
- `serve/` is a single-worker local demo by design: it queues one generation at a time on an 8 GB GPU and has no multi-tenant isolation or admin UI.
- DPO/SimPO, 8k/16k context extension, and continual pretraining beyond `5.45B` tokens are future work (see [`ROADMAP.md`](ROADMAP.md)).
