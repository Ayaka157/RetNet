# scripts/ — data, training & evaluation tooling

Active tooling for both the current **SWA-RetNet-v2 / Tide** mainline and the legacy **v21** baseline.

| Entry point | Role |
| --- | --- |
| `retnet_v2/` | SWA-RetNet-v2 (513M) & Tide SFT v3: ablation, tokenizer/pretrain data builder, 2k/4k DDP pretrainer, SFT v3 dataset builder/trainer, 4k context and local comparison evaluators |
| `build_flat_corpus.py`, `prepare_pretrain_v2.py`, `merge_shards.py` | external corpora → int16 flat token shards (legacy v21) |
| `build_chat_mix_v13.py` (imports `build_chat_mix_v10.py`), `build_sft_mix.py`, `build_ctx_mix.py` | chat / SFT / context-mix packs (legacy v21) |
| `bench_v3.py`, `compile_bench.py`, `bench_report.py` | benchmark build/run/report drivers |
| `repair/` | legacy v21 repair pipeline: data build, surgery, verify/audit, freeze, criterion evaluator, GLA probes |
| `longctx/` | legacy v21 long-context pipeline: within-doc pack builder, γ calibration, gate evaluator, chat-val, needle packs |
| `export_figures.py`, `plot_training_status.py` | regenerate `../figures/` from logs |

Commands: [`../RUNBOOK.md`](../RUNBOOK.md); data formats: [`../docs/DATA.md`](../docs/DATA.md).
