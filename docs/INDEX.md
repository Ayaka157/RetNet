# docs/INDEX — documentation directory

Current mainline: **SWA-RetNet-v2 (513M, 4k)** and its SFT v3 chat release **Tide / 汐**
(`Ayaka157/SWA-RetNet-v2-0.5B-Tide`, `Ayaka157/SWA-RetNet-v2-0.5B-Base`).
Earlier **v21** scalar RetNet releases (`v21.1`, `v21.3-chat`, `v21.2`) are labelled legacy.
Authority: [`../CANONICAL.md`](../CANONICAL.md) · versions: [`../VERSIONS.md`](../VERSIONS.md).

## Start here

| Need | Document |
| --- | --- |
| Project overview and current numbers | [`../README.md`](../README.md) · [`../README.zh-CN.md`](../README.zh-CN.md) · [`RESULTS.md`](RESULTS.md) |
| **Tide / SWA-RetNet-v2 technical reports (PDF)** | [`EN-US PDF`](papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf) · [`ZH-CN PDF`](papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf) |
| SWA-RetNet-v2 architecture & pretraining spec | [`RETNET_V2_DESIGN.md`](RETNET_V2_DESIGN.md) |
| Tide SFT v3 data composition, 5-mode thinking & results | [`TIDE_SFT_V3.md`](TIDE_SFT_V3.md) |
| Serving, dual-model switching, accounts & tunnel | [`DEPLOY.md`](DEPLOY.md) · [`../serve/README.md`](../serve/README.md) |
| Legacy v21 architecture, training stack & failure analysis | [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`ANALYSIS.md`](ANALYSIS.md) · [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md) |
| Operations, commands & directory ownership | [`../RUNBOOK.md`](../RUNBOOK.md) · [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) · [`../FEATURES.md`](../FEATURES.md) |
| Legacy v21 technical reports (PDF) | [`EN-US PDF`](papers/RetNet-Long-Context-Technical-Report-EN-US.pdf) · [`ZH-CN PDF`](papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf) |
| Next steps and non-goals | [`../ROADMAP.md`](../ROADMAP.md) |

## All current docs (`docs/`)

| Document | Coverage |
| --- | --- |
| [`RESULTS.md`](RESULTS.md) | Consolidated results for SWA-RetNet-v2 / Tide SFT v3 and legacy v21 runs |
| [`RETNET_V2_DESIGN.md`](RETNET_V2_DESIGN.md) | SWA-RetNet-v2 architecture, ablation, and 2k/4k WSD pretraining |
| [`TIDE_SFT_V3.md`](TIDE_SFT_V3.md) | Tide SFT v3 dataset composition, short-turn anti-echo fix, 5-mode `<|think|>` protocol, and 5,600-step results |
| [`DEPLOY.md`](DEPLOY.md) | Local dual-model play service (`8077/play/`), 5-mode thinking UI, accounts, export/import, tunnel |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Model math, training stacks, and data layouts |
| [`ANALYSIS.md`](ANALYSIS.md) / [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md) | Legacy v21 post-mortem explaining scalar retention limits at 16k |
| [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) | Top-level directory roles and canonical paths |
| [`VERSIONS.md`](VERSIONS.md) | Summary pointing to root [`../VERSIONS.md`](../VERSIONS.md) |
| [`TRAINING.md`](TRAINING.md) · [`EVAL.md`](EVAL.md) · [`DATA.md`](DATA.md) · [`REPRODUCTION.md`](REPRODUCTION.md) | Pipeline protocols, evaluation criteria, and legacy v21 reproduction commands |
| [`papers/README.md`](papers/README.md) | Bilingual technical report index and XeLaTeX build instructions |
