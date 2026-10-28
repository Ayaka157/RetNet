# Figures

The single figures directory of the project (2026-10-28: `docs/figures/` was merged into here and
removed). Every figure comes from a real artefact; `raw/` holds the untitled PDF variants used by the
technical report, `data/` the CSVs behind the 0.5B curves, `shots/` UI screenshots.
`v21_training_status.png` is the current v21-era training-status plot (source:
`scripts/plot_training_status.py`).

Regenerate the curves with `python scripts/export_figures.py`. The 0.5B data comes from the training
states now archived under
`archive/20261028_reorg/checkpoints_legacy/retnet_500m_v15b*/trainer_state.json` (ep1 is
`retnet_500m_v15b/checkpoint-67390/trainer_state.json`). The 272M source checkpoints were already
deleted before the 2026-10-28 reorganisation, so `fig-loss`/`fig-lr`/`fig-steps` are preserved
artefacts whose raw data is no longer local.

| File | What it shows |
| --- | --- |
| `fig-0p5b-loss` | validation/training loss across the three 0.5B legs vs cumulative tokens |
| `fig-0p5b-lr` | the per-leg cosine LR schedule (1.1e-4 → 1.1e-5, 500 warmup) |
| `fig-0p5b-step` | composition of one 575 ms optimisation step (GEMM/elementwise/reduction) |
| `fig-bench-cats` | `bench_v3` scores by category — **legacy scoring basis** (v15b-era model) |
| `fig-loss`, `fig-lr`, `fig-steps`, `fig-truncation`, `fig-gemm`, `fig-kernels` | 272M-stage figures (preserved artefacts) |
| `v21_training_status.png` | v21 training-status snapshot (current era; see `docs/RESULTS.md`) |
| `shots/cv-roleplay-zhongli`, `cv-roleplay-luxun`, `cv-chat-h` | UI screenshots from the v15b-era epoch-3 model (legacy model, historical UI) |

Figures are labelled in English (they were drawn for the bilingual technical report). Publication
sources live in `docs/latex/` (PDF build) and `docs/paper/` (reference paper). Current documentation
index: [`../docs/INDEX.md`](../docs/INDEX.md).
