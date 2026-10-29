# docs/INDEX — current documentation

One page to find everything. All documents below describe the **current mainline** (2026-10-28). Numbers
quoted here are the current ones; old numbers live only in `docs/archive/` and are labelled legacy when
referenced. Authority: [`../CANONICAL.md`](../CANONICAL.md) · versions: [`../VERSIONS.md`](../VERSIONS.md).

## Start here

| If you want to … | Read |
| --- | --- |
| understand what the project is and see current results | [`../README.md`](../README.md) · [`RESULTS.md`](RESULTS.md) |
| understand **why** chat and 16k ability fell short (evidence + benchmarks) | [`ANALYSIS.md`](ANALYSIS.md) |
| work on the code | [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`../CANONICAL.md`](../CANONICAL.md) |
| find which directory owns a feature | [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) · [`../FEATURES.md`](../FEATURES.md) |
| check which version is canonical | [`VERSIONS.md`](VERSIONS.md) · [`../VERSIONS.md`](../VERSIONS.md) |
| run tests / builds / training / eval / serve | [`REPRODUCTION.md`](REPRODUCTION.md) · [`../RUNBOOK.md`](../RUNBOOK.md) |
| understand a specific pipeline | [`TRAINING.md`](TRAINING.md) · [`EVAL.md`](EVAL.md) · [`DATA.md`](DATA.md) |
| deploy or debug the play service | [`DEPLOY.md`](DEPLOY.md) |
| decide what to do next | [`../ROADMAP.md`](../ROADMAP.md) |

## Current docs (this directory)

| Document | What it covers |
| --- | --- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | model math, the HF training stack, data formats, the plan runner, serving path |
| [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) | every top-level directory/subdirectory: purpose, canonical vs archive, owner files |
| [`VERSIONS.md`](VERSIONS.md) | summary of the part/model version map; links to root `VERSIONS.md` |
| [`RESULTS.md`](RESULTS.md) | consolidated results: repair, long-context, retrieval pilot, serve; honest negatives; budget |
| [`ANALYSIS.md`](ANALYSIS.md) | why the chat and 16k goals were met on proxy metrics but not on ability: training history, data/objective mechanisms, γ-collapse evidence, local behavioural and needle benchmarks, what would fix each, documentation corrections |
| [`ANALYSIS.zh-CN.md`](ANALYSIS.zh-CN.md) | Chinese translation of the analysis; the English version is authoritative (a version note at the top lists the differences) |
| [`REPRODUCTION.md`](REPRODUCTION.md) | environment, data packs, exact training/eval commands, expected numbers, known deviations |
| [`DEPLOY.md`](DEPLOY.md) | play service, cloudflared tunnel, UI/mobile behaviour, model choice |
| [`DATA.md`](DATA.md) | canonical data packs, shapes/token counts, purpose; legacy packs; rebuild recipes |
| [`TRAINING.md`](TRAINING.md) | training stages R1/R2/longctx, plans and gates, the "correct training" checklist |
| [`EVAL.md`](EVAL.md) | criteria, protocols, T1/T2 tiers, gate definitions, long-context/needle/chat-val evaluation |

## Root-level documents

[`../README.md`](../README.md) (English overview) · [`../README.zh-CN.md`](../README.zh-CN.md) (Chinese
overview, same facts) · [`../ROADMAP.md`](../ROADMAP.md) · [`../CANONICAL.md`](../CANONICAL.md) ·
[`../FEATURES.md`](../FEATURES.md) · [`../RUNBOOK.md`](../RUNBOOK.md) · [`../VERSIONS.md`](../VERSIONS.md) ·
[`../AGENTS.md`](../AGENTS.md).

## Historical docs — `docs/archive/`

Frozen evidence; not a source of current facts.

| Path | Content |
| --- | --- |
| [`archive/plans-2026-10/`](archive/plans-2026-10/) | the 2026-10 plan set: `repair_v21/` (PLAN, RESULT, P0_EVIDENCE, CODE_BASE, reviews), `long_context/` (PLAN_v1/v2, REVIEW-A/B, DECISION, SUMMARY, RESULT), `FINAL_REPORT.md`, the earlier `reorg-20261024` plan and execution log |
| [`archive/notes-2026-10/`](archive/notes-2026-10/) | old numbered engineering notes: error lists, training-code walk-throughs, model-structure changes, the 2026-10-17 dataset inventory |
| [`archive/report-src-2026-10/`](archive/report-src-2026-10/) | sources used to build the 0.5B technical report (`facts.md`, `verification.md`, `build.md`, …) |
| [`archive/restored-2026-10-24/`](archive/restored-2026-10-24/) | 26 notes restored during the 2026-10-24 reorganisation, with their own `INDEX.md`/`README.md` |
| [`archive/`](archive/) (files) | loose old dataset tables and review notes kept as evidence |

## Publication sources and figures

| Path | Content |
| --- | --- |
| [`latex/`](latex/) | LaTeX sources/builders for the bilingual technical reports; the **2026-10-29 0.5B edition** is a shared bilingual body (`reports/0p5b_v2/body.tex`) with thin zh/en wrappers, PDFs under `zh/` and `en/`; `README.md` explains the build |
| [`paper/`](paper/) | the RetNet paper text/PDF used as the reference (arXiv 2307.08621) |
| [`../figures/`](../figures/) | the single figures directory: PDF+PNG for every training curve/benchmark figure, raw CSVs, UI screenshots |

## Evidence outside docs/

[`../archive/20261028_reorg/`](../archive/20261028_reorg/) (this reorganisation: snapshots, legacy
trees, archive index/reports) · [`../archive/20261028_recover/`](../archive/20261028_recover/) (old
machines rescue: `MANIFEST.md`, dataset rebuild `RECIPES.md`) ·
[`../archive/20261028_longctx_pull/`](../archive/20261028_longctx_pull/) (pulled long-context
artefacts and model copies).
