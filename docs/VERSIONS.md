# VERSIONS — summary

The authoritative, complete version map is [`../VERSIONS.md`](../VERSIONS.md) at the repository root.
This page is the short form: what "one version per part" means, and which model version is current.

## Rule

Every functional part has **exactly one** version on the mainline (the working tree at the repo root,
branch `main`). A second directory for the same part is history and must live under `archive/` or
`docs/archive/`. Canonical paths never move; changes go into the mainline, history goes into the
archive. See [`../CANONICAL.md`](../CANONICAL.md) §0.

## Part versions (2026-10-28)

| # | Part | Canonical path | Version |
| --- | --- | --- | --- |
| 1 | Core runtime | `retnet/` | runtime v2 |
| 2 | HF training stack | `retnet_hf/` | hf v2 |
| 3 | Training launcher + run configs | `run_task.py` + `tasks/` | v2 |
| 4 | Data + evaluation tooling | `scripts/` (+ `repair/`, `longctx/`) | tools v2 |
| 5 | Serving / deployment | `serve/` | serve v2 |
| 6 | Benchmark harness | `bench/` | bench v1 |
| 7 | Verification | `tests/` | v2 |
| 8 | Documentation + figures | root `*.md` + `docs/` + `figures/` | docs v2 |
| 9 | Artefacts (models/data/logs) | `checkpoints/`, `data_cache/`, `logs/` | live artefacts |
| 10 | History | `archive/` | immutable |
| — | Chat prompt encoder | `play_v2.py` | v2 |

## Model versions

| Version | Checkpoint | Role | Key number |
| --- | --- | --- | --- |
| v21.0 | `checkpoints/retnet_500m_v21_export` | baseline | criterion 3.5027 |
| **v21.1** | `checkpoints/retnet_500m_repair_heldout` | **headline repaired** | criterion **2.4885**, 100 % live params |
| v21.1-chat | `checkpoints/retnet_500m_repair_chat` | **served chat model** | chat-val **2.2573** |
| v21.2 | `checkpoints/longctx_16k` | long-context export | 2k **2.5524**; 16k long-tail **2.5942**; needle ≈ chance |
| pilot | `needle_run` (not a release) | retrieval pilot | needle 0.1402 vs null 0.1343 → negative |

Numbers, criteria, per-file values and canonical directories: [`../VERSIONS.md`](../VERSIONS.md) §2 and
[`RESULTS.md`](RESULTS.md). The old plan lineages (`v15b`, `v20`/`v21`, `repair_v21`, `long_context`,
`needle_run`) are explained in [`../VERSIONS.md`](../VERSIONS.md) §4 so archived directory names remain
interpretable.

## Artefact versions

- **Data:** data v2 = the ten canonical packs in `data_cache/` ([`DATA.md`](DATA.md)).
- **Logs:** current evidence only — `logs/longctx`, `logs/needle`, `logs/serve*`, `logs/repair_v21/`.
- **Legacy:** old chat packs, corpora, checkpoints and per-run logs live in
  `archive/20261028_reorg/{data_legacy,checkpoints_legacy,logs_legacy}/`; they are not used by any
  current command.
