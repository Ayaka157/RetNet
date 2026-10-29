# CANONICAL — what is authoritative in this workspace

Written 2026-10-28 for the single-mainline reorganisation ([`archive/20261028_reorg/PLAN.md`](archive/20261028_reorg/PLAN.md)).

## 0. The one rule

**The working tree at the repository root, on branch `main`, is the mainline.** Every canonical
artifact — code, configs, tests, docs, model checkpoints, data packs, logs — lives in the working
tree at a path listed in §1 and §2. There is no second authoritative tree.

- **One version per part.** A part with two candidate directories is a bug, not a choice. Change goes
  into the mainline path; the old version moves to `archive/`.
- **History is evidence, not a reference.** The audited snapshots (`20261024_Submit_pre-audit/`,
  `20261024_verification/`) and every relocated tree were moved under
  `archive/20261028_reorg/` on 2026-10-28. They are read-only evidence; nothing runs from them, and
  they are never edited to stay in sync. When a snapshot and the mainline disagree, **the mainline is
  what executes**; the snapshot records what was audited on 2026-10-24.
- **Canonical paths must not move.** `retnet/`, `retnet_hf/`, `scripts/`, `serve/`, `bench/`, `tasks/`,
  `tests/`, `checkpoints/`, `data_cache/`, `logs/` keep their names. Future reorganisations may only add
  to `archive/`, never relocate a canonical path again.
- **Do not copy a snapshot (or archive copy) over the mainline.** Reconcile code changes through the
  working tree; external evidence is for reference only.

Git baseline: branch `main`; the last audit-era commit is `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`.
The 2026-10-28 reorganisation itself is committed by the Lead after verification.

## 1. Canonical paths by part

| Part | Canonical path | Version | Role |
| --- | --- | --- | --- |
| Core runtime | `retnet/` | runtime v2 | tokenizer, chat encoding, packing, flat/packed datasets, model math |
| HF training stack | `retnet_hf/` | hf v2 | HF-format modeling, plan runner, train/eval hooks, fused-CE interlock, GLA kernel |
| Training launcher | `run_task.py` | v2 | `python run_task.py --config tasks/<run>.json` |
| Run configs | `tasks/` | v2 | one JSON per training plan/run (R1, R2, longctx, needle, probes) |
| Chat encoder | `play_v2.py` | v2 | `encode_prompt_ids`, imported by `serve/` and tests |
| Data + eval tooling | `scripts/` (+ `scripts/repair/`, `scripts/longctx/`) | tools v2 | data builders, criterion/by-position evaluators, repair and long-context pipelines |
| Serve | `serve/` | serve v2 | FastAPI play service, port 8077, `/play/`, cloudflared tunnel |
| Bench harness | `bench/` | bench v1 | frozen item bank, 44-predicate grading DSL, decoders, runner, analysis |
| Tests | `tests/` | v2 | pytest suite for the mainline |
| Docs | root `*.md` + `docs/` | docs v2 | current docs set; `docs/` flat except `archive/`, `latex/`, `paper/` |
| Figures | `figures/` | docs v2 | the only figures directory in the repository |

## 2. Canonical models (`checkpoints/`)

Only these model directories are canonical; everything else was moved to
`archive/20261028_reorg/checkpoints_legacy/`.

| Directory | Version | Role | Key number |
| --- | --- | --- | --- |
| `checkpoints/retnet_500m_v21_export` | v21.0 | baseline for the repair round | criterion 3.5027 |
| `checkpoints/retnet_500m_repair_heldout` | v21.1 | **headline** repaired model | criterion 2.4885; 100 % live params |
| `checkpoints/retnet_500m_repair_chat` | v21.1-chat | **served** chat model | chat-val 2.2573 |
| `checkpoints/longctx_16k` | v21.2 | long-context export | 2k 2.5524; 16k long-tail 2.5942; needle ≈ chance |
| `checkpoints/needle_run` (optional) | pilot | retrieval pilot — not a release | needle 0.1402 vs null 0.1343 |

`retnet_500m_repair_heldout` and `longctx_16k` also exist under
`archive/20261028_longctx_pull/models/` as pulled evidence; the canonical copies are in
`checkpoints/`.

Current Hugging Face mirrors (2026-10-29): `Ayaka157/RetNet-0.5B-v21.1`,
`Ayaka157/RetNet-0.5B-v21.1-chat`, `Ayaka157/RetNet-0.5B-v21.2`; the legacy v21.0 repo is
`Ayaka157/RetNet-0.5B-v21`. Published weights are exports, not a second mainline. Exact
per-version numbers and criteria: [`VERSIONS.md`](VERSIONS.md) §2,
[`docs/RESULTS.md`](docs/RESULTS.md).

## 3. Canonical data (`data_cache/`)

Canonical packs, their shapes and purposes are in [`docs/DATA.md`](docs/DATA.md). The set is:
`chat_pack_v13`, `pretrain_v2`, `repair_main`, `repair_anneal`, `longctx`, `needle`, `val_pack`,
`wikitext103_v16k`, `wikitext2`, `nonhf` (plus the inventory files `index.json`, `dataset_survey.json`,
`INDEX.md`). All other packs are in `archive/20261028_reorg/data_legacy/`. `data_cache/` is gitignored
and exists on disk only; rebuild recipes for skipped packs are in
`archive/20261028_recover/RECIPES.md`.

## 4. Canonical logs (`logs/`)

`logs/longctx`, `logs/needle`, `logs/serve*`, `logs/play_state.json` and the small summary set in
`logs/repair_v21/` (copied out of the 5.7 GB planner log tree) are canonical evidence. Every other
per-run log directory is archived under `archive/20261028_reorg/logs_legacy/`. `logs/` is gitignored;
the durable results are also written up in [`docs/RESULTS.md`](docs/RESULTS.md).

## 5. Root file set

Only these plain files belong at the root (anything else was archived on 2026-10-28):
`README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`, `FEATURES.md`, `RUNBOOK.md`,
`VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `.gitattributes`,
`run_task.py`, `play_v2.py`.

`train.py` and `play.py` (the old handwritten entry points) are archived in
`archive/20261028_reorg/legacy_root/`; `play_v2.py` is the current encoder and `run_task.py` the
current launcher. See [`FEATURES.md`](FEATURES.md) for the feature → directory matrix.
