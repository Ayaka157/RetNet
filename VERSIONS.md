# VERSIONS — one version per functional part

Rule (from the 2026-10-28 reorganisation): **every functional part of this project has exactly one
version on the mainline.** The working tree at the repository root is the mainline; a part that is not
on the mainline is history and lives under `archive/` or `docs/archive/`. See
[`CANONICAL.md`](CANONICAL.md) for the authoritative-path table and
[`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md) for the directory-level map.

This file labels the ten functional parts of the project, then the model versions, then the old plan
lineages so archived directory names stay interpretable.

## 1. Part versions (as of 2026-10-28)

| # | Part | Canonical path | Version | Owner files |
| --- | --- | --- | --- | --- |
| 1 | Core runtime — tokenizer, chat encoding, packing, data, model math | `retnet/` | **runtime v2** | `model.py`, `tokenizer.py`, `chat.py`, `packing.py`, `data.py`, `flatdata.py`, `__init__.py` |
| 2 | HF training stack — HF-format modeling, plan runner, train/eval hooks | `retnet_hf/` | **hf v2** | `modeling_retnet.py`, `train.py`, `plan.py`, `control.py`, `data.py`, `retention_fast.py`, `fused_ce.py`, `gla_kernel.py`, `gla_train_patch.py` |
| 3 | Training launcher + run configs | `run_task.py` + `tasks/` | **v2** | `run_task.py`; one JSON per run under `tasks/` |
| 4 | Data + evaluation tooling | `scripts/` | **tools v2** | active flat builders/evaluators + `scripts/repair/` + `scripts/longctx/` (only these two subdirs) |
| 5 | Serving / deployment | `serve/` | **serve v2** | `retnet_play_server.py`, `index.html`, `start_play.ps1`, `_play_supervisor.ps1`, `DEPLOY.md` |
| 6 | Benchmark harness | `bench/` | **bench v1** | `checkers.py` (44-predicate DSL), `registry.py`, `runner.py`, `fastgen.py`, `analysis.py`, frozen `data/bench_v3.jsonl`, `CONTRACT.md` |
| 7 | Verification | `tests/` | **v2** | pytest suite: model equivalence, plan pipeline, liveness/slab, long-context data, prompt encoding, config guards |
| 8 | Documentation + figures | root `*.md` + `docs/` + `figures/` | **docs v2** | this file set; `docs/` is flat (only `archive/`, `latex/`, `paper/` subdirs) |
| 9 | Artefacts — models, data, logs (gitignored, on-disk) | `checkpoints/`, `data_cache/`, `logs/` | **live artefacts** | canonical contents listed in §2–§3 |
| 10 | History | `archive/` | **immutable** | never a runtime path; read-only evidence |
| — | Chat prompt encoder (shared with serve) | `play_v2.py` (root) | **v2** | `encode_prompt_ids`, used by `serve/retnet_play_server.py` and `tests/test_play_v2_prompt.py` |

Notes:
- Parts 1 and 2 are the only two code packages. `retnet/` is format/model math shared by serving and
  scripts; `retnet_hf/` is the training stack. Neither duplicates the other's modules.
- **Training platform (mainline execution path): AutoDL GPU instances.** Parts 2–4 are executed on
  rented AutoDL instances — 2 × RTX PRO 6000 96 GB at ¥13.97/h for the mainline runs, 1 × 3090 24 GB at
  ¥1.48/h for probes, a no-GPU instance at ¥0.10/h for uploads/transfers (0.5 CPU core — never tokenise
  or train there). The workflow is: CPU/local data build (`scripts/`) → stage packs + code + base model
  → `run_task.py --config tasks/<run>.json` (`retnet_hf/`) → gate evaluation/export → pull checkpoints
  and the small log set → stop the instance. The **local RTX 3070 is dev + inference/serve only** — it
  serves the chat model (`serve/`) and runs tests, it is not where the 0.5B model is trained.
- **Archived attempts are out of the mainline:** the local-training era, the Kaggle TPU runs, the
  2026-08 early generations, `research/`, `legacy/`, the old root `train.py`/`play.py`, `hf_cache/` and
  the audited 2026-10-24 snapshots are history under `archive/` / `docs/archive/`; no current command
  reads them.
- `scripts/` is intentionally flat except `repair/` and `longctx/`; the SSH setup helper is the only
  remote-instance script kept (flat at `scripts/setup_autodl_clone_ssh.ps1`), while the rest of the old
  `scripts/linux/` helper set, one-off probes and superseded builders are archived under
  `archive/20261028_reorg/scripts_legacy/` (the linux helpers under `scripts_legacy/linux/`).
- Root plain files are fixed: `README.md`, `README.zh-CN.md`, `ROADMAP.md`, `CANONICAL.md`,
  `FEATURES.md`, `RUNBOOK.md`, `VERSIONS.md`, `AGENTS.md`, `LICENSE`, `requirements.txt`, `.gitignore`,
  `.gitattributes`, `run_task.py`, `play_v2.py`.

## 2. Model versions

All four releases are 504,179,896 parameters, 20 layers, d_model 1408, 22 heads, vocab 20,000,
chunk size 128. Canonical copies live in `checkpoints/`; the long-context pull archive keeps a second
copy of the two exported-after-repair models as evidence.

| Version | Checkpoint (canonical) | Role | Numbers / criteria | Evidence |
| --- | --- | --- | --- | --- |
| **v21.0** | `checkpoints/retnet_500m_v21_export` | baseline: end of the v21 pretrain round | held-out 5-file criterion **3.5027**; per-file 3.8609 / 2.8393 / 3.5005 / 2.7466 / 3.7320; 32.92 % non-zero params (a 166 M model in a 504 M shell) | `docs/archive/plans-2026-10/repair_v21/PLAN.md` §1, `P0_EVIDENCE.md` G0.6 |
| **v21.1** | `checkpoints/retnet_500m_repair_heldout` | **headline**: repaired C-end export after R1/R2 | criterion **2.4885** (−1.014 vs 3.5027; T1 ≤2.85 met); per-file 2.8187 / 1.6407 / 2.6485 / 2.2485 / 2.3742; **504,179,896 / 504,179,896 non-zero (100 %)**; 365 clean keys, 0 `_orig_mod.` | `docs/archive/plans-2026-10/repair_v21/RESULT.md` |
| **v21.1-chat** | `checkpoints/retnet_500m_repair_chat` | **product chat**: +5,000 chat steps after C-end | chat-val **2.2573** (T1 ≤2.46 and stretch ≤2.30 met); post-chat held-out 2.5898 = C-end +0.1013 → labelled variant, headline stays v21.1 | `docs/archive/plans-2026-10/repair_v21/RESULT.md` G4 |
| **v21.2** | `checkpoints/longctx_16k` | long-context Tier-0 export (13,000 steps @ seq 16,384) | 2k criterion **2.5524** (T2 ≤+0.10 pass, +0.0639); 16k within-doc long-tail **2.5942** (vs 3.2841; T1 pass); needle@16k **0.0978 ≈ chance** (T2 fail); 32k zero-shot 3.0214; γ calibration ≈0.01 nat only | `docs/archive/plans-2026-10/long_context/RESULT.md` |
| pilot | `archive/20261028_longctx_pull/models/needle_run` (plus `checkpoints/needle_run` if present) | retrieval pilot 1,500 steps @16k — **not a released version** | natural val 2.3698→2.3748; official needle **0.1402** vs null arm **0.1343**; `item_acc` **0** → no retrieval | `docs/archive/plans-2026-10/FINAL_REPORT.md` addendum |

Current serving default: **v21.1-chat**, `checkpoints/retnet_500m_repair_chat` (live health reports it;
see [`docs/DEPLOY.md`](docs/DEPLOY.md)).

Legacy published weights (not part of the current mainline; documented so old links make sense):
`retnet_500m_v15b_ep3` (0.5B pretrain epoch 3, val loss 1.9459) and its ep1/ep2 legs were published to
Hugging Face (`Ayaka157/RetNet-0.5B`, `-ep1`, `-ep2`); the 100M/272M family is pre-0.5B history. Their
local directories are in `archive/20261028_reorg/checkpoints_legacy/`.

Current Hugging Face publication (2026-10-29):

| Repository | Contents | Status |
| --- | --- | --- |
| `Ayaka157/RetNet-0.5B-v21.1` | v21.1 C-end weights, modeling code, 2026-10-29 report PDFs | usable headline |
| `Ayaka157/RetNet-0.5B-v21.1-chat` | v21.1-chat weights (served model) | usable with caveats |
| `Ayaka157/RetNet-0.5B-v21.2` | long-context export | research export; 16k retrieval fails |
| `Ayaka157/RetNet-0.5B-v21` | v21.0 weights (legacy) | failed baseline, kept for reproducibility |
| `Ayaka157/RetNet-FAILED-checkpoints` | explicitly failed training checkpoints | do not use |

## 3. Artefact versions

| Artefact group | Canonical contents | Version |
| --- | --- | --- |
| Checkpoints | `retnet_500m_v21_export`, `retnet_500m_repair_heldout`, `retnet_500m_repair_chat`, `longctx_16k` (+ optional `needle_run`, `longctx/` run dirs) | v21.0 / v21.1 / v21.1-chat / v21.2 |
| Data packs | `chat_pack_v13`, `pretrain_v2`, `repair_main`, `repair_anneal`, `longctx`, `needle`, `val_pack`, `wikitext103_v16k`, `wikitext2`, `nonhf` | data v2 |
| Logs | `logs/longctx`, `logs/needle`, `logs/serve*`, `logs/play_state.json`, `logs/repair_v21/` (small results summary) | current evidence |

Everything else — old chat packs, root corpora, old checkpoints, per-run logs — was moved to
`archive/20261028_reorg/{data_legacy,checkpoints_legacy,logs_legacy}/` in the 2026-10-28 reorganisation.
Data pack shapes and purposes: [`docs/DATA.md`](docs/DATA.md).

## 4. How to read the old plan lineages

**`v15b` (0.5B pretrain, 2026-10-12/13).** Three full epochs over the 552,330,489-token
`chat_pack_v13` corpus: ep1 on an RTX 3090 (67,390 steps, 13.5k tok/s), ep2 and ep3 on an RTX PRO 6000
(16,848 steps each, 55–57k tok/s). Validation loss 2.6358 → **1.9459** at ep3; that checkpoint was the
published 0.5B model and the starting point for everything after. The line restarted a full cosine per
leg (an accuracy cost), and its width-growth history left **338 M of the 504 M parameters permanently
dead** — the defect the repair round later fixed.

**`v20` / `v21` (new-corpus pretraining, 2026-10-17/19).** `v20` was the planning round that diagnosed
the real bottleneck: five legs had re-packaged the *same* 552 M tokens (≈1.1 token/parameter, 5 % of
Chinchilla), so the model never learned anything new. The plan introduced a hot-loadable plan runner
(`retnet_hf/plan.py`) that can switch corpora and budgets mid-run, and a 2.81 B-token `pretrain_v2`
corpus. Executed as `v21`: 159,857 steps, 10.23 B training tokens, 9.81 B unique (19.46 tok/param).
Held-out criterion went 3.6287 → **2.8471** at step 17,500, then **catastrophic forgetting** set in:
the last ~140k steps were almost pure code/math, ending at **3.5023** (re-measured 3.5027). The lesson
recorded in the archived reports: composition matters more than token count. The final export is the
`v21.0` baseline used by the repair round.

**`repair_v21` (2026-10-27/28, 81,000 steps).** Goal: make the 504 M shell real and recover the lost
criterion without forgetting. Weight surgery revived the dead capacity (function-preserving at step 0,
identity `max|Δlogits| = 0`), then R1 (heal 14,000 + main 40,000) and R2 (anneal 22,000 + chat 5,000)
trained on a natural-ratio mix (`repair_main`, 2.307 B tokens) and a Chinese-heavy anneal
(`repair_anneal`, 1.500 B tokens). Gates: G1 **2.7270** at 14k, G2 **2.5209** at 54k, G3 (C-end)
**2.4885** at 76k, G4 chat-val **2.2573** at 81k. Three execution bugs were found and fixed on the way
(slab-audit gradient timing, freeze-hook timing, and a wrong fused-CE backward in torch 2.8), which is
why the fused CE is now behind an explicit interlock. Outputs: v21.1 headline and v21.1-chat.

**`long_context` (2026-10-28 Tier 0).** Goal: extend usable context from 2k to 16k on ≈¥60. 13,000
steps at seq 16,384 (0.852 B tokens) on within-document long packs built from Wikimedia/Gutenberg
only; base = C-end with 20 heads' γ calibrated to ≈0.99995 (C1 candidate). Registered success T2 was
only partially met: long-range LM improved −0.69 nat at 16k and −0.62/−0.63 at 4k/8k, 2k criterion
regressed only +0.064, but needle-in-haystack stayed at chance (0.0978). The γ-revert control showed
calibration contributed ≈0.01 nat — the data did the work. Output: v21.2. Tier 1 (B1/B2, 32k,
retrieval objective) is specified but unfunded (see [`ROADMAP.md`](ROADMAP.md)).

**`needle_run` (retrieval pilot, 2026-10-28).** 1,500 steps of needle-style training from v21.2
proved that more of the same data is not enough: natural loss stayed flat, teacher-forced digit accuracy
0.107 → 0.111, `item_acc` 0, and the official needle score 0.1402 collapsed against its null arm
0.1343. This is why retrieval training is on the roadmap as a funded research item, not a quick fix.
