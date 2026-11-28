# FEATURES — feature → directory/version matrix

What this project can do, which directory owns each capability, and where the evidence lives. This is a
capability map, not a run log; for numbers see [`docs/RESULTS.md`](docs/RESULTS.md), for versions
[`VERSIONS.md`](VERSIONS.md), for authority [`CANONICAL.md`](CANONICAL.md).

## Matrix

| Feature | Canonical directory / version | State | Evidence / entry point |
| --- | --- | --- | --- |
| **Pretraining + flat data pipeline** — int16 flat shards, any-length token streams, document/EOS handling | `retnet/` runtime v2 (`flatdata.py`, `data.py`); `scripts/` tools v2 (`build_flat_corpus.py`, `prepare_pretrain_v2.py`); `retnet_hf/` hf v2 (`_FlatStage`) | live | `data_cache/pretrain_v2` (2.81 B train tokens, 6 sources); `docs/DATA.md` |
| **Chat SFT** — fresh half sample-aligned, base half re-sliced continuation windows, prompt down-weighted 0.1 (not masked), one shared chat encoder | `retnet/` (`chat.py`, `packing.py`); `scripts/build_chat_mix_v13.py`; `retnet_hf/` (`PackedChatDataset`) | live | `data_cache/chat_pack_v13` (552,330,489 tokens); `tasks/plan_repair_r2.json` stage `chat_sft`; `tests/test_eos_present.py` |
| **Training launcher + hot-loadable plan runner** — stage budgets, live LR/max-steps edits, control flags (stop/save/continue), auto-restart | `run_task.py` v2 + `tasks/` v2; `retnet_hf/` (`plan.py`, `control.py`) | live | `tasks/repair_v21_r1.json`, `tasks/longctx_run.json`; `docs/TRAINING.md` |
| **Repair pipeline (v21.1)** — function-preserving weight revival, liveness/slab audit, freeze fallback, fused-CE interlock, no_decay_1d, criterion/by-position/context evaluators | `scripts/repair/` tools v2 (`plan_surgery.py`, `plan_verify.py`, `plan_freeze.py`, `plan_eval.py`, `plan_analysis.py`); `retnet_hf/train.py` hooks | done (v21.1 delivered) | `docs/archive/plans-2026-10/repair_v21/{RESULT,PLAN,P0_EVIDENCE,CODE_BASE}.md`; `docs/RESULTS.md` §1 |
| **Long-context pipeline (v21.2)** — within-document 16k packs, γ calibration, by-position/needle evaluator, γ-revert control | `scripts/longctx/` tools v2 (`build_longctx_data.py`, `calibrate_gamma.py`, `longctx_eval.py`, `chat_val.py`) | done (T2 partial: LM yes, retrieval no) | `docs/archive/plans-2026-10/long_context/{PLAN_v2,RESULT,SUMMARY}.md`; `docs/RESULTS.md` §2 |
| **Retrieval pilot** — needle-augmented 8k/16k training packs + null-arm evaluator | `scripts/longctx/` (`build_needle_data.py`, `longctx_eval.py --needle`); `tasks/needle_run.json` | negative result (not a release) | `docs/archive/plans-2026-10/FINAL_REPORT.md` addendum; `docs/RESULTS.md` §3 |
| **Play service** — FastAPI + SSE, single-worker FIFO, O(1) recurrent decode, browser UI, Markdown + KaTeX LaTeX replies, cancellable generation, mobile layout, public tunnel, **default concise system prompt**; **accounts (register/login, cookie sessions), saved conversation history, same-model generated titles, data-format/plain-text export and data-format restore; anonymous = temporary chats only** | `serve/` serve v3 (`retnet_play_server.py`, `index.html`, `play_store.py`, `play_titles.py`, `start_play.ps1`); prompt encoder `play_v2.py` v2 | live: local `127.0.0.1:8077/play/`, public `https://retnet.ayaka157.icu/play/` | `docs/DEPLOY.md` §5–6; `tests/test_play_accounts.py`, `tests/test_play_titles.py`; live `/play/api/health` reports `checkpoints/posttrain/chat_main_v211_replay`, `accounts:true` |
| **Benchmark harness** — frozen 1,020-item bank, difficulty tiers, 44-predicate DSL, bit-exact decoder, paired significance + discrimination diagnostics | `bench/` bench v1; `scripts/bench_v3.py`, `compile_bench.py`, `bench_report.py` | live but **legacy scoring basis** (last full run on the v15b-era model) | `bench/CONTRACT.md`; `docs/EVAL.md` §6; archived reports under `docs/archive/` |
| **Verification suite** — equivalence, plan pipeline, liveness/slab, long-context data, prompt encoding, config guards; plus free post-run checks (chat behaviour, export γ) | `tests/` v2; `scripts/chat_behaviour_suite.py`, `scripts/check_export_gamma.py` | live (`python -m pytest tests -q`, 84 passed 2026-10-29) | `docs/EVAL.md` §7; `RUNBOOK.md` §4b |
| **Evaluation tooling** — 5-file criterion, by-position, context ablation/marginal, chat-val, needle, longctx gate suite | `scripts/repair/plan_eval.py`, `scripts/longctx/{longctx_eval,chat_val,needle_probe}.py` | live | `docs/EVAL.md`; `docs/RESULTS.md` |
| **Documentation + figures** — current docs set, one figures dir, publication sources | root `*.md`, `docs/`, `figures/`, `docs/latex/`, `docs/paper/` | live (docs v2) | `docs/INDEX.md`; `figures/README.md` |

## Scope — what this project does not do (as of 2026-10-28)

- No general-assistant capability: the 0.5B model holds a conversation but factual recall, arithmetic,
  code generation and structured output are weak or absent (bench v3 categories are near zero).
- No functional 16k retrieval: the long-context export improves long-range LM loss but needle accuracy
  stays at chance; 32k was never trained.
- No multi-user product: the play service serves one generation at a time by design (single worker).
  Accounts exist for saved history and titles, but there is no per-user compute isolation, billing or
  admin UI; anonymous visitors are temporary-chat only.
- No full post-training stack (RLHF/DPO), no 20×-Chinchilla pretraining, no MoE/larger models. See
  [`ROADMAP.md`](ROADMAP.md) for the explicit non-goals.
