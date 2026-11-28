# RUNBOOK — operating the mainline

Scope: how to test, build data, train, evaluate, serve and archive this repository (2026-10-28 mainline).
Authority rules: [`CANONICAL.md`](CANONICAL.md) · versions: [`VERSIONS.md`](VERSIONS.md) · docs index:
[`docs/INDEX.md`](docs/INDEX.md). Detailed protocols: [`docs/TRAINING.md`](docs/TRAINING.md),
[`docs/EVAL.md`](docs/EVAL.md), [`docs/DATA.md`](docs/DATA.md), [`docs/DEPLOY.md`](docs/DEPLOY.md).

## 0. Environment

**Training platform: AutoDL GPU instances.** The model is trained on rented AutoDL instances; the local
machine is dev + inference/serve only. Canonical workflow: build tokens/data (CPU) → rent an instance,
stage packs/code/base model → `run_task.py --config tasks/<run>.json` → evaluate gates and export on the
instance → pull checkpoints and the small log/summary set → stop the instance → serve locally with
`serve/` (127.0.0.1:8077 + cloudflared tunnel). Archived attempts (local-training era, Kaggle TPU runs,
2026-08 generations, `research/`, `legacy/`, old root `train.py`/`play.py`, `hf_cache/`, audited
2026-10-24 snapshots) are history, not steps in this workflow.

| Hardware | Price | Role |
| --- | --- | --- |
| 2 × RTX PRO 6000 96 GB | ¥13.97 /h | mainline training (DDP, 65,536 tok/step) |
| 1 × RTX PRO 6000 96 GB | ¥6.98 /h | single-card runs (not rented so far) |
| 1 × RTX 3090 24 GB | ¥1.48 /h | small probes (not rented so far) |
| RTX 3070 8 GB (local) | free | dev, tests, serving the play UI |
| RTX 4090 Laptop (local) | free | local training/eval via SSH, not the mainline |
| No-GPU instance | ¥0.10 /h | uploads/transfers only; **0.5 CPU core — never tokenise/train there** |

| Item | Value |
| --- | --- |
| Local interpreter | `C:\Tools\Miniconda3\envs\AI\python.exe` (Python 3.12) |
| Python package root | repository root (`E:\Workspaces\RetNet`) — run every command from there |
| Training/decode GPU | local RTX 3070 8 GB (serving/tests); rented 2× RTX PRO 6000 96 GB (training) |
| Remote training | AutoDL instances, SSH aliases set by `scripts/setup_autodl_clone_ssh.ps1`; `autodl2` now targets the replacement GPU instance ([2026-11-15 verification](docs/research/REMOTE-MIGRATION-2026-11-15.md)) |
| Remote GPU env | `export PATH=/root/miniconda3/bin:$PATH`; torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2, accelerate 1.15.0 |
| Cache/HF | `HF_HOME=E:\Workspaces\RetNet\hf_cache` (historical); big files on E: only |
| Never run | `pip install` on the training instance without checking versions; destructive git commands |

## 1. Tests and smoke

```powershell
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q
# import smoke for the mainline packages
C:\Tools\Miniconda3\envs\AI\python.exe -c "import retnet, retnet_hf, serve, bench, run_task, play_v2; print('ok')"
```

- Run `pytest` **without** `RETNET_FAST_CHUNKWISE` exported. With the flag set, `test_growth_trainable`
  exercises the legacy fast-kernel cache built under `torch.inference_mode()` and fails on torch 2.8 —
  pre-existing, unrelated to training correctness.
- Current mainline result (2026-10-28): `84 passed` — this is the code-level gate. The older "66 passed"
  figure in the repair-era plans counted a different suite state; do not quote it as current.

## 2. Data builds

Canonical packs and shapes: [`docs/DATA.md`](docs/DATA.md). All builders are CPU-only.

```powershell
# repair mixes + criterion val_pack + audit (hardlink farms of pretrain_v2; no copy, no retokenisation)
python scripts/repair/plan_build_data.py --mode mixes
python scripts/repair/plan_build_data.py --mode valpack
python scripts/repair/plan_build_data.py --mode audit      # must print ALL PASS (eos 0.03–0.15 %)

# long-context packs (docs -> L1 rows + val_docs; then mixes for A1/A2/A3)
python scripts/longctx/build_longctx_data.py docs
python scripts/longctx/build_longctx_data.py mixes

# needle packs for retrieval training (16k/8k) + dev-slice val pack
python scripts/longctx/build_needle_data.py

# chat / flat corpora
python scripts/build_chat_mix_v13.py --base data_cache/chat_pack_v9 --out_dir data_cache/chat_pack_v13 --seq_len 2048 --r1_max_chars 4000
python scripts/build_flat_corpus.py --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json --out data_cache/<pack> --parquet '<glob>' --max-tokens <n>
```

Rebuild recipes for packs that were skipped during the old-machine rescue (do not re-download unless
needed): `archive/20261028_recover/RECIPES.md`.

## 3. Training

One JSON per run in `tasks/`; the launcher is `run_task.py` and the stage plan is `tasks/plan_*.json`
(read by `retnet_hf/plan.py`). Canonical runs:

| Stage | Config | Plan | Steps | Notes |
| --- | --- | --- | --- | --- |
| Repair R1 | `tasks/repair_v21_r1.json` | `tasks/plan_repair_r1.json` | 54,000 | heal 14k (`repair_main`) + main 40k |
| Repair R2 | `tasks/repair_v21_r2.json` | `tasks/plan_repair_r2.json` | 27,000 | anneal 22k (`repair_anneal`) + chat 5k (`chat_pack_v13`) |
| Long-context | `tasks/longctx_run.json` | `tasks/plan_longctx.json` | 13,000 @ seq 16,384 | A1 7k → A2 4.5k → A3 1.5k |
| Retrieval pilot | `tasks/needle_run.json` | `tasks/plan_needle.json` | 1,500 @ 16,384 | negative result; keep for reference |

```powershell
# remote (2× PRO 6000, DDP nproc=2):
$env:RETNET_FAST_CHUNKWISE="1"
$env:TORCHINDUCTOR_CACHE_DIR="/root/autodl-tmp/inductor_cache"
# do NOT export RETNET_FUSED_CE (wrong backward in torch 2.8; must be absent)
python run_task.py --config tasks/repair_v21_r2.json
python run_task.py --config tasks/repair_v21_r2.json --status
python run_task.py --config tasks/repair_v21_r2.json --resume
```

Hard rules (learned from the 2026-10 runs; see `docs/TRAINING.md` §6):
- **Fused CE interlock:** training must not export `RETNET_FUSED_CE`; `modeling_retnet.py` additionally
  requires `RETNET_ALLOW_FUSED_CE=1`. The chunked weighted CE is the default.
- **Liveness + slab audit:** the preflight validates a surgery manifest; the slab audit must show 0 dead
  slabs from step 2 (step-1 read-side cascade ≈868 is expected after revival).
- **`no_decay_1d`:** 1-D parameters (per-head γ and gates) must be excluded from weight decay;
  `tasks/longctx_run.json` sets `"no_decay_1d": true`. Never put fp32 γ into AdamW weight decay.
- **Save limits:** `save_total_limit` 3–4 on the 100 GB disk; the longctx run pruned intermediate
  checkpoints (`checkpoint-7000/10800`), so offline G2/G3-style gates must be planned before a run.
- **Throughput floor:** the repair plan's hard stop was <1.45 it/s; the longctx fallback to 8k at
  <1.05 it/s (`tasks/longctx_run8k.json` is prepared but was not used).
- **Stop cleanly** with control flags (`retnet_hf/control.py`, files under `logs/`), not by killing
  `train.py` — `run_task.py` would auto-restart it.

## 4. Evaluation

```powershell
# 5-file criterion (4,454,400 tokens; skypile excluded), by-position, context metrics
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout --tag heldout --by-position --ctx-ablation

# chat validation
python scripts/longctx/chat_val.py --model checkpoints/retnet_500m_repair_chat --tag chat

# long-context gate suite: 2k criterion + by-position + needle (+ ctx proxy, marked)
python scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k --tag g4 --all
python scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k --tag g4 --criterion --bypos --needle --eval-slice

# needle teacher-forced probe (pilot pack)
python scripts/longctx/needle_probe.py --model checkpoints/needle_run --tag probe
```

Expected current numbers: criterion 2.4885 (v21.1), 2.5524 (v21.2 @2k); 16k long-tail 2.5942;
needle 0.0978; chat-val 2.2573. Criteria definitions and pass/fail tiers: [`docs/EVAL.md`](docs/EVAL.md).

## 4b. Free regression checks (no rental, no training)

These catch the two failure modes that loss gates miss: chat default behaviour and a long-context export
whose decay has collapsed. Both are local and need no paid GPU rental (the behaviour suite needs the
local 3070, ≈2–5 min; the γ check is CPU-only, ≈2 s).

```powershell
# chat behaviour: cap-hits, unclosed <think>, turn/eos stops, median length, tok/s
python scripts/chat_behaviour_suite.py --model checkpoints/retnet_500m_repair_chat --max-new 200

# decay audit: a "16k" export must keep >=1 head with w(16k) >= 0.1 (exit 1 otherwise)
python scripts/check_export_gamma.py --model checkpoints/longctx_16k --claim-context 16384
python scripts/check_export_gamma.py --model checkpoints/retnet_500m_repair_chat --claim-context 2048
```

The 2026-10-29 baseline (documented in [`docs/ANALYSIS.md`](docs/ANALYSIS.md) §3.4/§4): no-system
17/18 cap-hits and 16/18 unclosed `<think>`; concise preset 3–6/18 and 1–2/18 (two runs). `longctx_16k`
fails the γ check by design (0 heads; max w(16k) 0.001) — do not ship it as a working 16k model. The served
UI now defaults to the concise preset; the suite's `--conditions none` measures what an empty system prompt
would do.

## 5. Serve — start / stop / status

```powershell
.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat   # start (backend + tunnel + supervisor)
.\serve\start_play.ps1 -Status                                      # state file pids + real port/health check
.\serve\start_play.ps1 -Stop                                        # summary, then stop all owned pids
.\serve\start_play.ps1 -Clean                                       # force cleanup (stale state file / hard kill)
.\serve\start_play.ps1 -NoTunnel                                    # backend only (no cloudflared)
.\serve\start_play.ps1 -Foreground                                  # debug backend in the foreground
.\serve\start_play.ps1 -AccountsDb logs\play_accounts.db            # optional: move account/history DB
```

- Local: `http://127.0.0.1:8077/play/` · public: `https://retnet.ayaka157.icu/play/` ·
  health: `GET /play/api/health` (must report `"model": "checkpoints/retnet_500m_repair_chat"`,
  `"dtype": "bf16"`, `"context_max": 2048`, `"params": 504179896`, `"accounts": true`).
- **Accounts / history / titles (serve v3):** anonymous visitors are temporary-chat only; registered
  users persist conversations in SQLite (default `logs/play_accounts.db`, `--accounts_db`/`-AccountsDb`
  to move it) and get model-generated titles from the same served weights (`serve/play_titles.py`).
  Back up the DB while stopped (or `sqlite3 … ".backup …"` while running); deleting it resets accounts
  and history. Backend edits (`retnet_play_server.py`, `play_store.py`, `play_titles.py`) need a
  controlled restart; `index.html` is read per request. API and export/import format:
  [`docs/DEPLOY.md`](docs/DEPLOY.md) §6.
- The server binds `127.0.0.1` only on purpose; the public path is the cloudflared tunnel (no port
  forwarding, no firewall rules). Do not expose port 8077 directly.
- Do not stop or restart the service while a training run or a reorganisation is moving files under
  `serve/` or the served checkpoint. Current state file: `logs/play_state.json`.
- Do not touch other cloudflared tunnels on this machine (the script only matches processes whose
  command line belongs to this service).
- Details, UI features and tunnel configuration: [`docs/DEPLOY.md`](docs/DEPLOY.md).
- **Stopping a generation:** `/api/chat` SSE starts with `{"type":"job","id":…}`; the UI's 停止 button
  sends `POST /play/api/cancel {"id": …}` and then aborts the local stream, so the worker stops at the
  next token (health `generating` false in ~0.1 s, queue advances for the next user). API clients can do
  the same with the id from the `job` event; closing the page also cancels (`pagehide`).

## 6. Archiving rules

1. **Never delete tracked evidence.** Move it: `Move-Item`/`mv` (same volume) into
   `archive/20261028_reorg/<bucket>/` or an existing `archive/<dated>/` tree, preserving relative paths
   so the archive index remains readable.
2. **Canonical paths must not move.** Never relocate `retnet/`, `retnet_hf/`, `scripts/`, `serve/`,
   `bench/`, `tasks/`, `tests/`, `checkpoints/`, `data_cache/`, `logs/` — renames of canonical paths are
   forbidden from now on.
3. **Big gitignored artefacts move directly** (checkpoints, data, logs): do not duplicate GBs, and do
   not leave a partially moved canonical directory.
4. **One version per part.** If a directory is superseded, the whole directory (not half of it) goes to
   the archive bucket; the canonical path keeps exactly one version.
5. Update the archive index (`archive/20261028_reorg/INDEX.md`, owned by the archive curator) and write
   a report under `archive/20261028_reorg/reports/` for every move batch.
6. Old documentation is archived under `docs/archive/`; archived docs are frozen evidence — do not edit
   their bodies, only their index/README may be updated.

## 7. Verification checklist (before claiming work is done)

- [ ] `python -m pytest tests -q` green; import smoke for `retnet`, `retnet_hf`, `serve`, `bench`,
      `run_task`, `play_v2`. Serving tests: `tests/test_play_v2_prompt.py`,
      `tests/test_play_accounts.py` (accounts/sessions/history/import, HTTP contract, no model),
      `tests/test_play_titles.py` (title prompt/sanitize/generation contract, fake model).
- [ ] Canonical paths exist with the expected contents (models load with `from_pretrained`, 365 keys,
      expected file sizes; data packs readable via mmap headers; logs dirs present).
- [ ] No new references to moved paths (`20261024_*`, `legacy/`, `Kaggle/`, `research/`, `Papers/`,
      `docs/plans/`) except through `archive/`.
- [ ] Every local relative link in new/updated markdown resolves.
- [ ] `GET /play/api/health` returns 200 with the expected model; do not restart it just to verify.
- [ ] After UI changes, `GET /play/` still serves the page (index.html is read per request) and the
      inline JS parses (`node --check` on the extracted `<script>`); the default system prompt is the
      concise preset and can be cleared/overridden in 设置; anonymous chat still works without a cookie
      and stores nothing; logged-in conversation open/continue/title/export/import flows work against a
      live `-NoTunnel` backend (see `docs/DEPLOY.md` §6).
- [ ] `docs/` top level contains exactly the current docs set plus `archive/`, `latex/`, `paper/`.
- [ ] Report written in `archive/20261028_reorg/reports/<member>.md`.

## 8. Quick troubleshooting

| Symptom | Cause / action |
| --- | --- |
| eval loss explodes / diverges early | `RETNET_FUSED_CE` exported; unset it (interlock requires both `RETNET_FUSED_CE=1` and `RETNET_ALLOW_FUSED_CE=1`) |
| `pytest` fails in `test_growth_trainable` | `RETNET_FAST_CHUNKWISE` exported; run tests plain |
| `--resume` trains at the wrong batch size | HF Trainer restores `_train_batch_size` from `trainer_state.json`; `retnet_hf/train.py::_sync_resume_state` should fix it — verify the printed batch |
| CUDA OOM at seq 2048 | batch 16 → 8, or `grad_accum=2`; 77–80 GiB peak per 96 GB card |
| 16k first step takes minutes | `torch.compile` + Inductor autotune; cache in `TORCHINDUCTOR_CACHE_DIR`; measure the *second* step before judging throughput |
| `rows are 2049 wide, expected 16385` | val pack must match the seq_len of the run (`longctx` uses `data_cache/longctx/val_16k_flat`) |
| serve page 502 but process alive | supervisor normally stops the connector; run `.\serve\start_play.ps1 -Status`, then `-Clean`/restart |
| machine sleep kills the service | power settings: `powercfg /change standby-timeout-ac 0` |
| no-GPU instance is extremely slow | cgroup quota is 0.5 CPU core; never run tokenisation or tests there |
