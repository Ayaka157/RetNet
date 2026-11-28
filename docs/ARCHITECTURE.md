# ARCHITECTURE — model, training stack, data formats, serving

Code parts: `retnet/` (runtime v2) and `retnet_hf/` (hf v2); entry points `run_task.py` and `play_v2.py`;
serving `serve/`. Versions: [`../VERSIONS.md`](../VERSIONS.md). Directory ownership:
[`DIRECTORY_MAP.md`](DIRECTORY_MAP.md).

## 1. The model

RetNet-0.5B, 504,179,896 parameters, implemented twice against the same math: `retnet/model.py`
(handwritten core, used by serving and older entry points) and `retnet_hf/modeling_retnet.py`
(HuggingFace-format wrapper used by the Trainer). Only `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`,
`nn.GroupNorm`, `nn.Dropout` are used.

```
vocab            20,000  ByteLevel BPE (data_cache/chat_pack_v13/bpe_tokenizer.json currently)
d_model          1,408
layers           20
heads            22          key_dim 64 / head; value_dim 2,816 total
ffn_dim          2,816
chunk_size       128
context          2,048 trained (16,384 in the long-context export)
dtype            bf16 training/decoding; fp32 for γ, positions and normalisation statistics
```

Retention, from the paper (arXiv 2307.08621):

```
S_n   = γ · S_{n-1} + K_n^H V_n                   (recurrent form, O(1) state per layer)
R_n   = Q_n S_n
D_nm  = γ^(n-m)  if n ≥ m else 0                  (parallel form, masked causal decay)
γᵢ    = 1 − 2^(−5−i)                              (multi-scale init per head, then learnable)
MSR   = (swish(X W_G) ⊙ GroupNorm_h(heads)) W_O
```

Design decisions that are load-bearing (do not change casually):

- **Three forward forms over one set of weights:** parallel (prefill), chunkwise (training; closed-form
  state scan in `retention_fast.py`), recurrent (token-by-token decoding). They agree in value but not
  bit-for-bit at production scale; tests assert `1e-4` only at toy scale.
- **γ is a learnable `nn.Parameter` (`use_gla=true`) and must stay fp32.** bf16 near 1.0 has 8-bit
  resolution and collapses heads onto exactly 1.0, erasing the multi-scale structure. 1-D parameters
  (γ, gate vectors) are excluded from weight decay (`no_decay_1d`).
- **xPos relative position:** the paper's complex rotation is implemented as an equivalent real 2-D
  rotation (`_rotations`/`_project_and_rotate`), with positions and frequencies kept in fp32.
- **Width growth through `GrowthLayerNorm`:** a narrower checkpoint is widened with new input columns
  zeroed so the wider model is function-preserving at step 0. The historical defect (`gamma_new = 0`
  stops its own gradient) is why the v21 checkpoint had 338 M dead parameters; the repair round revived
  them with `scripts/repair/plan_surgery.py` and verified `max|Δlogits| = 0` at step 0.
- **Optional GLA-S gate (`gla_rank > 0`)** is implemented (`retnet_hf/gla_kernel.py`,
  `gla_train_patch.py`); no released checkpoint uses it (`gla_rank: 0`). The 2026-11-12 8k branch adds
  chunkwise prefill + recurrent-decode GLA serving support and a converted
  `base_8k_c1_gla8` lab checkpoint; it is still an experimental route, not a release.

## 2. Training stack (`retnet_hf/`)

### 2.1 Where training runs — AutoDL is the training platform

The model is trained on **rented AutoDL GPU instances**, never on the local workstation. The canonical
pipeline is:

```
CPU/local data build  →  stage packs + code + base model to the instance
        →  run_task.py --config tasks/<run>.json   (2× RTX PRO 6000, DDP, bf16, chunkwise)
        →  gate evaluation + export on the instance  →  pull checkpoints + small log set  →  stop instance
        →  local RTX 3070 serves the chat model (serve/, 127.0.0.1:8077 + cloudflared tunnel)
```

- **Training hardware:** 2 × RTX PRO 6000 96 GB at ¥16.72/h (2026-11-12 price) (the repair and long-context runs);
  1 × RTX 3090 24 GB at ¥1.48/h for probes; a no-GPU instance at ¥0.10/h for uploads/transfers (its
  quota is 0.5 CPU core — never tokenise or train there).
- **Local machine (RTX 3070 8 GB):** development, tests, evaluation of small things, and inference/
  serving. It is not where the 0.5B model is trained.
- **Stage-by-stage:** data builders (`scripts/`, CPU-only) → `run_task.py` + `tasks/` (launcher/configs)
  → `retnet_hf/` (trainer/model/plan) → gate evaluators (`scripts/repair/`, `scripts/longctx/`).
- Old attempts (local training era, Kaggle TPU runs, 2026-08 generations, `research/`, `legacy/`, old
  root `train.py`/`play.py`, `hf_cache/`, the audited 2026-10-24 snapshots) are archived history and are
  not part of this pipeline — see [`DIRECTORY_MAP.md`](DIRECTORY_MAP.md) §4.

The launcher/stack itself:

```
run_task.py --config tasks/<run>.json
  └─ reads the run config (model_dir, output_dir, plan, nproc, batch, precision, compile, …)
  └─ retnet_hf/train.py  (one process per GPU under DDP)
        ├─ retnet_hf/modeling_retnet.py   model + fused-CE interlock + GLA routing
        ├─ retnet_hf/plan.py              stage plan: data_dir, steps, LR, save/eval cadence
        ├─ retnet_hf/data.py              PackedChatDataset / flat-shard stages
        └─ callbacks: preflight (surgery manifest), SlabAudit (liveness), GammaGuard,
           control flags (continue/stop/save), optional freeze hooks, LR group setup
```

- **Plan runner.** `tasks/plan_*.json` describes stages: `{name, data_dir, mode: flat|packed, steps,
  min_shards}` plus seq_len, LR schedule, save/eval cadence and val dir. `retnet_hf/plan.py` can reload
  the plan at stage boundaries (stage budgets, LR curve, max steps) without restarting the process; this
  is how v21 moved from one corpus to another mid-run and how the repair R1/R2 stages are chained.
- **Run configs** (`tasks/repair_v21_r1.json`, …) fix DDP/bf16/chunkwise/`fast_chunkwise`,
  `adamw_bnb_8bit`, `save_total_limit`, compile mode and the plan to follow.
- **Guard rails added by the 2026-10 repair round:** surgery-manifest preflight, DDP-safe `SlabAudit`
  (gradient hooks, 1,920 slabs, hard-exit on dead slabs after step ≥5), `GammaGuard` (fp32 reload/pin),
  absolute-LR parameter groups, freeze fallback (`scripts/repair/plan_freeze.py`), and the
  **fused-CE interlock** (both `RETNET_FUSED_CE=1` and `RETNET_ALLOW_FUSED_CE=1` required; default is
  chunked weighted CE).
- **Control flags** (`retnet_hf/control.py`) let an operator stop at a step boundary or force a save via
  files under `logs/`, avoiding a kill that would trigger `run_task.py`'s auto-restart.

## 3. Data formats

Two on-disk layouts, both tokenised with the 20k BPE, both `int16`:

**Flat shards** (`data_cache/pretrain_v2/*.npy`, `repair_main`, `repair_anneal`, `longctx/tokens`, …) —
a one-dimensional token stream split into ~100 M-token files (`shard_00000.npy`, …). Training slices
rows of `seq_len + 1` from the stream; `_FlatStage` mmaps shards and excludes `*_val.npy`. Document
boundaries were lost in the raw tokenisation of most corpora; EOS rate is audited (0.03–0.15 %).

**Packed rows** (`data_cache/chat_pack_v13`, `longctx/mixA1|mixA2|chat16k`, `needle/*`, `val_pack`) —
`train.ids.npy` shape `(rows, seq_len+1)` int16 plus `train.wcode.npy` shape `(rows, seq_len+1)` uint8,
`val` splits the same. Row layout: `[x_0 … x_seq]`; `input_ids = row[:-1]`, `labels = row[1:]`.
Per-token weight codes:

| wcode | meaning | loss |
| --- | --- | --- |
| 0 | padding | no loss |
| 1 | assistant reply / target text | weighted 1.0 |
| 2 | prompt, persona, context | down-weighted (`prompt_loss_weight` 0.1) |
| 3 | plain replay text | weighted 1.0 |

Long-context packs add `row_doc.npy` (document id per row) so the evaluator can measure within-document
by-position loss; needle packs follow the exact evaluator template (context + one needle + query +
5-digit answer, wcode 2/1/2/1). Full inventory: [`DATA.md`](DATA.md).

## 4. Serving path (`serve/`)

`serve/retnet_play_server.py` is a FastAPI app that streams tokens over SSE:

- **Prompt encoding is shared, not reimplemented.** The server imports `encode_prompt_ids` from
  `play_v2.py` (the same encoder training uses through `retnet/chat.py`), so token boundaries cannot
  drift between training and inference.
- **Multiturn context is passed as token ids, not text** — decode→encode is not identity in this
  vocabulary (`<`, `>`, `/` are special tokens).
- **Accounts and history (serve v3):** `serve/play_store.py` owns a SQLite store (PBKDF2 users, hashed
  cookie sessions, conversations, messages with `reply_ids` + per-turn `meta`); logged-in chats send a
  `conversation_id`, the server rebuilds the multi-turn prompt from the DB and the worker thread saves the
  exchange. Anonymous visitors keep the stateless client-history path. `serve/play_titles.py` queues a
  ≤24-token title generation on the same worker after the first exchange, using the same loaded weights.
- **Single worker thread + FIFO queue** (one generation at a time); decoding uses the recurrent path,
  so per-token cost does not grow with context. On the local RTX 3070 it serves bf16 at ~25–34 tok/s.
- **Model:** `checkpoints/posttrain/chat_main_v211_replay`, context 2048, bf16, one worker, `--root_path /play`.
- Public access is a cloudflared tunnel to `127.0.0.1:8077` (the backend never listens on a public
  interface). Deployment details, accounts API, export/import format and UI features:
  [`DEPLOY.md`](DEPLOY.md) §5–6.

## 5. Package boundary rules

- `retnet/` owns format/model math and is imported by both serving and scripts; `retnet_hf/` is the only
  training stack. Do not duplicate a module across the two.
- `scripts/` conventions: flat active scripts + only `repair/` and `longctx/` sub-pipelines. No new
  nesting without a plan-round decision; stale scripts go to `archive/20261028_reorg/scripts_legacy/`.
- `bench/` stays flat; `tasks/` stays flat JSON; `tests/` stays flat pytest modules.
