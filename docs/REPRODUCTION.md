# REPRODUCTION — how the current numbers were produced, and how to re-run them

Everything here was executed on the 2026-10-27/28 mainline. Exact versions of the code and data are
pinned by [`../VERSIONS.md`](../VERSIONS.md) and [`DATA.md`](DATA.md); commands are the same as
[`../RUNBOOK.md`](../RUNBOOK.md), with the measured settings and expected outputs added.

## 1. Environment

| Item | Local (this machine) | Training instance (2026-10-27/28) |
| --- | --- | --- |
| Python | `C:\Tools\Miniconda3\envs\AI\python.exe` (3.12) | `/root/miniconda3/bin/python` 3.12.3 (`export PATH=/root/miniconda3/bin:$PATH`) |
| GPU | RTX 3070 8 GB (serving/tests) | 2 × RTX PRO 6000 Blackwell 96 GB, driver 580.82.09, 208 vCPU, 1,007 GB RAM |
| torch / transformers | torch 2.10-ish local | torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2, accelerate 1.15.0, safetensors 0.8.0 |
| Storage | E: drive only for big files | 100 GB data disk (92 GB free), system disk 30 GB |
| Required env | — | `RETNET_FAST_CHUNKWISE=1`, `TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache`; **never** `RETNET_FUSED_CE` |

`RETNET_FAST_CHUNKWISE` must be set for training; tests must run **without** it (the legacy
`test_growth_trainable` path hits the torch-2.8 inference-tensor limitation). `RETNET_FUSED_CE` must be
absent — the fused-CE backward is wrong in this environment (see [`TRAINING.md`](TRAINING.md) §6).

## 2. Data prerequisites

Canonical packs ([`DATA.md`](DATA.md) has shapes/tokens):

- `data_cache/pretrain_v2` — 56 warm-up/main train shards (2,811,343,623 tokens) + 6 val shards.
- `data_cache/chat_pack_v13` — 269,561 × 2,049 train rows + 833 × 2,049 val rows, 552,330,489 tokens.
- `data_cache/repair_main` / `repair_anneal` — hardlink farms of `pretrain_v2` (rebuilt with
  `scripts/repair/plan_build_data.py --mode mixes`; do not upload, rebuild on the instance).
- `data_cache/val_pack` — 2,175 × 2,049 rows = the 4,454,400-token criterion (`--mode valpack`).
- `data_cache/longctx` — `tokens/` (three long-document token streams), `longdocs_l1/` (13,053 packed
  rows @ 16,385, 166,416,471 real tokens), `val_docs/` (540 holdout docs). The A1/A2/A3 training mixes
  (`mixA1`, `mixA2`, `chat16k`) and the 100-row `val_16k_flat` monitor pack are **rebuilt** with
  `python scripts/longctx/build_longctx_data.py mixes --seq-len 16384` (they were instance-side during
  the run; only the durable packs were pulled back).
- `data_cache/needle` — `train_16k` (2,000 rows), `train_8k` (800 rows), `val_16k` (200 rows), all at
  their seq_len + 1 width; rebuilt with `scripts/longctx/build_needle_data.py`.
- Tokenizer: `data_cache/chat_pack_v13/bpe_tokenizer.json` (20k BPE; used by every pack and by serving).

Data audit before any paid run: `plan_build_data.py --mode audit` must print `ALL PASS`
(EOS id-2 rate 0.03–0.15 %, `val_pack` shapes exact). The measured rates were 0.11211 % (main) /
0.11851 % (anneal) on the 1,000-row sample.

## 3. Re-running the repair round (v21.1)

```powershell
# 0) free local preparation
python scripts/repair/plan_build_data.py --mode mixes
python scripts/repair/plan_build_data.py --mode valpack
python scripts/repair/plan_build_data.py --mode audit
python -m pytest tests -q                              # mainline suite must be green

# 1) surgery + verification (on the instance, or locally on CPU for the identity gate)
python scripts/repair/plan_surgery.py --src checkpoints/retnet_500m_v21_export `
    --dst checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234
python scripts/repair/plan_verify.py identity          # expect max|Δlogits| = 0.0 (CPU fp32)
python scripts/repair/plan_verify.py audit --seq 128 --steps 5   # 0 dead slabs at steps 2/5
python scripts/repair/plan_surgery.py --gamma-only --gamma-top top4:0.98   # revived_g1 (step-0 cost +0.0194)

# 2) mandatory P0.5 A/B (2 × 2,000 steps, full criterion)
python run_task.py --config tasks/repair_p05_rev.json
python run_task.py --config tasks/repair_p05_ctl.json   # needs RETNET_ALLOW_DEAD_SHELL=1
# GO if gap = Δ_rev − Δ_ctl ≤ +0.02; measured −0.0351 → revive-first

# 3) R1 (54k) then R2 (27k), fresh from their own start dirs (not --resume across runs)
python run_task.py --config tasks/repair_v21_r1.json    # gates G1@14k, G2@54k
python run_task.py --config tasks/repair_v21_r2.json    # gate G3@C-end (22k), G4 after chat (5k)
```

Expected gates (measured): P0.5 rev 3.5221→2.9943 vs ctl 3.5027→3.0100; G1 **2.7270**; G2 **2.5209**;
G3 **2.4885**; G4 chat-val **2.2573** (post-chat held-out 2.5898). Throughput 1.56–1.70 it/s at
65,536 tokens/step on 2× PRO 6000. Export = strip `_orig_mod.` prefixes → 365 keys, 0 prefixed, finite
loss on real val tokens. Full command detail: `docs/archive/plans-2026-10/repair_v21/EXECUTION_CHECKLIST.md`.

## 4. Re-running the long-context round (v21.2)

```powershell
# data (CPU): token streams -> L1 rows + holdout docs -> A1/A2/A3 mixes
python scripts/longctx/build_longctx_data.py docs  --seq-len 16384
python scripts/longctx/build_longctx_data.py mixes --seq-len 16384

# gamma calibration: C1 candidate (top-1 head/layer -> max(gamma, 0.99995))
python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout `
    --dst checkpoints/longctx/base_g16k --candidate C1
# step-0 cost gate: measure 2k criterion on the dev slice; C1 cost was +0.0243 (gate <= +0.10)

# training: 13,000 steps @ 16,384 (A1 7,000 -> A2 4,500 -> A3 1,500), DDP 2, batch 2/GPU
python run_task.py --config tasks/longctx_run.json

# gates: 2k criterion, within-doc by-position, needle, gamma-revert control (eval slice)
python scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k --tag g4 --all
python scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k --tag revert `
    --gamma-revert-to checkpoints/retnet_500m_repair_heldout --gamma-manifest <C1 manifest> --bypos
```

Expected: 1.55–1.67 it/s, 75.9–83.1 GiB/GPU; 2k **2.5524**; 16k long-tail **2.5942**; needle@16k
**0.0978**; γ-revert long-tail 2.6036; 32k zero-shot long-tail 3.0214. Known deviation: G2/G3
intermediate gates could not be recomputed because `save_total_limit=4` pruned `checkpoint-7000/10800`;
the in-run monitor was flat and the final table stands.

## 5. Reproducing the evaluation numbers only (no training)

```powershell
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_repair_heldout --tag heldout --by-position --ctx-ablation
python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_v21_export --tag base
python scripts/longctx/chat_val.py --model checkpoints/retnet_500m_repair_chat --tag chat
python scripts/longctx/longctx_eval.py --model checkpoints/longctx_16k --tag g4 --all
python scripts/longctx/needle_probe.py --model checkpoints/needle_run --tag probe
```

Expected: criterion **2.4885** (v21.1) and **3.5027** (v21.0); chat-val **2.2573**; longctx table as in
[`RESULTS.md`](RESULTS.md) §2. The evaluator defaults to the 5 criterion shards (skypile excluded);
`--all-files` reproduces the diagnostic all-6 number (≈3.5773 for v21.0) and must not be quoted as the
criterion.

## 6. Known deviations and caveats

1. **Fused CE:** the default is chunked weighted CE; the fused path is disabled by interlock. Any
   reproduction that exports `RETNET_FUSED_CE` will diverge — this was the root cause of the early
   failures and is not a data problem.
2. **Eval slice vs dev slice:** long-context final gates use the `--eval-slice` holdout docs (never
   trained on); the in-run monitor used `val_16k_flat` (100 rows). Numbers from the two are close
   (monitor 2.354/2.353 vs final long-tail table) but are not interchangeable.
3. **γ precision:** all gate evaluations pin γ in fp32; bf16 γ changes the numbers.
4. **Non-determinism:** bf16 + DDP + `torch.compile` means bit-exact reproduction is not expected; the
   criterion repeats within ±0.02 across re-measures (measured 3.5027 vs published 3.5023).
5. **Checkpoint pruning:** `save_total_limit=3–4`; plan offline gates before a run or copy the needed
   checkpoints out.
6. **Instance availability:** the training host (`autodl2`) is stopped and its hostname changes on
   re-rent; data packs must be re-staged on a fresh instance (upload `pretrain_v2`, `chat_pack_v13`,
   `v21_export`; rebuild the hardlink mixes there).
7. **Retrieval pilot:** 1,500 steps is not a reproduction of retrieval success — it is a documented
   negative (needle 0.1402 vs null 0.1343, `item_acc` 0).

## 7. Cost of a reproduction (measured prices)

| Phase | Wall clock | Cost |
| --- | --- | --- |
| Repair R1 + R2 (81,000 steps @ 65,536 tok/step, 2× PRO 6000) | ≈ 5 h train + P0/P0.5/gates | ≈ ¥70 |
| Long-context Tier 0 (13,000 steps @ 16k) | ≈ 2.8 h train + data/eval/export | ≈ ¥59 |
| Retrieval pilot (1,500 steps @ 16k) | ≈ 22 min train + eval | single-digit ¥ |
| Eval-only reproduction (all gates) | a few hours on one GPU | ≈ ¥10–14 |

Prices: 2× RTX PRO 6000 ¥13.97/h; 1× RTX PRO 6000 ¥6.98/h; RTX 3090 ¥1.48/h; local 3070 free.
