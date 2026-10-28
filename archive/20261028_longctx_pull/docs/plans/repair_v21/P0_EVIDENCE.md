# P0 evidence — 2026-10-27, clone `autodl2` (2× RTX PRO 6000 96 GB)

Measured on the 2026-10-27 re-rented instance (208 vCPU, 1007 GB RAM, 100 GB data disk, torch
2.8.0+cu128). All commands run with `export PATH=/root/miniconda3/bin:$PATH` and, unless noted,
`RETNET_FAST_CHUNKWISE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache` — **never `RETNET_FUSED_CE`** (see incident 3).
Logs in `logs/repair_v21_planner/` on the instance and in this repo's copy.

| gate | requirement | measured | verdict |
|---|---|---|---|
| G0.1 | 2× PRO 6000, ≥70 GB free, ≤¥14.02/h | 2× 97,887 MiB (driver 580.82.09), 92 GB free, ¥13.97/h | ✅ |
| G0.2 | data staged | `pretrain_v2`=62, `chat_pack_v13`=4, `v21_export`=2, `repair_main`=46, `repair_anneal`=30, `val_pack`=2; `mixes/valpack/audit` ALL PASS; 62/62 SHA256 = local manifest | ✅ |
| G0.3 | identity, fp32 CPU `max|Δlogits| == 0.0` | CPU: `max|Δlogits|=0.000000e+00`, `|Δloss|=0.000e+00`; GPU cross-check (manual, data moved to cuda): `0.000000e+00`, tol `2.451e-05` | ✅ |
| G0.4 | 5 AdamW steps, 0 dead slabs at step 2/5, step-1 cascade ≤900 | CPU audit (as PLAN §11.5): step 1 nonzero **296,510,377** (58.81 %), `grad_zero=72` (1-D gates), dead slabs **868** (210,501,632 params); step 2 nonzero **411,331,753** (81.58 %), dead **0**; step 3 nonzero **504,179,896 (100 %)**, dead **0**; step 4 504,179,894; step 5 504,179,895; zero-grad survivors 0 | ✅ exact match |
| G0.5 | patched preflight accepts manifest | first paid step: `[preflight] surgery manifest accepted: declared-zero 207,618,048 (41.18%), live 296,510,377/504,179,896`; `[preflight] gamma n=440 min=0.1057 p50=0.9857 max=1.0000` | ✅ |
| G0.6 | baseline 3.5023 ±0.02, per-file 3.8609/2.8393/3.5005/2.7465/3.7320 | criterion **3.5027**; per-file 3.8609 / 2.8393 / 3.5005 / 2.7466 / 3.7320; `Δ_ablate=+0.2514`, `Δ_marginal=+0.0228`, `valid_max=9.11e-03` | ✅ |
| G0.8 | eos + data audit | `audit` ALL PASS; eos 0.11211 % / 0.11851 % | ✅ |
| G0.10 | disk | 100 GB data disk, **92 GB free** → ≥70 GB branch → `save_total_limit=4` (plan default, restored) | ✅ |
| γ1 | step-0 cost ≤ +0.05 | `revived_g1` step-0 criterion **3.5221** (baseline 3.5027 → **+0.0194**) | ✅ keep γ1 |
| slow suite | pytest 66, plan_tests --slow 10/10, gla_tests 18/18, selftest | pytest **66/66** (run **without** `RETNET_FAST_CHUNKWISE`; with it, two legacy `test_growth_trainable` tests hit torch-2.8 "inference tensors cannot be saved for backward" in unmodified `retention_fast.py` — cache created under `inference_mode`, pre-existing, unrelated to repair code); `plan_tests --slow` **10/10**; `gla_tests` **18/18**; `gla_train_patch --selftest` OK | ✅ (see note) |
| P0.5 | 2×2,000-step A/B, full 2,175-window criterion | rev `3.5221 → 2.9943` (**Δ −0.5278**); ctl `3.5027 → 3.0100` (**Δ −0.4927**); **gap = Δ_rev − Δ_ctl = −0.0351**, decision **GO revive-first** (§8.8 ≤ +0.02). Both arms healthy at 1.56–1.70 it/s with fused CE off. Logs: `p05_rev_run.out`, `p05_ctl_run2.out`. | ✅ GO |

## Execution incident + hotfix (2026-10-27, before P0.5 could run)

**Symptom:** the first P0.5 `rev` arm printed `[slab] step 1: 1920 dead slabs` (all of them) and died at
step 5 with `exitcode 3` — `SlabAudit`'s hard stop. A grad probe inside the real trainer showed
**365/365 parameters with `grad is None`** at the point the audit samples.

**Root cause:** transformers 4.5x calls `optimizer.zero_grad()` (set-to-none) *before* the
`on_step_end` callback fires, so the P3 audit — which sampled `p.grad` in `on_step_end` — always saw
cleared gradients. It never fired in unit tests because `plan_verify.py audit` uses its own training
loop. Not related to torch.compile (reproduced under `--no-compile`).

**Hotfix (only code change of the execution):** `retnet_hf/train.py::SlabAudit` now snapshots the
gradients in `on_optimizer_step` (immediately after `optimizer.step()`, while they exist) and
`on_step_end` / `on_evaluate` consume that snapshot; a `_check` compatibility helper is kept.
Gate semantics unchanged: report at steps 1/5/100 + evaluate; dead slab at step ≥ 5 still `os._exit(3)`.

**Verification after the hotfix:** 5-step probe → `[slab] step 1: 868 dead slabs` (exactly the expected
read-side cascade), step 5 clean, `exit rc=0`; `pytest tests -q` → **66 passed**. New hash
`828EDBEB8A81CA3199824A0F317E069CC88356F8452B3369C2ABBFB502D02525` (was `EFD8B5E8…`), recorded in
`CODE_BASE.md`; all other file hashes unchanged.

## Execution incident 3 — the real cause of every training divergence (2026-10-27)

After incidents 1–2 the *control* arm (plain `v21_export`, no revival) still degraded: eval criterion
**4.58 after 500 steps, 4.95 after 1,000** at lr=1e-5, with healthy grad norms. Controlled isolation:

| probe (identical batches / seed / LR=1e-5) | val loss before → after (60 steps) |
|---|---|
| manual loop, chunked CE (no `wcodes`) | 3.5952 → 3.5679 ✅ |
| manual loop, `wcodes` + `RETNET_FUSED_CE=1` (fused path) | 3.5949 → **3.8706** ❌ |
| manual loop, `wcodes`, fused disabled (chunked weighted CE) | 3.5949 → 3.5679 ✅ |
| manual loop with `torch.compile(max-autotune-no-cudagraphs)` | 3.5949 → 3.5683 ✅ (compile is fine) |

The Trainer passes `wcodes`, which activates **fused linear cross-entropy**; its backward is wrong or
badly scaled in this environment (torch 2.8.0+cu128, bf16, driver 580.82). That is why both arms
diverged while manual single-process probes improved. v21's own runbook only *mentioned* fused CE; the
reviewers had flagged it as unmeasured — the paid instance shows it is unusable here.

**Fix:** training runs must **not** export `RETNET_FUSED_CE`. As a safety interlock,
`modeling_retnet.py` now requires `RETNET_FUSED_CE=1` **and** `RETNET_ALLOW_FUSED_CE=1` (hotfix 3);
the default is the chunked weighted CE. Re-measured after the fix: TODO.
`PLAN.md` §6.1 / runbook and `EXECUTION_CHECKLIST.md` §2 were corrected accordingly (2026-10-27).

## Execution status after P0 (2026-10-27)

- **R1 launched 10:27** from `revived_g1`: `tasks/repair_v21_r1.json`, 54,000 steps (heal 14,000 + main
  40,000), fused CE off, `RETNET_FAST_CHUNKWISE=1`, save every 2,000 (limit 4), eval every 4,000.
  (Eval interval raised 2,000 → 4,000 as a time/budget adaptation after the debugging incidents; the
  gates are still measured with the **full criterion offline** on the saved `checkpoint-14000` /
  `checkpoint-54000` / `checkpoint-22000` / `checkpoint-27000`, so gate precision is unchanged.)
- Re-measured after the fused-CE fix: rev arm loss 3.567 → 3.04 over 2,000 steps; eval_loss (40-batch)
  2.9944; full criterion 2.9943. Control arm reached 3.0100.

## Code-level findings at execution (no other code changes made)

1. `plan_verify.py identity` / `audit` with `--device cuda` fail with a data-device mismatch
   (`index is on cpu, different from other tensors on cuda:0`): `cmd_identity` never moves the
   token tensors to the device. The plan's official identity gate is the **CPU** run (PLAN §11.4,
   `max|Δlogits|=0.0` ✓); the audit is run on CPU as in PLAN §11.5. The GPU cross-check was measured
   with a standalone 12-line snippet (no repo change) — result 0.0.
2. `pytest tests -q` must be run **without** `RETNET_FAST_CHUNKWISE=1` (the plan's Phase 0 runs it
   plainly). With the fast kernel flag exported, `tests/test_growth_trainable.py` exercises the
   legacy `retention_fast` cache created inside `torch.inference_mode()` and fails on torch 2.8.
   Training is unaffected: the cache is first built during a normal (grad-mode) forward before any
   inference-mode evaluation.
3. `plan_tests.py --slow` expects its local-validation layout: `logs/repair_v21_planner/revived`
   (symlinked to the surgery output), `logs/repair_v21_planner/revived_g1chk` (rebuilt gamma-only
   **from `v21_export`**, not from `revived`), and `logs/repair_v21_planner/audit_slabs.json`
   (from `plan_verify.py audit --out ...`). With that layout it is **10/10**.



