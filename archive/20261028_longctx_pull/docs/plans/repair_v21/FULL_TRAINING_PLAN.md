# Full training plan — `v21_export` repair + GLA-S

**For the executing agent.** This is the end-to-end entry point. The detailed tensor-level surgery,
data recipes, patch code and per-gate tables are in the two approved plans; this file orders them,
fixes the budget and the stop rules, and says what must not be done.

| item | value |
|---|---|
| Source model | `checkpoints/retnet_500m_v21_export` (166 M live inside a 504 M shell) |
| Hardware | 2× RTX PRO 6000 (96 GB each), ¥13.97/h, measured 110,755.84 tok/s |
| Repair budget | **¥236.14 committed + ¥13.86 contingency = ¥250.00**; repair S5 ¥240 / 17.0 h |
| GLA-S budget | from the contingency; combined S5 **¥248.0 / 18.0 h**; default 100 M cap |
| Total training | repair **85,000 steps = 5.5706 B tokens**; GLA-S 50 M (default) or 100 M |
| Expected repair | held-out **2.79 [2.60, 3.02]**, P(≤2.85)≈0.55, minimal ≤3.10 |
| Expected GLA-S | Δ_marginal delta ≥+0.02, **P(success)≈0.30**, partial goal; revert on failure |
| Authorisation | **Do not rent/start the paid instance until the user explicitly authorises execution.** |

## 0. Read-first map

0. `docs/plans/repair_v21/CODE_BASE.md` — **which code to execute**: the clean working tree at
   commit `f378a1d` plus `scripts/repair/`, never the audited snapshot; pre-flight hashes/tests.
1. `docs/plans/repair_v21/PLAN.md` — the approved repair plan. Read §3 (surgery), §5 (data), §6
   (stages), §7 (budget), §8 (gates), §12 (runbook), Appendix A (patches).
2. `docs/plans/repair_v21/GLA_PLAN.md` — the approved GLA-S add-on. Read §1 (variant), §4 (post-D
   ladder), §5 (cost), §6 (gates), §7/§8 (runbook, patches).
3. `docs/plans/repair_v21/FINAL_DECISION.md` and `GLA_FINAL_DECISION.md` — the Lead's decisions and
   residual risks. `CONSENSUS.md` / `GLA_CONSENSUS.md` — the reviewer signatures.
4. `docs/plans/repair_v21/evidence/LEAD_MEASUREMENTS.md` — the measured baselines (3.5023, identity
   0.0, Δ_ablate +0.20…0.26, Δ_marginal ≈0.00).
5. `docs/plans/repair_v21/GLA_G8_EXTENSION.md` — **suggestion only, not approved, not funded.** Do
   not act on it unless the user asks; the default GLA is GLA-S.

## 0.1 Code base — which tree to execute

**Execute the clean working tree at `E:\Workspaces\RetNet`, commit
`f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`, plus the delivered `scripts/repair/`. Do not execute from
`20261024_Submit_pre-audit/`.**

- The audited snapshot `20261024_Submit_pre-audit/` is **immutable** and differs from the working
  tree (hashes in `CODE_BASE.md`); it has no `scripts/repair/` and its `verify.py` is not the
  execution gate. `20261024_verification/` is likewise read-only.
- The working tree **already contains the applied, tested code**: P0/P2/P3/P8, the
  `retnet_hf/gla_*.py` modules, the 15 `tasks/*.json`, and `tests/test_plan_integration.py`.
  **There is no Step 0p at execution.** The earlier agent-uncommitted patches were reverted and then
  re-applied in the final form pinned in `CODE_BASE.md`.
- Pre-flight: `git rev-parse HEAD` = f378a1d; `git status --short -- retnet_hf scripts tests tasks`
  shows `M retnet_hf/{train,plan,modeling_retnet}.py`, `?? retnet_hf/gla_*.py`,
  `?? scripts/repair/`, `?? tasks/*.json`, `?? tests/test_plan_integration.py`;
  `pytest tests -q` = **66 passed**; `plan_tests.py -q` = 8/8; `--slow` = **10/10**;
  `gla_tests.py` = **18/18**; `gla_train_patch.py --selftest` OK. No code changes at execution.
- Full paths/hashes and the snapshot distinction: `CODE_BASE.md`.

## 1. What the whole run must deliver

1. **All 504,179,896 parameters used.** Function-preserving revival at step 0
   (`max|Δlogits|=0`), non-zero by step 3, all 1,920 slabs gradient-covered from step 2 (the delivered
   `plan_verify.py` audit set); the L18/19
   768:1024 block self-opens after step 0 and is monitored.
2. **Held-out improvement** on the 5-file criterion (4,454,400 tokens, seq 2048, chunk 128, fast
   chunkwise): 3.5023 → target ≤2.85 (T1), acceptable ≤3.10 (T2). The 2.8471 v21 pre-forgetting
   anchor is the reason this is plausible; it is not a promise.
3. **2k context: partially addressed.** Baseline effective context is ≈256 tokens (Δ_ablate +0.25,
   Δ_marginal ≈0.00); the plan targets a measured `Δ_marginal` delta ≥+0.02 (GLA) and reports
   "partial", never "restored".
4. **Multi-domain text**: natural mix 54.06 % Chinese / 45.94 % EN+math; Chinese-heavy anneal;
   0.328 B chat SFT; per-domain table reported.
5. **Optional GLA-S**: post-D, heldout-only, 50 M first rung; adopt only if the delta gate passes.
   Full per-channel G=8 is **not** part of this run (suggestion-only).
6. **Clean exports**: held-out (C-end), chat (R2 final), optional GLA heldout-only; 365 keys,
   no `_orig_mod.`, `from_pretrained` loads; GLA export 425 keys.

## 2. The sequence at a glance

| phase | what | cost (stage training only) | gate |
|---|---|---:|---|
| 0 | local: tests, code/hash check, readiness | ¥0 | pytest 66 + plan_tests 10/10 + gla_tests 18/18 |
| 1 | CPU instance: data staging, mixes, val_pack, audit | ≈¥0.5 | G0.2/G0.8 |
| 2 | GPU P0: baseline, surgery, identity, slab audit, preflight, throughput | ≈¥5.6 | G0.1–G0.8, G0.10 |
| 2b | P0.5 A/B: 2×2,000 steps, sequential, full criterion | ≈¥10.1 | G0.9 |
| 3 | R1: A heal 14,000 + B main 40,000 | ≈¥136.4 | G1 (14 k), G2 (54 k) |
| 4 | R2: C anneal 22,000 + D chat 5,000 (one run) | ≈¥68.2 | G3 (76 k), G4 (81 k) |
| 5 | exports: held-out = C-end; chat = R2 final | ≈¥3 | `verify_export` 365 keys |
| 6 | GLA-S: convert C-end, R1 50 M → probe → R2 100 M → (R3 conditional) | ¥5.9 / ¥9.5 / ¥12.3 | GC0–GC5 |
| 7 | GLA export or revert; final report; shutdown | ≈¥1 | 425 keys / revert |

Stage training sums to ¥214.69 (P0.5 10.1 + A 35.4 + B 101.0 + C 55.6 + D 12.6); the non-training
lines (P0, probes, restarts, staging) add ¥21.45 → **¥236.14 committed**. See `PLAN.md` §7 for the
authoritative line-by-line table.

Repair training is 85,000 steps = 5.5706 B tokens (P0.5 2×2,000 + A 14,000 + B 40,000 + C 22,000 +
D 5,000). Run 1 = A+B (54,000); run 2 = C+D (27,000); P0.5 is two sequential 2,000-step arms.

## 3. Budget and stop rules (hard)

- Repair: training ¥214.69 + non-training ¥21.45 = **¥236.14 committed**; contingency **¥13.86**;
  repair S5 **¥240 / 17.0 h**; hard cap ¥250.
- GLA-S: paid from the contingency only; **combined S5 ¥248.0 / 18.0 h**;
  `gla_draw_cap = 248.0 − repair_spend_at_C_end`. At full repair (¥236.14) the cap is **¥11.86**:
  default R1–R2 (50/100 M); R3 (150 M) only if repair spend ≤¥234.7 **and** the R2 trend is positive.
- **No repair-token cut** to fund GLA. **No third arm.** If the repair overruns, GLA shrinks per the
  cap; if the GLA pilot fails, revert and keep the non-GLA headline.
- Stop immediately on: P0 failure, G1 >3.35, G2 >3.10, G3 >3.10, any NaN/divergence, preflight
  refusal, spend ≥¥240 (repair) or ≥¥248 (combined), throughput <1.45 it/s.

## 4. Phase 0 — local preparation (free)

1. **Code base check** (see `CODE_BASE.md`): `git rev-parse HEAD` must be
   `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`; the working tree must show the applied state
   (`M retnet_hf/{train,plan,modeling_retnet}.py`, `?? retnet_hf/gla_*.py`, `?? scripts/repair/`,
   `?? tasks/*.json`, `?? tests/test_plan_integration.py`). **No Step 0p, no code patching** — the
   tests below verify the applied code. **Do not execute from `20261024_Submit_pre-audit/`**
   (immutable audit reference, different hashes, no `scripts/repair/`).
2. `python -m pytest tests -q` → **66 passed**.
3. `python scripts/repair/plan_tests.py -q` → 8 passed; `--slow` → **10/10** (real-model identity
   + slab coverage).
4. `python scripts/repair/gla_tests.py` → **18/18**; `python scripts/repair/gla_train_patch.py
   --selftest` → OK.
5. Copy the approved tree to the instance: `retnet_hf/` (already patched), `scripts/repair/`,
   `tasks/`, `tests/`, `PLAN.md`, `GLA_PLAN.md`, `CODE_BASE.md`, `docs/plans/repair_v21/`.
6. Verify the applied code (no re-apply): `retnet_hf/train.py` imports json/os/dist; `SlabAudit`
   binds the model; `_preflight` accepts a manifest; `plan.py::_set_lr` honors `lr_abs`;
   `from retnet_hf.gla_kernel import HeadGate` works; re-run the suites (`--slow` 10/10,
   `gla_tests` 18/18).
7. Verify the 15 task/plan JSONs exist and parse (`run_task.load_config`, `plan.parse_plan`); record
   the code hashes from `CODE_BASE.md` before starting P0.

## 5. Phase 1 — data staging on the CPU instance (≈¥0.5)

1. Start the instance **without GPU** (¥0.1/h); verify the retained data: 62 `pretrain_v2` shards,
   `chat_pack_v13`, `checkpoints/retnet_500m_v21_export`.
2. Build `data_cache/repair_main` (46 shards, 2,307,246,540 tok), `repair_anneal` (30 shards,
   1,499,835,100 tok) by hardlink; build `val_pack` (2,175×2,049 = 4,454,400 tok); run the **eos id-2**
   audit (pass band 0.03–0.15 %; the v21 reference is 0.071 %, the measured local rate is 0.10–0.12 %).
3. Gate G0.2/G0.8; switch to GPU billing.

*Already pre-executed locally on 2026-10-25 with the same pinned script: `repair_main` 46 /
`repair_anneal` 30 / `val_pack` 2,175×2,049 / audit **ALL PASS** — measured evidence in
`EXECUTION_CHECKLIST.md` §1a and `logs/repair_v21_planner/build_data_*.log`. The instance re-runs the
three commands in seconds because hardlink farms do not transfer. On the 2026-10-26 clone the
non-interactive shell has no conda on PATH — prefix `export PATH=/root/miniconda3/bin:$PATH` (or use
`/root/miniconda3/bin/python`) for every command; the disk is 62 GB → `save_total_limit=2` per G0.10
(`EXECUTION_CHECKLIST.md` §1b). **无卡模式 gives 0.5 CPU** (`cpu.max = 50000 100000`): stage data there,
but run surgery / identity / slab audit / the test suites in the GPU-mode P0 block.*

## 6. Phase 2 — P0 (≈40 min, ¥5.59)

1. G0.1: 2× PRO 6000, ≥70 GB free (or the 50 GB adapter: `save_total_limit=2`, prune), price
   ≤¥14.02/h.
2. P0 baseline: `plan_eval.py --model checkpoints/retnet_500m_v21_export --tag p0_base --seq-len 2048
   --chunk-size 128 --batch 4 --by-position --ctx-ablation` → **3.5023 ±0.02**, per-file
   3.8609/2.8393/3.5005/2.7465/3.7320; record `Δ_ablate0`, `Δ_marginal0`, `B_last`.
3. Surgery: `plan_surgery.py --src checkpoints/retnet_500m_v21_export --dst
   checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234`; identity
   (CPU fp32, `max|Δlogits|=0`); per-slab audit at steps 2/5 (0 dead slabs); manifest preflight;
   `revived_g1` (γ-only top4:0.98, measured +0.02); step-0 eval of `revived_g1` (≈3.5223).
4. G0.5: patched preflight accepts the manifest; G0.7: 100-step throughput ≥1.60 it/s.
5. **P0.5 A/B** (2×2,000 steps, strictly sequential, full 2,175-window criterion): revived vs
   `v21_export` (control needs `RETNET_ALLOW_DEAD_SHELL=1` + its dead-shell manifest), compare each
   arm's change from its own step-0. `gap ≤+0.02` → GO revive-first; `+0.02…+0.05` → GO + apply
   `plan_freeze.py` (write-side-only warm-up: hold the read-side columns and the full L18/19 768:1024
   gate set at 0 for the first 0.1 B of stage A, then unfreeze at low LR); `>+0.05` → heal-first
   fallback; any arm loses >0.5 nat at step 500 or NaN → stop, keep control. **Do not skip this gate.**

## 7. Phase 3 — R1 (A heal + B main), 54,000 steps

1. `run_task.py --config tasks/repair_v21_r1.json` (`model_dir=revived_g1`; plan A 14,000 + B 40,000;
   LR peak 1.0e-4 → 3.5e-5; eval/save 2,000; `save_total_limit=4`).
2. **G1 at 14,000**: `criterion ≤3.08` → continue unchanged; 3.08–3.25 → continue but pre-commit to
   T2 (drop D, trim C to 18,000); 3.25–3.35 → continue only if the last two evals improve by
   ≥0.05 nat/B, otherwise stop; **>3.35 → stop**, best checkpoint, minimal deliverable. Always:
   live ratio ≥0.9999; train−val gap ≤0.60; `Δ_ablate` recorded and ≥ `Δ_ablate0 − 0.05`;
   `Δ_marginal` recorded.
3. **G2 at 54,000**: `criterion ≤2.95`, no file worse than at G1 by >0.10, and
   `Δ_marginal ≥ Δ_marginal0 − 0.03`; 2.95–3.10 → continue with γ2 skipped, target re-based to T2;
   **>3.10 → stop run 1**, export best, no R2.
4. Boundary probes: `plan_eval.py --model <ckpt> --tag g1/g2 --by-position --ctx-ablation`.

## 8. Phase 4 — R2 (C anneal + D chat), 27,000 steps

1. If G2 passes and Δ_ablate ≥+0.20: build `run2_start` from the R1 final with γ2 (top6:0.99,
   measured +0.106); else keep γ1 only.
2. `run_task.py --config tasks/repair_v21_r2.json` **fresh** from `run2_start` (not `--resume` from
   R1): C 22,000 (repair_anneal) + D 5,000 (chat_pack_v13); LR peak 3.5e-5 → 1.0e-5.
3. **G3 at 76,000** (C-end): T1 ≤2.85, T2 ≤3.10; context C-min/C-T1; `verify_export`; >3.10 → do
   not run D, export the best, stop.
4. **G4 at 81,000**: chat-val ≤2.46 (T1) / ≤2.60; post-D held-out ≤C-end +0.10. If worse, headline
   stays the C-end; chat export labelled separately.

## 9. Phase 5 — exports

- Headline held-out: `checkpoints/retnet_500m_repair_heldout/` = R2 `checkpoint-22000`
  (C-end) cleaned to `model.safetensors` + `config.json`; 365 keys; `from_pretrained` loads.
- Chat: `checkpoints/retnet_500m_repair_chat/` = R2 final; separate claims.
- Report per-file losses, criterion, Δ_ablate/Δ_marginal, liveness, γ stats, chat-val, spend.

## 10. Phase 6 — GLA-S (post-D, heldout-only)

1. **Convert the C-end** (not the chat model), then check it:
   `python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout
   --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all`
   then `python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla`.
   GC0a fp32 identity ≤1e-4 (measured 5.3e-5);
   GC0b bf16 criterion loss |Δ| ≤0.005 (measured 2.5–3.2e-4); GC0c 100-step on-target kernel probe
   ≤15 % (abort otherwise; last-4 is the +3.2 % fallback).
2. **R1 50 M** (763 steps, gates-only: `GLA_CORE_LR=0 GLA_GATE_LR=2e-4`; `tasks/gla_r1.json`;
   GateStatCheck at 152/305). Evaluate on `val_pack`; run `plan_eval --ctx-ablation`; compute
   `Δ_marginal(GLA-S) − Δ_marginal(C-end)`. **If < +0.02 CFE → stop, revert to the C-end, report
   the failed pilot (≈¥5.3).**
3. **R2 100 M** (763 more steps, core unfreeze `GLA_CORE_LR=5e-6 GLA_GATE_LR=2e-4`); evaluate;
   if the trend is positive continue to R3 only if `repair_spend_at_C_end ≤¥234.7`.
4. **R3 150 M** (763 steps, `GLA_CORE_LR=2e-6 GLA_GATE_LR=1e-4`); final probe.
5. Adopt only if GC2 (held-out ≤C-end+0.02), GC3 (delta ≥+0.02 CFE/wiki), GC4 (training-only scope),
   GC5 (425-key export) pass. Otherwise revert; the non-GLA model remains the headline.
6. The GLA checkpoint is **heldout-only / training-only**; serving stays non-GLA.

## 11. Decision tree / fallbacks

- **P0.5 gap > +0.05**: heal-first — R1-A unrevived 14,000 steps, export the A-end, apply
  surgery+γ1, launch R1-B from the revived A-end. Budget unchanged; one extra cold start.
- **Revival transient persists**: freeze the L18/19 768:1024 gate set (`plan_freeze.py`), report
  502,081,720 gradient-covered / 2,098,176 gated (0.416 %); or fall back to the unrevived heal.
- **G1/G2/G3 fail**: stop at the best checkpoint, export, report; do not spend the contingency on
  a new idea.
- **GLA-S fails at 50 M**: stop, revert, report; no 100/150 M spend.
- **GLA-S passes at 50 M**: default to R2 (100 M); R3 only if the repair underspent and the trend
  is positive.
- **Full G=8**: **not in this run.** Suggestion-only in `GLA_G8_EXTENSION.md`; needs a production
  kernel ≤1.3×/layer and the user's explicit request.

## 12. Reporting (required at each gate)

Post to the user: phase, checkpoint, criterion + per-file, Δ_ablate/Δ_marginal, live ratio, spend
(console), ETA, and the gate decision. At the end: the result table (repair + GLA), exports, spend,
and a one-paragraph honest verdict (what the model can/cannot do; 2k is partial; GLA-S is not full
GLA).

## 13. Do not

- Do not rent/start the paid instance without the user's explicit authorisation.
- Do not skip P0.5, the P0 slab audit, or the GLA 50 M trend gate.
- Do not use `--save-woken` except the guarded lr=1e-6 path; do not lower the preflight threshold.
- Do not quote the contaminated `+577 %` GLA timing; use the measured 2–15 % carry and the on-target
  probe.
- Do not cut repair tokens for GLA; do not add a third arm; do not start G=8.
- Do not claim full 504 M if a slab is gated; report the per-slab count.
- Do not change the approved plan, budget, or S5 without a new review/Lead decision.

## 14. File map

| file | role |
|---|---|
| `PLAN.md` | repair plan: surgery, data, stages, budget, gates, runbook, patches |
| `GLA_PLAN.md` | GLA-S plan: variant, post-D ladder, cost, gates, runbook |
| `FINAL_DECISION.md` / `GLA_FINAL_DECISION.md` | Lead decisions and residual risks |
| `CONSENSUS.md` / `GLA_CONSENSUS.md` | reviewer signatures |
| `evidence/LEAD_MEASUREMENTS.md` | measured baselines |
| `GLA_G8_EXTENSION.md` | suggestion-only G=8 note; do not act without the user |
| `scripts/repair/plan_*.py`, `gla_*.py` | delivered code and tests |
| `logs/repair_v21_planner/` | measured evidence |
