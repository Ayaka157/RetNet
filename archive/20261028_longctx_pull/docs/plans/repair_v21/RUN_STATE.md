# RUN STATE — live execution log (`autodl2`, 2026-10-27)

Single source of truth for the executing session. Update at every gate.

## Instance

- AutoDL clone `autodl2` (host `connect.westd.seetacloud.com:...`), 2× RTX PRO 6000 Blackwell 96 GB,
  driver 580.82.09, 208 vCPU / 1007 GB, 100 GB data disk (≈45 GB free before R1 checkpoints).
- Alias `autodl2`; old host kept as `autodl2-old`. **Do not stop the machine.**
- Env: `export PATH=/root/miniconda3/bin:$PATH; export RETNET_FAST_CHUNKWISE=1
  TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache; unset RETNET_FUSED_CE RETNET_ALLOW_FUSED_CE`.
- Started 07:15 (GPU billing ¥13.97/h). Spend tracking ≈ ¥14/h × wall time.

## Phase timeline

| time | event |
|---|---|
| 07:15 | instance up, phase-1 state verified (62 shards, packs, v21_export hash, code 10/10) |
| 07:17 | P0 baseline + surgery; baseline criterion **3.5027**; identity CPU **0.0**; slab audit **868→0 dead** (exact plan match) |
| 07:24–09:58 | P0.5 debugging: incidents 1–3 (see below) |
| 09:25–09:58 | P0.5 **rev** arm (fused CE off): 3.5221 → **2.9943** (Δ −0.5278) |
| 09:58–10:25 | P0.5 **ctl** arm: 3.5027 → **3.0100** (Δ −0.4927); **gap −0.0351 → GO revive-first** |
| 10:27 | **R1 launched** (54,000 steps, heal 14k + main 40k, save 2k/limit 4); eval interval raised to 14,000 at runtime (hot reload) — gates are measured offline on saved checkpoints. Steady **1.66 it/s** after killing a stale CPU-eval process that was stealing 43 cores. |
| 23:50 | **G3 (C-end, 76,000): criterion 2.4885** → T1 met; Δ_ablate +0.2105, Δ_marginal +0.0211 (C-min PASS, C-T1 not met). D stage running → G4 ~00:37. |
| 13:07–13:11 | **G1: criterion 2.7270** (baseline 3.5027) → ≤3.08: **continue unchanged**. Liveness at checkpoint-14000: 504,179,896/504,179,896 = 100.000000 %; in-run `[gamma] live=100.000000 %`; slab audit silent after the step-1 cascade. |
| 19:53 | **R1 done** (54,000 steps, `TRAINING DONE`); in-run eval 28k 2.6205, 42k 2.5553 |
| 19:54–19:57 | **G2: criterion 2.5209** (≤2.95 ✓), per-file 2.8952/1.6249/2.6373/2.2446/2.4422; Δ_ablate +0.2075 (≥+0.20 → **γ2 applied**), Δ_marginal +0.0202, no file worse than G1 (−0.173 best case). run2_start(γ2) step-0 cost +0.0931 → γ2 guard armed for step ~2,300 (limit 2.55095). **R2 launched 19:56:52.** |
| then | R2 (C 22k + D 5k), exports, GLA-S if budget allows |

## Incidents fixed (code/practice; details in `P0_EVIDENCE.md`, `CODE_BASE.md`)

1. **SlabAudit** sampled `p.grad` in a callback → impossible (HF zero_grad before callbacks); now
   backward-hook based. Dead-shell control arms report but don't exit.
2. **FreezeReadSide** same timing bug → backward hooks; wired via `RETNET_FREEZE_READ_STEPS`.
3. **Fused CE backward is wrong in this env** — every run diverged (eval 3.50→4.95 in 1,000 steps).
   Fix: never export `RETNET_FUSED_CE`; code now needs `RETNET_ALLOW_FUSED_CE=1` interlock.
   After the fix: healthy 1.56–1.70 it/s and loss 3.57→3.04 over 2,000 steps.

## Budget / caps

- Plan: repair S5 ¥240/17 h; GLA from contingency, cap `248 − repair_spend_at_C_end`.
- Extra spend caused by debugging ≈ +¥30 over the plan's P0/P0.5 line. Projection: R1 ends ≈20:05, R2 ≈00:55, exports ≈01:40 → total ≈¥257 (balance ¥267.76). **GLA training likely outside the cap** (`248 − repair_spend`); decide at G3, GLA conversion/checks only if free.
  decide at G3 (C-end) from the actual meter.

## Gamma / context / data checks (13:30)

- **Gamma recovered**: median **0.566 → 0.961**; heads with γ<0.5: **199/440 → 5/440**; heads with
  γ≥0.99: 22 → 118; γ≥0.999 (half-life ≥693 tok): 0 → 9. The "all γ≈0.3-0.5" signature was the
  weight-decay collapse; repair runs with `--no_decay_1d` default ON, so γ is now learned, not decayed.
  At G1: min 0.1275 / p25 0.7476 / p50 0.9613 / p95 0.9970 / max 1.0.
- **Long context**: G1 `Δ_ablate = +0.2011` (context-vs-no-context tail loss; baseline +0.2514, gate floor
  +0.2014 — hairline −0.0003, re-check at G2). By-position loss falls within the 2k window on all 5
  files (e.g. fineweb 2.957→2.824; CFE 3.277→3.121).
- **Data**: R1 = `repair_main` 2.307B tokens, 6 sources (Chinese web 44 %, English web 22 %,
  cosmopedia 17.5 %, wiki_zh 8.8 %, math 6.6 %, poetry 1.3 %), replayed ~1.5 epochs. It equals exactly
  one v21 pretrain epoch (35,205 × 65,536 = 2.307B) — i.e. **seen** data, by design (forgetting repair).
  **R2 anneal corpus is now mixed with 10 unseen skypile shards (0.504B tokens that v21 never used)** →
  7 sources, 2.0B-token mix for a 1.44B-token anneal (≤1 pass); D stage = chat_pack_v13 1.108B tokens
  (chat/SFT style). Deviation documented; G3/G4 absolute thresholds unchanged.

## Next actions

- Watch R1 every ~45 min: loss trend, `[slab]` lines (must be silent after step 5), `[gamma]` at evals,
  disk free, `health.log`.
- At step ~14,000: copy `checkpoint-14000` to `checkpoints/repair_v21/gates/g1_14000`, evaluate full
  criterion offline (CPU or GPU-if-paused), apply §8.2 G1 rules.
- At step 54,000: full criterion + ctx-ablation on GPU (R1 over), apply §8.3 G2; if GO build
  `run2_start` (γ2 iff Δ_ablate ≥ +0.20), prune R1 checkpoints, launch R2.





## Budget reality check (2026-10-27 20:07)

User screenshot of the AutoDL console: **available balance ¥144.50** (not the ¥267.76 assumed at planning
time), price ¥13.97/h. Repair completion (R2 + G3/G4 + exports, ~4.9 h to ~01:00) consumes ~¥70, leaving
**~¥70 (~5 GPU-hours)**. The original ¥250 plan cap is therefore not the binding constraint - the balance
is. Consequence: the GLA-S ladder is limited to what fits, and the next-phase long-context programme must
keep ~¥60-70; a decision is taken at G3/G4. `docs/plans/long_context/PLAN_v1.md` is being written for
exactly that remaining budget.

