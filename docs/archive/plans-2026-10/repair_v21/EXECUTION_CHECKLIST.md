# Execution checklist — repair + GLA-S

One-page run sheet for the executing agent. The authoritative detail is `PLAN.md` and `GLA_PLAN.md`;
this file is the order of operations and the pass/fail checks. **Do not start the paid instance
without the user's explicit authorisation.**

## 0. Pre-flight (local, free)

- [ ] **Code base** (`CODE_BASE.md`): `git rev-parse HEAD` = `f378a1dc6dcddabbff8a9cbc04775c46cf3c0aeb`;
      `git status --short -- retnet_hf scripts tests tasks` = `M retnet_hf/{train,plan,modeling_retnet}.py`,
      `?? retnet_hf/gla_*.py`, `?? scripts/repair/`, `?? tasks/*.json`, `?? tests/test_plan_integration.py`.
      **The applied working tree — no Step 0p, no code patching.**
- [ ] `python -m pytest tests -q` → **66 passed**.
- [ ] `python scripts/repair/plan_tests.py -q` → 8 passed; `--slow` → **10/10**.
- [ ] `python scripts/repair/gla_tests.py` → **18/18**;
      `python scripts/repair/gla_train_patch.py --selftest` → OK.
- [ ] Verify the applied code (no re-apply): `from retnet_hf.gla_kernel import HeadGate` works;
      `_preflight`/`SlabAudit`/`_set_lr` present; all 15 `tasks/*.json` parse and sum to 85,000 /
      4,000 / 3×763.
- [ ] Record plan hashes; confirm the user authorised the spend.

## 1. CPU instance (no GPU, ≈¥0.5)

*The data build below was already executed locally on 2026-10-25 (§1a); on the instance it must be
re-run because hardlink farms do not transfer — the re-run takes seconds.*

- [ ] **Clone instance: configure SSH first** (source alias `autodl6000` stays untouched):
      `pwsh -NoProfile -File scripts\linux\setup_autodl_clone_ssh.ps1 -FromCommand "ssh -p <port> root@<host>"`
      → writes alias **`autodl2`**, backs up `~/.ssh/config`, tries the key first, and prints the
      G0.2/G0.10 data-disk check plus missing pip packages. Re-runnable; `-Force` required to reuse
      an alias that already points elsewhere.
- [ ] Instance up without GPU; `df -h` ≥70 GB free (this clone: 100 GB disk, **92 GB free → ≥70 GB
      branch: `save_total_limit=4` as planned**, §1b).
- [ ] `pretrain_v2` 62 shards, `chat_pack_v13`, `retnet_500m_v21_export` present.
- [ ] `plan_build_data.py --mode mixes` → repair_main 46 shards / repair_anneal 30.
- [ ] `--mode valpack` → 2,175×2,049; `--mode audit` → eos id-2 0.03–0.15 %, ALL PASS.
- [ ] Switch to GPU billing.

## 1a. Data packs — pre-built and audited locally (2026-10-25, ¥0)

Executed on the local machine (`E:\Workspaces\RetNet`) with the pinned
`scripts/repair/plan_build_data.py` (sha256 `54638EEE8F9ABD09DEDEF73AF59D066D1AF5D662BF42A33720DE97FF5D0E1CC9`,
the `CODE_BASE.md` hash). Measured:

| pack | content | tokens |
|---|---|---:|
| `data_cache/repair_main` | 46 hardlinks (all non-skypile train shards), 54.0559 % zh | 2,307,246,540 |
| `data_cache/repair_anneal` | 30 hardlinks (25 zh + fineweb 00000–00001 + cosmopedia 00000–00001 + math 00000), 83.1560 % zh | 1,499,835,100 |
| `data_cache/val_pack` | 2,175×2,049 int16 + uint8 ones → 4,454,400 evaluated tokens | — |
| `data_cache/chat_pack_v13` | existing: 269,561×2,049 train + 833×2,049 val | 552,330,489 |

- Hardlinks verified (`fsutil hardlink list` → one inode shared with `pretrain_v2`); **0 bytes
  duplicated**, free space unchanged (193.55 GB).
- Audit **ALL PASS**: eos id-2 0.11211 % (main) / 0.11851 % (anneal) on the 1,000-row sample;
  exact whole-mix rates 0.10389 % / 0.10383 %; gate band 0.03–0.15 %. `val_pack` shapes PASS.
  (PLAN §5.5's 0.071 % is the v21 reference, not this mix's measured rate; both are inside the band.)
- Load test through the trainer's own classes (`_FlatStage` / `_PackedStage` / `PackedChatDataset`):
  rows 1,126,011 / 731,969 / 269,561 / 2,175; `stage_ready=True` for all three stages with the
  `min_shards` of `tasks/plan_repair_r1.json` / `plan_repair_r2.json`.
- Logs: `logs/repair_v21_planner/build_data_{mixes,valpack,audit}.log`.

On the target instance re-run the build (seconds): `plan_build_data.py mixes`, `... valpack`,
`... audit` → must print ALL PASS again. Upload set for a fresh instance is
`data_cache/pretrain_v2` (5.25 GB), `chat_pack_v13` (1.55 GB),
`checkpoints/retnet_500m_v21_export` (1.88 GB) + code; **do not upload `repair_main` /
`repair_anneal`** (7.6 GB of duplicate content — rebuild by hardlink on the instance).

## 1b. Clone instance — staged state (2026-10-27 clone, verified ready)

Alias `autodl2` (via `scripts/linux/setup_autodl_clone_ssh.ps1 -KeepOld`; the dead 2026-10-26 host
`connect.westd.seetacloud.com:24808` is kept as `autodl2-old`). Cloned from the 2026-10-26 staged
machine **with both disks** → all data/code carried, **0 upload needed**.

| item | measured (2026-10-27 07:15) |
|---|---|
| GPU | 2× RTX PRO 6000 Blackwell, 97,887 MiB each, driver 580.82.09 |
| CPU / RAM | 208 vCPU / 1,007 GB |
| Python | `/root/miniconda3/bin/python` 3.12.3 — torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2, accelerate 1.15.0, safetensors 0.8.0, pytest 9.1.1. **Non-interactive ssh has no conda on PATH** → prefix `export PATH=/root/miniconda3/bin:$PATH`. |
| Data disk | **100 GB (50 free + 50 paid)** — 8.7 GB used, **92 GB free** → G0.10 ≥70 GB branch |
| System disk | 30 GB, 20 GB free |
| Data carried | `pretrain_v2`=62, `chat_pack_v13`=4, `v21_export`=2, `repair_main`=46, `repair_anneal`=30, `val_pack`=2 — all ✅ |
| `v21_export` | model SHA256 `A76DA716…` = local export ✅ |
| code | 10/10 `CODE_BASE.md` hashes = local working tree ✅ |
| pystack | torch / transformers / bitsandbytes / accelerate / safetensors import ✅ |

**G0.10 decision (this machine):** free at P0 start is **92 GB** → the plan's **≥70 GB branch** applies:
`save_total_limit=4` as planned (both `repair_v21_r1.json` / `repair_v21_r2.json` restored 2 → 4; the
2026-10-26 machine's 54 GB → limit-2 branch is moot). Peak with limit 4 ≈65 GB used.

**无卡模式 caveat** (measured on the 2026-10-26 clone): `/sys/fs/cgroup/cpu.max = 50000 100000`
(0.5 core) — never run CPU-heavy steps there. The current machine is in GPU mode with 208 vCPU.

**Predecessor:** the 2026-10-26 clone (62 GB disk) was fully staged and verified (62/62 SHA256, data
build ALL PASS); its host is gone, retained as `autodl2-old` for reference only.

## 2. P0 (≈40 min, ≈¥5.6)

- **Runtime env:** `export RETNET_FAST_CHUNKWISE=1 TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/inductor_cache`
  and **do not set `RETNET_FUSED_CE`** — the fused linear CE backward is wrong in this environment
  (measured 2026-10-27: 60-step probe val 3.595→3.871 fused vs 3.595→3.568 chunked; the Trainer passes
  `wcodes`, so the fused path is active). Running with it on destroys the model within 500 steps.
  `modeling_retnet.py` now additionally requires `RETNET_ALLOW_FUSED_CE=1` (hotfix #3, see `P0_EVIDENCE.md`).
- [ ] 2× PRO 6000 visible; ≥70 GB free (this clone: 92 GB → limit 4, §1b); ≤¥14.02/h.
- [ ] Baseline: `plan_eval.py --model checkpoints/retnet_500m_v21_export --tag p0_base
      --seq-len 2048 --chunk-size 128 --batch 4 --by-position --ctx-ablation`
      → **3.5023 ±0.02**, per-file 3.8609/2.8393/3.5005/2.7465/3.7320.
- [ ] Record `Δ_ablate0`, `Δ_marginal0`, `B_last`.
- [ ] Surgery: `plan_surgery.py --src checkpoints/retnet_500m_v21_export --dst
      checkpoints/repair_v21/revived --gamma-heads design --gamma-live keep --seed 1234`.
- [ ] Identity (CPU fp32, real tokens): `plan_verify.py identity` → `max|Δlogits| = 0.0`.
- [ ] Slab audit: `plan_verify.py audit --seq 128 --steps 5` → 0 dead slabs at step 2/5.
- [ ] Manifest preflight: patched `_preflight` prints `surgery manifest accepted`; live 100 % by step 3.
- [ ] `revived_g1`: `plan_surgery.py --gamma-only --gamma-top top4:0.98`; eval ≈3.5223.
- [ ] 100-step throughput ≥1.60 it/s (re-plan if 1.45–1.60; stop if <1.45).
- [ ] **P0.5 A/B**: two sequential 2,000-step arms (revived vs `v21_export`; control with
      `RETNET_ALLOW_DEAD_SHELL=1` + dead-shell manifest), full 2,175-window criterion; compare each
      arm's change from its own step-0. `gap ≤+0.02` → GO; `+0.02…+0.05` → GO + `plan_freeze.py`
      write-side-only warm-up (hold read-side cols + L18/19 768:1024 gates at 0 for the first 0.1 B
      of A, then unfreeze); `>+0.05` → heal-first fallback; >0.5 nat loss at step 500 or NaN → stop,
      keep control. **Do not skip.**

## 3. R1 (A 14,000 + B 40,000; ≈¥136.4)

- [ ] `run_task.py --config tasks/repair_v21_r1.json` (`model_dir=revived_g1`; eval/save 2,000;
      `save_total_limit=2` — G0.10 50–70 GB band).
- [ ] **G1 at 14,000**: ≤3.08 → continue unchanged; 3.08–3.25 → continue with T2 (drop D, trim C
      to 18,000); 3.25–3.35 → continue only if the last two evals improve ≥0.05 nat/B; >3.35 →
      **stop**, export best, minimal deliverable. Always: live ≥0.9999; train−val gap ≤0.60;
      `Δ_ablate ≥ Δ_ablate0 − 0.05`; `Δ_marginal` recorded.
- [ ] **G2 at 54,000**: ≤2.95; no file worse than G1 by >0.10; `Δ_marginal ≥ Δ_marginal0 − 0.03`.
      2.95–3.10 → skip γ2, target T2; >3.10 → **stop run 1**, export best, no R2.
- [ ] Boundary probes: `plan_eval.py --model <ckpt> --tag g1/g2 --by-position --ctx-ablation`.

## 4. R2 (C 22,000 + D 5,000; ≈¥68.2)

- [ ] Build `run2_start` from the R1 final; apply γ2 only if G2 passed and Δ_ablate ≥+0.20
      (`top6:0.99`, measured +0.106); else keep γ1 only.
- [ ] `run_task.py --config tasks/repair_v21_r2.json` **fresh** from `run2_start` (not `--resume`
      from R1); C `repair_anneal` + D `chat_pack_v13`; LR 3.5e-5 → 1.0e-5.
- [ ] **G3 at 76,000** (C-end): T1 ≤2.85 / T2 ≤3.10; context C-min/C-T1; `verify_export`.
      >3.10 → **do not run D**; export the best; stop.
- [ ] **G4 at 81,000**: chat-val ≤2.46 (T1) / ≤2.60; post-D held-out ≤C-end +0.10.
      If worse, headline stays the C-end; chat export labelled separately.

## 5. Exports (≈¥3)

- [ ] Held-out: `checkpoints/retnet_500m_repair_heldout/` = R2 `checkpoint-22000` cleaned; 365 keys;
      `from_pretrained` loads; loss finite.
- [ ] Chat: `checkpoints/retnet_500m_repair_chat/` = R2 final; separate claims.
- [ ] Report per-file + criterion + Δ_ablate/Δ_marginal + liveness + γ stats + chat-val + spend.

## 6. GLA-S (post-D; from the contingency; ≈¥5.9 / 9.5 / 12.3)

- [ ] **Convert the C-end** (not the chat model), then check it:
      `python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout
      --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all`
      then `python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla`.
- [ ] GC0a fp32 identity ≤1e-4 (≈5.3e-5); GC0b bf16 criterion |Δloss| ≤0.005 (≈2.5–3.2e-4);
      GC0c 100-step on-target probe ≤15 % (else last-4 `+3.2 %` or stop).
- [ ] **R1 50 M** (763 steps; `GLA_CORE_LR=0 GLA_GATE_LR=2e-4`; `tasks/gla_r1.json`;
      GateStatCheck at 152/305). Eval + `plan_eval --ctx-ablation`.
      `Δ_marginal(GLA) − Δ_marginal(C-end) < +0.02` → **stop, revert, report ~¥5.3**.
- [ ] **R2 100 M** (763 more; `GLA_CORE_LR=5e-6 GLA_GATE_LR=2e-4`). Eval/probe.
- [ ] **R3 150 M** only if `repair_spend_at_C_end ≤¥234.7` **and** the R2 trend is positive
      (`GLA_CORE_LR=2e-6 GLA_GATE_LR=1e-4`).
- [ ] Adopt only if GC2 (held-out ≤C-end+0.02), GC3 (delta ≥+0.02 CFE/wiki), GC4 (training-only),
      GC5 (425-key export) all pass. Otherwise revert; non-GLA stays the headline.
- [ ] GLA export is **heldout-only / training-only**; serving stays non-GLA.

## 7. Final

- [ ] Result table: repair + GLA; per-file; Δ_ablate/Δ_marginal; liveness; chat; spend; exports.
- [ ] Honest verdict: 2k **partial**; GLA-S is **input-dependent scalar**, not full per-channel;
      full G=8 is suggestion-only, no action.
- [ ] Sync artifacts; shut the instance down after confirming downloads.
- [ ] No cloud spend beyond the S5 caps: repair ¥240 / combined ¥248.

## Hard stops

- P0 failure; G1 >3.35; G2 >3.10; G3 >3.10; NaN/divergence; preflight refusal; spend ≥¥240 (repair)
  or ≥¥248 (combined); throughput <1.45 it/s.
- Never: rent without authorisation, skip P0.5, skip the P0 slab audit, skip the GLA 50 M trend gate,
  cut repair tokens for GLA, start G=8, quote the contaminated +577 % timing.
