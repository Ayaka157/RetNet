VERDICT (round 2, on `PLAN_v2.md` + `RESPONSE_r1.md`): **REJECT** — the approach, diagnosis, surgery
recipe, data plan, cost model and quality target are sound and several round-1 findings are properly
fixed (B1 preflight design, B2 P0.5 A/B gate, B4 context tiers, B6 budget/disk arithmetic, B7 partly).
But 9 execution-critical items are still open (B8–B16 below); three of them stop the run at P0
(baseline command evaluates 6 files; A/B arms launched concurrently on 2 GPUs; the manifest writer /
patched evaluator / tests do not exist), so v2 cannot be executed as written. All are small, local
fixes. **If v3 closes B8–B16 by ID and the consistency sweep in §4, I will APPROVE.**

# REVIEW_A — round 2

Reviewer A (numbers & evidence). Inputs: `PLAN_v2.md` (1,106 lines, 02:5x), `RESPONSE_r1.md` (89
lines, partial — §4 is empty), `PLAN_v1.md`, my round-1 review, Lead measurements, and my own re-runs
(`REVIEW_A_plan_surgery_check.json`, `REVIEW_A_slab_wake.json`). Independence: I did not read
`REVIEW_B_r1.md`/`REVIEW_B_r2.md`.

## 1. Round-1 findings: resolution status

| r1 ID | topic | v2 status | evidence / remaining action |
|---|---|---|---|
| B1 | preflight/launch contradiction | **RESOLVED IN DESIGN, OPEN IN DELIVERY** | manifest-based `_preflight` patch is the right fix (keeps exact function, no woken hack). But `plan_surgery.py` does **not** write `surgery_manifest.json` (grep: no match), and the P0 diff is prose only. → folded into B12. |
| B2 | no early revival A/B gate | **RESOLVED** | §8.8 adds P0.5 2×1,500 steps, ¥7.58, and — importantly — compares **each arm's change from its own step-0 value**, which correctly removes the γ1 +0.02 offset. Decision table (+0.02/+0.05) is actionable. Two execution defects remain (B9/B11). |
| B3 | “never open L18/19 768:1024 gate” vs gradient coverage | **OPEN** | v2 still says “Never … opening” (§4.2), but the gates are ordinary trainable params with non-zero grad; my 5-step trace shows `gamma_new[0:256]` moving 0 → 1.0e-4 → 5.0e-4 and the slab grad 0 at step 1 → 2e-6…7.5e-6 from step 2. v2's stated mechanism (“step 1 updates `final_norm.gamma_new`”) is right for the *L19* slab but wrong for the *L18* slab, which is gated by L19's norm1/norm2 `gamma_new[0:256]`, not by final_norm. → B8. |
| B4 | “2k capable” gate not discriminative | **RESOLVED (mostly)** | §2.5 now has C-min / C-T1 / C-stretch with `Δ_ctx ≥ +0.25` and “last-256 improvement ≥ overall D + 0.05”. That is a real context-specific test. Remaining: §4.4 still defines “2k-capable” the old way (stale duplicate), and the probe protocol is undefined → B10 + consistency. |
| B5 | exact-equality identity gate on CUDA | **OPEN** | runbook step 3 still runs `plan_verify.py identity … --device cuda` with “must be exactly 0.0”. → B15. |
| B6 | budget/disk contradictions | **MOSTLY RESOLVED** | new table adds exactly: step-based ¥219.74 (87,000 steps), non-training ¥21.45, committed ¥241.19, contingency ¥8.81, total ¥250.00 — I re-derived every row and the sums are right except the noted rounding; disk plan with 4 checkpoints × 3.1 GB and a 50 GB adapter is a real plan. Remaining: contingency 3.5 % not ≥5 %, G0.1-vs-adapter contradiction, save_total_limit 10-vs-4, R10 stale → B13/B14/consistency. |
| B7 | runbook not executable (patches, configs, command) | **PARTIALLY RESOLVED** | runbook now says “apply the three code patches before launching” and includes a config-write step; the broken step-7 command is gone. But P0/P1/P2/P3 are still prose; the six named tests still do not exist in `tests/`; `plan_verify.py` has `--lr` (fallback lr=1e-6 is executable) — → B12. |

### What v2 got right (confirmed by my own checks)
- **Surgery identity is real on the planner's own artifact**: `logs/repair_v21_planner/revived` →
  non-zero 296,510,377 (matches), `max|Δlogits| = 0.000e+00` vs `v21_export` on real CFE val tokens
  (fp32 CPU, seq 256), `|Δloss| = 0`. The β-preservation and write-side/read-side split are correct.
- **Mix arithmetic** (v2 values): A+B = 3,670,016,000 tokens at 54.056 % zh; C = 1,441,792,000 at
  83.156 % zh; Chinese 3.1830 B → **2.55 passes** this round, 3.55 cumulative ✓; pretrain 5.112 B ✓.
- **Cost arithmetic**: 5.701632 B × ¥38.5407 = ¥219.74; non-training 1.50 h × 13.97 + 0.49 = 21.45;
  219.74 + 21.45 = 241.19; + 8.81 = 250.00 ✓. Per-row ¥/GPU-h also correct (e.g. A: 917,504,000 ×
  38.5407e-9 = 35.36, /13.97 = 2.531 h ✓). This table is now trustworthy; the remaining problems are
  allocations, not multiplications.
- **P0.5 A/B design** (Δ-from-own-step-0) is the correct statistic; **eos id 2** fix is right;
  **GLA honesty** (+39.68 M params = +7.87 % for full GLA, declared not affordable) is right.

## 2. Blocking findings for PLAN_v3

**B8 (C2/C3/C12, Lead item 1) — the L18/19 768:1024 gates self-open; decide freeze-or-accept.**
My measurement (`REVIEW_A_slab_wake.json`, planner artifact, AdamW lr=1e-4, real CFE tokens):
step1 `gamma_new[0:256]` = 0 (slab grad exactly 0); step2 1.0e-4 (slab grad 2e-6…7.5e-6); step5
5.0e-4. At lr 1e-4 the gate reaches ~0.1 in ≈1,000 steps. So §4.2 “Never: opening layers-18/19's
768:1024 gate” is false unless the parameters are frozen; the measured +0.224 nat / no-Δ_ctx-gain
perturbation can therefore enter *during* the heal, unbudgeted. v2's step-2 “0 dead slabs” is true but
it is evidence *that the gate opened*, not that it stayed closed.
Required (choose one, write it, test it):
(a) **Freeze**: `gamma_new[0:256]` of layers 18/19 `requires_grad=False`, excluded from the optimizer
and decay groups, for the whole run (P2 GammaGuard asserts they are exactly 0 at every eval). Then the
honest liveness line is: **“504,179,896 non-zero; 502,081,720 (99.584 %) gradient-covered; 2,098,176
(0.416 %) gated and unused”** = slab 2,097,152 + the 4×256 frozen gate entries. Test:
`test_gated_gate_stays_zero` (5 AdamW steps → `gamma_new[0:256]` bit-equal 0; the 4 slabs report
zero-grad at step 2/2,000 and are printed as gated capacity). This is my recommendation — it removes
an unbudgeted function drift and makes the “never” statement true.
(b) **Accept**: leave them trainable, delete the word “never”, budget the drift as a known loss term
(measure γ trajectory at the 2,000-step evals; if the gate exceeds e.g. 0.05 and loss rises, roll back
to freeze), and mark the slab gradient-covered. Do **not** claim both “closed” and “gradient-covered”.
Also correct §11.12's mechanism: the L18 slab wakes because **L19 norm1/norm2 `gamma_new[0:256]`
grow**, not because `final_norm.gamma_new` moves (final_norm only opens the L19 slab).

**B9 (C6/C8, Lead item 2) — P0 baseline command will print 3.5773 and G0.6 will stop the run.**
`scripts/eval_holdout.py`'s default `--val-glob 'data_cache/pretrain_v2/*val*.npy'` includes
`skypile_val.npy`. The runbook step 3 command has no file filter, so it evaluates **6 files /
5,459,968 tokens** (Lead measured 3.5773) while G0.6 expects **3.5023 ± 0.02** → the run stops at P0
for a tooling reason.
Required: P1 must add `--files` (or `--exclude skypile`) and every runbook/G-gate command must use the
5-file criterion; the expected per-file numbers must be written into the gate:
CFE 3.8609 / cosmo 2.8393 / fineweb 3.5005 / math 2.7465 / wiki 3.7320 and weighted 3.5023 (tokens
1,900,544 / 808,960 / 1,077,248 / 299,008 / 368,640). Also add the step-0 eval of `revived_g1` needed
by P0.5 (`crit_rev(0) ≈ 3.5223`, γ1's measured +0.020), which no current step schedules.

**B10 (C8/C3, Lead item 3 — REVISED after cross-validation) — two different context metrics are
conflated; keep the ablation, add the marginal sweep, and target the marginal one for “2k”.**
My own measurement of the current ablation probe on a real CFE val window (fp32 CPU, token-level CE):
full-context loss at positions 1792–2047 = **3.53803**; the same 256 targets as a fresh 256-token
sequence = **3.78756** → **Δ_ablation = +0.24953**. I also measured truncation vs `offset=1792`:
**identical** (mean loss equal to 5 dp; max|Δlogits| = 1.12e-4 fp32 noise) — the model is
relative-position only (RoPE is relative, decay is γ^Δ), so the Lead/planner +0.20 ablation is
**valid** and needs no offset plumbing. The Lead independently measured +0.248 (and +0.262 on a
second window), so the ablation number is confirmed twice.
The Lead's marginal sweep (state reset at chunk boundary, loss on the same last-256 targets) is a
**different and stronger metric**: loss vs context length P = 256→2048 changes by **−0.013 CFE /
+0.018 wiki**, i.e. the model's *effective* context is ≈256 tokens even though the ablation shows it
uses “some” context. Both numbers are right; they measure different things.
Required in v3:
1. define both metrics explicitly: `Δ_ablation` (existing probe: last-256 with no history, valid as
   is) and `Δ_marginal = L(last256 | P=256) − L(last256 | P=2048)` implemented with a **mid-sequence
   state reset** (public API supports it: `_forward_hidden(x[:, :1792], return_state=True)` then
   `_forward_hidden(x[:, 1792:], states=zeros, offset=1792)` — so P1 can implement it without kernel
   changes);
2. the **2k goal must target `Δ_marginal`**, e.g. C-2k: `Δ_marginal ≥ +0.05 CFE / +0.08 wiki`
   (Lead's scale), because the current baseline is ≈0; C-min should be “Δ_ablation ≥ baseline−0.02
   **and** Δ_marginal ≥ baseline−0.01”;
3. state the capability honestly in the success claim: **“effective context ≈256 tokens at start;
   target = measurable marginal gain; report ‘partially addressed’ unless C-2k is met”**, not
   “restored”;
4. budget the risk: the γ dose–response (+0.18…+0.71 nat for global raises) plus this measurement
   means C-2k may fail; the plan must pre-commit that C-2k failure downgrades the context claim
   (P0.5/G3 reporting rule), not the loss target;
5. P1 must emit both numbers for P0, G2, G3 and the two exports, with the 5-file filter (B9).

**B11 (C10) — P0.5 A/B launches two 2-card DDP runs concurrently on a 2-GPU machine.**
Runbook step 4: `nohup run_task.py --config tasks/repair_p05_rev.json & nohup run_task.py
--config tasks/repair_p05_ctl.json &`. Both configs are copies of the R1 config (`nproc:2`,
`master_port:29500`), so the second run collides on GPUs, VRAM (~2×76 GiB peak) and the DDP port.
Required: run the two arms **sequentially** (still ≈0.5 h train + 2 evals ≈ ¥7.58, as budgeted) or,
if simultaneously, one card each with `nproc:1`, a larger per-device batch and an explicit note that
throughput differs from production; sequential is the defensible choice. Add a runbook line
“wait for arm 1 to exit before starting arm 2” and distinct ports if the alternative is used.

**B12 (C2/C10, Lead item “tests/patches”; also absorbs r1-B1 delivery and r1-B7) — the artifacts the
runbook depends on do not exist.**
Evidence: `plan_surgery.py` has no `manifest` writer (no grep hit); `surgery_manifest.json` absent;
`scripts/eval_holdout.py` has only `--model/--val-glob/--seq-len/--chunk-size/--batch/--max-tokens/
--tag/--device/--out` (no `--by-position`, `--ctx-ablation`, `--files`, `--rows`); `tests/` has none
of `test_surgery_identity`, `test_beta_bytes_preserved`, `test_grad_coverage_5step`, `test_live_ratio`,
`test_ffn0_rows_and_outproj_rows`, `test_ddp_no_unused`. The runbook's step 0 “copy the patched files”
copies files that do not exist, and G0.5 “patched preflight prints …” can never fire.
Required: ship P0/P1/P2/P3 as actual files (or unified diffs with exact anchors) **and** the six tests,
in `PLAN_v3`'s appendix or in the repo before execution; add `surgery_manifest.json` to
`plan_surgery.py` output, including the declared-zero regions and `nonzero_after_surgery`; add a
negative test that the manifest check rejects a wrong declared count. Until then the plan's code-freeze
step is undefined.

**B13 (C5/C7, Lead item 6) — G0.1 “≥70 GB free … stop/re-book” contradicts the 50 GB adapter.**
§6.3 says “if the ordered disk is 50 GB: … peak ≈38 GB”; G0.1 says <70 GB free ⇒ stop. A 50 GB disk
cannot satisfy G0.1, so the adapter is dead code and the run stops at P0.
Required: G0.1 branches on *total/available disk*: free ≥70 GB → default plan; 40–70 GB → 50 GB
adapter (limit 2, prune P0.5 dirs, delete gate copies); <40 GB → stop. Use the measured data size
(correction §3.1: `data_cache` is ≈7.3 GB, not 6.3).

**B14 (C5/C6, Lead items 7+8) — contingency ¥8.81 is 3.5 % (<5 % required) and the GLA post-D buffer
is ¥0.81 (<¥5).**
The plan itself wants “contingency ≥¥12” for the gate-opening decision (§8.4) and §10's pilot leaves
residual 0.81. Arithmetic for the required trim (B 42,000 → 40,000 steps): 85,000 steps × 65,536 =
5,570,560,000 tokens × ¥38.5407e-9 = **¥214.69** step-based; + ¥21.45 non-training = **¥236.14
committed; contingency ¥13.86 (5.54 %)**; after a ¥8.00 GLA pilot the residual is **¥5.86 ≥ ¥5** ✓.
Prefer/expect T1: pretrain 4.9807 B, BC = 4.0632 B ⇒ central final 2.998 − 4.0632×0.05 = **2.795**,
pessimistic 3.074, optimistic 2.49 — the target range is unchanged, so the trim costs almost nothing.
Required: renumber stages/G-gates (B 40,000; G2 at 54,000; G3 at 76,000; D 82,000), re-derive passes
(**2.50 zh rounds / 3.50 cumulative; EN 1.76 / 2.76 cumulative**), and add the GLA go/no-go condition
“post-GLA-and-D residual ≥ ¥5”.

**B15 (C2/C10) — the identity gate is still specified as exact equality on CUDA.**
As in r1-B5: widening K from 768→1408 adds exact-zero products but changes cuBLAS reduction order;
`max|Δlogits| == 0.0` is guaranteed only in the fp32 CPU path (planner and I both measured 0.0 there).
Required: run `plan_verify.py identity --device cpu` (seq 256–512; ~1 min) for the exact gate, and on
CUDA accept `max|Δlogits| ≤ 1e-6 × max|logits|`; print both.

**B16 (C12) — consistency sweep (all small, all must be fixed before approval).**
1. §6.1 says `save_total_limit=10`; §6.3/§6.4/config say 4 → use 4 everywhere.
2. R10 says “S5 hard stop at ¥236”; §8.6 says ¥242.0 → use the B14 revised number.
3. R5 says “recovery allowance 0.15 B”; §4.2 says 0.25 B → 0.25 B.
4. R11/§5.4 say “2.61 passes”; v2 is **2.55** (and after the B14 trim **2.49**).
5. §4.4 still defines “2k-capable” with the v1 rule (Δ_ctx ≥ 0.20 + last-256 ≥0.50); §2.5's C-min/C-T1
   is the governing definition → delete/redirect §4.4.
6. §3.4 still says “504,179,896/504,179,896 non-zero; 100 %”; use §2.5's ≥99.9999 % / 0/≤N slabs
   wording (and B8's frozen variant if chosen).
7. §2.4 still uses A = 0.917 B, BC = **4.326 B** (v1 stages); v2 BC = 4.194 B (B14: 4.063 B) → the
   three-slope table must be recomputed (2.78/3.07/2.47 → 2.78–2.80/3.07/2.48).
8. §8.4 “opening the 768:1024 gates … ≈0.2 B recovery” is optimistic by an order of magnitude at the
   plan's own late-slope 0.05 nat/B (+0.224 ⇒ 4.5 B) — state 1.5–4.5 B or drop the option as
   unaffordable.
9. §10 GLA budget: pilot ¥8.00 + D ¥15.15 must leave ≥¥5 residual → fixed by B14; state it in §10's
   go/no-go list.
10. `RESPONSE_r1.md` must answer my **B1–B16 by ID** and fill §4 with Reviewer B's B1–B9 (it currently
    says “none delivered”); the protocol does not allow blocking findings to be silently absorbed.

## 3. Corrections of numbers (v2)

| # | v2 statement | corrected value | arithmetic |
|---|---|---|---|
| 1 | per-source EN passes “fineweb 1.74, cosmopedia 1.74, math 1.74 (cumulative EN 2.74)” | **fineweb 1.78, cosmopedia 1.83, math 1.91 this round; cumulative 2.78 / 2.83 / 2.91**; total EN 1.82 this round (2.82 cumulative) | A+B = 3,670,016,000 × source/2,307,246,540 (802.9/641.6/241.7 M) + C = 1,441,792,000 × source/1,499,835,100 (97.4/96.8/48.6 M); ÷ 504.77/403.36/151.92 M |
| 2 | data on disk “6.3 GB” | **≈7.3 GB** | pretrain_v2 5.63 + chat_pack_v13 1.66 (ids 1.10 + wcode 0.55) + val_pack 0.01 |
| 3 | gated capacity “2.1 M = 0.42 %” (B8a) | **2,098,176 = 0.416 %** incl. the 4×256 frozen gates; gradient-covered **502,081,720 = 99.584 %** | 504,179,896 − 2,097,152 − 1,024 |
| 4 | §2.4 central/pessimistic/optimistic from BC=4.326 B | with v2 BC=4.194 B: **2.788 / 3.072 / 2.48**; with B14 BC=4.063 B: **2.795 / 3.074 / 2.49** | heal-end central 2.998 etc.; Δ = BC×slope |
| 5 | §5.4 “passes 2.61” | 2.55 (v2), 2.495 (B14, report 2.50) | 3.1830/1.2472; 3.1119/1.2472 |
| 6 | ANCHOR “P0 ≈40 min, ¥5.59” | ✓ but must add the `revived_g1` step-0 eval (B9) — +~¥0.3 | 4.45 M tokens @ ~60–100 k tok/s ≈ 45–75 s |
| 7 | §7 non-training sum | 21.44 by printed rows, 21.45 by unrounded (acceptable); state the rounding | 1.50×13.97+0.49 = 21.445 |

## 4. Independent calculations for the X-table (v2 values, my re-derivation)

| # | quantity | v2 value | my re-derivation |
|---|---|---|---|
| X1/X2/X3 | 504,179,896 / 165,983,160 / 338,196,736 | ✓ | exact (§0 of r1; per-layer 23,800,854) |
| X8 | training tokens | 5,701,632,000 (87,000 steps) | 87,000×65,536 = 5,701,632,000 ✓; pretrain A+B+C 5,111,808,000 ✓ |
| X9 | passes | 2.55 zh / 1.82 EN | 3.18295 B/1.24720 B = 2.552; 1.92885 B/1.06004 B = 1.820 ✓ (per-source table wrong, §3.1) |
| X10 | ¥/1B, ¥/1k steps | 35.0370 / 38.5407 / 2.5258 | ✓ |
| X11 | plan total | 241.19 committed + 8.81 contingency = 250.00 | ✓; after B14 236.17 + 13.83 |
| X12 | tok/param | 11.31 nominal / 34.35 live / 48.44 new | 5.701632 B/504.18 M = 11.31 ✓; /165.98 M = 34.35 ✓; /117.70 M write-side = 48.44 ✓ |
| X13 | expected final | 2.78 [2.60, 3.02]; P(≤2.85) 0.55 | scenario math checks; my view after evidence: 2.75–2.90 central, P(≤2.85) ≈0.6–0.7 for a sane execution with the A/B gate |
| X14 | Δ_ctx | baseline +0.204; C-min ≥0.20; C-T1 ≥0.25 | baseline confirmed; C-T1 is the first defensible context criterion; protocol must be fixed (B10) |
| X15 | GLA | full +39.68 M (+7.87 %), not funded; variant 28,160/3,520 | ✓ re-derived: 20×(1,408×1,408 + 1,408 bias) = 20×1,983,872 = **39,677,440** ✓; variant 22×64×20 = 28,160 ✓; G=8 → 3,520 ✓ |

## 5. What I verified myself in this round (commands + observed output)

- `scripts/repair/verify_a_plan_surgery.py` on `logs/repair_v21_planner/revived`: non-zero at rest
  296,510,377 ✓ = v2 claim; identity on real CFE tokens fp32 CPU: `max|dlogits| = 0.000e+00`,
  `|dloss| = 0`; step-1 grads of the four L18/19 out/ffn2 768:1024 slabs = 0.0; `final_norm.gamma_new`
  grad 0.0063 ≠ 0; 3 AdamW steps → 504,179,895–504,179,896 non-zero.
- `scripts/repair/verify_a_slab_wake.py`: 5-step trace → `gamma_new[0:256]` 0 → 1e-4 → 2e-4 → 3e-4 →
  4e-4 → 5e-4; slab grad 0 at step 1, 2e-6…7.5e-6 from step 2 → B8.
- `scripts/repair/verify_a_mix.py`: v2 stage token sums, zh 54.056 %/83.156 %, passes 2.55/1.82,
  per-source EN passes (correction §3.1).
- Read: `retnet_hf/train.py::_preflight` (`<0.95 → SystemExit`), `scripts/eval_holdout.py` (default
  6-file glob, no probe flags), `scripts/repair/plan_surgery.py` (no manifest writer),
  `scripts/repair/plan_verify.py` (`--lr` exists, so the §8.1.1 lr=1e-6 fallback is executable),
  `scripts/repair/plan_build_data.py` (positional `mode` — runbook form works), `tests/` (no surgery
  tests), `tasks/plan_ddp2.json` (v21 peak LR 1.1e-4 — R1 peak 1.0e-4 is defensible).

## 6. What I could not verify

- CUDA exact identity behaviour (B15) — remote off; must be settled at P0.
- The Δ_ctx state-reset protocol (B10) — P1 does not exist yet.
- Effective eval/save overhead beyond the assumed 10 % — the P0.5 arms (1,500 steps + 1 eval + 1 save
  each) give a direct measurement; I recommend using them to re-derive the overhead before committing
  the full 5.7 B tokens (if overhead >13 %, trim D first; this is a cheap added gate).
- 3070 throughput / any GLA kernel — unmeasured, unchanged conclusion (GLA default NO-GO).
