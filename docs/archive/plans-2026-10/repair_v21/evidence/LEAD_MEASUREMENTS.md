# Lead measurements on the RTX 3070 (2026-10-25 01:20–01:40)

All commands were run locally on the free RTX 3070 8 GB. The paid remote is off. Treat these as
`[measured]`; re-run any of them if you need a different sample.

## 1. Evaluation path: fast chunkwise only

`tasks/v21_resume.json` has `"fast_chunkwise": true` → v21 training used
`RETNET_FAST_CHUNKWISE=1`. The reference `_chunkwise_retention` is bf16-broken
(`expected scalar type Float but found BFloat16`, reproduced 01:35). With
`$env:RETNET_FAST_CHUNKWISE='1'`, `scripts/eval_holdout.py` reproduces the documented numbers:

```
chinese_fineweb_edu_v2_val.npy  1,900,544 token  loss=3.8609
cosmopedia_val.npy                808,960 token  loss=2.8393
fineweb_edu_val.npy             1,077,248 token  loss=3.5005
open_web_math_val.npy             299,008 token  loss=2.7465
skypile_val.npy                 1,005,568 token  loss=3.9078
wikipedia_zh_val.npy              368,640 token  loss=3.7320

[lead_v21_base_fast] held-out weighted avg loss = 3.5773 (5,459,968 token)
```

The 5 criterion shards (exclude skypile) = **4,454,400 tokens**, weighted **3.5023** — exactly the
documented value. So the documented baseline *is* reproducible on main with the training path; the
only blocker is that the evaluator must set `RETNET_FAST_CHUNKWISE=1` (or the kernel must be fixed).

## 2. Revival surgery: exact step-0 identity, complete gradient coverage

Script: `scripts/repair/common_revive.py`; verifier: `scripts/repair/common_verify.py`.

Recipe applied to `v21_export` → `checkpoints/repair_probe/v21_revived2`:

* new output rows (write side) ← N(0, std of the live rows of the same tensor)
* new input columns (read side) stay exactly zero
* middle `gamma_new` = 1.0 only for channels with identically-zero residual input
  (layers 0–17: all 640; layers 18/19: only 384, i.e. dims 1024:1408)
* `final_norm.gamma_new` = 0 (the output gate that preserves logits)
* **`beta_new` preserved exactly** — layers 18/19 carry trained `beta_new[0:256]`
  (absmax 0.0287 / 0.2516 / 0.0412 / 0.2099); zeroing it breaks identity
* embedding new cols N(0, 0.02)

Result (`logs/repair_verify2.json`, CPU fp32, seq 128):

```
[orig]    loss=7.22622633
[revived] loss=7.22622633
[identity] max|Δlogits| = 0.000e+00   |Δloss| = 0.000e+00
[grad] step 1: zero-grad params = 72   (only the 82 growth-affine gates; expected)
[grad] step 2: zero-grad params = 0
[params] nonzero after 5 steps: 504,179,894 / 504,179,896 = 100.0000%
```

So the revival is *provably* function-preserving at step 0 and every parameter receives gradient
within 2 steps. The first attempt zeroed `beta_new` and failed with max|Δlogits| = 6.93 — the test
that catches this is part of the evidence.

## 3. Gamma / context dose–response (the important negative result)

Fixed sample: 3 windows × 5 criterion shards = 15 × 2048 = 30,720 tokens (sample loss ≈3.31,
easier than full val 3.50). `d_ctx = mean(L(last 256 | only last 256) − L(last 256 | full 2048))`.
`scripts/repair/common_gamma_sweep.py` → `logs/repair_gamma_sweep.json`.

| variant | loss | Δ vs base | d_ctx | by-pos slope |
|---|---:|---:|---:|---:|
| baseline (γ unchanged) | 3.3134 | — | **+0.2038** | −0.335 |
| all heads ×1.02 | 3.4906 | +0.177 | **−0.0512** | −0.097 |
| all heads ×1.05 | 3.6313 | +0.318 | −0.1602 | +0.002 |
| all heads ×1.10 | 3.8038 | +0.490 | −0.2818 | +0.121 |
| all heads ×1.20 | 4.2088 | +0.895 | −0.5565 | +0.413 |
| floor 0.90 (all heads) | 3.5914 | +0.278 | +0.1535 | −0.317 |
| floor 0.95 | 4.0359 | +0.723 | +0.0382 | −0.235 |
| floor 0.98 | 4.8136 | +1.500 | −0.1757 | −0.001 |
| top-4 heads → 0.98 | 3.3333 | +0.020 | +0.2009 | −0.328 |
| top-6 heads → 0.98 | 3.3718 | +0.058 | +0.1815 | −0.305 |
| top-8 heads → 0.98 | 3.4589 | +0.146 | +0.1480 | −0.284 |
| top-6 heads → 0.99 | 3.4193 | +0.106 | +0.1550 | −0.286 |
| 18/19 1024-gates on, γ unchanged | 3.5378 | +0.224 | +0.2063 | −0.310 |
| 18/19 1024-gates + γ×1.05 | 3.8715 | +0.558 | −0.1781 | +0.065 |

What this says:

1. **The current model already uses context beyond 256 tokens** (d_ctx +0.20), contrary to the
   "effective context ≈1 token" narrative. Any plan that claims baseline d_ctx = 0 is wrong.
2. **Raising γ is not free**: a 2 % raise costs +0.18 nat and *flips* d_ctx negative. A full
   design-formula reset costs +2.0 to +2.6 nat. The model's weights are adapted to short memory;
   longer memory adds noise until the weights are retrained.
3. **Selective extension is cheap at step 0**: extending the 4–6 longest heads per layer to 0.98
   costs only +0.02–0.06 nat and keeps d_ctx unchanged. Whether those heads then *learn* to use
   long context is an open question that needs a training experiment, not a γ reset.
4. **Turning on the layers 18/19 trained 1024-block costs +0.22 nat** and does not improve d_ctx.
   It is not a free win; it is part of the general retraining problem.

⇒ A credible context plan must be a **training curriculum** (small γ increases during training,
recovery measured), not a one-step γ overwrite. Budget a loss-recovery phase for every γ step.

## 4. What is still unmeasured

* Throughput of the revived model / any GLA kernel on the 3070 (only single-batch eval was timed).
* Whether a short fine-tune makes selective γ extension actually improve d_ctx.
* The loss trajectory after revival on real data (local short run is being set up).
* Fresh-data download bandwidth on the CPU instance.

## 5. Context: two metrics, and the 2k number is the marginal one (added 02:05)

The "+0.20 Δ_ctx" and "Δ_ctx ≈ 0" measurements are both right; they measure different things.
`scripts/repair/common_ctx_protocol.py` (3070, bf16 fast chunkwise, CFE val windows 0–1):

| window | full-tail 2048 | short 256 @ offset=1792, zero state | Δ_ablate | short @ offset=0 |
|---|---:|---:|---:|---:|
| 0 | 3.539826 | 3.788016 | **+0.248190** | 3.787574 |
| 1 | 3.256099 | 3.517920 | **+0.261822** | 3.513299 |

So context **does** help: with the state reset and the absolute offset kept, the 256-token pass is
~0.25 nat worse. That is the ablation metric (Lead +0.2038, planner +0.202…+0.239).

Reviewer B's state-carry sweep is the **marginal** metric, but the first version took the state from
`x[:256]` (the window start, 1536 tokens stale). The correct marginal probe uses the **256 tokens
immediately before the tail** (`x[cut-256:cut]`, offset `cut-256`) and compares them with the full
prefix state. Lead re-run, `scripts/repair/common_ctx_marginal.py`, cut=1792, CFE windows 0–2:

| window | full tail | ctx (1792 state) | marg (256-immediate state) | noctx | Δ_ablate | Δ_marginal |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3.5375 | 3.5392 | 3.5513 | 3.7862 | **+0.2470** | **+0.0121** |
| 1 | 3.2571 | 3.2578 | 3.2165 | 3.5171 | **+0.2593** | **−0.0413** |
| 2 | 4.8866 | 4.8878 | 4.9443 | 5.1305 | **+0.2427** | **+0.0565** |

So: context helps by **+0.24…+0.26** (ablation), but the extra 1536 tokens immediately before the
tail are worth **≈0** on average (+0.009 over 3 windows; range −0.041…+0.056). Effective context is
≈256 tokens, not 2048. Validation: full-tail vs state-carry 6.6e-4…1.7e-3 in bf16 (tolerance 5e-3).

Consequences for the plan:
1. Report both `Δ_ablate` (does context help at all; baseline +0.20–0.25) and `Δ_marginal`
   (does context beyond 256 help; baseline ≈0.00, CFE −0.013 / wiki +0.018) at every gate.
2. The 2k goal must target `Δ_marginal` (e.g. ≥ +0.05 CFE / ≥ +0.08 wiki), not the ablation alone;
   C-min/C-T1 defined on the ablation are not a 2k claim.
3. The γ1/γ2/new-head mechanisms should be judged on `Δ_marginal`; a +0.25 ablation target can be
   met by improving local context, which is not the user's 2k goal.

This is a cross-validation correction, not a disagreement: A/Lead measured the ablation, B measured
the marginal. The final result table must state both.
