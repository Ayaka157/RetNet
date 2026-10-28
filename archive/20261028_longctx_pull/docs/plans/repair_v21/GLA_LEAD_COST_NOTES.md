# GLA round — Lead cost notes (independent arithmetic, for judging the plan)

Written 2026-10-25 09:00. These are my own numbers; the plan must measure/replace them.

## 1. Gate parameter cost (20 layers, d_model=1408, H=22, kd=64)

| variant | per layer | total | % of 504,179,896 |
|---|---:|---:|---:|
| full `W_g: 1408→1408` + bias | 1,983,872 | 39,677,440 | 7.87 % |
| low-rank r=16, per-channel | 46,464 | 929,280 | 0.184 % |
| low-rank r=8, per-channel | 23,936 | 478,720 | 0.095 % |
| grouped G=8, low-rank r=8 | 12,848 | 256,960 | 0.051 % |
| grouped G=8, full `176→1408` | 248, - | 4,960,000 | 0.98 % |
| scalar input-dependent `1408→22` | 30,998 | 619,960 | 0.123 % |
| static per-channel (no input) | 1,408 | 28,160 | 0.0056 % |

The previous +39.7 M figure is the **full d→d** gate. A low-rank or grouped gate is 0.05–0.18 % —
the parameter cost is not the obstacle; the kernel is.

## 2. Adaptation cost (the dominant term)

At ¥38.5407/1B (10 % overhead included), post-repair tokens cost:

| tokens | ¥ (incl. 10 %) | + 2 evals ¥0.9 | leaves from ¥13.86 |
|---:|---:|---:|---:|
| 50 M | 2.12 | 3.0 | 10.9 |
| 100 M | 4.24 | 5.1 | 8.7 |
| 150 M | 6.36 | 7.3 | 6.6 |
| 200 M | 8.48 | 9.4 | 4.5 |
| 250 M | 10.60 | 11.5 | 2.4 |
| 300 M | 12.72 | 13.6 | 0.2 |

A kernel penalty multiplies the token line: +10 % adds 0.4–1.3; +25 % adds 0.5–3.2; +35 % adds
0.7–4.5 over 100–300 M. At 200 M even +35 % leaves ~¥1.7–2.5; at 250 M it does not.

## 3. What the lowest-cost design should look like

1. **Convert after the repair** (C-end checkpoint), function-preservingly: `b_g = log γ_h`, gate
   weights = 0, `max|Δlogits| ≤ 1e-4`. No step-0 loss cost.
2. **Early-stopping ladder**: gates-only 25–50 M at 1e-4, then unfreeze at 5e-6; checkpoint/evaluate
   at 50/100/150/200 M; stop at the first point where `Δ_marginal ≥+0.05` CFE / `+0.08` wiki and
   held-out ≤ pre +0.02. Expected spend is the first passing point (~¥4–7), not the maximum.
3. **Cheapest credible coverage**: all layers grouped G=8 / low-rank r=8 (0.26 M params) is only
   ~0.05 % of the model and gives full depth; last-4/8-layer GLA is cheaper in kernel time but is a
   partial-depth variant and should be labelled as such.
4. **Keep the non-GLA repaired checkpoint as the headline**; export the GLA checkpoint separately;
   adopt only if the gates pass; a failed pilot costs ≤¥9 and is reverted.
5. **Kernel measurement is mandatory**: measured step-time at seq 2048 on the 3070 for the chosen
   variant (all layers vs last-8 vs last-4), plus a conversion-identity test and a decode/prefill
   coverage statement.

## 5. S5 amendment and the real fit (added 09:15, after B's ledger)

The repair plan's S5 is ¥240 / 17.0 h. A same-instance GLA add-on after the repair would hit S5
before it runs, so the combined plan needs an explicit **S5 amendment**: combined stop at **¥248**
(hard cap ¥250), with the repair still stopping at its committed ¥236.14 and the GLA draw limited to
the remaining ~¥11.86. If the repair overruns to ¥241.19 (worst case), the GLA budget is ~¥8.8 →
50–100 M only. A separate short instance would add ~¥2 compile/start and avoid the S5 conflict; it is
the fallback if the repair overruns.

Fit with the **two independent measured** brackets (A/B, 3070 bf16, seq 2048, fwd+bwd, uncompiled
eager; both are upper bounds for the compiled 2-card batch-16 stack):

- A: baseline 301.5 ms; attention share 15.5 %; per-layer kernel G=1 +66.7 %, G=8 prototype +1050 %.
- B: baseline 312.6 ms; **G=1 all layers +14.7 %, last-8 +6.1 %, last-4 +3.2 %**; mask G=1 0.376 ms,
  G=8 2.878 ms (7.6×); G=8 has no production number (pure-PyTorch +35–60 %, FLOP lower bound +7 %).

| variant | 50 M | 100 M | 150 M |
|---|---:|---:|---:|
| G=1 last-4 (+3.2 %) | ¥7.5 | ¥9.5 | ¥11.5 |
| G=1 all (+14.7 %) | ¥7.7 | ¥9.9 | ¥12.1 |
| G=8 at +30 % (production, unmeasured) | ¥8.0 | ¥10.5 | ¥13.1 |
| G=8 at +60 % (pure-PyTorch estimate) | ¥8.6 | ¥11.7 | ¥15.0 |

The **lowest-cost credible point** is **G=1 at 100 M, ~¥9.5–9.9**, leaving ~¥4 of the contingency;
150 M only if 100 M shows a positive Δ_marginal trend (buffer ~¥1.8). G=8 at 100 M is ~¥10.5 **only if**
a production kernel is measured at +30 %; the current prototype is 10× and must not be called cheap.
The 50 M rungs are the early-stop floor.

The early-stopping ladder should be 50/100/150 M, not 200 M for G=8; stop at the first pass.

## 7. Round-1 consensus cost (added 09:30, after A/B r1)

Both reviewers independently rejected v1 for execution gaps but agreed on the corrected cost:

| rung | A corrected | B corrected | Lead working range |
|---|---:|---:|---:|
| 50 M | ¥5.5–6.5 | ¥5.9–6.4 | **≈¥6** |
| 100 M | ¥7.5–8.5 | ¥8.9–9.9 | **≈¥8–10** |
| 150 M | ¥9.5–11.0 | ¥11.1–12.4 | **≈¥10–12** (only if repair ≤¥234.7 + trend) |
| 150 M fail | ¥9.4–10.4 | — | report ≤¥10.5 |

The difference is the kernel carry (A 2–10 %, B ~14.7 % unladen); the plan must use a measured
on-target 100-step probe, not a hard-coded carry. **Default rungs 50/100 M; 50 M is the cost floor
(~¥6) and the first trend gate.** The 150 M rung violates the ¥248 combined stop at full repair
(236.14 + 11.1 = 247.2 is the only borderline case), so it is conditional on a repair underspend
≤¥234.7 and a positive 100 M trend.

G=8: the loop prototype is +1050 %/layer; A's corrected vectorized version is **+647 %/layer,
≈+97 % end-to-end at B=1** — still not a cheap default. A production kernel ≤1.3×/layer is the only
way a 100 M G=8 branch (≈¥10.5) makes sense, and it must be delivered and tested first.

The additional goal is **partially met** by GLA-S; full per-channel GLA is not the lowest-cost path.

## 8. Budget verdict to check against

- The plan must fit **within ¥13.86 contingency** without touching the main 85,000 steps; if it
  proposes cutting repair steps, it must state the held-out cost (1,000 steps = ¥2.5258) and why the
  cut is still the lowest total cost.
- A 0.3 B adaptation spends the entire contingency and leaves no safety; it should be rejected even
  if the kernel is free.
- The lowest-cost credible answer is **G=1 input-dependent scalar on last-4 or all layers, 100–150 M
  tokens, early stop**, total **¥8–10.5**, leaving **¥3–6** of the contingency. Full per-channel G=8
  is not affordable with the measured prototype kernel; it needs a production kernel and its own
  measurement before it can be recommended.
