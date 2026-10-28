# Long-context phase — one-page summary (PLAN_v2)

**Goal.** Take the just-repaired RetNet-0.5B (5-file held-out criterion **2.5209**, up from 3.5027) and
extend its usable context from **2 k to 16 k tokens**, on the **≈¥70** that remains after repair
(¥144.50 AutoDL balance, ¥13.97/h, **¥10 reserve untouched**).

**Why this track.** Chat/SFT was already done by the repair (0.328 B tokens). The thing still missing is
long-range memory, and it cannot be added by post-training: RetNet stores the past only through its
per-head decay `γ^Δ`, and at step 14 k only **9 of 440 heads** had γ ≥ 0.999 — a token 16 k back is
weighted ≈1e-7. Only training at 16 k can fix that.

**What v2 runs (funded, Tier 0).**
- **13,000 steps at 16 k = 0.852 B tokens** (65,536 tokens/step), ≈**2.8 h** of GPU time:
  A1 long-document stage (7,000) → A2 mixed-replay stage (4,500) → A3 chat tail (1,500, O2).
- **γ calibration first:** in P0, 1–2 heads per layer are extended to γ ≈0.9999–0.99995 (chosen by a
  step-0 cost gate ≤ +0.10 nat; C1 expected to win), then trained with fp32 γ.
- **Within-document data:** 353 M publishable-clean tokens (Wikimedia + Gutenberg only, O5), of which
  **166 M are in genuine ≥16 k-token documents**; every long-doc training window now starts at a
  document start (**90 % of A1 and 60 % of A2 windows are single-document** — the main review fix).
  The run sees the long-doc pool **2.81×** (≤4 epochs rule).
- **Γ control at the end:** the final weights are also evaluated with the calibrated γ reverted, so the
  report can separate "more tokens helped" from "γ calibration helped" (§8.1g).

**Budget (Tier 0).** Training **¥38.62** + non-training **¥19.28** (staging/build as GPU time, P0 rate
gate, γ matrix, 3 gate evals, export) = **¥57.90 committed**, **¥2.10 contingency**, **¥10.00 reserve**
= **¥70.00**. Tier 1 (+¥100) and Tier 2 (+¥250) are specified but **unfunded**; Tier 1 order a→b→c:
finish 16 k to ≈2.3 B, then a 0.3 B 32 k pilot, then chat restore (O6).

**What success looks like (pre-registered).** **T2 is the success criterion** (T1 stretch):
2 k criterion total ≤ C-end + 0.10; 16 k within-document long-tail loss ≤ −0.20 nat; needle accuracy at
16 k (120 items/depth, pooled primary endpoint) +0.10 absolute with a CI excluding 0. P(T2) 0.60–0.70,
P(T1) 0.35–0.45. **32 k is not trained** in Tier 0 — it gets a zero-shot probe only.

**Timeline.** Repair exports ≈01:40 → staging 15 min → first hour ≤**¥8** (rate gate + γ costs) →
baseline suite → **GO/NO-GO line** → run 03:00–05:50 → G4/export/shutdown ≈06:30. If the measured 16 k
rate is <1.05 it/s the plan falls back to an **8 k** run (0.95 B tokens, same money).

**Honest limitations.** The clean data pool supports ≈0.85 B tokens at 2.8 passes — that is the binding
quality limit; chat will degrade (the R2 chat export remains the product model, A3 is damage control);
whether 16 k retrieval emerges at 0.5 B parameters is uncertain. The deliverable is a measured
**`longctx_16k` export** plus an honest verdict, not a promise.
