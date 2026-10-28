"""Reviewer A — independent budget / token / scaling arithmetic for the repair plan.

All inputs are [measured] in the repo except the explicit assumptions, which are marked.
Run:  python scripts/repair/verify_a_budget.py
"""
from __future__ import annotations

import json

# ---------------- X10 cost model ----------------
RATE = 13.97                      # CNY/h, 2x RTX PRO 6000 [AGENTS.md]
IT_S = 1.69                       # it/s measured, v21 DDP2 [docs/31 line 38]
TOK_STEP = 2 * 16 * 2048          # 65,536 token/step [tasks/v21_resume.json]
TOK_S = IT_S * TOK_STEP           # 110,755.84
PARAMS = 504_179_896              # [measured]
LIVE = 165_983_160                # [measured]
DEAD = PARAMS - LIVE              # 338,196,736

pure_per_1b = RATE * 1e9 / (TOK_S * 3600)
over_per_1b = pure_per_1b * 1.1
steps_1000 = 1000 * TOK_STEP
yen_1000_steps = RATE * steps_1000 / TOK_S / 3600 * 1.1
yen_1000_steps_norecomp = RATE * steps_1000 / TOK_S / 3600

budget = 250.0
hours_total = budget / RATE
train_hours = hours_total / 1.1
train_tokens_incl_overhead = budget / over_per_1b * 1e9   # tokens you can actually train with
bare_compute_hours = train_tokens_incl_overhead / TOK_S / 3600

print("=== X10 cost model, re-derived ===")
print(f"tok/s               = {IT_S} * {TOK_STEP} = {TOK_S:,.2f}")
print(f"pure  CNY/1B tokens = 13.97 * 1e9 /({TOK_S:,.2f}*3600) = {pure_per_1b:.4f}")
print(f"+10% CNY/1B tokens  = {over_per_1b:.4f}   (BRIEF says 35.28 / 38.81)")
print(f"1,000 steps tokens  = {steps_1000:,}")
print(f"1,000 steps CNY     = {yen_1000_steps:.4f} incl 1.1x   (plain {yen_1000_steps_norecomp:.4f})")
print(f"CNY250 -> wall h    = {hours_total:.4f}  ; training h = {train_hours:.4f}"
      f" ; overhead h = {hours_total - train_hours:.4f}")
print(f"CNY250 -> train tok = {train_tokens_incl_overhead/1e9:.4f} B "
      f"({train_tokens_incl_overhead/PARAMS:.3f} tok/param nominal)")

# ---------------- X12 tokens per parameter ----------------
print("\n=== X12 tokens per parameter ===")
for budget_b in (5.0, 5.5, 6.0, 6.49):
    print(f"{budget_b:4.2f}B tokens: nominal {budget_b*1e9/PARAMS:.2f} tok/param ; "
          f"live {budget_b*1e9/LIVE:.2f} tok/live-param ; "
          f"dead-new {budget_b*1e9/DEAD:.2f} tok/new-param ; "
          f"CNY {budget_b*over_per_1b:.1f}")

# Chinchilla-style from-scratch comparison at fixed CNY250 (6000 FLOP/token/param)
print("\n=== fixed-CNY250 from-scratch scaling what-if (assumption, Chinchilla fit) ===")
A, B = 406.4, 410.7
alpha, beta = 0.34, 0.28
E = 1.69
flops = 6 * PARAMS * train_tokens_incl_overhead
for name, n, d in [
    ("504M revive", PARAMS, train_tokens_incl_overhead),
    ("166M shrunk (same FLOPS)", LIVE, flops / (6 * LIVE)),
]:
    loss = E + A / n**alpha + B / d**beta
    print(f"{name:28s} N={n/1e6:7.1f}M D={d/1e9:6.2f}B tok  "
          f"({d/n:.1f} tok/param)  predicted L={loss:.3f}")
print(f"(common FLOPs = {flops/1e18:.3f}e18 ; Chinchilla constants are a coarse "
      f"vocab-50k fit, treat deltas as indicative only)")

# ---------------- X13 loss-slope evidence ----------------
print("\n=== X13 held-out trajectory (logs/holdout_eval.jsonl) ===")
rows = [
    ("ep3", 0, 3.6286524007512235, "start"),
    ("v21 step15000", 15000, 2.8665929295550816, "stage0"),
    ("v21 step17500", 17500, 2.847053066122121, "stage0"),
    ("v21 final", 159857, 3.502287580007794, "after code/math"),
]
prev = None
for name, step, loss, phase in rows:
    tok = step * TOK_STEP
    d = "" if prev is None else f"  dL/tok={ (loss-prev[1])/((tok-prev[0])/1e9):+.4f}/B"
    print(f"{name:15s} step={step:6d} tok={tok/1e9:6.3f}B L={loss:.4f}{d}")
    prev = (tok, loss)
need = 3.502287580007794 - 3.2659
print(f"\ncriterion 3.2659 needs dL = -{need:.4f} from v21_export; "
      f"criterion/ep3 = {3.2659/3.6286524007512235:.4f}")
print(f"v21 stage0 recovered {3.6286524007512235-2.847053066122121:.4f} nat in "
      f"{(17500*TOK_STEP)/1e9:.3f}B tokens = "
      f"{(3.6286524007512235-2.847053066122121)/((17500*TOK_STEP)/1e9):.3f} nat/B")
print(f"to reach 3.2659 from 3.5023 at the measured stage0 slope "
      f"{(3.6286524007512235-2.847053066122121)/((17500*TOK_STEP)/1e9):.3f} nat/B "
      f"needs {need/((3.6286524007512235-2.847053066122121)/((17500*TOK_STEP)/1e9)):.3f}B tokens "
      f"(assumes slope carries over; it should be worse on a 2nd pass)")

# ---------------- eval cost ----------------
print("\n=== eval cost ===")
VAL = 4_454_400
for eval_tok_s in (40_000, 60_000, 100_000, 200_000):
    sec = VAL / eval_tok_s
    print(f"eval throughput {eval_tok_s:7,d} tok/s -> {sec:6.1f} s/eval = "
          f"CNY {sec/3600*RATE:.3f}/eval")
for n_eval in (25, 50, 100):
    for eval_tok_s in (60_000, 100_000):
        sec = n_eval * VAL / eval_tok_s / 3600 * RATE
        print(f"  {n_eval} evals @ {eval_tok_s:,} tok/s = {sec:.2f} CNY "
              f"({sec/budget*100:.1f}% of CNY250)")

# ---------------- data repetition ----------------
print("\n=== data passes (from REVIEW_A_data.json) ===")
d = json.load(open("docs/plans/repair_v21/REVIEW_A_data.json"))
zh = d["chinese_train_tokens"]
print(f"zh unique={zh/1e9:.4f}B  non-skypile={d['non_skypile_train_tokens']/1e9:.4f}B")
for tok_b, share in ((5.0, 0.55), (6.0, 0.55), (6.0, 0.60), (6.49, 0.55)):
    print(f"mix {tok_b}B @ zh {share:.0%}: zh={tok_b*share:.2f}B -> "
          f"{tok_b*share*1e9/zh:.2f} passes over local zh; "
          f"cumulative after v21 stage0 (1.0 prior pass) ~ "
          f"{1.0 + tok_b*share*1e9/zh:.2f}")
