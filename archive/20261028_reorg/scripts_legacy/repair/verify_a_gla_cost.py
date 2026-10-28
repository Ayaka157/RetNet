"""Reviewer A — independent GLA parameter / budget arithmetic (no GPU needed).

Re-derives every parameter variant, the token/¥ cost of each insertion point, and the
early-stopping ladder costs, so the plan's tables can be checked line by line.

Run: python scripts/repair/verify_a_gla_cost.py
"""
from __future__ import annotations

import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

D = 1408                 # d_model
H = 22                   # heads
KD = D // H              # 64 key-channel dims per head
LAYERS = 20
TOTAL = 504_179_896

YEN_PER_1B = 38.5407     # incl. 10 % overhead
YEN_PER_1K_STEPS = 2.5258
TOK_PER_STEP = 2 * 16 * 2048     # 65,536 (repair training step)
CONTINGENCY = 13.86
HARD = 250.00
COMMITTED = 236.14

print("=== C2 parameter table (my re-derivation) ===")
rows = []


def add(name, per_layer, input_dependent: bool, note=""):
    total = per_layer * LAYERS
    rows.append((name, per_layer, total, 100 * total / TOTAL, input_dependent, note))


add("full per-channel W_g: d->H*kd (+bias)", D * D + D, True, "charter's 39.7 M / +7.87 %")
add("low-rank r=4 (W1 d->r, W2 r->H*kd, bias/layer)", 2 * D * 4 + D, True, "")
add("low-rank r=8", 2 * D * 8 + D, True, "")
add("low-rank r=16", 2 * D * 16 + D, True, "")
add("low-rank r=8, grouped output H*G, G=8", D * 8 + 8 * (H * 8) + H * 8, True,
    "lead's ~0.25 M variant")
add("input-dependent per-head scalar W_g: d->H (+bias)", D * H + H, True, "cheapest genuine")
add("grouped G=8 input-dependent W_g: d->H*G (+bias)", D * (H * 8) + H * 8, True, "")
add("grouped G=4 input-dependent W_g: d->H*G (+bias)", D * (H * 4) + H * 4, True, "")
add("full per-channel baseline b_g only (static per channel)", H * KD, False,
    "= 1408/layer, input-INDEPENDENT")
add("grouped G=8 static bias only", H * 8, False, "input-INDEPENDENT")
add("per-head static bias only", H, False, "= current scalar gamma, input-INDEPENDENT")

print(f"{'variant':60s} {'per-layer':>10s} {'total':>12s} {'%504M':>8s} {'input-dep':>9s}")
for name, pl, tot, pct, idep, note in rows:
    print(f"{name:60s} {pl:10,d} {tot:12,d} {pct:8.4f} {str(idep):>9s}  {note}")

print("\n=== C5 budget arithmetic ===")
print(f"contingency = {CONTINGENCY:.2f} CNY ; committed = {COMMITTED:.2f} ; hard = {HARD:.2f}")

def tokens_for(yen: float) -> float:
    return yen / YEN_PER_1B * 1e9

def yen_for(tokens: float, kernel_penalty: float = 0.0) -> float:
    return tokens / 1e9 * YEN_PER_1B * (1.0 + kernel_penalty)

print("\npost-repair adaptation tokens bought by contingency (kernel penalty p):")
for p in (0.0, 0.05, 0.10, 0.20, 0.35):
    print(f"  p={p:4.0%}: {tokens_for(CONTINGENCY - 1.5):,.0f} tok (after ~1.5 eval/conv) -> "
          f"{tokens_for(CONTINGENCY - 1.5)*(1.0/(1.0+p))/TOK_PER_STEP:,.0f} steps at "
          f"¥38.5407*(1+p) = {YEN_PER_1B*(1+p):.2f}/1B; "
          f"0.3B would cost {yen_for(0.3e9, p):.2f}")

print("\nearly-stopping ladder (adaptation only, no kernel penalty; +1 held-out eval per rung):")
EVAL_YEN = 0.7    # ~4.45M criterion tokens + ctx probes + load/restart, [derived range 0.3-1.0]
ladder = [(0.05, []), (0.10, []), (0.15, []), (0.20, []), (0.25, []), (0.30, [])]
for i, (bk, _) in enumerate(ladder):
    tok = bk * 1e9
    print(f"  stop@{bk:.2f}B: tokens ¥{yen_for(tok):.2f} + {(i+1)*EVAL_YEN:.2f} evals"
          f" = ¥{yen_for(tok) + (i+1)*EVAL_YEN:.2f} cumulative")

print("\n=== in-run hybrid kernel tax (extra cost = p_eff * 214.69) ===")
step_cost = 214.69
for p in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
    print(f"  p_eff={p:5.2%}: +¥{step_cost*p:5.2f}  "
          f"(fits contingency {'YES' if step_cost*p <= CONTINGENCY else 'NO'})")

print("\n=== where the money comes from ===")
print(f"  (a) contingency                     {CONTINGENCY:6.2f}")
print(f"  (b) trim repair B by 2,000 steps    {2000*YEN_PER_1K_STEPS/1000:6.2f} "
      f"(= {2000*TOK_PER_STEP/1e9:.3f} B tokens; main-loss impact ~ "
      f"0.131B*0.05 = {0.131*0.05:.3f} nat at late slope 0.05/B)")
print(f"  (c) trim chat D 5,000 -> 2,000      {3000*YEN_PER_1K_STEPS/1000:6.2f} "
      f"(chat-val risk)")
print(f"  (d) contingency + trim B 1,000      {CONTINGENCY + 1000*YEN_PER_1K_STEPS/1000:6.2f}")
print(f"  (e) contingency + trim B 2,000      {CONTINGENCY + 2000*YEN_PER_1K_STEPS/1000:6.2f}")
