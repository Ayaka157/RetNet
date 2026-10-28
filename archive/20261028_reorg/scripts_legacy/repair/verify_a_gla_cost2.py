"""Reviewer A — post-D insertion cost model for the GLA-S ladder (Lead decisions 09:20-09:25).

Rules audited:
  * combined S5 = 248.0 ; repair committed 236.14 ; gla_draw_cap = 248 - repair_spend_at_C_end
  * insertion = post-D on the C-end export (repair plan unchanged); GLA export is heldout-only
  * fixed cost ~1.5-2.5 (one GLA compile, conversion/identity, export only if adopted)
  * rungs 50/100/150 M cumulative; 150 M only if repair<=234.7 and 100 M trend positive
  * 50 M trend gate; GC3 is delta vs C-end (>=+0.02 CFE/wiki)
  * expected spend ~6
"""
from __future__ import annotations

import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

YEN_1B = 38.5407          # incl 10 % overhead
YEN_1K = 2.5258
TOK_STEP = 2 * 16 * 2048  # 65,536
CAP_FULL = 248.0 - 236.14
print(f"gla_draw_cap at full repair = {CAP_FULL:.2f}")

def rung_cost(M: float, p: float, fixed=(1.5, 2.5), rung_index: int = 1,
              adopt: bool = False) -> tuple[float, float]:
    """itemized: fixed + tokens*(1+p) + in-run evals + ctx probes + export(if adopt)."""
    tok = M * 1e6
    tokens = tok / 1e9 * YEN_1B * (1 + p)
    evals = rung_index * 0.35          # 1 eval per 750 steps; ~¥0.35 each incl. eval overhead
    probes = rung_index * 0.85         # 1 ctx-ablation probe per rung
    export = 0.35 if adopt else 0.0
    lo = fixed[0] + tokens * (1 + 0.02 / 2) + evals + probes + export
    hi = fixed[1] + tokens * 1.05 + evals + probes + export
    return lo, hi

print("\ncorrected post-D ladder (p=2-10 %, itemized):")
for M, idx in ((50, 1), (100, 2), (150, 3)):
    lo, hi = rung_cost(M, 0.06, rung_index=idx)
    print(f"  {M:3d} M: ¥{lo:4.1f}-{hi:4.1f}  (cap {CAP_FULL:.2f}: "
          f"{'fits' if hi <= CAP_FULL else 'NEEDS repair spend <=234.7'})")

print("\n  suggested values per Lead: 50M 5.9-6.4 | 100M 8.9-9.9 | 150M 11.1-12.4")

# expected spend under a simple success/stop model
print("\nexpected spend with 50 M trend gate:")
for p_stop1, p_pass1, cost_stop1, cost_pass1 in (
        (0.65, 0.15, 6.2, 7.0),
        (0.60, 0.20, 6.2, 7.5),
        (0.55, 0.25, 6.2, 8.0)):
    # remaining mass continues one rung then stops/passes roughly at 100 M
    rem = 1 - p_stop1 - p_pass1
    exp = p_stop1 * cost_stop1 + p_pass1 * cost_pass1 + rem * 10.0
    print(f"  P(stop@50M)={p_stop1:.2f} P(pass@50M)={p_pass1:.2f} -> E[spend]≈¥{exp:.1f}")

print("\nfixed-cost line checks:")
for fixed in ((1.5, 2.5), (2.0, 3.0)):
    print(f"  fixed {fixed}: 50M ≈ ¥{rung_cost(50,0.06,fixed=fixed, rung_index=1)[0]:.1f}-"
          f"{rung_cost(50,0.06,fixed=fixed, rung_index=1)[1]:.1f}")
