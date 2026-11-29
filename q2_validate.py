"""Question 2: validation of the variants and of the model (Table 12 items).
Run:  python q2_validate.py        (about 3-6 minutes)
 A  limit case: no cap, no discount, no penalty -> DP = model C with the same terms (equivalence with C)
 B  variants: re-solve every member's LP at the posted prices (per-consumer for V4) -> best response, strong duality, BB identity, IR
 C  options never used so far: hard cap, IR against model I
 D  indifferent member-hours at the dual prices of C (non-uniqueness of the best response)"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.dp_model import DPModel
from src.pricing import member_at_prices, indifferent_hours

OUT = Path(__file__).resolve().parent / "results" / "q2"
OUT.mkdir(parents=True, exist_ok=True)
com = load_community("base", day="d1")
rC = ContractModel(com, "C").solve()
rep = []


def check(dp, r, label):
    """Best response and strong duality of every member at the posted prices; BB identity; IR."""
    gaps, sd, ir = [], [], []
    for d in com.members:
        i = d.consumer_id
        lp = member_at_prices(d, r["xi"][i])
        m = r["members"][i]
        J = m["payment"] + m["own"]
        gaps.append(abs(J - lp["J"])); sd.append(abs(m["D"] - J))
        if dp.ir:
            ir.append(m["D"] - dp.K[i] - m["s"])                    # <= 0 if IR(+relaxation) holds
    row = dict(check=label, cost=r["cost"], budget=r["budget"], max_best_response_gap=max(gaps), max_strong_duality_gap=max(sd),
               max_IR_residual=(max(ir) if ir else np.nan), comp_residual=r["comp_residual"])
    rep.append(row)
    print(f"{label:46s} cost={r['cost']:.4f} budget={r['budget']:.2e} best-response gap={max(gaps):.1e} strong-duality gap={max(sd):.1e} "
          f"IR residual={row['max_IR_residual']:.1e}")


# ---- A: limit case
big = np.full(24, 1e3)
dpA = DPModel(com, beta=0.0, alpha=0.0, cap=big, dual_ub=30.0)
dpA.warm_start(ContractModel(com, "C", beta=0.0, alpha=0.0, cap=big).solve())
rA = dpA.solve(time_limit=120, verbose=0)
cA = ContractModel(com, "C", beta=0.0, alpha=0.0, cap=big).solve()["cost"]
cR = ContractModel(com, "R").solve()["cost"]
print(f"A  limit case (no cap, beta=0, alpha=0): DP cost {rA['cost']:.4f}  C cost {cA:.4f}  diff {rA['cost'] - cA:.1e}   (R = {cR:.4f}: netting of the community)")
rep.append(dict(check="A limit case DP - C (no cap, beta=0)", cost=rA["cost"], budget=rA["budget"], max_best_response_gap=abs(rA["cost"] - cA)))

# ---- B: variants (fast ones + BB with a short limit)
dpB = DPModel(com, bb=True, dual_ub=30.0); dpB.warm_start(rC)
rB, _ = dpB.solve_lex(time_limit=60, verbose=0)
check(dpB, rB, "B1 +BB uniform (60 s)")
dp4 = DPModel(com, bb=True, ir="R", relax_ir=True, discriminate=True, dual_ub=30.0); dp4.warm_start_result(rB)
r4, i4 = dp4.solve_lex(time_limit=120, verbose=0)
check(dp4, r4, "B2 +BB+IR(R) per-consumer prices")
dp2 = DPModel(com, ir="R", relax_ir=True, dual_ub=30.0); dp2.fix_dispatch_to(rC)
r2, _ = dp2.solve_lex(time_limit=60, verbose=0)
check(dp2, r2, "B3 IR only, C's dispatch (uniform)")

# ---- C: options never used
dpH = DPModel(com, hard_cap=True, dual_ub=30.0); dpH.warm_start(rC)
rH = dpH.solve(time_limit=120, verbose=0)
print(f"C1 hard cap: cost {rH['cost']:.4f}  max exceedance {rH['e'].max():.1e} (C: {rC['cost']:.4f}; C never exceeds the cap)")
rep.append(dict(check="C1 hard cap", cost=rH["cost"], budget=rH["budget"], comp_residual=rH["comp_residual"]))
dpI = DPModel(com, ir="I", relax_ir=True, dual_ub=30.0); dpI.fix_dispatch_to(rC)
rI, iI = dpI.solve_lex(time_limit=60, verbose=0)
print(f"C2 IR against model I (C's dispatch, uniform): total violation {iI['s_star']:.3f}  blocking: {[i for i, m in rI['members'].items() if m['s'] > 1e-6]}")
rep.append(dict(check="C2 IR vs model I, C's dispatch", cost=rI["cost"], budget=rI["budget"], max_IR_residual=iI["s_star"]))

# ---- D: indifferent member-hours at the dual prices of C
lam = rC["lam"]
rows = []
for d in com.members:
    rng = indifferent_hours(d, lam)
    rows.append(dict(member=d.consumer_id, indifferent_hours=int((rng > 1e-6).sum()), max_range_kWh=float(rng.max()), **{f"h{t}": float(rng[t]) for t in range(24)}))
dfD = pd.DataFrame(rows).set_index("member")
print(f"\nD  indifferent member-hours at the dual prices of C: {int(dfD['indifferent_hours'].sum())} of {16 * 24}")
print(dfD[["indifferent_hours", "max_range_kWh"]].round(3).to_string())
hours = (dfD[[f"h{t}" for t in range(24)]] > 1e-6).sum()
print("members indifferent in hour t:", hours.to_numpy().tolist())
dfD.round(5).to_csv(OUT / "indifference_member_hours.csv")
pd.DataFrame(rep).round(8).to_csv(OUT / "validation_variants.csv", index=False)