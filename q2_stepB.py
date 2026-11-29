"""Question 2, STEP B: the pricing problem DP as a MILP (KKT + SOS1), cap only (no budget balance, no IR).
Run:  python q2_stepB.py
Checks:  (i) member LPs re-solved at the posted x give J_i = dual objective D_i of the MILP;
         (ii) complementarity residual ~ 0;   (iii) MILP cost = cost of model C (372.16)."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.dp_model import DPModel
from src.pricing import member_at_prices

OUT = Path(__file__).resolve().parent / "results" / "q2"
OUT.mkdir(parents=True, exist_ok=True)

com = load_community("base", day="d1")
dp = DPModel(com)
rc = dp.C.solve()
print(f"model C cost: {rc['cost']:.4f}   SOS1 pairs in the MILP: {len(dp.sos)}   variables: {dp.m.NumVars}")

dp.warm_start(rc)
r1 = dp.solve(time_limit=600, gap=1e-6)
print(f"\nSTAGE 1  cost of DP (cap only): {r1['cost']:.4f}   MIP gap {dp.m.MIPGap:.2e}   status {dp.m.Status}")
r2 = dp.regularise(fix_dispatch=True, time_limit=120)
print(f"STAGE 2  cost kept: {r2['cost']:.4f}   sum|x - p| = {np.abs(r2['x'] - com.energy_price).sum():.3f}")

# ---------------- validation
x = r2["x"]
rows = []
for d in com.members:
    i = d.consumer_id
    lp = member_at_prices(d, x)
    mm = r2["members"][i]
    J_milp = mm["payment"] + mm["own"]
    rows.append(dict(member=i, J_LP=lp["J"], J_dispatch_MILP=J_milp, D_dual=mm["D"],
                     gap_best_response=J_milp - lp["J"], gap_strong_duality=mm["D"] - J_milp))
v = pd.DataFrame(rows).set_index("member")
pd.set_option("display.width", 200)
print("\n", v.round(5).to_string())
print(f"\nCHECK i   max |J_MILP - J_LP| = {v['gap_best_response'].abs().max():.2e}   (members' MILP dispatch is a best response at x)")
print(f"CHECK i'  max |D - J_MILP|    = {v['gap_strong_duality'].abs().max():.2e}   (strong duality: payments linearisation OK)")
print(f"CHECK ii  complementarity residual = {r2['comp_residual']:.2e}")
print(f"CHECK iii cost DP - cost C = {r2['cost'] - rc['cost']:.2e}   (cap only: DP recovers C)")
print(f"manager budget  sum x*q - G = {sum(mm['payment'] for mm in r2['members'].values()) - (r2['cost'] - sum(mm['own'] for mm in r2['members'].values())):.4f}   (congestion rent of C: 163.77)")

# ---------------- prices by hour
pimp, pexp = dp.pimp, dp.pexp
tab = pd.DataFrame(dict(hour=range(24), spot=com.energy_price, lo=pexp, hi=pimp + dp.C.alpha, lambda_C=rc["lam"], x_DP=x,
                        Pimp=r2["Pimp"], Pexp=r2["Pexp"], cap=dp.C.cap, e=r2["e"]))
print("\n", tab.round(3).to_string(index=False))
tab.round(5).to_csv(OUT / "stepB_prices.csv", index=False)
v.round(6).to_csv(OUT / "stepB_checks.csv")