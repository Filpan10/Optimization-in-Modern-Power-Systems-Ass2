"""Question 2, STEP A: the members as price takers, tested at the internal prices x = lambda^C of model C.
Run:  python q2_stepA.py
Test 1: C's dispatch of every member is optimal for its LP at x = lambda^C  (J_i(x) = cost of C's dispatch at x).
Test 2: if a member's LP returns a DIFFERENT dispatch (ties), report it: these are the indifferent members."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.pricing import member_at_prices, price_bounds

com = load_community("base", day="d1")
C = ContractModel(com, "C")
rc = C.solve()
x = rc["lam"]
lo, hi = price_bounds(C)
print(f"cost of C: {rc['cost']:.4f}   (expected 372.16)")
print(f"lambda^C inside the price bounds [lo, hi]: {bool(np.all(x >= lo - 1e-7) and np.all(x <= hi + 1e-7))}")

rows = []
W_ties = 0.0
Pimp_sum = np.zeros(24)
for d in com.members:
    r = member_at_prices(d, x)
    mc = rc["members"][d.consumer_id]
    J_C = float(np.dot(x, mc["q"]) + mc["own"])           # cost of C's dispatch evaluated at the price x
    rows.append(dict(member=d.consumer_id, J_LP=r["J"], J_Cdispatch=J_C, gap=J_C - r["J"],
                     max_dq=float(np.abs(r["q"] - mc["q"]).max()), own_LP=r["own"], own_C=mc["own"]))
    W_ties += r["own"]
    Pimp_sum += r["q"]
df = pd.DataFrame(rows).set_index("member")
pd.set_option("display.width", 200)
print(df.round(4).to_string())
print(f"\nTEST 1  max gap J_Cdispatch - J_LP = {df['gap'].abs().max():.2e}   (must be ~0: C's dispatch is a best response)")
print(f"TEST 2  members whose LP picks a different dispatch than C (max |dq| > 1e-6): {list(df.index[df['max_dq'] > 1e-6])}")

# welfare if every member picks the dispatch of its own LP (what a real follower might do at x = lambda^C)
pimp, pexp = C.prices()
Q = Pimp_sum
Pi = np.maximum(Q, 0); Pe = np.maximum(-Q, 0)
e = np.maximum(Pi - C.cap, 0)
G = float(np.dot(pimp, Pi) - np.dot(pexp, Pe) + C.alpha * e.sum())
cost_LP = df["own_LP"].sum() + G
print(f"\ncost of the community if members pick their own LP solutions at x = lambda^C: {cost_LP:.4f}  vs C: {rc['cost']:.4f}")
print("  (a difference > 0 means ties: the optimistic rule of the MILP picks C's dispatch, a pessimistic follower might not)")
OUT = Path(__file__).resolve().parent / "results" / "q2"
OUT.mkdir(parents=True, exist_ok=True)
df.round(6).to_csv(OUT / "stepA_members.csv")