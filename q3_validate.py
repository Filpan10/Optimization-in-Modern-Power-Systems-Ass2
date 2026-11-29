"""Question 3, step 3.2: validation of the stochastic model class SDPModel (limit cases and consistency checks).
Run:  python q3_validate.py [time_limit_per_solve=300]      -> prints PASS / FAIL, writes results/q3/validation_sdp.csv
 T1  N = 1, expected scenario, cap only            -> the cost of model C (372.1624)                      [limit case: one scenario = DP]
 T2  N = 1, expected scenario, budget balance      -> the DP with budget balance of Question 2 (372.1842)
 T3  N = 3 identical copies of the expected scenario, budget balance -> the same as T2                      [scenario replication]
 T4  N = 5 scenarios, cap only, risk-neutral:  (a) E[Z] >= mean wait-and-see cost (lower bound)
                                               (b) E[Z] <= cost of the deterministic prices evaluated on the same 5 scenarios (optimality)
                                               (c) the model's scenario costs equal the re-evaluation of the optimal prices (optimistic tie-break)
 T5  N = 5, cap only:  CVaR with lambda = 0 equals E;  chance constraint on the cap with eps = 1 equals E.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.scenarios import draw, scenario_community
from src.sdp_model import SDPModel
from src.stochastic import scenario_outcome

OUT = Path(__file__).resolve().parent / "results" / "q3"; OUT.mkdir(parents=True, exist_ok=True)
TL = float(sys.argv[1]) if len(sys.argv) > 1 else 300
com = load_community("base", day="d1")
rC = ContractModel(com, "C").solve()
rows = []


def check(name, value, target, tol, info=None, kind="eq"):
    ok = abs(value - target) <= tol if kind == "eq" else (value >= target - tol if kind == "ge" else value <= target + tol)
    gap = "" if info is None else f" (gap {info.get('gap', float('nan')):.2e}, status {info.get('status')})"
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.6f} vs {target:.6f}{gap}")
    rows.append(dict(test=name, value=value, target=target, tol=tol, kind=kind, ok=bool(ok)))


def solve(scens, x0=None, **kw):
    t0 = time.time()
    dp = SDPModel(com, scens, **kw)
    started = dp.warm_start_prices(x0 if x0 is not None else rC["lam"], time_limit=min(TL, 120))
    r, info = dp.run(time_limit=TL, regularise=True)
    info["wall"] = time.time() - t0; info["start"] = started; info["size"] = dp.size()
    print(f"    size {info['size']}, warm start {'found' if started else 'NOT found'}, {info['wall']:.0f}s")
    return dp, r, info


exp = [com]                                                      # the expected scenario (theta = 1) is the community itself
print("T1  N = 1, cap only (no BB, no IR) -> cost of C")
_, r, info = solve(exp, bb=False, ir=False)
check("T1 cost = C", r["cost"], rC["cost"], 1e-4, info)

print("T2  N = 1, budget balance -> DP + BB of Question 2")
_, r2, info = solve(exp, bb=True, ir=False)
check("T2 cost = DP+BB (Q2: 372.1842)", r2["cost"], 372.1842, 2e-3, info)
check("T2 budget = 0", r2["scen"][0]["budget"], 0.0, 1e-5, info)

print("T3  three identical scenarios, budget balance -> same as T2")
_, r3, info = solve([com, com, com], bb=True, ir=False)
check("T3 cost = T2 cost", r3["cost"], r2["cost"], 2e-3, info)

print("T4  N = 5 scenarios (seed 1), cap only, risk-neutral")
S5 = draw(5, seed=1); C5 = [scenario_community(com, s) for s in S5]
try:
    xa = pd.read_csv(OUT / "step1_prices.csv")["A: DP cap only"].to_numpy()      # the deterministic DP prices of Question 2 (cap only)
except Exception:
    xa = rC["lam"]
dp4, r4, info4 = solve(C5, x0=xa, bb=False, ir=False)                              # started from the deterministic prices
x4 = r4["x"]
check("T4a E[Z] >= mean wait-and-see", r4["cost"], float(np.mean(dp4.WS)), 1e-6, info4, kind="ge")
base = np.mean([scenario_outcome(cs, xa)[0]["cost"] for cs in C5])
check("T4b E[Z] <= cost of the deterministic prices on the same scenarios", r4["cost"], float(base), 1e-3, info4, kind="le")
re = np.array([scenario_outcome(cs, x4)[0]["cost"] for cs in C5])
check("T4c max |model Z_s - re-evaluated cost| = 0", float(np.max(np.abs(re - r4["Z"]))), 0.0, 1e-3, info4)
print(f"    in-sample E[Z] = {r4['cost']:.4f}; deterministic prices on the same scenarios: {base:.4f}; mean wait-and-see: {np.mean(dp4.WS):.4f}")

print("T5  N = 5, cap only: CVaR with lambda = 0 and chance constraint with eps = 1 equal the risk-neutral model")
_, r5, i5 = solve(C5, x0=x4, bb=False, ir=False, objective="CVaR", cvar_lambda=0.0)
# the two models are the same formulation, but both solves stop at the time limit: their incumbents may differ by up to the sum of the MIP gaps
check("T5a CVaR(lambda = 0) = E (within the MIP gaps)", r5["cost"], r4["cost"], 1e-3 + (i5["gap"] + info4["gap"]) * abs(r4["cost"]), i5)
print(f"    the true optimum lies between the best bound and the lower incumbent: incumbents {r5['cost']:.4f} (CVaR lambda=0) and {r4['cost']:.4f} (risk-neutral)")
_, r6, i6 = solve(C5, x0=x4, bb=False, ir=False, cc_cap=1.0)
check("T5b CC(eps = 1) = E (within the MIP gaps)", r6["cost"], r4["cost"], 1e-3 + (i6["gap"] + info4["gap"]) * abs(r4["cost"]), i6)

df = pd.DataFrame(rows); df.round(6).to_csv(OUT / "validation_sdp.csv", index=False)
print("\n", df.round(6).to_string(index=False)); print("\nall passed:", bool(df.ok.all()))