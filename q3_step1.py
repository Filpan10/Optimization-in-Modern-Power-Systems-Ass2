"""Question 3, STEP 1 (suggested step 1 of the assignment): how do uncertain members respond to the prices of Question 2?
No stochastic model yet. The posted prices come from the deterministic baseline (theta = 1) and are tested on scenarios of the preferences:
  prices A: the prices of DP with the cap only (regularised, Question 2 step 1)       prices B: the dual prices lambda^C of model C
For every scenario s: the members answer the prices (optimistic tie-breaking), and we record the cost, the wait-and-see cost (model C
knowing theta), the manager's budget, the individual-rationality violations and the cap exceedance.
prices C: the prices of DP with cap + budget balance (Question 2 step 2; one MILP, time limit 300 s)
Run:  python q3_step1.py [n_scenarios=100] [seed=100] [time_limit_BB=300]   -> results/q3/step1_*.csv   (about 10-15 minutes)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.dp_model import DPModel
from src.scenarios import draw, scenario_community
from src.stochastic import scenario_outcome

OUT = Path(__file__).resolve().parent / "results" / "q3"
OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 100
TL_BB = float(sys.argv[3]) if len(sys.argv) > 3 else 300


def cvar(v, a=0.95):
    v = np.sort(np.asarray(v))[::-1]; k = max(1, int(np.ceil((1 - a) * len(v))))
    return float(v[:k].mean())


com = load_community("base", day="d1")
rC = ContractModel(com, "C").solve()
dp = DPModel(com, dual_ub=30.0); dp.warm_start(rC)
rA, _ = dp.solve_lex(time_limit=120, verbose=0)
dpb = DPModel(com, dual_ub=30.0, bb=True); dpb.warm_start(rC)
rBB, ibb = dpb.solve_lex(time_limit=TL_BB, verbose=0)
print(f"DP + budget balance: cost = {rBB['cost']:.4f} (loss vs C {rBB['cost'] - rC['cost']:.4f}), budget = {rBB['budget']:.4f}, gap {ibb.get('gap2')}")
PRICES = {"A: DP cap only": np.asarray(rA["x"], float), "B: duals of C": np.asarray(rC["lam"], float), "C: DP cap + BB": np.asarray(rBB["x"], float)}
pd.DataFrame({k: v for k, v in PRICES.items()}).round(6).to_csv(OUT / "step1_prices.csv", index_label="hour")
print(f"deterministic baseline: cost C = {rC['cost']:.4f}; prices A cost = {rA['cost']:.4f}, budget = {rA['budget']:.2f}")

scen = draw(N, SEED)                                                   # the same scenarios for both price vectors
th = np.array([[s["theta"]["profile"][d.consumer_id] for d in com.members] for s in scen])
print(f"{N} joint scenarios, seed {SEED}: theta in [{th.min():.3f}, {th.max():.3f}], mean {th.mean():.4f}, std {th.std():.4f}")

# validation of the evaluation at theta = 1: the baseline scenario must give back the deterministic numbers
for name, x in PRICES.items():
    row0, r0, _, _ = scenario_outcome(com, x)
    print(f"  check theta = 1, {name}: cost {row0['cost']:.4f} (C: {rC['cost']:.4f}), budget {row0['budget']:.2f}, exceedance {row0['exceed_kWh']:.4f}")

rows, mrows, imp = [], [], []
t0 = time.time()
for k, s in enumerate(scen):
    cs = scenario_community(com, s)
    for name, x in PRICES.items():
        row, r, viol, kR = scenario_outcome(cs, x)
        row["shifted_kWh"] = float(sum(np.abs(m["l"] - d.reference_load).sum() for m, d in zip(r["members"].values(), cs.members)))
        rows.append(dict(prices=name, scenario=s["id"], mean_theta=float(th[k].mean()), **row))
        imp.append(dict(prices=name, scenario=s["id"], **{f"h{t}": float(r["Pimp"][t] - r["Pexp"][t]) for t in range(24)}))
        for (i, m), dd in zip(r["members"].items(), cs.members):
            mrows.append(dict(prices=name, scenario=s["id"], member=i, theta=s["theta"]["profile"][i], J=m["J"], K_R=kR[i], gain_vs_R=kR[i] - m["J"],
                              viol=viol[i], payment=m["payment"], own=m["own"], shifted=float(np.abs(m["l"] - dd.reference_load).sum())))
    if (k + 1) % 20 == 0:
        print(f"  {k + 1}/{N} scenarios ({time.time() - t0:.0f}s)")

df = pd.DataFrame(rows); mem = pd.DataFrame(mrows); ip = pd.DataFrame(imp)
df.round(6).to_csv(OUT / "step1_scenarios.csv", index=False)
mem.round(6).to_csv(OUT / "step1_members.csv", index=False)
ip.round(6).to_csv(OUT / "step1_net_import.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for name in PRICES:
    d = df[df.prices == name]
    print(f"\n=== posted prices {name}:  distribution over {N} scenarios (DKK/day, kWh) ===")
    desc = pd.DataFrame({c: [d[c].mean(), d[c].std(), d[c].min(), d[c].quantile(.05), d[c].median(), d[c].quantile(.95), d[c].max(), cvar(d[c])]
                         for c in ("cost", "ws_cost", "regret", "budget", "exceed_kWh", "hours_above", "peak_kW", "shifted_kWh", "n_IR_viol", "sum_IR_viol", "max_IR_viol")},
                        index=["mean", "std", "min", "q05", "median", "q95", "max", "CVaR95"])
    print(desc.round(3).to_string())
    print(f"scenarios with cap exceedance: {(d.exceed_kWh > 1e-6).mean():.0%};  with budget deficit (budget < 0): {(d.budget < -1e-6).mean():.0%};"
          f"  with at least one member worse off than alone: {(d.n_IR_viol > 0).mean():.0%}")
    print("correlation with the community's daily minimum energy:",
          {c: round(float(np.corrcoef(d["Emin_kWh"], d[c])[0, 1]), 2) for c in ("cost", "exceed_kWh", "budget", "sum_IR_viol")})
    worst = d.sort_values("cost", ascending=False).head(3)
    for _, w in worst.iterrows():
        k = int(w.scenario); lows = sorted(zip(th[k], [m.consumer_id for m in com.members]))[:3]
        print(f"  worst scenario {k}: cost {w.cost:.2f} (wait-and-see {w.ws_cost:.2f}), exceedance {w.exceed_kWh:.2f} kWh; lowest thetas (= most energy):",
              [(c, round(t, 3)) for t, c in lows])
    mm = mem[mem.prices == name].groupby("member").agg(mean_gain=("gain_vs_R", "mean"), min_gain=("gain_vs_R", "min"), freq_worse=("viol", lambda v: (v > 1e-6).mean()),
                                                         mean_viol=("viol", "mean"))
    print("members (gain against R across scenarios):"); print(mm.round(3).to_string())

    # how much does the hourly net import move between scenarios? (linear costs: members jump between vertices)
    F = ip[ip.prices == name][[f"h{t}" for t in range(24)]].to_numpy()
    cap = float(com.contract.capacity_limit_kW[0])
    band = pd.DataFrame({"mean": F.mean(0), "std": F.std(0), "min": F.min(0), "max": F.max(0), "range": F.max(0) - F.min(0),
                         "share_above_cap": (F > cap + 1e-6).mean(0)}, index=[f"h{t}" for t in range(24)])
    print(f"net import at the connection point by hour over the scenarios (cap = {cap:.2f} kW):")
    print(band.round(2).T.to_string())
    print(f"largest hourly range {band['range'].max():.2f} kW in {band['range'].idxmax()}; average range {band['range'].mean():.2f} kW; "
          f"hours where the import exceeds the cap in some scenario: {int((band['share_above_cap'] > 0).sum())}")
    sh = mem[mem.prices == name].groupby("member")["shifted"].agg(["mean", "std", "min", "max"])
    print("energy shifted by member (kWh): "); print(sh.round(2).T.to_string())