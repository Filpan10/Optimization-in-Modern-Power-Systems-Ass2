"""Question 3: requirements out of sample, MEMBER BY MEMBER (common feedback: report how often and by how much IR fails, and the budget deficits).
For selected prices (DP+BB, DP cap only, SDP^E, SDP^CVaR-d kappa=1, SDP^CC eps=0; N=10, in-sample seed 1) and the 100 unseen scenarios (seed 100):
per member the frequency of an IR loss (J_is > K_is + 1e-6), its mean size over the scenarios where it occurs, and its mean over all scenarios.
Run (after q3_step1.py and q3_pattern.py):  python q3_members.py      -> results/q3/ir_by_member.csv (and prints a table)"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.scenarios import draw, scenario_community
from src.stochastic import realised_response, benchmark_costs

OUT = Path(__file__).resolve().parent / "results" / "q3"
TOL, N_OOS, SEED_OOS = 1e-6, 100, 100
com = load_community("base", day="d1")
step1 = pd.read_csv(OUT / "step1_prices.csv"); pat = pd.read_csv(OUT / "pattern_prices.csv", index_col=0)
PRICES = {"DP+BB": step1["C: DP cap + BB"].to_numpy(), "DP cap only": step1["A: DP cap only"].to_numpy(),
          "SDP^E": pat["SDP-E[pat] N=10"].to_numpy(), "SDP^CVaR-d (kappa=1)": pat["SDP-CVaRv[pat] kappa=1.0 N=10"].to_numpy(),
          "SDP^CC (eps=0)": pat["SDP-CC-BB[pat] eps=0.0 N=10"].to_numpy()}
OOS = [scenario_community(com, s) for s in draw(N_OOS, SEED_OOS)]
print("computing the benchmarks of the 100 unseen scenarios (a few minutes) ...", flush=True)
bench = []
for k, cs in enumerate(OOS):
    bench.append(benchmark_costs(cs)[0])
    if (k + 1) % 20 == 0: print(f"  benchmarks {k + 1}/{len(OOS)}", flush=True)                       # K_is: cost of member i without the contract (model R), scenario by scenario
ids = [d.consumer_id for d in com.members]
rows = []
for name, x in PRICES.items():
    print(f"evaluating {name} ...", flush=True)
    gap = {i: [] for i in ids}; bud = []
    for cs, kR in zip(OOS, bench):
        r = realised_response(cs, x)
        bud.append(r["budget"])
        for i in ids:
            gap[i].append(r["members"][i]["J"] - kR[i])
    bud = np.array(bud)
    for i in ids:
        g = np.array(gap[i]); loss = np.maximum(g, 0.0); hit = g > TOL
        rows.append(dict(model=name, member=i, ir_loss_freq=float(hit.mean()), ir_loss_mean_when_lost=float(loss[hit].mean()) if hit.any() else 0.0,
                         ir_loss_mean=float(loss.mean()), mean_gain=float(-g.mean())))
    print(f"{name}: deficit freq {(bud < -0.01).mean():.0%}, mean deficit {np.maximum(0, -bud).mean():.2f}", flush=True)
df = pd.DataFrame(rows); df.round(4).to_csv(OUT / "ir_by_member.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nIR loss frequency by member (unseen scenarios):"); print(df.pivot(index="member", columns="model", values="ir_loss_freq").reindex(ids).round(2).to_string())
print("\nMean IR loss over all scenarios, DKK/day:"); print(df.pivot(index="member", columns="model", values="ir_loss_mean").reindex(ids).round(2).to_string())
print("\nTotals:"); print(df.groupby("model").agg(members_with_loss_in_over_half=("ir_loss_freq", lambda v: int((v > 0.5).sum())), total_mean_loss=("ir_loss_mean", "sum")).round(2).to_string())