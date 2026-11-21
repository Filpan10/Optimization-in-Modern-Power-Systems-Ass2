"""Question 1, B2: settlement under the community contract C, member by member and by consumer type.
Run:  python q1_settlement.py     -> results/q1/settlement*.csv and fig_q1_settlement.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel

OUT = Path(__file__).resolve().parent / "results" / "q1"
OUT.mkdir(parents=True, exist_ok=True)

com = load_community("base", day="d1")
cap = com.contract.capacity_limit_kW
p, tau_i, tau_e = com.energy_price, com.import_tariff, com.export_tariff
beta, alpha = com.contract.tariff_discount_ratio, com.contract.penalty_DKK_per_kWh

R = ContractModel(com, "R").solve()
I = ContractModel(com, "I").solve()
C = ContractModel(com, "C").solve()
lam, mu = C["lam"], C["mu"]

# ---- one row per member.  Cost = what the member pays + its own costs (PV production + disutility); lower = better.
rows = []
for d in com.members:
    i = d.consumer_id
    payment = float((lam * C["members"][i]["q"]).sum())               # charged by the manager: lambda_t * q_it
    cost_C = payment + C["members"][i]["own"]
    assets = "PV+BAT" if d.has_pv and d.has_battery else "PV" if d.has_pv else "BAT" if d.has_battery else "none"
    rows.append(dict(member=i, slope=d.slope_class, cL=d.linear_disutility, assets=assets,
                     net_kWh=C["members"][i]["q"].sum(), cost_R=R["members"][i]["total"], cost_I=I["members"][i]["total"],
                     payment_to_manager=payment, own_cost_C=C["members"][i]["own"], cost_C=cost_C))
df = pd.DataFrame(rows)
df["gain_vs_R"] = df.cost_R - df.cost_C                               # surplus gain against R (positive = better off)
df["gain_vs_I"] = df.cost_I - df.cost_C                               # surplus gain against I

# ---- the manager's budget = payments collected - payments to the DSO = congestion rent
collected = df.payment_to_manager.sum()
paid = (p + (1 - beta) * tau_i) @ C["Pimp"] - (p - (1 - beta) * tau_e) @ C["Pexp"] + alpha * C["e"].sum()
budget, rent = collected - paid, float((mu * cap).sum())
n = len(df)
# illustration (NOT part of the dual settlement): the manager returns the budget in equal shares
df["gain_vs_R_rent_equal"] = df.gain_vs_R + budget / n
df["gain_vs_I_rent_equal"] = df.gain_vs_I + budget / n
df.round(3).to_csv(OUT / "settlement.csv", index=False)

by_assets = df.groupby("assets")[["gain_vs_R", "gain_vs_I", "gain_vs_R_rent_equal", "gain_vs_I_rent_equal"]].mean().round(2)
by_slope = df.groupby("slope")[["gain_vs_R", "gain_vs_I"]].mean().round(2)
by_assets.to_csv(OUT / "settlement_by_assets.csv"); by_slope.to_csv(OUT / "settlement_by_slope.csv")

summary = dict(cost_R=R["cost"], cost_I=I["cost"], cost_C=C["cost"],
               community_gain_C_vs_R=R["cost"] - C["cost"], community_gain_C_vs_I=I["cost"] - C["cost"],
               collected=collected, paid_to_DSO=paid, manager_budget=budget, congestion_rent=rent,
               hours_cap_binding=int((mu > 1e-9).sum()), max_mu=mu.max(),
               members_gaining_vs_R=int((df.gain_vs_R > 1e-9).sum()), members_gaining_vs_I=int((df.gain_vs_I > 1e-9).sum()),
               members_gaining_vs_both=int(((df.gain_vs_R > 1e-9) & (df.gain_vs_I > 1e-9)).sum()),
               members_gaining_vs_R_if_rent_returned=int((df.gain_vs_R_rent_equal > 1e-9).sum()),
               members_gaining_vs_I_if_rent_returned=int((df.gain_vs_I_rent_equal > 1e-9).sum()))
pd.Series(summary).round(3).to_csv(OUT / "settlement_summary.csv", header=["value"])

pd.set_option("display.width", 220)
print(df[["member", "slope", "assets", "net_kWh", "cost_R", "cost_I", "payment_to_manager", "cost_C", "gain_vs_R", "gain_vs_I"]].round(2).to_string(index=False))
print("\nMean gain by assets\n", by_assets.to_string()); print("\nMean gain by slope class\n", by_slope.to_string())
print("\n", pd.Series(summary).round(2).to_string())

# ---- figure: gain by slope class and assets, against R and against I
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
order = ["none", "PV", "BAT", "PV+BAT"]
colors = dict(zip(order, ["#555555", "#e0a800", "#2e8b57", "#1f5fa8"]))
for a, (col, ttl) in zip(ax, (("gain_vs_R", "against R (no contract)"), ("gain_vs_I", "against I (individual contracts)"))):
    for k in (1, 2, 3, 4):
        for j, asset in enumerate(order):
            v = df[(df.slope == k) & (df.assets == asset)][col].iloc[0]
            a.bar(k - 1 + (j - 1.5) * .2, v, .2, color=colors[asset], label=asset if k == 1 else None)
    a.axhline(0, color="k", lw=.8)
    a.set_xticks(range(4)); a.set_xticklabels(["L1 (0.25)", "L2 (0.5)", "L3 (1.0)", "L4 (2.0)"])
    a.set_xlabel("disutility slope class"); a.set_title("Member gain under C, dual settlement, " + ttl, fontsize=9)
ax[0].set_ylabel("DKK/day (positive = better off)"); ax[0].legend(frameon=False, title="assets", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_q1_settlement.png", dpi=130); plt.close(fig)