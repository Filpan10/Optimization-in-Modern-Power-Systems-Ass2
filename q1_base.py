"""Question 1: base case (day d1): metrics of R, I and C, flows and the figure.
Run:  python q1_base.py      -> results/q1/base_metrics.csv, base_flows.csv, base_shift_by_slope.csv, fig_q1_base.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.metrics import metrics, net_flow

OUT = Path(__file__).resolve().parent / "results" / "q1"
OUT.mkdir(parents=True, exist_ok=True)
COL = {"R": "#555555", "I": "#c0392b", "C": "#1f5fa8"}

com = load_community("base", day="d1")
cap = com.contract.capacity_limit_kW
res = {m: ContractModel(com, m).solve() for m in "RIC"}

# ---- metrics table
rows = []
for name, r in res.items():
    m = metrics(com, r, cap, res["R"]); m["model"] = name; rows.append(m)
df = pd.DataFrame(rows).set_index("model")
df.round(3).to_csv(OUT / "base_metrics.csv")
pd.set_option("display.width", 220)
show = ["cost", "gain_vs_R", "shifted_kWh", "disutility", "peak_kW", "exceed_kWh", "hours_above",
        "dso_tariff_revenue", "dso_penalty_revenue", "dso_revenue", "revenue_given_up_per_kWh_removed"]
print(df[show].round(2).T.to_string())

# ---- flows by hour
t = np.arange(24)
flows = pd.DataFrame({"hour": t, "price": com.energy_price, "cap": cap,
                      "R_net": net_flow(res["R"]), "I_net": net_flow(res["I"]), "C_net": net_flow(res["C"]),
                      "lambda_C": res["C"]["lam"], "mu_C": res["C"]["mu"]})
flows.round(4).to_csv(OUT / "base_flows.csv", index=False)
print("\nhours with cap binding under C:", int((res["C"]["mu"] > 1e-9).sum()), "| lambda (DKK/kWh):", np.round(res["C"]["lam"], 2).tolist())

# ---- energy moved from the reference, by slope class
shift = {}
for k in (1, 2, 3, 4):
    ids = [m.consumer_id for m in com.members if m.slope_class == k]
    for name, r in res.items():
        shift[(f"L{k}", name)] = sum(r["members"][i]["dev"].sum() for i in ids)
sh = pd.Series(shift).unstack()
sh.round(3).to_csv(OUT / "base_shift_by_slope.csv")
print("\nenergy moved off the reference (kWh/day) by slope class\n", sh.round(2).to_string())

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
labels = {"R": "R (no contract)", "I": "sum of I (individual)", "C": "C (community)"}
for name in "RIC":
    ax[0].step(t, net_flow(res[name]), where="mid", color=COL[name], label=labels[name])
ax[0].step(t, cap, where="mid", color="k", ls="--", lw=1, label="cap")
ax[0].set_xlabel("hour"); ax[0].set_ylabel("net flow at the connection point (kW)"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Community flow, day d1")
w = .27
for j, name in enumerate("RIC"):
    ax[1].bar(np.arange(4) + (j - 1) * w, sh[name], w, color=COL[name], label=name)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["L1 (0.25)", "L2 (0.5)", "L3 (1.0)", "L4 (2.0)"])
ax[1].set_ylabel("energy moved from the reference (kWh/day)"); ax[1].set_title("Flexibility used, by disutility slope"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_q1_base.png", dpi=130); plt.close(fig)