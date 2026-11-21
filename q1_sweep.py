"""Question 1, B1: sensitivity study over the contract terms (discount beta, cap factor f, penalty alpha).
Run:  python q1_sweep.py          -> results/q1/sweep_*.csv and figures"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.metrics import metrics

OUT = Path(__file__).resolve().parent / "results" / "q1"
OUT.mkdir(parents=True, exist_ok=True)
F_BASE = 1.3                          # energy factor of the base cap:  cap = f * E_R / 24
COL = {"R": "#555555", "I": "#c0392b", "C": "#1f5fa8"}

com = load_community("base", day="d1")
base_cap = com.contract.capacity_limit_kW
base_beta, base_alpha = com.contract.tariff_discount_ratio, com.contract.penalty_DKK_per_kWh
R = ContractModel(com, "R").solve()                       # R has no contract: solve it once


def run(beta, alpha, f):
    """Solve I and C for one contract and return all metrics in one row."""
    cap = base_cap * f / F_BASE                            # f scales the base cap (cap = f*E_R/24)
    row = dict(beta=beta, alpha=alpha, f=f, cap_kW=cap[0])
    for name, res in (("R", R), ("I", ContractModel(com, "I", beta=beta, alpha=alpha, cap=cap).solve()),
                      ("C", ContractModel(com, "C", beta=beta, alpha=alpha, cap=cap).solve())):
        m = metrics(com, res, cap, R)
        row.update({f"{name}_{k}": v for k, v in m.items()})
    return row


betas = np.round(np.arange(0, 1.0001, 0.1), 2)
fs = np.round(np.concatenate([np.arange(0.8, 1.6, 0.1), np.arange(1.6, 2.41, 0.2)]), 2)
alphas = [0, 0.25, 0.5, 1, 2, 3, 5, 10, 20]

d_beta = pd.DataFrame([run(b, base_alpha, F_BASE) for b in betas]); d_beta.to_csv(OUT / "sweep_beta.csv", index=False)
d_f = pd.DataFrame([run(base_beta, base_alpha, f) for f in fs]); d_f.to_csv(OUT / "sweep_cap.csv", index=False)
d_a = pd.DataFrame([run(base_beta, a, F_BASE) for a in alphas]); d_a.to_csv(OUT / "sweep_penalty.csv", index=False)
bs2, fs2 = np.round(np.arange(0, 1.0001, 0.125), 3), np.round(np.arange(0.8, 2.41, 0.2), 2)
d_2 = pd.DataFrame([run(b, base_alpha, f) for f in fs2 for b in bs2]); d_2.to_csv(OUT / "sweep_beta_cap.csv", index=False)

# R's gain against itself is 0 (used for the dashed reference line)
for d in (d_beta, d_f, d_a):
    d["R_gain_vs_R"] = 0.0

# ---- figure 1: one row per swept term, one column per metric
fig, ax = plt.subplots(3, 4, figsize=(13, 8.6))
rows = [("beta", "discount β", d_beta), ("f", "cap factor f (cap = f·E_R/24)", d_f), ("alpha", "penalty α (DKK/kWh)", d_a)]
cols = [("gain_vs_R", "community gain vs R (DKK/day)", "community: gain against R"),
        ("exceed_kWh", "exceedance (kWh/day)", "DSO: exceedance of the cap"),
        ("peak_kW", "peak of the net flow (kW)", "DSO: peak"),
        ("dso_revenue", "DSO revenue (DKK/day)", "DSO: tariff + penalty revenue")]
for r, (x, xl, d) in enumerate(rows):
    for c, (key, yl, title) in enumerate(cols):
        a = ax[r, c]
        for nm in ("I", "C"):
            a.plot(d[x], d[f"{nm}_{key}"], "-o", ms=3, color=COL[nm], label={"I": "sum of I", "C": "C"}[nm])
        a.plot(d[x], d[f"R_{key}"], "--", color=COL["R"], label="R")
        a.set_xlabel(xl); a.set_ylabel(yl)
        if r == 0:
            a.set_title(title)
ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_q1_sweep_1d.png", dpi=130); plt.close(fig)

# ---- figure 2: gain against R over (beta, f)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ext = [bs2[0] - .06, bs2[-1] + .06, fs2[0] - .1, fs2[-1] + .1]
for k, (key, ttl) in enumerate((("I_gain_vs_R", "gain of sum of I against R (DKK/day)"), ("C_gain_vs_R", "gain of C against R (DKK/day)"))):
    Z = d_2.pivot(index="f", columns="beta", values=key)
    lim = max(abs(Z.values).max(), 1)
    im = ax[k].imshow(Z.values, origin="lower", aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, extent=ext)
    ax[k].contour(Z.columns, Z.index, Z.values, levels=[0], colors="k", linewidths=1)
    ax[k].set_xlabel("discount β"); ax[k].set_ylabel("cap factor f"); ax[k].set_title(ttl, fontsize=9)
    fig.colorbar(im, ax=ax[k], shrink=.85)
Z = d_2.pivot(index="f", columns="beta", values="C_exceed_kWh")
im = ax[2].imshow(Z.values, origin="lower", aspect="auto", cmap="viridis", extent=ext)
ax[2].set_xlabel("discount β"); ax[2].set_ylabel("cap factor f"); ax[2].set_title("exceedance left under C (kWh/day)", fontsize=9)
fig.colorbar(im, ax=ax[2], shrink=.85)
fig.tight_layout(); fig.savefig(OUT / "fig_q1_sweep_2d.png", dpi=130); plt.close(fig)

# ---- printed summary
pd.set_option("display.width", 220)
show = ["I_gain_vs_R", "C_gain_vs_R", "I_exceed_kWh", "C_exceed_kWh", "I_peak_kW", "C_peak_kW", "I_dso_revenue", "C_dso_revenue", "R_dso_revenue"]
for name, x, d in (("beta", "beta", d_beta), ("cap factor f", "f", d_f), ("penalty alpha", "alpha", d_a)):
    print(f"--- sweep of {name}"); print(d[[x] + show].round(2).to_string(index=False))
print("break-even beta (C): %.2f" % np.interp(0, d_beta.C_gain_vs_R, d_beta.beta))
print("break-even f (C):    %.2f" % np.interp(0, d_f.C_gain_vs_R[1:], d_f.f[1:]))
print("break-even f (I):    %.2f" % np.interp(0, d_f.I_gain_vs_R[2:], d_f.f[2:]))