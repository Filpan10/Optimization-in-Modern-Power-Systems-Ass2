"""Question 2: figures from the result files (run after q2_stepB.py, q2_variants.py, q2_sweep.py).
Run:  python q2_figures.py   -> results/q2/fig_q2_prices.png, fig_q2_gains.png, fig_q2_sensitivity.png"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results" / "q2"
ALPHA = 10.0                                              # penalty of the base contract (hi = import price + alpha)
COL = {"cap": "#555555", "C": "#1f5fa8", "DP": "#c0392b", "spot": "#888888", "V0": "#7f8c8d", "V1": "#e67e22", "V3": "#8e44ad", "V4": "#27ae60"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- 1. prices by hour
pr = pd.read_csv(OUT / "stepB_prices.csv")
fig, ax = plt.subplots(figsize=(7.5, 3.4))
binding = pr["Pimp"] >= pr["cap"] - 1e-3
for t in pr["hour"][binding]:
    ax.axvspan(t - 0.5, t + 0.5, color="#f2d7a7", alpha=0.5, lw=0)
ax.fill_between(pr["hour"], pr["lo"], pr["hi"] - ALPHA, color="#d6e4f5", alpha=0.7, lw=0, step="mid", label="price band at the meter (export price .. import price)")
ax.step(pr["hour"], pr["spot"], where="mid", color=COL["spot"], lw=1.2, label="day-ahead price")
ax.step(pr["hour"], pr["lambda_C"], where="mid", color=COL["C"], lw=1.8, label=r"dual price $\lambda^{C}$")
ax.step(pr["hour"], pr["x_DP"], where="mid", color=COL["DP"], lw=1.2, ls="--", label=r"posted price $x$ (regularised)")
ax.set_xlabel("hour"); ax.set_ylabel("DKK/kWh"); ax.set_xlim(-0.5, 23.5)
ax.set_title("Posted prices, base case (shaded: cap binding)")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "fig_q2_prices.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 2. gain of every member against R, by step
vm = pd.read_csv(OUT / "variants_members.csv")
K = vm[vm.variant.str.startswith("V2 ")].set_index("member")["K_R"]
steps = [("V0 cap only", "1 cap only", "V0"), ("V1 +BB", "2 + BB", "V1"), ("V3 +BB+IR(R)", "3 + BB + IR (uniform)", "V3"),
         ("V4 +BB+IR(R), per-consumer", "3' per-consumer", "V4")]
order = [f"C{k}{a}" for a in ("", "_B", "_PV", "_PVB") for k in (1, 2, 3, 4)]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.2
for j, (v, lab, c) in enumerate(steps):
    J = vm[vm.variant == v].set_index("member")["J"]
    ax.bar(np.arange(16) + (j - 1.5) * w, [K[i] - J[i] for i in order], w, color=COL[c], label=lab)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(16)); ax.set_xticklabels([i.replace("_", "\n") for i in order], fontsize=7)
ax.set_ylabel("gain against R (DKK/day)")
ax.set_title("Who gains from the contract, by step (positive = better off than alone)")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_q2_gains.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 3. sensitivity (exact quantities)
sw = pd.read_csv(OUT / "sweep.csv")
betas, fs = sorted(sw["beta"].unique()), sorted(sw["f"].unique())


def grid(col):
    return np.array([[sw[(sw.f == f) & (sw.beta == b)][col].iloc[0] for b in betas] for f in fs], dtype=float)


panels = [("pie", "gain of C over R (DKK): the pie", "RdBu", True), ("exact_Bmin", r"smallest budget at C's dispatch $B_{\min}$ (DKK)", "RdBu_r", True),
          ("exIR_s_star", "smallest IR violation, uniform prices (DKK)", "Reds", False)]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
for ax, (col, title, cmap, div) in zip(axs, panels):
    g = grid(col)
    lim = np.nanmax(np.abs(g)) if div else None
    im = ax.imshow(g, origin="lower", cmap=cmap, vmin=(-lim if div else 0), vmax=(lim if div else np.nanmax(g)), aspect="auto")
    ax.set_xticks(range(len(betas))); ax.set_xticklabels(betas); ax.set_yticks(range(len(fs))); ax.set_yticklabels(fs)
    ax.set_xlabel(r"discount $\beta$"); ax.set_ylabel("cap factor $f$"); ax.set_title(title, fontsize=8)
    for i in range(len(fs)):
        for j in range(len(betas)):
            r_, g_, b_, _ = im.cmap(im.norm(g[i, j]))
            ax.text(j, i, f"{g[i, j]:.0f}" if abs(g[i, j]) >= 10 else f"{g[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.5 else "black")
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_q2_sensitivity.png", dpi=200); plt.close(fig)
print("figures written to", OUT)