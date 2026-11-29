"""Diagnostic for the dispatch-pattern runs: for each in-sample scenario (seed 1) freeze the dispatch obtained at the DP+BB prices AND the prices
themselves, and report whether the one-scenario model is feasible. Run: python q3_diag.py   (send me the printed output)"""
import numpy as np, pandas as pd
from pathlib import Path
from gurobipy import GRB
from src.data_loader import load_community
from src.scenarios import draw, scenario_community
from src.sdp_model import SDPModel
from src.stochastic import realised_response

OUT = Path(__file__).resolve().parent / "results" / "q3"
com = load_community("base", day="d1")
x_bb = pd.read_csv(OUT / "step1_prices.csv")["C: DP cap + BB"].values
scens = [scenario_community(com, s) for s in draw(10, 1)]
for k, cs in enumerate(scens):
    for band in (0.0, 1e-4, 1e-3):
        dp = SDPModel(com, [cs], omega_bb=5.0)
        dp.fix_dispatch_from(x_bb, band=band)
        for t in range(len(x_bb)):
            dp.x[t].LB = dp.x[t].UB = float(x_bb[t])
        dp.m.setParam("OutputFlag", 0); dp.m.setObjective(0, GRB.MINIMIZE); dp.m.optimize()
        st = dp.m.Status
        extra = ""
        if st == GRB.INFEASIBLE:
            dp.m.feasRelaxS(0, False, True, True); dp.m.optimize()
            extra = f" min total violation {dp.m.ObjVal:.2e}"
        print(f"scenario {k} band {band:g}: status {st}{extra}", flush=True)