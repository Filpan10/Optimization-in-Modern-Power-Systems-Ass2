"""Question 2: sensitivity study on the contract terms (discount beta, cap factor f) for the three mandatory steps.
Run:  python q2_sweep.py [time_limit_per_stage=60] [dual_ub=30]         -> results/q2/sweep.csv  (written after every contract)
Per contract (beta, f):
  pie        = cost(R) - cost(C): the welfare gain of C over R. IR for everybody needs pie > 0 (necessary condition, see report).
  step 1     cap only (uniform prices)                       -> cost, loss vs C
  step 2     + budget balance (BB)                           -> cost, loss vs C, MIP gap
  step 3     + BB + IR(R), relaxed lexicographically         -> s* (total IR violation), loss vs C, blocking members, bound/gap of s*
  step 3'    same with per-consumer prices                   -> s*, loss vs C
Strict IR is feasible  <=>  s* = 0 (if the bound1 column is also 0 and gap1 > 0, s* is only the best found)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.dp_model import DPModel

OUT = Path(__file__).resolve().parent / "results" / "q2"
OUT.mkdir(parents=True, exist_ok=True)
TL = float(sys.argv[1]) if len(sys.argv) > 1 else 60
DUAL_UB = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
F_BASE = 1.3

com = load_community("base", day="d1")
base_cap = com.contract.capacity_limit_kW
alpha = com.contract.penalty_DKK_per_kWh
costR = ContractModel(com, "R").solve()["cost"]

BETAS = [0.5, 0.75, 1.0]
FS = [1.1, 1.3, 1.6]


def step(beta, cap, rC, name, start=None, fixC=False, **kw):
    dp = DPModel(com, beta=beta, alpha=alpha, cap=cap, dual_ub=DUAL_UB, **kw)
    if fixC:
        dp.fix_dispatch_to(rC)
    elif start is None:
        dp.warm_start(rC)
    else:
        dp.warm_start_result(start)
    t0 = time.time()
    r, info = dp.solve_lex(time_limit=TL, verbose=0)
    out = {f"{name}_time": time.time() - t0}
    if r is None:
        out[f"{name}_status"] = info.get("status")
        return None, out
    s = {i: m["s"] for i, m in r["members"].items()}
    out.update({f"{name}_cost": r["cost"], f"{name}_budget": r["budget"], f"{name}_gap": dp.last_gap,
                f"{name}_s_star": info.get("s_star", 0.0), f"{name}_bound1": info.get("bound1", 0.0), f"{name}_gap1": info.get("gap1", 0.0),
                f"{name}_n_block": sum(v > 1e-6 for v in s.values()), f"{name}_block": " ".join(i for i, v in s.items() if v > 1e-6)})
    return r, out


rows = []
for f in FS:
    for beta in BETAS:
        cap = base_cap * f / F_BASE
        rC = ContractModel(com, "C", beta=beta, alpha=alpha, cap=cap).solve()
        row = dict(beta=beta, f=f, cap_kW=float(cap[0]), cost_C=rC["cost"], pie=costR - rC["cost"])
        r1, o1 = step(beta, cap, rC, "s1")
        r2, o2 = step(beta, cap, rC, "s2", bb=True)
        start = r2 if r2 is not None else r1
        r3, o3 = step(beta, cap, rC, "s3", start=start, bb=True, ir="R", relax_ir=True)
        r4, o4 = step(beta, cap, rC, "s3pc", start=start, bb=True, ir="R", relax_ir=True, discriminate=True)
        # EXACT results (dispatch frozen to the one of C: LPs in prices and duals, seconds)
        Bmin, Bmax = DPModel(com, beta=beta, alpha=alpha, cap=cap, dual_ub=DUAL_UB).budget_range(rC)
        row.update(exact_Bmin=Bmin, exact_Bmax=Bmax)
        _, oe1 = step(beta, cap, rC, "exIR", fixC=True, ir="R", relax_ir=True)                 # IR only, C's dispatch
        _, oe2 = step(beta, cap, rC, "exBBIR", fixC=True, bb=True, ir="R", relax_ir=True)      # BB + IR, C's dispatch (infeasible if B_min > 0)
        row.update(oe1); row.update(oe2)
        row.update(o1); row.update(o2); row.update(o3); row.update(o4)
        for k in ("s1", "s2", "s3", "s3pc"):
            if f"{k}_cost" in row:
                row[f"{k}_loss"] = row[f"{k}_cost"] - rC["cost"]
        rows.append(row)
        pd.DataFrame(rows).round(5).to_csv(OUT / "sweep.csv", index=False)
        print(f"   exact at C's dispatch: budget range [{Bmin:.2f}, {Bmax:.2f}] | IR-only s*={row.get('exIR_s_star', float('nan')):.3f} | BB+IR s*={row.get('exBBIR_s_star', float('nan')):.3f} (nan = infeasible)", flush=True)
        print(f"beta={beta} f={f}: pie={row['pie']:.2f} | s1 loss={row.get('s1_loss', float('nan')):.4f} | s2 loss={row.get('s2_loss', float('nan')):.4f} | "
              f"s3 s*={row.get('s3_s_star', float('nan')):.3f} loss={row.get('s3_loss', float('nan')):.3f} block=[{row.get('s3_block', '')}] | "
              f"per-consumer s*={row.get('s3pc_s_star', float('nan')):.3f} loss={row.get('s3pc_loss', float('nan')):.4f}", flush=True)