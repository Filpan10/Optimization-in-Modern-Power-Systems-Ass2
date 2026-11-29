"""Question 3: when does stochastic pricing pay?  Recommendation as a function of the PENALTY level (alpha, DKK/kWh above the cap) and of the
UNCERTAINTY level (half-width w of theta ~ [1-w, 1+w], kappa=2, mean 1; base w = 0.2).
For every cell (alpha multiple, w): in-sample 10 scenarios (seed 1), out-of-sample 100 scenarios (seed 100), the same draws for all models in the cell.
Models: DP cap only (no budget constraint), DP+BB (deterministic), SDP-E[pat] N=10, SDP-CVaRv[pat] kappa=1 N=10, SDP-CC-BB[pat] eps=0 N=10
(the three stochastic ones at the dispatch pattern of the cell's DP+BB prices, exact tuning, as in q3_pattern.py).
Run: python q3_conditions.py [alpha multiples e.g. 0.25 1 4 are the defaults]      Output: results/q3/conditions_summary.csv  (resumable)"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.contract_model import ContractModel
from src.dp_model import DPModel
from src.scenarios import draw, scenario_community
from src.sdp_model import SDPModel
from src.stochastic import realised_response, benchmark_costs

OUT = Path(__file__).resolve().parent / "results" / "q3"; OUT.mkdir(parents=True, exist_ok=True)
SEED_IS, SEED_OOS, N_OOS, TL = 1, 100, 100, 120.0
A_CVAR, TOL_B, TOL_E, OMEGA_BB = 0.8, 0.01, 1e-6, 5.0
MULTS = [float(a) for a in sys.argv[1:]] or [0.25, 1.0, 4.0]
WIDTHS = [0.1, 0.2, 0.4]
com = load_community("base", day="d1")
ALPHA0 = ContractModel(com, "C").alpha


def cvar(v, a=A_CVAR):
    v = np.sort(np.asarray(v, float))[::-1]; k = max(1, int(np.ceil((1 - a) * len(v) - 1e-9)))
    return float(v[:k].mean())


def evaluate(coms, x, alpha, bench):
    rows = []
    for k, cs in enumerate(coms):
        kR, ws, wse = bench[k]
        r = realised_response(cs, x, alpha=alpha)
        viol = [max(0.0, m["J"] - kR[i]) for i, m in r["members"].items()]
        rows.append(dict(cost=r["cost"], ws=ws, ws_exceed=wse, budget=r["budget"], exceed=float(r["e"].sum()), viol=float(sum(viol)), pen=alpha * float(r["e"].sum())))
    return pd.DataFrame(rows)


def summarise(df):
    return dict(mean_cost=df.cost.mean(), cvar_cost=cvar(df.cost), regret=(df.cost - df.ws).mean(), deficit_freq=float((df.budget < -TOL_B).mean()),
                mean_deficit=float(np.maximum(0, -df.budget).mean()), worst_deficit=float(np.maximum(0, -df.budget).max()), mean_budget=df.budget.mean(),
                exceed_freq=float((df.exceed > TOL_E).mean()), mean_exceed=df.exceed.mean(), mean_penalty=df.pen.mean(), mean_IRviol=df.viol.mean())


f = OUT / "conditions_summary.csv"
rows = pd.read_csv(f).to_dict("records") if f.exists() else []
done = {(r["alpha_mult"], r["w"], r["model"]) for r in rows}
for mult in MULTS:
    alpha = mult * ALPHA0
    for w in WIDTHS:
        if all((mult, w, m) in done for m in ("DP cap only", "DP+BB", "SDP-E[pat]", "SDP-CVaRv[pat] kappa=1", "SDP-CC-BB[pat] eps=0")):
            continue
        t0 = time.time(); print(f"\n=== alpha = {mult} x {ALPHA0:g} = {alpha:g} DKK/kWh, theta in [{1-w:.1f}, {1+w:.1f}] ===", flush=True)
        ch = [dict(quantity="profile", lo=1 - w, hi=1 + w)]
        IS = [scenario_community(com, s) for s in draw(10, SEED_IS, changes=ch)]
        OOS = [scenario_community(com, s) for s in draw(N_OOS, SEED_OOS, changes=ch)]
        bench_is = [benchmark_costs(cs, alpha=alpha) + (0,) for cs in IS]
        bench_is = [(kR, ws, float(ContractModel(cs, "C", alpha=alpha).solve()["e"].sum())) for (kR, ws, _), cs in zip(bench_is, IS)]
        bench_oos = [(kR, ws, float(ContractModel(cs, "C", alpha=alpha).solve()["e"].sum())) for cs in OOS for (kR, ws) in [benchmark_costs(cs, alpha=alpha)]]
        rC = ContractModel(com, "C", alpha=alpha).solve()
        dp = DPModel(com, alpha=alpha, dual_ub=30.0, bb=True); dp.warm_start(rC); x_bb = dp.solve_lex(time_limit=300)[0]["x"]
        dp = DPModel(com, alpha=alpha, dual_ub=30.0); dp.warm_start(rC); x_cap = dp.solve_lex(time_limit=120)[0]["x"]
        models = [("DP cap only", x_cap, {}), ("DP+BB", x_bb, {})]
        for name, kw in (("SDP-E[pat]", {}), ("SDP-CVaRv[pat] kappa=1", dict(cvar_viol=(A_CVAR, 1.0))), ("SDP-CC-BB[pat] eps=0", dict(cc_bb=0.0, cc_bb_tol=TOL_B))):
            m = SDPModel(com, IS, alpha=alpha, omega_bb=OMEGA_BB, **kw); m.fix_dispatch_from(x_bb)
            r, info = m.run(time_limit=TL, regularise=True)
            models.append((name, None if r is None else r["x"], dict(status=info["status"])))
        for name, x, extra in models:
            if x is None:
                print(f"  {name}: no solution", flush=True); rows.append(dict(alpha_mult=mult, alpha=alpha, w=w, model=name, **extra)); continue
            row = dict(alpha_mult=mult, alpha=alpha, w=w, model=name, **extra, **{f"is_{k}": v for k, v in summarise(evaluate(IS, x, alpha, bench_is)).items()},
                       **{f"oos_{k}": v for k, v in summarise(evaluate(OOS, x, alpha, bench_oos)).items()})
            rows[:] = [r for r in rows if not (r["alpha_mult"] == mult and r["w"] == w and r["model"] == name)] + [row]
            print(f"  {name:24s} unseen: cost {row['oos_mean_cost']:.2f} (CVaR {row['oos_cvar_cost']:.2f}), deficit freq {row['oos_deficit_freq']:.0%}, mean deficit {row['oos_mean_deficit']:.2f}, "
                  f"exceed freq {row['oos_exceed_freq']:.0%}, mean penalty {row['oos_mean_penalty']:.2f}, IR viol {row['oos_mean_IRviol']:.1f}", flush=True)
        pd.DataFrame(rows).round(6).to_csv(f, index=False)
        print(f"  cell done in {time.time()-t0:.0f}s", flush=True)