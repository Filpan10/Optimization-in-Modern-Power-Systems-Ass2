"""Question 3: the experiments with the DISPATCH PATTERN of the deterministic prices frozen (exact price tuning; see q3_full_milp.py for the full MILP). Every model is solved on the SAME in-sample scenarios (nested: the first N of one draw of 10, seed_is) and every
posted price vector is evaluated on the SAME 100 unseen scenarios (seed_oos), with the same second-stage evaluation (optimistic tie-break).

Run:  python q3_experiments.py [time_limit=600] [seed_is=1] [seed_oos=100] [N_oos=100] [name filters ...]
      e.g.  python q3_experiments.py 600                 (all models, about 1.5-2 hours; results are saved after every model and reused on restart)
            python q3_experiments.py 600 "SDP-E"         (only the models whose name contains SDP-E)
Outputs (results/q3/): summary.csv (one row per model: in-sample target, in-sample re-evaluation, out-of-sample), prices_models.csv, oos_<model>.csv.

Budget balance in the stochastic models is soft: |E[budget]| is charged OMEGA_BB = 5 DKK per DKK in the objective (the Question 2 cost of balancing was
0.0001 DKK per DKK, so the balance holds to within centimes); this makes every price vector feasible, which gives the MILP a start.
Models:  DP+BB            deterministic baseline of Question 2 (cap + budget balance, theta = 1), prices evaluated only
         DP cap only      the same without budget balance (reference)
         SDP-E N=5, 10    risk-neutral, budget balance and IR in expectation                                   (base model)
         SDP-CVaR         objective (1-lam) E[Z] + lam CVaR_0.8[Z], lam = 0.5 and 1.0 (N = 10)
         SDP-CC-BB        P(budget deficit > 0.01 DKK) <= eps, eps = 0.1, 0.2, 0.3, 0.5 (N = 10)
Hypotheses (written before the runs):
  H1 in-sample expected cost: SDP-E <= SDP-CVaR <= SDP-CC (each adds protection against risk, which costs expected cost); DP+BB is highest in-sample.
  H2 out-of-sample the order of the MEAN cost is the same up to sampling noise, but the ORDER OF THE TAIL (CVaR, 95% quantile, worst deficit) is reversed:
     CVaR and CC lose a little on the mean and win in the tail.
  H3 the deficit frequency out of sample is larger than eps (scenario approximation with N = 10: sampling error), and it falls towards eps as N grows.
  H4 the gain of SDP-E over DP+BB is small: at most the regret of the baseline (about 2.3 DKK mean, 11 DKK CVaR95, step 1), and grows with the penalty alpha.
  H5 budget balance in expectation leaves a deficit in about half of the scenarios (deficit frequency about 50% for SDP-E), the CC models cut it to about eps.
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
from src.sdp_model import SDPModel
from src.stochastic import realised_response, benchmark_costs

OUT = Path(__file__).resolve().parent / "results" / "q3"; OUT.mkdir(parents=True, exist_ok=True)
TL, SEED_IS, SEED_OOS, N_OOS, FILTERS = 120.0, 1, 100, 100, []
for k, a in enumerate(sys.argv[1:]):
    if k == 0 and "=" not in a:
        TL = float(a)
    elif a.startswith("seed_is="): SEED_IS = int(a.split("=")[1])
    elif a.startswith("seed_oos="): SEED_OOS = int(a.split("=")[1])
    elif a.startswith("N_oos="): N_OOS = int(a.split("=")[1])
    else: FILTERS.append(a)
A_CVAR, TOL_B, TOL_E, OMEGA_BB = 0.8, 0.01, 1e-6, 5.0     # OMEGA_BB: DKK charged per DKK of expected budget imbalance |E[b]| (soft balance)

com = load_community("base", day="d1")
rC = ContractModel(com, "C").solve()
IS_ALL = [scenario_community(com, s) for s in draw(10, SEED_IS)]
OOS = [scenario_community(com, s) for s in draw(N_OOS, SEED_OOS)]
_bench = {}


def bench(cs):
    if id(cs) not in _bench:
        kR, ws = benchmark_costs(cs)
        _bench[id(cs)] = (kR, ws, float(ContractModel(cs, "C").solve()["e"].sum()))      # R costs, wait-and-see cost, wait-and-see exceedance
    return _bench[id(cs)]


def cvar(v, a=A_CVAR):
    v = np.sort(np.asarray(v, float))[::-1]; k = max(1, int(np.ceil((1 - a) * len(v) - 1e-9)))
    return float(v[:k].mean())


def evaluate(coms, x):
    """Second stage at the posted prices x: per scenario the optimistic response; cost, wait-and-see cost, budget, exceedance, IR violations."""
    rows = []
    for cs in coms:
        kR, ws, wse = bench(cs)
        r = realised_response(cs, x)
        viol = [max(0.0, m["J"] - kR[i]) for i, m in r["members"].items()]
        rows.append(dict(cost=r["cost"], ws=ws, ws_exceed=wse, budget=r["budget"], exceed=float(r["e"].sum()), viol=float(sum(viol)), nviol=int(sum(v > 1e-6 for v in viol))))
    return pd.DataFrame(rows)


def balanced_start(coms, x_cap, x_bb, tol=0.004, it=14):
    """A price vector with E[budget] ~ 0 on these scenarios, to start the MILP: bisection on the segment from the cap-only prices (budget > 0)
    to the budget-balanced deterministic prices (budget < 0 on average once the scenarios are uncertain)."""
    mb = lambda x: float(np.mean([realised_response(cs, x)["budget"] for cs in coms]))
    if mb(x_bb) >= -tol:
        return x_bb
    lo, hi = 0.0, 1.0
    for _ in range(it):
        mid = (lo + hi) / 2; x = x_cap + mid * (x_bb - x_cap); b = mb(x)
        if abs(b) <= tol:
            return x
        if b > 0: lo = mid
        else: hi = mid
    return x_cap + hi * (x_bb - x_cap)


def summarise(df, pre):
    return {f"{pre}mean_cost": df.cost.mean(), f"{pre}std_cost": df.cost.std(ddof=0), f"{pre}cvar_cost": cvar(df.cost), f"{pre}max_cost": df.cost.max(),
            f"{pre}regret": (df.cost - df.ws).mean(),
            f"{pre}deficit_freq": float((df.budget < -TOL_B).mean()), f"{pre}mean_deficit": float(np.maximum(0, -df.budget).mean()),
            f"{pre}worst_deficit": float(np.maximum(0, -df.budget).max()), f"{pre}mean_budget": df.budget.mean(),
            f"{pre}ws_exceed_freq": float((df.ws_exceed > TOL_E).mean()), f"{pre}ws_mean_exceed": df.ws_exceed.mean(),
            f"{pre}exceed_freq": float((df.exceed > TOL_E).mean()), f"{pre}mean_exceed": df.exceed.mean(), f"{pre}max_exceed": df.exceed.max(),
            f"{pre}mean_IRviol": df.viol.mean(), f"{pre}mean_nIR": df.nviol.mean()}


SUF = "" if SEED_IS == 1 else f"_seedis{SEED_IS}"          # a second in-sample draw is saved under its own names
summary_file, prices_file = OUT / f"pattern_summary{SUF}.csv", OUT / f"pattern_prices{SUF}.csv"
rows = pd.read_csv(summary_file).to_dict("records") if summary_file.exists() else []
prices = pd.read_csv(prices_file, index_col=0).to_dict("list") if prices_file.exists() else {}
done = {r["model"] for r in rows if pd.notna(r.get("oos_mean_cost"))}          # failed attempts are not "done": they are rerun


def slug(s): return "".join(c if c.isalnum() else "_" for c in s)


def record(model, x, N, extra):
    t0 = time.time()
    ev_is, ev_oos = evaluate(IS_ALL[:N], x), evaluate(OOS, x)
    ev_oos.assign(scenario=range(len(ev_oos))).round(6).to_csv(OUT / f"oos_pat{SUF}_{slug(model)}.csv", index=False)
    row = dict(model=model, N=N, **extra, **summarise(ev_is, "is_"), **summarise(ev_oos, "oos_"), eval_s=time.time() - t0)
    rows[:] = [r for r in rows if r["model"] != model] + [row]
    prices[model] = [float(v) for v in x]
    pd.DataFrame(rows).round(6).to_csv(summary_file, index=False)
    pd.DataFrame(prices).round(6).to_csv(prices_file, index_label="hour")
    print(f"  {model}: in-sample (re-evaluated) mean cost {row['is_mean_cost']:.3f}; unseen: mean {row['oos_mean_cost']:.3f}, CVaR {row['oos_cvar_cost']:.3f}, "
          f"deficit freq {row['oos_deficit_freq']:.0%}, exceedance freq {row['oos_exceed_freq']:.0%}, mean IR violation {row['oos_mean_IRviol']:.1f}", flush=True)


def wanted(name): return (not FILTERS or any(f in name for f in FILTERS)) and name not in done


# ---------- reference prices of the deterministic baselines (step 1)
try:
    pf = pd.read_csv(OUT / "step1_prices.csv")
    x_bb, x_cap = pf["C: DP cap + BB"].to_numpy(), pf["A: DP cap only"].to_numpy()
except Exception:
    dp = DPModel(com, dual_ub=30.0, bb=True); dp.warm_start(rC); x_bb = dp.solve_lex(time_limit=300)[0]["x"]
    dp = DPModel(com, dual_ub=30.0); dp.warm_start(rC); x_cap = dp.solve_lex(time_limit=120)[0]["x"]
print(f"time limit per model {TL:.0f}s; in-sample seed {SEED_IS} (nested, N <= 10); out-of-sample seed {SEED_OOS}, {N_OOS} scenarios")
for name, x in (("DP+BB", x_bb), ("DP cap only", x_cap)):
    if wanted(name): record(name, x, 10, dict(status="deterministic", gap=np.nan, solve_s=0.0))

# ---------- the stochastic models, solved at the dispatch pattern of the DP+BB prices (exact LP / small MILP)
MODELS = [(f"SDP-E[pat] N={n}", n, dict()) for n in (2, 3, 5, 7, 10)] + \
         [(f"SDP-CVaRv[pat] kappa={k} N=10", 10, dict(cvar_viol=(A_CVAR, k))) for k in (4.0, 2.0, 1.0, 0.5)] + \
         [(f"SDP-CC-BB[pat] eps={e} N=10", 10, dict(cc_bb=e, cc_bb_tol=TOL_B)) for e in (0.0, 0.1, 0.2, 0.3, 0.5)]
for name, N, kw in MODELS:
    if not wanted(name):
        continue
    print(f"\n{name}: building ...", flush=True)
    t0 = time.time()
    dp = SDPModel(com, IS_ALL[:N], omega_bb=OMEGA_BB, **kw)
    dp.fix_dispatch_from(x_bb)                                  # the scenarios' responses to the deterministic budget-balanced prices
    r, info = dp.run(time_limit=TL, regularise=True)
    wall = time.time() - t0
    sz = dp.size()
    extra = dict(status=info["status"], gap=info["gap"], bound=info["bound"], solve_s=wall, variables=sz["variables"], binaries=sz["binaries"],
                 pairs=sz["complementarity_pairs"], constraints=sz["constraints"])
    if r is None:
        print(f"  no solution (status {info['status']}; 3 = infeasible at this dispatch pattern), {wall:.0f}s")
        rows[:] = [q for q in rows if q["model"] != name] + [dict(model=name, N=N, **extra)]; pd.DataFrame(rows).round(6).to_csv(summary_file, index=False)
        continue
    b = np.array([sc["budget"] for sc in r["scen"]]); ex = np.array([sc["e"].sum() for sc in r["scen"]])
    extra.update(tgt_cost=r["cost"], tgt_cvar_cost=cvar(r["Z"]), tgt_deficit_freq=float((b < -TOL_B).mean()), tgt_mean_deficit=float(np.maximum(0, -b).mean()),
                 tgt_exceed_freq=float((ex > TOL_E).mean()), tgt_sum_eps=float(sum(r["eps"].values())), tgt_objective=r["objective"], tgt_E_budget=r["E_budget"])
    print(f"  solved in {wall:.0f}s, status {info['status']}, gap {info['gap']:.1e}; targeted in-sample: E[Z] {r['cost']:.3f}, deficit freq {extra['tgt_deficit_freq']:.0%}, "
          f"mean deficit {extra['tgt_mean_deficit']:.2f}, sum of IR shortfalls {extra['tgt_sum_eps']:.1f}, E[budget] {r['E_budget']:.3f}", flush=True)
    record(name, r["x"], N, extra)

df = pd.DataFrame(rows)
cols = ["model", "N", "status", "gap", "solve_s", "tgt_cost", "tgt_deficit_freq", "tgt_sum_eps", "is_deficit_freq", "oos_mean_cost", "oos_cvar_cost", "oos_deficit_freq", "oos_mean_deficit",
        "oos_worst_deficit", "oos_exceed_freq", "oos_ws_exceed_freq", "oos_mean_IRviol"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n", df[[c for c in cols if c in df.columns]].round(3).to_string(index=False))