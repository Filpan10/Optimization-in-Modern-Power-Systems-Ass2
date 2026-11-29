"""Question 3: evaluation of posted prices under one realised scenario (the second stage), shared by every stochastic model.

realised_response(cs, x, tol)   members answer the posted prices x in the scenario community cs; ties between optimal schedules are
                                broken in favour of the manager (OPTIMISTIC, as in the MILP): among the schedules that are optimal for
                                every member (J_i <= J_i* + tol), the joint schedule with the smallest community cost is chosen.
                                This is one LP, because every member's optimal face is a polyhedron and the cost is linear in the flows.
scenario_outcome(...)           the numbers of one scenario: cost, wait-and-see cost, budget, IR violations, exceedance.
"""
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from src.contract_model import add_member, arr, T, ContractModel
from src.pricing import member_at_prices


def realised_response(cs, x, tol=1e-6, beta=None, alpha=None, cap=None):
    C = ContractModel(cs, "C", beta=beta, alpha=alpha, cap=cap)
    pimp, pexp = C.prices()
    jstar = {d.consumer_id: member_at_prices(d, x)["J"] for d in cs.members}       # the cost every member can reach at the prices x
    m = gp.Model("response"); m.Params.OutputFlag = 0
    blocks, qs, owns = {}, {}, 0
    for d in cs.members:
        i = d.consumer_id
        blocks[i], qs[i], own = add_member(m, d, i)
        owns = owns + own
        m.addConstr(gp.quicksum(float(x[t]) * qs[i][t] for t in T) + own <= jstar[i] + tol, name=f"optimal_{i}")   # member i stays optimal
    Pi = m.addVars(T, lb=0.0, name="Pimp"); Pe = m.addVars(T, lb=0.0, name="Pexp"); e = m.addVars(T, lb=0.0, name="e")
    m.addConstrs((Pi[t] - Pe[t] - gp.quicksum(qs[i][t] for i in qs) == 0 for t in T), name="balance")
    m.addConstrs((Pi[t] - e[t] <= float(C.cap[t]) for t in T), name="cap")
    G = gp.quicksum(float(pimp[t]) * Pi[t] - float(pexp[t]) * Pe[t] + C.alpha * e[t] for t in T)
    m.setObjective(owns + G, GRB.MINIMIZE)
    m.optimize()
    assert m.Status == GRB.OPTIMAL, f"response: status {m.Status}"
    out = {}
    for d in cs.members:
        i = d.consumer_id
        v = {k: arr(vs) for k, vs in blocks[i].items()}
        q = v["l"] - v["g"] + (v["ch"] - v["dis"] if "ch" in v else 0.0)
        own = float(d.pv_marginal_cost * v["g"].sum() + d.linear_disutility * v["dev"].sum())
        pay = float(np.dot(x, q))
        out[i] = dict(v, q=q, own=own, payment=pay, J=pay + own, Jstar=jstar[i])
    Gv = float(G.getValue())
    return dict(members=out, Pimp=arr(Pi), Pexp=arr(Pe), e=arr(e), G=Gv, own_total=float(sum(r["own"] for r in out.values())),
                cost=float(m.ObjVal), budget=float(sum(r["payment"] for r in out.values()) - Gv), cap=C.cap)


def benchmark_costs(cs, beta=None, alpha=None, cap=None):
    """K_i^s: cost of every member WITHOUT the contract in scenario cs (model R), and the wait-and-see cost of the community (model C)."""
    kR = {i: r["total"] for i, r in ContractModel(cs, "R", beta=beta, alpha=alpha, cap=cap).solve_separate()["members"].items()}
    cW = ContractModel(cs, "C", beta=beta, alpha=alpha, cap=cap).solve()["cost"]
    return kR, cW


def scenario_outcome(cs, x, beta=None, alpha=None, cap=None):
    """Everything the manager cares about in one scenario at the posted prices x (uniform, 24 values)."""
    r = realised_response(cs, x, beta=beta, alpha=alpha, cap=cap)
    kR, cW = benchmark_costs(cs, beta=beta, alpha=alpha, cap=cap)
    viol = {i: max(0.0, m["J"] - kR[i]) for i, m in r["members"].items()}
    F = r["Pimp"] - r["Pexp"]
    row = dict(cost=r["cost"], ws_cost=cW, regret=r["cost"] - cW, G=r["G"], own=r["own_total"], budget=r["budget"],
               exceed_kWh=float(r["e"].sum()), hours_above=int((r["e"] > 1e-6).sum()), peak_kW=float(r["Pimp"].max()),
               net_import_kWh=float(F.sum()), n_IR_viol=int(sum(v > 1e-6 for v in viol.values())), sum_IR_viol=float(sum(viol.values())),
               max_IR_viol=float(max(viol.values())), Emin_kWh=float(sum(d.min_daily_energy_kWh for d in cs.members)))
    return row, r, viol, kR