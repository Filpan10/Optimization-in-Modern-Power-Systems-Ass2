"""Question 2: building blocks of the pricing problem DP (step A: the follower at given prices)."""
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from src.contract_model import add_member, arr, T


def member_at_prices(d, x):
    """Member d as a PRICE TAKER: min  sum_t x_t q_t + own cost,  q_t = net consumption (free sign).
    x = hourly price posted by the manager (array of 24). Returns the optimal dispatch, q and the cost J_i(x)."""
    m = gp.Model(f"follower_{d.consumer_id}")
    m.Params.OutputFlag = 0
    var, q, own = add_member(m, d, d.consumer_id)
    m.setObjective(gp.quicksum(float(x[t]) * q[t] for t in T) + own, GRB.MINIMIZE)
    m.optimize()
    assert m.Status == GRB.OPTIMAL, f"{d.consumer_id}: status {m.Status}"
    qv = np.array([q[t].getValue() for t in T])
    v = {k: arr(vs) for k, vs in var.items()}
    ownv = d.pv_marginal_cost * v["g"].sum() + d.linear_disutility * v["dev"].sum()
    return dict(v, q=qv, own=float(ownv), payment=float(np.dot(x, qv)), J=float(m.ObjVal))


def price_bounds(model):
    """Bounds of the posted price: [price received on an export, price paid on an import + alpha]."""
    pimp, pexp = model.prices()
    return pexp, pimp + model.alpha


def indifferent_hours(d, x, tol=1e-6):
    """Member-hours where the best response to the prices x is NOT unique: over the optimal face of the member's LP, the net consumption
    q_t takes more than one value (max q_t - min q_t > tol). Returns the array of the range of q_t for the 24 hours."""
    m = gp.Model(f"face_{d.consumer_id}")
    m.Params.OutputFlag = 0
    var, q, own = add_member(m, d, d.consumer_id)
    cost = gp.quicksum(float(x[t]) * q[t] for t in T) + own
    m.setObjective(cost, GRB.MINIMIZE)
    m.optimize()
    jstar = m.ObjVal
    m.addConstr(cost <= jstar + 1e-7, name="optimal_face")           # the set of all optimal schedules
    rng = np.zeros(24)
    for t in T:
        m.setObjective(q[t], GRB.MINIMIZE); m.optimize(); lo = m.ObjVal
        m.setObjective(q[t], GRB.MAXIMIZE); m.optimize(); hi = m.ObjVal
        rng[t] = hi - lo
    return rng