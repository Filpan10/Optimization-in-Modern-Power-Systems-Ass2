"""Question 1: models R, I and C as ONE class, written with gurobipy (all three are LPs)."""
import gurobipy as gp
from gurobipy import GRB
import numpy as np

T = range(24)


def _d(x):
    """numpy array -> {hour: float}, the form gurobipy wants for per-index bounds."""
    return {t: float(x[t]) for t in T}


def arr(vs):
    """Values of a tupledict of variables as a numpy array (after optimize)."""
    return np.array([vs[t].X for t in T])


def add_member(m, d, tag):
    """Add one member (InputData d) to the Gurobi model m. Returns (variables, net consumption q_t as expressions,
    own cost expression = PV production cost + disutility)."""
    l = m.addVars(T, lb=_d(d.load_lower_kWh), ub=_d(d.load_upper_kWh), name=f"l_{tag}")   # load: hourly bounds (+-1 kWh, 0..3)
    g = m.addVars(T, lb=0.0, ub=_d(d.pv_available), name=f"g_{tag}")                      # PV production <= available
    dev = m.addVars(T, lb=0.0, name=f"dev_{tag}")                                         # |load - reference|

    # dev >= l - lref and dev >= lref - l  ->  dev = |l - lref| (the objective pushes dev down)
    m.addConstrs((dev[t] >= l[t] - float(d.reference_load[t]) for t in T), name=f"dev_pos_{tag}")
    m.addConstrs((dev[t] >= float(d.reference_load[t]) - l[t] for t in T), name=f"dev_neg_{tag}")
    # the member keeps its daily energy: sum of the load >= daily reference energy
    m.addConstr(gp.quicksum(l[t] for t in T) >= float(d.min_daily_energy_kWh), name=f"min_energy_{tag}")

    var = dict(l=l, g=g, dev=dev)
    q = {t: l[t] - g[t] for t in T}                      # net consumption  q = l + ch - dis - g
    if d.has_battery:
        ch = m.addVars(T, lb=0.0, ub=float(d.battery_max_charge_kW), name=f"ch_{tag}")
        dis = m.addVars(T, lb=0.0, ub=float(d.battery_max_discharge_kW), name=f"dis_{tag}")
        soc = m.addVars(T, lb=0.0, ub=float(d.battery_capacity_kWh), name=f"soc_{tag}")
        var.update(ch=ch, dis=dis, soc=soc)
        eta_c, eta_d = float(d.battery_charging_efficiency), float(d.battery_discharging_efficiency)
        soc0 = float(d.battery_initial_soc_kWh)
        for t in T:
            prev = soc[t - 1] if t > 0 else soc0
            m.addConstr(soc[t] == prev + eta_c * ch[t] - dis[t] / eta_d, name=f"soc_dyn_{tag}_{t}")
        m.addConstr(soc[23] == soc0, name=f"soc_end_{tag}")      # END-OF-DAY RULE (our choice): SoC_24 = SoC_0
        for t in T:
            q[t] = q[t] + ch[t] - dis[t]
    own = float(d.pv_marginal_cost) * gp.quicksum(g[t] for t in T) + float(d.linear_disutility) * gp.quicksum(dev[t] for t in T)
    return var, q, own

class ContractModel:
    def __init__(self, com, mode="C", beta=None, alpha=None, cap=None, share=None):
        c = com.contract
        self.com, self.mode = com, mode
        # R = no contract: full tariffs (beta = 0) and no penalty
        self.beta = 0.0 if mode == "R" else (c.tariff_discount_ratio if beta is None else beta)
        self.alpha = 0.0 if mode == "R" else (c.penalty_DKK_per_kWh if alpha is None else alpha)
        self.cap = np.broadcast_to(np.asarray(c.capacity_limit_kW if cap is None else cap, dtype=float), (24,)).copy()
        self.share = dict(c.share) if share is None else dict(share)      # kappa_i of the individual contracts

    def prices(self):
        p, ti, te, b = self.com.energy_price, self.com.import_tariff, self.com.export_tariff, self.beta
        return p + (1 - b) * ti, p - (1 - b) * te        # price paid on an import, price received on an export

    def solve(self):
        return self.solve_C() if self.mode == "C" else self.solve_separate()

    # ---- R and I: every member alone behind its own meter
    def solve_separate(self):
        pimp, pexp = self.prices()
        out = {}
        for d in self.com.members:
            m = gp.Model(f"{self.mode}_{d.consumer_id}")
            m.Params.OutputFlag = 0
            var, q, own = add_member(m, d, d.consumer_id)
            qi = m.addVars(T, lb=0.0, name="qimp")                 # gross import of this member
            qe = m.addVars(T, lb=0.0, name="qexp")                 # gross export
            bal = m.addConstrs((qi[t] - qe[t] - q[t] == 0 for t in T), name="balance")
            grid = gp.quicksum(float(pimp[t]) * qi[t] - float(pexp[t]) * qe[t] for t in T)
            if self.mode == "I":
                e = m.addVars(T, lb=0.0, name="e")                 # kWh imported above the member's own cap
                capi = self.share[d.consumer_id] * self.cap
                m.addConstrs((qi[t] - e[t] <= float(capi[t]) for t in T), name="cap")
                grid = grid + self.alpha * gp.quicksum(e[t] for t in T)
            m.setObjective(grid + own, GRB.MINIMIZE)
            m.optimize()
            assert m.Status == GRB.OPTIMAL, f"{d.consumer_id}: status {m.Status}"
            v = {k: arr(x) for k, x in var.items()}
            qimp, qexp = arr(qi), arr(qe)
            ownv = d.pv_marginal_cost * v["g"].sum() + d.linear_disutility * v["dev"].sum()
            out[d.consumer_id] = dict(v, q=qimp - qexp, qimp=qimp, qexp=qexp,
                                      e=arr(e) if self.mode == "I" else np.zeros(24),
                                      own=float(ownv), total=float(m.ObjVal), grid=float(m.ObjVal - ownv),
                                      lam=np.array([bal[t].Pi for t in T]))
        return dict(mode=self.mode, members=out, cost=sum(r["total"] for r in out.values()), beta=self.beta, alpha=self.alpha)
        # ---- C: one meter, central dispatch
    def solve_C(self):
        pimp, pexp = self.prices()
        m = gp.Model("C")
        m.Params.OutputFlag = 0
        blocks, qs, owns = {}, {}, 0
        for d in self.com.members:                                  # all 16 members in ONE model
            blocks[d.consumer_id], qs[d.consumer_id], own = add_member(m, d, d.consumer_id)
            owns = owns + own
        Pi = m.addVars(T, lb=0.0, name="Pimp")                      # community import at the meter
        Pe = m.addVars(T, lb=0.0, name="Pexp")                      # community export
        e = m.addVars(T, lb=0.0, name="e")                          # exceedance above the cap
        # internal balance: Pimp - Pexp - sum_i q_i = 0.  Its dual is the internal price lambda_t.
        bal = m.addConstrs((Pi[t] - Pe[t] - gp.quicksum(qs[i][t] for i in qs) == 0 for t in T), name="balance")
        # cap: Pimp - e <= cap.  Its dual gives mu_t >= 0 (after a sign change).
        capc = m.addConstrs((Pi[t] - e[t] <= float(self.cap[t]) for t in T), name="cap")
        m.setObjective(gp.quicksum(float(pimp[t]) * Pi[t] - float(pexp[t]) * Pe[t] + self.alpha * e[t] for t in T) + owns,
                       GRB.MINIMIZE)
        m.optimize()
        assert m.Status == GRB.OPTIMAL, f"C: status {m.Status}"
        members = {}
        for d in self.com.members:
            v = {k: arr(x) for k, x in blocks[d.consumer_id].items()}
            q = v["l"] - v["g"] + (v["ch"] - v["dis"] if "ch" in v else 0.0)
            members[d.consumer_id] = dict(v, q=q, own=float(d.pv_marginal_cost * v["g"].sum() + d.linear_disutility * v["dev"].sum()))
        return dict(mode="C", members=members, cost=float(m.ObjVal), beta=self.beta, alpha=self.alpha, Pimp=arr(Pi), Pexp=arr(Pe), e=arr(e),
                    lam=np.array([bal[t].Pi for t in T]), mu=-np.array([capc[t].Pi for t in T]))