"""Question 2, STEP B: the pricing problem DP as ONE MILP (bilevel -> KKT + SOS1 + strong duality).

Leader  : community manager, posts hourly prices x_t, minimises community cost (= maximises welfare W = -cost).
Followers: the 16 members, each an LP whose cost is  sum_t x_t q_t + own cost.
Reformulation (report, Section 'Tractable reformulation'):
  1. every follower LP is replaced by its KKT conditions (primal feasibility, dual feasibility, stationarity,
     complementarity); the price x only enters the LINEAR stationarity equation  c(x) = A^T u + bound duals;
  2. complementarity  u_k * slack_k = 0  -> SOS1 set {u_k, slack_k}  (no big-M);
  3. strong duality:  J_i = D_i = dual objective,  so  sum_t x_t q_it = D_i - own_i  is linear.
The member's constraints are NOT rewritten: they are created by add_member (the same code as in Question 1) and read back
from the model, so the follower is exactly the Q1 member.
"""
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from src.contract_model import ContractModel, add_member, arr, _d, T

INF = GRB.INFINITY


class DPModel:
    """The family DP^x as ONE parametrised model.
    hard_cap     : True -> exceedance e = 0 (hard cap), False -> penalty alpha (as in Question 1)
    bb           : True -> budget balance  sum_i sum_t x_it q_it = G   (payments collected = manager's cost at the meter)
    ir           : None | "R" | "I" | "both" -> individual rationality  J_i <= K_i  (K_i = cost in R, in I, or the smaller of both)
    relax_ir     : True -> J_i <= K_i + s_i, s_i >= 0 (used by the lexicographic solve)
    discriminate : True -> one price per member and hour x_it (per-consumer prices); False -> one price x_t for all (uniform)
    """
    def __init__(self, com, beta=None, alpha=None, cap=None, hard_cap=False, dual_ub=None,
                 bb=False, ir=None, relax_ir=False, discriminate=False):
        self.com, self.hard_cap, self.dual_ub = com, hard_cap, dual_ub
        self.bb, self.ir, self.relax_ir, self.discriminate = bb, ir, relax_ir, discriminate
        self.C = ContractModel(com, "C", beta=beta, alpha=alpha, cap=cap)      # same prices / cap / alpha as Q1
        self.pimp, self.pexp = self.C.prices()
        self.K = self._benchmarks(beta, alpha, cap) if ir else {}
        self.s = {}
        self.sos = []                                                           # (dual var, slack var) pairs
        self.mem = {}
        self._build()

    # ------------------------------------------------------------------------------------------------------------
    def _build(self):
        com, C = self.com, self.C
        m = self.m = gp.Model("DP")
        # ---- leader's variables: the posted price (uniform: one vector shared by all members; else one per member)
        lo, hi = _d(self.pexp), _d(self.pimp + C.alpha)
        if self.discriminate:
            self.xv = {d.consumer_id: m.addVars(T, lb=lo, ub=hi, name=f"x_{d.consumer_id}") for d in com.members}
            self.x = None
        else:
            self.x = m.addVars(T, lb=lo, ub=hi, name="x")
            self.xv = {d.consumer_id: self.x for d in com.members}
        self.Pi = m.addVars(T, lb=0.0, name="Pimp")
        self.Pe = m.addVars(T, lb=0.0, name="Pexp")
        self.e = m.addVars(T, lb=0.0, ub=(0.0 if self.hard_cap else INF), name="e")              # hard_cap: e = 0
        qs, owns = {}, 0
        for d in com.members:
            info = self._add_follower(d)
            self.mem[d.consumer_id] = info
            qs[d.consumer_id] = info["q"]
            owns = owns + info["own"]
        m.addConstrs((self.Pi[t] - self.Pe[t] == gp.quicksum(qs[i][t] for i in qs) for t in T), name="balance")
        m.addConstrs((self.Pi[t] - self.e[t] <= float(C.cap[t]) for t in T), name="cap")
        # ONE NET METER: the connection point bills the NET flow, and the penalty is on the exact excess. In a pure cost minimisation these
        # hold automatically, but with budget balance the manager could otherwise "burn" money (import and export at the same time, or
        # inflate e) to make G equal the payments. SOS1 sets forbid it:  Pimp*Pexp = 0   and   e*(cap - Pimp + e) = 0.
        capslack = m.addVars(T, lb=0.0, name="capslack")
        m.addConstrs((capslack[t] == float(C.cap[t]) - self.Pi[t] + self.e[t] for t in T), name="capslack_def")
        for t in T:
            m.addSOS(GRB.SOS_TYPE1, [self.Pi[t], self.Pe[t]])
            m.addSOS(GRB.SOS_TYPE1, [self.e[t], capslack[t]])
        self.own_total = owns
        self.G = gp.quicksum(float(self.pimp[t]) * self.Pi[t] - float(self.pexp[t]) * self.Pe[t] + C.alpha * self.e[t] for t in T)
        self.cost = owns + self.G                                   # = -W   (the payments x*q cancel)
        m.setObjective(self.cost, GRB.MINIMIZE)
        # payment of member i:  sum_t x_it q_it = D_i - own_i   (strong duality, linear)
        self.pay = {i: info["D"] - info["own"] for i, info in self.mem.items()}
        if self.bb:                                                 # budget balance: payments collected = cost at the connection point
            m.addConstr(gp.quicksum(self.pay.values()) == self.G, name="BB")
        if self.ir:                                                 # individual rationality: J_i = D_i <= K_i (+ s_i)
            for i, info in self.mem.items():
                if self.relax_ir:
                    self.s[i] = m.addVar(lb=0.0, name=f"s_{i}")
                m.addConstr(info["D"] <= self.K[i] + (self.s[i] if self.relax_ir else 0), name=f"IR_{i}")

    def _benchmarks(self, beta, alpha, cap):
        """K_i = cost of member i without the community contract: model R (no contract), model I (individual contract) or the best."""
        kR = {i: r["total"] for i, r in ContractModel(self.com, "R", beta=beta, alpha=alpha, cap=cap).solve_separate()["members"].items()}
        if self.ir == "R":
            return kR
        kI = {i: r["total"] for i, r in ContractModel(self.com, "I", beta=beta, alpha=alpha, cap=cap).solve_separate()["members"].items()}
        return kI if self.ir == "I" else {i: min(kR[i], kI[i]) for i in kR}

    def _add_follower(self, d):
        m = self.m
        tag = d.consumer_id
        x = self.xv[tag]
        m.update(); nv, nc = m.NumVars, m.NumConstrs
        var, q, own = add_member(m, d, tag)                         # the Q1 member, created in the master model
        m.update()
        yvars, rows = m.getVars()[nv:], m.getConstrs()[nc:]

        # cost vector c(x) of the follower:  c_j(x) = c0_j + sum_t a_tj x_t   (x enters only through q)
        c0 = {v.index: 0.0 for v in yvars}
        for k in range(own.size()):
            c0[own.getVar(k).index] += own.getCoeff(k)
        a = {v.index: [] for v in yvars}
        for t in T:
            qt = q[t]
            for k in range(qt.size()):
                a[qt.getVar(k).index].append((t, qt.getCoeff(k)))

        stat = {v.index: [] for v in yvars}                         # terms  pi_r * a_rj  of the stationarity of variable j
        D = 0                                                       # dual objective  b^T u
        for r in rows:                                              # one multiplier per constraint row
            row, sense, rhs = m.getRow(r), r.Sense, r.RHS
            if sense == "=":
                pi = m.addVar(lb=-INF, ub=INF, name=f"pi_{r.ConstrName}")
            elif sense == ">":
                pi = m.addVar(lb=0.0, ub=INF, name=f"pi_{r.ConstrName}")
            else:
                pi = m.addVar(lb=-INF, ub=0.0, name=f"pi_{r.ConstrName}")
            for k in range(row.size()):
                stat[row.getVar(k).index].append((pi, row.getCoeff(k)))
            D = D + rhs * pi
            if sense != "=":                                        # complementarity  pi * slack = 0  (SOS1)
                s = m.addVar(lb=0.0, name=f"s_{r.ConstrName}")
                m.addConstr(s == (row - rhs if sense == ">" else rhs - row))
                self._sos(pi, s, 0.0 if sense == ">" else -INF, INF if sense == ">" else 0.0)
        rho_l, rho_u = {}, {}
        for v in yvars:                                             # variable bounds are constraints too
            if v.LB > -INF:
                rl = m.addVar(lb=0.0, name=f"rl_{v.VarName}")
                s = m.addVar(lb=0.0, name=f"sl_{v.VarName}")
                m.addConstr(s == v - v.LB)
                self._sos(rl, s, 0.0, INF)
                rho_l[v.index] = rl; D = D + v.LB * rl
            if v.UB < INF:
                ru = m.addVar(lb=0.0, name=f"ru_{v.VarName}")
                s = m.addVar(lb=0.0, name=f"su_{v.VarName}")
                m.addConstr(s == v.UB - v)
                self._sos(ru, s, 0.0, INF)
                rho_u[v.index] = ru; D = D - v.UB * ru
        for v in yvars:                                             # stationarity:  c_j(x) = sum_r pi_r a_rj + rho_l - rho_u
            lhs = c0[v.index] + gp.quicksum(coef * x[t] for t, coef in a[v.index])
            rhs = gp.quicksum(coef * pi for pi, coef in stat[v.index])
            if v.index in rho_l: rhs = rhs + rho_l[v.index]
            if v.index in rho_u: rhs = rhs - rho_u[v.index]
            m.addConstr(lhs == rhs, name=f"stat_{v.VarName}")
        return dict(var=var, q=q, own=own, D=D, data=d)

    def _sos(self, u, s, ulb, uub):
        if self.dual_ub is not None:                                # finite bounds help Gurobi's SOS1 handling (check max_dual)
            u.LB = max(ulb, -self.dual_ub); u.UB = min(uub, self.dual_ub); s.UB = self.dual_ub
        self.m.addSOS(GRB.SOS_TYPE1, [u, s])
        self.sos.append((u, s))

    # ------------------------------------------------------------------------------------------------------------
    def warm_start(self, rc):
        """MIP start from the solution of model C: x = lambda^C and C's dispatch (feasible, see step A)."""
        for t in T:
            for xv in ({id(v): v for v in self.xv.values()}.values()):
                xv[t].Start = float(rc["lam"][t])
            self.Pi[t].Start, self.Pe[t].Start, self.e[t].Start = float(rc["Pimp"][t]), float(rc["Pexp"][t]), float(rc["e"][t])
        for i, info in self.mem.items():
            for k, vs in info["var"].items():
                for t in T:
                    vs[t].Start = float(rc["members"][i][k][t])

    def warm_start_result(self, r):
        """MIP start from a previous result r (same members, uniform or per-consumer prices): prices, flows, dispatch,
        and the IR violations s_i = max(0, J_i - K_i) that this solution implies."""
        for i, xv in self.xv.items():
            for t in T:
                xv[t].Start = float(r["xi"][i][t])
        for t in T:
            self.Pi[t].Start, self.Pe[t].Start, self.e[t].Start = float(r["Pimp"][t]), float(r["Pexp"][t]), float(r["e"][t])
        for i, info in self.mem.items():
            for k, vs in info["var"].items():
                for t in T:
                    vs[t].Start = float(r["members"][i][k][t])
            if i in self.s:
                self.s[i].Start = max(0.0, r["members"][i]["D"] - self.K[i])

    def fix_dispatch_to(self, r):
        """Freeze the members' dispatch to the one of result r (e.g. model C). The SOS1 sets then reduce to a known active set and the
        model is (numerically) an LP in the prices and duals: EXACT answers to 'can uniform prices implement this dispatch?'."""
        for i, info in self.mem.items():
            for k, vs in info["var"].items():
                for t in T:
                    v = vs[t]; val = float(r["members"][i][k][t])
                    if abs(val - v.LB) < 1e-6: val = v.LB
                    elif abs(val - v.UB) < 1e-6: val = v.UB
                    v.LB, v.UB = val, val

    def budget_range(self, r, time_limit=60):
        """EXACT range [B_min, B_max] of the manager's budget over all uniform (or per-consumer) prices that implement the dispatch of r.
        If B_min > 0 the budget cannot be balanced without changing the dispatch."""
        self.fix_dispatch_to(r)
        B = gp.quicksum(self.pay.values()) - self.G
        out = []
        for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
            self.m.setObjective(B, sense)
            res = self.solve(time_limit, 1e-9, 0)
            out.append(float(self.m.ObjVal) if res is not None else float("nan"))
        return tuple(out)

    def solve(self, time_limit=600, gap=1e-6, verbose=1):
        """Solve the current objective. Returns the result dict, or None if the model has no solution (e.g. infeasible)."""
        m = self.m
        m.Params.OutputFlag, m.Params.TimeLimit, m.Params.MIPGap = verbose, time_limit, gap
        m.Params.DualReductions = 0                                 # so that INFEASIBLE is reported as INFEASIBLE, not INF_OR_UNBD
        m.optimize()
        self.status = m.Status
        self.last_gap = m.MIPGap if m.SolCount > 0 else float("nan")
        if m.SolCount == 0:
            return None
        return self.result()

    def regularise(self, tol=1e-6, time_limit=600, gap=1e-6, verbose=1, fix_dispatch=True):
        """Last stage: keep the optimal cost (W*), choose among the optimal prices the one closest to the spot price,
        min sum |x - p| (uniform: over t; per-consumer prices: over i and t).
        fix_dispatch=True: the members' dispatch of the previous stage is frozen (values within 1e-6 of a bound are snapped
        to it): 'the prices closest to the spot price that IMPLEMENT this dispatch'."""
        m = self.m
        if fix_dispatch:
            for info in self.mem.values():
                for vs in info["var"].values():
                    for t in T:
                        v = vs[t]; val = v.X
                        if abs(val - v.LB) < 1e-6: val = v.LB
                        elif abs(val - v.UB) < 1e-6: val = v.UB
                        v.LB, v.UB = val, val
        best = self.cost.getValue()
        m.addConstr(self.cost <= best + tol * max(1.0, abs(best)), name="keep_W")
        p = self.com.energy_price
        prices = [self.x] if not self.discriminate else list(self.xv.values())
        dist = []
        for k, xv in enumerate(prices):
            dk = m.addVars(T, lb=0.0, name=f"dist{k}")
            m.addConstrs((dk[t] >= xv[t] - float(p[t]) for t in T))
            m.addConstrs((dk[t] >= float(p[t]) - xv[t] for t in T))
            dist.append(dk)
        m.setObjective(gp.quicksum(dk[t] for dk in dist for t in T), GRB.MINIMIZE)
        return self.solve(time_limit, gap, verbose)

    def solve_lex(self, time_limit=600, gap=1e-6, verbose=0, tol=1e-6):
        """Lexicographic solve.
        Stage 1 (only if relax_ir): minimise the total IR violation  sum_i s_i      -> s*  (= 0 if IR is feasible)
        Stage 2                  : minimise the community cost (max welfare) subject to  sum_i s_i <= s* + tol
        Stage 3                  : regularise the prices (closest to the spot price) at that cost and that dispatch.
        Returns (result, info) with info = dict(s_star, status, ...); result is None if the model is infeasible."""
        m, info = self.m, {}
        if self.relax_ir:
            m.setObjective(gp.quicksum(self.s.values()), GRB.MINIMIZE)
            r = self.solve(time_limit, gap, verbose)
            if r is None:
                return None, dict(info, status=self.status)
            info["s_star"] = float(m.ObjVal)
            info["status1"], info["bound1"], info["gap1"] = self.status, float(m.ObjBound), self.last_gap
            m.addConstr(gp.quicksum(self.s.values()) <= info["s_star"] + tol, name="keep_s")
            m.setObjective(self.cost, GRB.MINIMIZE)
        r = self.solve(time_limit, gap, verbose)
        if r is None:
            return None, dict(info, status=self.status)
        info["status2"], info["gap2"] = self.status, self.last_gap
        info["cost_stage2"] = r["cost"]
        r = self.regularise(time_limit=time_limit, gap=gap, verbose=verbose)
        info["status"] = self.status
        return r, info

    def result(self):
        xi = {i: arr(v) for i, v in self.xv.items()}
        first = next(iter(xi.values()))
        out = dict(x=first if not self.discriminate else np.mean(list(xi.values()), axis=0), xi=xi,
                   Pimp=arr(self.Pi), Pexp=arr(self.Pe), e=arr(self.e), cost=float(self.cost.getValue()), members={})
        for i, info in self.mem.items():
            q = np.array([info["q"][t].getValue() for t in T])
            own = float(info["own"].getValue())
            out["members"][i] = dict(q=q, own=own, D=float(info["D"].getValue()), payment=float(np.dot(xi[i], q)),
                                     s=(self.s[i].X if i in self.s else 0.0), K=self.K.get(i, float("nan")),
                                     **{k: arr(v) for k, v in info["var"].items()})
        G = float(self.G.getValue())
        out["G"] = G
        out["budget"] = sum(r["payment"] for r in out["members"].values()) - G       # manager's budget  sum x q - G
        out["max_dual"] = max((abs(u.X) for u, _ in self.sos), default=0.0)       # must stay below dual_ub if a bound is used
        out["comp_residual"] = max((abs(u.X) * s.X for u, s in self.sos), default=0.0)
        return out