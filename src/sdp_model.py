"""Question 3: the stochastic pricing models SDP^x as ONE parametrised class (scenario-based extension of DP).

First stage  : one uniform price vector x_t (24 hours), posted before the scenario is known (same bounds as DP).
Second stage : for every in-sample scenario s (probability p_s) the 16 members answer x with their own LP, built with the scenario's
               reference profile, hourly bounds and daily minimum. Every (member, scenario) LP is replaced by its KKT system + SOS1 + the
               strong-duality payment, exactly as in DP (inherited `_add_follower`). Grid variables Pimp_s, Pexp_s, e_s per scenario.
Per scenario : own_s = sum of the members' own costs, G_s = cost at the connection point, Z_s = own_s + G_s (the community cost),
               pay_is = D_is - own_is (payment of member i), b_s = sum_i pay_is - G_s (manager's budget), J_is = D_is (member's cost),
               g_is = J_is - K_is (K_is = cost of member i without the contract in scenario s: model R).
Switches     : objective   "E"    min E[Z]
                           "CVaR" min (1-lam) E[Z] + lam CVaR_a[Z]                (Rockafellar-Uryasev)
               bb          True  -> E[b] = 0                                      (budget balance in expectation)
               ir          True  -> E[g_i] <= eps_i, eps_i >= 0, penalty omega_ir * sum_i eps_i in the objective (IR in expectation, relaxed)
               cc_bb       None | eps  -> P(deficit  -b_s > cc_bb_tol) <= eps     (chance constraint, indicator binaries z_s, sum z <= floor(eps N))
               cc_cap      None | eps  -> P(sum_t e_st > cc_cap_tol)   <= eps     (joint over the hours)
N = 1 with the expected scenario and bb=True, ir=False is the DP of Question 2 with budget balance.
"""
import dataclasses
import math

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from src.contract_model import ContractModel, arr, T
from src.dp_model import DPModel
from src.stochastic import benchmark_costs, realised_response


class SDPModel(DPModel):
    def __init__(self, com, scen_coms, probs=None, beta=None, alpha=None, cap=None, dual_ub=30.0,
                 objective="E", cvar_alpha=0.9, cvar_lambda=0.5, bb=True, ir=True, omega_ir=1.0, bb_tol=0.0, omega_bb=None, cvar_viol=None,
                 cc_bb=None, cc_bb_tol=0.0, cc_cap=None, cc_cap_tol=0.0):
        self.com, self.dual_ub, self.discriminate, self.hard_cap = com, dual_ub, False, False
        self.scen = list(scen_coms); self.N = len(self.scen)
        self.probs = np.full(self.N, 1.0 / self.N) if probs is None else np.asarray(probs, float)
        self.objective, self.cvar_alpha, self.cvar_lambda = objective, cvar_alpha, cvar_lambda
        self.bb, self.ir, self.omega_ir, self.bb_tol, self.omega_bb = bb, ir, omega_ir, bb_tol, omega_bb
        self.cc_bb, self.cc_bb_tol, self.cc_cap, self.cc_cap_tol = cc_bb, cc_bb_tol, cc_cap, cc_cap_tol
        self.cvar_viol = cvar_viol                                  # (a, kappa): CVaR_a[budget deficit] <= kappa  (bound on the tail of the violation)
        self.C = ContractModel(com, "C", beta=beta, alpha=alpha, cap=cap)
        self.pimp, self.pexp = self.C.prices()
        self.K, self.WS = [], []                                    # K[s][i], wait-and-see cost of scenario s
        for cs in self.scen:
            kR, cW = benchmark_costs(cs, beta=beta, alpha=alpha, cap=cap)
            self.K.append(kR); self.WS.append(cW)
        self.sos, self.mem, self.xv, self.s = [], {}, {}, {}
        self._build_sdp()

    # ------------------------------------------------------------------------------------------------------------
    def _build_sdp(self):
        com, C, N = self.com, self.C, self.N
        m = self.m = gp.Model("SDP")
        self.x = m.addVars(T, lb=[float(v) for v in self.pexp], ub=[float(v) for v in (self.pimp + C.alpha)], name="x")
        self.Pi, self.Pe, self.e = [], [], []
        self.Zs, self.Gs, self.owns, self.bs, self.pay = [], [], [], [], []
        for s, cs in enumerate(self.scen):
            Pi = m.addVars(T, lb=0.0, name=f"Pimp_{s}"); Pe = m.addVars(T, lb=0.0, name=f"Pexp_{s}"); e = m.addVars(T, lb=0.0, name=f"e_{s}")
            qs, own_s, pays = {}, 0, {}
            for d in cs.members:
                dd = dataclasses.replace(d, consumer_id=f"{d.consumer_id}__s{s}")       # unique names per scenario
                self.xv[dd.consumer_id] = self.x
                info = self._add_follower(dd)
                self.mem[(s, d.consumer_id)] = info
                qs[d.consumer_id] = info["q"]; own_s = own_s + info["own"]
                pays[d.consumer_id] = info["D"] - info["own"]          # payment sum_t x_t q_it = D_i - own_i (strong duality)
            m.addConstrs((Pi[t] - Pe[t] == gp.quicksum(qs[i][t] for i in qs) for t in T), name=f"balance_{s}")
            m.addConstrs((Pi[t] - e[t] <= float(C.cap[t]) for t in T), name=f"cap_{s}")
            capslack = m.addVars(T, lb=0.0, name=f"capslack_{s}")       # one net meter (as in DP): no simultaneous import/export, exact excess
            m.addConstrs((capslack[t] == float(C.cap[t]) - Pi[t] + e[t] for t in T), name=f"capslack_def_{s}")
            for t in T:
                m.addSOS(GRB.SOS_TYPE1, [Pi[t], Pe[t]]); m.addSOS(GRB.SOS_TYPE1, [e[t], capslack[t]])
            G_s = gp.quicksum(float(self.pimp[t]) * Pi[t] - float(self.pexp[t]) * Pe[t] + C.alpha * e[t] for t in T)
            self.Pi.append(Pi); self.Pe.append(Pe); self.e.append(e)
            self.owns.append(own_s); self.Gs.append(G_s); self.Zs.append(own_s + G_s); self.pay.append(pays)
            self.bs.append(gp.quicksum(pays.values()) - G_s)
        p = self.probs
        self.EZ = gp.quicksum(float(p[s]) * self.Zs[s] for s in range(N))
        obj = self.EZ
        if self.objective == "CVaR":                                # CVaR_a[Z] = eta + 1/(1-a) E[(Z - eta)^+]
            self.eta = m.addVar(lb=-GRB.INFINITY, name="eta"); self.u = m.addVars(N, lb=0.0, name="u")
            m.addConstrs((self.u[s] >= self.Zs[s] - self.eta for s in range(N)), name="cvar")
            self.CVaR = self.eta + gp.quicksum(float(p[s]) * self.u[s] for s in range(N)) / (1.0 - self.cvar_alpha)
            obj = (1.0 - self.cvar_lambda) * self.EZ + self.cvar_lambda * self.CVaR
        if self.bb:                                                 # budget balance in expectation: E[sum_i pay_is - G_s] = 0
            Eb = gp.quicksum(float(p[s]) * self.bs[s] for s in range(N))
            if self.omega_bb is not None:                           # soft: the imbalance |E[b]| is charged omega_bb per DKK (any prices are feasible)
                self.phi = m.addVar(lb=0.0, name="phi_bb")
                m.addConstr(self.phi >= Eb, name="BB_soft_up"); m.addConstr(self.phi >= -Eb, name="BB_soft_lo")
                obj = obj + self.omega_bb * self.phi
            elif self.bb_tol > 0:                                     # |E[b]| <= bb_tol (DKK/day): balanced up to a stated tolerance
                m.addConstr(Eb <= self.bb_tol, name="BB_exp_up"); m.addConstr(Eb >= -self.bb_tol, name="BB_exp_lo")
            else:
                m.addConstr(Eb == 0, name="BB_exp")
        if self.ir:                                                 # IR in expectation, relaxed: E[J_is - K_is] <= eps_i
            for d in com.members:
                i = d.consumer_id
                self.s[i] = m.addVar(lb=0.0, name=f"eps_{i}")
                m.addConstr(gp.quicksum(float(p[s]) * (self.mem[(s, i)]["D"] - self.K[s][i]) for s in range(N)) <= self.s[i], name=f"IR_{i}")
            obj = obj + self.omega_ir * gp.quicksum(self.s.values())
        if self.cvar_viol is not None:                              # CVaR_a of the deficit d_s = max(0, -b_s) bounded by kappa (Rockafellar-Uryasev)
            a_v, kappa = self.cvar_viol
            dv = m.addVars(N, lb=0.0, name="dv"); uv = m.addVars(N, lb=0.0, name="uv"); etav = m.addVar(lb=-GRB.INFINITY, name="etav")
            m.addConstrs((dv[s] >= -self.bs[s] for s in range(N)), name="deficit_def")
            m.addConstrs((uv[s] >= dv[s] - etav for s in range(N)), name="cvar_viol")
            m.addConstr(etav + gp.quicksum(float(p[s]) * uv[s] for s in range(N)) / (1.0 - a_v) <= float(kappa), name="cvar_viol_bound")
        self.z_bb, self.z_cap = None, None
        if self.cc_bb is not None:                                  # P(deficit > tol) <= eps, scenario approximation (Luedtke-Ahmed)
            self.z_bb = m.addVars(N, vtype=GRB.BINARY, name="zbb")
            for s in range(N):
                m.addGenConstrIndicator(self.z_bb[s], False, -self.bs[s], GRB.LESS_EQUAL, float(self.cc_bb_tol))
            m.addConstr(self.z_bb.sum() <= math.floor(self.cc_bb * N + 1e-9), name="cc_bb")
        if self.cc_cap is not None:                                 # P(cap exceeded by more than tol in any hour) <= eps  (joint over the hours)
            self.z_cap = m.addVars(N, vtype=GRB.BINARY, name="zcap")
            for s in range(N):
                m.addGenConstrIndicator(self.z_cap[s], False, gp.quicksum(self.e[s][t] for t in T), GRB.LESS_EQUAL, float(self.cc_cap_tol))
            m.addConstr(self.z_cap.sum() <= math.floor(self.cc_cap * N + 1e-9), name="cc_cap")
        self.cost = obj                                             # the full objective (also used by regularise)
        m.setObjective(obj, GRB.MINIMIZE)
        m.update()

    # ------------------------------------------------------------------------------------------------------------
    def size(self):
        m = self.m; m.update()
        return dict(N=self.N, members=len(self.com.members), variables=m.NumVars, binaries=m.NumBinVars, constraints=m.NumConstrs,
                    sos1_sets=m.NumSOS, indicators=m.NumGenConstrs, complementarity_pairs=len(self.sos))

    def warm_start_prices(self, x0, time_limit=120):
        """Feasible start: fix the prices at x0 (e.g. the DP prices), solve (every scenario then picks its optimistic response, duals included),
        use the full solution as MIP start, release the prices. Returns True if a start was found."""
        lo = {t: self.x[t].LB for t in T}; hi = {t: self.x[t].UB for t in T}
        for t in T:
            self.x[t].LB = self.x[t].UB = float(x0[t])
        m = self.m
        m.Params.OutputFlag, m.Params.TimeLimit, m.Params.MIPGap, m.Params.MIPFocus = 0, time_limit, 1e-4, 1      # focus: find a feasible solution
        m.optimize()
        self.start_status = m.Status
        ok = m.SolCount > 0
        m.Params.MIPFocus = 0
        if ok:
            vals = {v: v.X for v in m.getVars()}
        for t in T:
            self.x[t].LB, self.x[t].UB = lo[t], hi[t]
        if ok:
            for v, val in vals.items():
                v.Start = val
        return ok

    def fix_dispatch_from(self, x0, band=1e-4):
        """Freeze, in every scenario, the members' dispatch to their optimistic response to the prices x0 (e.g. the deterministic DP prices).
        The SOS1 sets then reduce to a known pattern and the model is an LP in the prices and duals (plus the binaries of a chance constraint):
        EXACT price tuning at this dispatch pattern. The result is a feasible solution of the full model, not a global optimum."""
        for s, cs in enumerate(self.scen):
            resp = realised_response(cs, x0, alpha=self.C.alpha)
            for d in cs.members:
                i = d.consumer_id
                for k, vs in self.mem[(s, i)]["var"].items():
                    for t in T:
                        v = vs[t]; val = float(resp["members"][i][k][t])
                        if abs(val - v.LB) < 1e-6: val = v.LB
                        elif abs(val - v.UB) < 1e-6: val = v.UB
                        if val == v.LB or val == v.UB:          # binding at a bound: fixed (this is the complementarity pattern)
                            v.LB, v.UB = val, val
                        else:                                   # interior: a tiny band, the face tolerance of the response is 1e-6
                            v.LB, v.UB = max(v.LB, val - band), min(v.UB, val + band)

    def run(self, time_limit=600, gap=1e-4, verbose=0, regularise=True):
        """Solve the objective; then (optional) the prices closest to the spot price among the optimal ones at the frozen scenario dispatches."""
        r = self.solve(time_limit, gap, verbose)
        info = dict(status=self.status, gap=self.last_gap, time=self.m.Runtime, objective=float(self.m.ObjVal) if r is not None else float("nan"),
                    bound=float(self.m.ObjBound) if r is not None else float("nan"))
        if r is not None and regularise:
            r = self.regularise(time_limit=min(time_limit, 120), gap=1e-6, verbose=verbose, fix_dispatch=True) or r
            info["status_reg"] = self.status
        return r, info

    def result(self):
        x = arr(self.x)
        out = dict(x=x, N=self.N, probs=self.probs, scen=[], eps={i: v.X for i, v in self.s.items()})
        for s in range(self.N):
            bud, G = float(self.bs[s].getValue()), float(self.Gs[s].getValue())
            mem = {}
            for d in self.com.members:
                i = d.consumer_id; info = self.mem[(s, i)]
                mem[i] = dict(J=float(info["D"].getValue()), own=float(info["own"].getValue()), K=self.K[s][i],
                              q=np.array([info["q"][t].getValue() for t in T]))
            out["scen"].append(dict(Z=float(self.Zs[s].getValue()), G=G, own=float(self.owns[s].getValue()), budget=bud, ws=self.WS[s],
                                    Pimp=arr(self.Pi[s]), Pexp=arr(self.Pe[s]), e=arr(self.e[s]), members=mem))
        Z = np.array([sc["Z"] for sc in out["scen"]])
        out["cost"] = float(np.dot(self.probs, Z))                  # in-sample expected community cost E[Z]
        out["Z"] = Z
        out["objective"] = float(self.m.ObjVal)
        out["E_budget"] = float(np.dot(self.probs, [sc["budget"] for sc in out["scen"]]))
        if self.objective == "CVaR":
            out["CVaR"] = float(self.CVaR.getValue())
        if self.z_bb is not None: out["z_bb"] = [int(round(v.X)) for v in self.z_bb.values()]
        if self.z_cap is not None: out["z_cap"] = [int(round(v.X)) for v in self.z_cap.values()]
        out["max_dual"] = max((abs(u.X) for u, _ in self.sos), default=0.0)
        out["comp_residual"] = max((abs(u.X) * s_.X for u, s_ in self.sos), default=0.0)
        return out