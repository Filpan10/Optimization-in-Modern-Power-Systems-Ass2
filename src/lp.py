import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class Solution:
    def __init__(self, x, obj, duals):
        self._x, self.obj, self._duals = x, obj, duals

    def x(self, idx):                      # values of a block of variables
        return self._x[np.asarray(idx)]

    def dual(self, name, key=None):        # d(objective)/d(rhs) of one constraint
        return self._duals[(name, key)]


class LP:
    def __init__(self):
        self.n = 0                         # number of variables so far
        self.lb, self.ub, self.c = [], [], []
        self.rows_eq, self.rows_ub = [], []

    def var(self, name, size, lb=0.0, ub=np.inf):
        """Add `size` variables; return their column indices."""
        lb = np.broadcast_to(np.asarray(lb, float), (size,))
        ub = np.broadcast_to(np.asarray(ub, float), (size,))
        idx = np.arange(self.n, self.n + size)
        self.n += size
        self.lb += list(lb); self.ub += list(ub); self.c += [0.0] * size
        return idx

    def cost(self, idx, coef):
        """Add coef * x[idx] to the objective (we always MINIMISE)."""
        idx = np.atleast_1d(idx)
        coef = np.broadcast_to(np.asarray(coef, float), idx.shape)
        for i, a in zip(idx, coef):
            self.c[int(i)] += float(a)

    def con(self, name, coefs, sense, rhs, key=None):
        """One constraint  sum(coefs[j] * x[j]) <sense> rhs.  coefs = {column: coefficient}."""
        coefs = {int(k): float(v) for k, v in coefs.items()}
        if sense == "==":
            self.rows_eq.append((coefs, rhs, name, key))
        elif sense == "<=":
            self.rows_ub.append((coefs, rhs, name, key, 1.0))
        else:                              # ">=" is stored as "<=" with all signs flipped
            self.rows_ub.append(({k: -v for k, v in coefs.items()}, -rhs, name, key, -1.0))

    def _mat(self, rows):
        r, c, v = [], [], []
        for i, row in enumerate(rows):
            for j, a in row[0].items():
                r.append(i); c.append(j); v.append(a)
        return coo_matrix((v, (r, c)), shape=(len(rows), self.n)).tocsr()

    def solve(self):
        kw = {}
        if self.rows_eq:
            kw.update(A_eq=self._mat(self.rows_eq), b_eq=[r[1] for r in self.rows_eq])
        if self.rows_ub:
            kw.update(A_ub=self._mat(self.rows_ub), b_ub=[r[1] for r in self.rows_ub])
        res = linprog(self.c, bounds=list(zip(self.lb, self.ub)), method="highs", **kw)
        if res.status != 0:
            raise RuntimeError(res.message)
        duals = {}
        for r, m in zip(self.rows_eq, res.eqlin.marginals if self.rows_eq else []):
            duals[(r[2], r[3])] = float(m)
        for r, m in zip(self.rows_ub, res.ineqlin.marginals if self.rows_ub else []):
            duals[(r[2], r[3])] = float(m) * r[4]   # undo the sign flip of ">=" rows
        return Solution(res.x, res.fun, duals)