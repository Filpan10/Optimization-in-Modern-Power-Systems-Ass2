import gurobipy as gp
from src.data_loader import load_community
from src.contract_model import add_member

d = load_community("base").member("C1_PVB")
m = gp.Model()
m.Params.OutputFlag = 0
var, q, own = add_member(m, d, "C1_PVB")
m.setObjective(own, gp.GRB.MINIMIZE)
m.optimize()
print("Step 1 objective (expect 0.0):", m.ObjVal)