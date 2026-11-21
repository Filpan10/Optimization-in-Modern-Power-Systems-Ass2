"""Validation of R, I and C (Question 1). Run:  python validate.py"""
import dataclasses as dc
import numpy as np
from src.data_loader import load_community
from src.contract_model import ContractModel
from src.metrics import metrics, net_flow

com = load_community("base", day="d1")
cap = com.contract.capacity_limit_kW
ref = com.contract.reference_model_R
R = ContractModel(com, "R").solve()

# V1: R against the numbers of the contract file
gross = sum(r["qimp"] for r in R["members"].values())
print("V1  R against the contract file")
print(f"    cost       {R['cost']:8.2f}   file {ref['cost_DKK']:8.2f}")
print(f"    import     {gross.sum():8.2f}   file {ref['daily_import_kWh']:8.2f}")
print(f"    peak       {gross.max():8.2f}   file {ref['peak_import_kW']:8.2f}")
print(f"    exceedance {np.maximum(gross - cap, 0).sum():8.2f}   file {ref['exceedance_kWh']:8.2f}  (alternative optima: the cost is unique)")

# V2: C without tariffs, discount, penalty and cap equals R without tariffs
z = dc.replace(com, members=[dc.replace(m, import_tariff=0.0, export_tariff=0.0) for m in com.members])
Rz = ContractModel(z, "R").solve()["cost"]
Cz = ContractModel(z, "C", beta=0, alpha=0, cap=1e6).solve()["cost"]
print(f"V2  C = R when nothing is charged:  C {Cz:.6f}  R {Rz:.6f}  difference {Cz - Rz:.2e}")

# V3: I without discount, penalty and cap equals R
I0 = ContractModel(com, "I", beta=0, alpha=0, cap=1e6).solve()["cost"]
print(f"V3  I = R without contract terms:   I {I0:.6f}  R {R['cost']:.6f}  difference {I0 - R['cost']:.2e}")

# V4: C with tariffs but no contract term is cheaper than R (netting saves tariffs)
C0 = ContractModel(com, "C", beta=0, alpha=0, cap=1e6).solve()["cost"]
print(f"V4  netting saves tariff:           C {C0:.2f} < R {R['cost']:.2f}  (saving {R['cost'] - C0:.2f} DKK)")

# V5: C is never more expensive than the sum of the individual contracts
worst = np.inf
for b in (0.0, 0.5, 1.0):
    for f in (0.8, 1.3, 2.0):
        for a in (0.0, 10.0):
            cp = cap * f / 1.3
            gap = ContractModel(com, "I", beta=b, alpha=a, cap=cp).solve()["cost"] - ContractModel(com, "C", beta=b, alpha=a, cap=cp).solve()["cost"]
            worst = min(worst, gap)
print(f"V5  C <= sum of I over 18 contracts: smallest (cost I - cost C) = {worst:.6f}  (must be >= 0)")

# V6, V7, V8 on the base case of C
C = ContractModel(com, "C").solve()
p, tau, b = com.energy_price, com.import_tariff, com.contract.tariff_discount_ratio
slack = [t for t in range(24) if C["Pimp"][t] > 0.01 and C["mu"][t] < 1e-9 and C["Pexp"][t] < 1e-9]
err = max(abs(C["lam"][t] - (p[t] + (1 - b) * tau)) for t in slack) if slack else float("nan")
print(f"V6  lambda = p + (1-beta) tau in importing hours with slack cap, hours {slack}: max error {err:.2e}")
pay = sum((C["lam"] * r["q"]).sum() for r in C["members"].values())
dso = (p + (1 - b) * tau) @ C["Pimp"] - (p - (1 - b) * com.export_tariff) @ C["Pexp"] + com.contract.penalty_DKK_per_kWh * C["e"].sum()
print(f"V7  budget: collected {pay:.4f} - paid to DSO {dso:.4f} = {pay - dso:.4f};   sum mu*cap = {(C['mu'] * cap).sum():.4f}")
print(f"V8  max |e - (Pimp - cap)+| = {np.abs(C['e'] - np.maximum(C['Pimp'] - cap, 0)).max():.2e};  hours with import AND export: {int(((C['Pimp'] > 1e-6) & (C['Pexp'] > 1e-6)).sum())}")

# base-case table
print("\nBase case (day d1)")
I = ContractModel(com, "I").solve()
for name, r in (("R", R), ("I", I), ("C", C)):
    m = metrics(com, r, cap, R)
    print(f"  {name}: cost {m['cost']:7.2f}  gain vs R {m['gain_vs_R']:7.2f}  peak {m['peak_kW']:5.2f} kW  exceedance {m['exceed_kWh']:6.2f} kWh  "
          f"hours above {m['hours_above']:2d}  DSO revenue {m['dso_revenue']:6.2f}")