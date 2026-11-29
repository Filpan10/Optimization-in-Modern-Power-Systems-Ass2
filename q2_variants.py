"""Question 2: the variants DP^x (one parametrised model), base case.
Run:  python q2_variants.py [time_limit] [dual_ub] [V2C V3C ...]   -> results/q2/variants_summary.csv, variants_members.csv
Variants (all with the cap; uniform prices unless stated):
  V0  cap only
  V1  cap + budget balance (BB)
  V2  cap + individual rationality vs R (IR)                    (no BB)
  V3  cap + BB + IR       -> lexicographic: min total IR violation s*, then max welfare, then regularise prices
  V4  cap + BB + IR with PER-CONSUMER prices x_it               (same lexicographic solve)
Strict IR is feasible  <=>  s* = 0.  The blocking members are those with s_i > 0."""
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.dp_model import DPModel
from src.contract_model import ContractModel
from src.metrics import metrics

OUT = Path(__file__).resolve().parent / "results" / "q2"
OUT.mkdir(parents=True, exist_ok=True)
TL = float(sys.argv[1]) if len(sys.argv) > 1 else 300          # time limit per stage (s)
DUAL_UB = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0    # finite bound on the duals/slacks in the SOS1 sets (0 = none)

com = load_community("base", day="d1")
rC = ContractModel(com, "C").solve()
costC = rC["cost"]
resR = ContractModel(com, "R").solve()
resI = ContractModel(com, "I").solve()
costR = resR["cost"]
KI = {i: r["total"] for i, r in resI["members"].items()}              # member cost with an individual contract (model I)
CAP = ContractModel(com, "C").cap
mrows = []                                                             # community metrics (same basis for the Q1 models and for DP)
for nm, res in (("R no contract", resR), ("I individual contracts", resI), ("C community (central)", rC)):
    mrows.append(dict(model=nm, **metrics(com, res, CAP, ref=resR)))
print(f"cost I = {resI['cost']:.4f}")
print(f"cost R = {costR:.4f}   cost C = {costC:.4f}   (welfare gain of C over R = {costR - costC:.4f})")

VARIANTS = {
    "V0 cap only":                dict(),
    "V1 +BB":                     dict(bb=True),
    "V2 +IR(R)":                  dict(ir="R", relax_ir=True),
    "V3 +BB+IR(R)":               dict(bb=True, ir="R", relax_ir=True),
    "V4 +BB+IR(R), per-consumer": dict(bb=True, ir="R", relax_ir=True, discriminate=True),
    # exact versions: the dispatch is frozen to the one of C (welfare-optimal), the problem is then an LP in prices and duals
    "V2C +IR(R), C dispatch":     dict(ir="R", relax_ir=True, fix_C=True),
    "V3C +BB+IR(R), C dispatch":  dict(bb=True, ir="R", relax_ir=True, fix_C=True),
}
START_FROM = {"V2 +IR(R)": "V0 cap only", "V3 +BB+IR(R)": "V1 +BB", "V4 +BB+IR(R), per-consumer": "V1 +BB"}   # feasible starting points
results = {}
rows, memrows = [], []
ONLY = sys.argv[3:]                                        # e.g.  python q2_variants.py 300 30 V2C V3C   (only these; V2, V3, V4 need V0/V1)
for name, kw in VARIANTS.items():
    if ONLY and name.split()[0] not in ONLY:
        continue
    t0 = time.time()
    kw = dict(kw); fix_C = kw.pop("fix_C", False)
    dp = DPModel(com, dual_ub=(DUAL_UB or None), **kw)
    if fix_C:
        dp.fix_dispatch_to(rC)
    elif not kw.get("ir"):
        dp.warm_start(rC)                                   # C's solution is feasible when there is no BB / IR
    elif START_FROM.get(name) in results:
        dp.warm_start_result(results[START_FROM[name]])     # a solution of an easier variant is feasible here (IR is relaxed)
    r, info = dp.solve_lex(time_limit=TL, verbose=0)
    dt = time.time() - t0
    if r is None:
        print(f"\n{name}: NO SOLUTION (status {info.get('status')}; 3 = infeasible, 9 = time limit reached without any solution)")
        rows.append(dict(variant=name, status=info.get("status"), time_s=dt))
        continue
    results[name] = r
    mrows.append(dict(model=name, **metrics(com, dict(r, mode="C", beta=dp.C.beta, alpha=dp.C.alpha), CAP, ref=resR)))
    p = com.energy_price
    dist = sum(np.abs(v - p).sum() for v in r["xi"].values()) if kw.get("discriminate") else np.abs(r["x"] - p).sum()
    s = {i: m["s"] for i, m in r["members"].items()}
    block = [i for i, v in s.items() if v > 1e-6]
    row = dict(variant=name, status=info["status"], s_star=info.get("s_star", 0.0), bound1=info.get("bound1"), gap1=info.get("gap1"), max_dual=r["max_dual"], strict_IR_feasible=bool(info.get("s_star", 0.0) < 1e-6),
               cost=r["cost"], welfare_loss_vs_C=r["cost"] - costC, gain_vs_R=costR - r["cost"], budget=r["budget"],
               n_blocking=len(block), blocking=" ".join(block), max_s=max(s.values()), sum_abs_x_minus_p=dist,
               gap_stage2=info.get("gap2"), time_s=dt)
    rows.append(row)
    for i, m in r["members"].items():
        memrows.append(dict(variant=name, member=i, K_R=m["K"], K_I=KI[i], J=m["D"], gain_vs_K=m["K"] - m["D"] if not np.isnan(m["K"]) else np.nan,
                            gain_vs_I=KI[i] - m["D"], s=m["s"], payment=m["payment"], own=m["own"], shifted_kWh=float(m["dev"].sum()),
                            pv_kWh=float(m["g"].sum()), battery_throughput_kWh=float(np.sum(m.get("ch", 0.0)) + np.sum(m.get("dis", 0.0)))))
    print(f"\n{name}: s*={row['s_star']:.4f}  cost={row['cost']:.4f}  loss vs C={row['welfare_loss_vs_C']:.4f}  budget={row['budget']:.4f}  "
          f"blocking={block}  sum|x-p|={dist:.3f}  ({dt:.0f}s)")

df = pd.DataFrame(rows).set_index("variant")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n", df.round(4).to_string())
df.round(6).to_csv(OUT / "variants_summary.csv")
pd.DataFrame(memrows).round(6).to_csv(OUT / "variants_members.csv", index=False)
dfm = pd.DataFrame(mrows).set_index("model")
print("\n", dfm.round(3).to_string())
dfm.round(6).to_csv(OUT / "variants_metrics.csv")