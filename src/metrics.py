"""Metrics of one solved model (R, I or C), all on the same basis."""
import numpy as np


def net_flow(res):
    """Netted community flow at the connection point F_t = sum_i q_it (kWh/h, > 0 = import)."""
    return sum(r["q"] for r in res["members"].values())


def metrics(com, res, cap, ref=None):
    """Community and DSO metrics.
    Congestion basis: the NETTED flow F_t (what the feeder carries and what the cap limits), F+ = max(F, 0).
    The DSO's revenue uses the gross metered flows of the model.  Cost in DKK/day, energy in kWh, power in kW."""
    F = net_flow(res)
    Fp = np.maximum(F, 0.0)
    b, a = res["beta"], res["alpha"]
    tau_i, tau_e = com.import_tariff, com.export_tariff
    if res["mode"] == "C":
        gimp, gexp, exc = res["Pimp"], res["Pexp"], res["e"].sum()
    else:
        gimp = sum(r["qimp"] for r in res["members"].values())
        gexp = sum(r["qexp"] for r in res["members"].values())
        exc = sum(r["e"].sum() for r in res["members"].values())
    tariff_rev = (1 - b) * (tau_i * gimp.sum() + tau_e * gexp.sum())
    out = dict(
        cost=res["cost"],                                                   # community's total cost = - welfare
        shifted_kWh=sum(r["dev"].sum() for r in res["members"].values()),
        disutility=sum(com.member(i).linear_disutility * r["dev"].sum() for i, r in res["members"].items()),
        net_import_kWh=Fp.sum(), gross_import_kWh=gimp.sum(), peak_kW=Fp.max(),
        exceed_kWh=np.maximum(Fp - cap, 0.0).sum(), hours_above=int((Fp > cap + 1e-6).sum()),
        dso_tariff_revenue=tariff_rev, dso_penalty_revenue=a * exc, dso_revenue=tariff_rev + a * exc,
    )
    if ref is not None:
        r = metrics(com, ref, cap)
        out["gain_vs_R"] = r["cost"] - out["cost"]                          # positive = community better off
        out["exceed_removed_kWh"] = r["exceed_kWh"] - out["exceed_kWh"]
        out["dso_revenue_given_up"] = r["dso_revenue"] - out["dso_revenue"]
        out["revenue_given_up_per_kWh_removed"] = (out["dso_revenue_given_up"] / out["exceed_removed_kWh"]
                                                   if out["exceed_removed_kWh"] > 1e-6 else float("nan"))
        out["peak_reduction_kW"] = r["peak_kW"] - out["peak_kW"]
    return out