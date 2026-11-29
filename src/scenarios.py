"""Question 3: joint preference scenarios as CommunityData objects (the members of Assignment 2 with the scenario's parameters).

    draw(n, seed, quantities=("profile",), changes=None)   -> list of scenario dicts of scenario_generation.merge_scenarios
    scenario_community(com, scen)                          -> a copy of the community whose members have the scenario's reference profile,
                                                              hourly bounds, daily minimum (and disutility slope)
    expected_community(com)                                -> the deterministic baseline (theta = 1 everywhere) = com itself

The cap, the tariffs and the prices of the contract are known to the manager and are NOT uncertain: only the members' preferences are.
"""
import dataclasses

import numpy as np

from src import scenario_generation as sg


def _inputs(community="base", day="d1"):
    app = sg.load_json("appliance_params.json"); bus = sg.load_json("bus_params.json"); week = sg.load_json("weekly_profiles.json")
    com = sg.load_json(f"params_community_{community}.json"); rules = sg.load_json("preference_uncertainty_params.json")
    app_d, _ = sg.day_data(app, bus, week, day)          # the day's reference load factors (and its daily-minimum rule) in the catalogue
    return app_d, com, rules


def draw(n, seed, quantities=("profile",), changes=None, community="base", day="d1"):
    """n joint scenarios (aligned merging: scenario s takes draw s of every member). `changes` = list of dicts
    {quantity, consumer_id (or None = all), n_scenarios/lo/hi/mean/kappa ...} applied with sg.set_rule BEFORE drawing
    (the number of scenarios is always set to n for the uncertain quantities)."""
    app, com, rules = _inputs(community, day)
    ids = [m["consumer_id"] for m in com["consumers"]]
    spec = sg.rules_to_spec(rules, ids)
    for ch in (changes or []):
        ch = dict(ch); q = ch.pop("quantity"); cid = ch.pop("consumer_id", None)
        sg.set_rule(spec, q, cid, **ch)
    return sg.draw_preference_scenarios(app, com, rules, n=n, seed=seed, quantities=quantities, spec=spec, mode="aligned")


def scenario_community(com, scen):
    """The community under joint scenario `scen`: same members, contract and prices; the load of every member takes the scenario's
    reference profile, hourly bounds [max(Lmin, ref - D), min(Lmax, ref + D)], daily minimum (= its reference energy) and slope."""
    members = []
    for d in com.members:
        load = next(a for a in scen["members"][d.consumer_id].values() if "max_load_KWh_per_hour" in a)
        lmax = float(load["max_load_KWh_per_hour"])
        ref = lmax * np.asarray(load["reference_load_capacity_factor"], dtype=float)
        dev = float(d.max_hourly_deviation_kWh)
        members.append(dataclasses.replace(
            d, reference_load=ref, load_lower_kWh=np.maximum(d.load_min_kWh, ref - dev), load_upper_kWh=np.minimum(lmax, ref + dev),
            min_daily_energy_kWh=float(load["min_total_energy_per_day_kWh"]),
            linear_disutility=float(load["linear_disutility_DKK_per_kWh"])))
    return dataclasses.replace(com, members=members)


def expected_community(com):
    return com