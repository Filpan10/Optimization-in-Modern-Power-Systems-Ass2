# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

**Group 11** - Francis Koumoulis (s253310), Filippos Panagopoulos (s260285), Evangelos Kastas (s260265), Georgios Avatangelos (s260270)

Repository of **Group Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU). It contains the input data of
every question (in `data/`), the Assignment 1 data loader extended to a community and the scenario-generation module of
Question 3 (in `src/`), our models and experiment scripts, and the instructions below.
The assignment text (*Assignment 2 - Instructions* in DTU Learn) is the reference for the questions; this README documents
the data, the code conventions and **how to reproduce every number and figure of the report (one command per experiment)**.

## Contents

1. [Setup](#1-setup)
2. [Repository structure](#2-repository-structure)
3. [How to use the code](#3-how-to-use-the-code)
4. [Input data](#4-input-data)
5. [Code conventions](#5-code-conventions)
6. [Question 1 - reproduction](#6-question-1-models-r-i-c-sensitivity-study-and-settlement)
7. [Question 2 - reproduction](#7-question-2-posted-prices-dp)
8. [Question 3 - reproduction](#8-question-3-uncertainty)
9. [Use of AI tools and repository freeze](#9-use-of-ai-tools-and-repository-freeze)

## 1. Setup

### 1.1 Python environment

Use one of the two options (both install the same packages: Python 3.11, `gurobipy` >= 11, `numpy`, `pandas`, `matplotlib`).
`environment.yaml` / `requirements.txt` are the single source of dependencies.

**Option A - pip and venv**
```bash
python -m venv venv
source venv/bin/activate            # macOS / Linux
# venv\Scripts\activate.bat         # Windows cmd
# venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
```

**Option B - conda**
```bash
conda env create -f environment.yaml
conda activate 46750-a2
```

### 1.2 Gurobi licence

The code uses [Gurobi](https://www.gurobi.com) through the `gurobipy` package. **The restricted licence
shipped with the package (2000 variables/constraints) is not large enough for Questions 2 and 3** - sixteen
members' KKT systems with binaries, replicated per scenario. Request the
free [academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with your DTU
e-mail and activate it with `grbgetkey <your-key>` (on the DTU network or VPN) before you start. Every member's
problem is a linear program, so the single-level reformulations of Questions 2-3 are mixed-integer linear programs (KKT
conditions, big-M or SOS1 complementarity, strong-duality linearization of the payments); we use a time limit and a MIP gap.
Question 1 consists of linear programs only.

### 1.3 Check that everything works
```bash
python main.py                  # loads the base case (16 members, day d1) and prints a summary
python main.py --members        # ... plus the Assignment 1 summary of every member
python main.py --demo           # ... plus the scenario-generation demonstration (Question 3)
```

All commands in this README are run **from the repository root**.

## 2. Repository structure

```
main.py                        Entry point: load a community -> summarize
src/
  data_loader.py               load_community("base", day="d1") -> CommunityData:
                                 .members     one Assignment 1 InputData per member (same attribute names as in Assignment 1)
                                 .contract    ContractData: cap, penalty, discount, individual caps and shares of model I
  scenario_generation.py       Question 3: independent preference scenarios per member, merged into joint scenarios (numpy only)
  contract_model.py            OUR CODE (Gurobi): ContractModel(com, mode, beta, alpha, cap, share) with mode "R", "I" or "C"
  metrics.py                   OUR CODE: community and DSO metrics of a solved model (gain, peak, exceedance, DSO revenue, ...)
  dp_model.py, pricing.py      OUR CODE: Question 2, pricing problem DP and its variants (KKT/SOS1 MILP, one class DPModel)
  scenarios.py                 OUR CODE: Question 3, scenario sets (nested in-sample draws, out-of-sample set)
  sdp_model.py                 OUR CODE: Question 3, stochastic pricing models SDP^x (one class SDPModel)
  stochastic.py                OUR CODE: Question 3, second stage (optimistic joint LP), evaluation, wait-and-see cost, metrics
validate.py                    OUR CODE: validation checks V1-V8 of models R, I, C (Question 1)
q1_base.py                     OUR CODE: Question 1, base case (table, flows, figure)
q1_sweep.py                    OUR CODE: Question 1, sensitivity study over beta, cap and alpha
q1_settlement.py               OUR CODE: Question 1, settlement of the community contract (dual prices)
q2_validate.py                 OUR CODE: Question 2, validation of the MILP and of the variants
q2_stepA.py, q2_stepB.py       OUR CODE: Question 2, price-taking test at the prices of C, cap-only pricing problem
q2_variants.py                 OUR CODE: Question 2, three-step study on the base case
q2_sweep.py                    OUR CODE: Question 2, sensitivity to beta and the cap factor
q2_figures.py                  OUR CODE: Question 2, figures
q3_validate.py                 OUR CODE: Question 3, limit-case validation of the SDP models
q3_diag.py                     OUR CODE: Question 3, consistency of the frozen dispatch in every scenario
q3_step1.py                    OUR CODE: Question 3, deterministic baselines and their evaluation
q3_pattern.py                  OUR CODE: Question 3, dispatch-pattern models (N study, kappa and epsilon study)
q3_full_milp.py                OUR CODE: Question 3, full MILP (model size, gaps)
q3_members.py                  OUR CODE: Question 3, individual-rationality losses by member
q3_conditions.py               OUR CODE: Question 3, grid over the penalty and the uncertainty level
data/
  appliance_params.json        SHARED catalogue (Assignment 1 format): the loads FL_L1-FL_L4 (linear disutility 0.25-2.0 DKK/kWh), PV_01_S, BAT_01_S
  bus_params.json              SHARED connection point: day-1 prices and the grid tariffs (unchanged from Assignment 1)
  weekly_profiles.json         Seven days d1-d7 of prices, PV availability ratios and reference load factors
  params_community_base.json   The base-case community (16 members: 4 slopes x 4 asset classes) - the Assignment 1 case-file format (the only community shipped)
  dso_contract_params.json     The capacity limitation contract and the individual contracts of the benchmark model I
  preference_uncertainty_params.json   Question 3: uncertainty about the members' preference parameters
  community_base_case.png/.svg, setup_R.png/.svg, setup_I.png/.svg   Figures 1-3 of the assignment (reference, individual contracts, community contract; schematic)
  fig_q3_scenarios.png/.svg    Figure 4 of the assignment (how the scenarios of Question 3 are generated)
results/                       Written by our code (q1/, q2/, q3/ subfolders: CSV files, figures, logs of the runs reported)
report/                        LaTeX source of the report (Overleaf project)
requirements.txt, environment.yaml, .gitignore
```

Files marked "OUR CODE" are written by the group; everything else is the starter package, unchanged.
The models R, I and C of Question 1 are **one parametrized class** (`ContractModel`) with a `mode` switch, as the assignment asks;
the pricing problem and its variants (Question 2) are one class (`DPModel`) and the stochastic pricing models (Question 3) are one class (`SDPModel`).
Each member is one Assignment 1 consumer loaded into the same `InputData` class (Section 4), and the member constraints are built by a single
function (`add_member`) that all modes share.

## 3. How to use the code

**From a notebook or your own script** (run from the repository root):
```python
from src.data_loader import load_community
from src import scenario_generation as sg

com = load_community("base")                       # day d1
print(com.summary())
for m in com.members:                              # Assignment 1 InputData objects
    print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
for m in com_nb.members:
    for k in [k for k in vars(m) if k.startswith("battery_")]:
        setattr(m, k, None)

# Question 3: five joint scenarios with the members' reference profiles uncertain (the daily minimum follows); cL at its base value
app, par = com.raw["appliance_params"], com.raw["params"]
rules3 = sg.load_json("preference_uncertainty_params.json")
scenarios = sg.draw_preference_scenarios(app, par, rules3, n=5, seed=1)                  # quantities=("profile",) by default
# ... or tune the hyper-parameters per quantity and per member, draw, and merge yourself:
spec = sg.rules_to_spec(rules3, [c["consumer_id"] for c in par["consumers"]])
sg.set_rule(spec, "profile", None, n_scenarios=10, lo=0.9, hi=1.1, mean=1.0, kappa=4.0)  # all members
sg.set_rule(spec, "cL", "C4", n_scenarios=10, lo=0.6, hi=1.4, mean=1.0, kappa=2.0)       # one member; cL uncertain as a variation
scaling = sg.draw_scaling_scenarios(spec, seed=1)                 # {quantity: {consumer_id: array of theta}}
joint = sg.merge_scenarios(app, par, scaling, mode="aligned")     # joint scenarios with .index, .theta, .members
```

**Our models (Question 1):**
```python
from src.data_loader import load_community
from src.contract_model import ContractModel
from src.metrics import metrics

com = load_community("base", day="d1")
res_R = ContractModel(com, mode="R").solve()                         # no contract, members alone
res_I = ContractModel(com, mode="I").solve()                         # individual contracts
res_C = ContractModel(com, mode="C", beta=0.75, alpha=10).solve()    # community contract (also returns lam, mu, Pimp, Pexp, e)
print(metrics(com, res_C, com.contract.capacity_limit_kW, ref=res_R))
```

**Conventions.** The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
`InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
`ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
(price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
is P_DSO_t (`capacity_limit_kW`).

## 4. Input data

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.
The data files are used **as provided and never edited**.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...
  **Our choice for the battery end-of-day treatment: the state of charge at hour 24 equals the initial state of charge (SoC_24 = SoC_0).**

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |

Write each variation as a small function that returns a modified copy (`with_discount(com, 0.25)`, `without_batteries(com)`),
so that every variant is reproducible from a name and a value, and run your model class over the variants as named
configurations with outputs saved under `results/`. If you add appliances, communities or scenarios, follow the same
file structures and document them here (file, fields, units, seeds).

## 5. Code conventions

Data loading (`src/data_loader.py`), model building and solving (`src/contract_model.py`), metrics (`src/metrics.py`),
experiment scripts (root `*.py`) and plotting are kept separate; every function has a short docstring with inputs, outputs and units;
each experiment of the report runs with a single command and saves its outputs under `results/`; the seeds of every scenario set are
fixed and reported (Section 8); and the git history records everyone's contribution.

## 6. Question 1: models R, I, C, sensitivity study and settlement

Question 1 is deterministic: no random numbers and no seeds. All three models are linear programs solved with Gurobi.

**Models** (`src/contract_model.py`, class `ContractModel`, selected by `mode`):

| mode | Model | Description |
|---|---|---|
| `"R"` | reference | No contract: every member alone with the full tariffs. |
| `"I"` | individual contracts | Each member has the discounted tariffs (1 - beta) x tau and its own cap share_i x cap_t; kWh above it pay the discounted tariff plus alpha. |
| `"C"` | community contract | One meter: balance P_imp - P_exp - sum_i q_i = 0, cap row P_imp - e <= cap, penalty alpha x e. The duals of the balance (lambda_t) and of the cap row (mu_t) give the internal prices and the manager's budget. |

**Base case:** `load_community("base", day="d1")`, beta = 0.75, alpha = 10 DKK/kWh, cap = 9.39 kW (f = 1.3).
Battery end-of-day rule: SoC_24 = SoC_0.

### Reproduction: one command per experiment

| What | Command | Output in `results/q1/` | Used in the report |
|---|---|---|---|
| Validation of R, I and C (checks V1-V8) | `python validate.py` | printed to the terminal | Section 1.2 (validation) |
| Base case (day d1) | `python q1_base.py` | `base_metrics.csv`, `base_flows.csv`, `base_shift_by_slope.csv`, `fig_q1_base.png` | Section 1.3, Figure 1 |
| Sensitivity over beta, cap factor f, penalty alpha (and beta x cap) | `python q1_sweep.py` | `sweep_beta.csv`, `sweep_cap.csv`, `sweep_penalty.csv`, `sweep_beta_cap.csv`, `fig_q1_sweep_1d.png`, `fig_q1_sweep_2d.png` | Section 1.4, Figures 2-3 |
| Settlement of the community contract (dual prices) | `python q1_settlement.py` | `settlement.csv`, `settlement_by_assets.csv`, `settlement_by_slope.csv`, `settlement_summary.csv`, `fig_q1_settlement.png` | Section 1.5, Figure 4 |

Approximate run times on a laptop: validation about 1 min, base case a few seconds, sweep 1-2 min, settlement a few seconds.
Break-even values (beta, f, alpha) are printed by `q1_sweep.py`.

**Notes**
- *Alternative optima.* Where members are indifferent between hours, the cost is unique but derived metrics (e.g. the exceedance of R,
  per-member payments, DSO metrics at small alpha) can differ by a few tenths of a kWh between solvers or versions. Gains and break-evens are exact.
  The numbers in the report were produced with the Gurobi version of `environment.yaml` (>= 11).
- *Metrics basis.* Congestion metrics (peak, exceedance, hours above the cap) use the net flow at the connection point; DSO revenue uses the gross
  metered flows (tariffs plus penalties).

## 7. Question 2: posted prices (DP)

The manager posts one uniform price per hour x_t; every member reacts with its own linear program (follower). The bilevel problem is solved as one
MILP: KKT conditions of every member, complementarity as SOS1 sets (no big-M), payments linearised by strong duality, optimistic tie-break.
The variants (budget balance BB, individual rationality IR against R, relaxed IR, per-consumer prices) are switches of one class (`DPModel`, `src/dp_model.py`).
Battery end-of-day rule as in Question 1 (SoC_24 = SoC_0). Deterministic: no random numbers and no seeds.

### Reproduction: one command per experiment

| What | Command | Output in `results/q2/` | Used in the report |
|---|---|---|---|
| Validation of the MILP and of the variants | `python q2_validate.py` | `validation_variants.csv` (and the terminal) | Sections 2.1.4 and 2.2.1, Table 4 |
| Members as price takers at the internal prices of C; indifference of the members | `python q2_stepA.py` | `stepA_members.csv`, `indifference_member_hours.csv` | Sections 2.1.4 and 2.5 |
| Cap-only pricing problem (prices and checks) | `python q2_stepB.py` | `stepB_prices.csv`, `stepB_checks.csv` | Section 2.1.4, Table 4, Figure 6 |
| Three-step study on the base case (cap only, + BB, + BB + IR, per-consumer prices) | `python q2_variants.py` | `variants_summary.csv`, `variants_metrics.csv`, `variants_members.csv` | Section 2.3, Tables 5-7, Figure 5 |
| Sensitivity to the discount beta and the cap factor f (nine contracts) | `python q2_sweep.py` | `sweep.csv` | Section 2.4, Tables 8-9 |
| Figures of Question 2 | `python q2_figures.py` | `fig_q2_gains.png`, `fig_q2_prices.png`, `fig_q2_sensitivity.png` | Figures 5, 6, 7 |

Gurobi settings: 300 s per solve stage for the variants and 180 s in the sensitivity study; tolerances as in Appendix A of the report. Where the limit is
reached, the best solution and bound are reported and the report says that the result is not proven optimal.

## 8. Question 3: uncertainty

Uncertain quantity: the reference profile of every member, rho_t^theta_i with theta_i ~ Uniform(1-w, 1+w) (base w = 0.2; Beta with kappa = 2, mean 1);
the daily minimum follows; c_L is not uncertain. Models: SDP^E (expectation), SDP^CVaR (risk on the cost), SDP^CVaR-d (CVaR bound on the budget deficit)
and SDP^CC (chance constraint on the budget deficit), one class `SDPModel` (`src/sdp_model.py`). Baselines: deterministic prices DP+BB (x^BB) and
DP cap only (x^cap). Second stage: optimistic joint LP (each member within 1e-6 of its own optimum). The wait-and-see cost and the mean regret of the
baseline play the role of the EVPI (Table 11).
The results are produced with the dispatch-pattern method (`fix_dispatch_from`, band 1e-4 on interior variables), which gives feasible prices (an upper bound),
not the global optimum; the full MILP (600 s) does not converge and is reported as such (Tables 10 and 13).

**Seeds** (all scenario sets are nested and use common random numbers):

| Set | Seed | Size |
|---|---|---|
| in-sample, main draw | 1 | N = 2, 3, 5, 7, 10 (the first N scenarios of the draw of 10) |
| in-sample, second draw | 2 | N = 2, 3, 5, 7, 10 |
| out-of-sample (every model) | 100 | 100 scenarios |

### Reproduction: one command per experiment

| What | Command | Output in `results/q3/` | Used in the report |
|---|---|---|---|
| Limit-case validation of the SDP models | `python q3_validate.py` | printed to the terminal | Section 3.1.5 |
| Consistency of the frozen dispatch | `python q3_diag.py` | printed to the terminal | Section 3.1.5 |
| Baselines x^BB and x^cap on the 100 unseen scenarios | `python q3_step1.py` | `step1_prices.csv`, per-scenario CSV files | Section 3.2, Table 11 |
| N study (seed 1), kappa and epsilon study | `python q3_pattern.py 120` | `pattern_summary.csv`, `pattern_prices.csv`, `oos_pat_*.csv` | Tables 12 and 14 |
| N study, second in-sample draw (seed 2) | `python q3_pattern.py 120 seed_is=2` | `pattern_summary_seedis2.csv`, `pattern_prices_seedis2.csv`, `oos_pat_seedis2_*.csv` | Tables 12 and 14 |
| Full MILP: model size, incumbents, bounds, gaps | `python q3_full_milp.py` | `summary.csv`, `prices_models.csv`, `oos_*.csv` | Tables 10 and 13 |
| IR losses by member on the 100 unseen scenarios | `python q3_members.py > results/q3/q3_members_log.txt 2>&1` | `ir_by_member.csv`, `q3_members_log.txt` | Table 15 |
| Grid over the penalty alpha and the uncertainty level w | `python q3_conditions.py 1`, then `4`, then `0.25` | `conditions_summary.csv`, `cond_1.txt`, `cond_4.txt`, `cond_025.txt` | Tables 16 and 17 |

The logs of the runs reported (`q3_pattern_log.txt`, `q3_pattern_seed2.txt`, `q3_members_log.txt`, `cond_*.txt`) are in `results/q3/`.
Run times: each dispatch-pattern model takes 1-11 s (time limit 120 s); `q3_conditions.py` takes several minutes per penalty level and can be resumed;
`q3_full_milp.py` uses the full 600 s per model.

## 9. Use of AI tools and repository freeze

- **AI use.** AI assistance (Claude, Anthropic) was used for this assignment; the exact use is disclosed in the AI-use table of the report.
  All results were produced by running the code in this repository.
- **Repository freeze.** The repository is not modified after the deadline (Friday 4 December 2026, 23:59). The report refers to this repository.
