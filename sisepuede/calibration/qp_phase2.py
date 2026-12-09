"""
sisepuede/calibration/qp_phase2.py

Phase-2 fuel-mix calibration via Quadratic Programming (v2)
-----------------------------------------------------------
Replaces v1's per-fraction direct ratio with a single QP that:

    - matches the IEA target shares for every (sector, fuel) cell
      simultaneously
    - regularises the solution toward the existing model defaults so
      under-determined many-to-one mappings (e.g. several SSP fuels ->
      one IEA "OIL" category) have a well-posed answer
    - enforces sum-to-1 per simplex group and non-negativity

Mathematical formulation
------------------------
    minimise   ||A f - b||^2  +  gamma * ||f - f_default||^2
    subject to sum_{j in g} f_j = 1   for every simplex group g
               f >= 0

where for every IEA target k = (sector S, fuel F):

    A[k, j] = E_s / E_S            if frac column j is in subsector s subset S
                                   and its SSP fuel suffix maps to IEA fuel F
            = 0                    otherwise
    b[k]    = C^IEA_{S,F} / C^IEA_{S,S}     (dimensionless target share)

and `f_default` is the current value of every frac column at
`year_target` (i.e. just before Phase 2 runs). E_S is the sector total
after Phase 1, E_s is the per-subsector total from the same model run.

Why `b` is normalised by the IEA sector total (and not by E_S as written
in an earlier draft of the technote): both `A @ f` and `b` are then
dimensionless shares in [0, 1] and the QP matches "model share of fuel F
within S" against "IEA share of fuel F within S". Normalising `b` by
`E_S` instead would bake the Phase-1 residual into Phase 2 (the QP would
push fractions to compensate for any Phase-1 over/under-estimate of the
sector total) and would also need an explicit TJ <-> PJ conversion since
C^IEA is in TJ while E_S is in PJ. Iteration already closes the small
Phase-1/Phase-2 coupling.

Efficiency correction (INDUSTRY)
--------------------------------
INEN fuel fractions split *useful* (point-of-use) energy, not fuel
consumption. The model converts each fuel through its efficiency factor
eta_f (efficfactor_enfu_industrial_energy_fuel_*; see
EnergyConsumption.project_energy_consumption_by_fuel_from_fuel_cats):

    consumption_f = demand * f_f / eta_f

so the share of fuel F in a category's consumption is

    s_f = (f_f / eta_f) / sum_g (f_g / eta_g).

A @ f only equals the model's consumption share when every eta is 1. For
Mexico 2022 eta_electricity = 2.41 and eta_coal = 0.60, so an electricity
fraction of 0.48 is a consumption share of ~0.25. For INDUSTRY columns the
QP therefore solves in consumption-share space: `f_default` returned by
build_qp_inputs holds s (not f), the solver works on s, and
consumption_shares_to_fracs() maps the solution back to fractions via
f_f proportional to s_f * eta_f before write-back. The mapping is exact
and one-to-one within each simplex group. TRANSPORT uses eta = 1
(identity).

Heat correction (RESIDENT / COMMPUB)
------------------------------------
SCOE fractions (frac_scoe_heat_energy_{cat}_*) split *heat* only, each
fuel through its own efficiency (efficfactor_scoe_heat_energy_{cat}_*),
and the sector also consumes appliance electricity that no fraction
controls (EnergyConsumption.project_scoe). With T the sector's consumption
(energy_consumption_scoe_{cat}) and H its heat-fuel consumption,

    output_f = kappa * f_f / eta_f              non-electric heat fuel f
    output_electricity = kappa * f_e / eta_e + appliances
    H = kappa * sum_f (f_f / eta_f),            appliances = T - H

kappa (heat demand, scalars and the fraction-sum normalisation folded
together) is measured from the model's per-fuel outputs: every
non-electric heat fuel gives the same value (spread 0 on MEX, IDN, PER,
MAR, EGY, LBY, TZA 2022). scoe_heat_view() computes it.

The QP columns become shares of heat consumption (summing to 1 over the
simplex), the A entries become H / E_S instead of T / E_S, and the
constant appliances / E_S is taken off b for the ELECTR row. A @ s + that
constant then equals the model's fuel shares exactly. A category whose
kappa is <= 0 (zero or negative heat demand), that has no non-electric
heat fuel to measure kappa from, or whose kappa differs across fuels is
left out of the QP (status skipped_scoe_*) and its fractions are unchanged:
moving them cannot move its fuel mix the way the QP assumes.

Appliance knob (default on). Appliance electricity is a placeholder in
many inputs (consumpinit appliance = heat in MEX, PER, TZA). With
scoe_appliance_knob the QP also solves the appliance share x = appliances
/ T: heat columns become sector shares z_f = (1 - x) * heat share, an
appliance pseudo-column holds x (A = T / E_S on ELECTR, eff 0), and the
group's sum constraint becomes sum z + x = 1 (weighted form in
partial_sum). apply_scoe_appliance_solution writes x back by rescaling the
category's appliance and heat consumpinit fields so that, with the new
heat fractions, appliances = x T and heat = (1 - x) T: the sector total
Phase 1 matched is kept.

Shares are always taken over the whole registry simplex. In partial_sum
mode the siblings without IEA targets are not QP columns, so their
weight enters as `out_weight`, and solve_phase2_qp replaces the plain
partial-sum constraint with a weighted one that keeps those siblings'
fractions fixed while the consumption denominator moves (see its
docstring). VariableSpec bounds stay bounds on the fractions; for mapped
groups they are imposed as exact linear constraints on s.

Wiring back into the model
--------------------------
The QP returns a vector of fractions at the calibration year only. To
write the solution back to df_in we follow the same approach as v1:
compute scale_j = f_solved[j] / f_default[j] and apply it across all
time periods, letting Aitchison renormalisation (apply_perturbations)
restore the simplex constraint. Columns whose default is essentially
zero are skipped with a warning -- scaling cannot recover from zero.

Solver
------
cvxpy + OSQP
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set, Tuple

from sisepuede.calibration._derived_outputs import (
    FRAC_SUFFIX_TO_ENFU_FUEL,
    INEN_EFFICIENCY_FIELD_FMT,
)
from sisepuede.calibration._df_helpers import (
    signed_sum_fields_at_time_period,
    sum_fields_at_time_period,
)
from sisepuede.calibration._iea_fuel_map import FUEL_SUFFIX_TO_IEA, IEA_FUEL_MAP
from sisepuede.calibration._simplex_registry import SimplexRegistry
from sisepuede.calibration.calibration_group import CalibrationPlan
from sisepuede.calibration.sensitivity import VariableSpec, apply_perturbations


# Order fuel suffixes longest-first so e.g. "hydrocarbon_gas_liquids" is
# matched before "gas". Built once at import time.
_FUEL_SUFFIXES_LONGEST_FIRST: List[str] = sorted(
    FUEL_SUFFIX_TO_IEA.keys(), key=len, reverse=True
)


# Map IEA balance code -> (frac column prefix, SSP subsector total prefix).
# The frac prefix identifies the input columns whose fractions sum to 1
# within each simplex group; the SSP prefix identifies model-output fields
# from which we compute per-subsector total energy (E_s).
#
# AGRICULT is intentionally absent: it is a scalar Phase-1 target with no
# fuel-mix simplex columns of its own. Agriculture's frac columns
# (frac_inen_energy_agriculture_and_livestock_{fuel}) share the
# `frac_inen_energy_` prefix, but build_energy_calibration_plan excludes
# them from the industry__{fuel} groups (commit f0e1321), so they never
# enter the QP; the IEA crosswalk has no (AGRICULT, FUEL) target either.
_BALANCE_TO_PATTERNS: Dict[str, Dict[str, str]] = {
    "INDUSTRY": {
        "frac_prefix":   "frac_inen_energy_",
        "ssp_total_fmt": "energy_consumption_inen_{sub}",
    },
    "TRANSPORT": {
        "frac_prefix":   "frac_trns_fuelmix_",
        "ssp_total_fmt": "energy_consumption_trns_{sub}_",  # any fuel suffix
    },
    "RESIDENT": {
        "frac_prefix":   "frac_scoe_heat_energy_residential_",
        "ssp_total_fmt": "energy_consumption_scoe_residential",
    },
    "COMMPUB": {
        "frac_prefix":   "frac_scoe_heat_energy_commercial_municipal_",
        "ssp_total_fmt": "energy_consumption_scoe_commercial_municipal",
    },
}


# Per-balance input field holding each fuel's efficiency factor, used to
# convert fractions of useful energy into shares of fuel consumption (see
# "Efficiency correction" in the module docstring). Balances not listed
# here are treated as eta = 1.
_EFFICIENCY_FIELD_FMT: Dict[str, str] = {
    "INDUSTRY": INEN_EFFICIENCY_FIELD_FMT,
    "RESIDENT": "efficfactor_scoe_heat_energy_residential_{fuel}",
    "COMMPUB":  "efficfactor_scoe_heat_energy_commercial_municipal_{fuel}",
}

# Per balance, frac-column fuel suffixes whose efficiency field uses a
# different fuel name. INEN efficiencies are per ENFU fuel (shared with
# _derived_outputs); SCOE efficiencies reuse the frac suffix.
_FRAC_SUFFIX_TO_EFFICIENCY_FUEL: Dict[str, Dict[str, str]] = {
    "INDUSTRY": FRAC_SUFFIX_TO_ENFU_FUEL,
}

# SCOE heat correction (module docstring "Heat correction").
# Balance -> SCOE category in frac / efficiency / total fields, and
# category -> ENFU subsector name in the per-fuel output fields.
_SCOE_CATEGORY: Dict[str, str] = {
    "RESIDENT": "residential",
    "COMMPUB":  "commercial_municipal",
}
_SCOE_ENFU_SUBSECTOR: Dict[str, str] = {
    "residential":          "residential",
    "commercial_municipal": "commercial_and_public",
}
SCOE_FUEL_OUTPUT_FMT = "energy_demand_enfu_subsector_total_pj_scoe_{sub}_fuel_{fuel}"
SCOE_TOTAL_FMT = "energy_consumption_scoe_{cat}"
# Heat fuel that also carries appliance consumption.
_SCOE_APPLIANCE_FUEL = "electricity"
# Max relative spread of kappa across non-electric heat fuels.
SCOE_KAPPA_RTOL = 1e-6
# Per-category consumpinit fields: appliance electricity and useful heat.
# Each category has one of each (per household for residential, per GDP
# for commercial_municipal / other_se).
SCOE_CONSUMPINIT_PREFIX = "consumpinit_scoe_"
SCOE_APPLIANCE_SUFFIX_FMT = "_{cat}_elec_appliances"
SCOE_HEAT_SUFFIX_FMT = "_{cat}_heat_energy"
# Pseudo-column for the appliance knob (not an input field; see
# build_qp_inputs step 8 and apply_scoe_appliance_solution).
SCOE_APPLIANCE_COL_FMT = "__scoe_appliance_share_{balance}"


##########################
#    EFFICIENCY MAPPING  #
##########################

def _default_mapped(eff: np.ndarray, sector_indices: List[np.ndarray]) -> np.ndarray:
    """A group needs the mapping unless all its efficiencies are 1."""
    return np.array([not np.allclose(eff[idx], 1.0) for idx in sector_indices],
                    dtype=bool)


def fracs_to_consumption_shares(
    f: np.ndarray,
    eff: np.ndarray,
    sector_indices: List[np.ndarray],
    mapped: Optional[np.ndarray] = None,
    out_weight: Optional[np.ndarray] = None,
    out_mass: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map fractions of useful energy to shares of fuel consumption.

    Within each simplex group g,

        s_j = (f_j / eta_j) / D_g * M_g,   D_g = sum over the whole simplex
                                                 of f_k / eta_k
                                           M_g = the simplex's fraction sum

    so a simplex that does not sum to 1 keeps its sum. In full_simplex mode
    every sibling is a QP column and D_g, M_g come from `f` alone. In
    partial_sum mode some siblings are not QP columns; pass their totals
    as `out_weight[g]` (sum f/eta) and `out_mass[g]` (sum f) so the shares
    are taken against the whole simplex.

    Groups with `mapped[g]` False are returned unchanged (default: groups
    whose efficiencies are all 1).

    Returns
    -------
    s         : ndarray (n,)   shares for mapped groups, `f` elsewhere
    out_share : ndarray (G,)   per group, the share (consumption share for
                               mapped groups, fraction otherwise) held by
                               siblings outside the QP; 0 in full_simplex
    """
    f = np.asarray(f, dtype=float)
    G = len(sector_indices)
    if mapped is None:
        mapped = _default_mapped(eff, sector_indices)
    r_w = np.zeros(G) if out_weight is None else np.asarray(out_weight, float)
    r_m = np.zeros(G) if out_mass is None else np.asarray(out_mass, float)
    s = f.copy()
    out_share = r_m.copy()
    for g, idx in enumerate(sector_indices):
        if not mapped[g]:
            continue
        w = np.clip(f[idx], 0.0, None) / eff[idx]
        tot = w.sum() + r_w[g]
        if tot > 0.0:
            mass = f[idx].sum() + r_m[g]
            s[idx] = w / tot * mass
            out_share[g] = r_w[g] / tot * mass
    return s, out_share


def consumption_shares_to_fracs(
    s: np.ndarray,
    eff: np.ndarray,
    sector_indices: List[np.ndarray],
    frac_mass: Optional[np.ndarray] = None,
    mapped: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Inverse of fracs_to_consumption_shares.

    Within each mapped group, f_j = s_j * eta_j * F_g / sum_k (s_k * eta_k),
    where F_g = `frac_mass[g]` is the fraction sum the QP columns must keep
    (1 in full_simplex; the default partial sum in partial_sum). Default
    F_g = sum s[idx] (the full_simplex case). In partial_sum mode the solver
    constraint (see solve_phase2_qp) makes these fractions reproduce the
    shares `s` exactly while leaving siblings outside the QP untouched.
    """
    s = np.asarray(s, dtype=float)
    if mapped is None:
        mapped = _default_mapped(eff, sector_indices)
    f = s.copy()
    for g, idx in enumerate(sector_indices):
        if not mapped[g]:
            continue
        w = np.clip(s[idx], 0.0, None) * eff[idx]
        tot = w.sum()
        if tot > 0.0:
            mass = s[idx].sum() if frac_mass is None else float(frac_mass[g])
            f[idx] = w / tot * mass
    return f


def _efficiency_per_column(
    columns: List[str],
    df_in: pd.DataFrame,
    time_period: int,
) -> Tuple[np.ndarray, List[str]]:
    """eta per QP column at time_period (1.0 for balances without an
    efficiency field). Returns (eff, columns_missing_efficiency)."""
    eff = np.ones(len(columns))
    missing: List[str] = []
    for j, c in enumerate(columns):
        parsed = parse_frac_column(c)
        if parsed is None:
            continue
        bal, _, suf, _ = parsed
        fmt = _EFFICIENCY_FIELD_FMT.get(bal)
        if fmt is None:
            continue
        field = fmt.format(
            fuel = _FRAC_SUFFIX_TO_EFFICIENCY_FUEL.get(bal, {}).get(suf, suf)
        )
        eta = (
            sum_fields_at_time_period(df_in, time_period, [field])
            if field in df_in.columns else 0.0
        )
        if eta > 0.0:
            eff[j] = eta
        else:
            missing.append(c)
    return eff, missing


def scoe_heat_view(
    df_in: pd.DataFrame,
    df_out: pd.DataFrame,
    time_period: int,
    balance: str,
) -> Dict[str, object]:
    """Split a SCOE balance's consumption into heat fuels and appliances.

    See "Heat correction" in the module docstring. Returns a dict with

        status        "corrected", or why the category is left out of the
                      QP: "no_nonelectric_heat", "nonpositive_heat",
                      "inconsistent_kappa", "zero_total"
        total         T, energy_consumption_scoe_{cat}
        kappa         consumption per unit of f/eta (weighted mean)
        kappa_spread  (max - min) / |kappa| over non-electric heat fuels
        heat          H = kappa * sum (f / eta) over the whole heat simplex
        appliances    T - H
        heat_share    H / T
        frac_sum      sum of the (clipped) heat fractions
        useful_heat   kappa * frac_sum: heat consumption is
                      useful_heat * sum(f / eta) / sum(f) for any fractions
        appliance_fields, heat_fields
                      consumpinit fields of this category in df_in

    Fractions are clipped at 0; a missing or non-positive efficiency is
    treated as 1 (build_qp_inputs warns about those).
    """
    cat = _SCOE_CATEGORY[balance]
    prefix = _BALANCE_TO_PATTERNS[balance]["frac_prefix"]
    eff_fmt = _EFFICIENCY_FIELD_FMT[balance]
    out_sub = _SCOE_ENFU_SUBSECTOR[cat]
    T = sum_fields_at_time_period(df_out, time_period, [SCOE_TOTAL_FMT.format(cat=cat)])
    view: Dict[str, object] = {"balance": balance, "time_period": time_period,
                               "total": T}
    if T <= 0.0:
        view["status"] = "zero_total"
        return view

    view["appliance_fields"] = [
        c for c in df_in.columns if c.startswith(SCOE_CONSUMPINIT_PREFIX)
        and c.endswith(SCOE_APPLIANCE_SUFFIX_FMT.format(cat=cat))
    ]
    view["heat_fields"] = [
        c for c in df_in.columns if c.startswith(SCOE_CONSUMPINIT_PREFIX)
        and c.endswith(SCOE_HEAT_SUFFIX_FMT.format(cat=cat))
    ]
    weight_total = 0.0
    frac_sum = 0.0
    kappas: List[float] = []
    weights: List[float] = []
    for c in df_in.columns:
        if not c.startswith(prefix):
            continue
        fuel = c[len(prefix):]
        f = max(sum_fields_at_time_period(df_in, time_period, [c]), 0.0)
        frac_sum += f
        e_field = eff_fmt.format(fuel=fuel)
        eta = (sum_fields_at_time_period(df_in, time_period, [e_field])
               if e_field in df_in.columns else 0.0)
        w = f / (eta if eta > 0.0 else 1.0)
        weight_total += w
        if fuel == _SCOE_APPLIANCE_FUEL or w <= 0.0:
            continue
        out_field = SCOE_FUEL_OUTPUT_FMT.format(
            sub=out_sub, fuel=FRAC_SUFFIX_TO_ENFU_FUEL.get(fuel, fuel),
        )
        if out_field not in df_out.columns:
            continue
        kappas.append(sum_fields_at_time_period(df_out, time_period, [out_field]) / w)
        weights.append(w)

    if not kappas:
        view["status"] = "no_nonelectric_heat"
        return view
    kappa = float(np.dot(kappas, weights) / np.sum(weights))
    spread = (float((max(kappas) - min(kappas)) / abs(kappa))
              if kappa != 0.0 else float("inf"))
    H = kappa * weight_total
    view.update(kappa=kappa, kappa_spread=spread, heat=H,
                appliances=T - H, heat_share=H / T,
                frac_sum=frac_sum, useful_heat=kappa * frac_sum)
    if kappa <= 0.0:
        view["status"] = "nonpositive_heat"
    elif spread > SCOE_KAPPA_RTOL:
        view["status"] = "inconsistent_kappa"
    else:
        view["status"] = "corrected"
    return view


##########################
#    PARSING             #
##########################

def parse_frac_column(col: str) -> Optional[Tuple[str, str, str, str]]:
    """Return (balance_code, subsector, ssp_fuel_suffix, iea_fuel) or None.

    Column-name conventions are documented in build_energy_calibration_plan.
    The fuel suffix can itself contain underscores (e.g.
    "hydrocarbon_gas_liquids", "natural_gas", "solid_biomass"), so we strip
    the longest matching known suffix from the end first, then read off the
    remaining body as the subsector key.
    """
    body = None
    balance = None
    for bal, pat in _BALANCE_TO_PATTERNS.items():
        if col.startswith(pat["frac_prefix"]):
            body = col[len(pat["frac_prefix"]):]
            balance = bal
            break
    if body is None:
        return None

    for suf in _FUEL_SUFFIXES_LONGEST_FIRST:
        if body == suf:
            # No subsector segment (e.g. SCOE residential single-cat columns
            # already have the cat folded into the prefix -> body is just
            # the fuel suffix).
            return (balance, "", suf, FUEL_SUFFIX_TO_IEA[suf])
        tail = "_" + suf
        if body.endswith(tail):
            sub = body[: -len(tail)]
            return (balance, sub, suf, FUEL_SUFFIX_TO_IEA[suf])
    return None


##########################
#    BUILD QP INPUTS     #
##########################

def _subsector_total(
    df_out: pd.DataFrame,
    time_period: int,
    balance: str,
    subsector: str,
) -> float:
    """E_s for one (balance, subsector). Returns 0.0 if no fields match."""
    pat = _BALANCE_TO_PATTERNS.get(balance)
    if pat is None:
        return 0.0

    fmt = pat["ssp_total_fmt"]

    if balance == "TRANSPORT":
        # No single per-mode total in SSP outputs; sum every fuel-specific
        # field for this mode: energy_consumption_trns_{mode}_*
        prefix = fmt.format(sub=subsector)
        fields = [c for c in df_out.columns if c.startswith(prefix)]
        return sum_fields_at_time_period(df_out, time_period, fields)

    if balance == "INDUSTRY":
        field = fmt.format(sub=subsector)
        return sum_fields_at_time_period(df_out, time_period, [field])

    # RESIDENT / COMMPUB: a single SSP total per balance (no per-subsector split).
    # AGRICULT is intentionally not handled here -- see the comment on
    # _BALANCE_TO_PATTERNS for why.
    return sum_fields_at_time_period(df_out, time_period, [fmt])


def _scoe_group_balances(
    columns: List[str],
    sector_indices: List[np.ndarray],
    scoe_views: Dict[str, dict],
) -> Dict[int, str]:
    """Simplex groups (index into sector_indices) holding the heat
    fractions of a corrected SCOE balance -> that balance."""
    out: Dict[int, str] = {}
    for g, idx in enumerate(sector_indices):
        for bal, view in scoe_views.items():
            if view.get("status") != "corrected":
                continue
            prefix = _BALANCE_TO_PATTERNS[bal]["frac_prefix"]
            if len(idx) and all(columns[j].startswith(prefix) for j in idx):
                out[g] = bal
    return out


SIMPLEX_MODE_PARTIAL = "partial_sum"
SIMPLEX_MODE_FULL    = "full_simplex"
_VALID_SIMPLEX_MODES = (SIMPLEX_MODE_PARTIAL, SIMPLEX_MODE_FULL)

# Row-sum tolerance below which a simplex group is treated as "fully zero"
ZERO_SIMPLEX_TOL = 1e-9


def build_qp_inputs(
    plan: CalibrationPlan,
    df_in: pd.DataFrame,
    df_out: pd.DataFrame,
    time_period: int,
    crosswalk,
    iea_tj: Dict[Tuple[str, str], float],
    simplex_registry: SimplexRegistry,
    simplex_mode: str = SIMPLEX_MODE_FULL,
    efficiency_correction: bool = True,
    scoe_appliance_knob: bool = True,
) -> Dict[str, object]:
    """Build the matrices and vectors for the Phase-2 QP.

    Iterates over plan.simplex_groups(): each such group corresponds to one
    IEA target (S, F) and contributes one row of A and one entry of b.
    Columns of A are the union of all frac columns referenced by simplex
    groups whose targets we can score.

    Returns
    -------
    dict with keys:
        columns         : List[str]             order of columns in A and f
        A               : np.ndarray (m, n)
        b               : np.ndarray (m,)
        f_default       : np.ndarray (n,)       QP starting point. For INDUSTRY,
                                                RESIDENT and COMMPUB columns
                                                (when efficiency_correction is
                                                on) these are consumption
                                                shares, not fractions -- map a
                                                solution back with
                                                consumption_shares_to_fracs().
        f_default_frac  : np.ndarray (n,)       the input fractions themselves
        eff_per_col     : np.ndarray (n,)       eta used for the mapping (1.0
                                                where no correction applies)
        sector_indices  : List[np.ndarray]      column-index arrays per simplex
                                                group id (for sum-to-1 constraints)
        eff_mapped      : np.ndarray (G,) bool  per group: True if its columns
                                                are consumption shares
        out_share_default : np.ndarray (G,)     per group: default share held by
                                                registry siblings outside the
                                                QP (0 in full_simplex)
        frac_mass       : np.ndarray (G,)       per group: fraction sum the QP
                                                columns keep (1 in full_simplex,
                                                the default partial sum in
                                                partial_sum)
        target_keys     : List[Tuple[str,str]]  the IEA targets indexing rows of A
        skipped         : List[dict]            diagnostic records for dropped groups
        scoe_views      : Dict[str, dict]       per SCOE balance, scoe_heat_view()
                                                (empty when efficiency_correction
                                                is off)

        scoe_appliance_cols : Dict[str, int]   per SCOE balance with the
                                                appliance knob, the index of its
                                                appliance-share pseudo-column
                                                (SCOE_APPLIANCE_COL_FMT; eff 0;
                                                not an input field -- see
                                                apply_scoe_appliance_solution)

    With efficiency_correction on, SCOE balances get the heat correction
    (module docstring), and a category scoe_heat_view() does not mark
    "corrected" is skipped (status "skipped_scoe_<reason>"). With
    scoe_appliance_knob on (default) and appliances > 0, the appliance
    share of the sector is a QP variable: heat columns are sector shares
    (heat share x heat_share), the pseudo-column holds appliances / T with
    A = T / E_S on ELECTR, and the group's sum constraint covers both.
    Otherwise appliances are a constant: A entries are H / E_S and b for
    ELECTR is reduced by appliances / E_S.
    """
    # 1. Pre-pass: identify registry gids whose entire simplex has zero
    # mass at this time_period. With no mass anywhere in the slice there
    # is nothing to scale (multiplicative knobs can't lift zero) and
    # nothing to redistribute, so these gids are unconditionally
    # excluded: any plan-group column belonging to one is dropped before
    # the aggregation row is built, and the full_simplex sibling
    # expansion below never sees them. Done per-gid (not per-plan-group)
    # because a plan group's columns can span multiple registry gids,
    # and we want to catch a zero gid even when it's only one of them.
    zero_gids: Set[int] = set()
    for gid in simplex_registry.group_ids:
        registry_cols = [
            c for c in simplex_registry.columns_in_group(gid)
            if c in df_in.columns
        ]
        if not registry_cols:
            continue
        mass = sum(
            sum_fields_at_time_period(df_in, time_period, [c])
            for c in registry_cols
        )
        if mass <= ZERO_SIMPLEX_TOL:
            zero_gids.add(gid)

    # 2. Pick eligible simplex groups (have IEA target + crosswalk + total)
    eligible: List[Tuple[object, str, str, float, float, List[str]]] = []
    skipped: List[dict] = []
    scoe_views: Dict[str, dict] = {}

    for gid in sorted(zero_gids):
        skipped.append({"phase": 2,
                        "status": "skipped_fully_zero_simplex",
                        "gid": gid})

    for group in plan.simplex_groups():
        if not group.iea_targets:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_no_targets"})
            continue

        bal, prod = group.iea_targets[0]

        if bal not in _BALANCE_TO_PATTERNS:
            # QP currently scopes consumption-side balances only.
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_unsupported_balance",
                            "target": (bal, prod)})
            continue

        iea_fuel_tj  = iea_tj.get((bal, prod))
        iea_total_tj = iea_tj.get((bal, bal))
        if iea_fuel_tj is None or iea_total_tj is None or iea_total_tj == 0.0:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_no_iea", "target": (bal, prod)})
            continue

        # Sector total E_S (in SSP units / PJ) from current model output
        entry = crosswalk.get_crosswalk_entry(bal, bal)
        if entry is None:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_no_sector_total_xw",
                            "target": (bal, prod)})
            continue
        E_S = signed_sum_fields_at_time_period(
            df_out, time_period, entry["ssp_fields_signed"],
        )
        if E_S <= 0.0:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_zero_sector_total",
                            "target": (bal, prod)})
            continue

        if efficiency_correction and bal in _SCOE_CATEGORY:
            if bal not in scoe_views:
                scoe_views[bal] = scoe_heat_view(df_in, df_out, time_period, bal)
                if scoe_views[bal]["status"] != "corrected":
                    warnings.warn(
                        f"Phase 2 QP -- {bal} heat view not usable "
                        f"({scoe_views[bal]['status']}, heat = "
                        f"{scoe_views[bal].get('heat', float('nan')):.4g} of "
                        f"{scoe_views[bal]['total']:.4g}); its heat fractions "
                        "are left unchanged."
                    )
            if scoe_views[bal]["status"] != "corrected":
                skipped.append({"group": group.name, "phase": 2,
                                "status": f"skipped_scoe_{scoe_views[bal]['status']}",
                                "target": (bal, prod)})
                continue

        target_share = iea_fuel_tj / iea_total_tj  # b[k]
        cols_in_group = [c for c in group.columns if c in df_in.columns]
        if not cols_in_group:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_no_input_cols",
                            "target": (bal, prod)})
            continue

        # Drop any cols whose registry gid was flagged fully-zero above.
        # If that leaves the plan group with nothing, skip it entirely.
        kept = [c for c in cols_in_group
                if simplex_registry.group_id(c) not in zero_gids]
        if not kept:
            skipped.append({"group": group.name, "phase": 2,
                            "status": "skipped_plan_group_all_zero_gids",
                            "target": (bal, prod)})
            continue
        cols_in_group = kept

        eligible.append((group, bal, prod, target_share, E_S, cols_in_group))

    if not eligible:
        return {
            "columns": [], "A": np.zeros((0, 0)), "b": np.zeros((0,)),
            "f_default": np.zeros((0,)), "f_default_frac": np.zeros((0,)),
            "eff_per_col": np.zeros((0,)), "eff_mapped": np.zeros((0,), bool),
            "out_share_default": np.zeros((0,)), "frac_mass": np.zeros((0,)),
            "lb_per_col": np.zeros((0,)), "ub_per_col": np.zeros((0,)),
            "sector_indices": [], "target_keys": [], "skipped": skipped,
            "zero_gids": zero_gids, "scoe_views": scoe_views,
            "scoe_appliance_cols": {},
        }

    # 2. Column ordering: union of all eligible columns, deduped ───────────
    if simplex_mode not in _VALID_SIMPLEX_MODES:
        raise ValueError(
            f"simplex_mode must be one of {_VALID_SIMPLEX_MODES}; got "
            f"{simplex_mode!r}."
        )

    seen: set = set()
    columns: List[str] = []
    for _, _, _, _, _, cols in eligible:
        for c in cols:
            if c not in seen:
                seen.add(c)
                columns.append(c)

    # 2b. In full_simplex mode, expand the column set to include every
    # registry-defined simplex sibling of any column already in `columns`.
    # Un-targeted siblings contribute zero rows to A (no IEA target row
    # touches them) and get default lb/ub (0, inf), so gamma alone pins
    # them near f_default. The point of the expansion is to make
    # `sum(f) == 1` over the *full* simplex, rather than a partial slice.
    if simplex_mode == SIMPLEX_MODE_FULL:
        gids_in_qp = {simplex_registry.group_id(c) for c in columns}
        gids_in_qp.discard(None)
        for gid in sorted(gids_in_qp):
            for sib in simplex_registry.columns_in_group(gid):
                if sib in df_in.columns and sib not in seen:
                    seen.add(sib)
                    columns.append(sib)

    col_idx = {c: i for i, c in enumerate(columns)}
    n = len(columns)

    # 3. Cache E_s per (balance, subsector) so we don't recompute ──────────
    es_cache: Dict[Tuple[str, str], float] = {}

    def _e_s(bal: str, sub: str) -> float:
        key = (bal, sub)
        if key not in es_cache:
            es_cache[key] = _subsector_total(df_out, time_period, bal, sub)
        return es_cache[key]

    # 4. Build A and b ──────────────────────────────────────────────────────
    m = len(eligible)
    A = np.zeros((m, n))
    b = np.zeros(m)
    target_keys: List[Tuple[str, str]] = []
    row_sector_total = np.zeros(m)

    for k, (group, bal, prod, target_share, E_S, cols_in_group) in enumerate(eligible):
        b[k] = target_share
        target_keys.append((bal, prod))
        row_sector_total[k] = E_S

        for c in cols_in_group:
            parsed = parse_frac_column(c)
            if parsed is None:
                continue
            _, sub, _, _ = parsed
            E_s = _e_s(bal, sub)
            if E_s <= 0.0:
                # Subsector not present in the model output: weight is 0,
                # contributing nothing to this row. Regularization will pin
                # the column to its default.
                continue
            A[k, col_idx[c]] = E_s / E_S

    # 5. f_default at year_target ───────────────────────────────────────────
    f_default = np.array(
        [sum_fields_at_time_period(df_in, time_period, [c]) for c in columns],
        dtype=float,
    )

    # 5b. Per-column scale-factor bounds from VariableSpec ──────────────────
    # First spec encountered per column wins (a column may appear in more than
    # one simplex group; bounds are expected to match in practice).
    col_to_spec: Dict[str, VariableSpec] = {}
    for group, _, _, _, _, _ in eligible:
        for s in group.specs:
            if s.column in col_idx and s.column not in col_to_spec:
                col_to_spec[s.column] = s
    lb_per_col = np.array(
        [col_to_spec[c].lb if c in col_to_spec else 0.0 for c in columns],
        dtype=float,
    )
    ub_per_col = np.array(
        [col_to_spec[c].ub if c in col_to_spec else float("inf") for c in columns],
        dtype=float,
    )

    # 6. sector_indices: one column-index array per simplex group id ───────
    # All columns in `columns` belong to some simplex group via the registry.
    # The QP enforces sum=1 over every group whose columns appear here.
    # We also record (a) the gid order parallel to sector_indices and (b) the
    # columns each simplex registers but that did not make it into `columns`
    # (dropped by the eligibility filter). These power the bound-feasibility
    # diagnostic in solve_phase2_qp.
    gid_to_idx: Dict[int, List[int]] = {}
    for c, j in col_idx.items():
        gid = simplex_registry.group_id(c)
        if gid is None:
            continue
        gid_to_idx.setdefault(gid, []).append(j)
    sector_group_ids = list(gid_to_idx.keys())
    sector_indices = [np.array(sorted(gid_to_idx[gid])) for gid in sector_group_ids]
    columns_set = set(columns)
    missing_per_group: Dict[int, List[str]] = {
        gid: [c for c in simplex_registry.columns_in_group(gid) if c not in columns_set]
        for gid in sector_group_ids
    }

    # 7. Efficiency correction: move INDUSTRY columns from fractions of
    # useful energy to shares of fuel consumption (module docstring).
    # Shares are taken against the whole registry simplex: in partial_sum
    # mode the siblings left out of the QP still count in the denominator
    # (out_weight / out_mass), and the solver adds a constraint that keeps
    # them untouched.
    G = len(sector_indices)
    scoe_appliance_cols: Dict[str, int] = {}
    f_default_frac = f_default.copy()
    eff_per_col = np.ones(n)
    eff_mapped = np.zeros(G, dtype=bool)
    out_share_default = np.zeros(G)
    frac_mass = np.array(
        [1.0 if simplex_mode == SIMPLEX_MODE_FULL else float(f_default_frac[idx].sum())
         for idx in sector_indices]
    )
    if efficiency_correction:
        eff_per_col, eff_missing = _efficiency_per_column(columns, df_in, time_period)
        eff_missing = [c for c in eff_missing if f_default[col_idx[c]] > 0.0]
        out_weight = np.zeros(G)
        out_mass = np.zeros(G)
        for g, gid in enumerate(sector_group_ids):
            out_cols = [c for c in missing_per_group[gid] if c in df_in.columns]
            if not out_cols:
                continue
            f_out = np.array(
                [sum_fields_at_time_period(df_in, time_period, [c]) for c in out_cols],
                dtype=float,
            )
            eta_out, miss_out = _efficiency_per_column(out_cols, df_in, time_period)
            eff_missing += [c for c, v in zip(out_cols, f_out)
                            if c in miss_out and v > 0.0]
            f_out = np.clip(f_out, 0.0, None)
            out_weight[g] = float(np.sum(f_out / eta_out))
            out_mass[g] = float(np.sum(f_out))
            if not np.allclose(eta_out[f_out > 0.0], 1.0):
                eff_mapped[g] = True
        eff_mapped |= _default_mapped(eff_per_col, sector_indices)
        # SCOE groups are always solved as heat shares, even if every
        # eta happens to be 1 (the appliance split below still applies).
        scoe_groups = _scoe_group_balances(columns, sector_indices, scoe_views)
        for g in scoe_groups:
            eff_mapped[g] = True
        if eff_missing:
            warnings.warn(
                "Phase 2 QP -- no efficiency factor for non-zero fraction(s) "
                f"{eff_missing}; treating eta = 1 for these columns."
            )
        f_default, out_share_default = fracs_to_consumption_shares(
            f_default_frac, eff_per_col, sector_indices,
            mapped=eff_mapped, out_weight=out_weight, out_mass=out_mass,
        )

        # 8. Heat correction for RESIDENT / COMMPUB (module docstring).
        # Shares of heat consumption sum to 1 over the whole simplex (the
        # input fractions need not: the model normalises them). A entries
        # become H / E_S and appliances / E_S leaves the ELECTR target.
        # With the appliance knob the heat columns are instead *sector*
        # shares (heat share x H/T), A keeps T / E_S, and a pseudo-column
        # for the appliance share (appliances / T) joins the group: its
        # eff is 0, so the solver's sum constraint (plain or weighted)
        # becomes sum(heat sector shares) + appliance share = 1 and the
        # inverse map gives it no fraction.
        elec_iea = FUEL_SUFFIX_TO_IEA[_SCOE_APPLIANCE_FUEL]
        pending_app: List[Tuple[int, str]] = []
        for g, bal in scoe_groups.items():
            idx = sector_indices[g]
            mass = float(f_default[idx].sum() + out_share_default[g])
            if mass > 0.0:
                f_default[idx] = f_default[idx] / mass
                out_share_default[g] = out_share_default[g] / mass
            view = scoe_views[bal]
            h = view["heat"] / view["total"]
            rows = [k for k, (bb, _) in enumerate(target_keys) if bb == bal]
            use_knob = (
                scoe_appliance_knob and view["appliances"] > 0.0
                and any(sum_fields_at_time_period(df_in, time_period, [c]) > 0.0
                        for c in view["appliance_fields"])
            )
            view["appliance_knob"] = bool(use_knob)
            if use_knob:
                f_default[idx] = f_default[idx] * h
                out_share_default[g] = out_share_default[g] * h
                pending_app.append((g, bal))
                continue
            for k in rows:
                A[k, idx] *= h
                if target_keys[k][1] == elec_iea:
                    b[k] -= view["appliances"] / row_sector_total[k]

        # Append the appliance pseudo-columns. Bounds come from the
        # VariableSpec of the category's appliance consumpinit field (the
        # Phase-1 knob): the share x scales that field by x / x_default.
        field_spec: Dict[str, VariableSpec] = {}
        for grp in getattr(plan, "groups", []):
            for sp in grp.specs:
                field_spec.setdefault(sp.column, sp)
        for g, bal in pending_app:
            view = scoe_views[bal]
            j = len(columns)
            columns.append(SCOE_APPLIANCE_COL_FMT.format(balance=bal))
            col_a = np.zeros((A.shape[0], 1))
            for k, (bb, prod) in enumerate(target_keys):
                if bb == bal and prod == elec_iea:
                    col_a[k, 0] = view["total"] / row_sector_total[k]
            A = np.hstack([A, col_a])
            x_def = view["appliances"] / view["total"]
            f_default = np.append(f_default, x_def)
            f_default_frac = np.append(f_default_frac, x_def)
            eff_per_col = np.append(eff_per_col, 0.0)
            sp = next((field_spec[c] for c in view["appliance_fields"]
                       if c in field_spec), None)
            lb_per_col = np.append(lb_per_col, sp.lb if sp is not None else 0.0)
            ub_per_col = np.append(ub_per_col, sp.ub if sp is not None else float("inf"))
            sector_indices[g] = np.append(sector_indices[g], j)
            scoe_appliance_cols[bal] = j

    return {
        "columns":           columns,
        "A":                 A,
        "b":                 b,
        "f_default":         f_default,
        "f_default_frac":    f_default_frac,
        "eff_per_col":       eff_per_col,
        "eff_mapped":        eff_mapped,
        "out_share_default": out_share_default,
        "frac_mass":         frac_mass,
        "lb_per_col":        lb_per_col,
        "ub_per_col":        ub_per_col,
        "sector_indices":    sector_indices,
        "sector_group_ids":  sector_group_ids,
        "missing_per_group": missing_per_group,
        "target_keys":       target_keys,
        "skipped":           skipped,
        "zero_gids":         zero_gids,
        "scoe_views":        scoe_views,
        "scoe_appliance_cols": scoe_appliance_cols,
    }


##########################
#    SOLVER              #
##########################

def _diagnose_bound_infeasibility(
    f_default: np.ndarray,
    lb_per_col: np.ndarray,
    ub_per_col: np.ndarray,
    sector_indices: List[np.ndarray],
    columns: Optional[List[str]] = None,
    sector_group_ids: Optional[List[int]] = None,
    missing_per_group: Optional[Dict[int, List[str]]] = None,
    simplex_mode: str = SIMPLEX_MODE_FULL,
    tol: float = 1e-9,
) -> List[str]:
    """Return a list of human-readable reasons the bounded QP is infeasible.

    Two failure modes are checked:

    1. Per-column: any j with lb[j] > 1 or ub[j] < 1 puts f_default[j]
       outside its own bound box, which is almost always a config error.
    2. Per simplex group g: the QP enforces sum(f[idx_g]) == 1, and each
       f[j] is bound to [lb_j * f_d_j, ub_j * f_d_j]. The reachable range
       of the sum is [sum(lb_j * f_d_j), sum(ub_j * f_d_j)] (Minkowski
       sum of independent intervals), so 1 must lie in that range.

    An empty list means the bounds are compatible with the constraints
    (the solver may still report infeasibility for numerical reasons, but
    not because of these structural issues).
    """
    reasons: List[str] = []

    bad_lb = np.where(lb_per_col > 1.0 + tol)[0]
    bad_ub = np.where(ub_per_col < 1.0 - tol)[0]
    for j in bad_lb:
        name = columns[j] if columns else f"col[{j}]"
        reasons.append(
            f"column '{name}': lb={lb_per_col[j]:.4f} > 1, f_default itself "
            f"is below its lower bound"
        )
    for j in bad_ub:
        name = columns[j] if columns else f"col[{j}]"
        reasons.append(
            f"column '{name}': ub={ub_per_col[j]:.4f} < 1, f_default itself "
            f"is above its upper bound"
        )

    for g, idx in enumerate(sector_indices):
        if len(idx) == 0:
            continue
        # Un-targeted siblings carry ub=inf and lb=0 by default. inf*0 in
        # numpy is nan, so guard the upper sum with where(f_default>0).
        sum_lb = float(np.sum(lb_per_col[idx] * f_default[idx]))
        with np.errstate(invalid="ignore"):
            ub_contrib = np.where(
                f_default[idx] > 0.0,
                ub_per_col[idx] * f_default[idx],
                0.0,
            )
        sum_ub = float(np.sum(ub_contrib))
        sum_def = float(np.sum(f_default[idx]))
        target = 1.0 if simplex_mode == SIMPLEX_MODE_FULL else sum_def
        if target < sum_lb - tol or target > sum_ub + tol:
            col_names = (
                [columns[j] for j in idx] if columns else [f"col[{j}]" for j in idx]
            )
            gid = sector_group_ids[g] if sector_group_ids else g
            gid_label = (
                f"simplex group gid={gid}"
                if sector_group_ids else f"simplex group #{g}"
            )
            missing = (
                missing_per_group.get(gid, []) if missing_per_group else []
            )
            missing_line = (
                f"\n    Missing from QP (in registry simplex but no IEA target): "
                f"{missing}"
                if missing else
                "\n    Missing from QP: none — the full simplex is in the QP, "
                "so the gap is in the input data itself (run check_sums to "
                "confirm)."
            )
            reasons.append(
                f"{gid_label}: reachable sum in [{sum_lb:.4f}, {sum_ub:.4f}] "
                f"but constraint requires {target:.4f} "
                f"(simplex_mode={simplex_mode}, "
                f"sum(f_default[idx])={sum_def:.4f}, n_cols={len(idx)})."
                f"\n    In QP: {col_names}"
                f"{missing_line}"
            )

    return reasons


def solve_phase2_qp(
    A: np.ndarray,
    b: np.ndarray,
    f_default: np.ndarray,
    sector_indices: List[np.ndarray],
    gamma: float = 100.0,
    enforce_varspec_bounds: bool = False,
    lb_per_col: Optional[np.ndarray] = None,
    ub_per_col: Optional[np.ndarray] = None,
    columns: Optional[List[str]] = None,
    sector_group_ids: Optional[List[int]] = None,
    missing_per_group: Optional[Dict[int, List[str]]] = None,
    simplex_mode: str = SIMPLEX_MODE_FULL,
    eff_per_col: Optional[np.ndarray] = None,
    f_default_frac: Optional[np.ndarray] = None,
    eff_mapped: Optional[np.ndarray] = None,
    out_share_default: Optional[np.ndarray] = None,
    frac_mass: Optional[np.ndarray] = None,
    free_cols: Optional[List[int]] = None,
) -> np.ndarray:
    """Solve the Phase-2 QP.

    Parameters
    ----------
    A              : ndarray (m, n)    aggregation matrix
    b              : ndarray (m,)      IEA target shares
    f_default      : ndarray (n,)      regularisation anchor
    sector_indices : list of arrays    column indices per simplex group
    gamma          : float             regularisation weight
    enforce_varspec_bounds : bool
        When True, add per-column scale-factor bounds taken from VariableSpec
        on the *fractions* (the knob LHS samples):
            frac[j] >= lb_per_col[j] * frac_default[j]
            frac[j] <= ub_per_col[j] * frac_default[j]
        For groups solved in consumption-share space (eff_mapped) the
        fraction is frac_j = eta_j s_j F_g / sum_k eta_k s_k, so each bound
        is imposed as the linear constraint
            eta_j s_j F_g  >=  lb_j frac_default_j * sum_k eta_k s_k
        (same for ub), which is exact. A column whose default is 0 is pinned
        to 0: a multiplicative knob cannot lift it, and ub = inf would
        otherwise give inf * 0 = NaN. Default False (gamma alone restrains
        movement).
    lb_per_col, ub_per_col : ndarray (n,) | None
        Per-column scale factors. Required when `enforce_varspec_bounds` is
        True. Build them with `build_qp_inputs`, which pulls them from the
        VariableSpec attached to each frac column.
    eff_per_col, f_default_frac, eff_mapped, out_share_default, frac_mass
        The efficiency-correction outputs of build_qp_inputs (see its
        docstring). Omit all of them when `f_default` holds plain fractions.
    free_cols : list of int | None
        Columns that sit in a simplex group's sum constraint but are not
        fractions (the SCOE appliance shares, build_qp_inputs
        "scoe_appliance_cols"; eff 0). With bounds on they get a plain box
        lb_j * f_default_j <= x_j <= ub_j * f_default_j and are left out of
        the fraction bounds and the bound diagnostic.

    Constraints per simplex group g (idx = its QP columns):
        full_simplex                : sum s[idx] = 1
        partial_sum, not eff_mapped : sum s[idx] = sum s_default[idx]
        partial_sum, eff_mapped     : sum_j s_j (1 + o_g eta_j / T_g)
                                        = sum s_default[idx] + o_g
            with o_g = out_share_default[g] and T_g = sum eta s_default[idx].
            This keeps the fraction sum of the slice fixed (siblings outside
            the QP keep their fractions) while letting the consumption
            denominator move, so A @ s stays the model's consumption share.

    Returns
    -------
    ndarray (n,)  optimised vector, in the same space as `f_default`
                  (map eff_mapped groups back with consumption_shares_to_fracs)

    Raises
    ------
    RuntimeError if the solver does not converge. Hard bounds + tight gamma
    can produce infeasibility; the message points at both knobs.
    ImportError  if cvxpy is not installed.
    """
    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Phase-2 QP calibration requires cvxpy. "
            "Install it with `pip install cvxpy` or update requirements.txt."
        ) from exc

    n = len(f_default)
    if n == 0:
        return np.zeros(0)

    if simplex_mode not in _VALID_SIMPLEX_MODES:
        raise ValueError(
            f"simplex_mode must be one of {_VALID_SIMPLEX_MODES}; got "
            f"{simplex_mode!r}."
        )

    f = cp.Variable(n)
    objective = cp.Minimize(
        cp.sum_squares(A @ f - b)
        + gamma * cp.sum_squares(f - f_default)
    )
    G = len(sector_indices)
    eff = np.ones(n) if eff_per_col is None else np.asarray(eff_per_col, float)
    mapped = (np.zeros(G, dtype=bool) if eff_mapped is None
              else np.asarray(eff_mapped, dtype=bool))
    out_share = (np.zeros(G) if out_share_default is None
                 else np.asarray(out_share_default, float))
    f_ref = f_default if f_default_frac is None else np.asarray(f_default_frac, float)
    if frac_mass is None:
        frac_mass = np.array([
            1.0 if simplex_mode == SIMPLEX_MODE_FULL else float(np.sum(f_ref[idx]))
            for idx in sector_indices
        ])

    constraints = [f >= 0]
    for g, idx in enumerate(sector_indices):
        if len(idx) == 0:
            continue
        # full_simplex: classic sum-to-1 over the entire simplex (only
        # safe when build_qp_inputs expanded to include all siblings).
        # partial_sum: preserve the subset's partial sum, so siblings
        # outside the QP keep their fractions; for consumption-share groups
        # with mass outside the QP the sum is weighted (docstring above).
        if simplex_mode == SIMPLEX_MODE_FULL:
            constraints.append(cp.sum(f[idx]) == 1.0)
            continue
        T_d = float(eff[idx] @ f_default[idx])
        if mapped[g] and out_share[g] > 0.0 and T_d > 0.0:
            coef = 1.0 + out_share[g] * eff[idx] / T_d
            rhs = float(np.sum(f_default[idx])) + out_share[g]
            constraints.append(coef @ f[idx] == rhs)
        else:
            constraints.append(cp.sum(f[idx]) == float(np.sum(f_default[idx])))

    if enforce_varspec_bounds:
        if lb_per_col is None or ub_per_col is None:
            raise ValueError(
                "enforce_varspec_bounds=True but lb_per_col/ub_per_col were "
                "not supplied. Use build_qp_inputs() to populate them."
            )
        if len(lb_per_col) != n or len(ub_per_col) != n:
            raise ValueError(
                f"lb_per_col/ub_per_col length mismatch: expected {n}, got "
                f"{len(lb_per_col)}/{len(ub_per_col)}."
            )
        # Bounds in fraction space: lo/hi are absolute fraction bounds.
        # Zero-default columns get hi = 0 (pinned); ub = inf gives no hi.
        lo = lb_per_col * f_ref
        has_hi = (f_ref <= 0.0) | np.isfinite(ub_per_col)
        with np.errstate(invalid="ignore"):
            hi = np.where(f_ref > 0.0, ub_per_col * f_ref, 0.0)
        is_free = np.zeros(n, dtype=bool)
        if free_cols:
            is_free[list(free_cols)] = True
        in_mapped = np.zeros(n, dtype=bool)
        for g, idx in enumerate(sector_indices):
            if len(idx) == 0 or not mapped[g]:
                continue
            fr = idx[~is_free[idx]]
            in_mapped[fr] = True
            # frac_j = eta_j s_j F_g / T, T = sum_k eta_k s_k (linear in s;
            # free columns have eta 0 and drop out of T)
            T = eff[idx] @ f[idx]
            scaled = cp.multiply(eff[fr] * frac_mass[g], f[fr])
            constraints.append(scaled >= lo[fr] * T)
            u = has_hi[fr]
            if u.any():
                constraints.append(scaled[np.where(u)[0]] <= hi[fr][u] * T)
        plain = np.where(~in_mapped)[0]
        if len(plain):
            constraints.append(f[plain] >= lo[plain])
            u = plain[has_hi[plain]]
            if len(u):
                constraints.append(f[u] <= hi[u])

        reasons = _diagnose_bound_infeasibility(
            f_ref, lb_per_col, ub_per_col,
            [idx[~is_free[idx]] for idx in sector_indices],
            columns=columns,
            sector_group_ids=sector_group_ids,
            missing_per_group=missing_per_group,
            simplex_mode=simplex_mode,
        )
        if reasons:
            bullets = "\n  - ".join(reasons)
            raise RuntimeError(
                "Phase 2 QP bounds are structurally incompatible with the "
                "simplex constraints — no feasible point exists, regardless "
                "of the IEA targets or gamma. Reasons:\n  - "
                + bullets
                + "\n\nNote: in full_simplex mode each group must sum to 1 "
                "over all its registry siblings; if the input fractions "
                "already sum to less (or more), the bounded fractions must "
                "close the gap. Zero-default fractions are pinned at 0 and "
                "add nothing. Either widen lb/ub for the offending columns, "
                "fix the input file, or use simplex_mode='partial_sum'."
            )

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.OSQP)

    if problem.status == "infeasible" and enforce_varspec_bounds:
        raise RuntimeError(
            "Phase 2 QP is infeasible with enforce_varspec_bounds=True. "
            "Structural pre-check passed, so the infeasibility is likely "
            "numerical. Try solver=cp.CLARABEL, lower `gamma`, or set "
            "enforce_varspec_bounds=False to fall back on soft "
            "regularisation only."
        )
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Phase 2 QP did not converge: {problem.status}")

    return np.asarray(f.value).reshape(-1)


##########################
#    APPLY SOLUTION      #
##########################

def apply_qp_solution(
    df_in: pd.DataFrame,
    columns: List[str],
    f_solved: np.ndarray,
    f_default: np.ndarray,
    plan: CalibrationPlan,
    simplex_registry: SimplexRegistry,
    zero_default_eps: float = 1e-12,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Write the QP solution back to df_in via Aitchison renormalisation.

    For each column j, scale_j = f_solved[j] / f_default[j] is applied across
    all time periods, then per-simplex-group renormalisation restores
    sum-to-1 (this is exactly the v1 mechanism, only the scale comes from
    the QP rather than from a per-fraction ratio).

    Columns whose default is essentially zero are dropped with a warning:
    multiplicative scaling cannot lift a fraction off zero. If the QP wants
    a non-zero share for such a column, a follow-up version will need to
    set it directly. v2 leaves these untouched.

    Returns the perturbed DataFrame and a per-column log.
    """
    if len(columns) == 0:
        return df_in.copy(), []

    # Map column -> spec (any spec object will do; we just need the simplex
    # metadata that apply_perturbations consults).
    spec_map: Dict[str, VariableSpec] = {}
    for group in plan.simplex_groups():
        for s in group.specs:
            if s.column in columns and s.column not in spec_map:
                spec_map[s.column] = s

    variable_scales: Dict[str, float] = {}
    log: List[dict] = []

    for c, f_s, f_d in zip(columns, f_solved, f_default):
        if abs(f_d) <= zero_default_eps:
            if f_s > zero_default_eps:
                warnings.warn(
                    f"Phase 2 QP — '{c}': default share is ~0 but QP wants "
                    f"{f_s:.4f}. Multiplicative scaling cannot lift a "
                    "fraction off zero; column left unchanged."
                )
            log.append({
                "column":  c, "phase": 2, "status": "skipped_zero_default",
                "default": float(f_d), "solved": float(f_s),
            })
            continue

        scale = f_s / f_d
        # Skip identity scales (saves apply_perturbations work)
        if abs(scale - 1.0) < 1e-12:
            log.append({
                "column":  c, "phase": 2, "status": "ok_identity",
                "default": float(f_d), "solved": float(f_s),
                "scale":   1.0,
            })
            continue

        variable_scales[c] = scale
        log.append({
            "column":  c, "phase": 2, "status": "ok",
            "default": float(f_d), "solved": float(f_s),
            "scale":   float(scale),
        })

    if not variable_scales:
        return df_in.copy(), log

    specs_for_apply: List[VariableSpec] = [
        spec_map[c] for c in variable_scales if c in spec_map
    ]
    df_out = apply_perturbations(
        df_in, specs_for_apply, variable_scales,
        simplex_registry=simplex_registry,
    )
    return df_out, log


def apply_scoe_appliance_solution(
    df_in: pd.DataFrame,
    time_period: int,
    scoe_views: Dict[str, dict],
    appliance_share: Dict[str, float],
    zero_tol: float = 1e-12,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Write the SCOE appliance-share solution back to consumpinit.

    Call on the frame that already holds the QP's heat fractions (after
    apply_qp_solution). For each balance with solved appliance share x
    (of the sector total T the view was measured at):

        heat consumption with the new fractions
            H' = useful_heat * sum(f / eta) / sum(f)
        appliance scale  a = x T / appliances
        heat scale       b = (1 - x) T / H'

    Every appliance consumpinit field of the category is multiplied by a and
    every heat consumpinit field by b, at all time periods. Both outputs are
    linear in their consumpinit (only its first-period value enters,
    times growth and drivers; EnergyConsumption.project_scoe), so the next
    model run gives appliances = x T and heat = (1 - x) T: the sector total
    is kept and the appliance share is x.

    Returns the updated frame and a per-balance log.
    """
    df = df_in.copy()
    log: List[dict] = []
    for bal, x in appliance_share.items():
        view = scoe_views[bal]
        prefix = _BALANCE_TO_PATTERNS[bal]["frac_prefix"]
        eff_fmt = _EFFICIENCY_FIELD_FMT[bal]
        num = den = 0.0
        for c in df.columns:
            if not c.startswith(prefix):
                continue
            f = max(sum_fields_at_time_period(df, time_period, [c]), 0.0)
            e_field = eff_fmt.format(fuel=c[len(prefix):])
            eta = (sum_fields_at_time_period(df, time_period, [e_field])
                   if e_field in df.columns else 0.0)
            num += f / (eta if eta > 0.0 else 1.0)
            den += f
        T = float(view["total"])
        app = float(view["appliances"])
        x = float(np.clip(x, 0.0, 1.0))
        H_new = float(view["useful_heat"]) * num / den if den > 0.0 else 0.0
        rec = {"phase": 2, "target": (bal, bal), "appliance_share_default": app / T,
               "appliance_share": x}
        if app <= zero_tol or H_new <= zero_tol:
            rec["status"] = "scoe_appliance_skipped"
            log.append(rec)
            continue
        a = x * T / app
        b_heat = (1.0 - x) * T / H_new
        for c in view["appliance_fields"]:
            df[c] = df[c] * a
        for c in view["heat_fields"]:
            df[c] = df[c] * b_heat
        rec.update(status="scoe_appliance_ok", appliance_scale=a, heat_scale=b_heat,
                   appliance_fields=list(view["appliance_fields"]),
                   heat_fields=list(view["heat_fields"]))
        log.append(rec)
    return df, log
