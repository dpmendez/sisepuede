"""
sisepuede/calibration/_derived_outputs.py

Output columns the calibration needs but SISEPUEDE does not write, derived
exactly from model inputs and outputs.

Agriculture fuel consumption
----------------------------
The INEN per-fuel outputs (energy_demand_enfu_subsector_total_pj_inen_fuel_*)
cover every INEN category, agriculture_and_livestock included, while IEA's
(INDUSTRY, fuel) rows and the crosswalk's industry total exclude agriculture.
The model writes agriculture's total (energy_consumption_inen_agriculture_and
_livestock) and its electricity, but not its other fuels.

INEN fractions split useful energy and each fuel is divided by its own
efficiency (EnergyConsumption.project_energy_consumption_by_fuel_from_fuel_cats),
so within agriculture

    consumption_f = total * (f_f / eta_f) / sum_g (f_g / eta_g)

add_inen_agriculture_fuel_consumption() writes these as
DERIVED_AGRI_FUEL_FMT columns; the crosswalk subtracts them from the INDUSTRY
by-fuel rows (`-field`). For MEX 2022 the derived electricity equals the
model's energy_consumption_electricity_inen_agriculture_and_livestock exactly,
and INEN fuel rows minus agriculture equal the industry total exactly.

Columns are only present on frames that went through this function; the
crosswalk silently skips missing fields, so a raw model output aggregates
as before (agriculture included).
"""

from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
import pandas as pd


AGRI_CAT = "agriculture_and_livestock"
AGRI_TOTAL_FIELD = f"energy_consumption_inen_{AGRI_CAT}"
AGRI_FRAC_PREFIX = f"frac_inen_energy_{AGRI_CAT}_"

# Derived output, one per ENFU fuel (same fuel names as
# energy_demand_enfu_subsector_total_pj_inen_fuel_*).
DERIVED_AGRI_FUEL_PREFIX = f"derived_energy_consumption_inen_{AGRI_CAT}_fuel_"
DERIVED_AGRI_FUEL_FMT = DERIVED_AGRI_FUEL_PREFIX + "{fuel}"

# INEN per-fuel efficiency input, and frac suffixes whose ENFU fuel
# category has a different name.
INEN_EFFICIENCY_FIELD_FMT = "efficfactor_enfu_industrial_energy_fuel_{fuel}"
FRAC_SUFFIX_TO_ENFU_FUEL: Dict[str, str] = {
    "solid_biomass": "biomass",
}


def add_inen_agriculture_fuel_consumption(
    df_out: pd.DataFrame,
    df_in: pd.DataFrame,
) -> pd.DataFrame:
    """Return a copy of `df_out` with agriculture's consumption by fuel.

    Adds DERIVED_AGRI_FUEL_FMT.format(fuel=...) for every agriculture fuel
    fraction in `df_in`, per time_period. Returns `df_out` unchanged if it
    lacks the agriculture total or `df_in` lacks agriculture fractions.
    Existing derived columns are overwritten (idempotent).
    """
    frac_cols = [c for c in df_in.columns if c.startswith(AGRI_FRAC_PREFIX)]
    if (not frac_cols or AGRI_TOTAL_FIELD not in df_out.columns
            or "time_period" not in df_out.columns
            or "time_period" not in df_in.columns):
        return df_out

    fuels = {c: FRAC_SUFFIX_TO_ENFU_FUEL.get(c[len(AGRI_FRAC_PREFIX):],
                                             c[len(AGRI_FRAC_PREFIX):])
             for c in frac_cols}
    eff_cols = {c: INEN_EFFICIENCY_FIELD_FMT.format(fuel=fu) for c, fu in fuels.items()}

    keep = ["time_period"] + frac_cols + [e for e in set(eff_cols.values()) if e in df_in.columns]
    inp = (df_in[keep].drop_duplicates("time_period")
           .set_index("time_period")
           .reindex(df_out["time_period"].to_numpy()))

    weights = {}
    missing_eta = []
    for c in frac_cols:
        f = np.clip(inp[c].to_numpy(dtype=float), 0.0, None)
        e = eff_cols[c]
        eta = inp[e].to_numpy(dtype=float) if e in inp.columns else np.full(len(inp), np.nan)
        bad = ~(eta > 0.0)
        if np.any(bad & (f > 0.0)):
            missing_eta.append(c)
        weights[fuels[c]] = weights.get(fuels[c], 0.0) + f / np.where(bad, 1.0, eta)
    if missing_eta:
        warnings.warn(
            "Derived agriculture fuel consumption -- no efficiency factor for "
            f"non-zero fraction(s) {missing_eta}; treating eta = 1."
        )

    w_tot = sum(weights.values())
    total = df_out[AGRI_TOTAL_FIELD].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(w_tot > 0.0, total / w_tot, 0.0)

    new = pd.DataFrame(
        {DERIVED_AGRI_FUEL_FMT.format(fuel=fu): w * scale for fu, w in weights.items()},
        index=df_out.index,
    )
    out = df_out.drop(columns=[c for c in new.columns if c in df_out.columns])
    return pd.concat([out, new], axis=1)
