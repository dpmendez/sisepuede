"""
sisepuede/calibration/run_energy_calibration.py

Thin CLI wrapper around ``energy_calibration.energy_calibration``.

Example
-------
    python -m sisepuede.calibration.run_energy_calibration \\
        --country PER --target-year 2018 --num-iterations 2 --cal-option 3

All paths and parameters can be overridden on the command line; defaults are
the development paths used in ``energy_calibration.ipynb``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Repo root = two levels up from this file (…/sisepuede/calibration/<this>.py).
# Derived from __file__ so the script is portable across machines.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sisepuede.calibration.energy_calibration import energy_calibration


# ── Default paths ─────────────────────────────────────────────────────────────
# External inputs/outputs live outside the repo, so they come from env vars
# (override on the command line to bypass). The crosswalk ships with the repo,
# so its default is derived from the repo root.
DEFAULT_SISEPUEDE_INPUT = "input_data_peru_base.csv"
DEFAULT_IEA_DATA_DIR    = os.environ.get("IEA_DATA_DIR")
DEFAULT_OUTPUT_DIR      = os.environ.get("SISEPUEDE_OUTPUT_DIR")
DEFAULT_CROSSWALK_FILE  = str(
    _REPO_ROOT / "sisepuede" / "ref" / "data_crosswalks"
    / "sisepuede_iea_energy_crosswalk.csv"
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the SISEPUEDE energy calibration pipeline.",
    )

    # Calibration target
    p.add_argument("--country",        type=str, default="PER",
                   help="ISO-3 country code (default: PER).")
    p.add_argument("--target-year",    type=int, default=2022,
                   help="Calendar year to calibrate to (default: 2022).")
    p.add_argument("--num-iterations", type=int, default=3,
                   help="Number of Phase 1 + Phase 2 iterations (default: 3).")
    p.add_argument("--cal-option",     type=int, default=3, choices=[0, 1, 2, 3, 4, 5],
                   help=(
                       "Calibration option. 0..4 are v1/v2 (see "
                       "Calibrator.calibrate). 5 is v3 inference (v2 + "
                       "surrogate-driven production) and requires --surrogate. "
                       "Default: 3."
                   ))
    p.add_argument("--gamma",          type=float, default=100.0,
                   help="QP regularisation weight, used when cal-option in {3,4} (default: 100.0).")
    p.add_argument("--enforce-varspec-bounds", action="store_true",
                   help=(
                       "Enforce VariableSpec scale-factor bounds on the fuel "
                       "fractions in the QP (cal-option in {3,4}). Zero-default "
                       "fractions are pinned at 0. Works with both "
                       "--simplex-mode values and with the INDUSTRY "
                       "efficiency and RESIDENT/COMMPUB heat corrections."
                   ))
    p.add_argument("--simplex-mode", type=str, default="full_simplex",
                   choices=["full_simplex", "partial_sum"],
                   help=(
                       "How the Phase-2 QP treats the simplex constraint when "
                       "only some fuels of a simplex group have IEA targets. "
                       "full_simplex (default): every sibling enters the QP and "
                       "each group sums to 1. partial_sum: only targeted "
                       "fractions enter; they keep their default partial sum "
                       "and untargeted siblings are left as they are."
                   ))
    p.add_argument("--no-scoe-appliance-knob", dest="scoe_appliance_knob",
                   action="store_false",
                   help=(
                       "Keep residential/commercial appliance electricity "
                       "fixed in the Phase-2 QP (cal-option in {3,4,5}). By "
                       "default the QP also solves each category's "
                       "appliance share of consumption and writes it back by "
                       "rescaling consumpinit_scoe_*_elec_appliances and "
                       "consumpinit_scoe_*_heat_energy, keeping the sector "
                       "total. Use this flag to compare with the earlier "
                       "behaviour."
                   ))
    p.add_argument("--consumption-lb", type=float, default=None,
                   help=(
                       "Lower-bound scale factor applied to every consumption "
                       "VariableSpec in the calibration plan. Covers cal-"
                       "options 0-4 and the v2 inner phase of cal-option 5. "
                       "Production-side bounds live in the surrogate envelope "
                       "and are set at training time via "
                       "generate_surrogate_data.py --knob-lb. Default: "
                       "VariableSpec dataclass defaults."
                   ))
    p.add_argument("--consumption-ub", type=float, default=None,
                   help=(
                       "Upper-bound scale factor applied to every consumption "
                       "VariableSpec in the calibration plan. Covers cal-"
                       "options 0-4 and the v2 inner phase of cal-option 5. "
                       "Production-side bounds live in the surrogate envelope "
                       "and are set at training time via "
                       "generate_surrogate_data.py --knob-ub. Default: "
                       "VariableSpec dataclass defaults."
                   ))

    # Time window
    p.add_argument("--start-year",     type=int, default=2015,
                   help="First year of the comparison window (default: 2015).")
    p.add_argument("--end-year",       type=int, default=2024,
                   help="Last year of the comparison window (default: 2024).")
    p.add_argument("--iea-year-limit", type=int, default=2070,
                   help="Drop input rows beyond this year before calibrating (default: 2070).")

    # Paths. External locations fall back to env vars ($SISEPUEDE_INPUT,
    # $IEA_DATA_DIR, $SISEPUEDE_OUTPUT_DIR); if neither the flag nor the env
    # var is set, the argument is required.
    p.add_argument("--sisepuede-input", type=str, default=DEFAULT_SISEPUEDE_INPUT,
                   help="Path to the SISEPUEDE input CSV.")
    p.add_argument("--iea-data-dir",    type=str, default=DEFAULT_IEA_DATA_DIR,
                   required=DEFAULT_IEA_DATA_DIR is None,
                   help="Directory holding the IEA energy balance files (env: IEA_DATA_DIR).")
    p.add_argument("--crosswalk-file",  type=str, default=DEFAULT_CROSSWALK_FILE,
                   help="Path to the IEA-SISEPUEDE crosswalk CSV "
                        "(default: repo copy under sisepuede/ref/data_crosswalks/).")
    p.add_argument("--output-dir",      type=str, default=DEFAULT_OUTPUT_DIR,
                   required=DEFAULT_OUTPUT_DIR is None,
                   help="Directory where outputs (plots/, tables/, CSVs) are written "
                        "(env: SISEPUEDE_OUTPUT_DIR).")

    # v3 (cal-option 5) arguments
    p.add_argument("--surrogate", type=str, default=None,
                   help=(
                       "Path to a surrogate bundle directory produced by "
                       "train_surrogate.py. Required for --cal-option 5."
                   ))
    p.add_argument("--v3-gamma", type=float, default=1.0,
                   help="v3 SQP regularisation weight (default: 1.0).")
    p.add_argument("--v3-trust-radius", type=float, default=0.05,
                   help="v3 SQP trust-region radius (default: 0.05).")
    p.add_argument("--v3-max-iter", type=int, default=10,
                   help="v3 SQP outer-loop cap (default: 10).")
    p.add_argument("--no-v3-verify", action="store_true",
                   help="Skip the verification projection after v3.")
    p.add_argument("--v3-force-fp-mismatch", action="store_true",
                   help=(
                       "Bypass the consumption-fingerprint check. Unsafe -- "
                       "surrogate predictions will be biased if the current "
                       "post-v2 state differs from what the surrogate was "
                       "trained at."
                   ))

    # Output knobs
    p.add_argument("--tag", type=str, default="",
                   help="Optional suffix appended to output filenames.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress prints (verbose=False).")

    return p


def main() -> None:
    args = _build_parser().parse_args()

    energy_calibration(
        iso_country            = args.country,
        target_year            = args.target_year,
        num_iterations         = args.num_iterations,
        cal_option             = args.cal_option,
        start_year             = args.start_year,
        end_year               = args.end_year,
        iea_year_limit         = args.iea_year_limit,
        path_sisepuede_input   = args.sisepuede_input,
        path_iea_data_dir      = args.iea_data_dir,
        path_crosswalk_file    = args.crosswalk_file,
        path_output_dir        = args.output_dir,
        tag                    = args.tag,
        gamma                  = args.gamma,
        enforce_varspec_bounds = args.enforce_varspec_bounds,
        simplex_mode           = args.simplex_mode,
        scoe_appliance_knob    = args.scoe_appliance_knob,
        consumption_lb         = args.consumption_lb,
        consumption_ub         = args.consumption_ub,
        verbose                = not args.quiet,
        # v3 (cal-option 5) forwards
        surrogate_dir          = args.surrogate,
        v3_gamma               = args.v3_gamma,
        v3_trust_radius        = args.v3_trust_radius,
        v3_max_iter            = args.v3_max_iter,
        v3_verify              = not args.no_v3_verify,
        v3_force_fp_mismatch   = args.v3_force_fp_mismatch,
    )


if __name__ == "__main__":
    main()
