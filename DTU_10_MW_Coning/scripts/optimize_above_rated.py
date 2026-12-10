import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from lacbox.io import load_pwr


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "res_hawc2s"

REF_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_0.0.pwr"

OUTPUT_DIR = ROOT / "Coning_above_rated_optimization_1.0stiff"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Coning range and blade stiffness
CONE_ANGLES = np.arange(-2.0, 0.01, 0.5)
CONE_MIN, CONE_MAX = CONE_ANGLES.min(), CONE_ANGLES.max()

STIFFNESS = 1.0

# Operating wind speeds
V_CUT_IN, V_RATED, V_CUT_OUT = 4.0, 11.4, 25.0
DV = 0.01

# Constraints
TIP_MARGIN = 0.0       # [m]
POWER_TOL = 0.2        # [%]
RATED_POWER_TOL = 0.3  # [%]
RPM_TOL = 0.01         # [rpm]

TOL = 1e-8

# Rated operating conditions
P_RATED = 10638.3      # [kW]
RPM_RATED = None       # Estimated from reference

# ============================================================
# 2. LOAD SIMULATION RESULTS
# ============================================================

def load_results(path):

    data = load_pwr(str(path))

    df = pd.DataFrame({
        "Wind_speed": data["V_ms"],
        "Power": data["P_kW"] / 1000,
        "Thrust": data["T_kN"] / 1000,
        "Flap_moment": data["Flap_M_kNm"] / 1000,
        "Edge_moment": data["Edge_M_kNm"] / 1000,
        "Tip_y": data["Tip_y_m"],
        "Pitch": data["Pitch_deg"],
        "Rotor_speed": data["Speed_rpm"],
        "Torque": data["Torque_kNm"] / 1000,
        "Ct": data["Ct"],
        "Cp": data["Cp"],
        "Pitch_torque": data["Pitch_Q_Nm"] / 1000
    })

    df = df.sort_values("Wind_speed").reset_index(drop=True)

    if df["Wind_speed"].duplicated().any():
        raise ValueError(f"Duplicated wind speeds in {path}")

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Non-finite results in {path}")

    return df


def load_coning_cases():

    cases = {}

    for angle in CONE_ANGLES:

        if np.isclose(angle, 0.0):

            path = REF_PATH

        else:

            filename = (
                f"DTU_10MW_RWT_cone_flex_{angle:.1f}_optimal.pwr"
            )

            path = RESULTS_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

        cases[angle] = load_results(path)

        print(f"Loaded: {angle:+.1f}° | {path.name}")

    return cases


# ============================================================
# 3. INTERPOLATION FUNCTIONS
# ============================================================

VARIABLES = [
    "Power",
    "Thrust",
    "Flap_moment",
    "Edge_moment",
    "Tip_y",
    "Pitch",
    "Rotor_speed",
    "Torque",
    "Ct",
    "Cp",
    "Pitch_torque"
]


def interpolate_wind_speed(df, V, variable):

    return np.interp(
        V,
        df["Wind_speed"],
        df[variable],
        left=np.nan,
        right=np.nan
    )


def interpolate_case(df, V):

    return {
        variable: interpolate_wind_speed(df, V, variable)
        for variable in VARIABLES
    }


def interpolate_between_angles(left, right, fraction):

    return {
        variable: (
            left[variable]
            + fraction * (right[variable] - left[variable])
        )
        for variable in VARIABLES
    }


# ============================================================
# 4. DEFINE REFERENCE CONSTRAINTS
# ============================================================

def get_reference_constraints(reference):

    operating = reference[
        reference["Wind_speed"].between(
            V_CUT_IN, V_CUT_OUT
        )
    ]

    plateau = reference[
        reference["Wind_speed"].between(
            V_RATED + 1.0, V_CUT_OUT
        )
    ]

    if operating.empty or plateau.empty:
        raise ValueError("Insufficient reference data.")

    tip_limit = operating["Tip_y"].max() - TIP_MARGIN

    if P_RATED is None:

        rated_power = plateau["Power"].median()

    else:

        rated_power = P_RATED / 1000

    if RPM_RATED is None:

        rated_rpm = plateau["Rotor_speed"].median()

    else:

        rated_rpm = RPM_RATED

    print("\nREFERENCE CONSTRAINTS")
    print("=" * 60)

    print(f"Rated aerodynamic power: {rated_power:.4f} MW")
    print(f"Rated rotor speed: {rated_rpm:.4f} rpm")
    print(f"Maximum tip position: {tip_limit:.4f} m")

    if (
        reference["Wind_speed"].min() > V_CUT_IN + TOL
        or reference["Wind_speed"].max() < V_CUT_OUT - TOL
    ):
        print("WARNING: Reference does not cover the full operating range.")

    return rated_power, rated_rpm, tip_limit


# ============================================================
# 5. OPERATING POINT VERIFICATION
# ============================================================

def valid_operating_point(
    data,
    reference,
    rated_power,
    rated_rpm
):

    if not np.isfinite(list(data.values())).all():
        return False

    P = data["Power"]
    rpm = data["Rotor_speed"]

    P_ref = reference["Power"]
    rpm_ref = reference["Rotor_speed"]

    if P_ref <= 0 or rated_power <= 0:
        return False

    power_error = abs(
        100 * (P - P_ref) / P_ref
    )

    rated_error = abs(
        100 * (P - rated_power) / rated_power
    )

    rpm_error = abs(rpm - rpm_ref)

    rated_rpm_error = abs(rpm - rated_rpm)

    return (
        power_error <= POWER_TOL
        and rated_error <= RATED_POWER_TOL
        and rpm_error <= RPM_TOL
        and rated_rpm_error <= RPM_TOL
    )


def feasible_tip_position(data, tip_limit):

    return data["Tip_y"] <= tip_limit + TOL


# ============================================================
# 6. ABOVE-RATED OPTIMISATION
# ============================================================

def optimize_above_rated(cases, reference):

    rated_power, rated_rpm, tip_limit = (
        get_reference_constraints(reference)
    )

    V_grid = np.linspace(
        V_RATED,
        V_CUT_OUT,
        int(np.ceil((V_CUT_OUT - V_RATED) / DV)) + 1
    )

    results = []

    for V in V_grid:

        row = {
            "Wind_speed": V,
            "Optimal_coning": np.nan,
            "Feasible": False,
            "Reference_valid": False,
            "Status": "No feasible configuration"
        }

        for variable in VARIABLES:
            row[variable] = np.nan

        # ----------------------------------------------------
        # Reference operating point
        # ----------------------------------------------------

        ref_data = interpolate_case(reference, V)

        if not valid_operating_point(
            ref_data,
            ref_data,
            rated_power,
            rated_rpm
        ):

            row["Status"] = "Reference not at rated conditions"
            results.append(row)
            continue

        row["Reference_valid"] = True

        # ----------------------------------------------------
        # Results for all simulated coning angles
        # ----------------------------------------------------

        data = [
            interpolate_case(cases[angle], V)
            for angle in CONE_ANGLES
        ]

        valid = np.array([
            valid_operating_point(
                point,
                ref_data,
                rated_power,
                rated_rpm
            )
            for point in data
        ])

        candidates = []

        # ----------------------------------------------------
        # Candidate 1: Simulated coning angles
        # ----------------------------------------------------

        for i, angle in enumerate(CONE_ANGLES):

            if valid[i] and feasible_tip_position(
                data[i], tip_limit
            ):

                candidates.append((angle, data[i]))

        # ----------------------------------------------------
        # Candidates 2 and 3:
        # Tip-limit intersections and moment zero crossings
        # ----------------------------------------------------

        for i in range(len(CONE_ANGLES) - 1):

            # Do not interpolate across invalid operating points
            if not (valid[i] and valid[i + 1]):
                continue

            beta_left = CONE_ANGLES[i]
            beta_right = CONE_ANGLES[i + 1]

            left = data[i]
            right = data[i + 1]

            intersections = [
                (
                    left["Tip_y"] - tip_limit,
                    right["Tip_y"] - tip_limit
                ),
                (
                    left["Flap_moment"],
                    right["Flap_moment"]
                )
            ]

            for f_left, f_right in intersections:

                # Check whether the constraint or zero moment
                # is crossed between adjacent coning angles

                if f_left * f_right < 0:

                    fraction = (
                        -f_left / (f_right - f_left)
                    )

                    beta = beta_left + fraction * (
                        beta_right - beta_left
                    )

                    point = interpolate_between_angles(
                        left, right, fraction
                    )

                    if (
                        feasible_tip_position(point, tip_limit)
                        and valid_operating_point(
                            point,
                            ref_data,
                            rated_power,
                            rated_rpm
                        )
                    ):

                        candidates.append((beta, point))

        # ----------------------------------------------------
        # Select minimum absolute flapwise root moment
        # ----------------------------------------------------

        if not candidates:

            results.append(row)
            continue

        beta_opt, optimal = min(
            candidates,
            key=lambda candidate: (
                abs(candidate[1]["Flap_moment"]),
                candidate[1]["Tip_y"],
                abs(candidate[0])
            )
        )

        row["Optimal_coning"] = beta_opt
        row["Feasible"] = True
        row["Status"] = "Optimal"

        for variable in VARIABLES:
            row[variable] = optimal[variable]

        results.append(row)

    optimized = pd.DataFrame(results)

    return optimized, tip_limit, rated_power, rated_rpm


# ============================================================
# 7. RELATIVE LOAD REDUCTION
# ============================================================

def calculate_relative_reduction(
    optimized, reference, variable
):

    V = optimized["Wind_speed"].to_numpy()

    L_ref = np.abs(
        interpolate_wind_speed(reference, V, variable)
    )

    L_opt = np.abs(
        optimized[variable].to_numpy()
    )

    return np.divide(
        100 * (L_ref - L_opt),
        L_ref,
        out=np.full_like(L_ref, np.nan),
        where=L_ref > TOL
    )


# ============================================================
# 8. PRINT OPTIMISATION RESULTS
# ============================================================

def print_results(optimized, reference):

    valid = optimized["Feasible"]

    reference_valid = optimized["Reference_valid"]

    print("\nABOVE-RATED OPTIMISATION")
    print("=" * 70)

    print(f"Total points: {len(optimized)}")
    print(f"Reference rated points: {reference_valid.sum()}")
    print(f"Feasible optimized points: {valid.sum()}")

    print(
        f"Excluded reference points: "
        f"{(~reference_valid).sum()}"
    )

    print(
        f"Infeasible rated points: "
        f"{(reference_valid & ~valid).sum()}"
    )

    if not valid.any():

        print("No feasible operating points.")
        return

    beta = optimized.loc[valid, "Optimal_coning"]

    print(f"\nMinimum coning: {beta.min():.3f}°")
    print(f"Maximum coning: {beta.max():.3f}°")
    print(f"Mean coning: {beta.mean():.3f}°")

    print(
        f"Required coning travel: "
        f"{beta.max() - beta.min():.3f}°"
    )

    load_channels = [
        ("Thrust", "Rotor thrust"),
        ("Flap_moment", "Flapwise root moment"),
        ("Edge_moment", "Edgewise root moment"),
        ("Torque", "Aerodynamic torque")
    ]

    print("\nRELATIVE LOAD REDUCTIONS")
    print("=" * 70)

    for variable, label in load_channels:

        reduction = calculate_relative_reduction(
            optimized, reference, variable
        )

        optimized[f"{variable}_reduction_pct"] = reduction

        if np.isfinite(reduction).any():

            print(
                f"{label:25s} | "
                f"Mean: {np.nanmean(reduction):7.3f}% | "
                f"Max: {np.nanmax(reduction):7.3f}% | "
                f"Min: {np.nanmin(reduction):7.3f}%"
            )


# ============================================================
# 9. COMPARISON AGAINST FIXED CONING
# ============================================================

def compare_fixed_coning(
    cases,
    reference,
    optimized,
    tip_limit,
    rated_power,
    rated_rpm
):

    V = optimized["Wind_speed"].to_numpy()

    active_valid = optimized["Feasible"].to_numpy()

    ref_valid = optimized["Reference_valid"].to_numpy()

    M_active = optimized["Flap_moment"].to_numpy()

    rows = []

    for angle, df in cases.items():

        fixed_valid = np.zeros(len(V), dtype=bool)

        M_fixed = interpolate_wind_speed(
            df, V, "Flap_moment"
        )

        for i, v in enumerate(V):

            point = interpolate_case(df, v)
            ref_point = interpolate_case(reference, v)

            fixed_valid[i] = (
                ref_valid[i]
                and valid_operating_point(
                    point,
                    ref_point,
                    rated_power,
                    rated_rpm
                )
                and feasible_tip_position(
                    point, tip_limit
                )
            )

        coverage = (
            100 * fixed_valid.sum() / ref_valid.sum()
            if ref_valid.any() else np.nan
        )

        # Compare active and fixed only at matched,
        # feasible operating points.

        common = (
            active_valid
            & fixed_valid
            & (np.abs(M_fixed) > TOL)
        )

        if common.any():

            reduction = 100 * (
                np.abs(M_fixed[common])
                - np.abs(M_active[common])
            ) / np.abs(M_fixed[common])

            mean_reduction = np.mean(reduction)

            mean_moment = np.mean(
                np.abs(M_fixed[common])
            )

        else:

            mean_reduction = np.nan
            mean_moment = np.nan

        rows.append({
            "Fixed coning [deg]": angle,
            "Feasible coverage [%]": coverage,
            "Fully feasible": bool(
                ref_valid.any()
                and fixed_valid[ref_valid].all()
            ),
            "Matched points": common.sum(),
            "Mean fixed moment [MNm]": mean_moment,
            "Active load reduction [%]": mean_reduction
        })

    comparison = pd.DataFrame(rows)

    print("\nACTIVE VS FIXED CONING")
    print("=" * 90)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    return comparison


# ============================================================
# 10. PLOT RESULTS
# ============================================================

def plot_results(
    cases,
    reference,
    optimized,
    tip_limit,
    rated_power,
    rated_rpm
):

    V = optimized["Wind_speed"]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(17, 12),
        sharex=True
    )

    # --------------------------------------------------------
    # Optimal coning schedule
    # --------------------------------------------------------

    ax = axes[0, 0]

    ax.plot(
        V,
        optimized["Optimal_coning"],
        "k-",
        linewidth=2
    )

    ax.set_ylabel("Additional coning [deg]")
    ax.set_title("Optimal active coning")
    ax.set_ylim(-2.2, 0.2)

    # --------------------------------------------------------
    # Absolute results
    # --------------------------------------------------------

    plot_channels = [
        ("Power", "Aerodynamic power [MW]"),
        ("Pitch", "Pitch angle [deg]"),
        ("Flap_moment", "Flapwise root moment [MNm]"),
        ("Thrust", "Rotor thrust [MN]"),
        ("Edge_moment", "Edgewise root moment [MNm]"),
        ("Tip_y", "Signed tip position [m]"),
        ("Rotor_speed", "Rotor speed [rpm]")
    ]

    colors = plt.cm.viridis(
        np.linspace(0.1, 0.9, len(CONE_ANGLES))
    )

    for ax, (variable, ylabel) in zip(
        axes.flat[1:8], plot_channels
    ):

        for color, (angle, df) in zip(
            colors, cases.items()
        ):

            ax.plot(
                df["Wind_speed"],
                df[variable],
                color=color,
                linestyle="--",
                alpha=0.8,
                label=f"{angle:+.1f}°"
            )

        ax.plot(
            V,
            optimized[variable],
            "k-",
            linewidth=2.2,
            label="Active coning"
        )

        if variable == "Tip_y":

            ax.axhline(
                tip_limit,
                color="red",
                linestyle=":",
                label="Tip limit"
            )

        if variable == "Power":

            ax.axhline(
                rated_power,
                color="grey",
                linestyle=":"
            )

        if variable == "Rotor_speed":

            ax.axhline(
                rated_rpm,
                color="grey",
                linestyle=":"
            )

        ax.set_ylabel(ylabel)

    # --------------------------------------------------------
    # Relative load reductions
    # --------------------------------------------------------

    ax = axes[2, 2]

    for variable, label in [
        ("Flap_moment", "Flapwise moment"),
        ("Edge_moment", "Edgewise moment"),
        ("Thrust", "Thrust")
    ]:

        reduction = calculate_relative_reduction(
            optimized, reference, variable
        )

        ax.plot(V, reduction, label=label)

    ax.axhline(0, color="grey", linestyle="--")

    ax.set_ylabel("Load reduction [%]")
    ax.set_title("Reduction relative to 0°")
    ax.legend()

    # --------------------------------------------------------
    # Plot formatting
    # --------------------------------------------------------

    for ax in axes.flat:

        ax.set_xlim(V_RATED, V_CUT_OUT)
        ax.set_xlabel("Wind speed [m/s]")
        ax.grid(alpha=0.3)

    axes[0, 1].legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Above-rated active coning optimization — "
        "100% blade stiffness",
        fontsize=15
    )

    fig.tight_layout()

    plt.show()


# ============================================================
# 11. MAIN
# ============================================================

def main():

    cases = load_coning_cases()

    reference = cases[0.0]

    optimized, tip_limit, rated_power, rated_rpm = (
        optimize_above_rated(cases, reference)
    )

    print_results(optimized, reference)

    comparison = compare_fixed_coning(
        cases,
        reference,
        optimized,
        tip_limit,
        rated_power,
        rated_rpm
    )

    optimized.to_csv(
        RESULTS_DIR / "above_rated_optimized_coning.csv",
        index=False
    )

    comparison.to_csv(
        RESULTS_DIR / "above_rated_fixed_comparison.csv",
        index=False
    )

    plot_results(
        cases,
        reference,
        optimized,
        tip_limit,
        rated_power,
        rated_rpm
    )


if __name__ == "__main__":

    main()