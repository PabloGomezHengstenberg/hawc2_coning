import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from math import gamma
from lacbox.io import load_pwr


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "res_hawc2s"

REFERENCE_PATH = ROOT / "res_hawc2s" / "DTU_10MW_RWT_cone_flex_0.0.pwr"

OUTPUT_DIR = ROOT/ "Coning_optimization_results"

CONE_ANGLES = np.arange(-2.0, 2.01, 0.5)

CONE_MIN = CONE_ANGLES.min()
CONE_MAX = CONE_ANGLES.max()
STIFFNESS = 0.75

# Operating conditions
V_CUT_IN = 4.0
V_RATED = 11.4
V_CUT_OUT = 25.0

# Wind speed resolution for optimization
DV = 0.01

# Weibull distribution
V_MEAN = 10.0       # Mean annual wind speed [m/s]
WEIBULL_K = 2.0

WEIBULL_A = V_MEAN / gamma(1 + 1 / WEIBULL_K)

# Additional tip-position safety margin [m]
TIP_MARGIN = 0.0

# Numerical tolerance
TOL = 1e-8

# Set to 1.0 for aerodynamic AEP.
# Replace with drivetrain efficiency for an electrical estimate.
EFFICIENCY = 1.0


# ============================================================
# 2. LOAD HAWCSTAB2 RESULTS
# ============================================================

def load_results(file_path):
    """
    Load relevant HAWCStab2 .pwr results.

    Tip_y is the signed flapwise tip position.
    Positive direction is downwind.
    """

    data = load_pwr(str(file_path))

    df = pd.DataFrame({
        "Wind_speed": data["V_ms"],
        "Power": data["P_kW"] / 1000,       # MW
        "Tip_y": data["Tip_y_m"],           # m
        "Thrust": data["T_kN"] / 1000,      # MN
        "Pitch": data["Pitch_deg"],        # deg
        "Rotor_speed": data["Speed_rpm"],  # rpm
        "Flap_moment": data["Flap_M_kNm"] / 1000
    })

    df = df.sort_values("Wind_speed").reset_index(drop=True)

    if df["Wind_speed"].duplicated().any():
        raise ValueError(f"Duplicate wind speeds: {file_path}")

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Invalid numerical values: {file_path}")

    return df


def load_coning_cases():

    cases = {}

    for angle in CONE_ANGLES:

        filename = (
            f"DTU_10MW_RWT_cone_flex_{angle:.1f}"
            f"_stiffness_{STIFFNESS:.2f}_optimized.pwr"
        )

        cases[angle] = load_results(
            RESULTS_DIR / filename
        )

        print(f"Loaded: {filename}")

    return cases


# ============================================================
# 3. INTERPOLATION FUNCTIONS
# ============================================================

def interpolate_wind_speed(df, V, variable):
    """
    Interpolate results at a given wind speed.
    Extrapolation is not allowed.
    """

    return np.interp(
        V,
        df["Wind_speed"],
        df[variable],
        left=np.nan,
        right=np.nan
    )


def interpolate_coning(angle, values):
    """
    Linear interpolation between coning angles.
    """

    return np.interp(
        angle,
        CONE_ANGLES,
        values
    )


def get_intersections(values, limit):
    """
    Find the exact intersections between a piecewise
    linear curve and a specified constraint.

    Returns continuous coning angles, not only
    the five simulated angles.
    """

    intersections = []

    for i in range(len(CONE_ANGLES) - 1):

        b1 = CONE_ANGLES[i]
        b2 = CONE_ANGLES[i + 1]

        f1 = values[i] - limit
        f2 = values[i + 1] - limit

        if not np.isfinite([f1, f2]).all():
            continue

        if f1 * f2 < 0:

            beta = b1 - f1 * (b2 - b1) / (f2 - f1)

            intersections.append(beta)

    return intersections


# ============================================================
# 4. OPTIMIZATION AT ONE WIND SPEED
# ============================================================


def optimize_at_wind_speed(
    V,
    cases,
    tip_limit,
    max_power
):
    """
    Maximize power using quadratic regression in coning
    angle and linear interpolation of structural outputs.

    Constraints:
        Tip_y <= tip_limit
        Power <= max_power
        0 <= coning <= 2 deg

    At and above rated, coning remains fixed at 2 deg.
    """

    variables = [
        "Power",
        "Tip_y",
        "Thrust",
        "Pitch",
        "Rotor_speed",
        "Flap_moment"
    ]

    # --------------------------------------------------------
    # 1. Above-rated operation
    # --------------------------------------------------------

    if V >= V_RATED:

        result = {
            "Wind_speed": V,
            "Optimal_coning": 2.0
        }

        for variable in variables:

            result[variable] = interpolate_wind_speed(
                cases[2.0], V, variable
            )

        result["Feasible"] = bool(
            np.isfinite(result["Power"])
            and np.isfinite(result["Tip_y"])
            and result["Tip_y"] <= tip_limit + TOL
            and result["Power"] <= max_power + TOL
        )

        return result

    # --------------------------------------------------------
    # 2. Extract results at the current wind speed
    # --------------------------------------------------------

    data = {}

    for variable in variables:

        data[variable] = np.array([
            interpolate_wind_speed(
                cases[angle], V, variable
            )
            for angle in CONE_ANGLES
        ])

    # Empty result for infeasible operating conditions
    empty_result = {
        "Wind_speed": V,
        "Optimal_coning": np.nan,
        "Feasible": False
    }

    for variable in variables:
        empty_result[variable] = np.nan

    if not all(
        np.isfinite(values).all()
        for values in data.values()
    ):
        return empty_result

    # --------------------------------------------------------
    # 3. Quadratic fit of power versus coning
    # --------------------------------------------------------

    # Work with power differences in kW to improve
    # numerical conditioning.
    P_base = data["Power"][0]

    delta_power = (
        data["Power"] - P_base
    ) * 1000

    coefficients = np.polyfit(
        CONE_ANGLES,
        delta_power,
        deg=2
    )

    a, b, c = coefficients

    def power_function(beta):

        return (
            P_base
            + np.polyval(coefficients, beta) / 1000
        )

    # --------------------------------------------------------
    # 4. Identify candidate optimal angles
    # --------------------------------------------------------

    candidates = list(CONE_ANGLES)

    # Unconstrained quadratic power maximum
    if a < -1e-12:

        beta_power_opt = -b / (2 * a)

        if CONE_MIN <= beta_power_opt <= CONE_MAX:
            candidates.append(beta_power_opt)

    # Intersections with the tip-position constraint
    candidates.extend(
        get_intersections(
            data["Tip_y"],
            tip_limit
        )
    )

    # Intersections with the rated-power constraint
    power_roots = np.roots([
        a,
        b,
        c + 1000 * (P_base - max_power)
    ])

    for root in power_roots:

        if abs(root.imag) < 1e-10:

            beta = root.real

            if 0 <= beta <= 2:
                candidates.append(beta)

    candidates = np.unique(candidates)

    # --------------------------------------------------------
    # 5. Evaluate all candidate angles
    # --------------------------------------------------------

    P_candidates = power_function(candidates)

    tip_candidates = np.interp(
        candidates,
        CONE_ANGLES,
        data["Tip_y"]
    )

    feasible = (
        np.isfinite(P_candidates)
        & np.isfinite(tip_candidates)
        & (tip_candidates <= tip_limit + TOL)
        & (P_candidates <= max_power + TOL)
    )

    if not np.any(feasible):
        return empty_result

    # --------------------------------------------------------
    # 6. Select the maximum feasible power
    # --------------------------------------------------------

    feasible_indices = np.where(feasible)[0]

    best_power = np.max(
        P_candidates[feasible_indices]
    )

    best_indices = feasible_indices[
        np.isclose(
            P_candidates[feasible_indices],
            best_power,
            atol=TOL,
            rtol=0
        )
    ]

    # Prefer the smallest angle if power is identical
    best_index = best_indices[0]

    beta_opt = candidates[best_index]

    # --------------------------------------------------------
    # 7. Store optimized operating point
    # --------------------------------------------------------

    result = {
        "Wind_speed": V,
        "Optimal_coning": beta_opt,
        "Feasible": True
    }

    for variable in variables:

        if variable == "Power":

            result[variable] = float(
                power_function(beta_opt)
            )

        else:

            result[variable] = np.interp(
                beta_opt,
                CONE_ANGLES,
                data[variable]
            )

    # Maximum regression error at simulated points [kW]
    result["Power_fit_error_kW"] = np.max(
        np.abs(
            np.polyval(coefficients, CONE_ANGLES)
            - delta_power
        )
    )

    return result



# ============================================================
# 5. OPTIMIZE THE COMPLETE CONING CURVE
# ============================================================

def optimize_coning_curve(cases, reference):

    # Maximum signed downwind tip position
    # of the original reference blade.
    ref_operating = reference[
        reference["Wind_speed"].between(
            V_CUT_IN, V_CUT_OUT
        )
    ]

    if ref_operating.empty:
        raise ValueError("No reference operating points.")

    tip_limit = (
        ref_operating["Tip_y"].max()
        - TIP_MARGIN
    )

    # Rated aerodynamic power from the 2 deg case
    fixed = cases[2.0]

    max_power = fixed["Power"].max()

    # Fine wind speed grid
    n_points = int(
        np.ceil((V_CUT_OUT - V_CUT_IN) / DV)
    ) + 1

    wind_speeds = np.linspace(
        V_CUT_IN,
        V_CUT_OUT,
        n_points
    )

    # Include original simulated operating points
    # and the rated transition.
    wind_speeds = np.unique(
        np.concatenate([
            wind_speeds,
            reference["Wind_speed"].to_numpy(),
            *[
                df["Wind_speed"].to_numpy()
                for df in cases.values()
            ],
            [V_RATED]
        ])
    )

    wind_speeds = wind_speeds[
        (wind_speeds >= V_CUT_IN)
        & (wind_speeds <= V_CUT_OUT)
    ]

    results = []

    for V in wind_speeds:

        result = optimize_at_wind_speed(
            V,
            cases,
            tip_limit,
            max_power
        )

        results.append(result)

    optimized = pd.DataFrame(results)

    return optimized, tip_limit


# ============================================================
# 6. AEP CALCULATION
# ============================================================

def weibull_pdf(V):
    """
    Weibull wind speed probability density.
    """

    k = WEIBULL_K
    A = WEIBULL_A

    return (
        (k / A)
        * (V / A)**(k - 1)
        * np.exp(-(V / A)**k)
    )


def calculate_aep(
    df,
    v_min=V_CUT_IN,
    v_max=V_CUT_OUT
):
    """
    Calculate the annual energy contribution within
    a specified wind speed range [GWh/year].

    Power input: MW.
    """

    if v_min >= v_max:
        raise ValueError("Invalid wind speed range.")

    # Check feasibility within the selected range
    if "Feasible" in df.columns:

        selected = df.loc[
            df["Wind_speed"].between(v_min, v_max)
        ]

        if not selected["Feasible"].all():
            return np.nan

    # Integration grid
    V = np.linspace(v_min, v_max, 10001)

    # Interpolate power curve
    P = interpolate_wind_speed(df, V, "Power")

    if not np.isfinite(P).all():
        return np.nan

    # Wind speed probability density
    probability = weibull_pdf(V)

    integrand = P * probability

    integral = np.sum(
        0.5
        * (integrand[1:] + integrand[:-1])
        * np.diff(V)
    )

    # Convert MWh to GWh
    AEP = 8760 * EFFICIENCY * integral / 1000

    return AEP



def calculate_aep_comparison(
    reference,
    fixed,
    optimized
):

    configurations = {
        "Reference": reference,
        "Fixed 2 deg": fixed,
        "Optimized coning": optimized
    }

    results = []

    for name, df in configurations.items():

        # Total annual energy production
        aep_total = calculate_aep(
            df,
            V_CUT_IN,
            V_CUT_OUT
        )

        # Below-rated energy production
        aep_below = calculate_aep(
            df,
            V_CUT_IN,
            V_RATED
        )

        # Above-rated energy production
        aep_above = calculate_aep(
            df,
            V_RATED,
            V_CUT_OUT
        )

        results.append({
            "Configuration": name,
            "AEP [GWh/year]": aep_total,
            "Below-rated AEP [GWh/year]": aep_below,
            "Above-rated AEP [GWh/year]": aep_above
        })

    summary = pd.DataFrame(results)

    # Reference energy production
    aep_ref = summary.loc[0, "AEP [GWh/year]"]

    aep_below_ref = summary.loc[
        0, "Below-rated AEP [GWh/year]"
    ]

    # Total AEP reduction relative to reference
    summary["AEP reduction [%]"] = (
        100 * (
            aep_ref - summary["AEP [GWh/year]"]
        ) / aep_ref
    )

    # Below-rated AEP reduction relative to reference
    summary["Below-rated AEP reduction [%]"] = (
        100 * (
            aep_below_ref
            - summary["Below-rated AEP [GWh/year]"]
        ) / aep_below_ref
    )

    # Energy recovery relative to fixed coning
    aep_fixed = summary.loc[1, "AEP [GWh/year]"]
    aep_opt = summary.loc[2, "AEP [GWh/year]"]

    below_fixed = summary.loc[
        1, "Below-rated AEP [GWh/year]"
    ]

    below_opt = summary.loc[
        2, "Below-rated AEP [GWh/year]"
    ]

    recovered_total = aep_opt - aep_fixed
    recovered_below = below_opt - below_fixed

    improvement_total = (
        100 * recovered_total / aep_fixed
    )

    improvement_below = (
        100 * recovered_below / below_fixed
    )

    print("\n" + "=" * 70)
    print("AEP COMPARISON")
    print("=" * 70)

    print(summary.round(6).to_string(index=False))

    print("\nACTIVE CONING VS FIXED CONING")

    print(
        f"Annual energy recovered: "
        f"{recovered_total * 1000:.3f} MWh/year"
    )

    print(
        f"Below-rated energy recovered: "
        f"{recovered_below * 1000:.3f} MWh/year"
    )

    print(
        f"Total AEP improvement: "
        f"{improvement_total:.5f}%"
    )

    print(
        f"Below-rated AEP improvement: "
        f"{improvement_below:.5f}%"
    )

    # Fraction of reference AEP lost with fixed coning
    # that is recovered through active coning
    fixed_loss = aep_ref - aep_fixed

    if fixed_loss > 0:

        recovered_fraction = (
            100 * recovered_total / fixed_loss
        )

        print(
            f"Fraction of AEP loss recovered: "
            f"{recovered_fraction:.2f}%"
        )

    return summary

def plot_below_rated_aep(summary):

    labels = ["Reference", "Fixed 2°", "Optimized"]

    x = np.arange(len(labels))
    width = 0.35

    total = summary["AEP reduction [%]"]
    below = summary["Below-rated AEP reduction [%]"]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(
        x - width / 2,
        total,
        width,
        label="Total AEP reduction"
    )

    bars2 = ax.bar(
        x + width / 2,
        below,
        width,
        label="Below-rated AEP reduction"
    )

    ax.bar_label(bars1, fmt="%.4f%%", padding=4)
    ax.bar_label(bars2, fmt="%.4f%%", padding=4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("AEP reduction [%]")
    ax.set_title("Total and below-rated AEP reduction")

    ax.axhline(0, color="black", linewidth=1)
    ax.grid(axis="y", alpha=0.3)
    ax.margins(y=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "below_rated_aep_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 7. PLOT PARAMETRIC CONING CASES
# ============================================================

def plot_parametric_cases(
    cases,
    reference,
    tip_limit
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    variables = [
        ("Power", "Aerodynamic power [MW]"),
        ("Tip_y", "Signed flapwise tip position [m]")
    ]

    for ax, (variable, ylabel) in zip(axes, variables):

        ax.plot(
            reference["Wind_speed"],
            reference[variable],
            "k--",
            linewidth=2,
            label="Reference - 100% stiffness"
        )

        for angle, df in cases.items():

            ax.plot(
                df["Wind_speed"],
                df[variable],
                marker=".",
                label=f"{angle:.1f}°"
            )

        if variable == "Tip_y":

            ax.axhline(
                tip_limit,
                color="red",
                linestyle=":",
                label="Maximum allowed tip position"
            )

        ax.axvline(
            V_RATED,
            color="grey",
            linestyle=":"
        )

        ax.set_xlabel("Wind speed [m/s]")
        ax.set_ylabel(ylabel)
        ax.set_xlim(V_CUT_IN, V_CUT_OUT)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    fig.suptitle("Coning sensitivity - 75% stiffness")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "parametric_coning_cases.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 8. PLOT OPTIMIZED CONING CURVE
# ============================================================

def plot_coning_curve(optimized):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        optimized["Wind_speed"],
        optimized["Optimal_coning"],
        color="C0",
        linewidth=2,
        label="Optimized active coning"
    )

    ax.axhline(
        2.0,
        color="C1",
        linestyle="--",
        label="Fixed 2° coning"
    )

    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        label="Reference"
    )

    ax.axvline(
        V_RATED,
        color="grey",
        linestyle=":",
        label="Rated wind speed"
    )

    # Mark infeasible operating points
    infeasible = optimized.loc[
        ~optimized["Feasible"]
    ]

    if not infeasible.empty:

        ax.scatter(
            infeasible["Wind_speed"],
            np.full(len(infeasible), 2.0),
            color="red",
            marker="x",
            s=30,
            label="No feasible operating point"
        )

    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel("Additional coning angle [deg]")
    ax.set_title("Optimized active coning curve")
    ax.set_xlim(V_CUT_IN, V_CUT_OUT)
    ax.set_ylim(-2.2, 2.2)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "optimized_coning_curve.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 9. PLOT FINAL CONFIGURATION COMPARISON
# ============================================================

def plot_comparison(
    reference,
    fixed,
    optimized,
    tip_limit
):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    variables = [
        (
            "Power",
            "Aerodynamic power [MW]",
            "Power curve"
        ),
        (
            "Tip_y",
            "Signed flapwise tip position [m]",
            "Blade tip position"
        ),
        (
            "Thrust",
            "Rotor thrust [MN]",
            "Thrust curve"
        ),
        (
            "Pitch",
            "Pitch angle [deg]",
            "Pitch curve"
        ),
        (
            "Rotor_speed",
            "Rotor speed [rpm]",
            "Rotor speed"
        ),
        (
            "Flap_moment",
            "Flapwise moment [MNm]",
            "Blade-root bending moment"
        )
    ]

    configurations = [
        (reference, "k--", "Reference - 100%"),
        (fixed, "C1-", "Fixed 2° - 75%"),
        (optimized, "C0-", "Optimized - 75%")
    ]

    for ax, (variable, ylabel, title) in zip(
        axes.flat, variables
    ):

        for df, style, label in configurations:

            ax.plot(
                df["Wind_speed"],
                df[variable],
                style,
                linewidth=1.8,
                label=label
            )

        if variable == "Tip_y":

            ax.axhline(
                tip_limit,
                color="red",
                linestyle=":",
                label="Tip position limit"
            )

        ax.axvline(
            V_RATED,
            color="grey",
            linestyle=":"
        )

        ax.set_title(title)
        ax.set_xlabel("Wind speed [m/s]")
        ax.set_ylabel(ylabel)
        ax.set_xlim(V_CUT_IN, V_CUT_OUT)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Active coning optimization - Final comparison",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "configuration_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 10. PLOT RELATIVE POWER DIFFERENCE
# ============================================================

def plot_power_difference(
    reference,
    fixed,
    optimized
):

    V = optimized["Wind_speed"].to_numpy()

    P_ref = interpolate_wind_speed(
        reference, V, "Power"
    )

    P_fixed = interpolate_wind_speed(
        fixed, V, "Power"
    )

    P_opt = optimized["Power"].to_numpy()

    P_ref = np.where(P_ref > 0, P_ref, np.nan)

    delta_fixed = 100 * (P_fixed - P_ref) / P_ref
    delta_opt = 100 * (P_opt - P_ref) / P_ref

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        V,
        delta_fixed,
        color="C1",
        label="Fixed coning vs. reference"
    )

    ax.plot(
        V,
        delta_opt,
        color="C0",
        label="Optimized coning vs. reference"
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.axvline(
        V_RATED,
        color="grey",
        linestyle=":"
    )

    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel("Relative power difference [%]")
    ax.set_title("Power difference relative to reference")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "relative_power_difference.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 11. PLOT AEP COMPARISON
# ============================================================

def plot_aep_comparison(summary):

    labels = [
        "Reference",
        "Fixed 2°",
        "Optimized"
    ]

    aep = summary["AEP [GWh/year]"].to_numpy()

    reduction = summary[
        "AEP reduction [%]"
    ].to_numpy()

    colors = ["grey", "C1", "C0"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for i in range(len(labels)):

        if np.isfinite(aep[i]):

            axes[0].bar(
                i, aep[i],
                color=colors[i]
            )

            axes[0].annotate(
                f"{aep[i]:.3f}",
                (i, aep[i]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center"
            )

            axes[1].bar(
                i, reduction[i],
                color=colors[i]
            )

            axes[1].annotate(
                f"{reduction[i]:.4f}%",
                (i, reduction[i]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center"
            )

        else:

            for ax in axes:
                ax.text(
                    i, 0.5, "Unavailable",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    rotation=90
                )

    axes[0].set_ylabel("AEP [GWh/year]")
    axes[0].set_title("Annual energy production")

    axes[1].set_ylabel("AEP reduction [%]")
    axes[1].set_title("Reduction relative to reference")
    axes[1].axhline(0, color="black", linewidth=1)

    for ax in axes:

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.3)
        ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "aep_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

def plot_optimization_diagnostic(cases, reference):

    tip_limit = reference["Tip_y"].max()

    wind_speeds = np.arange(4.0,11.01, 1)

    fig, axes = plt.subplots(
        2, len(wind_speeds),
        figsize=(19, 7)
    )

    for i, V in enumerate(wind_speeds):

        power = np.array([
            interpolate_wind_speed(
                cases[angle], V, "Power"
            )
            for angle in CONE_ANGLES
        ])

        tip = np.array([
            interpolate_wind_speed(
                cases[angle], V, "Tip_y"
            )
            for angle in CONE_ANGLES
        ])

        # Relative power difference in kW
        delta_power = (power - power[0]) * 1000

        # Power vs coning
        axes[0, i].plot(
            CONE_ANGLES,
            delta_power,
            "o-"
        )

        axes[0, i].set_title(f"V = {V} m/s")
        axes[0, i].set_ylabel("Power change [kW]")
        axes[0, i].axhline(
            0, color="black", linestyle="--"
        )

        # Tip position vs coning
        axes[1, i].plot(
            CONE_ANGLES,
            tip,
            "o-"
        )

        axes[1, i].axhline(
            tip_limit,
            color="red",
            linestyle="--",
            label="Tip limit"
        )

        axes[1, i].set_ylabel("Tip position [m]")

        for ax in axes[:, i]:

            ax.set_xlabel("Coning [deg]")
            ax.set_xticks(CONE_ANGLES)
            ax.grid(True, alpha=0.3)

        axes[1, i].legend()

    fig.tight_layout()
    plt.show()

# ============================================================
# 12. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load simulations
    reference = load_results(REFERENCE_PATH)

    cases = load_coning_cases()

    fixed = cases[2.0]

    # Optimize coning curve
    optimized, tip_limit = optimize_coning_curve(
        cases,
        reference
    )

    print(
        f"\nMaximum allowed signed tip position: "
        f"{tip_limit:.4f} m"
    )

    # Check feasibility
    infeasible = optimized.loc[
        ~optimized["Feasible"]
    ]

    if not infeasible.empty:

        print("\nWARNING: Infeasible operating points")

        print(
            infeasible[[
                "Wind_speed",
                "Optimal_coning",
                "Tip_y"
            ]].to_string(index=False)
        )

        print(
            "\nA complete feasible AEP cannot be calculated "
            "for the optimized configuration."
        )

    else:

        print("\nAll evaluated operating points are feasible.")

    if fixed["Tip_y"].max() > tip_limit + TOL:

        print(
            "\nWARNING: The fixed 2 deg case exceeds "
            "the reference tip-position limit. "
            "Its AEP is reported for comparison only."
        )

    # Calculate AEP
    summary = calculate_aep_comparison(
        reference,
        fixed,
        optimized
    )

    # Export results
    optimized.to_csv(
        OUTPUT_DIR / "optimized_coning_curve.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "aep_comparison.csv",
        index=False
    )

    # Generate figures
    plot_parametric_cases(
        cases,
        reference,
        tip_limit
    )

    plot_coning_curve(optimized)

    plot_comparison(
        reference,
        fixed,
        optimized,
        tip_limit
    )

    plot_power_difference(
        reference,
        fixed,
        optimized
    )

    plot_aep_comparison(summary)
    plot_below_rated_aep(summary)

    plot_optimization_diagnostic(cases, reference)

    plt.show()


if __name__ == "__main__":
    main()
