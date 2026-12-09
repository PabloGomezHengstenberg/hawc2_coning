"""Original DTU blade: reference versus active additional coning below rated.

Power is fitted quadratically in coning; clearance and other outputs are
interpolated linearly. This is a steady-state screening study, not validation
of a dynamic controller. All angles are additional to the original precone.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lacbox.io import load_pwr
from tower_clearance import estimate_tower_clearance

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "res_hawc2s"
REFERENCE_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_0.0.pwr"
OUTPUT_DIR = ROOT / "Coning_optimization_results_1.0stiff"
CONE_ANGLES = np.arange(-5.0, 2.01, 0.5)
CONE_MIN, CONE_MAX = CONE_ANGLES.min(), CONE_ANGLES.max()
STIFFNESS = 1.0
V_CUT_IN, V_RATED, V_CUT_OUT = 4.0, 11.4, 25.0
DV = 0.01
# IEC Class I reference wind climate: Rayleigh with 10 m/s annual mean
# at hub height. Turbulence category A is not modeled by this AEP integral.
V_MEAN = 10  # [m/s]
EFFICIENCY = 1.0  # gross aerodynamic energy
CLEARANCE_MARGIN = 0.0  # added to the reference minimum clearance [m]
MAX_POWER_MW = 10.6383  # common aerodynamic limit from the HTC
POWER_TOL_MW = 0.001  # 1 kW allowance for steady-state numerical residuals
TOL = 1e-8
VARIABLES = ["Power", "Tip_y", "Clearance", "Thrust", "Pitch", "Rotor_speed", "Flap_moment"]


def load_results(file_path):
    data = load_pwr(file_path)
    df = pd.DataFrame({
        "Wind_speed": np.atleast_1d(data["V_ms"]),
        "Power": np.atleast_1d(data["P_kW"]) / 1000,
        "Tip_y": np.atleast_1d(data["Tip_y_m"]),
        "Clearance": np.atleast_1d(estimate_tower_clearance(
            data["Tip_x_m"], data["Tip_y_m"], data["Tip_z_m"])),
        "Thrust": np.atleast_1d(data["T_kN"]) / 1000,
        "Pitch": np.atleast_1d(data["Pitch_deg"]),
        "Rotor_speed": np.atleast_1d(data["Speed_rpm"]),
        "Flap_moment": np.atleast_1d(data["Flap_M_kNm"]) / 1000,
    }).sort_values("Wind_speed").reset_index(drop=True)
    if len(df) < 2 or df.Wind_speed.duplicated().any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Invalid or duplicate operating points: {file_path}")
    if df.Wind_speed.min() > V_CUT_IN or df.Wind_speed.max() < V_CUT_OUT:
        raise ValueError(f"Results do not cover the operating range: {file_path}")
    return df


def load_coning_cases():
    # Naming shared with make_hawc2s.py for the original-stiffness sweep.
    return {angle: load_results(RESULTS_DIR / f"DTU_10MW_RWT_cone_flex_{angle:.1f}.pwr")
            for angle in CONE_ANGLES}


def interpolate_wind_speed(df, V, variable):
    return np.interp(V, df["Wind_speed"], df[variable], left=np.nan, right=np.nan)


def get_intersections(values, limit):
    intersections = []
    for i, (b1, b2) in enumerate(zip(CONE_ANGLES[:-1], CONE_ANGLES[1:])):
        f1, f2 = values[i] - limit, values[i + 1] - limit
        if np.isfinite([f1, f2]).all() and f1 * f2 < 0:
            intersections.append(b1 - f1 * (b2 - b1) / (f2 - f1))
    return intersections


def optimize_at_wind_speed(
    V,
    cases,
    clearance_limit,
    max_power,
    reference
):
    """
    Maximize power using quadratic regression in coning
    angle and linear interpolation of structural outputs.

    Constraints:
        Clearance >= clearance_limit
        Power <= max_power
        CONE_MIN <= coning <= CONE_MAX

    At and above rated, use the zero-additional-coning reference exactly.
    """

    variables = VARIABLES

    # --------------------------------------------------------
    # 1. Above-rated operation
    # --------------------------------------------------------

    if V >= V_RATED:

        result = {
            "Wind_speed": V,
            "Optimal_coning": 0.0,
            "Power_fit_error_kW": 0.0,
        }

        for variable in variables:

            result[variable] = interpolate_wind_speed(
                reference, V, variable
            )

        result["Feasible"] = bool(
            all(np.isfinite(result[variable]) for variable in variables)
            and result["Clearance"] >= clearance_limit - TOL
            and result["Power"] <= max_power + POWER_TOL_MW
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
        "Feasible": False,
        "Power_fit_error_kW": np.nan,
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

    candidates = [0.0, *CONE_ANGLES]

    # Unconstrained quadratic power maximum
    if a < -1e-12:

        beta_power_opt = -b / (2 * a)

        if CONE_MIN <= beta_power_opt <= CONE_MAX:
            candidates.append(beta_power_opt)

    # Intersections with the piecewise-linear clearance constraint
    candidates.extend(
        get_intersections(
            data["Clearance"],
            clearance_limit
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

            if CONE_MIN <= beta <= CONE_MAX:
                candidates.append(beta)

    # Collapse near-zero roots to the exact reference to keep the selected
    # angle, reported outputs and fallback power consistent.
    candidates = np.asarray(candidates)
    candidates[np.isclose(candidates, 0.0, atol=TOL, rtol=0)] = 0.0
    candidates = np.unique(candidates)

    # --------------------------------------------------------
    # 5. Evaluate all candidate angles
    # --------------------------------------------------------

    P_candidates = power_function(candidates)
    zero = np.isclose(candidates, 0.0, atol=TOL, rtol=0)
    # The measured reference is an exact fallback, not a regression prediction.
    P_candidates[zero] = interpolate_wind_speed(reference, V, "Power")

    clearance_candidates = np.interp(
        candidates,
        CONE_ANGLES,
        data["Clearance"]
    )

    clearance_candidates[zero] = interpolate_wind_speed(reference, V, "Clearance")
    feasible = (
        np.isfinite(P_candidates)
        & np.isfinite(clearance_candidates)
        & (clearance_candidates >= clearance_limit - TOL)
        & (P_candidates <= max_power + POWER_TOL_MW)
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

    # Prefer the least additional coning when powers are indistinguishable.
    best_index = best_indices[np.argmin(np.abs(candidates[best_indices]))]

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

        if abs(beta_opt) <= TOL:
            result[variable] = float(interpolate_wind_speed(reference, V, variable))
        elif variable == "Power":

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

def optimize_coning_curve(cases, reference):
    if 0.0 not in cases:
        raise ValueError("The sweep must include zero additional coning.")
    # Prevent an operating-schedule change from being mistaken for a coning gain.
    for angle, data in cases.items():
        for variable in ("Pitch", "Rotor_speed"):
            expected = interpolate_wind_speed(reference, data.Wind_speed, variable)
            if not np.allclose(data[variable], expected, atol=1e-6, rtol=0):
                raise ValueError(f"{angle:g} degrees uses a different {variable} schedule.")
    for variable in VARIABLES:
        expected = interpolate_wind_speed(reference, cases[0.0].Wind_speed, variable)
        if not np.allclose(cases[0.0][variable], expected, atol=1e-6, rtol=1e-6):
            raise ValueError(f"Zero-coning case differs from the reference: {variable}.")
    operating = reference[reference.Wind_speed.between(V_CUT_IN, V_CUT_OUT)]
    clearance_limit = operating.Clearance.min() + CLEARANCE_MARGIN
    grid = np.linspace(V_CUT_IN, V_CUT_OUT, int(np.ceil((V_CUT_OUT - V_CUT_IN) / DV)) + 1)
    grid = np.unique(np.concatenate([grid, [V_RATED], reference.Wind_speed,
                                    *[df.Wind_speed for df in cases.values()]]))
    grid = grid[(grid >= V_CUT_IN) & (grid <= V_CUT_OUT)]
    optimized = pd.DataFrame([
        optimize_at_wind_speed(V, cases, clearance_limit, MAX_POWER_MW, reference)
        for V in grid
    ])
    return optimized, clearance_limit


def rayleigh_pdf(wind_speed, mean_wind_speed=V_MEAN):
    """Rayleigh wind-speed density [s/m] for the specified annual mean."""
    if not np.isfinite(mean_wind_speed) or mean_wind_speed <= 0:
        raise ValueError("Mean wind speed must be finite and positive.")
    wind = np.asarray(wind_speed, dtype=float)
    return np.where(
        wind >= 0,
        np.pi / 2 * wind / mean_wind_speed**2
        * np.exp(-np.pi / 4 * (wind / mean_wind_speed)**2),
        0.0,
    )


def calculate_aep(df, v_min=V_CUT_IN, v_max=V_CUT_OUT):
    """Gross AEP [GWh/year] under the Class I Rayleigh wind climate.

    Power is in MW. Probability is not renormalized over the integration
    interval; energy outside that interval is excluded.
    """
    if not v_min < v_max:
        raise ValueError("Invalid integration interval.")
    if "Feasible" in df and not df.loc[df.Wind_speed.between(v_min, v_max), "Feasible"].all():
        return np.nan
    wind = np.linspace(v_min, v_max, 10001)
    power = interpolate_wind_speed(df, wind, "Power")
    if not np.isfinite(power).all():
        return np.nan
    density = rayleigh_pdf(wind, V_MEAN)
    values = power * density
    return 8760 * EFFICIENCY / 1000 * np.sum((values[1:] + values[:-1]) * 0.5 * np.diff(wind))


def calculate_aep_comparison(reference, optimized):
    print(f"IEC Class I Rayleigh wind climate: mean wind speed {V_MEAN:g} m/s")
    print(f"Total AEP: {V_CUT_IN:g}–{V_CUT_OUT:g} m/s; "
          f"below-rated AEP: {V_CUT_IN:g}–{V_RATED:g} m/s.")
    rows = []
    for label, df in [("Reference", reference), ("Active coning", optimized)]:
        below = calculate_aep(df, V_CUT_IN, V_RATED)
        total = calculate_aep(df, V_CUT_IN, V_CUT_OUT)
        rows.append({"Configuration": label, "Total AEP [GWh/year]": total,
                     "Below-rated AEP [GWh/year]": below})
    summary = pd.DataFrame(rows)
    for prefix in ("Total ", "Below-rated "):
        column = prefix + "AEP [GWh/year]"
        delta = summary[column] - summary.loc[0, column]
        summary[prefix + "AEP gain [GWh/year]"] = delta
        summary[prefix + "AEP gain [%]"] = 100 * delta / summary.loc[0, column]
    print(summary.round(6).to_string(index=False))
    return summary


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=200, bbox_inches="tight")


def plot_coning_curve(optimized):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(optimized.Wind_speed, optimized.Optimal_coning, label="Active coning")
    ax.axhline(0, color="black", linestyle="--", label="Reference: zero additional coning")
    ax.axvline(V_RATED, color="gray", linestyle=":")
    bad = optimized.loc[~optimized.Feasible]
    ax.scatter(bad.Wind_speed, np.zeros(len(bad)), color="red", marker="x", label="Infeasible" if len(bad) else None)
    ax.set(xlabel="Wind speed [m/s]", ylabel="Additional coning [deg]",
           title="Active Coning Below Rated — Original Stiffness",
           ylim=(CONE_MIN - 0.2, CONE_MAX + 0.2))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "optimized_coning_curve.png")


def plot_comparison(reference, optimized, clearance_limit):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    panels = [("Power", "Power [MW]"), ("Tip_y", "Signed tip y [m]"),
              ("Clearance", "Estimated clearance [m]"), ("Thrust", "Thrust [MN]"),
              ("Power", "Below-rated power [MW]"), ("Flap_moment", "Flapwise moment [MN m]")]
    for i, (ax, (variable, label)) in enumerate(zip(axes.flat, panels)):
        for df, style, name in [(reference, "k--", "Reference: zero additional coning"),
                                (optimized, "C0-", "Active coning below rated")]:
            ax.plot(df.Wind_speed, df[variable], style, label=name)
        if variable == "Clearance":
            ax.axhline(clearance_limit, color="red", linestyle=":", label="Reference minimum + margin")
        ax.set(xlabel="Wind speed [m/s]", ylabel=label, title=label,
               xlim=(V_CUT_IN, V_RATED if i == 4 else V_CUT_OUT))
        ax.axvline(V_RATED, color="gray", linestyle=":")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Original Blade Stiffness — Reference vs Active Coning\nClearance: downward-passage, fixed-tower, point-tip estimate")
    save_figure(fig, "configuration_comparison.png")


def plot_power_difference(reference, optimized):
    fig, ax = plt.subplots(figsize=(10, 4))
    ref = interpolate_wind_speed(reference, optimized.Wind_speed, "Power")
    gain = 100 * (optimized.Power.to_numpy() - ref) / np.where(ref > 0, ref, np.nan)
    ax.plot(optimized.Wind_speed, gain, label="Active coning vs reference")
    ax.axhline(0, color="black", linestyle="--")
    ax.axvline(V_RATED, color="gray", linestyle=":")
    ax.set(xlabel="Wind speed [m/s]", ylabel="Power gain [%]", title="Power Gain Relative to Zero Additional Coning")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "relative_power_difference.png")


def plot_aep_comparison(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    labels = summary.Configuration
    columns = ["Total AEP [GWh/year]", "Below-rated AEP [GWh/year]",
               "Total AEP gain [%]", "Below-rated AEP gain [%]"]
    titles = [f"Total AEP ({V_CUT_IN:g}–{V_CUT_OUT:g} m/s)",
              f"Below-rated AEP ({V_CUT_IN:g}–{V_RATED:g} m/s)",
              "Total AEP Gain vs Reference", "Below-rated AEP Gain vs Reference"]
    for ax, column, title in zip(axes.flat, columns, titles):
        values = summary[column].to_numpy()
        bars = ax.bar(labels, values, color=["gray", "C0"])
        ax.bar_label(bars, labels=[f"{v:.4f}" if np.isfinite(v) else "Unavailable" for v in values], padding=4)
        ax.set_title(title)
        ax.set_ylabel(column)
        ax.grid(axis="y", alpha=0.3)
        ax.margins(y=0.2)
    fig.suptitle(f"IEC Class I Rayleigh climate — mean {V_MEAN:g} m/s; gross aerodynamic energy")
    save_figure(fig, "aep_comparison.png")


def plot_optimization_diagnostic(cases, reference, clearance_limit):
    # Diagnostic input map, separate from the two-configuration comparison.
    speeds = [6.0, 8.0, 10.0, 11.0]
    fig, axes = plt.subplots(2, len(speeds), figsize=(15, 7))
    for i, V in enumerate(speeds):
        power = np.array([interpolate_wind_speed(cases[a], V, "Power") for a in CONE_ANGLES])
        clearance = [interpolate_wind_speed(cases[a], V, "Clearance") for a in CONE_ANGLES]
        ref = interpolate_wind_speed(reference, V, "Power")
        axes[0, i].plot(CONE_ANGLES, (power - ref) * 1000, "o-")
        axes[0, i].set_title(f"{V:g} m/s")
        axes[0, i].set_ylabel("Power gain vs reference [kW]")
        axes[0, i].axhline(0, color="black", linestyle=":")
        axes[1, i].plot(CONE_ANGLES, clearance, "o-")
        axes[1, i].axhline(clearance_limit, color="red", linestyle=":")
        axes[1, i].set_ylabel("Estimated clearance [m]")
        for ax in axes[:, i]:
            ax.set_xlabel("Additional coning [deg]")
            ax.grid(alpha=0.3)
    save_figure(fig, "optimization_diagnostic.png")


def main():
    reference = load_results(REFERENCE_PATH)
    cases = load_coning_cases()
    optimized, clearance_limit = optimize_coning_curve(cases, reference)
    print(f"Minimum required estimated clearance: {clearance_limit:.4f} m")
    bad = optimized.loc[~optimized.Feasible]
    if len(bad):
        print("Infeasible points; affected AEP intervals are unavailable:")
        print(bad[["Wind_speed", "Optimal_coning", "Clearance"]].to_string(index=False))
    print(f"Maximum power fit residual: {optimized.Power_fit_error_kW.max():.4f} kW")
    summary = calculate_aep_comparison(reference, optimized)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    optimized.to_csv(OUTPUT_DIR / "optimized_coning_curve.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "aep_comparison.csv", index=False)
    plot_coning_curve(optimized)
    plot_comparison(reference, optimized, clearance_limit)
    plot_power_difference(reference, optimized)
    plot_aep_comparison(summary)
    plot_optimization_diagnostic(cases, reference, clearance_limit)
    plt.show()


if __name__ == "__main__":
    main()
