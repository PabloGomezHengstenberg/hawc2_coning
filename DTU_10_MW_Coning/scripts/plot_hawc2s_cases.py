"""Compare coning cases at 75% stiffness using the shared optimized curve."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lacbox.io import load_pwr

from tower_clearance import estimate_tower_clearance


ROOT = Path(__file__).resolve().parents[1]
CONE_ANGLES = [0.0, 0.5, 1.0, 1.5, 2.0]
# All cases use the operating curve optimized for 2 degrees and 75% stiffness.
RESULT_FILES = {
    cone: ROOT / "res_hawc2s"
    / f"DTU_10MW_RWT_cone_flex_{cone:.1f}_stiffness_0.75_optimized.pwr"
    for cone in CONE_ANGLES
}
REFERENCE_FILE = ROOT / "res_hawc2s" / "DTU_10MW_RWT_cone_flex_0.0.pwr"

# Illustrative wind distribution; replace with site-specific parameters.
WEIBULL_SHAPE = 2.0
WEIBULL_SCALE = 10.0  # m/s; scale parameter, not mean wind speed
CUT_IN_WIND_SPEED = 4.0
RATED_WIND_SPEED = 11.4


def calculate_aep(data):
    """Below-rated gross aerodynamic annual energy [GWh/year].

    Integrates power against Weibull probability without renormalizing.
    Energy outside the cut-in to rated interval is excluded.
    """
    settings = [WEIBULL_SHAPE, WEIBULL_SCALE, CUT_IN_WIND_SPEED, RATED_WIND_SPEED]
    if not np.all(np.isfinite(settings)) or min(settings) <= 0:
        raise ValueError("Wind distribution parameters and speed limits must be positive.")
    if RATED_WIND_SPEED <= CUT_IN_WIND_SPEED:
        raise ValueError("Rated wind speed must exceed cut-in wind speed.")
    wind = np.atleast_1d(data["V_ms"])
    power = np.atleast_1d(data["P_kW"])
    order = np.argsort(wind)
    wind, power = wind[order], power[order]
    if (len(wind) < 2 or not np.all(np.isfinite(wind))
            or not np.all(np.isfinite(power)) or np.any(np.diff(wind) <= 0)):
        raise ValueError("AEP requires finite power and distinct wind speeds.")
    if wind[0] > CUT_IN_WIND_SPEED or wind[-1] < RATED_WIND_SPEED:
        raise ValueError("Results must cover the full cut-in to rated interval.")

    edges = np.linspace(CUT_IN_WIND_SPEED, RATED_WIND_SPEED, 10001)
    speeds = 0.5 * (edges[:-1] + edges[1:])
    # Exact Weibull probability of each bin, with midpoint power values.
    probability = (
        np.exp(-(edges[:-1] / WEIBULL_SCALE) ** WEIBULL_SHAPE)
        - np.exp(-(edges[1:] / WEIBULL_SCALE) ** WEIBULL_SHAPE)
    )
    return 8760 * np.sum(np.interp(speeds, wind, power) * probability) / 1e6


def main():
    for path in [REFERENCE_FILE, *RESULT_FILES.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"HAWC2S result file not found: {path}")

    reference = load_pwr(REFERENCE_FILE)
    cases = {cone: load_pwr(path) for cone, path in RESULT_FILES.items()}
    reference_aep = calculate_aep(reference)
    if reference_aep <= 0:
        raise ValueError("Reference AEP must be positive for percentage comparison.")

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    titles = ["Power Curve", "Flapwise Tip Position", "Estimated Tower Clearance",
              "Below-rated Power Curve", "Thrust Curve"]
    ylabels = ["Aerodynamic Power [MW]", "Tip y [m]", "Clearance [m]",
               "Aerodynamic Power [MW]", "Aerodynamic Thrust [MN]"]

    def plot_case(data, label, color, linestyle="-"):
        wind = np.atleast_1d(data["V_ms"])
        order = np.argsort(wind)
        clearance = estimate_tower_clearance(
            data["Tip_x_m"], data["Tip_y_m"], data["Tip_z_m"]
        )
        values = [data["P_kW"] / 1000, data["Tip_y_m"], clearance,
                  data["P_kW"] / 1000, data["T_kN"] / 1000]
        for ax, value in zip(axs.flat, values):
            ax.plot(wind[order], np.atleast_1d(value)[order],
                    label=label, color=color, linestyle=linestyle)

    plot_case(reference, "Reference: 0°, 100% stiffness", "black", "--")
    colors = [f"C{i % 10}" for i in range(len(cases))]
    aeps = [reference_aep]
    differences = [0.0]
    print(f"Below-rated aerodynamic AEP ({CUT_IN_WIND_SPEED:g}–{RATED_WIND_SPEED:g} m/s)")
    print(f"Weibull shape={WEIBULL_SHAPE:g}, scale={WEIBULL_SCALE:g} m/s")
    print(f"Reference: {reference_aep:.4f} GWh/year")
    for (cone, data), color in zip(cases.items(), colors):
        plot_case(data, f"{cone:g}°, 75% stiffness", color)
        aep = calculate_aep(data)
        difference = aep - reference_aep
        percent = 100 * difference / reference_aep
        aeps.append(aep)
        differences.append(percent)
        print(f"{cone:g}°: {aep:.4f} GWh/year; "
              f"difference {difference:+.4f} GWh/year ({percent:+.2f}%)")

    for ax, title, ylabel in zip(axs.flat, titles, ylabels):
        ax.set_title(title)
        ax.set_xlabel("Wind Speed [m/s]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axs[0, 0].legend(fontsize="small")
    axs[1, 0].set_xlim(CUT_IN_WIND_SPEED, RATED_WIND_SPEED)
    axs[0, 2].axhline(0, color="black", linestyle=":", linewidth=0.8)
    baseline_clearance = estimate_tower_clearance(
        reference["Tip_x_m"], reference["Tip_y_m"], reference["Tip_z_m"]
    )
    axs[0, 2].axhline(np.min(baseline_clearance), color="gray", linestyle="--",
                      label="Reference minimum")
    axs[0, 2].legend(fontsize="small")

    labels = ["Reference"] + [f"{cone:g}°" for cone in cases]
    bars = axs[1, 2].bar(labels, aeps, color=["black", *colors])
    for bar, value, percent in zip(bars, aeps, differences):
        axs[1, 2].annotate(
            f"{value:.3f}\n{percent:+.2f}%",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8,
        )
    axs[1, 2].set_ylabel("Below-rated AEP [GWh/year]")
    axs[1, 2].set_title("AEP and Difference from Reference")
    axs[1, 2].margins(y=0.25)
    axs[1, 2].grid(axis="y", alpha=0.3)
    fig.suptitle("Coning Comparison — 75% Stiffness — Shared 2° Optimized Curve")
    fig.text(
        0.5, 0.01,
        f"AEP: {CUT_IN_WIND_SPEED:g}–{RATED_WIND_SPEED:g} m/s, Weibull "
        f"k={WEIBULL_SHAPE:g}, A={WEIBULL_SCALE:g} m/s. "
        "Clearance: fixed-tower, point-tip estimate.", ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    plt.show()


if __name__ == "__main__":
    main()
