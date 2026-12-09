"""Plot available stiffness-study .pwr files, without generating new cases.

Run: python scripts/stiffness_plot.py
Uses the same geometric clearance estimate as power_plot.py.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from lacbox.io import load_pwr

from tower_clearance import estimate_tower_clearance

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "res_hawc2s"
# None includes all available results. Example filters: [2.0], [0.99, 0.95].
CONE_ANGLES = None
STIFFNESS_FACTORS = [0.8, 0.75 , 0.73]
BASELINE_FILE = RESULT_DIR / "DTU_10MW_RWT_cone_flex_0.0.pwr"
PATTERN = re.compile(r"DTU_10MW_RWT_cone_flex_([\d.]+)_stiffness_([\d.]+)\_optimized.pwr")


def load_case(path):
    data = {key: np.atleast_1d(value) for key, value in load_pwr(path).items()}
    required = ("V_ms", "Tip_x_m", "Tip_y_m", "Tip_z_m", "Speed_rpm", "Pitch_deg")
    if any(not np.all(np.isfinite(data[key])) for key in required):
        raise ValueError(f"Non-finite plotting data in {path}")
    order = np.argsort(data["V_ms"])
    data = {key: value[order] for key, value in data.items()}
    data["clearance"] = estimate_tower_clearance(
        data["Tip_x_m"], data["Tip_y_m"], data["Tip_z_m"]
    )
    return data


def plot_results(result_dir=RESULT_DIR, baseline_file=BASELINE_FILE):
    cases = []
    for path in Path(result_dir).glob("*_stiffness_*.pwr"):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        cone, factor = map(float, match.groups())
        if CONE_ANGLES is not None and cone not in CONE_ANGLES:
            continue
        if STIFFNESS_FACTORS is not None and factor not in STIFFNESS_FACTORS:
            continue
        cases.append((cone, factor, path))
    if not cases:
        raise FileNotFoundError(
            f"No matching stiffness-study .pwr files in {result_dir}. "
            "Run the generated HAWC2S cases first, or check the filters."
        )

    fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

    def add_curves(data, label, **style):
        for ax, values in zip(axs.flat, (
            data["Tip_y_m"], data["clearance"],
            data["Speed_rpm"], data["Pitch_deg"],
        )):
            ax.plot(data["V_ms"], values, label=label, **style)

    baseline = None
    if Path(baseline_file).exists():
        baseline = load_case(baseline_file)
        add_curves(baseline, "Baseline: 0°, stiffness 100%", color="black", linestyle="--")
        required_clearance = np.min(baseline["clearance"])
        axs[0, 1].axhline(
            required_clearance, color="black", linestyle=":",
            label=f"Baseline minimum: {required_clearance:.2f} m",
        )
    else:
        print(f"Baseline unavailable: {baseline_file}; plotting study cases only.")

    for cone, factor, path in sorted(cases):
        data = load_case(path)
        label = f"{cone:g}°, stiffness {factor:.1%}"
        add_curves(data, label)
        index = np.argmin(data["clearance"])
        message = (
            f"{label}: minimum estimated clearance {data['clearance'][index]:.2f} m "
            f"at {data['V_ms'][index]:g} m/s"
        )
        if baseline is not None:
            message += f"; margin to baseline minimum {data['clearance'][index] - required_clearance:+.2f} m"
        print(message)

    titles = ("Flapwise Tip Position", "Estimated Tower Clearance",
              "Rotor Speed", "Pitch Angle")
    labels = ("Tip y [m]", "Tip-to-tower Clearance [m]", "Rotor Speed [rpm]", "Pitch Angle [deg]")
    for ax, title, ylabel in zip(axs.flat, titles, labels):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Wind Speed [m/s]")
        ax.grid(True, alpha=0.3)
    axs[0, 0].legend(fontsize="small")
    axs[0, 1].legend(fontsize="small")
    fig.suptitle("Blade Stiffness Study — Uniform E/G Scaling")
    fig.text(0.5, 0.01, "Clearance: downward-passage geometric estimate; fixed tower and point tip.", ha="center")
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    return fig

def plot_power_and_aep(
    result_dir=RESULT_DIR,
    baseline_file=BASELINE_FILE,
    weibull_shape=2.0,
    weibull_scale=10.0,
    rated_wind_speed=11.4,
):
    """Plot below-rated power and its contribution to gross annual energy.

    Weibull scale is in m/s and is not the mean wind speed.
    Energy above rated is excluded; Weibull probabilities are not normalized
    over the below-rated interval.
    """
    parameters = [weibull_shape, weibull_scale, rated_wind_speed]
    if not np.all(np.isfinite(parameters)) or min(parameters) <= 0:
        raise ValueError("Weibull parameters and rated wind speed must be positive.")

    cases = []
    for path in Path(result_dir).glob("*_stiffness_*.pwr"):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue

        cone, factor = map(float, match.groups())
        if CONE_ANGLES is not None and cone not in CONE_ANGLES:
            continue
        if STIFFNESS_FACTORS is not None and factor not in STIFFNESS_FACTORS:
            continue

        cases.append((cone, factor, path))

    if not cases:
        raise FileNotFoundError("No matching stiffness-study results found.")
    if not Path(baseline_file).exists():
        raise FileNotFoundError(f"Baseline required for AEP: {baseline_file}")

    baseline = load_case(baseline_file)
    datasets = [("Baseline: 0°, stiffness 100%", baseline)]
    datasets += [
        (f"{cone:g}°, stiffness {factor:.1%}", load_case(path))
        for cone, factor, path in sorted(cases)
    ]

    # Use one common below-rated interval and reject incomplete coverage.
    v_min = float(baseline["V_ms"][0])
    v_max = float(rated_wind_speed)
    if v_min < 0 or v_max <= v_min:
        raise ValueError("Rated wind speed must exceed the lowest wind speed.")

    for label, data in datasets:
        wind = data["V_ms"]
        power = data["P_kW"]

        if (
            len(wind) < 2
            or not np.all(np.isfinite(wind))
            or np.any(np.diff(wind) <= 0)
        ):
            raise ValueError(f"{label}: wind speeds must be finite and increasing.")
        if not np.all(np.isfinite(power)):
            raise ValueError(f"{label}: invalid power values.")
        if not np.isclose(wind[0], v_min):
            raise ValueError(f"{label}: lowest wind speed differs from baseline.")
        if wind[-1] < v_max:
            raise ValueError(
                f"{label}: results must extend to {v_max:g} m/s or higher."
            )

    # Midpoint quadrature avoids a singular Weibull density at zero wind
    # speed when the shape parameter is less than one.
    edges = np.linspace(v_min, v_max, 10001)
    wind_grid = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    k, scale = weibull_shape, weibull_scale
    density = (
        (k / scale)
        * (wind_grid / scale) ** (k - 1)
        * np.exp(-(wind_grid / scale) ** k)
    )

    aep_gwh = []
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    for index, (label, data) in enumerate(datasets):
        style = {"color": "black", "linestyle": "--"} if index == 0 else {}

        wind = data["V_ms"]
        plot_wind = np.concatenate((
            [v_min],
            wind[(wind > v_min) & (wind < v_max)],
            [v_max],
        ))
        plot_power = np.interp(plot_wind, wind, data["P_kW"])

        axs[0].plot(
            plot_wind, plot_power / 1000,
            label=label, **style,
        )

        power = np.interp(wind_grid, wind, data["P_kW"])
        mean_power_kw = np.sum(power * density * widths)
        aep_gwh.append(mean_power_kw * 8760 / 1e6)

    aep_gwh = np.asarray(aep_gwh)
    if aep_gwh[0] <= 0:
        raise ValueError("Baseline below-rated AEP must be positive.")

    difference_gwh = aep_gwh - aep_gwh[0]
    difference_pct = 100 * difference_gwh / aep_gwh[0]
    labels = [label for label, _ in datasets]

    print(
        f"\nBelow-rated gross aerodynamic AEP: "
        f"Weibull k={k:g}, A={scale:g} m/s"
        f"\nIntegrated range: {v_min:g}–{v_max:g} m/s."
        "\nEnergy outside this range is excluded."
    )
    for label, aep, delta, percent in zip(
        labels, aep_gwh, difference_gwh, difference_pct
    ):
        print(
            f"{label}: {aep:.3f} GWh/year | "
            f"ΔAEP = {delta:+.3f} GWh/year ({percent:+.2f}%)"
        )

    axs[0].set_xlabel("Wind Speed [m/s]")
    axs[0].set_ylabel("Aerodynamic Power [MW]")
    axs[0].set_title("Below-rated Power Curves")
    axs[0].set_xlim(v_min, v_max)
    axs[0].legend(fontsize="small")
    axs[0].grid(True, alpha=0.3)

    bars = axs[1].bar(
        np.arange(len(labels)),
        difference_pct,
        color=["gray"] + [
            "tab:green" if value >= 0 else "tab:red"
            for value in difference_pct[1:]
        ],
    )
    for bar, value in zip(bars, difference_pct):
        axs[1].annotate(
            f"{value:+.2f}%",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5 if value >= 0 else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
        )

    axs[1].set_xticks(np.arange(len(labels)))
    axs[1].set_xticklabels(labels, rotation=25, ha="right")
    axs[1].set_ylabel("Below-rated AEP Difference from Baseline [%]")
    axs[1].set_title(
        f"Baseline Below-rated AEP: {aep_gwh[0]:.3f} GWh/year"
    )
    axs[1].axhline(0, color="black", linewidth=0.8)
    axs[1].grid(axis="y", alpha=0.3)
    axs[1].margins(y=0.25)

    fig.suptitle(
        f"Below-rated Aerodynamic AEP — "
        f"Weibull k={k:g}, A={scale:g} m/s"
    )
    fig.tight_layout()
    return fig

if __name__ == "__main__":
    plot_results()
    plot_power_and_aep(
        weibull_shape=2.0,
        weibull_scale=10.0,
        rated_wind_speed=11.4,
    )
    plt.show()
