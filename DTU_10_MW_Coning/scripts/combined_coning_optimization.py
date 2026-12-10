"""Combined below/above-rated steady-state coning optimisation (100% stiffness).
Run from the same script folder as the previous optimisation.
One full-range operating curve per angle; only active and original reference are analysed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "res_hawc2s"
REFERENCE_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_0.0.pwr"
OUTPUT_DIR = ROOT / "Coning_combined_active_only_1.0stiff"

# One independently optimised full-range .pwr file per nonzero angle.
BELOW_PATTERN = "DTU_10MW_RWT_cone_flex_{angle:.1f}.pwr"

ABOVE_PATTERN = "DTU_10MW_RWT_cone_flex_{angle:.1f}_optimal.pwr"

STIFFNESS = 1.0
CONE_ANGLES = np.arange(-2.0, 0.01, 0.5)
CONE_MIN, CONE_MAX = CONE_ANGLES.min(), CONE_ANGLES.max()
V_CUT_IN, V_RATED, V_CUT_OUT = 4.0, 11.4, 25.0
DV = 0.01
V_MEAN = 10.0                         # Rayleigh mean [m/s]
EFFICIENCY = 1.0                     # Gross aerodynamic energy
MAX_POWER_MW = 10.6383
RATED_RPM = 9.6
POWER_TOL_MW = 0.001                 # Below-rated upper limit [MW]
POWER_TOL = 0.2                      # Above-rated reference difference [%]
RATED_POWER_TOL = 0.3                # Above-rated target difference [%]
RPM_TOL = 0.01                       # Above-rated tolerance [rpm]
SHAFT_TILT_DEG = 5.0
CLEARANCE_MARGIN = 0.0               # Relative to minimum reference proxy [m]
TOL = 1e-8

# ============================================================
# 2. DATA LOADING / CLEARANCE
# ============================================================
CHANNELS = {
    "Power": ("P_kW", 1e-3),
    "Thrust": ("T_kN", 1e-3),
    "Flap_moment": ("Flap_M_kNm", 1e-3),
    "Edge_moment": ("Edge_M_kNm", 1e-3),
    "Tip_y": ("Tip_y_m", 1.0),
    "Tip_z": ("Tip_z_m", 1.0),
    "Pitch": ("Pitch_deg", 1.0),
    "Rotor_speed": ("Speed_rpm", 1.0),
    "Torque": ("Torque_kNm", 1e-3),
}
VARIABLES = list(CHANNELS) + ["Clearance"]
I = {name: i for i, name in enumerate(VARIABLES)}


def load_results(path):
    from lacbox.io import load_pwr
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}\nCheck the file pattern in Section 1.")
    raw = load_pwr(str(path))
    df = pd.DataFrame({"Wind_speed": raw["V_ms"], **{
        name: np.asarray(raw[channel], dtype=float) * scale
        for name, (channel, scale) in CHANNELS.items()
    }}).sort_values("Wind_speed").reset_index(drop=True)
    if len(df) < 2 or df["Wind_speed"].duplicated().any():
        raise ValueError(f"Insufficient or duplicate wind speeds: {path}")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Non-finite simulation results: {path}")
    # Projection at downward blade passage, same sign convention as before.
    # Constant overhang and tower radius cancel in a relative clearance limit.
    tilt = np.deg2rad(SHAFT_TILT_DEG)
    df["Clearance"] = df["Tip_z"] * np.sin(tilt) - df["Tip_y"] * np.cos(tilt)
    return df


def load_cases(reference, pattern):

    cases = {}

    for beta in CONE_ANGLES:

        if np.isclose(beta, 0.0):

            cases[beta] = reference.copy()
            path = REFERENCE_PATH

        else:

            path = RESULTS_DIR / pattern.format(
                angle=beta,
                stiffness=STIFFNESS
            )

            cases[beta] = load_results(path)

        print(f"Loaded {beta:+.1f} deg: {path.name}")

    return cases

def sample(df, V):
    """Columns follow VARIABLES; no extrapolation."""
    return np.column_stack([
        np.interp(V, df["Wind_speed"], df[c], left=np.nan, right=np.nan)
        for c in VARIABLES
    ])


def make_grid(lo, hi, cases, reference):
    knots = np.concatenate([reference["Wind_speed"].to_numpy(), *[
        df["Wind_speed"].to_numpy() for df in cases.values()
    ]])
    grid = np.r_[np.linspace(lo, hi, int(round((hi-lo)/DV))+1),
                 knots[(knots >= lo) & (knots <= hi)], lo, hi]
    return np.unique(np.round(grid, 10))


# ============================================================
# 3. CONSTRAINTS AND INTERPOLATION
# ============================================================
def reference_rated(ref):
    return (np.isfinite(ref).all()
            and abs(ref[I["Power"]] / MAX_POWER_MW - 1) * 100 <= RATED_POWER_TOL + TOL
            and abs(ref[I["Rotor_speed"]] - RATED_RPM) <= RPM_TOL + TOL)


def limits(ref, region):
    """Bounds on affine (linearly interpolated) channels."""
    bounds = [(I["Clearance"], CLEARANCE_MARGIN, np.inf)]
    if region == "below":
        # Allow the pitch and speed of each independently optimised curve.
        # Enforce the turbine speed ceiling, not identical schedules.
        bounds.append((I["Rotor_speed"], 0.0, RATED_RPM+RPM_TOL))
    else:
        P, rpm = ref[I["Power"]], ref[I["Rotor_speed"]]
        lo = max(P*(1-POWER_TOL/100), MAX_POWER_MW*(1-RATED_POWER_TOL/100))
        hi = min(P*(1+POWER_TOL/100), MAX_POWER_MW*(1+RATED_POWER_TOL/100))
        bounds += [(I["Power"], lo, hi),
                   (I["Rotor_speed"], max(rpm-RPM_TOL, RATED_RPM-RPM_TOL),
                    min(rpm+RPM_TOL, RATED_RPM+RPM_TOL))]
    return bounds


def point_feasible(x, bounds, region):
    if not np.isfinite(x).all():
        return False
    if not all(lo-TOL <= x[j] <= hi+TOL for j, lo, hi in bounds):
        return False
    return (region != "below" or
            -TOL <= x[I["Power"]] <= MAX_POWER_MW+POWER_TOL_MW+TOL)


def affine_interval(left, right, bounds):
    """Intersect every affine constraint with 0 <= t <= 1."""
    t_lo, t_hi = 0.0, 1.0
    for j, lo, hi in bounds:
        x = left[j]
        d = right[j] - x
        if abs(d) <= TOL:
            if not lo-TOL <= x <= hi+TOL:
                return None
            continue
        a, b = (lo-x)/d, (hi-x)/d
        t_lo = max(t_lo, min(a, b))
        t_hi = min(t_hi, max(a, b))
        if t_lo > t_hi + TOL:
            return None
    if t_lo > t_hi:
        t_lo = t_hi = (t_lo + t_hi) / 2
    return max(0., t_lo), min(1., t_hi)


def real_roots(a, b, c):
    if abs(a) <= TOL:
        return [] if abs(b) <= TOL else [-c/b]
    return [float(r.real) for r in np.roots([a, b, c]) if abs(r.imag) <= TOL]


def power_curvature(points, ref):
    """Fit quadratic curvature; local interpolation preserves simulated nodes."""
    good = np.array([np.isfinite(x).all() for x in points])
    if good.sum() < 3:
        return 0.0
    beta = CONE_ANGLES[good]
    power = points[good, I["Power"]]
    return float(np.polyfit(beta, power - ref[I["Power"]], 2)[0])


# ============================================================
# 4. POINTWISE OPTIMISATION
# ============================================================
def optimize_point(points, ref, region):
    if not np.isfinite(ref).all() or (region == "above" and not reference_rated(ref)):
        return None, "Invalid reference operating point"
    bounds = limits(ref, region)
    candidates = []
    for beta, x in zip(CONE_ANGLES, points):
        if point_feasible(x, bounds, region):
            candidates.append((float(beta), x.copy(), False))

    curvature = power_curvature(points, ref) if region == "below" else 0.0

    for i in range(len(CONE_ANGLES)-1):
        left, right = points[i], points[i+1]
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            continue
        interval = affine_interval(left, right, bounds)
        if interval is None:
            continue
        t_lo, t_hi = interval
        if t_lo > t_hi:
            continue
        ts = [t_lo, t_hi]
        db = CONE_ANGLES[i+1] - CONE_ANGLES[i]
        if region == "below":
            # P(t) = linear nodal interpolation + fitted curvature correction.
            # This quadratic is exact at both simulated endpoints.
            a = curvature * db**2
            b = right[I["Power"]] - left[I["Power"]] - a
            c = left[I["Power"]]
            if abs(a) > TOL:
                ts.append(-b/(2*a))
            for p_limit in [0.0, MAX_POWER_MW+POWER_TOL_MW]:
                ts.extend(real_roots(a, b, c-p_limit))
        else:
            # An absolute linear moment has a possible minimum at zero.
            m0, m1 = left[I["Flap_moment"]], right[I["Flap_moment"]]
            if abs(m1-m0) > TOL:
                ts.append(-m0/(m1-m0))

        for t in ts:
            if not np.isfinite(t) or t < t_lo-TOL or t > t_hi+TOL:
                continue
            t = float(np.clip(t, t_lo, t_hi))
            x = left + t*(right-left)
            if region == "below":
                x[I["Power"]] = (a*t+b)*t+c
            if point_feasible(x, bounds, region):
                beta = CONE_ANGLES[i] + t*db
                interpolated = not np.any(np.isclose(beta, CONE_ANGLES, atol=TOL, rtol=0))
                candidates.append((float(beta), x, bool(interpolated)))

    if not candidates:
        return None, "No feasible coning angle"
    if region == "below":
        key = lambda q: (-q[1][I["Power"]], -q[1][I["Clearance"]], abs(q[0]))
    else:
        key = lambda q: (abs(q[1][I["Flap_moment"]]), -q[1][I["Clearance"]], abs(q[0]))
    return min(candidates, key=key), "Optimal"


def optimize_region(cases, reference, lo, hi, region):
    V = make_grid(lo, hi, cases, reference)
    refs = sample(reference, V)
    samples = np.stack([sample(cases[b], V) for b in CONE_ANGLES], axis=1)
    rows = []
    for v, ref, points in zip(V, refs, samples):
        ref_valid = np.isfinite(ref).all() and (region == "below" or reference_rated(ref))
        result, status = optimize_point(points, ref, region)
        if result is None:
            beta, x, interpolated = np.nan, np.full(len(VARIABLES), np.nan), False
        else:
            beta, x, interpolated = result
        rows.append({"Wind_speed": v, "Region": region, "Optimal_coning": beta,
                     "Feasible": result is not None, "Reference_valid": ref_valid,
                     "Interpolated": interpolated, "Status": status,
                     **dict(zip(VARIABLES, x))})

    return pd.DataFrame(rows)


def reference_region(reference, grid, region):
    """Original reference sampled on the identical regional grid."""
    points = sample(reference, grid)
    rows = []
    for v, x in zip(grid, points):
        finite = np.isfinite(x).all()
        rows.append({"Wind_speed": v, "Region": region,
                     "Optimal_coning": 0.0, "Feasible": bool(finite),
                     "Reference_valid": bool(finite),
                     **dict(zip(VARIABLES, x))})
    return pd.DataFrame(rows)


def combine(below, above):
    # The above-rated solution owns the rated boundary in the exported schedule.
    # Integration uses the two separate one-sided curves.
    return pd.concat([below[below["Wind_speed"] < V_RATED], above], ignore_index=True)


# ============================================================
# 5. AEP AND LOAD METRICS
# ============================================================
def pdf(V):
    # Weibull k=2 (Rayleigh), scale A = mean / Gamma(1.5).
    A = V_MEAN / (np.sqrt(np.pi)/2)
    return 2*V/A**2 * np.exp(-(V/A)**2)


def integral(y, V):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, V)
    return np.trapz(y, V)


def aep(df):
    """Gross aerodynamic AEP [GWh/y], zero generation outside cut-in/out."""
    V, P = df["Wind_speed"].to_numpy(), df["Power"].to_numpy()
    if not df["Feasible"].all() or not np.isfinite(P).all():
        return np.nan
    return 8760 * EFFICIENCY / 1000 * integral(P*pdf(V), V)


def weighted_moment(df):
    V = df["Wind_speed"].to_numpy()
    M = np.abs(df["Flap_moment"].to_numpy())
    if not df["Feasible"].all() or not np.isfinite(M).all():
        return np.nan
    return integral(M*pdf(V), V)/integral(pdf(V), V)


def coverage(df, column="Feasible"):
    V = df["Wind_speed"].to_numpy()
    return 100 * integral(df[column].to_numpy(dtype=float), V)/(V[-1]-V[0])


def metrics(label, below, above):
    valid = below["Feasible"].all() and above["Feasible"].all()
    A_b, A_a = aep(below), aep(above)
    M = weighted_moment(above)
    combined = combine(below, above)
    peak = np.abs(np.r_[below["Flap_moment"], above["Flap_moment"]])
    return {"Configuration": label, "Fully_feasible": valid,
            "Below_coverage_pct": coverage(below), "Above_coverage_pct": coverage(above),
            "AEP_below_GWh": A_b, "AEP_above_GWh": A_a,
            "AEP_total_GWh": A_b+A_a,
            "Weighted_above_FRM_MNm": M,
            "Peak_FRM_MNm": np.max(peak) if valid and np.isfinite(peak).all() else np.nan,
            "Minimum_relative_clearance_m": combined["Clearance"].min() if valid else np.nan}


def relative_reduction(ref, active, channel, magnitude=True):
    r, a = ref[channel].to_numpy(), active[channel].to_numpy()
    if magnitude:
        r, a = np.abs(r), np.abs(a)
    return np.divide(100*(r-a), r, out=np.full_like(r, np.nan), where=np.abs(r)>TOL)


# ============================================================
# 6. PLOTS
# ============================================================
def plot_results(active, ref, summary):
    V = active["Wind_speed"]
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), sharex=True)
    ax = axes.flat[0]
    ax.axhline(0, color="grey", ls="--", label="Reference")
    ax.plot(V, active["Optimal_coning"], "k", lw=2, label="Active coning")
    ax.set_ylim(CONE_MIN-.2, max(CONE_MAX, 0)+.2)
    ax.set_ylabel("Additional coning [deg]")
    ax.set_title("Optimal active coning")
    channels = [
        ("Power", "Aerodynamic power [MW]"), ("Pitch", "Pitch angle [deg]"),
        ("Flap_moment", "Flapwise root moment [MNm]"), ("Thrust", "Rotor thrust [MN]"),
        ("Edge_moment", "Edgewise root moment [MNm]"),
        ("Clearance", "Clearance relative to reference minimum [m]"),
        ("Rotor_speed", "Rotor speed [rpm]")]
    for ax, (channel, ylabel) in zip(axes.flat[1:8], channels):
        ax.plot(V, ref[channel], "C0--", lw=1.5, label="Reference 0°")
        ax.plot(V, active[channel], "k", lw=2, label="Active coning")
        ax.set_ylabel(ylabel)
        if channel == "Clearance":
            ax.axhline(CLEARANCE_MARGIN, color="red", ls=":", label="Clearance limit")
            ax.legend(fontsize=8)
        elif channel == "Power":
            ax.axhline(MAX_POWER_MW, color="grey", ls=":")
        elif channel == "Rotor_speed":
            ax.axhline(RATED_RPM, color="grey", ls=":")
    ax = axes.flat[8]
    for ch, label in [("Flap_moment", "Flapwise moment"), ("Edge_moment", "Edgewise moment"), ("Thrust", "Thrust")]:
        ax.plot(V, relative_reduction(ref, active, ch), label=label)
    ax.axhline(0, color="grey", ls="--")
    ax.set_ylabel("Load reduction [%]")
    ax.set_title("Reduction relative to 0°")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.axvline(V_RATED, color="grey", ls=":")
        ax.set_xlim(V_CUT_IN, V_CUT_OUT)
        ax.set_xlabel("Wind speed [m/s]")
        ax.grid(alpha=.3)
    axes.flat[1].legend(fontsize=8)
    fig.suptitle("Combined active coning optimisation — 100% stiffness")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR/"combined_optimization.png", dpi=200)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    ax.plot(V, relative_reduction(ref, active, "Power", False), "k", lw=2)
    ax.axhline(0, color="grey", ls="--")
    ax.axvline(V_RATED, color="grey", ls=":")
    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel("Power reduction vs 0° [%]")
    ax.set_title("Negative reduction = power gain")

    ax = axes[0, 1]
    x = np.arange(len(summary))
    b, a = summary["AEP_below_GWh"], summary["AEP_above_GWh"]
    # Do not represent a missing region as zero or a partial total.
    ax.bar(x, b.where(summary["Fully_feasible"]), label="Below rated")
    ax.bar(x, a.where(summary["Fully_feasible"]), bottom=b.where(summary["Fully_feasible"]), label="Above rated")
    for i, r in summary.iterrows():
        if r["Fully_feasible"] and np.isfinite(r["AEP_total_GWh"]):
            ax.text(i, r["AEP_total_GWh"], f"{r['AEP_total_GWh']:.3f}", ha="center", va="bottom")
        else:
            ax.text(i, .05, "Incomplete", transform=ax.get_xaxis_transform(), ha="center")
    ax.set_xticks(x, summary["Configuration"])
    ax.set_ylabel("Gross aerodynamic AEP [GWh/year]")
    ax.set_title("Annual energy production")
    ax.legend(fontsize=8)
    ax.margins(y=.15)

    ax = axes[1, 0]
    change = [summary.iloc[-1][f"AEP_{region}_change_pct"] for region in ["below", "above", "total"]]
    ax.bar(["Below rated", "Above rated", "Total"], change)
    ax.axhline(0, color="grey", ls="--")
    ax.set_ylabel("AEP change vs reference [%]")
    ax.set_title("Positive change = energy gain")

    ax = axes[1, 1]
    # Equal-power load indicator: absolute moment reduction at each wind speed.
    delta = 1000*(np.abs(ref["Flap_moment"]) - np.abs(active["Flap_moment"]))
    ax.plot(V, delta.where(V >= V_RATED), "k", lw=2)
    ax.axhline(0, color="grey", ls="--")
    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel("Absolute moment reduction [kNm]")
    ax.set_title("Above-rated flapwise moment reduction")
    for ax in axes.flat:
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR/"combined_AEP_and_power.png", dpi=200)
    plt.show()


# ============================================================
# 7. MAIN
# ============================================================
def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reference = load_results(REFERENCE_PATH)

    # Load below-rated simulation results
    print("\nLOADING BELOW-RATED CASES")
    cases_below = load_cases(reference, BELOW_PATTERN)

    # Load above-rated simulation results
    print("\nLOADING ABOVE-RATED CASES")
    cases_above = load_cases(reference, ABOVE_PATTERN)

    # Verify wind speed coverage
    for cases, lo, hi in [
        (cases_below, V_CUT_IN, V_RATED),
        (cases_above, V_RATED, V_CUT_OUT)
    ]:

        for angle, df in cases.items():

            if (
                df["Wind_speed"].min() > lo + TOL
                or df["Wind_speed"].max() < hi - TOL
            ):

                raise ValueError(
                    f"Curve {angle:+.1f}° does not "
                    f"cover the {lo}–{hi} m/s range."
                )

    # Common reference clearance
    V_ref = make_grid(
        V_CUT_IN, V_CUT_OUT, {}, reference
    )

    clearance_ref = np.min(
        sample(reference, V_ref)[:, I["Clearance"]]
    )

    print(
        f"\nMinimum reference projected tip clearance term: "
        f"{clearance_ref:.4f} m"
    )

    reference["Clearance"] -= clearance_ref

    for cases in [cases_below, cases_above]:

        for df in cases.values():

            df["Clearance"] -= clearance_ref

    # Below-rated power optimisation
    below = optimize_region(
        cases_below,
        reference,
        V_CUT_IN,
        V_RATED,
        "below"
    )

    # Above-rated load optimisation
    above = optimize_region(
        cases_above,
        reference,
        V_RATED,
        V_CUT_OUT,
        "above"
    )
    ref_b = reference_region(reference, below["Wind_speed"], "below")
    ref_a = reference_region(reference, above["Wind_speed"], "above")
    active = combine(below, above)
    ref = combine(ref_b, ref_a)

    summary = pd.DataFrame([metrics("Reference 0°", ref_b, ref_a), metrics("Active", below, above)])
    for region in ["below", "above", "total"]:
        col = f"AEP_{region}_GWh"
        base = summary.iloc[0][col]
        summary[f"AEP_{region}_change_pct"] = 100*(summary[col]/base-1) if base > TOL else np.nan
        summary[f"AEP_{region}_change_MWh"] = 1000*(summary[col]-base)
    M_ref = summary.iloc[0]["Weighted_above_FRM_MNm"]
    summary["Weighted_FRM_reduction_pct"] = 100*(1-summary["Weighted_above_FRM_MNm"]/M_ref) if M_ref > TOL else np.nan

    print("\nREFERENCE VS ACTIVE CONING")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nACTIVE SCHEDULE")
    print(f"Below feasible coverage: {coverage(below):.3f}%")
    print(f"Above feasible coverage: {coverage(above):.3f}%")
    print(f"Coning range: {active['Optimal_coning'].min():.3f} to {active['Optimal_coning'].max():.3f} deg")
    print(f"Interpolated operating points: {active['Interpolated'].sum()} / {len(active)}")
    print(f"Switch at rated: {below.iloc[-1]['Optimal_coning']:.3f} -> {above.iloc[0]['Optimal_coning']:.3f} deg")
    for region, opt, ref_region in [("Below", below, ref_b), ("Above", above, ref_a)]:
        print(f"\n{region.upper()}-RATED SCHEDULE CHECK")
        for ch, unit in [("Pitch", "deg"), ("Rotor_speed", "rpm")]:
            error = np.abs(opt[ch]-ref_region[ch])
            print(f"Maximum {ch} difference vs reference: {error.max():.5f} {unit}")
        for ch in ["Flap_moment", "Edge_moment", "Thrust", "Torque"]:
            reduction = relative_reduction(ref_region, opt, ch)
            if np.isfinite(reduction).any():
                print(f"{ch:15s} | Mean {np.nanmean(reduction):+.3f}% | Max {np.nanmax(reduction):+.3f}%")
    P_error = relative_reduction(ref_a, above, "Power", False)
    if np.isfinite(P_error).any():
        print(f"Max above-rated power difference: {np.nanmax(np.abs(P_error)):.4f}%")
    print("Note: above-rated AEP differences within the power tolerance are not demonstrated power gains.")
    if not below["Feasible"].all() or not above["Feasible"].all():
        print("WARNING: Incomplete feasible schedule. AEP of incomplete regions is not reported.")

    for opt, base in [(below, ref_b), (above, ref_a)]:
        for ch in ["Power", "Flap_moment", "Edge_moment", "Thrust", "Torque"]:
            opt[f"{ch}_reduction_pct"] = relative_reduction(base, opt, ch, ch != "Power")
    active = combine(below, above)
    active.to_csv(OUTPUT_DIR/"combined_optimized_coning.csv", index=False)
    below.to_csv(OUTPUT_DIR/"below_rated_optimized.csv", index=False)
    above.to_csv(OUTPUT_DIR/"above_rated_optimized.csv", index=False)
    summary.to_csv(OUTPUT_DIR/"combined_AEP_load_comparison.csv", index=False)
    plot_results(active, ref, summary)


if __name__ == "__main__":
    main()
