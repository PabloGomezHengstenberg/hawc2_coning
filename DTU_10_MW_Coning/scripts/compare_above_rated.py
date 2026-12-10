import numpy as np
import matplotlib.pyplot as plt
from lacbox.io import load_pwr
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "res_hawc2s"
REF_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_0.0.pwr"
CONE_POS_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_2.0_optimal.pwr"
CONE_NEG_PATH = RESULTS_DIR / "DTU_10MW_RWT_cone_flex_-2.0_optimal.pwr"

V_RATED = 11.4

ref = load_pwr(REF_PATH)
cone_pos = load_pwr(CONE_POS_PATH)
cone_neg = load_pwr(CONE_NEG_PATH)

cases = {
    "Reference 0°": (ref, "k--"),
    "Coning +2°": (cone_pos, "C0-"),
    "Coning -2°": (cone_neg, "C1-")
}

# ============================================================
# 2. ABSOLUTE COMPARISON
# ============================================================

channels = [
    ("P_kW", "Aerodynamic power [MW]", 1e-3),
    ("T_kN", "Rotor thrust [MN]", 1e-3),
    ("Flap_M_kNm", "Flapwise root moment [MNm]", 1e-3),
    ("Edge_M_kNm", "Edgewise root moment [MNm]", 1e-3),
    ("Tip_y_m", "Signed flapwise tip position [m]", 1),
    ("Pitch_deg", "Pitch angle [deg]", 1),
    ("Speed_rpm", "Rotor speed [rpm]", 1),
    ("Cp", "Power coefficient [-]", 1),
    ("Ct", "Thrust coefficient [-]", 1),
    ("Torque_kNm", "Aerodynamic torque [MNm]", 1e-3),
    ("Tip_z_m", "Radial tip position [m]", 1),
    ("Tip_x_m", "In-plane tip position [m]", 1),
]

fig, axes = plt.subplots(3, 4, figsize=(18, 11))

for ax, (channel, ylabel, scale) in zip(axes.flat, channels):

    for label, (data, style) in cases.items():

        ax.plot(
            data["V_ms"],
            data[channel] * scale,
            style,
            label=label
        )

    ax.axvline(V_RATED, color="grey", linestyle=":")
    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(
    "-2°, 0° and +2° coning — Optimized operating curves"
)

fig.tight_layout()

# ============================================================
# 3. INTERPOLATION AND OPERATING POINT FILTERING
# ============================================================

# Operating point equivalence tolerances
POWER_TOL = 0.2       # Maximum power difference [%]
RPM_TOL = 0.01        # Maximum rotor speed difference [rpm]
RATED_POWER_TOL = 0.3 # Maximum deviation from rated power [%]

# Common above-rated wind speed range
v_min = max(
    V_RATED,
    ref["V_ms"].min(),
    cone_pos["V_ms"].min(),
    cone_neg["V_ms"].min()
)

v_max = min(
    ref["V_ms"].max(),
    cone_pos["V_ms"].max(),
    cone_neg["V_ms"].max()
)

if v_min >= v_max:
    raise ValueError("No common above-rated wind speed range.")

V = np.linspace(v_min, v_max, 500)


# ------------------------------------------------------------
# Interpolation function
# ------------------------------------------------------------

def interpolate(data, channel):

    idx = np.argsort(data["V_ms"])

    return np.interp(
        V,
        data["V_ms"][idx],
        data[channel][idx],
        left=np.nan,
        right=np.nan
    )


# ------------------------------------------------------------
# Reference operating conditions
# ------------------------------------------------------------

P_ref = interpolate(ref, "P_kW")
rpm_ref = interpolate(ref, "Speed_rpm")

# Estimate rated aerodynamic power from the reference plateau,
# excluding the transition region around rated wind speed.
rated_mask = ref["V_ms"] >= V_RATED + 1.0

if not rated_mask.any():
    raise ValueError("No reference rated-power plateau found.")

P_rated = np.median(ref["P_kW"][rated_mask])


# ------------------------------------------------------------
# Identify equivalent operating points
# ------------------------------------------------------------

valid = (
    np.isfinite(P_ref)
    & np.isfinite(rpm_ref)
    & (P_ref > 0)
    & (
        np.abs(100 * (P_ref - P_rated) / P_rated)
        <= RATED_POWER_TOL
    )
)

for data in [cone_pos, cone_neg]:

    P = interpolate(data, "P_kW")
    rpm = interpolate(data, "Speed_rpm")

    # Power difference relative to reference
    power_error = np.abs(
        100 * (P - P_ref) / P_ref
    )

    # Rotor speed difference relative to reference
    rpm_error = np.abs(rpm - rpm_ref)

    # Deviation from rated aerodynamic power
    rated_error = np.abs(
        100 * (P - P_rated) / P_rated
    )

    valid &= (
        np.isfinite(P)
        & np.isfinite(rpm)
        & (power_error <= POWER_TOL)
        & (rpm_error <= RPM_TOL)
        & (rated_error <= RATED_POWER_TOL)
    )


if not valid.any():

    raise ValueError(
        "No equivalent rated operating points found. "
        "Check the operating curves and tolerances."
    )


# ------------------------------------------------------------
# Relative load reduction
# ------------------------------------------------------------

def relative_reduction(data, channel):

    L_ref = np.abs(interpolate(ref, channel))
    L_cone = np.abs(interpolate(data, channel))

    # Positive values indicate load reduction
    reduction = np.divide(
        100 * (L_ref - L_cone),
        L_ref,
        out=np.full_like(L_ref, np.nan),
        where=L_ref > 1e-8
    )

    # Exclude non-equivalent operating points
    reduction[~valid] = np.nan

    return reduction


# ------------------------------------------------------------
# Print filtering information
# ------------------------------------------------------------

print("\nOPERATING POINT FILTERING")
print("=" * 80)

print(f"Estimated rated aerodynamic power: {P_rated / 1000:.4f} MW")
print(f"Power tolerance: {POWER_TOL:.2f}%")
print(f"Rotor speed tolerance: {RPM_TOL:.3f} rpm")

print(f"\nTotal operating points: {len(V)}")
print(f"Valid operating points: {valid.sum()}")
print(f"Excluded operating points: {(~valid).sum()}")

print(
    f"Retained points: "
    f"{100 * valid.sum() / len(V):.2f}%"
)

print(
    f"Valid wind speed range: "
    f"{V[valid].min():.2f}–{V[valid].max():.2f} m/s"
)

# ============================================================
# 4. RELATIVE LOAD REDUCTION ABOVE RATED
# ============================================================

load_channels = [
    ("T_kN", "Rotor thrust"),
    ("Flap_M_kNm", "Flapwise root moment"),
    ("Edge_M_kNm", "Edgewise root moment"),
    ("Torque_kNm", "Aerodynamic torque"),
]

fig, axes = plt.subplots(
    2, 2, figsize=(14, 9), sharex=True
)

print("\nABOVE-RATED LOAD COMPARISON")
print("=" * 80)

for ax, (channel, label) in zip(axes.flat, load_channels):

    for name, data, color in [
        ("+2° coning", cone_pos, "C0"),
        ("-2° coning", cone_neg, "C1")
    ]:

        reduction = relative_reduction(data, channel)

        ax.plot(V, reduction, color=color, label=name)

        print(
            f"{label:25s} | {name:12s} | "
            f"Mean: {np.nanmean(reduction):7.3f}% | "
            f"Max: {np.nanmax(reduction):7.3f}% | "
            f"Min: {np.nanmin(reduction):7.3f}%"
        )

    ax.axhline(0, color="black", linestyle="--")
    ax.set_title(label)
    ax.set_xlabel("Wind speed [m/s]")
    ax.set_ylabel("Relative load reduction [%]")
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("Above-rated load reduction relative to reference")
fig.tight_layout()

# ============================================================
# 5. OPERATING POINT VERIFICATION
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

P_ref = interpolate(ref, "P_kW")
rpm_ref = interpolate(ref, "Speed_rpm")

print("\nOPERATING POINT VERIFICATION")
print("=" * 80)

for name, data, color in [
    ("+2° coning", cone_pos, "C0"),
    ("-2° coning", cone_neg, "C1")
]:

    P_cone = interpolate(data, "P_kW")
    rpm_cone = interpolate(data, "Speed_rpm")

    power_diff = 100 * (P_cone - P_ref) / P_ref
    rpm_diff = rpm_cone - rpm_ref

    axes[0].plot(
        V, power_diff, color=color, label=name
    )

    axes[1].plot(
        V, rpm_diff, color=color, label=name
    )

    print(f"\n{name}")

    print(
        f"Maximum absolute power difference: "
        f"{np.max(np.abs(power_diff)):.4f}%"
    )

    print(
        f"Maximum absolute rotor speed difference: "
        f"{np.max(np.abs(rpm_diff)):.4f} rpm"
    )

axes[0].set_ylabel("Relative power difference [%]")
axes[0].set_title("Power equivalence")

axes[1].set_ylabel("Rotor speed difference [rpm]")
axes[1].set_title("Rotor speed equivalence")

for ax in axes:
    ax.axhline(0, color="black", linestyle="--")
    ax.set_xlabel("Wind speed [m/s]")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

# ============================================================
# 6. FLAPWISE TIP POSITION COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

tip_limit = np.max(ref["Tip_y_m"])

for label, (data, style) in cases.items():

    ax.plot(
        data["V_ms"],
        data["Tip_y_m"],
        style,
        label=label
    )

ax.axhline(
    tip_limit,
    color="red",
    linestyle=":",
    label="Maximum reference tip position"
)

ax.axvline(V_RATED, color="grey", linestyle=":")

ax.set_xlabel("Wind speed [m/s]")
ax.set_ylabel("Signed flapwise tip position [m]")
ax.set_title("Blade tip position constraint")
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

plt.show()