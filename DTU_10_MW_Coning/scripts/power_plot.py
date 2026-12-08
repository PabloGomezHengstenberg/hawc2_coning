import numpy as np

from pathlib import Path
import matplotlib.pyplot as plt
from lacbox.io import load_pwr

ROOT = Path.cwd()

# Geometry from _master_htc/DTU_10MW_RWT_cone.htc [m, deg].
# Update these if the model geometry changes. Tower radii follow the
# tower-clearance DLL settings, with a linear taper over the full tower.
SHAFT_TILT_DEG = 5.0
SHAFT_LENGTH_M = 7.1
TOWER_HEIGHT_M = 115.63
TOWERTOP_LENGTH_M = 2.75
TOWER_BASE_RADIUS_M = 4.15
TOWER_TOP_RADIUS_M = 2.75


def estimate_tower_clearance(tip_x, tip_y, tip_z):
    """Horizontal tip-to-tower surface gap at downward blade passage [m].

    HAWC2S coordinates are relative to the rotor centre: y is positive
    downwind, z is radial, and x is in-plane. Retain the sign of y.
    Assumes an undeformed vertical tower, fixed shaft tilt, and a point tip;
    excludes tower motion, blade thickness, and azimuth-dependent loading.
    This is not a minimum-distance search over a full rotor revolution.
    """
    tilt = np.deg2rad(SHAFT_TILT_DEG)
    hub_height = TOWER_HEIGHT_M + TOWERTOP_LENGTH_M + SHAFT_LENGTH_M * np.sin(tilt)
    overhang = SHAFT_LENGTH_M * np.cos(tilt)
    tip_height = hub_height - tip_y * np.sin(tilt) - tip_z * np.cos(tilt)
    if np.any((tip_height < 0) | (tip_height > TOWER_HEIGHT_M)):
        raise ValueError("Downward tip height is outside the tapered tower span.")
    tower_radius = TOWER_BASE_RADIUS_M + (
        TOWER_TOP_RADIUS_M - TOWER_BASE_RADIUS_M
    ) * tip_height / TOWER_HEIGHT_M
    upwind_distance = overhang - tip_y * np.cos(tilt) + tip_z * np.sin(tilt)
    return np.hypot(tip_x, upwind_distance) - tower_radius


# ============================================================
# LOAD HAWC2S CONING CASES
# ============================================================

cone_angles = [0.0, 0.5, 1.0, 1.5, 2.0]

results = {}

for cone in cone_angles:

    pwr_path = (
        ROOT
        / "res_hawc2s"
        / f"DTU_10MW_RWT_cone_flex_{cone}.pwr"
    )

    pwr = load_pwr(pwr_path)

    results[cone] = {
        "wsp":    pwr["V_ms"],
        "pitch":  pwr["Pitch_deg"],
        "rot":    pwr["Speed_rpm"],
        "power":  pwr["P_kW"],
        "thrust": pwr["T_kN"],
        "cp":     pwr["Cp"],
        "ct":     pwr["Ct"],
        "tip_y":  pwr["Tip_y_m"],
        "clearance": estimate_tower_clearance(
            pwr["Tip_x_m"], pwr["Tip_y_m"], pwr["Tip_z_m"]
        ),
        "flap_m": pwr["Flap_M_kNm"],
    }

rated_wind_speed = 11.4
print(f"Thrust at rated wind speed ({rated_wind_speed:.1f} m/s):")
for cone, data in results.items():
    thrust_at_rated = np.interp(
        rated_wind_speed,
        data["wsp"],
        data["thrust"],
    )
    print(
        f"  {cone:g}° coning: {thrust_at_rated:.2f} kN "
        f"({thrust_at_rated / 1000:.3f} MN)"
    )


# ============================================================
# FIGURE 1: AERODYNAMIC PERFORMANCE
# ============================================================

fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)

for cone, data in results.items():

    label = f"{cone:g}°"

    # Power
    axs[0, 0].plot(
        data["wsp"],
        data["power"] / 1e3,
        label=label
    )

    # Cp
    axs[0, 1].plot(
        data["wsp"],
        data["cp"]
    )

    # Thrust
    axs[1, 0].plot(
        data["wsp"],
        data["thrust"] / 1e3
    )

    # Ct
    axs[1, 1].plot(
        data["wsp"],
        data["ct"]
    )


# ------------------------------------------------------------
# Plot formatting
# ------------------------------------------------------------

axs[0, 0].set_ylabel("Aerodynamic Power [MW]")
axs[0, 0].set_title("Aerodynamic Power")
axs[0, 0].grid(True)
axs[0, 0].legend(title="Cone angle")

axs[0, 1].set_ylabel("Cp [-]")
axs[0, 1].set_title("Power Coefficient")
axs[0, 1].grid(True)

axs[1, 0].set_xlabel("Wind Speed [m/s]")
axs[1, 0].set_ylabel("Aerodynamic Thrust [MN]")
axs[1, 0].set_title("Aerodynamic Thrust")
axs[1, 0].grid(True)

axs[1, 1].set_xlabel("Wind Speed [m/s]")
axs[1, 1].set_ylabel("Ct [-]")
axs[1, 1].set_title("Thrust Coefficient")
axs[1, 1].grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 2: OPERATING CONDITIONS
# ============================================================

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))

for cone, data in results.items():

    label = f"{cone:g}°"

    # Rotor speed
    axs[0].plot(
        data["wsp"],
        data["rot"],
        label=label
    )

    # Pitch
    axs[1].plot(
        data["wsp"],
        data["pitch"],
        label=label
    )


axs[0].set_xlabel("Wind Speed [m/s]")
axs[0].set_ylabel("Rotor Speed [rpm]")
axs[0].set_title("Rotor Speed")
axs[0].grid(True)
axs[0].legend(title="Cone angle")

axs[1].set_xlabel("Wind Speed [m/s]")
axs[1].set_ylabel("Pitch Angle [deg]")
axs[1].set_title("Pitch Angle")
axs[1].grid(True)

plt.tight_layout()
plt.show()



# ============================================================
# LOAD HAWC2S CONING CASES --- 8M/S WIND SPEED
# ============================================================

HOURS_YEAR = 8760

results_1wsp = {}

for cone in cone_angles:

    pwr_path = (
        ROOT
        / "res_hawc2s"
        / f"DTU_10MW_RWT_cone_hawc2s_1wsp_{cone}.pwr"
    )

    pwr = load_pwr(pwr_path)

    results_1wsp[cone] = {
        "wsp":    pwr["V_ms"],
        "pitch":  pwr["Pitch_deg"],
        "rot":    pwr["Speed_rpm"],
        "power":  pwr["P_kW"],
        "thrust": pwr["T_kN"],
        "cp":     pwr["Cp"],
        "ct":     pwr["Ct"],
        "tip_y":  pwr["Tip_y_m"],
        "flap_m": pwr["Flap_M_kNm"],   # check exact key
        "edge_m": pwr["Edge_M_kNm"],   # check exact key
        "aep":    pwr["P_kW"] * HOURS_YEAR,
    }

# ============================================================
# CALCULATE AEP LOSS, THRUST REDUCTION AND FLAP MOMENT REDUCTION
# ============================================================

# Reference case: 0° additional coning
aep_ref = results_1wsp[0.0]["aep"]
thrust_ref = results_1wsp[0.0]["thrust"]
flap_m_ref = np.abs(results_1wsp[0.0]["flap_m"])

for cone in cone_angles:

    # AEP loss [%]
    results_1wsp[cone]["aep_loss"] = (
        (aep_ref - results_1wsp[cone]["aep"])
        / aep_ref * 100
    )

    # Thrust reduction [%]
    results_1wsp[cone]["thrust_reduction"] = (
        (thrust_ref - results_1wsp[cone]["thrust"])
        / thrust_ref * 100
    )

    # Flapwise root bending moment reduction [%]
    results_1wsp[cone]["flap_m_reduction"] = (
        (flap_m_ref - np.abs(results_1wsp[cone]["flap_m"]))
        / flap_m_ref * 100
    )


# ============================================================
# PREPARE PLOTTING DATA
# ============================================================

aep_loss = [
    float(np.squeeze(results_1wsp[cone]["aep_loss"]))
    for cone in cone_angles
]

thrust_reduction = [
    float(np.squeeze(results_1wsp[cone]["thrust_reduction"]))
    for cone in cone_angles
]

flap_m_reduction = [
    float(np.squeeze(results_1wsp[cone]["flap_m_reduction"]))
    for cone in cone_angles
]


# ============================================================
# PLOTS
# ============================================================

fig, axs = plt.subplots(1, 3, figsize=(16, 5))


# ------------------------------------------------------------
# AEP LOSS
# ------------------------------------------------------------

bars = axs[0].bar(
    cone_angles,
    aep_loss,
    width=0.35
)

for bar, loss in zip(bars, aep_loss):
    axs[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{loss:.2f}%",
        ha="center",
        va="bottom"
    )

axs[0].set_xlabel("Additional Cone Angle [deg]")
axs[0].set_ylabel("AEP Loss [%]")
axs[0].set_title("AEP Loss due to Coning")
axs[0].set_xticks(cone_angles)
axs[0].grid(axis="y", alpha=0.3)
axs[0].set_ylim(0, max(aep_loss) * 1.15)


# ------------------------------------------------------------
# THRUST REDUCTION
# ------------------------------------------------------------

bars = axs[1].bar(
    cone_angles,
    thrust_reduction,
    width=0.35
)

for bar, reduction in zip(bars, thrust_reduction):
    axs[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{reduction:.2f}%",
        ha="center",
        va="bottom"
    )

axs[1].set_xlabel("Additional Cone Angle [deg]")
axs[1].set_ylabel("Thrust Reduction [%]")
axs[1].set_title("Thrust Reduction due to Coning")
axs[1].set_xticks(cone_angles)
axs[1].grid(axis="y", alpha=0.3)
axs[1].set_ylim(0, max(thrust_reduction) * 1.15)


# ------------------------------------------------------------
# FLAPWISE ROOT BENDING MOMENT REDUCTION
# ------------------------------------------------------------

bars = axs[2].bar(
    cone_angles,
    flap_m_reduction,
    width=0.35
)

for bar, reduction in zip(bars, flap_m_reduction):
    axs[2].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{reduction:.2f}%",
        ha="center",
        va="bottom"
    )

axs[2].set_xlabel("Additional Cone Angle [deg]")
axs[2].set_ylabel("Flapwise Root Moment Reduction [%]")
axs[2].set_title("Flapwise Root Moment Reduction due to Coning")
axs[2].set_xticks(cone_angles)
axs[2].grid(axis="y", alpha=0.3)
axs[2].set_ylim(0, max(flap_m_reduction) * 1.15)


plt.tight_layout()
plt.show()


# ============================================================
# FLAPWISE TIP POSITION
# ============================================================

# HAWC2S Tip_y_m is the out-of-plane position relative to the rotor
# centre, including prebend and coning. It is not pure elastic deflection:
# that requires subtracting a matching undeformed tip position. The wind-speed
# sweep uses flexible cases; the legacy single-wind-speed cases are rigid.
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))

for cone, data in results.items():
    axs[0].plot(data["wsp"], np.abs(data["tip_y"]), label=f"{cone:g}°")

axs[0].set_xlabel("Wind Speed [m/s]")
axs[0].set_ylabel("Absolute Out-of-plane Tip Position [m]")
axs[0].set_title("Absolute Flapwise Tip Position")
axs[0].legend(title="Cone angle")
axs[0].grid(True)

tip_y_1wsp = [
    float(np.abs(np.squeeze(results_1wsp[cone]["tip_y"])))
    for cone in cone_angles
]
axs[1].plot(cone_angles, tip_y_1wsp, "o-")
axs[1].set_xlabel("Additional Cone Angle [deg]")
axs[1].set_ylabel("Absolute Out-of-plane Tip Position [m]")
single_wind_speed = float(np.squeeze(results_1wsp[0.0]["wsp"]))
axs[1].set_title(f"Absolute Flapwise Tip Position at {single_wind_speed:g} m/s")
axs[1].set_xticks(cone_angles)
axs[1].grid(True)

fig.suptitle("Tip position includes prebend and coning offsets")
plt.tight_layout()
plt.show()


# ============================================================
# FLAPWISE ROOT BENDING MOMENT
# ============================================================

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))

for cone, data in results.items():
    axs[0].plot(data["wsp"], data["flap_m"] / 1e3, label=f"{cone:g}°")

axs[0].set_xlabel("Wind Speed [m/s]")
axs[0].set_ylabel("Flapwise Root Bending Moment [MN m]")
axs[0].set_title("Flapwise Root Bending Moment")
axs[0].legend(title="Cone angle")
axs[0].grid(True)

flap_m_1wsp = [
    float(np.squeeze(results_1wsp[cone]["flap_m"])) / 1e3
    for cone in cone_angles
]
axs[1].plot(cone_angles, flap_m_1wsp, "o-")
axs[1].set_xlabel("Additional Cone Angle [deg]")
axs[1].set_ylabel("Flapwise Root Bending Moment [MN m]")
axs[1].set_title(f"Flapwise Root Bending Moment at {single_wind_speed:g} m/s")
axs[1].set_xticks(cone_angles)
axs[1].grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# ESTIMATED TOWER CLEARANCE -- FLEXIBLE CONFIGURATIONS
# ============================================================

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
minimum_clearances = []
for cone, data in results.items():
    axs[0].plot(data["wsp"], data["clearance"], label=f"{cone:g}°")
    index = np.argmin(data["clearance"])
    minimum_clearances.append(data["clearance"][index])
    print(
        f"Estimated downward-passage tower clearance, {cone:g}° coning: "
        f"minimum {data['clearance'][index]:.2f} m "
        f"at {data['wsp'][index]:g} m/s"
    )

axs[0].set_xlabel("Wind Speed [m/s]")
axs[0].set_title("Estimated Clearance at Downward Passage")
axs[0].legend(title="Cone angle")
axs[1].plot(cone_angles, minimum_clearances, "o-")
axs[1].set_xlabel("Additional Cone Angle [deg]")
axs[1].set_xticks(cone_angles)
axs[1].set_title("Minimum over Sampled Wind Speeds")
for ax in axs:
    ax.set_ylabel("Estimated Tip-to-tower Clearance [m]")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.grid(True)
fig.suptitle("Geometric estimate: fixed tower, point blade tip")
plt.tight_layout()
plt.show()
