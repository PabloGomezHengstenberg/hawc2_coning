"""Shared geometric clearance estimate for HAWC2S plots."""

import numpy as np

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


