"""Make HAWC2S files from a master htc file.

This file should create the following htc files:
 * _hawc2s_1wsp.htc
 * _hawc2s_multitsr.htc
 * _hawc2s_rigid.htc
 * _hawc2s_flex.htc
 * _hawc2s_ctrltune_fX_dY_C[T/P].htc (7 files)
 * ...and more?

We recommend saving the HAWC2S files in a dedicated subfolder. If you
do this, note that you will need to move the htc before running HAWCStab2.

Requires myteampack (which requires lacbox).
"""

from pathlib import Path

from mypack import MyHTC

# file names and paths
DESIGN_NAME = "dtu_10mw_cone"
ROOT = Path(__file__).parents[1]  # root is one level up
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_cone.htc"  # your master htc file
TARGET_DIR = ROOT / "htc_hawc2s"  # where to save the htc files this script will make

GENSPEED = (0, 480)  # minimum and maximum generator speed [rpm]

CONE_ANGLES = [0.0, 0.5, 1.0, 1.5, 2.0]  # additional coning [deg]

# Make a flexible HAWC2S file for each coning angle.
for cone_angle in CONE_ANGLES:
    # Reload the master because make_hawc2s modifies the HTC object.
    htc = MyHTC(MASTER_FILE)
    htc.make_hawc2s(
        TARGET_DIR,
        rigid=False,
        append=f"_flex_{cone_angle:.1f}",
        opt_path="./opt/dtu_10mw_flex.opt",
        cone_angle=cone_angle,
        compute_steady_states=True,
        save_power=True,
        save_induction=False,
        genspeed=GENSPEED,
    )


