
from pathlib import Path
from mypack import MyHTC

ROOT = Path(__file__).parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_nopitch.htc"
MASTER_RWT = ROOT / "_master_htc" / "DTU_10MW_RWT.htc"
TARGET_DIR = ROOT / "htc_hawc2"

# Simulation configuration
PITCH_CONTROL = True
FIXED_PITCH_ANGLE = 0.0  # deg

"""
htc = MyHTC(MASTER_FILE)



htc.make_hawc2(
    save_dir=TARGET_DIR,
    wsp=11.5,
    #wsp_end=11.5,
    #wsp_step=0.25,
    time_stop=1000,
    wind_type="steady",
    append="_scurve",
    opt_path="./opt/dtu_10mw_1wsp.opt",
    coning_dll="./coning_controller/coning_controller_scurve_64.dll",
    coning_target=2.0,
    rigid=False,
    pitch_control=PITCH_CONTROL,
    fixed_pitch_angle=FIXED_PITCH_ANGLE,
)
"""

htc = MyHTC(MASTER_RWT)

htc.make_hawc2(
    save_dir=TARGET_DIR,
    wsp=11.5,
    wsp_end=12.0,
    wsp_step=0.25,
    time_stop=1000,
    wind_type="constant",
    append="_11.5",
    opt_path="./opt/dtu_10mw_1wsp.opt",
    rigid=False,
)

