"""Create HAWC2 fixed-coning cases with stepped wind and the master controller.

Despite this script's historical name, these files are for HAWC2, not HAWC2S.
Run simulations from the model root so the relative data/DLL paths resolve.
"""

from pathlib import Path
from mypack import MyHTC

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_cone.htc"
TARGET_DIR = ROOT / "htc_hawc2"
CONE_ANGLES = [-2.0, -1.5, -1.0, -0.5, 0.0]  # additional coning [deg]
WIND_START, WIND_END, WIND_STEP = 4.0, 25.0, 1.0  # m/s
STEP_DURATION = 40.0  # seconds between ramp starts; each ramp lasts 1 s
TIME_STOP = (round((WIND_END - WIND_START) / WIND_STEP) + 1) * STEP_DURATION


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for cone in CONE_ANGLES:
        htc = MyHTC(MASTER_FILE)
        htc.make_hawc2(
            save_dir=TARGET_DIR,
            append=f"_fixed_cone_{cone:.1f}_stepwind",
            cone_angle=cone,
            rigid=False,
            wind_type="step",
            wsp=WIND_START,
            wsp_end=WIND_END,
            wsp_step=WIND_STEP,
            first_step_time=STEP_DURATION,
            time_stop=TIME_STOP,
            # Used only for initial rotor speed; the master pitch controller stays.
            opt_path=ROOT / "opt" / "dtu_10mw_flex.opt",
        )


if __name__ == "__main__":
    main()
