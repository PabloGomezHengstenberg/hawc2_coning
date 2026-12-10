"""Generate fixed-coning HAWC2 cases with the original pitch controller."""

from pathlib import Path
from mypack import MyHTC

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_cone_fix.htc"
TARGET_DIR = ROOT / "htc_hawc2"
CONE_ANGLES = [-2.0, -1.5, -1.0, -0.5, 0.0]  # additional coning [deg]
CUT_IN, CUT_OUT, WIND_INCREMENT = 4.0, 25.0, 1.0  # m/s
STEP_DURATION = 40.0  # seconds between wind-step starts
N_WIND_STEPS = round((CUT_OUT - CUT_IN) / WIND_INCREMENT)


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for cone in CONE_ANGLES:
        htc = MyHTC(MASTER_FILE)
        # Preserve the startup ramp, then hold cut-in wind for 40 seconds
        # before the first increase. Subsequent steps remain 40 seconds apart.
        ramp_end = max(
            (line.values[1] for line in htc.wind.contents.values()
             if line.name_ == "wind_ramp_factor"),
            default=0.0,
        )
        first_step_time = ramp_end + STEP_DURATION
        time_stop = first_step_time + N_WIND_STEPS * STEP_DURATION
        # This master already has fixed coning joints and matching outputs.
        # Set only their orientations; preserve its constraints and controllers.
        htc._set_additional_coning(cone)
        htc.make_hawc2(
            save_dir=TARGET_DIR,
            append=f"_{cone:.1f}_stepwind",
            rigid=False,
            wind_type="step",
            wsp=CUT_IN,
            wsp_end=CUT_OUT,
            wsp_step=WIND_INCREMENT,
            first_step_time=first_step_time,
            time_stop=time_stop,
            time_start=0,
            # Used only to initialize rotor speed, not to replace the controller.
            opt_path=ROOT / "opt" / "dtu_10mw_flex.opt",
        )


if __name__ == "__main__":
    main()
