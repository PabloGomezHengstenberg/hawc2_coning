"""Generate no-pitch HAWC2 cases at 11.5 m/s with the power-triggered S-curve controller."""

from pathlib import Path

from mypack import MyHTC

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_cone_nopitch.htc"
OPERATING_POINTS = ROOT / "opt" / "dtu_10mw_fixed_pitch_11.5.opt"
TARGET_DIR = ROOT / "htc_hawc2"
CONING_DLL = "./coning_controller/coning_controller_scurve_power_64.dll"
TARGET_CONE_DEG = (12.25, 12.3)
TIME_STOP = 1000


def make_no_pitch_sweep():
    """Sweep controller targets; normal pitch is already fixed in the master."""
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for angle in TARGET_CONE_DEG:
        htc = MyHTC(MASTER_FILE)
        htc.make_hawc2(
            save_dir=TARGET_DIR,
            wsp=11.5,
            wind_type="constant",
            shear_exponent=0.2,
            time_stop=TIME_STOP,
            append=f"_wsp11.5_power_scurve_{angle}",
            opt_path=OPERATING_POINTS,
            coning_dll=CONING_DLL,
            coning_target=angle,
            rigid=False,
            # The master has fixed pitch joints and no pitch servo.
            # Avoid applying the helper that expects active pitch-demand inputs.
            pitch_control=True,
        )


if __name__ == "__main__":
    make_no_pitch_sweep()
