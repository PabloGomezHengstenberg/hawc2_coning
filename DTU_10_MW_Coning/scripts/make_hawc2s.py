"""Create flexible HAWC2S coning cases using the original blade."""

import numpy as np
from pathlib import Path
from mypack import MyHTC

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_cone.htc"
TARGET_DIR = ROOT / "htc_hawc2s"
OPT_PATH = "./opt/dtu_10mw_flex.opt"

# Additional coning angles [deg]. The master retains its original precone.
CONE_ANGLES = np.arange(-2.5, -2.49 , 0.5)


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for cone in CONE_ANGLES:
        htc = MyHTC(MASTER_FILE)  # Original blade; fresh model for each case.
        htc.make_hawc2s(
            TARGET_DIR,
            rigid=False,
            append=f"_flex_{cone:.1f}",
            opt_path=OPT_PATH,
            cone_angle=cone,
            compute_steady_states=True,
            save_power=True,
            genspeed=(0, 480),
        )


if __name__ == "__main__":
    main()
