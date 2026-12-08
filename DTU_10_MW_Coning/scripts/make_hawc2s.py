"""Generate flexible, fixed-pitch HAWC2S cases for the additional-cone sweep."""

from pathlib import Path

from mypack import MyHTC

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_cone_nopitch.htc"
TARGET_DIR = ROOT / "htc_hawc2s"
OPERATING_POINTS = "./opt/dtu_10mw_fixed_pitch_11.5.opt"
ADDITIONAL_CONE_DEG = (12.2, 12.3)


def make_cone_sweep():
    """Generate one geometry per cone angle, each using all prescribed wind speeds."""
    for angle in ADDITIONAL_CONE_DEG:
        htc = MyHTC(MASTER_FILE)
        # HAWC2S accepts only axial bearings. The sweep prescribes the
        # transverse joint angle through the intermediate body orientation.
        constraints = htc.new_htc_structure.constraint
        for blade in range(1, 4):
            joint = constraints.get_section(f"cone{blade}", field="name")
            joint.name_ = "fix1"
            del joint.name
            del joint.bearing_vector
        htc.make_hawc2s(
            TARGET_DIR,
            rigid=False,
            append=f"_sweep_{angle}",
            opt_path=OPERATING_POINTS,
            cone_angle=angle,
            compute_steady_states=True,
            save_power=True,
        )


if __name__ == "__main__":
    make_cone_sweep()
