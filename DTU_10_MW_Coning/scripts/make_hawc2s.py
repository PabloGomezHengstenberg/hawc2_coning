"""Generate stiffness variants and flexible HAWC2S coning cases.

Run HAWC2S from the model root so ./data and ./opt paths resolve correctly.
"""
from pathlib import Path
from mypack import MyHTC
from make_blade_stiff import make_blade_stiff

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "_master_htc" / "DTU_10MW_RWT_cone.htc"
ORIGINAL_BLADE_FILE = ROOT / "data" / "DTU_10MW_RWT_Blade_st.dat"
STRUCTURAL_DIR = ROOT / "data" / "stiffness_variants"
TARGET_DIR = ROOT / "htc_hawc2s"
GENSPEED = (0, 480)  # generator speed limits [rpm]

# Previous sweep implementation retained for reuse.
'''
# Uniform E/G scaling at fixed mass, relative to the original blade.
STIFFNESS_FACTORS = [0.75]
CONE_ANGLES = [2.0]  # additional coning [deg]
# Use CONE_ANGLES = [2.0] for only the 2-degree stiffness sweep.

# Optimized operating curves are specific to the (cone angle, stiffness) case.
OPT_CURVES = {
    (2.0, 0.75): ROOT / "res_hawc2s" / "DTU_10MW_RWT_cone_flex_2.0_stiffness_0.75_opt.opt",
}


def main():
    # Validate all curves before generating any files.
    for factor in STIFFNESS_FACTORS:
        for cone_angle in CONE_ANGLES:
            if (cone_angle, factor) not in OPT_CURVES:
                raise ValueError(f"No optimized curve configured for {(cone_angle, factor)}.")
            if not OPT_CURVES[(cone_angle, factor)].is_file():
                raise FileNotFoundError(OPT_CURVES[(cone_angle, factor)])
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for factor in STIFFNESS_FACTORS:
        factor_tag = str(float(factor))
        structural_file = make_blade_stiff(
            ORIGINAL_BLADE_FILE,
            STRUCTURAL_DIR / f"DTU_10MW_RWT_Blade_st_s{factor_tag}.dat",
            stiffness_factor=factor,
        )
        for cone_angle in CONE_ANGLES:
            htc = MyHTC(MASTER_FILE)  # fresh master for each case
            blade = htc.new_htc_structure.main_body(name="blade1")
            blade.timoschenko_input.filename = (
                "./" + structural_file.relative_to(ROOT).as_posix()
            )
            blade.timoschenko_input.set = [1, 1]
            # blade2/3 inherit blade1 through copy_main_body.
            htc.make_hawc2s(
                TARGET_DIR,
                rigid=False,
                append=f"_flex_{float(cone_angle)}_stiffness_{factor_tag}_optimized",
                opt_path="./" + OPT_CURVES[(cone_angle, factor)].relative_to(ROOT).as_posix(),
                cone_angle=cone_angle,
                compute_steady_states=True,
                save_power=True,
                save_induction=False,
                genspeed=GENSPEED,
            )


if __name__ == "__main__":
    main()
'''

# Flexible coning sweep using the same curve optimized for the 2-degree case.
CONE_ANGLES = [2.0, 0.5, 1.0, 1.5]
STIFFNESS_FACTOR = 1.0
OPT_FILE = ROOT / "res_hawc2s" / "DTU_10MW_RWT_cone_flex_2.0_stiffness_0.75_opt.opt"


def main():
    if not OPT_FILE.is_file():
        raise FileNotFoundError(OPT_FILE)

    structural_file = make_blade_stiff(
        ORIGINAL_BLADE_FILE,
        STRUCTURAL_DIR / f"DTU_10MW_RWT_Blade_st_s{STIFFNESS_FACTOR}.dat",
        stiffness_factor=STIFFNESS_FACTOR,
    )
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for cone_angle in CONE_ANGLES:
        htc = MyHTC(MASTER_FILE)  # fresh master for each configuration
        blade = htc.new_htc_structure.main_body(name="blade1")
        blade.timoschenko_input.filename = "./" + structural_file.relative_to(ROOT).as_posix()
        blade.timoschenko_input.set = [1, 1]
        # blade2/3 inherit the structural data from blade1.
        htc.make_hawc2s(
            TARGET_DIR,
            rigid=False,
            append=f"_flex_{cone_angle:.1f}_stiffness_{STIFFNESS_FACTOR}_optimized",
            opt_path="./" + OPT_FILE.relative_to(ROOT).as_posix(),
            cone_angle=cone_angle,
            compute_steady_states=True,
            save_power=True,
            save_induction=False,
            genspeed=GENSPEED,
        )


if __name__ == "__main__":
    main()
