# pylint:disable=line-too-long
"""Main classes and functions."""

from pathlib import Path

import numpy as np
from lacbox.htc import HTCFile
from lacbox.io import load_oper


class MyHTC(HTCFile):
    """Your team's class to auto-generate htc files.

    Instantiate a MyHTC object by passing in path to an htc file. E.g.:
        >> htc = MyHTC('./test.htc')
    """

    def _add_ctrltune_block(
        self,
        partial_load=(0.05, 0.7),  # pylint:disable=unused-argument
        full_load=(0.06, 0.7),
        gain_scheduling=2,
        constant_power=1,
        regions=(5, 10, 12, 31),
        **kwargs,
    ):
        """Add a controller-tuning block to HAWC2S file. See HAWCStab2
        manual for explanation of input parameters.
        """

        ctrltune = self.hawcstab2.add_section(
            "controller_tuning",
            pre_comments="\n; Need this block to call compute_controller_input",
        )
        ctrltune.add_line(
            name="partial_load", values=partial_load, comments="fn [hz], zeta [-]"
        )
        ctrltune.add_line(
            name="full_load", values=full_load, comments="fn [hz], zeta [-]"
        )
        ctrltune.add_line(
            name="gain_scheduling",
            values=[gain_scheduling],
            comments="1 linear, 2 quadratic",
        )
        ctrltune.add_line(
            name="constant_power",
            values=[constant_power],
            comments="0 constant torque, 1 constant power at full load",
        )
        ctrltune.add_line(
            name="regions",
            values=regions,
            comments="Index of opt point (starting from 1) where new ctrl region starts",
        )

    def _add_hawc2s_commands(
        self, rigid, tipcorr=True, induction=True, num_modes=12, **kwargs
    ):
        """Add commands for HAWC2S to end of hawcstab2 block.

        Comment/uncomment a HAWC2S command by passing the command as a
        keyword argument equal to True. E.g.:
            >> htc._add_hawc2s_commands(rigid=True, compute_steady_states=True, save_power=True)
        """
        defl_key = ["", "no"][rigid]  # blade deformation or no?
        tipcorr_key = ["no", ""][tipcorr]  # tip correction or no?
        ind_key = ["no", ""][induction]  # induction or no?
        # add the pre-amble and output folder
        self.hawcstab2.add_line(
            name="", values=[""], comments="\n; HAWC2S commands (uncomment as needed)"
        )
        self.hawcstab2.add_line(
            name="output_folder",
            values=["res_hawc2s"],
            comments="define the folder where generated files should be saved",
        )
        # commands, options, and comments for hawc2s commands
        hawc2s_commands = {
            "compute_optimal_pitch_angle": [
                ["use_operational_data"],
                "re-calculate and save opt file (pitch/rotor speed curve)",
            ],
            "compute_steady_states": [
                [
                    f"{defl_key}bladedeform",
                    f"{tipcorr_key}tipcorrect",
                    f"{ind_key}induction",
                    "nogradients",
                ],
                "compute steady states -- needed for aeroelastic calculations",
            ],
            "save_power": [[""], "save steady-state values to .pwr"],
            "save_induction": [
                [""],
                "save steady-state spanwise values to .ind files, 3 for each wind speed",
            ],
            "compute_stability_analysis": [
                [f"windturbine {num_modes}"],
                "compute/save aeroelastic campbell diagram (.cmb), XX modes",
            ],
            "save_modal_amplitude": [
                [""],
                "save modal amplitudes and phrases to .amb file",
            ],
            "compute_controller_input": [
                [""],
                "calculate/save controller parameters (reqs. steady_states)",
            ],
        }
        # iterate over possible hawc2s commands
        for command, (values_, comments_) in hawc2s_commands.items():
            # if the command was passed in as a keyword argument, use the value passed in
            if command in kwargs:
                uncomment_command = kwargs[command]
            # if not given as keyword argument, default is for command to be commented
            else:
                uncomment_command = False
            name_ = [";", ""][uncomment_command] + command
            self.hawcstab2.add_line(name=name_, values=values_, comments=comments_)

    def _check_hawcstab2(self):
        """Verify HAWCStab2 block exists."""
        try:  # try to access the block
            self.hawcstab2
        except KeyError as exc:  # if we get a KeyError, block missing
            print("HAWCStab2 block not present in base file! Halting.")
            raise exc

    def _del_not_h2s_blocks(self):
        """Delete blocks in the htc file that HAWC2S doesn't use."""
        del self.simulation
        del self.dll
        del self.output
        del self.wind  # remove entire wind block for simplicity
        del self.aerodrag  # hawcstab2 dies with aerodrag can't handle this either

    def _del_wind_ramp_abs(self):
        """Remove all wind_ramp_abs calls (used in step-winds) in wind block."""
        for k in self.wind.keys():
            if "wind_ramp_abs" in k:
                del self.wind.contents[k]

    def _set_initial_rotor_speed(
        self, omega0, bodyname="shaft", rotvec=(0.0, 0.0, -1.0)
    ):
        """Set the initial rotor speed on the shaft [rad/s]"""
        body = self.new_htc_structure.orientation.get_section(bodyname, field="body2")
        body.mbdy2_ini_rotvec_d1 = rotvec + (omega0,)

    def _update_name_and_save(
        self, htcdir, append, name=None, subfolder="", resdir="res"
    ):  # TODO Make append a kwarg next year. Also make it a public method
        """Update filename and save the file."""
        save_dir = Path(htcdir) / subfolder  # sanitize inputs and add subfolder
        # get new name (excl extension) from HTCFile attribute "filename"
        if name is None:
            name = Path(self.filename).name.replace(".htc", append)
        # set filename using HTCFile method
        self.set_name(name, subfolder=subfolder, resdir=resdir)
        # save the file
        self.save((save_dir / (name + ".htc")).as_posix())
        return name + ".htc"

    def get_main_body_c2_def_axis(self, mbdy_name="blade1"):
        """Get c2-def axis for a main body unpacked as arrays

        Parameters
        ----------
        mbdy_name : str, optional
            Name of the main body to extract C2-def axis for, by default "blade1"

        Returns
        -------
        tuple
            0. x-axis values
            1. y-axis values
            2. z-axis values
            3. twist values
        """
        # Getting original axis and curve length
        blade1_mbdy = self.new_htc_structure.main_body(
            name=mbdy_name
        )  # Extracting main_body `blade1`
        nsec = blade1_mbdy.c2_def.nsec.values[0]  # Get the number of nsec
        # Initialize axis and twist arrays
        x = np.zeros(nsec)  # [m]
        y = np.zeros(nsec)  # [m]
        z = np.zeros(nsec)  # [m]
        twist = np.zeros(nsec)  # [deg]
        # Extract C2-def axis
        sec_name = "sec"
        for isec in range(nsec):
            x[isec], y[isec], z[isec], twist[isec] = blade1_mbdy.c2_def[
                sec_name
            ].values[1:]
            sec_name = f"sec__{isec + 2}"
        return x, y, z, twist

    def _set_additional_coning(self, cone_angle):
            """Set additional blade coning at the dummy bearings [deg]."""
            if not isinstance(cone_angle, (int, float, np.number)):
                raise TypeError("cone_angle must be a number in degrees.")
    
            if not np.isfinite(cone_angle):
                raise ValueError("cone_angle must be finite.")
    
            orientation = self.new_htc_structure.orientation
    
            for body_name in ("bearing1", "bearing2", "bearing3"):
                bearing = orientation.get_section(
                    body_name,
                    field="body2",
                )
    
                angles = list(bearing.body2_eulerang.values)
                angles[0] = float(cone_angle)
                bearing.body2_eulerang = angles

    def make_hawc2s(
        self,
        save_dir,
        rigid,
        append,
        opt_path,
        genspeed=None,
        cone_angle=None,
        **kwargs,
    ):
        """Create a HAWC2S file.

        cone_angle : float or None
            Additional coning at the dummy bearings [deg].
            None preserves the master bearing orientations.
        """
        self._check_hawcstab2()

        # Additional coning; existing hub coning remains unchanged.
        if cone_angle is not None:
            self._set_additional_coning(cone_angle)

        self._del_not_h2s_blocks()

        # HAWC2S only supports z-axis bearings. Fixed coning is already
        # prescribed by the body orientations; lock its x-axis joints here.
        # Keep the master and the HAWC2 controller-driven bearings unchanged.
        constraints = self.new_htc_structure.constraint
        for key, joint in list(constraints.contents.items()):
            if joint.name_ == "bearing2" and "name" in joint:
                if joint["name"].values[0] in ("cone1", "cone2", "cone3"):
                    body1 = list(joint.body1.values)
                    body2 = list(joint.body2.values)
                    del constraints.contents[key]
                    fixed = constraints.add_section("fix1", allow_duplicate=True)
                    fixed.add_line("body1", body1)
                    fixed.add_line("body2", body2)

        defl_flag = [1, 0][rigid]
        self.hawcstab2.operational_data.include_torsiondeform = defl_flag

        self.hawcstab2.operational_data_filename = opt_path

        if genspeed is not None:
            self.hawcstab2.operational_data.genspeed = genspeed

        self._add_hawc2s_commands(rigid=rigid, **kwargs)

        name = self._update_name_and_save(save_dir, append)
        print(f'File "{name}" saved.')
        
    def make_steady(
        self,
        save_dir,
        wsp,
        append,
        resdir="res_steady/",
        opt_path=None,
        tilt=None,
        subfolder="",
        rigid=False,
        withdrag=True,
        time_start=200,
        time_stop=400,
    ):
        """Make a steady-wind htc file."""
        # delete hawcstab2 block for a cleaner file
        del self.hawcstab2
        # delete any steps
        self._del_wind_ramp_abs()
        # set initial rotor speed if opt file given
        if opt_path is not None:
            # print('ADD YOUR CODE HERE!')  # TODO: NOT TO BE DISTRIBUTED
            omega0 = get_initial_rotor_speed(wsp, opt_path)
            self._set_initial_rotor_speed(omega0)
        # set the start and stop time
        self.set_time(start=time_start, stop=time_stop)  # simulation times
        # update tilt if a number is passed in
        if type(tilt) in [int, float]:
            shaft_ori = self.new_htc_structure.orientation.relative__2
            shaft_ori.mbdy2_eulerang__2 = [tilt, 0, 0]
        elif tilt is not None:
            raise ValueError('Keyword argument "tilt" must be None, int or float!')
        # rigid tower/blades if requested
        if rigid:
            self.new_htc_structure.main_body.timoschenko_input.set = [1, 2]
            self.new_htc_structure.main_body__7.timoschenko_input.set = [1, 2]
        # delete aerodynamic drag if requested
        if not withdrag:
            del self.aerodrag
        # wind-speed  values
        self.wind.tint = 0  # no TI
        self.wind.turb_format = 0  # no turbulence
        self.wind.tower_shadow_method = 0  # no tower shadow
        self.wind.wsp = wsp  # mean wind speed
        self.wind.shear_format = [1, wsp]  # constant wsp profile with height
        # update the filename and save
        name = self._update_name_and_save(
            save_dir, append, subfolder=subfolder, resdir=resdir
        )
        print(f"Steady-wind file saved: {name}")

    def set_main_body_c2_def_axis(self, x, y, z, twist, mbdy_name="blade1"):
        """Set the C2-def axis for a main-body from a set of arrays.

        Parameters
        ----------
        x : np.ndarray
            x-axis values
        y : np.ndarray
            y-axis values
        z : np.ndarray
            z-axis values
        twist : np.ndarray
            twist values
        mbdy_name : str, optional
            Name of the main body to extract C2-def axis for, by default "blade1"
        """
        # Data validation
        assert (abs(x[0]) < 1e-8) & (abs(y[0]) < 1e-4) & (abs(z[0]) < 1e-8), (
            f"First value of the axis should be x,y,z=0,0,0 (given: {x[0]=:1.3e}, {y[0]=:1.3e}, {z[0]=:1.3e})"
        )
        assert twist[0] < 0, (
            f"The first twist value should be negative in HAWC2 (given: {twist[0]=:2.3f})"
        )
        assert len(x) == len(y) & len(x) == len(z) & len(x) == len(twist), (
            f"All input arrays need to be of equal length (given: {len(x)=}, {len(y)=}, {len(z)=}, {len(twist)=})"
        )
        blade1_mbdy = self.new_htc_structure.main_body(
            name=mbdy_name
        )  # Extracting main_body `blade1`
        # Delete C2-def section
        blade1_mbdy.c2_def.delete()
        # Added new C2-def section
        blade1_mbdy.add_section(section_name="c2_def")
        nsec = len(z)
        blade1_mbdy.c2_def.nsec = nsec
        sec_name = "sec"
        for isec in range(nsec):
            blade1_mbdy.c2_def[sec_name] = [
                isec + 1,
                x[isec],
                y[isec],
                z[isec],
                twist[isec],
            ]
            sec_name = f"sec__{isec + 2}"

    
    
    def _set_wind(
        self,
        wsp,
        wind_type="constant",
        wsp_end=None,
        wsp_step=None,
        time_stop=1000,
        shear_exponent=0.2,
        first_step_time=100.0,
    ):
        """Configure constant or automatically stepped wind without turbulence.

        Parameters
        ----------
        wsp : float
            Initial wind speed [m/s].
        wind_type : str
            "constant" or "step".
        wsp_end : float, optional
            Final wind speed [m/s] for stepped wind.
        wsp_step : float, optional
            Wind-speed increment [m/s].
        time_stop : float
            Total simulation time [s].
        shear_exponent : float
            Power-law wind shear exponent.
        """

        if wind_type not in ("constant", "step"):
            raise ValueError(
                "wind_type must be 'constant' or 'step'."
            )

        # Remove existing wind steps
        self._del_wind_ramp_abs()

        # Basic wind configuration
        self.wind.wsp = wsp
        self.wind.tint = 0.0
        self.wind.turb_format = 0
        self.wind.shear_format = [1, shear_exponent]

        # Constant wind
        if wind_type == "constant":
            return

        # Validate stepped wind parameters
        if wsp_end is None or wsp_step is None:
            raise ValueError(
                "wsp_end and wsp_step are required for stepped wind."
            )

        if wsp_step == 0:
            raise ValueError("wsp_step cannot be zero.")

        n_steps = (wsp_end - wsp) / wsp_step

        if n_steps <= 0 or not np.isclose(n_steps, round(n_steps)):
            raise ValueError(
                "Wind range must be divisible by wsp_step, "
                "with the correct step direction."
            )

        n_steps = int(round(n_steps))

        # Wind-step timing
        ramp_duration = 1.0

        if time_stop <= first_step_time + ramp_duration:
            raise ValueError(
                "Simulation time must exceed the first wind-step time plus 1 s."
            )

        # Distribute wind steps evenly after 100 s
        step_interval = (time_stop - first_step_time) / n_steps

        if step_interval <= ramp_duration:
            raise ValueError(
                "Simulation time is too short for the wind steps."
            )

        # Generate wind steps
        for i in range(n_steps):

            t_start = first_step_time + i * step_interval
            t_end = t_start + ramp_duration

            self.wind.add_line(
                name="wind_ramp_abs",
                values=[
                    round(t_start, 3),
                    round(t_end, 3),
                    0.0,
                    float(wsp_step),
                ],
            )
        
    def _set_coning_controller(self, coning_dll, coning_target=10.0):
        """
        Configure the coning DLL in the HTC file.

        Parameters
        ----------
        coning_dll : str or Path
            Path to the compiled coning controller DLL.
        coning_target : float
            Target coning angle [deg].
        """

        if not np.isfinite(coning_target):
            raise ValueError("coning_target must be finite.")

        # Find the existing coning controller
        controller = self.dll.get_section(
            "coning_controller",
            field="name"
        )

        # Set DLL file
        controller.filename = Path(coning_dll).as_posix()

        # Set initialization parameter
        controller.init.constant = [1, float(coning_target)]


        
    def make_hawc2(
        self,
        save_dir,
        wsp,
        append,
        wind_type="constant",
        wsp_end=None,
        wsp_step=None,
        cone_angle=None,
        coning_dll=None,
        coning_target=10.0,
        opt_path=None,
        tilt=None,
        rigid=False,
        withdrag=True,
        shear_exponent=0.2,
        time_start=0,
        time_stop=1000,
        resdir="res",
        subfolder="",
        first_step_time=100.0,
    ):
        """Create a HAWC2 file with constant or stepped wind."""

        # Remove HAWC2S-specific block
        if "hawcstab2" in self:
            del self.hawcstab2

        # Coning configuration
        if coning_dll is not None:

            if cone_angle is not None:
                raise ValueError(
                    "Use either cone_angle or coning_dll, not both."
                )

            self._set_coning_controller(
                coning_dll=coning_dll,
                coning_target=coning_target
            )

        elif cone_angle is not None:
            self._set_additional_coning(cone_angle)
            # Fixed geometry: remove only the coning actuator, retaining the
            # original turbine controller and pitch servos.
            for key, section in list(self.dll.contents.items()):
                if "name" in section and section["name"].values == ["coning_controller"]:
                    del self.dll.contents[key]
            constraints = self.new_htc_structure.constraint
            for key, joint in list(constraints.contents.items()):
                if joint.name_ == "bearing2" and "name" in joint:
                    if joint["name"].values[0] in ("cone1", "cone2", "cone3"):
                        body1, body2 = list(joint.body1.values), list(joint.body2.values)
                        del constraints.contents[key]
                        fixed = constraints.add_section("fix1", allow_duplicate=True)
                        fixed.add_line("body1", body1)
                        fixed.add_line("body2", body2)
            # Bearing-angle output channels are invalid after fixing the joints.
            for key, line in list(self.output.contents.items()):
                if line.name_ == "constraint" and any(
                    name in line.values for name in ("cone1", "cone2", "cone3")
                ):
                    del self.output.contents[key]

        # Simulation times
        self.set_time(start=time_start, stop=time_stop)

        # Initial rotor speed
        if opt_path is not None:
            
            omega0 = get_initial_rotor_speed(wsp, opt_path)
            self._set_initial_rotor_speed(omega0)

        # Shaft tilt
        if tilt is not None:
            shaft_ori = self.new_htc_structure.orientation.relative__2
            shaft_ori.mbdy2_eulerang__2 = [tilt, 0, 0]

        # Rigid structure
        if rigid:
            self.new_htc_structure.main_body.timoschenko_input.set = [1, 2]
            self.new_htc_structure.main_body__7.timoschenko_input.set = [1, 2]

        # Aerodynamic drag
        if not withdrag:
            del self.aerodrag

        # Wind configuration
        self._set_wind(
            wsp=wsp,
            wind_type=wind_type,
            wsp_end=wsp_end,
            wsp_step=wsp_step,
            time_stop=time_stop,
            shear_exponent=shear_exponent,
            first_step_time=first_step_time,
        )

        # Output configuration
        self.output.data_format = "hawc_binary"
        
        # Save file
        name = self._update_name_and_save(
            save_dir,
            append,
            subfolder=subfolder,
            resdir=resdir,
        )

        print(f"HAWC2 file saved: {name}")


def get_initial_rotor_speed(wsp, opt_path):
    """Given a wind speed and path to opt file, find initial rotor speed.

    Args:
        wsp (int, float): Wind speed [m/s].
        opt_path (str, pathlib.Path): Path to opt file.

    Returns:
        int, float: Initial rotor speed interpolated from opt file [rad/s].
    """
    opt_dict = load_oper(opt_path)
    opt_wsps = opt_dict["ws_ms"]
    opt_rpm = opt_dict["rotor_speed_rpm"]
    omega_rpm = np.interp(wsp, opt_wsps, opt_rpm)
    omega0 = omega_rpm * np.pi / 30  # rpm to rad/s
    return omega0

