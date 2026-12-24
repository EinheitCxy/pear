"""HEI DM4310 position-force approximation. SI units, motor angle at gearbox output."""

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from math import isfinite
from pathlib import Path

import mujoco as mj
import numpy as np

from . import driver

RADIUS = 0.001 * 16 / 2
TRAVEL_RAD = -driver.left_arm_min_rad[-1]
OPEN_M = RADIUS * TRAVEL_RAD


@dataclass(frozen=True)
class Drive:
    # Scenario values, not a readback of a particular motor or firmware.
    imax_a: float = 20.0
    kt_output_nm_a: float = 3.5 / 4.9
    rack_efficiency: float = 1.0
    velocity_raw: int = int(driver.gripper_force_velocity)
    current_raw: int = int(driver.gripper_current)
    position_gain_s: float = 40.0
    speed_gain_nm_s_rad: float = 0.08
    output_inertia_kg_m2: float = 0.0004
    rows: tuple[tuple[float, float, float], ...] | None = None

    def __post_init__(self):
        params = asdict(self)
        del params["rows"]
        if any(type(x) not in (float, int) or not isfinite(x) or x <= 0 for x in params.values()):
            raise ValueError("Expected finite positive drive parameters")
        if (
            self.rack_efficiency > 1
            or type(self.current_raw) is not int
            or type(self.velocity_raw) is not int
            or not (self.current_raw <= 10000 and self.velocity_raw <= 65535)
        ):
            raise ValueError("Invalid rack efficiency or position-force word")
        if self.rows is not None:
            from .calibration import knots

            object.__setattr__(self, "rows", knots(self.rows, self.imax_a, RADIUS))

    @classmethod
    def load(cls, path):
        config = json.loads(Path(path).read_text()) if path else {}
        if config.get("rows") is not None:
            if "imax_a" not in config or {"kt_output_nm_a", "rack_efficiency"} & config.keys():
                raise ValueError("Measured rows require imax_a and replace linear Kt and rack efficiency")
        return cls(**config)

    @cached_property
    def _curve(self):
        return np.asarray(((0, 0, 0), *self.rows)).T

    @property
    def current_limit(self):
        limit = self.imax_a * self.current_raw / 10000
        return min(limit, self.rows[-1][0]) if self.rows else limit

    @property
    def speed_limit(self):
        return self.velocity_raw / 100

    def torque(self, current_a):
        if self.rows:
            amps, torque, _ = self._curve
            return np.sign(current_a) * np.interp(np.abs(current_a), amps, torque)
        return current_a * self.kt_output_nm_a

    def pad_force(self, current_a):
        if self.rows:
            amps, _, pad = self._curve
            return np.sign(current_a) * np.interp(np.abs(current_a), amps, pad)
        return current_a * self.kt_output_nm_a * self.rack_efficiency / (2 * RADIUS)

    def config(self):
        result = asdict(self)
        if self.rows:
            del result["kt_output_nm_a"], result["rack_efficiency"]
        else:
            del result["rows"]
        return result

    def describe(self):
        return dict(
            **self.config(),
            radius_m=RADIUS,
            speed_limit_rad_s=self.speed_limit,
            phase_limit_a=self.current_limit,
            torque_limit_nm=self.torque(self.current_limit),
            symmetric_pad_limit_n=self.pad_force(self.current_limit),
        )

    def command(self, target_rad, angle_rad, speed_rad_s):
        # Closing is positive shaft rotation and negative L rack travel.
        speed = max(-self.speed_limit, min(self.speed_limit, self.position_gain_s * (target_rad - angle_rad)))
        requested = self.speed_gain_nm_s_rad * (speed - speed_rad_s)
        if self.rows:
            amps, torque, _ = self._curve
            current = np.sign(requested) * np.interp(abs(requested), torque, amps)
        else:
            current = requested / self.kt_output_nm_a
        return max(-self.current_limit, min(self.current_limit, current))


DEFAULT_DRIVE = Drive()


def couple(spec, prefixes):
    for prefix in prefixes:
        left, right = [f"{prefix}_end_joint_{k}_finger" for k in "LR"]
        eq = spec.add_equality(
            name=prefix + "_rack",
            type=mj.mjtEq.mjEQ_JOINT,
            objtype=mj.mjtObj.mjOBJ_JOINT,
            name1=left,
            name2=right,
            solref=[0.004, 1],
            solimp=[0.999, 0.9999, 0.001, 0.5, 2],
        )
        eq.data[:5] = [0, -1, 0, 0, 0]


def configure(model, prefix, fingers, drive):
    model.equality(prefix + "_rack")
    if drive.speed_gain_nm_s_rad * model.opt.timestep >= drive.output_inertia_kg_m2:
        raise ValueError("Reduce speed gain or timestep for explicit velocity control")
    for name, sign in zip(fingers, (1, -1), strict=True):
        j = model.joint(name)
        j.range[:] = sorted((0, sign * OPEN_M))
        model.dof_armature[j.dofadr] = drive.output_inertia_kg_m2 / (2 * RADIUS**2)
        # Convert upstream position actuators into signed rack forces, in N.
        act = model.actuator("hei_physics_" + name)
        act.gainprm[0] = 1
        act.biasprm[:] = 0
        limit = drive.pad_force(drive.current_limit)
        act.ctrlrange[:] = act.forcerange[:] = [-limit, limit]


def pad_normals(model, data, pads, obj):
    result = np.zeros(2)
    wrench = np.empty(6)
    for i, c in enumerate(data.contact):
        if c.efc_address < 0 or obj not in model.geom_bodyid[c.geom]:
            continue
        for k, pad in enumerate(pads):
            if pad in c.geom:
                mj.mj_contactForce(model, data, i, wrench)
                result[k] += wrench[0]
    return result


def cad_fingers(spec, directory, prefixes):
    """Use HEI binary STL, in metres. Keep the distal jaw, excluding the sliding carriage."""
    triangle = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    for prefix in prefixes:
        for hand in "LR":
            name = f"{prefix}_end_link_{hand}_finger"
            path = directory / (name + ".STL")
            triangles = np.fromfile(path, dtype=triangle, offset=84)
            vertices = triangles["points"].reshape(-1, 3)
            # STEP jaw starts at the local z=6.1 mm plane. The working face is planar.
            jaw = np.unique(vertices[vertices[:, 2] >= 0.006099], axis=0)
            if not len(jaw) or not np.isclose(jaw[:, 2].max(), 0.070909, atol=1e-5):
                raise ValueError(f"Unexpected HEI finger mesh: {path}")
            mesh = name + "_jaw"
            spec.add_mesh(name=mesh, uservert=jaw.ravel().tolist(), maxhullvert=-1)
            pad = spec.geom(name + "_contact_pad")
            pad.type = mj.mjtGeom.mjGEOM_MESH
            pad.meshname = mesh
            pad.pos[:] = 0
            pad.margin = 0
