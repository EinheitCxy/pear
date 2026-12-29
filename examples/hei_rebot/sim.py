"""HEI MuJoCo physics. Robot skills never read the free-body poses."""

from copy import copy
from pathlib import Path

import hei_robot_mujoco_physics_scene as physics
import mujoco as mj
import numpy as np
from hei_robot_mujoco_zmq_protocol import CAMERA_NAMES, STATE_NAMES
from scipy.spatial.transform import Rotation

from .robot.grasps import propose_grasps
from .robot.gripper import DEFAULT_DRIVE, OPEN_M, RADIUS, TRAVEL_RAD, cad_fingers, configure, couple
from .robot.kinematics import solve_ik

PREFIX = {"right": "a_right", "left": "b_left"}
URDF = Path(physics.__file__).parent / "model/HEI_robot_urdf/urdf/HEI_robot_urdf.urdf"
HIGH = 0.905
DEFAULT_ARM_Q = np.array([0, -0.6, -0.6, 0.6, 0, 0])
BASE = ("base_x", "base_y", "base_yaw")


def robot_spec(urdf, layout):
    """Build the HEI robot before adding retail fixtures or compiling the tabletop."""
    spec = mj.MjSpec.from_file(str(urdf))
    physics._add_robot_cameras(spec)
    physics._add_floor_and_sky(spec)
    physics._add_lights(spec)
    if layout == "tabletop":
        physics._add_floor_markings(spec)
        physics._add_world_axes(spec)
    physics._add_table(spec)
    physics._add_graspable_objects(spec)
    physics._configure_environment_contacts(spec, 1.0)
    meshes = urdf.parents[1] / "meshes"
    cad_fingers(spec, meshes, PREFIX.values())
    if layout == "supermarket":
        from .robot.collision import split_assemblies

        split_assemblies(spec, meshes, PREFIX.values())
    physics._add_robot_position_actuators(spec, 18.0)
    return spec


def configure_solver(spec):
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 80
    spec.option.ls_iterations = 20


def tabletop_model():
    spec = robot_spec(URDF, "tabletop")
    couple(spec, PREFIX.values())
    configure_solver(spec)
    model = spec.compile()
    physics._apply_physics_contact_masks(model)
    for i in range(1, model.nbody):
        if not model.body(i).name.startswith("hei_object_"):
            model.body_gravcomp[i] = 1
    return model


class Station:
    height_mm = -100

    def __init__(
        self, side, variant=0, model=None, *, records=None, drive=DEFAULT_DRIVE, tracking_path=None, _owned_model=False
    ):
        self.drive = drive
        self.current = {}
        self.sim = self
        self.side = side
        self.tabletop = model is None
        if not self.tabletop:
            self.height_mm = 0
            # configure() and mj_setConst() mutate model-wide actuator and inertia arrays.
            if not _owned_model:
                model = copy(model)
        self.model = m = tabletop_model() if self.tabletop else model
        self.records = records
        self.mobile = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "base_yaw") >= 0
        self.base_goal = np.zeros(3)
        self.base_velocity = np.zeros(3)
        self.lift_velocity = 0.0
        self.data = d = mj.MjData(m)
        self.fk = mj.MjData(m)
        self.renderer = None
        self.events = {}
        self.support = []
        self.claim = None
        self.ticks = 0
        self.stable = 0
        self.rest_anchor = None
        self.trace = []
        self.arms = {}
        self.pads = {}
        self.goals = {}
        self.fingers = {}
        self.opening = {}
        self.objects = {
            int(m.jnt_bodyid[j]): m.body(m.jnt_bodyid[j]).name
            for j in range(m.njnt)
            if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE and m.body(m.jnt_bodyid[j]).name.startswith("hei_object_")
        }
        d.joint("lift_joint").qpos[0] = self.height_mm / 1000
        d.actuator("hei_physics_lift_joint").ctrl[0] = self.height_mm / 1000
        self.fk.qpos[:] = d.qpos
        for s, prefix in PREFIX.items():
            self.arms[s] = np.array([m.joint(f"{prefix}_joint{i}").id for i in range(1, 7)])
            self.pads[s] = [m.geom(f"{prefix}_end_link_{finger}_finger_contact_pad").id for finger in "LR"]
            self.fingers[s] = [f"{prefix}_end_joint_{finger}_finger" for finger in "LR"]
            configure(m, prefix, self.fingers[s], drive)
            self.goals[s] = DEFAULT_ARM_Q.copy()
            if self.tabletop:
                self.goals[s] = np.array([0, -2.8, -2.4, 1.2, 0, 0])
                self.goals[s] = self.ik(s, [0.585, 0.36 if s == "left" else -0.36, HIGH])
            self.opening[s] = float(self.tabletop)
            initial_travel = OPEN_M * self.opening[s]
            # At the URDF zero the two HEI jaw faces overlap by 55.064 µm.
            # Start just clear when self-contact is enabled. Leave the motor target at zero.
            left, right = self.pads[s]
            if m.geom_contype[left] & m.geom_conaffinity[right]:
                initial_travel = max(initial_travel, 28e-6)
            for finger, sign in zip(self.fingers[s], [1, -1], strict=True):
                d.joint(finger).qpos[0] = sign * initial_travel
        mj.mj_setConst(m, self.fk)
        self.home_q = {arm: q.copy() for arm, q in self.goals.items()}
        self.tracking = None
        if tracking_path is not None:
            from .robot.tracking import ArmTracking

            self.tracking = ArmTracking(tracking_path, self.goals, m.opt.timestep)
        self.previous_q = {arm: q.copy() for arm, q in self.goals.items()}
        self.arm_velocity = {arm: np.zeros_like(q) for arm, q in self.goals.items()}
        if not self.tabletop:
            self.task = f"Inspect the retail fixture using the {side} arm."
            self._apply_pose()
            return
        sign = 1 if side == "left" else -1
        color = "blue" if sign == 1 else "red"
        self.obj = "hei_object_cube_" + color
        self.geom = m.geom(self.obj + "_geom").id
        self.dest = [0.60, sign * (0.16 if variant % 2 == 0 else 0.28)]
        d.joint(self.obj + "_free").qpos[:2] = [0.60, sign * (0.28 if variant % 2 == 0 else 0.16)]
        self.task = f"Use the {side} arm to put the {color} cube on the yellow target."
        for _ in range(200):
            self._step()
        self.initial = d.body(self.obj).xpos.copy()

    def ik(self, side, xyz, rotation=None):
        if not self.tabletop:
            self.fk.qpos[:] = self.data.qpos
        return solve_ik(self.model, self.fk, self.arms[side], self.pads[side], self.goals[side], xyz, rotation)

    def _apply_pose(self):
        d, m = self.data, self.model
        if self.mobile:
            for i, name in enumerate(BASE):
                d.joint(name).qpos[0] = self.base_goal[i]
                d.joint(name).qvel[0] = self.base_velocity[i]
        for s, ids in self.arms.items():
            # Match HEI's kinematic arm tracking. The finger actuators and free objects remain dynamic.
            position = self.tracking.position[s] if self.tracking else self.goals[s]
            d.qpos[m.jnt_qposadr[ids]] = position
            d.qvel[m.jnt_dofadr[ids]] = self.tracking.velocity[s] if self.tracking else self.arm_velocity[s]
            for j, q in zip(ids, position, strict=True):
                d.actuator("hei_physics_" + m.joint(j).name).ctrl[0] = q
        d.joint("lift_joint").qpos[0] = self.height_mm / 1000
        d.joint("lift_joint").qvel[0] = self.lift_velocity
        d.actuator("hei_physics_lift_joint").ctrl[0] = self.height_mm / 1000
        mj.mj_forward(m, d)

    def _step(self):
        # Moving contacts need joint velocity even with ideal trajectory tracking.
        if not self.tracking:
            for arm, q in self.goals.items():
                self.arm_velocity[arm] = (q - self.previous_q[arm]) / self.model.opt.timestep
                self.previous_q[arm] = q.copy()
        self._apply_pose()
        if self.data.xfrc_applied.any() or self.data.qfrc_applied.any():
            raise RuntimeError("External force injection is disabled")
        for side in PREFIX:
            self._gripper(side)
        self._integrate()
        if self.tracking:
            self.tracking.step(self.goals)
        self._apply_pose()

    def _integrate(self):
        mj.mj_step(self.model, self.data)

    def _measured_opening(self, side):
        a, b = (self.data.joint(name).qpos[0] for name in self.fingers[side])
        return float(np.clip(0.5 * (a - b), 0, OPEN_M))

    def _gripper(self, side):
        left, right = [self.data.joint(name) for name in self.fingers[side]]
        angle = (right.qpos[0] - left.qpos[0]) / (2 * RADIUS)
        speed = (right.qvel[0] - left.qvel[0]) / (2 * RADIUS)
        current = self.drive.command(-TRAVEL_RAD * self.opening[side], angle, speed)
        self.current[side] = current
        force = self.drive.pad_force(current)
        for name, sign in zip(self.fingers[side], (-1, 1), strict=True):
            self.data.actuator("hei_physics_" + name).ctrl[0] = sign * force

    def state(self):
        measured, target = [], []
        for s, ids in self.arms.items():
            measured.extend(self.data.qpos[self.model.jnt_qposadr[ids]].tolist())
            measured.append(-self._measured_opening(s) / RADIUS)
            target.extend(self.goals[s].tolist())
            target.append(-TRAVEL_RAD * self.opening[s])
        speed = [float(self.data.joint(j).qvel[0]) for j in BASE] if self.mobile else [0, 0, 0]
        measured.extend([*speed, float(self.data.joint("lift_joint").qpos[0] * 1000)])
        target.extend([*self.base_velocity.tolist(), self.height_mm])
        result = dict(
            names=list(STATE_NAMES),
            measured=measured,
            target=target,
            ticks=self.ticks,
            arms={
                s: dict(xyz=xyz.tolist(), quaternion_xyzw=rot.as_quat().tolist())
                for s in PREFIX
                for xyz, rot in [self.pose(s)]
            },
        )
        if self.mobile:
            result["base_xyyaw"] = [float(self.data.joint(j).qpos[0]) for j in BASE]
        return result

    def inspection_pose(self):
        return np.linalg.norm(self.base_goal) < 1e-6 and abs(self.height_mm) < 0.01

    def _score(self):
        d = self.data
        body = d.body(self.obj)
        pos = body.xpos
        contacts = set()
        for c in d.contact:
            if self.geom in c.geom and c.efc_address >= 0:
                contacts.update(c.geom)
        pads = set(self.pads[self.side])
        if pads <= contacts and pos[2] > self.initial[2] + 0.035:
            self.events.setdefault("lift", self.ticks)
        if (
            "lift" in self.events
            and np.linalg.norm(pos[:2] - self.dest) < 0.025
            and pads <= contacts
            and pos[2] > self.initial[2] + 0.025
        ):
            self.events.setdefault("transfer", self.ticks)
        self.support = (self.support + [self.model.geom("hei_table_top").id in contacts])[-15:]
        resting = (
            "transfer" in self.events
            and not contacts.intersection(self.pads["left"] + self.pads["right"])
            and self._measured_opening(self.side) > 0.035
            and np.linalg.norm(pos[:2] - self.dest) < 0.025
            and max(abs(body.xmat[6:9])) > 0.98
            and abs(pos[2] - self.initial[2]) < 0.001
        )
        # Instantaneous contact velocity oscillates at the physics timestep.
        # Require the entire placement window to stay within 1 mm and half a degree.
        if not resting:
            self.rest_anchor = None
            self.stable = 0
        else:
            if self.rest_anchor is not None:
                p, q = self.rest_anchor
                if np.linalg.norm(p - pos) > 0.001 or abs(q @ body.xquat) < np.cos(np.deg2rad(0.25)):
                    self.rest_anchor = None
            if self.rest_anchor is None:
                self.rest_anchor = pos.copy(), body.xquat.copy()
                self.stable = 0
            self.stable += 1
        if self.success:
            self.events.setdefault("placed", self.ticks)

    @property
    def success(self):
        return self.stable >= 15 and sum(self.support) >= 10

    def pose(self, arm):
        a, b = [self.data.body(self.model.geom_bodyid[i]) for i in self.pads[arm]]
        rot = Rotation.from_matrix(a.xmat.reshape(3, 3))
        return (a.xpos + b.xpos) / 2 + rot.apply([0, 0, 0.012]), rot

    def propose_grasps(self, **kwargs):
        return propose_grasps(**kwargs, pad_limit_n=self.drive.pad_force(self.drive.current_limit))

    def ground(self, query, camera="front"):
        if not self.tabletop:
            return dict(status="execution_failed", reason="uncalibrated_retail_grounding")
        # Fixed fixture calibration. Match RGB at projected candidate stations.
        frame = self.rgb(camera).astype(float)
        red, green, blue = frame.transpose(2, 0, 1)
        q = query.lower()
        masks = {
            "blue": (blue > 1.7 * red) & (blue > 1.35 * green) & (blue > 55),
            "red": (red > 1.7 * green) & (red > 1.7 * blue) & (red > 55),
            "yellow": (red > 80) & (green > 0.75 * red) & (green < red) & (blue < 0.25 * red),
        }
        keys = [k for k in masks if k in q.split()]
        if len(keys) != 1:
            return dict(status="execution_failed", reason="unknown_query")
        key = keys[0]
        z = 0.781 if key == "yellow" else 0.831
        cam = self.data.camera(camera)
        focal = 240 / np.tan(np.deg2rad(self.model.cam(camera).fovy[0] / 2))
        hits = []
        for y in [-0.28, -0.16, 0.16, 0.28]:
            xcam, ycam, zcam = cam.xmat.reshape(3, 3).T @ (np.array([0.6, y, z]) - cam.xpos)
            u, v = round(319.5 - focal * xcam / zcam), round(239.5 + focal * ycam / zcam)
            patch = masks[key][max(0, v - 9) : v + 10, max(0, u - 9) : u + 10]
            if 0 <= u < 640 and 0 <= v < 480 and patch.mean() > 0.55:
                hits.append(dict(status="completed", xyz=[0.6, y, z], pixel_xy=[u, v], camera=camera))
        if len(hits) != 1:
            return dict(status="execution_failed", reason="ambiguous_or_occluded")
        return hits[0]

    def finish(self, status, summary):
        self.claim = status
        return dict(status="finished", summary=summary)

    def _drive(self, arm, q1, gripper, n):
        if arm != self.side or self.ticks + n > 500:
            return dict(status="execution_failed", reason="wrong_arm_or_budget")
        q0 = self.goals[arm]
        if self.mobile and not self._clear_path(n, self.arms[arm], q1):
            return dict(status="execution_failed", reason="fixture_overlap")
        if gripper not in ("hold", 0):
            self.opening[arm] = float(gripper < 0)
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)
            previous = self.goals[arm]
            goal = q0 + (q1 - q0) * t
            for j in range(1, 11):
                self.goals[arm] = previous + (goal - previous) * (j / 10)
                self._step()
            self.goals[arm] = goal
            self.ticks += 1
            if self.tabletop:
                self._score()
            state = self.state()
            self.trace.append([state["measured"], state["target"]])
        return dict(status="completed", steps=n, xyz=self.pose(arm)[0].tolist())

    def set_gripper(self, arm, gripper, steps=55):
        return self._drive(arm, self.goals[arm], gripper, steps)

    def home(self, arm):
        q = self.home_q[arm]
        ticks = max(42, int(np.ceil(np.max(abs(q - self.goals[arm])) / 0.018)))
        return self._drive(arm, q, "hold", ticks)

    def move_base(self, dx=0.0, dy=0.0, dyaw=0.0):
        delta = np.array([dx, dy, dyaw])
        distance = np.linalg.norm(delta[:2])
        if not self.mobile or not np.all(np.isfinite(delta)) or distance > 0.5 or abs(dyaw) > np.pi / 2:
            return dict(status="execution_failed", reason="invalid_base_motion")
        return self._carriage(delta, 0.0, max(distance / 0.30, abs(dyaw) / (np.pi / 6)))

    def set_lift(self, height_mm):
        lo, hi = self.model.joint("lift_joint").range * 1000
        if not self.mobile or not lo <= height_mm <= hi:
            return dict(status="execution_failed", reason="invalid_lift_height")
        delta = height_mm - self.height_mm
        return self._carriage(np.zeros(3), delta, abs(delta) / 180)

    def _clear_path(self, ticks, joints, goal):
        """Check HEI meshes against the fixed rack and carton at control boundaries.

        Use the FK scratch data so a blocked move never changes the episode or reads product poses.
        """
        m, d = self.model, self.fk
        fixture = m.body("retail_fixture").id
        robot = np.flatnonzero((m.geom_bodyid > 0) & (m.geom_bodyid < fixture))
        rack = np.flatnonzero((m.geom_bodyid == fixture) & (m.geom_contype != 0))
        rack_half = np.einsum("ijk,ik->ij", abs(self.data.geom_xmat[rack].reshape(-1, 3, 3)), m.geom_size[rack])
        aabb = m.geom_aabb[robot]
        d.qpos[:] = self.data.qpos
        ids = m.jnt_qposadr[joints]
        start = d.qpos[ids].copy()
        for t in np.linspace(0, 1, ticks + 1):
            d.qpos[ids] = start + (goal - start) * (t * t * (3 - 2 * t))
            mj.mj_fwdPosition(m, d)
            axes = d.geom_xmat[robot].reshape(-1, 3, 3)
            center = d.geom_xpos[robot] + np.einsum("ijk,ik->ij", axes, aabb[:, :3])
            half = np.einsum("ijk,ik->ij", abs(axes), aabb[:, 3:])
            gap = abs(center[:, None, :] - d.geom_xpos[rack]) - half[:, None, :] - rack_half
            for i, j in np.argwhere(gap.max(axis=2) <= 0):
                if mj.mj_geomDistance(m, d, int(robot[i]), int(rack[j]), 0.05, None) <= 0:
                    return False
        return True

    def _carriage(self, translation, lift_mm, seconds):
        dt = self.model.opt.timestep
        n = max(1, int(np.ceil(1.5 * seconds / (10 * dt))))
        if self.ticks + n > 500:
            return dict(status="execution_failed", reason="wrong_arm_or_budget")
        base = self.base_goal.copy()
        height = self.height_mm
        joints = [self.model.joint(name).id for name in (*BASE, "lift_joint")]
        if not self._clear_path(n, joints, np.r_[base + translation, (height + lift_mm) / 1000]):
            return dict(status="execution_failed", reason="fixture_overlap")
        try:
            for i in range(1, n * 10 + 1):
                t = i / (n * 10)
                ramp = t * t * (3 - 2 * t)
                speed = 6 * t * (1 - t) / (n * 10 * dt)
                self.base_goal = base + translation * ramp
                self.base_velocity = translation * speed
                self.height_mm = float(height + lift_mm * ramp)
                self.lift_velocity = lift_mm * speed / 1000
                self._step()
                if i % 10 == 0:
                    self.ticks += 1
                    state = self.state()
                    self.trace.append([state["measured"], state["target"]])
        finally:
            self.base_velocity[:] = 0
            self.lift_velocity = 0.0
            self._apply_pose()
        return dict(status="completed", steps=n, base_xyyaw=self.state()["base_xyyaw"], height_mm=self.height_mm)

    def move_pose(self, arm, xyz=None, target=None, quaternion_xyzw=None, gripper="hold"):
        if target is not None:
            point = self.ground(target["query"], target["camera"])
            if point["status"] != "completed":
                return point
            xyz = np.add(point["xyz"], target["offset_xyz"])
        if xyz is None and quaternion_xyzw is None:
            raise ValueError("Missing pose")
        start, rot = self.pose(arm)
        xyz = np.asarray(xyz if xyz is not None else start)
        lo, hi = (0.818, 0.98) if self.tabletop else (0.05, 1.8)
        if not getattr(self, "restock", False) and (not lo <= xyz[2] <= hi or np.linalg.norm(xyz - start) > 0.30):
            return dict(status="execution_failed", reason="outside_workspace")
        if quaternion_xyzw is not None:
            if abs(np.linalg.norm(quaternion_xyzw) - 1) > 0.01:
                raise ValueError("Expected unit quaternion")
            rot = Rotation.from_quat(quaternion_xyzw)
        q = self.ik(arm, xyz, rot)
        n = max(42, int(np.ceil(np.max(np.abs(q - self.goals[arm])) / 0.018)))
        if not getattr(self, "restock", False) and n > 90:
            return dict(status="execution_failed", reason="joint_travel")
        return self._drive(arm, q, gripper, n)

    def move_delta(self, arm, dxyz=None, rotation_vector_world=None, gripper="hold"):
        if dxyz is None and rotation_vector_world is None:
            raise ValueError("Missing delta")
        xyz, rot = self.pose(arm)
        if rotation_vector_world is not None:
            rot = Rotation.from_rotvec(rotation_vector_world) * rot
        return self.move_pose(arm, xyz + (dxyz or [0, 0, 0]), quaternion_xyzw=rot.as_quat(), gripper=gripper)

    def _update_store_camera(self, camera):
        """Cull offscreen PET visual meshes before drawing the dense aisle."""
        model, data = self.model, self.data
        cam = model.camera(camera).id
        ids = np.flatnonzero((model.geom_group == 2) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
        local = (data.geom_xpos[ids] - data.cam_xpos[cam]) @ data.cam_xmat[cam].reshape(3, 3)
        slopes = np.tan(np.deg2rad(model.cam_fovy[cam]) / 2) * np.array([4 / 3, 1])
        # Pad each plane by the mesh bounding sphere. A centre outside the
        # image alone does not imply the whole package is outside the view.
        limit = model.geom_rbound[ids, None] * np.sqrt(1 + slopes**2)
        culled = ids[(abs(local[:, :2]) + local[:, 2:] * slopes > limit).any(axis=1)]
        option = mj.MjvOption()
        option.geomgroup[5] = 0
        try:
            model.geom_group[culled] = 5
            self.renderer.update_scene(data, camera=camera, scene_option=option)
        finally:
            model.geom_group[culled] = 2

    def prepare_camera(self, camera):
        if camera not in CAMERA_NAMES:
            raise ValueError(camera)
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=480, width=640, max_geom=max(10000, self.model.ngeom + 100))
        if getattr(self, "restock", False):
            self._update_store_camera(camera)
        else:
            self.renderer.update_scene(self.data, camera=camera)

    def rgb(self, camera):
        self.prepare_camera(camera)
        if not self.tabletop:
            return self.renderer.render()
        scene = self.renderer.scene
        mj.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mj.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.045, 0.001, 0.0]),
            np.array([*self.dest, 0.781]),
            np.eye(3).ravel(),
            np.array([1.0, 0.85, 0.0, 1.0], np.float32),
        )
        scene.ngeom += 1
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
