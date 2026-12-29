"""HEI motion and planning cells with RPent scheduling and a PyRUA episode ledger."""

from functools import partial

import numpy as np
from pyrualean._robot import RobotBase

from .ari.dispatch import CellToolkit
from .ari.schemas import (
    GRASPS,
    INVENTORY,
    MOBILE,
    MOTION,
    NAVIGATION,
    RESTOCK,
    SPATIAL,
    TABLETOP,
    VISION,
    StudentGrasps,
)
from .ari.views import Views
from .perception.client import ObjectClient, SegmentClient
from .perception.spatial import Frame


class StudentControls:
    """Expose the same observation to CellToolkit, its ledger and the VLM."""

    def __init__(self, arm, capture=None, *, navigation=None):
        from .restocking.odometry import Odometry
        from .restocking.order import planogram, work_order

        if arm.decisions is None:
            raise ValueError("Student controls require online motion receipts")
        self.arm = arm
        self.navigation = navigation
        self.sensors = getattr(navigation, "sensors", None)
        self.order = work_order(arm.sku)
        if self.sensors is not None:
            if arm.trajectory_history is not None:
                raise ValueError("Legacy history is offline only")
            self.capture = None
            self.plan = arm.restock_plan
            self.odometry = self.sensors.odometry
        else:
            self.capture = capture if capture is not None else getattr(arm, "capture_frame", None)
            self.plan = planogram(arm.sku, arm.episode["seed"])
            self.odometry = Odometry(arm.ticks)
        arm.decisions.odometry = self.odometry

    def state(self):
        if self.sensors is not None:
            return self.sensors.state()
        reading = self.arm.state()
        # A lift ramp can leave NumPy scalars in the motor targets. Keep the
        # same native numeric values for the JSON request and the cell runtime.
        state = dict(ticks=reading["ticks"], names=reading["names"])
        for key in ("measured", "target"):
            state[key] = [float(v) if isinstance(v, np.floating) else v for v in reading[key]]
        return state

    def move_base(self, dx=0, dy=0, dyaw=0):
        from .restocking.odometry import tracking

        if self.navigation is not None:
            self.navigation.check_released()
        if self.sensors is not None:
            return self.sensors.move_base(dx, dy, dyaw)
        start = self.odometry.read(self.arm.ticks)
        result = self.arm.move_base(dx=dx, dy=dy, dyaw=dyaw)
        end = self.odometry.read(self.arm.ticks)
        return dict(result, tracking=tracking("velocity_integral", [dx, dy, dyaw], start, end))

    def navigate(self, *, x, y, yaw):
        # PyRUA reserves top-level error for tool exceptions. Preserve the measured pose error inside the receipt.
        return dict(receipt=self.navigation.navigate(x=x, y=y, yaw=yaw))

    def _motion_sample(self, *, after=False):
        """Check both ends. A read failure after dispatch must preserve the actual motion receipt."""
        try:
            state = self.state()
        except (OSError, ValueError):
            if after:
                return None
            raise
        return state if state["ticks"] == self.arm.ticks else None

    @staticmethod
    def _missing_feedback(result, requested=None):
        from .restocking.odometry import tracking

        return dict(
            result,
            status="execution_failed",
            reason="motor_feedback_unavailable",
            tracking=tracking("unavailable", requested, None, None),
        )

    def set_lift(self, height_mm):
        from .restocking.odometry import tracking

        sample = self._motion_sample()
        start = sample["measured"][-1] if sample is not None else None
        result = self.arm.set_lift(height_mm=height_mm)
        if result["status"] != "moved":
            return result
        requested = [round(height_mm - start, 7)] if start is not None else None
        state = self._motion_sample(after=True)
        if start is None or state is None:
            return self._missing_feedback(result, requested)
        return dict(result, tracking=tracking("lift_encoder_mm", requested, [start], [state["measured"][-1]]))

    def _joint_motion(self, name, arm, **kwargs):
        from .restocking.odometry import tracking

        # HEI motor order is six joints followed by the gripper, right then left.
        first = 0 if arm == "right" else 7
        grip = name == "set_gripper"
        channels = slice(first + (6 if grip else 0), first + 7)
        sample = self._motion_sample()
        start = sample["measured"][channels] if sample is not None else None
        if self.sensors is not None and name in ("move_pose", "move_delta"):
            result = self.sensors.move_arm(arm, robot=sample, **kwargs)
        else:
            result = getattr(self.arm, name)(arm=arm, **kwargs)
        if result["status"] != "moved":
            return result
        state = self._motion_sample(after=True)
        if start is None or state is None:
            return self._missing_feedback(result)
        target = state["target"][channels]
        requested = [round(t - s, 7) for t, s in zip(target, start, strict=True)]
        source = "gripper_encoder_rad" if grip else "arm_encoder_rad"
        receipt = dict(result, tracking=tracking(source, requested, start, state["measured"][channels]))
        command = kwargs.get("gripper", "hold")
        if self.sensors is not None and command != "hold" and command > 0:
            receipt["close_sample"] = self.sensors.close_sample(arm, state)
        return receipt

    def snapshot(self, camera, *, robot=None):
        if self.sensors is not None:
            frame = self.sensors.capture(camera, robot=robot)
        elif self.capture is not None:
            frame = self.capture(camera)
        else:
            return Frame(self.arm.rgb(camera), self.arm.ticks)
        if frame.tick != self.arm.ticks:
            raise ValueError("Camera tick does not match robot observation")
        return frame

    def propose_grasps(self, *, frame_id=None, **args):
        if frame_id is None:
            if self.sensors is None:
                return self.arm.propose_grasps(**args)
            from .robot.grasps import augment_cad_grasps, propose_grasps
            from .robot.retail_cad import envelope

            # Use the planner's nominal motor model, never the episode's physics settings.
            measured = self.sensors.encoders_at(self.arm.ticks)
            return augment_cad_grasps(
                propose_grasps(**args, catalog=envelope),
                request=args,
                measured=measured,
                world_from_camera=self.sensors.extrinsics(measured),
            )
        from .robot.grasps import observed_grasps

        frame, meta, measured = self.grasp_observation(frame_id)
        return meta | observed_grasps(frame, measured=measured, **args)

    def __getattr__(self, name):
        if name in MOTION and name != "finish":
            return partial(self._joint_motion, name)
        if name not in MOTION and name not in MOBILE and name != "recall":
            raise AttributeError(name)
        return getattr(self.arm, name)


class Bridge(RobotBase):
    NAME = "hei_rebot"
    STATEFUL_TOOLS = frozenset(MOTION | MOBILE | NAVIGATION) | {"tune_segment", "execute_segment"}
    SUMMARY_KEYS = ("status", "reason", "steps", "position_error_m", "orientation_error_rad")

    def __init__(self, arm, *, segment=None, privileged=False, capture=None, navigation=None):
        self.restock = arm if getattr(arm, "restock", False) is True else None
        self.student = (
            StudentControls(arm, capture, navigation=navigation)
            if self.restock is not None and not privileged
            else None
        )
        schemas = (SPATIAL if self.student else VISION) | MOTION
        if callable(getattr(type(arm), "propose_grasps", None)):
            schemas["propose_grasps"] = StudentGrasps if self.student else GRASPS["propose_grasps"]
        if getattr(arm, "tabletop", True) is not False:
            schemas.update(TABLETOP)
        if getattr(arm, "mobile", False) is True:
            schemas.update(MOBILE)
        if self.restock is not None:
            if privileged:
                schemas.update(RESTOCK)
            else:
                schemas["move_base"] = RESTOCK["move_base"]
                schemas["recall"] = RESTOCK["recall"]
                schemas["get_planogram"] = INVENTORY["get_planogram"]
                if navigation is not None:
                    schemas.update(NAVIGATION)
        records = getattr(arm, "records", None)
        if isinstance(records, dict):
            schemas.update(INVENTORY)
        self.tools = tuple(schemas)

        def current_tick():
            return arm.sim.ticks

        self.views = Views(
            arm.rgb,
            records=records,
            restock_plan=self.student.plan if self.student else None,
            live=True,
            segment=segment if segment is not None else (ObjectClient() if self.student else SegmentClient()),
            capture=self.student.snapshot if self.student else None,
            motor_state=self.student.state if self.student else None,
            current_tick=current_tick if self.student else None,
            front_candidates=navigation.candidates if self.student and navigation is not None else None,
            ground=arm.ground if "ground" in schemas else None,
            calibrated=lambda: isinstance(records, dict) and arm.inspection_pose(),
        )
        if self.student:
            self.student.grasp_observation = self.views.grasp_observation
        super().__init__(
            CellToolkit(
                self.student or arm,
                schemas,
                readonly=schemas.keys() - self.STATEFUL_TOOLS,
                steps=current_tick,
                views=self.views,
            )
        )

    @property
    def ledger(self):
        return self._ledger

    def _summary(self, tool, payload):
        if tool == "navigate":
            return {k: payload["receipt"][k] for k in ("receipt_id", "status", "reason", "stopped")}
        return super()._summary(tool, payload)

    def call(self, name: str, args: dict) -> dict | None:
        if name not in self.STATEFUL_TOOLS:
            payload = self._readonly(name, args)
            return payload["trajectory"] if name == "recall" else payload
        if self.restock is None:
            return self._stateful(name, args, dict)
        before = self.restock.ticks
        arrived = False
        try:
            result = self._stateful(name, args, dict)
            if name == "navigate":
                result = result["receipt"]
                arrived = result["status"] == "reached"
            return result
        finally:
            if arrived or self.restock.ticks != before:
                self.views.invalidate()
