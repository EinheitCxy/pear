"""HEI motion and planning cells with RPent scheduling and a PyRUA episode ledger."""

from functools import partial

import numpy as np
from pyrualean._robot import RobotBase

from .ari.dispatch import CellToolkit
from .ari.schemas import GRASPS, INVENTORY, MOBILE, MOTION, RESTOCK, SPATIAL, TABLETOP, VISION, StudentGrasps
from .ari.views import Views
from .perception.client import ObjectClient, SegmentClient
from .perception.spatial import Frame


class StudentControls:
    """Expose the same observation to CellToolkit, its ledger and the VLM."""

    def __init__(self, arm, capture=None):
        from .restocking.odometry import Odometry
        from .restocking.order import planogram, work_order

        if arm.decisions is None:
            raise ValueError("Student controls require online motion receipts")
        self.arm = arm
        self.odometry = arm.decisions.odometry = Odometry(arm.ticks)
        self.capture = capture if capture is not None else getattr(arm, "capture_frame", None)
        self.order = work_order(arm.sku)
        self.plan = planogram(arm.sku, arm.episode["seed"])

    def state(self):
        reading = self.arm.state()
        # A lift ramp can leave NumPy scalars in the motor targets. Keep the
        # same native numeric values for the JSON request and the cell runtime.
        state = dict(ticks=reading["ticks"], names=reading["names"])
        for key in ("measured", "target"):
            state[key] = [float(v) if isinstance(v, np.floating) else v for v in reading[key]]
        return state

    def move_base(self, dx=0, dy=0, dyaw=0):
        from .restocking.odometry import tracking

        start = self.odometry.read(self.arm.ticks)
        result = self.arm.move_base(dx=dx, dy=dy, dyaw=dyaw)
        end = self.odometry.read(self.arm.ticks)
        return dict(result, tracking=tracking("velocity_integral", [dx, dy, dyaw], start, end))

    def set_lift(self, height_mm):
        from .restocking.odometry import tracking

        start = self.state()["measured"][-1]
        result = self.arm.set_lift(height_mm=height_mm)
        end = self.state()["measured"][-1]
        return dict(result, tracking=tracking("lift_encoder_mm", [round(height_mm - start, 7)], [start], [end]))

    def _joint_motion(self, name, arm, **kwargs):
        from .restocking.odometry import tracking

        # HEI motor order is six joints followed by the gripper, right then left.
        first = 0 if arm == "right" else 7
        grip = name == "set_gripper"
        channels = slice(first + (6 if grip else 0), first + 7)
        start = self.state()["measured"][channels]
        result = getattr(self.arm, name)(arm=arm, **kwargs)
        if result["status"] != "moved":
            return result
        state = self.state()
        target = state["target"][channels]
        requested = [round(t - s, 7) for t, s in zip(target, start, strict=True)]
        source = "gripper_encoder_rad" if grip else "arm_encoder_rad"
        return dict(result, tracking=tracking(source, requested, start, state["measured"][channels]))

    def snapshot(self, camera):
        if self.capture is None:
            return Frame(self.arm.rgb(camera), self.arm.ticks)
        frame = self.capture(camera)
        if frame.tick != self.arm.ticks:
            raise ValueError("Camera tick does not match robot observation")
        return frame

    def propose_grasps(self, *, frame_id=None, **args):
        if frame_id is None:
            return self.arm.propose_grasps(**args)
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
    STATEFUL_TOOLS = frozenset(MOTION | MOBILE) | {"tune_segment", "execute_segment"}
    SUMMARY_KEYS = ("status", "reason", "steps", "position_error_m", "orientation_error_rad")

    def __init__(self, arm, memory=None, *, segment=None, privileged=False, capture=None):
        self.restock = arm if getattr(arm, "restock", False) is True else None
        self.student = StudentControls(arm, capture) if self.restock is not None and not privileged else None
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
        records = getattr(arm, "records", None)
        if isinstance(records, dict):
            schemas.update(INVENTORY)
        self.tools = tuple(schemas)
        self.views = Views(
            arm.rgb,
            records=records,
            restock_plan=self.student.plan if self.student else None,
            live=True,
            segment=segment if segment is not None else (ObjectClient() if self.student else SegmentClient()),
            capture=self.student.snapshot if self.student else None,
            motor_state=self.student.state if self.student else None,
            ground=arm.ground if "ground" in schemas else None,
            calibrated=lambda: isinstance(records, dict) and arm.inspection_pose(),
        )
        if self.student:
            self.student.grasp_observation = self.views.grasp_observation
        super().__init__(
            CellToolkit(
                self.student or arm,
                schemas,
                memory=memory,
                readonly=schemas.keys() - self.STATEFUL_TOOLS,
                steps=lambda: arm.sim.ticks,
                views=self.views,
            )
        )

    @property
    def ledger(self):
        return self._ledger

    def call(self, name: str, args: dict) -> dict | None:
        if name not in self.STATEFUL_TOOLS:
            payload = self._readonly(name, args)
            return payload["trajectory"] if name == "recall" else payload
        if self.restock is None:
            return self._stateful(name, args, dict)
        before = self.restock.ticks
        try:
            return self._stateful(name, args, dict)
        finally:
            if self.restock.ticks != before:
                self.views.frames.clear()
                self.views.focus = None
