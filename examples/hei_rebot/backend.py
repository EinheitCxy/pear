"""HEI motion and planning cells with RPent scheduling and a PyRUA episode ledger."""

from pyrualean._robot import RobotBase

from .ari.dispatch import CellToolkit
from .ari.schemas import GRASPS, INVENTORY, MOBILE, MOTION, RESTOCK, TABLETOP, VISION
from .ari.views import Views
from .perception.client import SegmentClient


class StudentControls:
    """Expose the same observation to CellToolkit, its ledger and the VLM."""

    def __init__(self, arm):
        if arm.decisions is None:
            raise ValueError("Student controls require online motion receipts")
        self.arm = arm

    def state(self):
        reading = self.arm.state()
        return {key: reading[key] for key in ("ticks", "names", "measured", "target")}

    def __getattr__(self, name):
        if name not in MOTION and name not in MOBILE and name not in GRASPS:
            raise AttributeError(name)
        return getattr(self.arm, name)


class Bridge(RobotBase):
    NAME = "hei_rebot"
    STATEFUL_TOOLS = frozenset(MOTION | MOBILE) | {"tune_segment", "execute_segment"}
    SUMMARY_KEYS = ("status", "reason", "steps", "position_error_m", "orientation_error_rad")

    def __init__(self, arm, memory=None, *, segment=None, privileged=False):
        schemas = VISION | MOTION
        if callable(getattr(type(arm), "propose_grasps", None)):
            schemas.update(GRASPS)
        if getattr(arm, "tabletop", True) is not False:
            schemas.update(TABLETOP)
        if getattr(arm, "mobile", False) is True:
            schemas.update(MOBILE)
        self.restock = arm if getattr(arm, "restock", False) is True else None
        self.student = None
        if self.restock is not None:
            if privileged:
                schemas.update(RESTOCK)
            else:
                self.student = StudentControls(arm)
                schemas["move_base"] = RESTOCK["move_base"]
        records = getattr(arm, "records", None)
        if isinstance(records, dict):
            schemas.update(INVENTORY)
        self.tools = tuple(schemas)
        self.views = Views(
            arm.rgb,
            records=records,
            live=True,
            segment=SegmentClient() if segment is None else segment,
            ground=arm.ground if "ground" in schemas else None,
            calibrated=lambda: isinstance(records, dict) and arm.inspection_pose(),
        )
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

    def call(self, name: str, args: dict) -> dict:
        if name not in self.STATEFUL_TOOLS:
            return self._readonly(name, args)
        if self.restock is None:
            return self._stateful(name, args, dict)
        before = self.restock.ticks
        try:
            return self._stateful(name, args, dict)
        finally:
            if self.restock.ticks != before:
                self.views.frames.clear()
                self.views.focus = None
