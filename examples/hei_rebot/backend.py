"""HEI motion and planning cells with RPent scheduling and a PyRUA episode ledger."""

from pyrualean._robot import RobotBase

from .ari.dispatch import CellToolkit
from .ari.schemas import INVENTORY, MOBILE, MOTION, TABLETOP, VISION
from .ari.views import Views
from .perception.client import SegmentClient


class Bridge(RobotBase):
    NAME = "hei_rebot"
    STATEFUL_TOOLS = frozenset(MOTION | MOBILE)
    SUMMARY_KEYS = ("status", "reason", "steps", "position_error_m", "orientation_error_rad")

    def __init__(self, arm, memory=None, *, segment=None):
        schemas = VISION | MOTION
        if getattr(arm, "tabletop", True) is not False:
            schemas.update(TABLETOP)
        if getattr(arm, "mobile", False) is True:
            schemas.update(MOBILE)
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
                arm,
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
        return self._stateful(name, args, dict)
