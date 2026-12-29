"""Strict argument types for observation, inventory and motion tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

Camera = Literal["front", "left_wrist", "right_wrist"]
SKU = Literal["spring", "lager", "juice", "cola"]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Camera(Args):
    camera: Camera = "front"


class _Image(_Camera):
    pixel_xy: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None


class _Snapshot(_Camera):
    frame_id: int | None = Field(default=None, ge=1)


class _Show(_Snapshot):
    box_xyxy: Annotated[list[int], Field(min_length=4, max_length=4)] | None = None


class _Query(_Snapshot):
    query: str


class _Pixel(_Snapshot):
    pixel_xy: Annotated[list[int], Field(min_length=2, max_length=2)]


class _Locate(_Camera):
    query: str
    index: int | None = Field(default=None, ge=0, le=2)


class _Scan(Args):
    lane: Literal["A", "B"]


class _Inventory(Args):
    sku: SKU | None = None


class _Product(Args):
    sku: SKU
    prompt: str = Field(default="", max_length=128)


OBSERVE = {"state": Args, "image": _Image, "show": _Show}
VISION = OBSERVE | {"segment": _Query, "locate": _Locate}
SPATIAL = OBSERVE | {"find_object": _Query, "pixel_to_world": _Pixel}
INVENTORY = {"get_planogram": Args, "get_inventory": _Inventory, "get_sku": _Product, "scan_sku": _Scan}

Arm = Literal["left", "right"]
XYZ = Annotated[list[float], Field(min_length=3, max_length=3)]
Grip = Annotated[float, Field(ge=-1, le=1)]


class _Ground(Args):
    query: str
    camera: Literal["front"] = "front"


class _Target(Args):
    query: str
    camera: Literal["front"]
    offset_xyz: XYZ


class _Pose(Args):
    arm: Arm
    xyz: XYZ | None = None
    target: _Target | None = None
    quaternion_xyzw: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    gripper: Grip | Literal["hold"] = "hold"

    @model_validator(mode="after")
    def check_position(self):
        if self.xyz is not None and self.target is not None:
            raise ValueError("xyz and target are mutually exclusive")
        return self


class _Delta(Args):
    arm: Arm
    dxyz: XYZ | None = None
    rotation_vector_world: XYZ | None = None
    gripper: Grip | Literal["hold"] = "hold"


class _Gripper(Args):
    arm: Arm
    gripper: Grip
    steps: int = Field(default=55, ge=1, le=90)


class _Finish(Args):
    status: Literal["success", "stuck"]
    summary: str


class _Home(Args):
    arm: Arm


class _Base(Args):
    dx: float = Field(default=0, ge=-0.5, le=0.5)
    dy: float = Field(default=0, ge=-0.5, le=0.5)
    dyaw: float = Field(default=0, ge=-1.571, le=1.571)


class _RestockBase(Args):
    """Pass finite world deltas to the restocking backend without inspection-step limits."""

    dx: float = 0
    dy: float = 0
    dyaw: float = 0


class _Navigate(Args):
    x: float
    y: float
    yaw: float


class _Lift(Args):
    height_mm: float


class _Reference(Args):
    segment: str = Field(min_length=1, max_length=48)


class _Recall(_Reference):
    arm: Arm | None = None


class _Tune(_Reference):
    reference: str = Field(default="script", min_length=1, max_length=48)
    speed_scale: float = Field(default=1, ge=0.5, le=1.2)
    offset_xyz: XYZ = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class _Execute(Args):
    plan_id: int = Field(ge=1)


RESTOCK = {"recall": _Recall, "tune_segment": _Tune, "execute_segment": _Execute, "move_base": _RestockBase}
TABLETOP = {"ground": _Ground}
MOTION = {"move_pose": _Pose, "move_delta": _Delta, "set_gripper": _Gripper, "home": _Home, "finish": _Finish}
MOBILE = {"move_base": _Base, "set_lift": _Lift}
NAVIGATION = {"navigate": _Navigate}


_Bounds = Annotated[list[float], Field(min_length=6, max_length=6)]


class _Grasps(Args):
    obstacles: list[_Bounds] = Field(default_factory=list, max_length=32)
    sku: str = Field(min_length=1, max_length=32)
    bottom_xyz: XYZ
    approach: Literal["top", "side", "auto"] = "auto"
    yaw_rad: float = Field(default=0, ge=-3.141592653589793, le=3.141592653589793)
    top_k: int = Field(default=3, ge=1, le=3)


GRASPS = {"propose_grasps": _Grasps}


class ObservedGrasps(Args):
    frame_id: int = Field(ge=1)
    box_xyxy: list[int] = Field(min_length=4, max_length=4)
    arm: Arm | None = None
    top_k: int = Field(default=3, ge=1, le=3)


class StudentGrasps(RootModel[_Grasps | ObservedGrasps]):
    """Use either catalog geometry or a specific front exposure."""
