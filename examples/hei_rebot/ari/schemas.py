"""Strict argument types for observation, inventory and motion tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class _Segment(_Snapshot):
    query: str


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


VISION = {"state": Args, "image": _Image, "show": _Show, "segment": _Segment, "locate": _Locate}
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


class _Lift(Args):
    height_mm: float


TABLETOP = {"ground": _Ground}
MOTION = {"move_pose": _Pose, "move_delta": _Delta, "set_gripper": _Gripper, "home": _Home, "finish": _Finish}
MOBILE = {"move_base": _Base, "set_lift": _Lift}
