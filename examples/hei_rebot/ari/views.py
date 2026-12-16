"""Bounded RGB observations and public retail records, shared by both cell policies."""

from ..perception import shelf
from ..perception.camera import png
from ..tasks.services import RetailServices


class Views:
    """This class receives pixels, public records and optional table calibration only."""

    def __init__(
        self, rgb, *, records=None, ground=None, calibrated=lambda: True, carton=None, segment=None, live=False
    ):
        self.rgb = rgb
        self.carton = carton
        self.live = live
        self.services = RetailServices(segment) if records is not None else None
        self.records = records
        self.ground = ground
        self.calibrated = calibrated
        self.focus = None
        self.frames = {}
        self.frame_id = 0

    def _frame(self, camera, frame_id):
        if frame_id is None:
            return self.rgb(camera)
        if camera not in self.frames or self.frames[camera][0] != frame_id:
            raise ValueError("Unknown or expired image")
        return self.frames[camera][1]

    def image(self, camera="front", pixel_xy=None):
        frame = self.rgb(camera)
        h, w = frame.shape[:2]
        result = dict(camera=camera, width=w, height=h)
        if pixel_xy is not None:
            x, y = pixel_xy
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Pixel outside RGB frame")
            result.update(pixel_xy=pixel_xy, rgb=frame[y, x].tolist())
        self.frame_id += 1
        self.frames[camera] = (self.frame_id, frame.copy())
        return dict(frame_id=self.frame_id, **result)

    def show(self, camera="front", box_xyxy=None, frame_id=None):
        if self.focus is not None:
            raise ValueError("Only one show per turn")
        frame = self._frame(camera, frame_id)
        h, w = frame.shape[:2]
        x, y, r, b = box_xyxy or [0, 0, w, h]
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("Box outside RGB frame")
        self.focus = png(frame[y:b, x:r])
        return dict(camera=camera, box_xyxy=[x, y, r, b])

    def attach(self, blocks):
        if self.focus is not None:
            blocks.extend([dict(type="text", text="focus"), dict(type="image", image=self.focus)])
            self.focus = None

    def segment(self, query, camera="front", frame_id=None):
        regions = list(shelf.markers(self._frame(camera, frame_id), query))
        return dict(camera=camera, query=query, instances=regions[:8], truncated=len(regions) > 8)

    def locate(self, query, camera="front", index=None):
        if self.ground is not None:
            if camera != "front" or index is not None:
                raise ValueError("Table grounding requires front with no index")
            return self.ground(query, camera)
        if camera != "front" or not self.calibrated():
            return dict(status="execution_failed", reason="uncalibrated_view")
        return shelf.locate(self.rgb(camera), query, camera, index)

    def get_planogram(self):
        return self.services.planogram(self.records["plan_id"])

    def get_sku(self, sku, prompt=""):
        if not self.live and self.carton is None:
            return dict(status="unknown", reason="no_carton_view")
        if self.focus is not None:
            raise ValueError("Only one focus image per turn")
        frame = self.rgb("front") if self.live else self.carton
        photo, details = self.services.get_sku(frame, sku, prompt)
        self.focus = png(photo)
        return dict(status="completed", sku=sku, view="front" if self.live else "carton", image="focus", **details)

    def get_inventory(self, sku=None):
        if self.carton is None:
            return dict(status="unknown", reason="no_carton_view")
        if self.focus is not None:
            raise ValueError("Only one focus image per turn")
        self.focus = png(self.carton)
        return dict(status="completed", sku=sku, view="carton", image="focus")

    def scan_sku(self, lane):
        frame = self.rgb("front") if self.calibrated() else None
        return shelf.scan(frame, lane)
