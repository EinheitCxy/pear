"""Bounded RGB observations and public retail records, shared by both cell policies."""

from ..perception import shelf
from ..perception.camera import png
from ..perception.client import product_hint
from ..perception.sku import FIT_CANDIDATES, package_binding
from ..perception.spatial import Frame, support_hint
from ..tasks.services import RetailServices

EXPIRED_IMAGE = (
    "Unknown or expired image. Use a frame_id from the same camera in the same cell. "
    "A new observation, motion or recapture expires it."
)


class Views:
    """Use only camera observations, calibration and public retail records."""

    def __init__(
        self,
        rgb,
        *,
        records=None,
        ground=None,
        calibrated=lambda: True,
        carton=None,
        segment=None,
        live=False,
        restock_plan=None,
        capture=None,
        motor_state=None,
        current_tick=None,
        front_candidates=None,
    ):
        self.rgb = rgb
        self.capture = capture
        self.motor_state = motor_state
        self.current_tick = current_tick
        self.front_candidates = front_candidates
        self.depth_sources = {}
        self.carton = carton
        self.live = live
        self.services = RetailServices(segment) if records is not None else None
        self.restock_plan = restock_plan
        self.segment_client = segment
        self.records = records
        self.ground = ground
        self.calibrated = calibrated
        self.focus = None
        self.frames = {}
        self.front_measured = None
        self.frame_id = 0

    def invalidate(self):
        self.clear_frames()
        self.focus = None

    def clear_frames(self):
        self.frames.clear()
        self.front_measured = None

    def snapshot(self, camera, pixel_xy=None, *, robot=None):
        # Bind the camera transform, the grasp query and the displayed robot to one encoder sample.
        reading = None
        if camera == "front" and self.motor_state is not None:
            reading = self.motor_state() if robot is None else robot
            frame = self.capture(camera, robot=reading)
            if reading["ticks"] != frame.tick:
                raise ValueError("Encoders and front image must share a tick")
        else:
            frame = self.capture(camera) if self.capture else Frame(self.rgb(camera), 0)
        if pixel_xy is not None:
            x, y = pixel_xy
            h, w = frame.rgb.shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Pixel outside RGB frame")
        if frame.source != self.depth_sources.setdefault(camera, frame.source):
            raise ValueError("Camera depth source changed during episode")
        if reading is not None:
            self.front_measured = reading["measured"].copy()
        self.frame_id += 1
        self.frames[camera] = self.frame_id, frame
        return frame

    def _saved(self, camera, frame_id):
        # Standalone Cells may query before the first request. Never recapture after motion.
        if frame_id is None and self.frame_id == 0:
            self.snapshot(camera)
        if camera not in self.frames or (frame_id is not None and self.frames[camera][0] != frame_id):
            raise ValueError(EXPIRED_IMAGE)
        return self.frames[camera]

    def _frame(self, camera, frame_id):
        if frame_id is None and self.capture is None:
            return self.rgb(camera)
        return self._saved(camera, frame_id)[1].rgb

    def image(self, camera="front", pixel_xy=None):
        exposure = self.snapshot(camera, pixel_xy)
        frame = exposure.rgb
        result = dict(camera=camera, **exposure.camera_info())
        if pixel_xy is not None:
            x, y = pixel_xy
            result.update(pixel_xy=pixel_xy, rgb=frame[y, x].tolist())
        return dict(frame_id=self.frame_id, **result)

    def show(self, camera="front", box_xyxy=None, frame_id=None):
        if self.focus is not None:
            raise ValueError("Only one show per turn")
        frame = self._frame(camera, frame_id)
        h, w = frame.shape[:2]
        x, y, r, b = box_xyxy or [0, 0, w, h]
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError(f"Box outside RGB frame {w}x{h}: require 0 <= x0 < x1 <= {w}, 0 <= y0 < y1 <= {h}")
        result = dict(camera=camera, box_xyxy=[x, y, r, b])
        if self.capture is not None and self.current_tick is not None:
            number, exposure = self.frames[camera]
            if exposure.tick != self.current_tick():
                result.update(frame_id=number, capture_tick=exposure.tick)
        self.focus = png(frame[y:b, x:r])
        return result

    def attach(self, blocks, *, consume=True):
        if self.focus is not None:
            blocks.extend([dict(type="text", text="focus"), dict(type="image", image=self.focus)])
            if consume:
                self.focus = None

    def segment(self, query, camera="front", frame_id=None):
        frame = self._frame(camera, frame_id)
        regions = list(shelf.markers(frame, query))
        return dict(camera=camera, query=query, instances=regions[:8], truncated=len(regions) > 8)

    def _measurement(self, camera, frame_id):
        number, frame = self._saved(camera, frame_id)
        return frame, dict(camera=camera, frame_id=number, capture_tick=frame.tick, depth_source=frame.source)

    def grasp_observation(self, frame_id):
        frame, meta = self._measurement("front", frame_id)
        return frame, meta, self.front_measured

    def pixel_to_world(self, pixel_xy, camera="front", frame_id=None):
        frame, meta = self._measurement(camera, frame_id)
        return meta | frame.point(pixel_xy)

    def find_object(self, query, camera="front", frame_id=None):
        from ..restocking.order import product_names

        names = product_names()
        if query not in names:
            raise ValueError("Expected a known catalog SKU")
        frame, meta = self._measurement(camera, frame_id)
        prompt = "Coca-Cola 375ml bottle" if query == "Coke375" else names[query]
        if getattr(self.segment_client, "classifier", None) is not None:
            prompt = "bottle"
        regions = product_hint(
            self.segment_client, frame.rgb, prompt, depth_ranking=frame.world_from_camera is not None
        )
        # Collect all local sightings before selecting a single order target.
        # A known non-target uses its own profile. None means image evidence only.
        by_asset = {}
        objects = []
        low = None
        classified = bool(regions and "classification" in regions[0])
        for region in regions:
            if classified:
                label = region["classification"]
                if label is None:
                    continue
                binding = package_binding(label, query)
                asset = query if binding["status"] == "variant_only" else binding["asset_sku"]
                by_asset.setdefault(asset, []).append(region)
                if binding["status"] not in FIT_CANDIDATES:
                    continue
            obj = frame.locate_bottle(region, query)
            obj["support_hint"] = support_hint(obj["bottom_xyz"], obj["visible_z_m"])
            if classified:
                obj["match"] = binding["status"]
            objects.append(obj)
            if low is None and obj["support_hint"] == "possible_floor_carton":
                low = obj
            if not classified and len(objects) >= 3 and low is not None:
                break
        if self.front_candidates is not None and camera == "front":
            for asset, group in (by_asset if classified else {query: regions}).items():
                self.front_candidates(meta["frame_id"], asset, group)
        if classified:
            objects = [min(objects, key=_package_rank)] if objects else []
        else:
            if low is not None:
                objects = [low] + [obj for obj in objects if obj is not low]
            objects = objects[:3]
        return dict(meta, query=query, hint_only=True, count=len(objects), objects=objects)

    def locate(self, query, camera="front", index=None):
        if self.ground is not None:
            if camera != "front" or index is not None:
                raise ValueError("Table grounding requires front with no index")
            return self.ground(query, camera)
        if camera != "front" or not self.calibrated():
            return dict(status="execution_failed", reason="uncalibrated_view")
        return shelf.locate(self.rgb(camera), query, camera, index)

    def get_planogram(self):
        if self.restock_plan is not None:
            return self.restock_plan.copy()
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
        hints = self.services.inventory_hints(self.carton, sku) if self.services is not None else {}
        self.focus = png(self.carton)
        return dict(status="completed", sku=sku, view="carton", image="focus", **hints)

    def scan_sku(self, lane):
        frame = self.rgb("front") if self.calibrated() else None
        return shelf.scan(frame, lane)


def _package_rank(obj):
    # Prefer source evidence, then a measured base and confirmed size. Keep
    # detector order on ties. Scores do not establish location or volume.
    return (obj["support_hint"] != "possible_floor_carton", obj["bottom_xyz"] is None, obj["match"] != "spec_match")
