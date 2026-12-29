"""Aligned pinhole observations. Optical coordinates point right, down and forward."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

Source = Literal["none", "rgbd", "predicted", "sim_rgbd"]


def support_hint(bottom_xyz, visible_z_m):
    """Weak cues for floor-referenced Z. Low shelves and raised cartons can overlap."""
    if bottom_xyz is not None:
        z = bottom_xyz[2]
        if -0.02 <= z <= 0.04:
            return "possible_floor_carton"
        if z >= 0.07:
            return "likely_shelf"
    elif visible_z_m is not None and visible_z_m[0] >= 0.4:
        return "elevated"
    return "unknown"


@dataclass
class Frame:
    """One synchronized exposure. Depth is optical Z in metres, pixel centres are at i+0.5."""

    rgb: np.ndarray
    tick: int
    depth_m: np.ndarray | None = None
    K: np.ndarray | None = None
    world_from_camera: np.ndarray | None = None
    source: Source = "none"

    def __post_init__(self):
        if type(self.tick) is not int or self.tick < 0:
            raise ValueError("Expected a nonnegative camera tick")
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB image")
        self.rgb = self.rgb.copy()
        if self.source == "none":
            if self.depth_m is not None or self.world_from_camera is not None:
                raise ValueError("Specify the depth source")
            if self.K is None:
                return
        else:
            z = self.depth_m
            if (
                self.source not in ("rgbd", "predicted", "sim_rgbd")
                or z is None
                or z.shape != self.rgb.shape[:2]
                or z.dtype.kind != "f"
            ):
                raise ValueError("Expected aligned floating-point axial depth in metres")
            self.depth_m = z.copy()
        k = self.K = np.array(self.K, dtype=float)
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1]
            or k[1, 0]
            or not np.array_equal(k[2], [0, 0, 1])
        ):
            raise ValueError("Invalid rectified camera intrinsics")
        if self.world_from_camera is not None:
            t = self.world_from_camera = np.array(self.world_from_camera, dtype=float)
            if (
                t.shape != (4, 4)
                or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(t[:3, :3]) < 0
            ):
                raise ValueError("Invalid world_from_camera pose")

    def camera_info(self):
        h, w = self.rgb.shape[:2]
        fov = None
        if self.K is not None:
            # Off-centre rectification can give different angles to the two edges.
            fov = []
            for i, size in enumerate((w, h)):
                c, f = self.K[i, 2], self.K[i, i]
                angle = np.arctan(c / f) + np.arctan((size - c) / f)
                fov.append(round(float(np.rad2deg(angle)), 2))
        info = dict(width=w, height=h, fov_deg=fov)
        if self.world_from_camera is not None:
            info["floor_view"] = self._floor_view()
        return info

    def _floor_view(self):
        """Separate calibrated sight lines from measured surfaces and occlusion."""
        t = self.world_from_camera
        h, w = self.depth_m.shape
        height = float(t[2, 3])
        heading = t[:2, 2]
        norm = np.linalg.norm(heading)
        forward = (heading / norm).round(4).tolist() if norm > 1e-6 else None
        ray = t[:3, :3] @ self._camera((w - 1) / 2, h - 1, 1.0)
        distance = None
        if height > 0 and ray[2] < -1e-6:
            distance = round(float(height * np.linalg.norm(ray[:2]) / -ray[2]), 3)

        # Uniformly subsample the live depth. Ignore invalid pixels, including sky.
        step = max(1, min(h, w) // 80)
        depth = self.depth_m[::step, ::step]
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        low = None
        if len(u) >= 32:
            xyz = self._camera(u * step, v * step, depth[v, u])
            low = round(float(np.quantile(xyz @ t[2, :3] + height, 0.05)), 3)
        return dict(height_m=round(height, 3), forward_xy=forward, bottom_ray_m=distance, low_surface_m=low)

    def _camera(self, u, v, z):
        k = self.K
        return np.stack(((u + 0.5 - k[0, 2]) * z / k[0, 0], (v + 0.5 - k[1, 2]) * z / k[1, 1], z), axis=-1)

    def _world(self, xyz):
        t = self.world_from_camera
        return xyz @ t[:3, :3].T + t[:3, 3]

    def point(self, pixel_xy):
        u, v = pixel_xy
        h, w = self.rgb.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("Pixel outside RGB frame")
        out = dict(
            pixel_xy=pixel_xy,
            status="unlocated",
            camera_xyz=None,
            world_xyz=None,
            uncertainty_mm=None,
            depth_mad_mm=None,
        )
        if self.depth_m is None:
            return dict(out, reason="no_depth")
        z = float(self.depth_m[v, u])
        if not np.isfinite(z) or z <= 0:
            return dict(out, reason="invalid_depth")
        xyz = self._camera(u, v, z)
        patch = self.depth_m[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2]
        depths = patch[np.isfinite(patch) & (patch > 0)].astype(float)
        if depths.size >= 3:
            out["depth_mad_mm"] = float(np.median(abs(depths - np.median(depths))) * 1000)
        out["camera_xyz"] = xyz.tolist()
        if self.world_from_camera is None:
            return dict(out, reason="uncalibrated_view")
        tilt = self._surface_tilt(u, v, z)
        if tilt is not None:
            out["surface_tilt_deg"] = tilt
        return dict(out, status="completed", world_xyz=self._world(xyz).tolist())

    def _surface_tilt(self, u, v, z):
        """Inclination of a local depth plane relative to horizontal. No semantic label."""
        # Aim for a 6 mm half-width. Avoid unresolved, truncated or split patches.
        pixels = 0.006 * min(self.K[0, 0], self.K[1, 1]) / z
        if pixels < 1:
            return None
        r = int(np.clip(np.rint(pixels), 2, 6))
        h, w = self.depth_m.shape
        if u < r or u + r >= w or v < r or v + r >= h:
            return None
        patch = self.depth_m[v - r : v + r + 1, u - r : u + r + 1]
        y, x = np.nonzero(np.isfinite(patch) & (patch > 0) & (np.abs(patch - z) < 0.02))
        if len(x) < 0.85 * patch.size:
            return None
        points = self._camera(x + u - r, y + v - r, patch[y, x])
        offsets = points - points.mean(axis=0)
        values, axes = np.linalg.eigh((offsets.T @ offsets) / len(points))
        # Require two resolved tangents and a thin normal direction, even at the edges.
        if values[1] < 0.001**2 or values[0] > 0.04 * values[1]:
            return None
        normal = axes[:, 0]
        if np.max(np.abs(offsets @ normal)) > 0.0015:
            return None
        vertical = self.world_from_camera[2, :3] @ normal
        return round(float(np.degrees(np.arccos(min(1.0, abs(vertical))))), 1)

    def locate_bottle(self, region, sku):
        from .bottle import fit_upright
        from .client import interior_pixel

        out = dict(
            sku=sku,
            pixel_xy=region["pixel_xy"],
            box_xyxy=region["box_xyxy"],
            center_xyz=None,
            bottom_xyz=None,
            uncertainty_mm=None,
            fit_residual_mm=None,
            visible_z_m=None,
            status="unlocated",
        )
        if self.depth_m is None:
            return dict(out, reason="no_depth")
        if self.world_from_camera is None:
            return dict(out, reason="uncalibrated_view")
        # Rasterize only the outline's bounding box, then project full-frame pixels.
        x, y, right, bottom = region["box_xyxy"]
        depth = self.depth_m[y:bottom, x:right]
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(mask, [np.asarray(region["polygon_xy"], np.int32)], 1, offset=(-x, -y))
        valid = mask & np.isfinite(depth) & (depth > 0)
        v, u = np.nonzero(valid)
        if not u.size:
            return dict(out, reason="invalid_depth")
        px, py = region["pixel_xy"]
        if not valid[py - y, px - x]:
            out["pixel_xy"] = interior_pixel(valid, x, y)
        pts = self._world(self._camera(u + x, v + y, depth[v, u]))
        if len(pts) >= 32:
            out["visible_z_m"] = np.quantile(pts[:, 2], [0.1, 0.9]).round(4).tolist()
        fit = fit_upright(pts, sku, include_patch=True)
        if not fit or "bottom_xyz" not in fit:
            return dict(out, reason="insufficient_geometry", **(fit or {}))
        return dict(out, status="estimated", **fit)


def capture_station_sensor(sim, camera):
    """Acquire one exposure for the independent, sensor-only supermarket experiment."""
    if sim.optical_backend == "mujoco":
        # MuJoCo centres the infinite floor using the previous render camera.
        # Select this camera first, without taking another image or advancing time.
        if sim.renderer is None:
            sim.prepare_camera(camera)
        else:
            import mujoco as mj

            cam = mj.MjvCamera()
            cam.type = mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = sim.model.camera(camera).id
            mj.mjv_updateCamera(sim.model, sim.data, cam, sim.renderer.scene)
    return capture_sim_rgbd(sim, camera, include_world_pose=False)


def capture_sim_rgbd(sim, camera, *, include_world_pose=True):
    """Only the front camera has depth. Omit the simulator pose for map measurements."""
    tick = sim.ticks
    features = getattr(sim, "features", ())
    if "mitsuba" in features:
        from ..optics import live_rgb

        if camera == "front":
            sim.prepare_camera(camera)
        rgb = live_rgb(sim, camera)
    else:
        rgb = sim.rgb(camera)
    i = sim.model.camera(camera).id
    h, w = rgb.shape[:2]
    f = (h / 2) / np.tan(np.deg2rad(sim.model.cam_fovy[i]) / 2)
    k = [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]
    if camera != "front":
        if sim.ticks != tick:
            raise ValueError("Camera moved during capture")
        return Frame(rgb, tick, K=k)
    renderer = sim.renderer
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    # The cleared depth buffer at the far plane represents no surface.
    far = sim.model.stat.extent * sim.model.vis.map.zfar
    depth[depth >= far * (1 - 1e-5)] = np.nan
    if "depth" in features:
        from .depth import sensor_depth

        depth = sensor_depth(sim, rgb, depth)
    pose = None
    if include_world_pose:
        pose = np.eye(4)
        pose[:3, :3] = sim.data.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
        pose[:3, 3] = sim.data.cam_xpos[i]
    if sim.ticks != tick:
        raise ValueError("Camera moved during capture")
    return Frame(rgb, tick, depth, k, pose, "sim_rgbd")
