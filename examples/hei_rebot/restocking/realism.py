"""Optional simulation perturbations. Scenario estimates, independent of the task policy."""

from collections import deque

import mujoco as mj
import numpy as np

FEATURES = ("wheels", "bottles", "randomize", "bus", "depth", "mitsuba", "denoise")


class MotorBus:
    """Sample targets at host cadence. Apply the newest arrived packet, never rewind."""

    def __init__(self, initial, seed, *, hz=30, latency_s=0.008, jitter_s=0.003):
        self.rng = np.random.default_rng(seed)
        self.applied = initial
        self.hz, self.latency, self.jitter = hz, latency_s, jitter_s
        self.seq = 0
        self.queue = deque()
        self.sent_at = -1.0
        self.history = []

    def sample(self, now, command):
        if now * self.hz + 1e-9 >= self.seq:
            delay = self.latency + self.rng.uniform(-self.jitter, self.jitter)
            self.queue.append((now + delay, now, command))
            self.seq += 1
        while self.queue and self.queue[0][0] <= now + 1e-12:
            _, self.sent_at, self.applied = self.queue.popleft()
        self.history.append(self.sent_at)
        return self.applied


def vary_scene(m, seed):
    """Perturb an episode-owned model before creating its renderer."""
    rng = np.random.default_rng(seed)
    for name in ("front", "left_wrist", "right_wrist"):
        i = m.camera(name).id
        m.cam_pos[i] += rng.uniform(-0.003, 0.003, 3)
        delta = np.empty(4)
        mj.mju_euler2Quat(delta, np.deg2rad(rng.uniform(-1, 1, 3)), "xyz")
        mj.mju_mulQuat(m.cam_quat[i], m.cam_quat[i].copy(), delta)
    light = rng.uniform(0.8, 1.2, 3)
    m.light_diffuse[:] *= light
    m.light_specular[:] *= light
    for i in range(m.ntex):
        if not m.texture(i).name.endswith("_label"):
            continue
        start = m.tex_adr[i]
        n = m.tex_height[i] * m.tex_width[i] * m.tex_nchannel[i]
        pixels = m.tex_data[start : start + n].reshape(-1, m.tex_nchannel[i])[:, :3]
        pixels[:] = np.clip(pixels * rng.uniform(0.92, 1.08, 3), 0, 255)
    # Keep inertia proportional to payload. Do not touch fixtures or the robot.
    ids = np.array([i for i in range(m.nbody) if m.body(i).name.startswith("hei_object_")], dtype=int)
    scale = rng.uniform(0.95, 1.05, len(ids))
    m.body_mass[ids] *= scale
    m.body_inertia[ids] *= scale[:, None]
    friction = np.ones(m.nbody)
    friction[ids] = rng.uniform(0.8, 1.2, len(ids))
    m.geom_friction[:, 0] *= friction[m.geom_bodyid]
    return light
