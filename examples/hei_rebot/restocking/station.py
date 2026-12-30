"""One live episode, one outstanding motion plan, and automatic postconditions."""

import hashlib
import json
import random
import secrets
from copy import copy
from functools import cached_property, partial

import numpy as np

from ..evaluation.contacts import PadGaps
from ..perception.spatial import capture_sim_rgbd
from ..restock_memory import RestockMemory
from ..robot import driver
from ..robot.grasps import candidates
from ..robot.gripper import DEFAULT_DRIVE, RADIUS
from ..scenes import retail_mjcf
from ..scenes.retail import build
from .decision import Decisions
from .motion import (
    CARRIAGE,
    DOWN,
    LIFT,
    NOMINAL_SLOT,
    STAGES,
    TRANSFER,
    Motion,
    base_path,
    duration,
    lift_motion,
    plan,
    preflight,
    ramp,
    run_motion,
)
from .physics import CartonPhysics, DisplayBroadphase
from .realism import FEATURES, MotorBus, vary_scene


class RestockStation(CartonPhysics):
    restock = True
    motion_frame = None
    # Fixed horizontal base-to-TCP offset used only by the offline reference.
    script_reach_xy = (0.59, 0.23)

    def __init__(
        self,
        *,
        model=None,
        drive=DEFAULT_DRIVE,
        slot_y=None,
        episode_seed=None,
        sku="Coke375",
        scene_seed=0,
        upper_z=0.92,
        registration=0.0,
        demos=None,
        trajectory_history=None,
        features=(),
        optical_spp=8,
        optical_backend="cuda_ad_rgb",
    ):
        seed = secrets.randbits(32) if episode_seed is None else episode_seed
        rng = random.Random(seed)
        # Always draw the slot, so overriding only the destination preserves the starting scene.
        sampled_y = rng.randint(-160, 160) / 1000
        override = slot_y
        if slot_y is None:
            slot_y = sampled_y
        if not -0.16 <= slot_y <= 0.16 or not -0.025 <= registration <= 0.025:
            raise ValueError("Slot or registration outside the configured aisle experiment")
        catalog = retail_mjcf.catalog()
        if sku not in catalog and sku != "random":
            raise ValueError("Unknown RetailMJCF SKU")
        self.scene_seed = scene_seed
        self.capture_frame = partial(capture_sim_rgbd, self)
        self.features = frozenset(features)
        if self.features.difference(FEATURES) or type(optical_spp) is not int or optical_spp < 1:
            raise ValueError("Invalid simulation options")
        if optical_backend == "mujoco":
            if self.features & {"mitsuba", "denoise"}:
                raise ValueError("MuJoCo RGB cannot use Mitsuba or OptiX")
        elif optical_backend in ("cuda_ad_rgb", "scalar_rgb"):
            if "mitsuba" not in self.features:
                self.features |= {"mitsuba"}
                if optical_backend == "cuda_ad_rgb":
                    self.features |= {"denoise"}
        else:
            raise ValueError("Invalid optical backend")
        self.optical_backend = optical_backend
        self.optical_spp = optical_spp
        self.realism_seed = seed % 2**64
        if model is not None and "bottles" in self.features:
            raise ValueError("Bottle dynamics require a fresh scene build")
        use_broadphase = model is None or self.features & {"randomize", "wheels"}
        if model is None:
            model = build(
                "supermarket",
                mobile=True,
                retail_pet=True,
                seed=scene_seed,
                upper_z=upper_z,
                bottle_seed=seed if "bottles" in self.features else None,
            )
        else:
            model = copy(model)
        self.light_gain = vary_scene(model, self.realism_seed) if "randomize" in self.features else 1.0
        super().__init__(model, drive, [NOMINAL_SLOT[0], slot_y])
        if use_broadphase:
            # Skip clearing the debug overlay for every mesh BVH node each tick.
            # This flag does not disable collision traversal or camera rendering.
            model.vis.global_.bvactive = 0
            displays = [i for i, name in self.objects.items() if name.startswith("hei_object_store_product_")]
            self.display_broadphase = DisplayBroadphase(model, displays)
        if "wheels" in self.features:
            self.chassis.enable_wheels()
        self.base_goal[:2] = rng.randint(-300, -50) / 1000, rng.randint(-75, 275) / 1000
        self.initialize_base()
        if "bus" in self.features:
            self.joint_drive.configure_lift(model)
            self.bus = MotorBus(self._packet(), self.realism_seed, hz=driver.max_loop_freq_hz)
        # Choose an existing bottle before any contact samples, motion plans or memory lookups.
        stock = sorted(
            (i for i, name in self.objects.items() if name.startswith("hei_object_stock_")),
            key=lambda i: int(self.objects[i].rsplit("_", 1)[1]),
        )
        if sku == "random":
            sku = random.Random(f"sku:{seed}").choice(sorted(catalog))
        from .order import planogram

        self.sku = sku
        self.restock_plan = planogram(sku, seed)
        self.obj = rng.choice([i for i in stock if self.objects[i].startswith(f"hei_object_stock_{sku}_")])
        self.source_index = stock.index(self.obj)
        self.slot_z = self.shelf_top + catalog[sku] / 2
        self.lower_m = LIFT["lower"]
        self.log.obj = self.obj
        self.initial = self.data.xpos[self.obj].copy()
        self.neighbors = [i for i in self.objects if i != self.obj]
        self.origins = self.data.xpos[self.neighbors].copy()
        self.episode = dict(
            seed=seed,
            driver_profile=driver.profile(bus_enabled=self.bus is not None),
            scene_seed=scene_seed,
            upper_z=upper_z,
            sku=sku,
            source_index=self.source_index,
            base_xyyaw=self.base_goal.tolist(),
            object=self.objects[self.obj],
            object_xyz_m=self.initial.tolist(),
            slot_xyz_m=[*self.slot.tolist(), self.slot_z],
            slot_y_override_m=override,
        )
        self.registration = registration
        self.demos = demos or {}
        if self.demos.keys() - set(TRANSFER):
            raise ValueError("Unknown demonstration segment")
        self.recorded, self.attempts = {}, {}
        self.trajectory_history = trajectory_history
        self.stage = STAGES[0]
        self.decisions = None
        self.task = (
            f"Move the designated {sku} ({self.objects[self.obj]}) from the floor carton to the middle shelf slot. "
            "object_mm tracks that bottle and slot_mm is its destination."
        )
        self.retries = {}  # Misses since this segment last succeeded.
        self.corrections = {}  # Retries that actually moved the robot.
        self.pending = None
        self.plan_number = 0
        self.events_log = []
        self.failure = None
        self.timeline = []
        self.memory = None
        if self.features:
            settings = dict(features=sorted(self.features), seed=self.realism_seed)
            if "mitsuba" in self.features:
                settings.update(spp=optical_spp, backend=optical_backend)
            self.episode["simulation"] = settings

    @cached_property
    def approach_z(self):
        """Only the historical offline DOWN script needs a vertical reference."""
        from ..robot.retail_cad import envelope

        options = candidates(envelope(self.sku), "top", self.drive.pad_force(self.drive.current_limit))
        if not options:
            return None
        return self.stock_top + options[0].tcp_offset + LIFT["ready"] - LIFT["descend"]

    def _start_script_memory(self, path, develop):
        """Only the offline script uses designated-object corrections."""
        if self.decisions is not None or self.memory is not None:
            raise ValueError("Script memory requires an unused offline station")
        # Replacing a file at the same path must invalidate the associated motor corrections.
        versions = {"script": "cad-top-dynamic-v4"}
        for name, demo in self.demos.items():
            digest = hashlib.sha256()
            for data in (demo.anchor, demo.times, demo.poses, demo.gripper):
                digest.update(data.tobytes())
            versions[name] = digest.hexdigest()
        context = dict(
            task="single-PET-v3",
            source=self.episode["object"],
            fixture=f"supermarket-retail-pet-seed-{self.scene_seed}",
            shelf="middle",
            upper_z=self.episode["upper_z"],
            robot="hei-rebot-lift",
            impratio=self.model.opt.impratio,
            product=self.sku,
            reference=versions,
            gripper_drive=self.drive.describe(),
            sensing="privileged",
            registration=self.registration,
            driver_profile=driver.profile(bus_enabled=self.bus is not None),
            dt=self.dt,
            solver=int(self.model.opt.solver),
            noslip=self.model.opt.noslip_iterations,
        )
        if self.features:
            context["simulation"] = self.episode["simulation"]
        initial = json.dumps([self.episode[k] for k in ("base_xyyaw", "object_xyz_m", "slot_xyz_m")])
        self.memory = RestockMemory(path, context=context, initial=initial, develop=develop)

    def close(self):
        self._optical_scene = None
        self._optical_tick = None
        super().close()

    def start_decisions(self):
        if self.ticks or self.pending or self.decisions is not None:
            raise ValueError("Expected a fresh station")
        self.decisions = Decisions()
        self.stage = "start"

    @property
    def success(self):
        return bool(self.checks) and all(self.checks.values())

    def state(self):
        state = super().state()
        if self.decisions:
            state["restock"] = self.decisions.observation(self)
            return state
        state["restock"] = dict(
            stage=self.stage,
            failure=self.failure,
            references=["script"] + (["demo"] if self.stage in self.demos else []),
            pads=self.pad_count,
            supported=self.supported,
            verified=self.success,
        )
        return state

    def finish(self, status, summary):
        if len(self.samples) == self.samples.maxlen:
            self.score()
        if self.success:
            self.stage = "done"
        return super().finish(status, summary)

    def recall(self, segment, arm=None):
        if self.trajectory_history is None:
            return None
        return self.trajectory_history.recall(self.sku, segment, arm)

    def _guard(self):
        if self.failure or self.claim:
            raise ValueError(self.failure or "episode_ended")

    def _at_placement_target(self):
        p = self.data.xpos[self.obj]
        return (
            self.pad_count == 2
            and self.supported
            and np.linalg.norm(p[:2] - self.slot) <= 0.014
            and abs(p[2] - self.slot_z) <= 0.012
            and self.data.xmat[self.obj, 8] > 0.98
        )

    def tune_segment(self, segment, reference="script", speed_scale=1.0, offset_xyz=None):
        self.pending = None
        offset = [0.0, 0.0, 0.0] if offset_xyz is None else offset_xyz
        try:
            self._guard()
            if segment not in STAGES:
                raise ValueError("unknown_segment")
            if reference != "script" and not (reference == "demo" and segment in self.demos):
                raise ValueError("unknown_reference")
            if not 0.5 <= speed_scale <= 1.2 or len(offset) != 3 or not all(abs(v) <= 0.03 for v in offset):
                raise ValueError("invalid_adjustment")
            self.base_goal[:] = self.measured_base
            if segment == "approach" and self.approach_z is None:
                raise ValueError("no_top_grasp_candidate")
            motions = plan(self, segment, speed_scale, offset, reference)
            preflight(self, motions)
        except ValueError as exc:
            return dict(
                status="rejected", reason=str(exc), stage=segment if self.decisions else self.stage, executed_steps=0
            )
        self.plan_number += 1
        self.pending = (segment, motions, dict(speed_scale=speed_scale, offset_xyz=offset), reference)
        return dict(
            status="ready",
            plan_id=self.plan_number,
            stage=segment,
            reference=reference,
            expected_steps=sum(m.steps for m in motions),
        )

    def execute_segment(self, plan_id):
        if not self.pending or plan_id != self.plan_number:
            return self._reject("stale_plan")
        name, motions, params, reference = self.pending
        return self._execute(name, motions, params, reference)

    def _reject(self, reason):
        if self.decisions:
            return dict(status="execution_failed", reason=reason, executed_steps=0)
        return dict(
            status="execution_failed",
            reason=reason,
            stage=self.stage,
            verified=False,
            executed_steps=0,
        )

    @cached_property
    def motion_check(self):
        from ..robot.clearance import Clearance

        return Clearance()

    def motion_sample(self, tick):
        """Unmapped bench. Only joint channels are needed for self clearance."""
        measured = []
        for side in ("right", "left"):
            measured.extend(self.data.qpos[self.model.jnt_qposadr[self.arms[side]]])
            measured.append(-self._measured_opening(side) / RADIUS)
        measured.extend([0, 0, 0, self.measured_height_mm])
        return measured

    def _execute(self, name, motions, params=None, reference="primitive"):
        self.pending = None
        try:
            self._guard()
            if params is None:
                preflight(self, motions)
            pose = self.motion_frame() if self.motion_frame is not None else None
            sample = self.motion_sample(self.ticks)
            if risk := self.motion_check.motions(sample, pose, motions, self.opening, self.base_goal):
                return self._reject(risk)
        except ValueError as exc:
            return self._reject(str(exc))
        begin = self.ticks
        self.stage = name
        self.checks = {}
        if hasattr(self, "tail_peak"):
            del self.tail_peak
        before_overlap, before_other = self.overlap_steps, self.other_pad_steps
        self.pad_gaps = PadGaps()
        if self.bus is not None:
            first_packet, start_time = self.bus.seq, self.data.time
        try:
            for motion in motions:
                self.timeline.append(dict(start=self.ticks, phase=motion.phase))
                run_motion(self, motion)
            reason = self._verify(name) if name in STAGES else None
            if name in self.retries and self.ticks > begin:
                self.corrections[name] += 1
            if reason:
                self.retries[name] = self.retries.get(name, 0) + 1
                self.corrections.setdefault(name, 0)
                status = "uncertain" if reason == "support_unknown" else "needs_recovery"
            else:
                self.retries.pop(name, None)
                status = "completed"
            if self.decisions and name in STAGES:
                self.decisions.record(name, status == "completed")
            elif not reason and name in STAGES:
                self.stage = (*STAGES, "done")[STAGES.index(name) + 1]
            if name == "release" and self.success:
                self.stage = "done"
        except ValueError as exc:
            reason = self.failure = str(exc)
            status = "execution_failed"
        finally:
            self.base_velocity[:] = 0
            if not self.chassis.body_commands:
                # Only the offline position servo tracks a world reference.
                self.base_goal[:] = self.measured_base
            self.lift_velocity = 0.0
            for velocity in self.arm_velocity.values():
                velocity[:] = 0
            self._apply_pose()
        arm = motions[0].arm if motions[0].channel in ("arm", "hold") else None
        measurements = self._measurements(arm or "left")
        result = dict(
            receipt_id=len(self.events_log) + 1,
            arm=arm,
            right_pads=self.right_pad_count,
            overlap_steps=self.overlap_steps - before_overlap,
            other_pad_steps=self.other_pad_steps - before_other,
            max_zero_pad_steps=self.pad_gaps.longest[arm or "left"],
            stage=name,
            status=status,
            reason=reason,
            verified=status == "completed",
            executed_steps=self.ticks - begin,
            pads=self.pad_count,
            supported=self.supported,
            opening_m=measurements["opening_m"],
        )
        if not self.decisions:
            result["allowed_next"] = "stuck" if self.failure else self.stage
        if not self.decisions and reason == "misaligned":
            result["correction_xyz"] = [*np.round(self.slot - self.data.xpos[self.obj, :2], 3).tolist(), 0.0]
        if name == "release":
            result["checks"] = self.checks
        registered = "demo" if name in self.demos else "script"
        if self.memory is not None and not self.decisions and params is not None and reference == registered:
            self.memory.record(name, **params, receipt=result)
        self.events_log.append(
            dict(
                **result,
                start=begin,
                end=self.ticks,
                reference=reference,
                measurements=measurements,
                params=params,
            )
        )
        if self.bus is not None:
            # Host-only timing. Sampling a command and applying it to the driver are separate events.
            self.events_log[-1]["command_bus"] = dict(
                sampled=self.bus.seq - first_packet, applied_by_end=self.bus.sent_at >= start_time
            )
        if self.decisions:
            # Keep full scoring evidence in the host log, even on a failed release.
            if status == "execution_failed":
                return {key: result[key] for key in ("status", "reason", "stage", "receipt_id", "executed_steps")}
            return dict(status="moved", stage=name, receipt_id=result["receipt_id"], executed_steps=self.ticks - begin)
        return result

    def _measurements(self, arm="left"):
        """Host diagnostics for the designated object, independent of which item completes the order."""
        p = self.data.xpos[self.obj]
        hands = {
            side: dict(gap_m=2 * self._measured_opening(side), max_zero_pad_steps=self.pad_gaps.longest[side])
            for side in ("left", "right")
        }
        return dict(
            object=self.objects[self.obj],
            object_xyz=p.tolist(),
            slot_error_m=float(np.linalg.norm(self.slot - p[:2])),
            lift_m=float(p[2] - self.initial[2]),
            opening_arm=arm,
            opening_m=hands[arm]["gap_m"] / 2,
            hands=hands,
            upright=float(self.data.xmat[self.obj, 8]),
        )

    def _verify(self, name):
        p = self.data.xpos[self.obj]
        if name in CARRIAGE[:2]:
            axis = int(name == "base_y")
            if abs(self.measured_base[axis] - self.initial[axis] + self.script_reach_xy[axis]) > 0.001:
                return "base_alignment"
        if name == "approach":
            xyz, rot = self.pose("left")
            if (
                np.linalg.norm(xyz - [*self.initial[:2], self.approach_z]) > 0.002
                or (rot * DOWN.inv()).magnitude() > 0.01
            ):
                return "approach_alignment"
        if name in ("ready", "descend") and abs(self.measured_height_mm / 1000 - LIFT[name]) > 0.001:
            return "height"
        if name == "close" and self.pad_count != 2:
            if self.in_carton:
                return "empty_grip"
            return "unsupported_grip"
        if name in ("test_lift", "clear", *TRANSFER):
            if self.pad_count != 2 or p[2] - self.initial[2] < 0.20:
                return "lost_grasp"
        if name == "clear" and p[2] < 0.625:
            return "insufficient_clearance"
        if name == "clear_carton" and abs(p[1] - self.slot[1]) > 0.014:
            return "lateral_alignment"
        if name == "align" and abs(p[0] - 0.30) > 0.014:
            return "shelf_approach"
        if name == "insert" and np.linalg.norm(p[:2] - self.slot) > 0.014:
            return "misaligned"
        if name == "lower" and not self._at_placement_target():
            return "support_unknown" if not self.supported else "outside_release_window"
        if name == "release" and not self.score():
            return "shelf_verification_failed"
        return None

    def move_base(self, dx=0.0, dy=0.0, dyaw=0.0):
        delta = np.array([dx, dy, dyaw])
        if not np.isfinite(delta).all():
            return self._reject("invalid_base_motion")
        self.base_goal[:] = self.measured_base
        path = base_path(self.base_goal, delta, self.dt)
        return self._execute("move_base", [Motion("base", path, self.opening["left"], "move_base")])

    def set_lift(self, height_mm):
        if not driver.lift_min_height_mm <= height_mm <= driver.lift_max_height_mm:
            return self._reject("invalid_lift_height")
        return self._execute("set_lift", [lift_motion(self, "set_lift", height_mm, self.opening["left"])])

    def _opening(self, arm, gripper):
        return self.opening[arm] if gripper in ("hold", 0) else float(gripper < 0)

    def _drive(self, arm, q1, gripper, n):
        start = self.goals[arm]
        travel = abs(q1 - start)
        seconds = max(1.5 * max(travel / driver.arm_velocity_limit_rad_s), np.sqrt(6 * max(travel / driver.arm_acc)))
        path = ramp(start, q1, duration(seconds, self.dt))
        return self._execute("move_arm", [Motion("arm", path, self._opening(arm, gripper), "move_arm", arm)])

    def set_gripper(self, arm, gripper, steps=55):
        motion = Motion("hold", np.zeros((steps * 10, 0)), self._opening(arm, gripper), "set_gripper", arm)
        return self._execute("set_gripper", [motion])
