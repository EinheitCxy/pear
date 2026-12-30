"""One causal program-and-receipt interface for teacher, student and evaluation."""

from copy import deepcopy

from .agents.protocol import compact_grasps, observation_text
from .ari import CAMERAS, png
from .ari.dispatch import archived_feedback, execute_cell
from .backend import Bridge
from .cells import Cells


class Agent:
    def __init__(self, sim, *, segment=None, privileged=False, capture=None, navigation=None):
        self.sim = sim
        self.bridge = Bridge(sim, segment=segment, privileged=privileged, capture=capture, navigation=navigation)
        self.cells = Cells(self.bridge.tools)
        self.history = []
        self._observation_motors = None
        self._pending_request = None
        self.decisions = getattr(self.bridge.restock, "decisions", None)
        student = self.bridge.student
        if student is None:
            return

        from .evaluation.order import OrderScore
        from .restocking.context import EpisodeContext
        from .restocking.decision import student_prompt

        self.episode_context = EpisodeContext()
        self.system = student_prompt(
            grasps="propose_grasps" in self.cells.tools,
            navigation="navigate" in self.cells.tools,
            sensor_map=student.sensors is not None,
            sku=student.order["sku"],
        )
        self.decisions.order_score = OrderScore(sim, student.plan["side"])

    def observe_cameras(self, robot=None):
        views = self.bridge.views
        return [views.snapshot(cam, robot=robot).rgb if self.bridge.student else self.sim.rgb(cam) for cam in CAMERAS]

    def request(self):
        student = self.bridge.student
        if student is None or student.sensors is None:
            raise ValueError("Motion without measured sensors is offline only")
        robot = student.state()
        views = self.bridge.views
        if self._pending_request is not None:
            previous, frame_id, body = self._pending_request
            if (
                previous == robot
                and robot["ticks"] == self.sim.ticks
                and views.frame_id == frame_id
                and len(views.frames) == len(CAMERAS)
            ):
                # A transport retry must not invent another three captures before this cell.
                return deepcopy(body)
        body = self._format_observation(student.order, robot)
        self._pending_request = deepcopy(robot), views.frame_id, deepcopy(body)
        return body

    def _format_observation(self, task, robot):
        self._pending_request = self._observation_motors = None
        views = self.bridge.views
        previous_id = views.frame_id
        try:
            images = [png(image) for image in self.observe_cameras(robot)]
            if any(views.frames[cam][1].tick != robot["ticks"] for cam in CAMERAS):
                raise ValueError("Robot and all camera exposures must share a tick")
            return self._encode_observation(task, robot, images)
        except Exception:
            # A failed sensor batch must not advance the frame sequence seen in replay.
            views.clear_frames()
            views.frame_id = previous_id
            raise

    def _encode_observation(self, task, robot, images):
        from .restocking.odometry import gripper_gap_mm
        from .robot.arm_fk import arm_fk

        student = self.bridge.student
        views = self.bridge.views
        frame_id, front = views.frames["front"]
        rig = student.sensors
        sensors = dict(
            cameras={cam: views.frames[cam][1].camera_info() for cam in CAMERAS},
            base_from_start_m_rad=rig.displacement() if rig is not None else student.odometry.read(robot["ticks"]),
            gripper_gap_mm=gripper_gap_mm(robot),
            arm_fk=arm_fk(robot, front.world_from_camera),
        )
        if rig is not None:
            sensors.update(
                operation_frame="map",
                body_twist_source="wheel_encoders",
                wheel_sample_tick=rig.odometry.last_tick,
                front_pose_source="rgbd_survey_wheels_lift_urdf"
                if front.world_from_camera is not None
                else "unavailable",
            )
            if rig.fine_motion is not None:
                sensors["last_fine_motion"] = rig.fine_motion
        self_mask = None
        if student.navigation is not None:
            sensors["navigation"] = student.navigation.observe(front, robot, frame_id=frame_id)
            if rig is not None and self.episode_context.tracking_grasp:
                self_mask = student.navigation.arm_mask(front)
        payload, notes = self.episode_context.student_observation(
            task, robot, sensors, self.history, images, views.depth_sources, front=front, self_mask=self_mask
        )
        text = observation_text(payload)
        blocks = [dict(type="text", text=text)]
        for cam, image in zip(CAMERAS, images, strict=True):
            blocks.extend([dict(type="text", text=cam), dict(type="image", image=image)])
        # Rebuilding this observation refreshes all cameras, but the requested crop belongs to the turn.
        views.attach(blocks, consume=False)
        blocks.extend(notes)
        if compact_grasps(payload["prior"]):
            # Keep the pre-inference reading local. The next encoder sample can be many ticks later.
            self._observation_motors = deepcopy(robot)
        return dict(
            messages=[dict(role="system", content=self.system), dict(role="user", content=blocks)], max_tokens=512
        )

    def execute(self, code):
        if self.sim.claim is not None:
            raise ValueError("Episode ended")
        self._pending_request = None
        self.bridge.views.focus = None
        try:
            receipt = execute_cell(
                self.cells, code, self.bridge.call, stop_on_finish=True, archive_calls=self.decisions is not None
            )
        except (Exception, KeyboardInterrupt) as exc:
            # Preserve completed work without forwarding device paths or diagnostics to a policy.
            error = dict(type=type(exc).__name__, message="Cell interrupted during execution")
            self._record(code, archived_feedback(self.cells, error))
            raise
        return self._record(code, receipt)

    def _record(self, code, receipt):
        turn = dict(code=code, feedback=receipt)
        if self._observation_motors is not None:
            turn["observation_motors"], self._observation_motors = self._observation_motors, None
        self.history.append(turn)
        if self.bridge.student:
            self.episode_context.record(self.history[-1])
            if self.bridge.student.navigation is not None:
                self.bridge.student.navigation.record(receipt)
        return receipt

    @property
    def physical_success(self):
        if self.bridge.student:
            return self.decisions.order_score.result()["success"]
        return self.sim.success

    @property
    def success(self):
        return self.sim.claim == "success" and self.physical_success
