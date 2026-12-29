"""Run inside pear-hei-nav2 only. One native graph per episode, one action at a time."""

import base64
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point32, Polygon, PolygonStamped, TransformStamped, TwistStamped
from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as Plan
from params import BASE, CONTROLLER_HZ, SERVERS, TREE, padded, parameters, polygon
from rclpy.action import ActionClient
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool
from streams import FootprintStream, TwistStream
from tf2_ros import TransformBroadcaster


def _time(stamp):
    return round((stamp.sec - 1000) + stamp.nanosec * 1e-9, 9)


def _planar(pose):
    x, y, yaw = pose
    return [float(x), float(y), 0.0, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def _fill(pose, vector):
    pose.position.x, pose.position.y, pose.position.z = vector[:3]
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = vector[3:]


def _tf(parent, child, xyzq, stamp):
    msg = TransformStamped()
    msg.header.frame_id, msg.header.stamp, msg.child_frame_id = parent, stamp, child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = xyzq[:3]
    q = msg.transform.rotation
    q.x, q.y, q.z, q.w = xyzq[3:]
    return msg


def _cloud(data, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = "front_camera_optical_frame", stamp
    msg.data = base64.b64decode(data)
    msg.height, msg.width, msg.point_step, msg.row_step = 1, len(msg.data) // 12, 12, len(msg.data)
    msg.fields = [PointField(name=k, offset=i * 4, datatype=PointField.FLOAT32, count=1) for i, k in enumerate("xyz")]
    msg.is_dense = True
    return msg


def launch(grid, radius, radius_limit, local_outline, processes):
    pgm = f"P5\n{grid['width']} {grid['height']}\n255\n".encode() + base64.b64decode(grid["pixels"])
    Path("/tmp/pen.pgm").write_bytes(pgm)
    Path("/tmp/pen.yaml").write_text(
        yaml.safe_dump(
            dict(
                image="pen.pgm",
                resolution=grid["resolution"],
                origin=grid["origin"],
                mode="trinary",
                negate=0,
                free_thresh=0.25,
                occupied_thresh=0.65,
            ),
            default_flow_style=None,
        )
    )
    params = parameters(radius, radius_limit, local_outline=local_outline)
    Path("/tmp/nav.yaml").write_text(yaml.safe_dump(params))
    for name, package in dict(SERVERS, lifecycle_manager="nav2_lifecycle_manager").items():
        cmd = [
            f"/opt/ros/lyrical/lib/{package}/{name}",
            "--ros-args",
            "--params-file",
            "/tmp/nav.yaml",
            "-r",
            "__node:=" + name,
        ]
        if name == "controller_server":
            cmd += ["-r", "cmd_vel:=cmd_vel_nav"]
        if name == "velocity_smoother":
            cmd += ["-r", "cmd_vel:=_hei_smooth_input", "-r", "cmd_vel_smoothed:=_hei_smooth_output"]
            cmd += ["-r", "/clock:=/_hei_smoothing_clock"]
        processes.append(subprocess.Popen(cmd, stdin=subprocess.DEVNULL))


class Client(Node):
    def __init__(self):
        super().__init__("pear_hei")
        self.ready = False
        self.create_subscription(
            Bool, "/lifecycle_manager/managed_nodes_activated", lambda msg: setattr(self, "ready", msg.data), 5
        )
        self.manage = self.create_client(ManageLifecycleNodes, "/lifecycle_manager/manage_nodes")
        self.clock_pub = self.create_publisher(Clock, "/clock", 5)
        self.smoothing_clock = self.create_publisher(Clock, "/_hei_smoothing_clock", 5)
        self.forwarded = None
        self.odom = self.create_publisher(Odometry, "/odom", 5)
        self.clouds = [self.create_publisher(PointCloud2, "/" + key, 2) for key in ("mark", "clear")]
        self.footprint = {
            key: self.create_publisher(Polygon, "/" + key + "_costmap/footprint", 2) for key in ("global", "local")
        }
        self.outline = FootprintStream()
        for name in ("global", "local"):
            self.create_subscription(
                PolygonStamped, f"/{name}_costmap/published_footprint", lambda msg, n=name: self.applied(n, msg), 5
            )
        self.tf = TransformBroadcaster(self)
        self.create_subscription(TwistStamped, "cmd_vel_nav", self.raw, 10)
        self.smoother_input = self.create_publisher(TwistStamped, "_hei_smooth_input", 10)
        self.create_subscription(TwistStamped, "_hei_smooth_output", self.smooth, 10)
        self.create_subscription(Plan, "plan", self.plan, 5)
        self.create_subscription(OccupancyGrid, "local_costmap/costmap", self.costmap, 1)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.grid = self.goal_id = self.shapes = None
        self.lethal_cells = self.inscribed_cells = None
        self.twists = TwistStream(CONTROLLER_HZ)
        self.plans = 0

    def raw(self, msg):
        token = self.twists.raw(_time(msg.header.stamp), _twist(msg))
        if token is not None:
            # Lyrical rewrites the stamp but echoes frame_id. Only these two private
            # open-loop topics carry the ticket. No tagged header goes to TF or HEI.
            msg.header.frame_id = token
            self.smoother_input.publish(msg)
            self.forwarded = _time(msg.header.stamp)

    def smooth(self, msg):
        self.twists.smooth(_time(msg.header.stamp), _twist(msg), msg.header.frame_id)

    def plan(self, msg):
        if msg.poses:
            self.plans += 1

    def costmap(self, msg):
        self.grid = _time(msg.header.stamp)
        self.lethal_cells = msg.data.count(100)
        self.inscribed_cells = msg.data.count(99)

    def applied(self, name, msg):
        points = [(p.x, p.y) for p in msg.polygon.points]
        self.outline.observe(name, _time(msg.header.stamp), points)

    def feedback(self, msg):
        data = msg.feedback
        self.progress = dict(remaining_m=data.distance_remaining, recoveries=data.number_of_recoveries)

    def spin_for(self, seconds, *, control_stamp=None):
        end = time.monotonic() + seconds
        while (remaining := end - time.monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=remaining)
            if control_stamp is not None and self.goal_handle is not None:
                if self.result.done() or self.twists.ready(control_stamp):
                    break

    def publish_clock(self, t, *, defer=False):
        ns = round(t * 1e9)
        stamp = Time(sec=1000 + ns // 10**9, nanosec=ns % 10**9)
        self.clock_pub.publish(Clock(clock=stamp))
        self.twists.now = _time(stamp)
        if not defer:
            self.smoothing_clock.publish(Clock(clock=stamp))
        return stamp

    def publish_tf(self, request, stamp):
        pose = _planar(request["pose"])
        edges = [("map", "odom", _planar([0, 0, 0])), ("odom", BASE, pose), *request["edges"]]
        self.tf.sendTransform([_tf(a, b, transform, stamp) for a, b, transform in edges])
        return pose

    def publish(self, request):
        defer = self.twists.accepted_at is not None and not request.get("cancel")
        stamp = self.publish_clock(request["t"], defer=defer)
        self.sensor_stamp = stamp
        self.outline.track(_time(stamp), request["pose"])
        pose = self.publish_tf(request, stamp)
        odom = Odometry()
        odom.header.frame_id, odom.header.stamp, odom.child_frame_id = "odom", stamp, BASE
        _fill(odom.pose.pose, pose)
        twist = odom.twist.twist
        twist.linear.x, twist.linear.y, twist.angular.z = request["body"]
        self.odom.publish(odom)
        if "clouds" in request:
            for pub, data in zip(self.clouds, request["clouds"], strict=True):
                pub.publish(_cloud(data, stamp))
        shapes = {"global": polygon(request["radius"]), "local": request["local_outline"]}
        if self.shapes != shapes:
            self.shapes = shapes
            self.outline.expect(_time(stamp), {key: padded(points) for key, points in shapes.items()})
            for key, pub in self.footprint.items():
                envelope = Polygon(points=[Point32(x=x, y=y) for x, y in shapes[key]])
                pub.publish(envelope)
        if defer:
            # Give the controller the first chance to publish on this tick. Both
            # nodes receive exactly the same clock value. Only the echoed ticket
            # identifies the input actually processed by the smoother.
            # Allow up to one 30 Hz sample for the controller callback.
            # This never refreshes the original command's 150 ms deadline.
            deadline = time.monotonic() + 0.033
            while self.forwarded != _time(stamp) and (remaining := deadline - time.monotonic()) > 0:
                rclpy.spin_once(self, timeout_sec=remaining)
            self.smoothing_clock.publish(Clock(clock=stamp))
        return stamp

    def begin(self, request, processes):
        self.goal_id, self.start = request["goal_id"], request["t"]
        # Each action needs fresh replies from both maps, even for an unchanged outline.
        self.shapes = None
        deadline = time.monotonic() + 28
        # Costmap lifecycle activation itself waits on a ROS rate. Advance the
        # idle clock up to the first sensor stamp, never through a motion step.
        warmup = self.grid is None
        while not self.ready or not self.client.server_is_ready() or self.grid is None:
            if time.monotonic() > deadline or any(p.poll() is not None for p in processes):
                raise RuntimeError("Nav2 did not activate with a local costmap")
            # The inactive graph needs a stationary TF tree. It has not acquired
            # an odometry sample, a depth frame or a confirmable footprint yet.
            idle = self.start - max(0.0, deadline - time.monotonic()) if warmup else self.start
            self.publish_tf(request, self.publish_clock(idle))
            self.spin_for(0.05)
        self.twists.reset()
        self.plans, self.progress = 0, None
        self.goal_handle = self.result = self.cancel = None
        self.publish(request)
        if request.get("probe"):
            return
        self.pending = None
        self.target = request["target"]

    def submit(self):
        if self.pending is None and self.outline.ready:
            goal = NavigateToPose.Goal()
            goal.behavior_tree = TREE
            goal.pose.header.frame_id = "map"
            goal.pose.header.stamp = self.sensor_stamp
            _fill(goal.pose.pose, _planar(self.target))
            self.pending = self.client.send_goal_async(goal, feedback_callback=self.feedback)

    def response(self, request):
        if request.get("probe"):
            return dict(costmap_stamp=self.grid, lethal_cells=self.lethal_cells, inscribed_cells=self.inscribed_cells)
        if request["goal_id"] != self.goal_id:
            raise ValueError("Session mismatch")
        reply = dict(
            goal_id=self.goal_id, status="active", feedback=self.progress, plans=self.plans, costmap_stamp=self.grid
        )
        if self.pending is None:
            if request["cancel"] or request["t"] - self.start >= 2.0:
                return dict(reply, status="failed", reason="footprint_unconfirmed")
            return dict(reply, awaiting_footprint=True)
        if self.goal_handle is None:
            if not self.pending.done():
                return reply
            self.goal_handle = self.pending.result()
            if not self.goal_handle.accepted:
                return dict(reply, status="failed", reason="goal_rejected")
            # Neither an old goal nor a smoother tail may drive while acceptance is pending.
            self.twists.reset(request["t"])
            self.result = self.goal_handle.get_result_async()
        reply["action_id"] = bytes(self.goal_handle.goal_id.uuid).hex()
        if request["cancel"] and self.cancel is None:
            self.cancel = self.goal_handle.cancel_goal_async()
        if self.result.done():
            result = self.result.result()
            status = {
                GoalStatus.STATUS_SUCCEEDED: "reached",
                GoalStatus.STATUS_CANCELED: "canceled",
                GoalStatus.STATUS_ABORTED: "failed",
            }.get(result.status, "unknown")
            reason = result.result.error_msg or None
            failure = {
                ComputePathToPose.Result.NO_VALID_PATH: "no_valid_path",
                FollowPath.Result.NO_VALID_CONTROL: "no_valid_control",
            }.get(result.result.error_code)
            if status == "failed" and failure:
                # Keep the full diagnostic in the action log, separate from the short policy receipt.
                reply["error_msg"] = reason
                reason = failure
            return dict(
                reply,
                status=status,
                ros_status=result.status,
                error_code=result.result.error_code,
                reason=reason,
            )
        if not self.outline.ready:
            self.twists.reset()
            return dict(reply, awaiting_footprint=True)
        if self.twists.accepted_at is None:
            self.twists.reset(request["t"])
        if self.twists.unmatched:
            return dict(reply, unmatched_velocity=True)
        if self.twists.latest and not request["cancel"]:
            reply.update(self.twists.latest)
        return reply


def _twist(msg):
    return [msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z]


def shutdown_manager(client, stamp):
    """Report the manager's response without masking a control error or skipping child cleanup."""
    try:
        if not client.ready:
            status = "not_ready"
        elif not client.manage.service_is_ready():
            status = "unavailable"
        else:
            request = ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.SHUTDOWN)
            future = client.manage.call_async(request)
            deadline = time.monotonic() + 3
            while not future.done() and time.monotonic() < deadline:
                # Both the costmap worker and its shutdown join use a ROS rate.
                stamp += 0.05
                client.publish_clock(stamp)
                client.spin_for(0.02)
            status = "timeout"
            if future.done():
                status = "acknowledged" if future.result().success else "rejected"
    except Exception as exc:
        status = f"error {exc!r}"
    print(f"PEAR lifecycle shutdown: {status}", file=sys.stderr, flush=True)


def main():
    # ROS native libraries also write to stdout. Keep the protocol on a dedicated descriptor.
    protocol = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    rclpy.init()
    processes = []
    client = Client()
    stamp = 0.0
    try:
        for line in sys.stdin:
            request = json.loads(line)
            stamp = request["t"]
            initial = not processes
            if initial:
                launch(request["map"], request["radius"], request["radius_limit"], request["local_outline"], processes)
            if initial or "target" in request:
                client.begin(request, processes)
            elif request.get("retire"):
                client.publish_clock(request["t"])
            else:
                client.publish(request)
            control = not request.get("probe") and not request["cancel"]
            if control:
                client.submit()
            client.spin_for(0.015, control_stamp=request["t"] if control else None)
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Nav2 server exited")
            print(json.dumps(client.response(request), allow_nan=False), file=protocol, flush=True)
    finally:
        if processes:
            shutdown_manager(client, stamp)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        client.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
