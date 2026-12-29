"""Lyrical 1.5.4 parameters. Speeds in m/s and rad/s in base_footprint."""

import math

SERVERS = {
    "map_server": "nav2_map_server",
    "planner_server": "nav2_planner",
    "controller_server": "nav2_controller",
    "velocity_smoother": "nav2_velocity_smoother",
    "bt_navigator": "nav2_bt_navigator",
}
TREE = "/opt/ros/lyrical/share/nav2_bt_navigator/behavior_trees/navigate_w_replanning_time.xml"
BASE = "base_footprint"
CONTROLLER_HZ = 20.0
FOOTPRINT_PADDING = 0.01
# Single-axis HEI wheel limits for the MPPI rollout. Simultaneous commands
# still share the more conservative acceleration budget in velocity_smoother.
LINEAR_ACCEL = 8.0 / 9.0
YAW_ACCEL = 8.0 * (math.pi / 6) / 3.0


def polygon(radius):
    # Circumscribe, rather than inscribe, the measured reach envelope.
    return [
        [
            radius * math.cos(i * math.pi / 8) / math.cos(math.pi / 16),
            radius * math.sin(i * math.pi / 8) / math.cos(math.pi / 16),
        ]
        for i in range(16)
    ]


def padded(points):
    """Match Nav2 padFootprint, including sign0(0) = 0, before the map transform."""

    def expand(v):
        return v + math.copysign(FOOTPRINT_PADDING, v) if v else 0.0

    return [(expand(x), expand(y)) for x, y in points]


def _costmap(local, radius, radius_limit):
    def source(name, mark):
        return dict(
            topic="/" + name,
            data_type="PointCloud2",
            marking=mark,
            clearing=not mark,
            obstacle_min_range=0.1,
            obstacle_max_range=4.0,
            raytrace_max_range=4.0,
            min_obstacle_height=-0.05,
            max_obstacle_height=1.6,
        )

    params = dict(
        use_sim_time=True,
        global_frame="odom" if local else "map",
        robot_base_frame=BASE,
        update_frequency=10.0,
        publish_frequency=5.0,
        resolution=0.05,
        transform_tolerance=0.3,
        footprint=str(polygon(radius)),
        footprint_padding=FOOTPRINT_PADDING,
        always_send_full_costmap=local,
        track_unknown_space=True,
        plugins=["static_layer", "voxel_layer", "inflation_layer"],
        static_layer=dict(plugin="nav2_costmap_2d::StaticLayer", map_subscribe_transient_local=True),
        voxel_layer=dict(
            plugin="nav2_costmap_2d::VoxelLayer",
            origin_z=0.0,
            z_resolution=0.1,
            # Preserve unsurveyed L1 cells when floor rays clear L2.
            combination_method=2,
            z_voxels=16,
            max_obstacle_height=1.6,
            mark_threshold=0,
            observation_sources="mark clear",
            mark=source("mark", True),
            clear=source("clear", False),
        ),
        # Nav2 reuses this layer across footprint updates. Reserve the full reach
        # for cost propagation while checking collisions with the current pose.
        inflation_layer=dict(
            plugin="nav2_costmap_2d::InflationLayer",
            cost_scaling_factor=6.0,
            inflation_radius=max(0.75, radius_limit + 0.20),
        ),
    )
    if local:
        params.update(rolling_window=True, width=5, height=5)
    return {"ros__parameters": params}


def parameters(radius, radius_limit, *, local_outline=None):
    controller = dict(
        plugin="nav2_mppi_controller::MPPIController",
        motion_model="omni",
        omni=dict(plugin="mppi::OmniMotionModel"),
        time_steps=48,
        model_dt=1 / CONTROLLER_HZ,
        batch_size=1200,
        iteration_count=1,
        open_loop=False,
        vx_std=0.15,
        vy_std=0.15,
        wz_std=0.3,
        vx_max=0.30,
        vx_min=-0.30,
        vy_max=0.30,
        wz_max=0.52,
        ax_max=LINEAR_ACCEL,
        ax_min=-LINEAR_ACCEL,
        ay_max=LINEAR_ACCEL,
        ay_min=-LINEAR_ACCEL,
        az_max=YAW_ACCEL,
        temperature=0.15,
        gamma=0.015,
        visualize=False,
        regenerate_noises=True,
        TrajectoryValidator=dict(plugin="mppi::DefaultOptimalTrajectoryValidator", consider_footprint=True),
        critics=[
            "OmniConstraintCritic",
            "MecanumCritic",
            "CostCritic",
            "GoalCritic",
            "GoalAngleCritic",
            "PathAlignCritic",
            "PathFollowCritic",
        ],
        MecanumCritic=dict(vx_max=1.0, vy_max=1.0, wz_max=math.pi / 2),
        CostCritic=dict(consider_footprint=True, cost_weight=3.81, near_goal_distance=0.3),
        GoalCritic=dict(cost_weight=9.0, threshold_to_consider=1.0),
        # At 0.30 m/s a half-turn at 0.52 rad/s needs 1.8 m. Stay below the 2 m path crop.
        GoalAngleCritic=dict(cost_weight=5.0, threshold_to_consider=1.8),
        PathFollowCritic=dict(cost_weight=6.0, threshold_to_consider=0.6),
        PathAlignCritic=dict(cost_weight=10.0, threshold_to_consider=0.4),
    )
    nodes = dict(
        map_server=dict(yaml_filename="/tmp/pen.yaml"),
        planner_server=dict(
            planner_plugins=["GridBased"],
            GridBased=dict(plugin="nav2_navfn_planner::NavfnPlanner", tolerance=0.01, allow_unknown=False),
        ),
        controller_server=dict(
            controller_frequency=CONTROLLER_HZ,
            min_y_velocity_threshold=0.001,
            controller_plugins=["FollowPath"],
            progress_checker_plugins=["progress"],
            goal_checker_plugins=["stopped"],
            path_handler_plugins=["PathHandler"],
            PathHandler=dict(plugin="nav2_controller::FeasiblePathHandler", reject_unit_path=False, prune_distance=2.0),
            progress=dict(
                plugin="nav2_controller::PoseProgressChecker",
                required_movement_radius=0.05,
                required_movement_angle=0.1,
                movement_time_allowance=8.0,
            ),
            stopped=dict(
                plugin="nav2_controller::StoppedGoalChecker",
                stateful=False,
                xy_goal_tolerance=0.032,
                yaw_goal_tolerance=0.04,
                trans_stopped_velocity=0.02,
                rot_stopped_velocity=0.025,
            ),
            FollowPath=controller,
        ),
        velocity_smoother=dict(
            smoothing_frequency=30.0,
            max_velocity=[0.30, 0.30, 0.52],
            min_velocity=[-0.30, -0.30, -0.52],
            max_accel=[0.30, 0.30, 0.4],
            max_decel=[-0.30, -0.30, -0.4],
            feedback="OPEN_LOOP",
            velocity_timeout=0.15,
        ),
        bt_navigator=dict(
            global_frame="map",
            robot_base_frame=BASE,
            navigators=["navigate_to_pose"],
            navigate_to_pose=dict(plugin="nav2_bt_navigator::NavigateToPoseNavigator"),
            default_nav_to_pose_bt_xml=TREE,
        ),
        lifecycle_manager=dict(autostart=True, node_names=list(SERVERS), bond_timeout=0.0),
    )
    config = {k: {"ros__parameters": dict(use_sim_time=True, **v)} for k, v in nodes.items()}
    for name in ("local_costmap", "global_costmap"):
        config[name] = {name: _costmap(name == "local_costmap", radius, radius_limit)}
    if local_outline is not None:
        config["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"] = str(local_outline)
    return config
