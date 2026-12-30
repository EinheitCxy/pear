"""Check the actual HEI CAD on sensor inputs. No station model or fixture IDs."""

import math

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.navigation.maps import Shelf
from examples.hei_rebot.robot.clearance import Clearance
from examples.hei_rebot.sim import DEFAULT_ARM_Q


def neutral():
    return np.r_[DEFAULT_ARM_Q, 0, DEFAULT_ARM_Q, 0, 0, 0, 0, -100.0]


def test_free_lift_and_jaw_closure():
    check = Clearance()
    start = neutral()
    end = start.copy()
    start[6] = start[13] = -4.5
    end[-1] = -600
    assert check.sweep(start, end) is None


@pytest.mark.parametrize("angle,width,height", [(0.0, 0.31, 0.5), (0.74, 2.7, 0.64), (-1.78, 6.0, 0.8)])
def test_deck_between_safe_endpoints_and_clear_of_finite_end(angle, width, height):
    from examples.hei_rebot.navigation.footprint import carriage_at_zero

    c, s = math.cos(angle), math.sin(angle)
    right = np.array([c, s])
    center = np.array([2.1, -0.5])
    shelf = Shelf("arbitrary", 7, (*center - width / 2 * right, height), angle, width, 0.22, 0.43)
    check = Clearance([shelf])
    start = neutral()
    start[-1] = 0
    end = start.copy()
    end[-1] = -700
    hull = carriage_at_zero()
    reach = hull[:, 0].max()
    pose = np.r_[center - (reach - 0.02) * np.array([-s, c]), angle + math.pi / 2]
    assert check.sweep(start, end, pose).startswith("shelf_collision")
    pose[:2] += (width / 2 + 1.5) * right
    assert check.sweep(start, end, pose) is None


def test_wrist_crossing_between_two_clear_poses_even_without_localization():
    check = Clearance()
    start, end = neutral(), neutral()
    start[7:13] = [-0.57, -2.22, -0.58, -0.85, 0.54, -1.13]
    end[7:13] = [-1.07, -1.19, -1.3, -0.03, 0.68, 1.04]
    assert not check._pairs(check._configuration(start, np.zeros(3)), False)
    assert not check._pairs(check._configuration(end, np.zeros(3)), False)
    assert check.sweep(start, end).startswith("self_collision")


def test_survey_supported_structure_does_not_fill_blind_gaps():
    from examples.hei_rebot.navigation.structures import structural_boxes

    points = np.array([[x, 0.102, z] for x in np.arange(0.0, 0.8, 0.01) if not 0.25 < x < 0.5 for z in (0.71, 1.1)])
    post = [[0.962, 0.321, z] for z in np.arange(0.08, 1.0, 0.01)]
    views = [np.vstack([points, post])] * 2
    assert not list(structural_boxes(views[:1]))
    boxes = list(structural_boxes(views))
    assert boxes

    def inside(p):
        return any((abs(np.subtract(p, center)) <= np.add(half, 1e-8)).all() for center, half, _ in boxes)

    assert inside([0.1, 0.102, 0.71]) and inside([0.54, 0.102, 1.1])
    assert inside([0.962, 0.321, 0.56])
    assert not inside([0.37, 0.102, 0.71])
    assert not inside([0.1, 0.102, 0.92])


@pytest.mark.parametrize("yaw", [0.34, math.pi / 4, -1.1])
def test_off_axis_rgbd_beam_requires_actual_support(yaw):
    from examples.hei_rebot.navigation.structures import structural_boxes

    u = np.arange(-0.30, 0.30, 0.008)
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    points = np.column_stack((u[:, None] * direction, np.full(len(u), 1.2)))
    boxes = list(structural_boxes([points, points + 0.0001]))
    assert any(abs(math.sin(angle - yaw)) < 0.01 and half[0] > 0.2 for _, half, angle in boxes)


def test_stopping_distance_uses_current_twist_even_when_reversing():
    check = Clearance([Shelf("end", 3, (0.373, 0.18, 1.07), 0, 0.08, 0.10, 0.4)])
    sample = neutral()
    assert not check.velocity(sample, np.zeros(3), (-0.015, 0, 0))
    sample[14] = 0.30
    assert check.velocity(sample, np.zeros(3), (-0.015, 0, 0)).startswith("shelf_collision")


def test_yaw_sweep_and_exit_from_registered_deck():
    check = Clearance([Shelf("edge", 4, (0.306, 0.20, 1.068), 0, 0.018, 0.06, 0.4)])
    p = neutral()
    start = np.array([0.0, 0.0, -0.5])
    assert not check._pairs(check._configuration(p, start), True)
    assert not check._pairs(check._configuration(p, -start), True)
    assert check.sweep(p, p, start, (0, 0, 1.0)).startswith("shelf_collision")
    assert check.sweep(p, p, start, (0, 0, -0.15)) is None
    assert check.sweep(p, p, None, (0, 0, 1.0)) is None


def test_gripper_moves_through_shelf_when_wrist_turn_and_closure_overlap():
    from examples.hei_rebot.restocking.motion import Motion, ramp

    # The outside of the open jaw can reach the edge while the motor is closing.
    check = Clearance([Shelf("edge", 1, (0.340, 0.247, 1.108), 0, 0.008, 0.006, 0.2)])
    measured = neutral()
    measured[13] = -4.5
    end = measured[7:13].copy()
    end[-1] = 1.4
    assert not check._pairs(check._configuration(measured, np.zeros(3)), True)
    motion = Motion("arm", ramp(measured[7:13], end, 150), 0, "move_arm")
    assert check.motions(measured, np.zeros(3), [motion], {"left": 1}, np.zeros(3))


def test_existing_contact_allows_retraction_but_not_deeper_or_crossing_another_level():
    # Offset both boards from the central camera support so it starts clear of the upper one.
    decks = [Shelf("A", i, (0.15, 0.06, z), 0, 0.08, 0.04, 0.20) for i, z in enumerate((0.5, 0.62))]
    check = Clearance(decks)
    measured = neutral()
    measured[-1] = -458.5
    pose = np.zeros(3)
    assert check._pairs(check._configuration(measured, pose), True)
    target = measured.copy()
    target[-1] = -470
    assert check.sweep(measured, target, pose).startswith("shelf_collision")
    target[-1] = -436
    assert check.sweep(measured, target, pose) is None
    target[-1] = -300
    assert check.sweep(measured, target, pose).startswith("shelf_collision")


def test_midpath_collision_cannot_be_skipped_by_returning_to_the_start():
    from examples.hei_rebot.restocking.motion import Motion

    check = Clearance()
    measured = neutral()
    blocked = [-1.21, -2.78, -2.41, -0.7, 0.49, 0.57]
    path = np.array([DEFAULT_ARM_Q, blocked, DEFAULT_ARM_Q])
    motion = Motion("arm", path, 0, "move_arm")
    assert check.motions(measured, None, [motion], {"left": 0}, np.zeros(3)).startswith("self_collision")


def test_unknown_coverage_warns_without_stating_that_the_robot_has_collided():
    from examples.hei_rebot.restocking.context import clearance_note

    lost = clearance_note({"localization": "unavailable", "pose": None})
    assert "unknown" in lost["text"] and "self" in lost["text"]
    empty = clearance_note({"pose": [0, 0, 0], "static_envelope_m": 0.4, "shelf_map": {"shelves": []}})
    assert "unknown" in empty["text"]
