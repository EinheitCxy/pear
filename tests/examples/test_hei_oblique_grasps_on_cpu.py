"""Measured-joint CAD proposals use only a calibrated camera and the public robot model."""

import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("hei_robot_mujoco_physics_scene")
from examples.hei_rebot.robot import grasps
from examples.hei_rebot.robot.arm_fk import reachable
from examples.hei_rebot.scenes.cola import Package

# Nominal front mount at zero lift, with both arms at finite encoder readings.
CAMERA = np.eye(4)
CAMERA[:3, :3] = Rotation.from_euler("ZX", [-90, -125], degrees=True).as_matrix()
CAMERA[:3, 3] = [0.1177, -0.0004, 1.3117]
MEASURED = [0, -0.6, -0.6, 0.6, 0, 0, -4.5] * 2 + [0.0] * 4
SIDE = dict(sku="REN2304-00381", bottom_xyz=[0.52, 0.0, 0.633], approach="side", yaw_rad=np.deg2rad(160))


def proposals(**changes):
    args = SIDE | changes
    original = grasps.propose_grasps(**args)
    before = deepcopy(original)
    result = grasps.augment_cad_grasps(original, request=args, measured=MEASURED, world_from_camera=CAMERA)
    assert original == before
    assert result["count"] == len(result["candidates"]) <= args.get("top_k", 3)
    json.dumps(result, allow_nan=False)
    return before["candidates"], result["candidates"]


def test_tilt_preserves_contact_and_uses_sequential_encoder_ik():
    original, options = proposals()
    horizontal, shallow, steep = options
    assert original[0].items() <= horizontal.items()
    assert horizontal["tilt_rad"] == 0
    for g, degrees in zip((shallow, steep), (25, 30), strict=True):
        assert g["approach"] == "side" and g["tilt_rad"] == pytest.approx(np.deg2rad(degrees))
        assert g["contact_xyz"] == horizontal["contact_xyz"] and g["width_m"] == horizontal["width_m"]
        assert g["nominal_ik_arms"] == ["right"]
        rot = Rotation.from_quat(g["quaternion_xyzw"])
        axis = rot.apply([0, 0, 1])
        np.testing.assert_allclose(g["closing_axis"], rot.apply([1, 0, 0]), atol=1e-10)
        assert g["closing_axis"][2] == pytest.approx(0)
        assert axis[2] < 0
        # tcp_offset_m is rounded to the nearest nanometre in the receipt.
        np.testing.assert_allclose(g["xyz"] + g["tcp_offset_m"] * axis, g["contact_xyz"], atol=5e-10)
        np.testing.assert_allclose(g["pre_xyz"] + 0.070 * axis, g["xyz"], atol=1e-10)
        assert reachable("right", MEASURED, CAMERA, g["pre_xyz"], g["xyz"], rot)
    assert steep["passed"] == shallow["passed"] == steep["total"] == 27


@pytest.mark.parametrize("changes", [{"approach": "top"}, {"approach": "auto"}, {"top_k": 1}])
def test_original_ranking_and_budget_stay_intact(changes):
    original, options = proposals(**changes)
    assert original and [{key: g[key] for key in ref} for g, ref in zip(options, original, strict=True)] == original
    assert all(isinstance(g["nominal_ik_arms"], list) for g in options)


def test_obstacle_and_unreachable_poses_do_not_add_a_tilt():
    original, options = proposals(bottom_xyz=[9, 9, 9])
    assert len(original) == len(options) == 1 and options[0]["nominal_ik_arms"] == []
    # A ceiling above the horizontal fingers obstructs the two elevated entries.
    _, options = proposals(obstacles=[[0.2, -0.3, 0.79, 0.8, 0.3, 0.9]])
    assert len(options) == 1 and options[0]["tilt_rad"] == 0
    empty = dict(status="completed", count=0, candidates=[])
    assert grasps.augment_cad_grasps(empty, request=SIDE, measured=MEASURED, world_from_camera=CAMERA) == empty


def test_each_side_orientation_checks_its_own_entry_when_horizontal_is_blocked(monkeypatch):
    # A narrow cylinder leaves space between the horizontal and tilted finger sweeps.
    monkeypatch.setitem(grasps.PRODUCTS, "cylinder", Package(0.256, 0.0285, 0.4, ((0, 1), (1, 1))))
    monkeypatch.setitem(SIDE, "sku", "cylinder")
    _, unobstructed = proposals()
    assert len(unobstructed) == 3
    low_lip = [0.47, 0.048, 0.74, 0.58, 0.070, 0.78]
    original, options = proposals(obstacles=[low_lip])
    assert not original and options == unobstructed[1:]
    assert proposals(obstacles=[low_lip], top_k=1)[1] == options[:1]
    ceiling = [0.2, -0.3, 0.79, 0.8, 0.3, 0.9]
    assert proposals(obstacles=[low_lip, ceiling])[1] == []


def test_body_band_support_and_force_are_checked_at_an_angle():
    low = Package(0.046, 0.028, 0.1, ((0, 1), (1, 1)))
    shoulder = Package(0.2, 0.035, 0.2, ((0, 0.6), (0.4, 0.8), (0.6, 0.8), (1, 1)))
    for item in (low, shoulder):
        assert grasps.candidates(item, "side")
        assert not grasps.candidates(item, "side", tilt_rad=np.deg2rad(30))
    cylinder = Package(0.2, 0.03, 0.4, ((0, 1), (1, 1)))
    assert not grasps.candidates(cylinder, "side", pad_limit_n=1.0, tilt_rad=np.deg2rad(25))
    wide = Package(0.2, 0.0345, 0.4, ((0, 1), (1, 1)))
    (grasp,) = grasps.candidates(wide, "side", tilt_rad=np.deg2rad(30))
    assert grasp.tcp_offset > 0.043
    assert grasp.passed == 9 and grasp.total == 27  # ±2 mm off centre exceeds the opening.
    rim = Package(0.2, 0.04, 0.3, ((0.0, 0.75), (0.75, 0.75), (0.76, 1.0), (1.0, 1.0)))
    assert grasps.candidates(rim, "side")
    assert not grasps.candidates(rim, "side", tilt_rad=np.deg2rad(30))


def test_coke_planner_is_horizontal_even_outside_the_order_agent():
    for mode in ("auto", "side"):
        args = dict(SIDE, sku="Coke375", approach=mode)
        result = grasps.propose_grasps(**args)
        assert len(result["candidates"]) == 2
        assert all(g["approach"] == "side" for g in result["candidates"])
        assert all(g["xyz"][2] == pytest.approx(g["pre_xyz"][2]) for g in result["candidates"])
        live = grasps.augment_cad_grasps(result, request=args, measured=MEASURED, world_from_camera=CAMERA)
        assert all(g["tilt_rad"] == 0 for g in live["candidates"])
    with pytest.raises(ValueError, match="horizontal"):
        grasps.propose_grasps("Coke375", [0, 0, 0], approach="top")
    assert grasps.propose_grasps("Coke375", [0, 0, 0], pad_limit_n=0.1)["count"] == 0


def test_live_candidate_fields_survive_the_cell_interpreter():
    from types import SimpleNamespace

    from examples.hei_rebot.backend import StudentControls
    from examples.hei_rebot.cells import Cells
    from examples.hei_rebot.restocking.context import _grasp_summary

    sim = SimpleNamespace(
        ticks=42,
        sku="Coke375",
        decisions=SimpleNamespace(),
        trajectory_history=None,
        restock_plan={"side": "left"},
        # Online CAD must not ask the simulation for actuator settings or grasp proposals.
    )

    def encoders_at(tick):
        assert tick == sim.ticks
        return MEASURED

    rig = SimpleNamespace(odometry=None, encoders_at=encoders_at, extrinsics=lambda _: CAMERA)
    student = StudentControls(sim, navigation=SimpleNamespace(sensors=rig))
    with pytest.raises(ValueError, match="Unknown package CAD"):
        student.propose_grasps(sku="cola", bottom_xyz=[0.5, 0, 0.65])
    cells = Cells(("propose_grasps",))
    cells.execute(
        'p = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.52, 0.0, 0.65], approach="side", yaw_rad=2.7925268)\n'
        'g = p["candidates"][0]\npre = g["pre_xyz"]',
        lambda tool, args: getattr(student, tool)(**args),
    )
    options = cells._locals["p"]["candidates"]
    assert cells._locals["pre"] == options[0]["pre_xyz"]
    summary = _grasp_summary(options)
    assert summary.count("contact_xyz") == 2
    assert "nominal_ik_arms" in summary and "tilt_rad 0.436" not in summary
    assert sorted(round(g["width_m"] * 1000) for g in options) == [32, 57]
    assert sorted(round((g["contact_xyz"][2] - 0.65) * 1000) for g in options) == [111, 196]
    for g in options:
        assert g["tilt_rad"] == 0 and g["approach"] == "side"
        np.testing.assert_allclose(g["closing_axis"], [np.cos(2.7925268), np.sin(2.7925268), 0], atol=1e-6)
    # The oblique fixture at 0.65 m is unreachable horizontally at this lift.
    assert not any(g["nominal_ik_arms"] for g in options)
    for approach in ("auto", "side"):
        args = dict(sku="Coke375", bottom_xyz=[0.52, 0, 0.85], approach=approach)
        options = student.propose_grasps(**args)["candidates"]
        assert options and any(g["nominal_ik_arms"] for g in options)
        for g in options:
            rot = Rotation.from_quat(g["quaternion_xyzw"])
            assert g["approach"] == "side" and abs(rot.as_matrix()[2, 2]) < 1e-8
            assert g["pre_xyz"][2] == pytest.approx(g["xyz"][2])
            assert g["contact_xyz"][2] == pytest.approx(g["xyz"][2])
            for side in g["nominal_ik_arms"]:
                assert reachable(side, MEASURED, CAMERA, g["pre_xyz"], g["xyz"], rot)
    with pytest.raises(ValueError, match="horizontal"):
        student.propose_grasps(**(args | {"approach": "top"}))


def test_retail_cad_uses_only_the_catalog_and_supplier_surfaces(monkeypatch):
    from pathlib import Path

    from examples.hei_rebot.perception import bottle
    from examples.hei_rebot.restocking import order

    allowed = {"catalog.csv", "pet.obj", "lid.obj", "cap.obj", "label.obj"}
    opened = set()
    original = Path.open

    def checked(path, *args, **kwargs):
        if "RetailMJCF 2" in path.parts:
            assert path.name in allowed, path.name
            opened.add(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked)
    order.catalog.cache_clear()
    order.envelope.cache_clear()
    task = order.work_order("Coke375")
    package = bottle.envelope("Coke375")
    assert package is grasps._product("Coke375")
    assert opened == allowed
    assert task["package_height_m"] == package.height == 0.2105
    assert task["max_diameter_mm"] == 2000 * package.radius
    assert package.mass == 0.398
    assert sum(grasp.approach == "side" for grasp in grasps.candidates(package, "auto")) == 1
    with pytest.raises(ValueError, match="Unknown package"):
        order.envelope("../Coke375")


def test_open_cad_shell_keeps_outer_edge_for_either_winding(tmp_path):
    from examples.hei_rebot.robot.retail_cad import _shell

    vertices = "v .01 0 0\nv .03 0 0\nv .03 0 .1\nv .01 0 .1\n"
    path = tmp_path / "label.obj"
    for faces in ("f 1 2 3\nf 1 3 4\n", "f 3 2 1\nf 4 3 1\n", "f 1 2 3\nf 4 3 1\n"):
        path.write_text(vertices + faces)
        radii = np.zeros(101)
        _shell(path, 0.1, radii)
        np.testing.assert_allclose(radii, 0.03)


def test_top_contacts_the_broad_cap_wall_instead_of_the_matching_narrow_ring():
    package = grasps._product("Coke375")
    heights, radii = np.asarray(package.profile).T * np.array([[package.height], [package.radius]])
    (top,) = grasps.candidates(package, "top")
    band = np.searchsorted(heights, top.height) - 1
    assert radii[band] == radii[band + 1] == top.width / 2
    assert top.height == pytest.approx(heights[band : band + 2].mean())
    assert heights[band + 1] - heights[band] > 0.006
    tip = top.tcp_offset - grasps.TIP
    assert tip < heights[band] - max(grasps.ERRORS)
    assert max(radii[heights > tip - max(grasps.ERRORS)]) <= top.width / 2
    assert top.passed == top.total == 27
