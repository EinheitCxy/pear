import json

import numpy as np
import pytest

from examples.hei_rebot.scenes.cola import PRODUCTS, Package


def test_cad_profile_keeps_face_boundaries_and_ignores_uv_and_normal_indices(tmp_path):
    from examples.hei_rebot.robot.retail_cad import _shell

    path = tmp_path / "label.obj"
    vertices = "v .03 0 0\nv .03 0 .1\nv .01 0 .1\nv .01 0 0\n"
    path.write_text(vertices + "f 1/5 2//7 3/8/9\nf 1 3 4")
    radii = np.zeros(101)
    _shell(path, 0.1, radii)
    np.testing.assert_allclose(radii, 0.03)
    for malformed in ("f 1 2 3 4\nf 1 2", "f 1 2.5 3", "f 1 /8 2 3", "f 0 2 3", "f -1 2 3", ""):
        path.write_text(vertices + malformed)
        with pytest.raises(ValueError):
            _shell(path, 0.1, radii.copy())


def test_grasp_nominal_bound_uses_the_supplied_pad_material():
    from dataclasses import replace

    from examples.hei_rebot.robot.grasps import candidates

    # 4.41 N requires mu >= 0.441 at 5 N on each pad.
    bottle = replace(PRODUCTS["cola"], mass=0.45, pad_friction=0.49)
    assert candidates(bottle, "side", pad_limit_n=5)
    assert not candidates(replace(bottle, pad_friction=0.4), "side", pad_limit_n=5)


def test_geometry_uses_first_contact_and_opposing_surfaces():
    from examples.hei_rebot.robot.grasps import candidates

    cone = Package(0.17, 0.032, 0.3, ((0.0, 1.0), (1.0, 0.5)))
    assert not candidates(cone, "auto")
    assert not candidates(PRODUCTS["jug"], "side")
    neck = candidates(PRODUCTS["cola"], "top")[0]
    assert 0.200 <= neck.height <= 0.203
    assert neck.width == pytest.approx(2 * 0.54 * 0.031)
    middle = candidates(PRODUCTS["cola"], "side")[0]
    assert 0.10 < middle.height < 0.14
    assert middle.width == pytest.approx(0.062)
    for product in PRODUCTS.values():
        for g in candidates(product, "auto"):
            assert 0 < g.width < 0.072
            assert 0 < g.height < product.height
            assert 0 < g.passed <= g.total


def test_ari_readonly_and_composition():
    pytest.importorskip("hei_robot_mujoco_physics_scene")
    from examples.hei_rebot.agent import Agent
    from examples.hei_rebot.sim import Station

    sim = Station("left")
    agent = Agent(sim)
    assert "propose_grasps" in agent.cells.tools
    assert "execute_grasp" not in agent.cells.tools
    before = sim.data.qpos.copy()
    agent.execute("""p=robo.propose_grasps(sku="cola",bottom_xyz=[0.60,0.31,0.64],approach="top",top_k=1)
g=p["candidates"][0]""")
    g = agent.cells._locals["g"]
    assert not agent.bridge.ledger.records[-1].stateful
    assert sim.ticks == 0
    np.testing.assert_array_equal(sim.data.qpos, before)
    assert g["xyz"][2] > g["contact_xyz"][2]
    json.dumps(g, allow_nan=False)
    for bad in ({"top_k": 4}, {"top_k": True}, {"sku": "missing"}, {"yaw_rad": float("nan")}, {"bottom_xyz": [0, 0]}):
        with pytest.raises(ValueError):
            agent.bridge.call("propose_grasps", dict(sku="cola", bottom_xyz=[0.0, 0.0, 0.0]) | bad)
    assert sim.ticks == 0
    agent.execute('r=robo.move_pose(arm="left",xyz=g["xyz"],quaternion_xyzw=g["quaternion_xyzw"])')
    assert agent.cells._locals["r"]["status"] == "completed"
    sim.close()


def test_force_margin_and_first_contact_rejections():
    from examples.hei_rebot.robot.grasps import candidates

    # Stable-looking flat walls still need adequate opening and friction.
    cylinder = ((0.0, 1.0), (1.0, 1.0))
    assert not candidates(Package(0.2, 0.034, 10.0, cylinder), "auto")
    assert not candidates(Package(0.2, 0.037, 0.3, cylinder), "auto")
    blocked = Package(0.2, 0.04, 0.3, ((0.0, 0.75), (0.94, 0.75), (0.97, 1.0), (1.0, 1.0)))
    assert not candidates(blocked, "top")
    assert candidates(blocked, "side")


def test_pose_frame_and_clearance():
    from examples.hei_rebot.robot.grasps import propose_grasps

    p = propose_grasps("redcan", [0.5, 0.2, 0.4], approach="top")
    assert p["candidates"][0]["pre_xyz"][2] - 0.059 > 0.52
    g = propose_grasps("cola", [0.5, 0.2, 0.4], approach="side", yaw_rad=np.pi / 2)["candidates"][0]
    assert g["pre_xyz"][0] < g["xyz"][0] < 0.5
    assert g["xyz"][1] == pytest.approx(0.2)
    assert g["contact_xyz"][2] == pytest.approx(0.52208)


def test_visible_wall_blocks_can_but_not_tall_bottle():
    from examples.hei_rebot.robot.grasps import propose_grasps

    carton = [[-0.06, -0.3, 0.0, -0.044, 0.3, 0.16]]
    args = dict(bottom_xyz=[-0.0076, 0.0, 0.008], approach="top", obstacles=carton)
    assert propose_grasps("redcan", **args)["count"] == 0
    assert propose_grasps("cola", **args)["count"] >= 1
    with pytest.raises(ValueError):
        propose_grasps("cola", [0, 0, 0], obstacles=[[1, 1, 1, 0, 0, 0]])
