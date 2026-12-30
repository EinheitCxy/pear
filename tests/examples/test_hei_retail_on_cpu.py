from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.5.0")
physics = pytest.importorskip("hei_robot_mujoco_physics_scene")


@pytest.mark.parametrize("layout", ["drinks", "pegboard", "restock", "fallen", "occluded", "sparse"])
def test_robot_and_retail(layout):
    from examples.hei_rebot.retail import URDF, audit, build

    assets = Path(__file__).resolve().parents[3] / "_assets/datasets/hei-retail"
    if not all((assets / f"{name}.jpg").is_file() for name in ("drinks", "pegboard")):
        pytest.skip("requires local retail photos")
    m = build(layout, assets)
    ref = physics.build_physics_mujoco_model(URDF)
    assert audit(m, ref)["actuators"] == 17
    assert all(m.body(i).name != "hei_table" for i in range(m.nbody))
    assert m.njnt > ref.njnt
    assert m.mesh("cola_section_0").id >= 0
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    assert np.isfinite(data.qpos).all()
    inventory = [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("hei_object_stock_")]
    assert len(inventory) == 30 and len({n.split("_")[3] for n in inventory}) == 8
    if layout == "drinks":
        facing = [
            data.xpos[i, 0]
            for i in range(m.nbody)
            if m.body(i).name.startswith("hei_object_") and m.body(i).name not in inventory
        ]
        offsets, counts = np.unique(np.round(facing, 3), return_counts=True)
        np.testing.assert_allclose(offsets, [0.574, 0.696, 0.818])
        assert counts.tolist() == [99, 99, 99]
    m.jnt_range[m.joint("lift_joint").id, 0] += 0.01
    with pytest.raises(ValueError, match="lift_joint"):
        audit(m, ref)


def test_retail_mjcf_packages():
    from examples.hei_rebot.robot.grasps import propose_grasps
    from examples.hei_rebot.scenes.retail_mjcf import ROOT, attach, catalog

    if not ROOT.is_dir():
        pytest.skip("requires RetailMJCF 2")
    spec = mj.MjSpec()
    placements = [(sku, f"hei_object_stock_{sku}_{i}", i * 0.2, 0, 0) for i, sku in enumerate(catalog())]
    placements.append(("Coke375", "hei_object_repeat", -0.2, 0, 0))
    attach(spec, placements)
    model = spec.compile()
    assert model.njnt == 12
    expected_meshes = 0
    for sku, name, *_ in placements[:-1]:
        body = model.body(name)
        original = mj.MjModel.from_xml_path(str(ROOT / sku / "bottle.xml"))
        expected_meshes += original.nmesh
        np.testing.assert_allclose(body.mass, original.body(1).mass)
        np.testing.assert_allclose(body.inertia, original.body(1).inertia)
        np.testing.assert_allclose(body.ipos + [0, 0, catalog()[sku] / 2], original.body(1).ipos)
        ids = model.geom_bodyid == body.id
        assert np.count_nonzero(model.geom_contype[ids]) == 32
        assert not model.geom_contype[ids & (model.geom_group == 2)].any()
        result = propose_grasps(sku, [0, 0, 0], approach="side" if sku == "Coke375" else "top")
        assert result["count"] > 0
        assert 0 < result["candidates"][0]["contact_xyz"][2] < catalog()[sku]
    assert model.nmesh == expected_meshes
