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
