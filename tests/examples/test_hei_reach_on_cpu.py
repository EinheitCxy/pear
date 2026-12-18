import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_drive_conversion_and_current_saturation():
    from examples.hei_rebot.robot.gripper import Drive

    drive = Drive(imax_a=16, kt_output_nm_a=0.6, rack_efficiency=0.8)
    assert drive.command(0, -4.5, 0) == pytest.approx(0.8)
    assert drive.command(-4.5, 0, 0) == pytest.approx(-0.8)
    assert drive.command(0, -4.5, 10) == 0
    assert drive.pad_force(0.8) == pytest.approx(24)
    with pytest.raises(ValueError):
        Drive(rack_efficiency=1.01)
    with pytest.raises(TypeError):
        from examples.hei_rebot.reach import trial

        trial(assist=True)


def test_cad_probe_without_assistance():
    from examples.hei_rebot.reach import trial
    from examples.hei_rebot.retail import ASSETS

    if not all((ASSETS / f"{key}.jpg").is_file() for key in ("drinks", "pegboard")):
        pytest.skip("requires retail reference images")
    report, trace = trial(sku="cola")
    delta = np.abs(np.diff(trace[:, :5], axis=0))
    assert (delta[:, 1:] <= delta[:, :1] * [0.30, 0.30, np.pi / 6, 0.20] + 1e-8).all()
    assert report["min_fixture_clearance_m"] > 0
    assert np.max(np.abs(trace[:, 16])) <= report["gripper_drive"]["phase_limit_a"]
    stalled = trace[(trace[:, 16] == 1) & (trace[:, 4] == -0.65) & (trace[:, 15] == 2)]
    assert len(stalled) > 10
    np.testing.assert_allclose(
        np.median(stalled[:, 19:21], axis=0), report["gripper_drive"]["symmetric_pad_limit_n"], rtol=0.02
    )
    assert report["cad"] and not report["grasp_assist"]
    assert report["peak_external_force_n"] == 0
    assert report["object_mass_kg"] == pytest.approx(0.52)
    assert report["object"].startswith("hei_object_stock_cola_")
    assert report["max_lift_m"] > 0.005
    assert report["success"] == (report["lift_m"] >= 0.20 and report["contacts"] == 2)


def test_independent_bench_channels():
    from examples.hei_rebot.robot.fit_gripper import fit

    drive, errors = fit(16, [[0.2, 0.12, 6], [0.4, 0.24, 12], [0.8, 0.48, 24]])
    assert drive.kt_output_nm_a == pytest.approx(0.6)
    assert drive.rack_efficiency == pytest.approx(0.8)
    assert errors["pad_rmse_n"] < 1e-10
    with pytest.raises(ValueError):
        fit(16, [[0.2, 0.12, 20], [0.4, 0.24, 40], [0.8, 0.48, 80]])


def test_finger_cad_inward_face():
    import mujoco as mj

    from examples.hei_rebot.sim import tabletop_model

    m = tabletop_model()
    for arm in ("a_right", "b_left"):
        for finger, sign in zip("LR", (-1, 1), strict=True):
            pad = m.geom(f"{arm}_end_link_{finger}_finger_contact_pad")
            assert pad.type[0] == mj.mjtGeom.mjGEOM_MESH
            mesh = m.mesh(pad.dataid[0])
            mat = np.empty(9)
            mj.mju_quat2Mat(mat, pad.quat)
            vertices = m.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]] @ mat.reshape(3, 3).T + pad.pos
            face = vertices[sign * vertices[:, 0] > 0.01982]
            assert np.ptp(face[:, 1]) == pytest.approx(0.039214, abs=1e-5)
            assert face[:, 2].max() == pytest.approx(0.070909, abs=1e-5)
            assert face[:, 2].min() == pytest.approx(0.0061, abs=1e-5)


def test_contact_direction_and_tangential_velocity():
    from examples.hei_rebot.evaluation.contacts import components

    frame = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    n, t, slip = components(frame, np.array([4, 2, 0]), np.array([0.1, 0.0, 0.2]), False)
    np.testing.assert_allclose(n, [0, 0, 4])
    np.testing.assert_allclose(t, [-2, 0, 0])
    np.testing.assert_allclose(slip, [0.1, 0, 0])
