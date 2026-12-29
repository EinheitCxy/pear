import json

import numpy as np
import pytest


def _visible_bottle():
    """Visible half of a Coke375 body and its top disk, in metres above its base."""
    x, y = np.mgrid[-14:15:2, -14:15:2]
    disk = x**2 + y**2 <= 14**2
    cap = np.column_stack((x[disk], y[disk], np.full(disk.sum(), 210.5)))
    a, z = np.meshgrid(np.linspace(-1.4, 1.4, 21), np.linspace(38, 145, 24))
    side = np.stack((27.5 * np.cos(a), 27.5 * np.sin(a), z), axis=-1).reshape(-1, 3)
    return cap / 1000, side / 1000


def test_estimate_axis_and_base_even_with_only_front_half_visible():
    from examples.hei_rebot.perception.bottle import fit_upright

    cloud = np.vstack(_visible_bottle()) + [0.46, -0.17, 0.93]
    cloud += np.random.default_rng(3).normal(0, 0.0002, cloud.shape)
    fit = fit_upright(cloud, "Coke375")
    assert fit["bottom_xyz"] == pytest.approx([0.46, -0.17, 0.93], abs=0.001)
    assert fit["center_xyz"] == pytest.approx([0.46, -0.17, 1.03525], abs=0.001)
    assert 0 <= fit["fit_residual_mm"] < 5
    json.dumps(fit, allow_nan=False)


def test_insufficient_shape_evidence_does_not_produce_a_grasp_point():
    from examples.hei_rebot.perception.bottle import fit_upright

    cap, side = _visible_bottle()
    bottle = np.vstack((cap, side))
    floor = bottle * [1, 1, 0]
    for cloud in (cap[:0], cap, side, floor, bottle[:, [2, 1, 0]], bottle * [1, 1, -1]):
        assert fit_upright(cloud, "Coke375") is None


def test_reject_inconsistent_body_even_when_the_cap_is_visible():
    from examples.hei_rebot.perception.bottle import fit_upright

    cap, side = _visible_bottle()
    bottle = np.vstack((cap, side))
    assert fit_upright(bottle, "REN2303-00395") is None
    # A thin vertical strip at the expected radius is ambiguous without curvature.
    strip = side[np.abs(side[:, 1]) < 0.006]
    assert fit_upright(np.vstack((cap, strip)), "Coke375") is None
    assert fit_upright(np.vstack((bottle, side + [0.08, 0, 0])), "Coke375") is None
    assert fit_upright(np.vstack((bottle, bottle + [0.08, 0, 0])), "Coke375") is None


def test_off_profile_points_cannot_supply_the_missing_wall_height():
    from examples.hei_rebot.perception.bottle import fit_upright

    cap, side = _visible_bottle()
    ring = side[:21]
    noise = side[-4:] + [0.08, 0, 0]
    for cloud in (np.vstack((cap, ring)), np.vstack((cap, ring, noise))):
        patch = fit_upright(cloud, "Coke375", include_patch=True)
        assert set(patch) == {"cap_patch_xyz"}


def test_an_isolated_high_pixel_does_not_hide_a_sparse_cap():
    from examples.hei_rebot.perception.bottle import fit_upright

    cap, side = _visible_bottle()
    sparse = np.vstack((cap[::4], side[::12]))
    baseline = fit_upright(sparse, "Coke375")
    assert baseline["bottom_xyz"] == pytest.approx([0, 0, 0], abs=0.001)
    noisy = np.vstack((sparse, [0, 0, 0.2205]))
    assert fit_upright(noisy, "Coke375") == baseline


def test_cap_alone_gives_a_surface_without_an_axis_or_bottom():
    from examples.hei_rebot.perception.bottle import fit_upright

    cap, side = _visible_bottle()
    partial = fit_upright(cap + [0.022, -0.556, 0.008], "Coke375", include_patch=True)
    assert set(partial) == {"cap_patch_xyz"}
    assert partial["cap_patch_xyz"] == pytest.approx([0.022, -0.556, 0.2185])
    for points in (side, cap[:9], np.vstack((cap, cap + [0.08, 0, 0]))):
        assert fit_upright(points, "Coke375", include_patch=True) is None
    complete = fit_upright(np.vstack((cap, side)), "Coke375", include_patch=True)
    assert complete["bottom_xyz"] == pytest.approx([0, 0, 0], abs=0.001)
    assert "cap_patch_xyz" not in complete
