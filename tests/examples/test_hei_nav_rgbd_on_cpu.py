"""A textured vertical wall with analytic RGB-D, separate camera positions and an alias."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from examples.hei_rebot.navigation._rgbd import Exposure, Survey
from examples.hei_rebot.navigation.maps import StaticMap


@pytest.fixture(scope="module")
def grid():
    return StaticMap("shop", "survey", (-2.0, -2.0, 0.0), 0.1, np.zeros((40, 40), np.int8))


@pytest.fixture(scope="module")
def wall():
    texture = np.random.default_rng(17).integers(0, 256, (960, 960), dtype=np.uint8)
    v, u = np.mgrid[:300, :400]
    k = np.array([[320.0, 0, 200.0], [0, 320.0, 150.0], [0, 0, 1.0]])

    def render(pose, height=1.1):
        # Intersect optical rays with the wall at map x=2 m. Camera forward is chassis +X.
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        right = (u + 0.5 - 200) / 320
        down = (v + 0.5 - 150) / 320
        depth = (2 - x) / (c + s * right)
        lateral = y + (s - c * right) * depth
        z = height - down * depth
        grey = cv2.remap(texture, (480 - 160 * lateral).astype("f"), (600 - 160 * z).astype("f"), cv2.INTER_LINEAR)
        extrinsic = np.array([[0.0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, height], [0, 0, 0, 1]])
        return Exposure(cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB), depth.astype("f"), k, extrinsic, np.zeros_like(u, bool))

    return render


def views(wall, shift=0.0):
    return [("front", (0.0, y + shift, 0.0), wall((0.0, y, 0.0))) for y in [-0.1, 0.1]]


def depths(wall):
    return [("depth", p, wall(p, 1.02)) for p in ((0.05, -0.08, 0.0), (0.05, 0.09, 0.0))]


@pytest.fixture(scope="module")
def survey(grid, wall):
    return Survey.build(grid, views(wall), depths(wall))


def test_independent_pose_from_single_exposure(wall, survey):
    pose = (0.036, 0.017, 0.032)
    fix = survey.locate(wall(pose, 0.95))
    assert fix.reason is None and fix.supported == 2
    assert math.dist(fix.pose[:2], pose[:2]) < 0.02
    assert abs(fix.pose[2] - pose[2]) < 0.025
    assert fix.baseline_m == pytest.approx(0.2)


def test_exposure_cannot_carry_world_or_history(wall):
    a = wall((0, 0, 0))
    assert set(a.__slots__) == {"rgb", "depth_m", "K", "base_from_camera", "mask"}
    with pytest.raises(TypeError):
        replace(a, world_from_camera=np.eye(4))


@pytest.mark.parametrize("missing", ["depth", "mask", "texture"])
def test_unusable_view_never_reuses_prior_fix(wall, survey, missing):
    q = wall((0, 0, 0))
    assert survey.locate(q).pose is not None
    invalid = {
        "depth": dict(depth_m=np.full_like(q.depth_m, np.nan)),
        "mask": dict(mask=~q.mask),
        "texture": dict(rgb=np.zeros_like(q.rgb)),
    }
    answer = survey.locate(replace(q, **invalid[missing]))
    assert answer.pose is None and answer.reason == "insufficient_views"


def test_competing_hypotheses_or_no_independent_support(grid, wall):
    f = views(wall)
    d = depths(wall)
    q = wall((0, 0, 0))
    same_place = Survey.build(grid, [f[0], f[0]], d).locate(q)
    assert same_place.pose is None and same_place.reason == "reference_baseline"
    assert Survey.build(grid, f, [d[0], d[0]]).locate(q).pose is None
    alias = Survey.build(grid, f + views(wall, 0.35), d).locate(q)
    assert alias.pose is None and alias.reason == "conflicting_views"


def test_unknown_map_never_counts_as_support(grid, wall):
    unknown = replace(grid, _grid=np.full_like(grid._grid, -1))
    assert Survey.build(unknown, views(wall), depths(wall)).locate(wall((0, 0, 0))).pose is None


def test_shape_calibration_and_extrinsic_must_match(survey, wall):
    q = wall((0, 0, 0))
    skew = q.K.copy()
    skew[0, 0] += 1
    for changes in (
        dict(mask=q.mask[1:]),
        dict(mask=q.mask.astype(np.uint8)),
        dict(K=skew),
        dict(base_from_camera=np.diag([-1.0, 1.0, 1.0, 1.0])),
        dict(depth_m=q.depth_m[:, 1:]),
    ):
        with pytest.raises(ValueError):
            survey.locate(replace(q, **changes))


def test_archive_binds_full_static_map(tmp_path, grid, wall, survey):
    path = tmp_path / "survey.npz"
    survey.save(path)
    restored = Survey.load(path, grid)
    q = wall((0.02, 0.01, 0.01))
    assert restored.locate(q) == survey.locate(q)
    for wrong in (
        dict(name="similar"),
        dict(revision="day2"),
        dict(origin=(-1.0, -2.0, 0.0)),
        dict(resolution=0.12),
        dict(_grid=np.full_like(grid._grid, 100)),
        dict(_ros_resolution=np.float32(0.1)),
    ):
        with pytest.raises(ValueError, match="map"):
            Survey.load(path, replace(grid, **wrong))


def test_incomplete_or_misaligned_archive(tmp_path, grid, survey):
    source = tmp_path / "survey.npz"
    path = tmp_path / "broken.npz"
    survey.save(source)
    with np.load(source, allow_pickle=False) as f:
        fields = dict(f)
    for key, bad in (
        ("feature_runs", fields["depth_runs"]),
        ("descriptors", fields["descriptors"][:-1]),
        ("lengths", np.array([20, 20])),
        ("K", np.diag([-1.0, 1.0, 1.0])),
        ("bases", np.zeros((2, 4, 4))),
        ("poses", np.full((2, 3), np.nan)),
        ("depths", fields["depths"][:0]),
        ("depths", np.full_like(fields["depths"], -1)),
    ):
        np.savez(path, **(fields | {key: bad}))
        with pytest.raises(ValueError):
            Survey.load(path, grid)
    fields.pop("poses")
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        Survey.load(path, grid)


def test_survey_without_independent_measurements(grid, wall):
    with pytest.raises(ValueError, match="independent depth"):
        Survey.build(grid, views(wall), [])
    with pytest.raises(ValueError, match="survey pose"):
        Survey.build(grid, [("front", (np.nan, 0.0, 0.0), wall((0.0, 0.0, 0.0)))], depths(wall))


def test_local_occluder_cannot_select_an_alias(grid, wall):
    survey = Survey.build(grid, views(wall) + views(wall, 0.5), depths(wall))
    visible = wall((0.0, 0.0, 0.0))
    visible.depth_m[:, :100] = 1.0
    visible.rgb[:, :100] = 63
    fix = survey.locate(visible)
    assert fix.pose is None and fix.reason == "conflicting_views"


def test_hei_lift_moves_camera_up_not_along_chassis(survey, wall):
    shot = wall((0.0, 0.0, 0.0))
    moved = shot.base_from_camera.copy()
    moved[0, 3] += 0.25
    with pytest.raises(ValueError, match="mount"):
        survey.locate(replace(shot, base_from_camera=moved))


def test_reference_cannot_be_its_own_depth_witness(grid, wall):
    shared = views(wall)
    with pytest.raises(ValueError, match="independent"):
        Survey.build(grid, shared, shared)


def test_reference_calibration_is_a_snapshot(grid, wall):
    d = depths(wall)
    bank = Survey.build(grid, views(wall), d)
    q = wall((0, 0, 0))
    first = bank.locate(q)
    d[0][2].base_from_camera[0, 3] = 0.4
    assert bank.locate(q) == first


def test_broken_run_list_does_not_become_character_ids(tmp_path, grid, survey):
    path = tmp_path / "correct.npz"
    survey.save(path)
    with np.load(path, allow_pickle=False) as f:
        source = dict(f)
    for i, bad in enumerate([np.array("bad"), np.array([["x"]]), np.array([4])]):
        file = tmp_path / f"bad{i}.npz"
        np.savez(file, **(source | {"feature_runs": bad}))
        with pytest.raises(ValueError, match="passes"):
            Survey.load(file, grid)


def test_directional_depth_evidence():
    from examples.hei_rebot.navigation._rgbd import _classify

    poses = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)]

    def verdict(a, b, c, d):
        return _classify([(p, a, b, c, d) for p in poses])

    assert verdict(150, 0, 150, 0) == "supported"
    assert verdict(149, 0, 150, 0) == "insufficient"
    assert verdict(500, 0, 0, 21) == "insufficient"
    assert verdict(0, 0, 500, 0) == "insufficient"
    assert verdict(500, 0, 150, 12) == "insufficient"
    assert verdict(190, 10, 500, 0) == "supported"
    assert verdict(100, 50, 150, 0) == "insufficient"
    assert verdict(150, 0, 100, 50) == "insufficient"
    assert verdict(100, 50, 100, 50) == "contradicted"


def test_ten_centimetre_baseline_is_invariant_to_map_translation(grid, wall):
    from examples.hei_rebot.navigation._rgbd import _classify, _Match

    good = (300, 0, 300, 0)
    bad = (0, 300, 0, 300)
    for a, b in ((0.0, 0.1), (0.2, 0.3), (-0.3, -0.2), (8.1, 8.2)):
        pair = [(0.05, a), (0.05, b)]
        assert _classify([(p, *good) for p in pair]) == "supported"
        assert _classify([(p, *bad) for p in pair]) == "contradicted"
    assert _classify([((0, y), *good) for y in (0.2, 0.29999999)]) == "insufficient"

    scene = Survey.build(grid, views(wall), depths(wall))
    support = [_Match((0, 0, 0), (0, y), 100, 0.0) for y in (0.2, 0.3)]
    assert scene._resolve(300, support, ["supported"] * 2).pose is not None
    aliases = [_Match((0, 0.5, 0), (0, y), 80, 0.0) for y in (0.2, 0.3)]
    fix = scene._resolve(300, support + aliases, ["supported"] * 2 + ["contradicted"] * 2)
    assert fix.reason == "conflicting_views"


def test_contradictory_wall_pair_at_exact_minimum_separation(grid, wall):
    changed = []
    for y in (0.2, 0.3):
        pose = (0.05, y, 0.0)
        frame = wall(pose, 1.02)
        frame.depth_m[:, :200] += 0.25
        frame.depth_m[:, 200:] -= 0.25
        changed.append(("depth", pose, frame))
    scene = Survey.build(grid, views(wall), depths(wall) + changed)
    assert scene.locate(wall((0, 0, 0))).pose is None


def test_changed_foregrounds_cannot_select_the_other_aisle(grid, wall):
    changed = depths(wall)
    for _, _, frame in changed:
        frame.depth_m[:, 320:] = 1.0
        frame.rgb[:, 320:] = 63
    scene = Survey.build(grid, views(wall) + views(wall, 0.65), changed)
    query = wall((0.0, 0.0, 0.0))
    query.depth_m[:, :80] = 1.0
    query.rgb[:, :80] = 63
    answer = scene.locate(query)
    assert answer.pose is None and answer.reason == "conflicting_views"


def test_depth_pass_does_not_reuse_feature_exposure_under_a_new_name(grid, wall):
    frames = views(wall)
    renamed = [("depth", p, exposure) for _, p, exposure in frames]
    with pytest.raises(ValueError, match="independent"):
        Survey.build(grid, frames, renamed)


def test_relative_motion_recovers_body_displacement_without_a_map(wall):
    from examples.hei_rebot.navigation._rgbd import relative_motion

    a = (0.045, 0.05, -0.05)
    b = (0.075, -0.04, 0.02)
    first, second = wall(a), wall(b)
    originals = first.depth_m.copy(), second.depth_m.copy()
    delta = relative_motion(first, second)
    c, s = math.cos(a[2]), math.sin(a[2])
    x, y = b[0] - a[0], b[1] - a[1]
    assert delta.reason is None
    assert delta.pose == pytest.approx((c * x + s * y, -s * x + c * y, b[2] - a[2]), abs=0.003)
    assert delta.distinct >= 20 and delta.coherent >= 300
    np.testing.assert_array_equal(first.depth_m, originals[0])
    np.testing.assert_array_equal(second.depth_m, originals[1])
    assert relative_motion(first, first).pose == pytest.approx((0, 0, 0), abs=1e-5)
    masked = replace(second, mask=np.ones_like(second.mask))
    assert relative_motion(first, masked).reason == "too_few_features"
    assert relative_motion(first, replace(second, rgb=np.zeros_like(second.rgb))).pose is None
    assert relative_motion(first, None).reason == "missing_rgbd"


def test_midpoint_must_verify_both_links_and_the_full_cycle_and_depth(wall, monkeypatch):
    from examples.hei_rebot.navigation import _rgbd

    front = wall((0, 0, 0))
    p, q = (0.1, 0, math.pi / 2), (0.2, 0, 0)
    pi, qi = (0, 0.1, -math.pi / 2), (-0.2, 0, 0)

    def solve(poses, depth=((500, 0),) * 8, via=(front,)):
        pairs = iter(None if a is None else _rgbd._Match(a, (0, 0), 55, 1.0) for a in poses)
        pixels = iter(depth)
        monkeypatch.setattr(_rgbd, "_align", lambda *args: next(pairs))
        monkeypatch.setattr(_rgbd, "_project", lambda *args: next(pixels))
        return _rgbd.relative_motion(front, front, intermediate=via)

    pair = [None, None, p, pi, q, qi]
    result = solve(pair)
    assert result.pose == pytest.approx((0.1, 0.2, math.pi / 2))
    assert result.segments == 2
    triple = [*pair, q, qi]
    result = solve(triple, via=(front, front))
    assert result.segments == 3 and result.pose == pytest.approx((0.1, 0.4, math.pi / 2))
    assert solve(triple, [(500, 0)] * 6 + [(149, 0)] * 2, via=(front, front)).reason == "insufficient_coverage"
    assert solve(triple, [(500, 0)] * 2 + [(500, 120)] * 2, via=(front, front)).reason == "disputed_depth"
    assert solve(triple, via=(None, front)).reason == "missing_rgbd"
    assert solve([p, pi]).segments == 1
    assert solve([p, q]).reason == "cycle_mismatch"
    # Zero closure error at one origin can still leave the other 15 mm apart.
    fwd, rev = (1.5, 0, 0), (-1.5, 0, 0.01)
    assert solve([fwd, rev]).reason == solve([rev, fwd]).reason == "cycle_mismatch"
    half = (0.75, 0, 0)
    assert solve([half, (-0.75, 0, 0.01)]).pose == half
    links = [None, None, half, (-0.75, 0, 0.01), half, (-0.75, 0, 0)]
    assert solve(links).reason == "cycle_mismatch"
    assert solve([None, None, p, pi, q, None]).pose is None
    assert solve(pair, [(500, 0)] * 4 + [(500, 70)] * 2).reason == "disputed_depth"
    # Independent 8 mm errors on each link pass separately but exceed the 12 mm full-cycle limit.
    assert solve([None, None, p, (0.008, 0.1, -math.pi / 2), q, (-0.192, 0, 0)]).reason == "cycle_mismatch"


def test_reverse_match_and_depth_are_required_for_visual_corrections(wall, monkeypatch):
    from examples.hei_rebot.navigation import _rgbd

    exposure = wall((0, 0, 0))
    match = _rgbd._Match((0.12, 0, 0), (0, 0), 100, 1.0)
    monkeypatch.setattr(_rgbd, "_align", lambda *args: match)
    assert _rgbd.relative_motion(exposure, exposure).reason == "cycle_mismatch"
    match = replace(match, pose=(0.0, 0.0, 0.0))
    monkeypatch.setattr(_rgbd, "_project", lambda *args: (149, 0))
    assert _rgbd.relative_motion(exposure, exposure).reason == "insufficient_coverage"
    monkeypatch.setattr(_rgbd, "_project", lambda *args: (100, 10))
    assert _rgbd.relative_motion(exposure, exposure).reason == "insufficient_coverage"
    monkeypatch.setattr(_rgbd, "_project", lambda *args: (100, 400))
    assert _rgbd.relative_motion(exposure, exposure).reason == "disputed_depth"
    monkeypatch.setattr(_rgbd, "_project", lambda *args: (400, 40))
    result = _rgbd.relative_motion(exposure, exposure)
    assert result.pose is None and result.reason == "disputed_depth"
    counts = iter([(1200, 0), (150, 12)])
    monkeypatch.setattr(_rgbd, "_project", lambda *args: next(counts))
    assert _rgbd.relative_motion(exposure, exposure).reason == "disputed_depth"


def test_archive_binds_decks_and_rejects_unbound_references(tmp_path, grid, wall):
    from examples.hei_rebot.navigation.maps import Shelf

    shelf = Shelf("east", 2, (0.7, 0.5, 0.53), -math.pi / 2, 0.8, 0.3, 0.4)
    bank = Survey.build(grid, views(wall), depths(wall), shelves=[shelf])
    path = tmp_path / "survey.npz"
    bank.save(path)
    assert Survey.load(path, grid).shelves == (shelf,)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    del data["shelves"]
    unbound = tmp_path / "unbound.npz"
    np.savez(unbound, **data)
    with pytest.raises(ValueError, match="Incomplete"):
        Survey.load(unbound, grid)


@pytest.mark.parametrize("reverse", [None, (0.013, 0, 0), (0, 0, -0.013)])
def test_survey_requires_consistent_reverse_alignment(wall, survey, monkeypatch, reverse):
    from examples.hei_rebot.navigation import _rgbd

    def align(query, ref, matcher):
        # Both feature references support the same forward pose. Reverse matching is ambiguous.
        if any(ref is r for r in survey.references):
            return _rgbd._Match((0.0, 0.0, 0.0), ref.origin, 80, 1.0)
        return None if reverse is None else _rgbd._Match(reverse, ref.origin, 80, 1.0)

    monkeypatch.setattr(_rgbd, "_align", align)
    result = survey.locate(wall((0, 0, 0)))
    assert result.pose is None and result.reason == "insufficient_views"
    assert result.candidates == 0


def test_survey_inverts_reverse_pose_at_chassis_origin_and_wraps_yaw(wall, survey, monkeypatch):
    from examples.hei_rebot.navigation import _rgbd

    def align(query, ref, matcher):
        if any(ref is r for r in survey.references):
            return _rgbd._Match((0.45, 0.25, math.pi - 0.004), ref.origin, 80, 1.0)
        yaw = math.pi - 0.004
        translation = -_rgbd._rotation(yaw) @ np.array([0.454, 0.254])
        return _rgbd._Match((*translation, yaw), ref.origin, 75, 1.0)

    monkeypatch.setattr(_rgbd, "_align", align)
    monkeypatch.setattr(_rgbd, "_depth_check", lambda *args: "supported")
    result = survey.locate(wall((0, 0, 0)))
    assert result.supported == 2
    assert result.pose[:2] == pytest.approx((0.452, 0.252))
    assert abs(result.pose[2]) == pytest.approx(math.pi)


def test_surface_refinement_uses_both_faces_and_preserves_competing_poses(wall):
    from examples.hei_rebot.navigation import _rgbd as rgbd

    exposure = wall((0, 0, 0))
    # Two oblique vertical panels meet ahead. Both normals constrain chassis yaw and translation.
    _, u = np.indices(exposure.depth_m.shape)
    right = (u + 0.5 - exposure.K[0, 2]) / exposure.K[0, 0]
    depth = 1.6 / (1 + 0.7 * abs(right))
    image = replace(exposure, depth_m=depth.astype("f")).image()
    for dx, dy, yaw in ((0.26, -0.42, -0.4), (1.43, 0.25, math.pi - 0.004)):
        camera = rgbd._transform((dx, dy, yaw)) @ image.base
        points = image.xyz @ camera[:3, :3].T + camera[:3, 3]
        # Occluded background and the floor should not drive the local fit.
        points = np.vstack([points, points + [0.2, 0.0, 0.0], points * [1, 1, 0]])
        initial = (dx - 0.006, dy + 0.008, math.remainder(yaw + 0.009, math.tau))
        result = rgbd._surface_pose(image, points, initial)
        assert math.dist(result[:2], (dx, dy)) < 0.001
        assert abs(math.remainder(result[2] - yaw, math.tau)) < 0.001
        assert rgbd._same_location(result, initial)


def test_unobservable_surface_keeps_the_rival_for_independent_checks(wall):
    from examples.hei_rebot.navigation import _rgbd as rgbd

    exposure = wall((0, 0, 0))
    image = exposure.image()
    points = image.xyz @ image.base[:3, :3].T + image.base[:3, 3]
    guess = (0.004, 0.003, 0.005)
    # A single wall cannot measure translation along the shelf.
    assert rgbd._surface_pose(image, points, guess) == guess
    assert rgbd._surface_pose(image, points[:10], guess) == guess
    missing = replace(exposure, mask=np.ones_like(exposure.mask)).image()
    assert rgbd._surface_pose(missing, points, guess) == guess


def test_refine_all_matches_against_same_feature_surface_without_borrowing_depth_witnesses(grid, wall, monkeypatch):
    from examples.hei_rebot.navigation import _rgbd

    feature_views = views(wall) + [("front", (0.23, 0.29, 0.0), wall((0.23, 0.29, 0.0)))]
    s = Survey.build(grid, feature_views, depths(wall))
    a, b, rejected = s.references
    points = [[[0.001, 0, 0], [0.002, 0, 0]], [[0.1, 0, 0]], [[0.8, 0, 0]]]
    s.references = [replace(r, xyz=np.array(x)) for r, x in zip(s.references, points, strict=True)]
    hypotheses = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)]

    def match(query, ref, matcher):
        if ref.origin == rejected.origin:
            return None
        return _rgbd._Match(hypotheses[int(ref.origin == b.origin)], ref.origin, 35, 0.001)

    seen = []

    def refine(image, cloud, pose):
        seen.append(pose)
        # Neither the unmatched reference nor the independent second pass can move the pose.
        np.testing.assert_array_equal(cloud, [[0.001, 0, 0], [0.1, 0, 0]])
        return pose

    monkeypatch.setattr(_rgbd, "_survey_match", match)
    monkeypatch.setattr(_rgbd, "_surface_pose", refine)
    monkeypatch.setattr(_rgbd, "_depth_check", lambda *args: "supported")
    fix = s.locate(wall((0.0, 0.0, 0.0)))
    assert seen == hypotheses and fix.candidates == 2
    assert fix.pose is None and fix.reason == "conflicting_views"


def test_surface_iteration_can_shorten_a_step_but_never_move_the_original_gate(monkeypatch):
    from examples.hei_rebot.navigation import _rgbd

    def update(image, points, pose):
        return np.array([0.03, 0, 0.03]) - pose

    monkeypatch.setattr(_rgbd, "_surface_step", update)
    pose = _rgbd._surface_pose(None, None, (0.0, 0.0, 0.0))
    assert 0.015 <= pose[0] < 0.02 and pose[1] == 0
    assert 0.015 <= pose[2] < 0.025
    monkeypatch.setattr(_rgbd, "_surface_step", lambda *_: np.array([0.5, 0.0, 0.0]))
    assert _rgbd._surface_pose(None, None, (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
