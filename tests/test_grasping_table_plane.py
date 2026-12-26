import numpy as np
from scipy.spatial.transform import Rotation
from test_grasping_clouds import box_cloud

from robust_manipulation.grasping.segmentation import segment_target
from robust_manipulation.grasping.table_plane import Plane, fit_table_plane


def _table():
    x, y = np.meshgrid(np.arange(0.15, 0.95, 0.005), np.arange(-0.6, 0.6, 0.005))
    noise = np.random.default_rng(0).normal(0.0, 0.001, x.size)
    return np.column_stack([x.ravel(), y.ravel(), noise])


def _as_seen_with_error(points):
    """The cloud as a camera with a calibration error reports it: tilted and shifted."""
    tilt = Rotation.from_euler("xy", [0.8, -1.2], degrees=True)
    return tilt.apply(points) + [0.0, 0.0, 0.012], tilt.apply([0.0, 0.0, 1.0])


def test_finds_a_tilted_and_shifted_table_and_keeps_the_objects_on_it():
    # A target near the far table edge, where a tilt lifts the table the most, and a neighbor.
    target = box_cloud((0.2, -0.5), (0.04, 0.04, 0.05))
    other = box_cloud((0.6, 0.1), (0.08, 0.08, 0.10))
    cloud, up = _as_seen_with_error(np.vstack([_table(), target, other]))
    seen_target = cloud[len(_table()) :][: len(target)]

    plane = fit_table_plane(cloud, 0.0, 0.005)
    segment = segment_target(cloud, hint=seen_target.mean(axis=0), fit_plane=True)

    assert np.degrees(np.arccos(plane.normal @ up)) < 0.1
    assert np.abs(plane.height_above(cloud[: len(_table())])).mean() < 0.0015
    above_clearance = np.sum(target[:, 2] > 0.006)
    assert 0.95 * above_clearance < len(segment) <= len(target)
    # Without the fit the tilted table stays in, and the segment is mostly table.
    assert len(segment_target(cloud, hint=seen_target.mean(axis=0))) > 10 * len(target)


def test_replays_the_same_plane():
    cloud, _ = _as_seen_with_error(_table())
    first, again = fit_table_plane(cloud, 0.0, 0.005), fit_table_plane(cloud, 0.0, 0.005)

    np.testing.assert_array_equal(first.normal, again.normal)
    assert first.offset == again.offset


def test_without_a_table_keeps_the_believed_height():
    above_the_band = box_cloud((0.5, 0.0), (0.08, 0.08, 0.10)) + [0.0, 0.0, 0.2]
    scattered = np.random.default_rng(0).uniform([0.2, -0.5, -0.05], [0.9, 0.5, 0.05], (500, 3))

    for cloud in (np.zeros((0, 3)), above_the_band, scattered):
        plane = fit_table_plane(cloud, 0.0, 0.005)
        np.testing.assert_array_equal(plane.normal, Plane.level(0.0).normal)
        assert plane.offset == 0.0
    assert segment_target(np.zeros((0, 3)), fit_plane=True).shape == (0, 3)


def test_a_table_tilted_past_the_limit_is_not_taken_for_the_table():
    # Tilted just past the limit, some three-point guesses fall inside it, but the
    # refined plane does not.
    center = np.array([0.55, 0.0, 0.0])
    for degrees in (5.5, 7.0):
        tilted = Rotation.from_euler("y", degrees, degrees=True).apply(_table() - center) + center
        plane = fit_table_plane(tilted, 0.0, 0.005)
        np.testing.assert_array_equal(plane.normal, Plane.level(0.0).normal)
        assert plane.offset == 0.0
