from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_grasping_clouds import box_cloud

from robust_manipulation.config import StackConfig, WorkspaceConfig
from robust_manipulation.data import CameraIntrinsics, SensorFrame
from robust_manipulation.mapping import self_calibration
from robust_manipulation.mapping.robot_filter import joint_state_robot_filter
from robust_manipulation.mapping.self_calibration import (
    TABLE_BODY_ID,
    WIDE_LIMITS,
    CalibrationPrior,
    Surface,
    calibrate_frames,
    solve_correction,
    table_points,
)
from robust_manipulation.sim.camera import DepthCamera, ExtrinsicError
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

CAMERA = np.array([1.45, 0.0, 0.80])
NO_POINTS = np.zeros((0, 3))
NO_SURFACE = Surface(NO_POINTS, NO_POINTS)
# Points over the part of the table objects stand on.
WORKSPACE_GRID = np.array(
    [[x, y, z] for x in (0.35, 0.55, 0.72) for y in (-0.3, 0.0, 0.3) for z in (0.0, 0.2)]
)


def _tilted_table(rng, degrees):
    """Noisy samples of the table top, tilted about a line across its middle."""
    center = np.array([0.55, 0.0, 0.0])
    offsets = rng.uniform(-0.3, 0.3, (20000, 3)) * [1.0, 1.0, 0.0]
    offsets[:, 2] = rng.normal(0.0, 0.001, len(offsets))
    tilt = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
    return offsets @ tilt.T + center


def _box_surface(rng, center, half_size):
    """Samples over the faces of an upright box, with their outward normals."""
    points, normals = [], []
    for axis in range(3):
        for side in (-1.0, 1.0):
            face = rng.uniform(-1.0, 1.0, (4000, 3)) * half_size
            face[:, axis] = side * half_size[axis]
            points.append(face + center)
            normals.append(np.tile(side * np.eye(3)[axis], (len(face), 1)))
    return Surface(np.vstack(points), np.vstack(normals))


def _robot_base(rng):
    """A stand-in for the links the camera sees, far from the objects.

    Two boxes to the sides, so that the camera sees a side face in each direction.
    """
    half_size = np.array([0.08, 0.08, 0.2])
    boxes = [_box_surface(rng, np.array([0.0, y, 0.2]), half_size) for y in (-0.15, 0.15)]
    return Surface(
        np.vstack([b.points for b in boxes]), np.vstack([b.normals for b in boxes])
    )


def _seen(surface, rng):
    """Noisy points on the faces of `surface` that the camera can see."""
    facing = np.sum(surface.normals * (CAMERA - surface.points), axis=1) > 0
    points = surface.points[facing]
    return points + rng.normal(0.0, 0.0005, points.shape)


def _worst_grid_motion(rotation, translation):
    moved = WORKSPACE_GRID @ rotation.T + translation
    return np.linalg.norm(moved - WORKSPACE_GRID, axis=1).max()


PRIOR = CalibrationPrior(position_sigma=0.005, rotation_sigma_degrees=0.5, surface_sigma=0.001)


def test_a_model_turned_against_the_robot_does_not_drag_the_camera_with_it():
    rng = np.random.default_rng(0)
    base = _robot_base(rng)
    table = _tilted_table(rng, degrees=0.0)
    # The camera pose is right, and the model is a degree off in yaw.
    turn = Rotation.from_euler("z", 1.0, degrees=True).as_matrix()
    model = Surface(base.points @ turn.T, base.normals @ turn.T)
    seen = _seen(base, rng)

    trusting = solve_correction(table, seen, model, CAMERA)
    weighed = solve_correction(table, seen, model, CAMERA, PRIOR)

    assert _worst_grid_motion(*trusting) > 0.008
    assert _worst_grid_motion(*weighed) < 0.004


def test_a_zero_surface_sigma_trusts_the_surfaces_completely():
    rng = np.random.default_rng(0)
    base = _robot_base(rng)
    table = _tilted_table(rng, degrees=0.0)
    turn = Rotation.from_euler("z", 1.0, degrees=True).as_matrix()
    model = Surface(base.points @ turn.T, base.normals @ turn.T)
    exact = CalibrationPrior(position_sigma=0.005, rotation_sigma_degrees=0.5, surface_sigma=0.0)

    rotation, translation = solve_correction(table, _seen(base, rng), model, CAMERA, exact)

    # With nothing to weigh against, the fit follows the turned model as the unweighted one does.
    assert _worst_grid_motion(rotation, translation) > 0.008


def test_the_prior_still_lets_a_calibration_error_be_corrected():
    rng = np.random.default_rng(0)
    model = _robot_base(rng)
    table = _tilted_table(rng, degrees=0.0)
    seen = _seen(model, rng)
    error = np.array([0.006, -0.005, 0.004])

    rotation, translation = solve_correction(table + error, seen + error, model, CAMERA + error, PRIOR)

    assert _worst_grid_motion(rotation, translation + rotation @ error) < 0.003


def _is_identity(rotation, translation):
    return np.array_equal(rotation, np.eye(3)) and np.array_equal(translation, np.zeros(3))


@pytest.mark.sim
def test_calibration_brings_a_wrong_camera_pose_close_to_the_true_one():
    config = StackConfig()
    spec = SceneSpec([ObjectPlacement("block", "box", (0.5, 0.0), size=(0.05, 0.05, 0.1))], "block")
    scene = build_scene(spec, config)
    error = ExtrinsicError(
        np.array([0.008, -0.007, 0.006]),
        Rotation.from_euler("xyz", [0.6, -0.5, 0.7], degrees=True).as_matrix(),
    )
    rng = np.random.default_rng(0)
    with DepthCamera(scene, config.camera) as camera:
        frames = [camera.capture(rng, error) for _ in range(config.camera.frames)]
        true_position, true_rotation = camera.true_pose()

    corrected = calibrate_frames(frames, scene, config.workspace)[0]

    def worst_displacement(frame):
        """How far the camera pose puts workspace points from where they are."""
        in_camera = (WORKSPACE_GRID - true_position) @ true_rotation
        seen_at = in_camera @ frame.camera_rotation.T + frame.camera_position
        return np.linalg.norm(seen_at - WORKSPACE_GRID, axis=1).max()

    assert worst_displacement(frames[0]) > 0.015
    assert worst_displacement(corrected) < 0.004


def test_with_no_robot_and_no_table_in_view_the_pose_is_left_alone():
    assert _is_identity(*solve_correction(NO_POINTS, NO_POINTS, NO_SURFACE, CAMERA))


def test_a_small_table_tilt_is_corrected():
    table = _tilted_table(np.random.default_rng(0), degrees=1.0)

    rotation, translation = solve_correction(table, NO_POINTS, NO_SURFACE, CAMERA)

    assert np.abs((table @ rotation.T + translation)[:, 2]).mean() < 0.002


def test_a_correction_too_large_for_a_calibration_error_is_rejected():
    table = _tilted_table(np.random.default_rng(0), degrees=5.0)

    assert _is_identity(*solve_correction(table, NO_POINTS, NO_SURFACE, CAMERA))


def test_the_wide_limits_accept_a_correction_the_default_ones_reject():
    table = _tilted_table(np.random.default_rng(0), degrees=5.0)

    rotation, translation = solve_correction(table, NO_POINTS, NO_SURFACE, CAMERA, limits=WIDE_LIMITS)

    assert np.abs((table @ rotation.T + translation)[:, 2]).mean() < 0.002


def test_the_wide_limits_still_reject_a_correction_beyond_them():
    table = _tilted_table(np.random.default_rng(0), degrees=8.0)

    assert _is_identity(*solve_correction(table, NO_POINTS, NO_SURFACE, CAMERA, limits=WIDE_LIMITS))


@pytest.mark.parametrize("wide_limits, corrected", [(False, False), (True, True)])
def test_the_flag_decides_whether_a_large_correction_reaches_the_frames(wide_limits, corrected, monkeypatch):
    tilted = _tilted_table(np.random.default_rng(0), degrees=5.0)
    frames = [_frame(tilted, np.full(len(tilted), TABLE_BODY_ID))]
    config = StackConfig()
    camera = replace(config.camera, self_calibration_wide_limits=wide_limits)
    # The robot is out of view, so its surface is not needed.
    monkeypatch.setattr(self_calibration, "robot_surface", lambda *args: NO_SURFACE)
    monkeypatch.setattr(self_calibration, "robot_points", lambda frames: NO_POINTS)

    moved_frames = calibrate_frames(frames, _scene_stub(replace(config, camera=camera)), config.workspace)

    assert np.array_equal(moved_frames[0].points, tilted) is not corrected


OBJECT_BODY_ID = 7


def _scene_stub(config):
    """What calibrate_frames reads of a scene, apart from the robot's surface."""
    finger = SimpleNamespace(qpos=np.zeros(1))
    return SimpleNamespace(
        config=config,
        model=None,
        robot_body_ids=frozenset(),
        imperfections=None,
        data=SimpleNamespace(joint=lambda name: finger),
    )


def _frame(points, body_ids):
    """A frame that carries only what table_points reads: points and their labels."""
    return SensorFrame(
        depth=np.zeros((1, 1), dtype=np.float32),
        body_ids=np.zeros((1, 1), dtype=np.int32),
        intrinsics=CameraIntrinsics(1, 1, 1.0, 1.0, 0.0, 0.0),
        camera_position=CAMERA,
        camera_rotation=np.eye(3),
        robot_mask=np.zeros((1, 1), dtype=bool),
        points=points,
        point_body_ids=np.asarray(body_ids, dtype=np.int32),
        arm_qpos=np.zeros(7),
    )


def _scene_cloud(objects):
    """A noisy table with `objects` on it and floor around it, as (points, labels)."""
    rng = np.random.default_rng(0)
    table = rng.uniform([0.15, -0.6, 0.0], [0.95, 0.6, 0.0], (60000, 3))
    table[:, 2] = rng.normal(0.0, 0.0015, len(table))
    floor = rng.uniform([1.0, -0.8, -0.04], [1.3, 0.8, -0.04], (5000, 3))
    standing = np.vstack(objects)
    points = np.vstack([table, floor, standing])
    labels = np.full(len(points), TABLE_BODY_ID)
    labels[len(points) - len(standing) :] = OBJECT_BODY_ID
    return points, labels


def _with_calibration_error(points):
    """The cloud as a camera with a calibration error reports it: tilted and shifted."""
    tilt = Rotation.from_euler("xy", [0.6, -0.8], degrees=True)
    return tilt.apply(points - CAMERA) + CAMERA + [0.004, -0.003, 0.006]


def test_geometric_table_points_match_the_labeled_ones_on_a_table_with_objects():
    workspace = WorkspaceConfig()
    objects = [box_cloud((0.45, -0.2), (0.06, 0.06, 0.12)), box_cloud((0.6, 0.15), (0.1, 0.1, 0.2))]
    points, labels = _scene_cloud(objects)
    frames = [_frame(_with_calibration_error(points), labels)]

    labeled = table_points(frames, workspace)
    geometric = table_points(frames, workspace, from_geometry=True)

    found = {tuple(point) for point in geometric}
    assert np.mean([tuple(point) in found for point in labeled]) > 0.99
    # What is not table is the bottom few millimeters of the objects.
    assert len(found - {tuple(point) for point in labeled}) < 0.02 * len(geometric)
    fits = [solve_correction(table, NO_POINTS, NO_SURFACE, CAMERA) for table in (labeled, geometric)]
    difference = [WORKSPACE_GRID @ rotation.T + translation for rotation, translation in fits]
    assert np.linalg.norm(difference[0] - difference[1], axis=1).max() < 0.001


def test_a_wide_flat_object_and_its_bottom_do_not_take_over_the_table():
    # Its top is inside the plane search's band, and its sides start on the table.
    slab = box_cloud((0.55, 0.0), (0.3, 0.45, 0.03), camera=None)
    points, labels = _scene_cloud([slab])

    geometric = table_points([_frame(points, labels)], WorkspaceConfig(), from_geometry=True)

    assert np.abs(geometric[:, 2]).max() < 0.008
    assert abs(geometric[:, 2].mean()) < 0.0005


def test_geometric_table_points_do_not_depend_on_the_labels():
    points, labels = _scene_cloud([box_cloud((0.5, 0.0), (0.06, 0.06, 0.12))])
    scrambled = np.random.default_rng(1).permutation(labels)

    first = table_points([_frame(points, labels)], WorkspaceConfig(), from_geometry=True)
    again = table_points([_frame(points, scrambled)], WorkspaceConfig(), from_geometry=True)

    np.testing.assert_array_equal(first, again)


def test_by_default_the_table_points_are_the_labeled_ones_over_the_table():
    on_plane, above_plane, off_table = [0.5, 0.0, 0.0], [0.5, 0.1, 0.2], [1.1, 0.0, 0.0]
    points = np.array([on_plane, above_plane, off_table, [0.6, 0.0, 0.0]])
    labels = [TABLE_BODY_ID, TABLE_BODY_ID, TABLE_BODY_ID, OBJECT_BODY_ID]

    kept = table_points([_frame(points, labels)], WorkspaceConfig())

    np.testing.assert_array_equal(kept, points[:2])
    assert not StackConfig().camera.table_from_geometry


@pytest.mark.sim
def test_calibration_without_any_label_brings_a_wrong_camera_pose_close_to_the_true_one():
    config = StackConfig()
    config = replace(config, camera=replace(config.camera, table_from_geometry=True))
    spec = SceneSpec([ObjectPlacement("block", "box", (0.5, 0.0), size=(0.05, 0.05, 0.1))], "block")
    scene = build_scene(spec, config)
    error = ExtrinsicError(
        np.array([0.008, -0.007, 0.006]),
        Rotation.from_euler("xyz", [0.6, -0.5, 0.7], degrees=True).as_matrix(),
    )
    rng = np.random.default_rng(0)
    on_robot = joint_state_robot_filter(scene, config.camera.joint_state_filter_margin)
    with DepthCamera(scene, config.camera) as camera:
        frames = [
            camera.capture(rng, error, robot_filter=on_robot) for _ in range(config.camera.frames)
        ]
        true_position, true_rotation = camera.true_pose()
    unlabeled = [replace(f, point_body_ids=np.full_like(f.point_body_ids, -1)) for f in frames]

    corrected = calibrate_frames(unlabeled, scene, config.workspace)[0]

    in_camera = (WORKSPACE_GRID - true_position) @ true_rotation
    seen_at = in_camera @ corrected.camera_rotation.T + corrected.camera_position
    assert np.linalg.norm(seen_at - WORKSPACE_GRID, axis=1).max() < 0.004
