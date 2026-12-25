import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robust_manipulation.config import StackConfig
from robust_manipulation.mapping.self_calibration import (
    CalibrationPrior,
    Surface,
    calibrate_frames,
    solve_correction,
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
