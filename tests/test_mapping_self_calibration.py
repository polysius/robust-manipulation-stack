import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robust_manipulation.config import StackConfig
from robust_manipulation.mapping.self_calibration import Surface, calibrate_frames, solve_correction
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
