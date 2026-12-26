import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robust_manipulation.config import StackConfig
from robust_manipulation.sim.camera import (
    DepthCamera,
    ExtrinsicError,
    add_edge_artifacts,
    add_noise,
    draw_extrinsic_error,
)
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def occluded_scene():
    """A soup can hidden behind a cracker box."""
    spec = SceneSpec(
        placements=[
            ObjectPlacement("003_cracker_box", "ycb", (0.60, 0.0)),
            ObjectPlacement("005_tomato_soup_can", "ycb", (0.44, 0.0)),
            ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.25)),
        ],
        target="061_foam_brick",
    )
    return build_scene(spec, StackConfig())


@pytest.fixture(scope="module")
def camera(occluded_scene):
    with DepthCamera(occluded_scene) as camera:
        yield camera


def test_hidden_object_and_robot_have_no_points(occluded_scene, camera):
    frame = camera.capture(np.random.default_rng(0))
    ids = occluded_scene.body_ids

    assert not np.any(frame.point_body_ids == ids["005_tomato_soup_can"])
    assert np.any(frame.point_body_ids == ids["003_cracker_box"])
    assert not np.isin(frame.point_body_ids, list(occluded_scene.robot_body_ids)).any()
    # The arm is in view, so the filter did something.
    assert np.isin(frame.body_ids, list(occluded_scene.robot_body_ids)).any()
    assert frame.points.shape == (len(frame.point_body_ids), 3)
    np.testing.assert_allclose(frame.arm_qpos, occluded_scene.arm_qpos)


def test_excluded_bodies_are_dropped(occluded_scene, camera):
    brick = occluded_scene.body_ids["061_foam_brick"]
    frame = camera.capture(np.random.default_rng(0), excluded_body_ids=[brick])

    assert not np.any(frame.point_body_ids == brick)


def test_clean_points_lie_on_the_table(camera):
    frame = camera.capture(np.random.default_rng(0))
    table = frame.points[frame.point_body_ids == 0]

    assert np.abs(np.median(table[:, 2])) < 0.002


def test_extrinsic_error_moves_the_cloud(camera):
    error = ExtrinsicError(
        np.array([0.02, -0.01, 0.03]), Rotation.from_euler("z", 2.0, degrees=True).as_matrix()
    )
    exact = camera.capture(np.random.default_rng(0))
    shifted = camera.capture(np.random.default_rng(0), error)

    true_position, _ = camera.true_pose()
    expected = (exact.points - true_position) @ error.rotation.T + true_position + error.translation
    np.testing.assert_allclose(shifted.points, expected, atol=1e-9)
    np.testing.assert_allclose(shifted.camera_position, true_position + error.translation)


def test_extrinsic_error_draw_has_the_configured_spread():
    config = StackConfig().camera
    rng = np.random.default_rng(0)
    errors = [draw_extrinsic_error(rng, config) for _ in range(2000)]

    translations = np.array([e.translation for e in errors])
    angles = np.array([Rotation.from_matrix(e.rotation).as_rotvec() for e in errors])
    assert translations.std() == pytest.approx(config.extrinsic_position_sigma, rel=0.05)
    assert np.degrees(angles.std()) == pytest.approx(
        config.extrinsic_rotation_sigma_degrees, rel=0.05
    )


def test_the_extrinsic_error_scale_multiplies_the_same_draw():
    config = StackConfig().camera

    def draw(**scale):
        return draw_extrinsic_error(np.random.default_rng(3), config, **scale)

    unscaled, once, twice = draw(), draw(scale=1.0), draw(scale=2.0)

    assert np.array_equal(once.translation, unscaled.translation)
    assert np.array_equal(once.rotation, unscaled.rotation)
    assert np.array_equal(twice.translation, 2.0 * unscaled.translation)
    np.testing.assert_allclose(
        Rotation.from_matrix(twice.rotation).as_rotvec(),
        2.0 * Rotation.from_matrix(unscaled.rotation).as_rotvec(),
    )
    # The unscaled draw is still the one every recorded run made.
    rng = np.random.default_rng(3)
    assert np.array_equal(unscaled.translation, rng.normal(0.0, config.extrinsic_position_sigma, 3))


@pytest.mark.parametrize("distance", [0.6, 1.6])
def test_axial_noise_and_dropout_match_the_config(distance):
    config = StackConfig().camera
    config.quantization = 0.0
    depth = np.full((480, 640), distance, dtype=np.float32)

    noisy = add_noise(depth, np.random.default_rng(0), config)

    valid = noisy > 0
    sigma = config.noise_base + config.noise_quadratic * (distance - 0.4) ** 2
    assert 1 - valid.mean() == pytest.approx(config.dropout_fraction, rel=0.1)
    assert noisy[valid].std() == pytest.approx(sigma, rel=0.05)


def test_noisy_depth_is_quantized():
    config = StackConfig().camera
    noisy = add_noise(np.full((50, 50), 1.0), np.random.default_rng(0), config)

    steps = noisy[noisy > 0] / config.quantization
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-3)


def test_only_edge_pixels_are_mixed():
    config = StackConfig().camera
    depth = np.full((400, 10), 1.0)
    depth[:, 5:] = 1.5
    depth[:, 9] = 0.0  # no return: must neither mix nor be mixed

    mixed = add_edge_artifacts(depth, np.random.default_rng(0), config)

    changed = mixed != depth
    assert set(np.nonzero(changed)[1]) == {4, 5}
    assert changed[:, 4:6].mean() == pytest.approx(config.edge_artifact_fraction, rel=0.15)
    assert np.all((mixed[changed] > 1.0) & (mixed[changed] < 1.5))


def test_robot_pixels_and_empty_pixels_become_clear_only_rays(occluded_scene, camera):
    frame = camera.capture(np.random.default_rng(0))
    clear = frame.free_ray_endpoints
    assert len(clear) > 0
    distances = np.linalg.norm(clear - frame.camera_position, axis=1)
    # Rays to the robot end at the robot, short of max range; empty pixels end at max range.
    assert np.any(distances < camera.config.max_range - 0.1)
    assert np.any(np.isclose(distances, camera.config.max_range))
    assert np.all(distances <= camera.config.max_range + 1e-9)


def test_map_from_a_frame_clears_the_space_in_front_of_the_arm(occluded_scene, camera):
    """Without clear-only rays, the space between camera and arm would stay unknown."""
    from robust_manipulation.data import VoxelState
    from robust_manipulation.mapping import OccupancyMap

    config = StackConfig()
    occupancy = OccupancyMap(config.map, config.workspace)
    frame = camera.capture(np.random.default_rng(0))
    occupancy.insert(frame, max_range=config.camera.max_range)
    grid = occupancy.to_voxel_grid()

    robot_ids = list(occluded_scene.robot_body_ids)
    on_robot = np.isin(frame.body_ids, robot_ids) & (frame.depth > 0)
    rows, cols = np.nonzero(on_robot)
    pick = len(rows) // 2
    endpoint = frame.free_ray_endpoints[: on_robot.sum()][pick]
    in_front = frame.camera_position + 0.8 * (endpoint - frame.camera_position)
    i, j, k = grid.indices_of(in_front[None])[0]
    assert grid.states[i, j, k] == VoxelState.FREE
