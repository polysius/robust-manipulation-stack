import numpy as np
import pytest

from robust_manipulation.config import MapConfig, WorkspaceConfig
from robust_manipulation.data import CameraIntrinsics, SensorFrame, VoxelState
from robust_manipulation.mapping import OccupancyMap, clamp_shares

# A small box keeps the tests fast. The camera looks along world -x at a cube.
WORKSPACE = WorkspaceConfig(box_min=(0.0, -0.3, 0.0), box_max=(1.0, 0.3, 0.6))
CAMERA = np.array([1.205, 0.005, 0.305])


def make_frame(points, camera_position=CAMERA):
    """A SensorFrame with only the fields the map reads filled in."""
    points = np.asarray(points, dtype=np.float64)
    return SensorFrame(
        depth=np.zeros((1, 1), np.float32),
        body_ids=np.zeros((1, 1), np.int32),
        robot_mask=np.zeros((1, 1), bool),
        intrinsics=CameraIntrinsics(1, 1, 1.0, 1.0, 0.0, 0.0),
        camera_position=camera_position,
        camera_rotation=np.eye(3),
        points=points,
        point_body_ids=np.zeros(len(points), np.int32),
        arm_qpos=np.zeros(7),
    )


def front_face_points():
    """The face at x = 0.505 of a 10 cm cube, which is all a camera on +x sees."""
    y, z = np.meshgrid(np.arange(-0.0475, 0.05, 0.0025), np.arange(0.2525, 0.35, 0.0025))
    return np.stack([np.full(y.size, 0.505), y.ravel(), z.ravel()], axis=1)


def state_at(grid, point):
    return VoxelState(grid.states[tuple(grid.indices_of(np.array(point)))])


def probability_at(grid, point):
    return grid.probabilities[tuple(grid.indices_of(np.array(point)))]


def test_one_view_of_a_box_gives_the_three_states():
    occupancy = OccupancyMap(MapConfig(), WORKSPACE)
    occupancy.insert(make_frame(front_face_points()))
    grid = occupancy.to_voxel_grid()

    assert grid.shape == (100, 60, 60)
    assert state_at(grid, [0.505, 0.005, 0.305]) == VoxelState.OCCUPIED  # front face
    assert state_at(grid, [0.805, 0.005, 0.305]) == VoxelState.FREE  # between camera and box
    assert state_at(grid, [0.455, 0.005, 0.305]) == VoxelState.UNKNOWN  # behind the face
    assert state_at(grid, [0.105, 0.255, 0.555]) == VoxelState.UNKNOWN  # never observed
    assert np.isnan(probability_at(grid, [0.455, 0.005, 0.305]))


def test_probabilities_follow_the_octomap_sensor_model():
    occupancy = OccupancyMap(MapConfig(), WORKSPACE)
    frame = make_frame([[0.505, 0.005, 0.305]])
    crossed = [0.805, 0.005, 0.305]

    occupancy.insert(frame)
    grid = occupancy.to_voxel_grid()
    assert probability_at(grid, [0.505, 0.005, 0.305]) == pytest.approx(0.7, abs=1e-4)
    assert probability_at(grid, crossed) == pytest.approx(0.4, abs=1e-4)

    # OctoMap counts one update per voxel and scan, so five misses take five scans.
    for _ in range(4):
        occupancy.insert(frame)
    assert probability_at(occupancy.to_voxel_grid(), crossed) == pytest.approx(0.1192, abs=1e-4)
    assert occupancy.revision == 5


def test_threshold_is_inclusive():
    occupancy = OccupancyMap(MapConfig(occupancy_threshold=0.7), WORKSPACE)
    occupancy.insert(make_frame([[0.505, 0.005, 0.305]]))
    assert state_at(occupancy.to_voxel_grid(), [0.505, 0.005, 0.305]) == VoxelState.OCCUPIED


def test_pruned_leaves_fill_the_whole_cube_they_cover():
    occupancy = OccupancyMap(MapConfig(), WORKSPACE)
    # Hit all 64 voxels of one octree node (x, y, z in [0.08, 0.12)) so that OctoMap merges them.
    axis = 0.085 + 0.01 * np.arange(4)
    block = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    for point in block:
        occupancy._tree.updateNode(point, True)
    assert occupancy._tree.getNumLeafNodes() == 1

    grid = occupancy.to_voxel_grid()

    assert np.sum(grid.states == VoxelState.OCCUPIED) == len(block)
    assert all(state_at(grid, point) == VoxelState.OCCUPIED for point in block)


def test_empty_map_is_all_unknown():
    grid = OccupancyMap(MapConfig(), WORKSPACE).to_voxel_grid()
    assert np.all(grid.states == VoxelState.UNKNOWN)
    assert np.all(np.isnan(grid.probabilities))


def test_clamp_shares_count_observed_voxels_at_each_limit():
    occupancy = OccupancyMap(MapConfig(), WORKSPACE)
    occupancy.insert(make_frame(front_face_points()))
    once = occupancy.to_voxel_grid()
    assert clamp_shares(once.probabilities, MapConfig()) == (0.0, 0.0)

    # Five identical frames drive every observed voxel to one limit or the other.
    for _ in range(4):
        occupancy.insert(make_frame(front_face_points()))
    at_min, at_max = clamp_shares(occupancy.to_voxel_grid().probabilities, MapConfig())
    assert at_min > 0 and at_max > 0
    assert at_min + at_max == pytest.approx(1.0)


def test_four_hits_are_not_at_the_maximum_clamp():
    occupancy = OccupancyMap(MapConfig(), WORKSPACE)
    for _ in range(4):
        occupancy.insert(make_frame(front_face_points()))
    _, at_max = clamp_shares(occupancy.to_voxel_grid().probabilities, MapConfig())
    assert at_max == 0.0


def test_clamp_shares_of_an_empty_map_are_undefined():
    grid = OccupancyMap(MapConfig(), WORKSPACE).to_voxel_grid()
    assert clamp_shares(grid.probabilities, MapConfig()) == (None, None)
