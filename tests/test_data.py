import numpy as np

from robust_manipulation.data import CollisionGrid, GraspCandidate, VoxelGrid, VoxelState


def make_voxel_grid(shape=(4, 5, 6), resolution=0.1):
    states = np.full(shape, VoxelState.UNKNOWN, dtype=np.uint8)
    probabilities = np.full(shape, np.nan, dtype=np.float32)
    return VoxelGrid(np.array([-0.2, 0.0, 0.1]), resolution, states, probabilities)


def test_voxel_indices_and_centers_round_trip():
    grid = make_voxel_grid()
    points = np.array([[-0.15, 0.05, 0.15], [0.19, 0.49, 0.69]])
    indices = grid.indices_of(points)
    assert indices.tolist() == [[0, 0, 0], [3, 4, 5]]
    assert np.allclose(grid.centers_of(indices), [[-0.15, 0.05, 0.15], [0.15, 0.45, 0.65]])
    assert grid.contains(indices).all()
    assert not grid.contains(np.array([[4, 0, 0]])).any()


def test_distance_at_treats_outside_as_blocked():
    shape = (3, 3, 3)
    distance = np.full(shape, 0.5, dtype=np.float32)
    grid = CollisionGrid(
        origin=np.zeros(3),
        resolution=0.1,
        blocked=np.zeros(shape, bool),
        distance=distance,
        finger_blocked=np.zeros(shape, bool),
        finger_distance=np.full(shape, 0.7, dtype=np.float32),
    )
    inside, outside = [0.15, 0.15, 0.15], [0.35, 0.15, 0.15]
    assert grid.distance_at(np.array([inside, outside])).tolist() == [0.5, 0.0]
    assert grid.distance_at(np.array([inside]), fingers=True)[0] == np.float32(0.7)


def test_grasp_pregrasp_backs_off_along_approach():
    rotation = np.eye(3)  # approach along world +z
    grasp = GraspCandidate(np.array([0.5, 0.0, 0.1]), rotation, width=0.05, pregrasp_distance=0.1)
    assert np.allclose(grasp.pregrasp_position, [0.5, 0.0, 0.0])
