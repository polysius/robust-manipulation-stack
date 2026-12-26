"""The map's ray tracing: clear-only rays and one update per voxel per frame."""

import time

import numpy as np

from robust_manipulation.config import MapConfig, WorkspaceConfig
from robust_manipulation.data import CameraIntrinsics, SensorFrame, VoxelState
from robust_manipulation.mapping import OccupancyMap

CAMERA = np.array([0.9, 0.0, 0.5])


def frame(points, free_ray_endpoints=None):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    clear = np.zeros((0, 3)) if free_ray_endpoints is None else np.asarray(free_ray_endpoints, float)
    return SensorFrame(
        depth=np.zeros((1, 1), np.float32),
        body_ids=np.full((1, 1), -1, np.int32),
        robot_mask=np.zeros((1, 1), bool),
        intrinsics=CameraIntrinsics(1, 1, 1.0, 1.0, 0.5, 0.5),
        camera_position=CAMERA,
        camera_rotation=np.eye(3),
        points=points,
        point_body_ids=np.zeros(len(points), np.int32),
        arm_qpos=np.zeros(7),
        free_ray_endpoints=clear,
    )


def state_at(grid, point):
    i, j, k = grid.indices_of(np.array([point]))[0]
    return grid.states[i, j, k], grid.probabilities[i, j, k]


def test_clear_only_ray_frees_the_way_but_not_its_end():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    robot_surface = np.array([0.3, 0.0, 0.5])
    occupancy.insert(frame(np.zeros((0, 3)), free_ray_endpoints=[robot_surface]))
    grid = occupancy.to_voxel_grid()

    halfway = (CAMERA + robot_surface) / 2
    assert state_at(grid, halfway)[0] == VoxelState.FREE
    assert state_at(grid, robot_surface)[0] == VoxelState.UNKNOWN
    behind = robot_surface + (robot_surface - CAMERA) * 0.2
    assert state_at(grid, behind)[0] == VoxelState.UNKNOWN


def test_clear_only_ray_leaving_the_box_clears_up_to_the_face():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    above_the_floor = np.array([CAMERA[0], CAMERA[1], 0.3])
    far_below = np.array([CAMERA[0], CAMERA[1], -2.0])
    occupancy.insert(frame(np.zeros((0, 3)), free_ray_endpoints=[far_below]))
    grid = occupancy.to_voxel_grid()

    # Nothing ended the ray at the box's floor, so the bottom voxel is free too.
    bottom_layer = grid.origin[2] + grid.resolution / 2
    assert state_at(grid, above_the_floor)[0] == VoxelState.FREE
    assert state_at(grid, [CAMERA[0], CAMERA[1], bottom_layer])[0] == VoxelState.FREE


def test_duplicate_points_count_once_per_frame():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    surface = np.array([0.4, 0.0, 0.3])
    many_in_one_voxel = surface + np.random.default_rng(0).uniform(-0.002, 0.002, (50, 3))
    occupancy.insert(frame(many_in_one_voxel))
    grid = occupancy.to_voxel_grid()
    _, hit_probability = state_at(grid, surface)
    assert np.isclose(hit_probability, 0.7, atol=1e-3)  # one hit, not fifty
    _, miss_probability = state_at(grid, (CAMERA + surface) / 2)
    assert np.isclose(miss_probability, 0.4, atol=1e-3)  # one miss, not fifty


def test_a_hit_wins_over_a_clear_ray_in_the_same_frame():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    near = np.array([0.5, 0.0, 0.4])
    through_near = CAMERA + (near - CAMERA) * 2.0  # a clear-only ray passing through `near`
    occupancy.insert(frame([near], free_ray_endpoints=[through_near]))
    assert state_at(occupancy.to_voxel_grid(), near)[0] == VoxelState.OCCUPIED


def test_a_slanted_ray_clears_every_voxel_it_passes_through():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    # Slanted in all three axes, so the ray cuts across many voxel corners.
    end = np.array([0.3037, 0.3071, 0.2013])
    occupancy.insert(frame(np.zeros((0, 3)), free_ray_endpoints=[end]))
    grid = occupancy.to_voxel_grid()

    # The voxels on the ray, found by stepping along it in tiny steps. A clear-only
    # ray stops short of its end, so leave the last two voxel lengths out.
    length = np.linalg.norm(end - CAMERA)
    step = grid.resolution / 1000
    distances = np.arange(step, length - 2 * grid.resolution, step)
    on_ray = CAMERA + (end - CAMERA) / length * distances[:, None]
    crossed = np.unique(grid.indices_of(on_ray), axis=0)

    assert np.all(grid.states[tuple(crossed.T)] == VoxelState.FREE)


def test_no_holes_where_many_rays_end_in_the_same_voxels():
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    # A dense fan of clear-only rays, several to each voxel at its far end. Rays
    # that end in one voxel pass on different sides of the voxels nearer the
    # camera, so every one of them has to be traced.
    y, z = np.meshgrid(np.arange(-0.2, 0.2, 0.004), np.arange(0.2, 0.6, 0.004))
    ends = np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()])
    occupancy.insert(frame(np.zeros((0, 3)), free_ray_endpoints=ends))
    grid = occupancy.to_voxel_grid()

    # Every voxel some ray crosses, found by stepping along all of them. The last
    # two voxel lengths are left out, where a clear-only ray has stopped.
    for end in ends:
        length = np.linalg.norm(end - CAMERA)
        step = grid.resolution / 20
        distances = np.arange(step, length - 2 * grid.resolution, step)
        on_ray = CAMERA + (end - CAMERA) / length * distances[:, None]
        states = grid.states[tuple(grid.indices_of(on_ray).T)]
        assert np.all(states == VoxelState.FREE)


def test_insert_is_fast_enough_for_a_camera_frame():
    rng = np.random.default_rng(1)
    table = np.column_stack([rng.uniform(0.15, 0.95, 150_000), rng.uniform(-0.6, 0.6, 150_000), np.zeros(150_000)])
    occupancy = OccupancyMap(MapConfig(), WorkspaceConfig())
    start = time.perf_counter()
    occupancy.insert(frame(table))
    assert time.perf_counter() - start < 5.0
