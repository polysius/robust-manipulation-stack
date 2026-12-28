"""The fingers checked against the table's plane, so that thin objects can be grasped."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robust_manipulation.config import MapConfig, StackConfig, WorkspaceConfig
from robust_manipulation.data import (
    CameraIntrinsics,
    TableFloor,
    VoxelGrid,
    VoxelState,
)
from robust_manipulation.evaluation.run import VARIANTS
from robust_manipulation.mapping import CameraFrustum, build_collision_grid
from robust_manipulation.planning.collision import GridChecker
from robust_manipulation.planning.robot_model import PandaModel

WORKSPACE = WorkspaceConfig()
UP = np.array([0.0, 0.0, 1.0])
# The whole workspace, since points outside a grid count as blocked.
ORIGIN = np.array(WORKSPACE.box_min)
SHAPE = (130, 160, 125)
GRASP_XY = (0.5, 0.0)


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


def floor_at(height: float = 0.0, clearance: float = 0.005) -> TableFloor:
    return TableFloor(WORKSPACE.table_top, UP, height, clearance)


def table_voxels(extra_occupied=()) -> VoxelGrid:
    """Free space over a table the sensor saw in the first layer above its top."""
    states = np.full(SHAPE, VoxelState.FREE, dtype=np.uint8)
    states[65:125, 20:140, 5] = VoxelState.OCCUPIED  # the table, centers at z = 0.005
    voxels = VoxelGrid(ORIGIN, 0.01, states, np.full(SHAPE, np.nan, np.float32))
    for point in extra_occupied:
        voxels.states[tuple(voxels.indices_of(np.array(point)))] = VoxelState.OCCUPIED
    return voxels


def grid_over(voxels: VoxelGrid, floor: TableFloor | None):
    camera = CameraFrustum(
        CameraIntrinsics(width=10, height=10, fx=10.0, fy=10.0, cx=5.0, cy=5.0),
        np.array([1.4, 0.0, 0.8]),
        np.eye(3),
        max_range=5.0,
    )
    return build_collision_grid(voxels, MapConfig(), WORKSPACE, camera, finger_floor=floor)


def top_down_grasp(robot: PandaModel, height: float, floor: TableFloor | None, extra_occupied=()) -> bool:
    """Whether a top-down grasp with the TCP `height` above the table passes the check."""
    rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    q_seed = np.array([0.0, 0.3, 0.0, -2.2, 0.0, 2.5, 0.785])
    q = robot.solve_ik(np.array([*GRASP_XY, height]), rotation, q_seed)
    grid = grid_over(table_voxels(extra_occupied), floor)
    return GridChecker(robot, grid, padding=0.01, edge_step=0.03, setup_name="test").is_valid(q)


@pytest.mark.sim
def test_the_finger_shape_ends_about_9_mm_below_the_grasp_point(robot):
    q = np.array([0.0, 0.3, 0.0, -2.2, 0.0, 2.5, 0.785])
    position, rotation = robot.tcp_pose(q)
    along_approach = (robot.finger_vertices(q) - position) @ rotation[:, 2]

    assert along_approach.max() == pytest.approx(0.0089, abs=0.0005)


@pytest.mark.sim
def test_a_low_grasp_passes_only_against_the_plane(robot):
    assert not top_down_grasp(robot, 0.018, floor=None)
    assert top_down_grasp(robot, 0.018, floor=floor_at())
    # The fingertips would come closer to the table than the clearance.
    assert not top_down_grasp(robot, 0.011, floor=floor_at())


@pytest.mark.sim
def test_a_table_seen_higher_than_believed_raises_the_floor(robot):
    assert not top_down_grasp(robot, 0.018, floor=floor_at(height=0.006))


@pytest.mark.sim
def test_a_low_obstacle_under_a_finger_still_blocks(robot):
    # The fingers close along y, 40 to 66 mm either side of the grasp point.
    neighbor = (GRASP_XY[0], GRASP_XY[1] + 0.052, 0.025)

    assert not top_down_grasp(robot, 0.018, floor=floor_at(), extra_occupied=[neighbor])


def test_only_the_table_leaves_the_finger_field():
    voxels = table_voxels()
    plain = grid_over(voxels, floor=None)
    grid = grid_over(voxels, floor=floor_at())

    # The table and what is under it, within its footprint.
    assert not grid.finger_blocked[65:125, 20:140, :6].any()
    np.testing.assert_array_equal(grid.blocked, plain.blocked)  # the arm is checked as before
    assert plain.finger_blocked[65:125, 20:140, :6].all()


def test_beside_the_table_the_cell_model_keeps_blocking_the_fingers():
    grid = grid_over(table_voxels(), floor=floor_at())
    past_the_edge = int((0.65 - ORIGIN[1]) / 0.01)  # the table ends at y = 0.6

    assert grid.finger_blocked[65:125, past_the_edge, :5].all()


def test_the_height_counts_from_the_higher_of_the_believed_and_fitted_table():
    point = np.array([[0.5, 0.0, 0.02]])

    assert floor_at(height=0.003).height_above(point) == pytest.approx(0.017)
    assert floor_at(height=-0.003).height_above(point) == pytest.approx(0.02)


def test_the_variant_adds_only_the_flag_to_the_decided_stack():
    decided = VARIANTS["decided-realistic"](StackConfig())
    low = VARIANTS["decided-low-grasps-realistic"](StackConfig())

    assert not StackConfig().map.fingers_to_table_plane and not decided.map.fingers_to_table_plane
    assert low.map.fingers_to_table_plane
    low.map.fingers_to_table_plane = False
    assert low == decided
