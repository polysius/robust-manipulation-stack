import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from robust_manipulation.data import CollisionGrid
from robust_manipulation.planning.collision import GridChecker, coarse_to_fine
from robust_manipulation.planning.robot_model import PandaModel

HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
ORIGIN = np.array([-0.3, -0.8, -0.05])
RESOLUTION = 0.02
SHAPE = (65, 80, 63)


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


def make_grid(blocked_points=(), finger_blocked_points=None, revision=0):
    """A grid with single blocked voxels at the given world points."""

    def fields(points):
        blocked = np.zeros(SHAPE, dtype=bool)
        for point in points:
            blocked[tuple(((point - ORIGIN) / RESOLUTION).astype(int))] = True
        if not blocked.any():
            return blocked, np.full(SHAPE, 10.0, dtype=np.float32)
        return blocked, (distance_transform_edt(~blocked) * RESOLUTION).astype(np.float32)

    if finger_blocked_points is None:
        finger_blocked_points = blocked_points
    blocked, distance = fields(blocked_points)
    finger_blocked, finger_distance = fields(finger_blocked_points)
    return CollisionGrid(
        ORIGIN, RESOLUTION, blocked, distance, finger_blocked, finger_distance, revision
    )


def make_checker(robot, grid, **kwargs):
    return GridChecker(robot, grid, padding=0.01, edge_step=0.03, setup_name="test", **kwargs)


def test_coarse_to_fine_visits_every_index_once_ends_first():
    for count in (0, 1, 2, 7, 16):
        order = list(coarse_to_fine(count))
        assert sorted(order) == list(range(count + 1))
        assert order[:2] == [0, count][: len(order)]


@pytest.mark.sim
def test_home_is_valid_in_an_empty_grid_and_checks_are_counted(robot):
    checker = make_checker(robot, make_grid(revision=3), grasp_id=1)
    assert checker.is_valid(HOME)
    assert checker.is_edge_valid(HOME, HOME + 0.08)  # three steps of at most 0.03
    assert checker.num_checks == 1 + 4
    assert checker.cache_key == (3, "test", 1)


@pytest.mark.sim
def test_joint_limits_are_enforced(robot):
    checker = make_checker(robot, make_grid())
    assert not checker.is_valid(HOME + np.array([0, 0, 0, 2.0, 0, 0, 0]))


@pytest.mark.sim
def test_blocked_voxel_at_the_hand_collides(robot):
    centers, _ = robot.collision_spheres(HOME)
    hand_point = robot.tcp_pose(HOME)[0] - 0.07 * robot.tcp_pose(HOME)[1][:, 2]
    assert np.linalg.norm(centers - hand_point, axis=1).min() < 0.05
    assert not make_checker(robot, make_grid([hand_point])).is_valid(HOME)


@pytest.mark.sim
def test_fingers_use_the_finger_field(robot):
    centers, _ = robot.collision_spheres(HOME)
    fingertip = centers[robot.finger_sphere_mask][centers[robot.finger_sphere_mask, 2].argmin()]
    # Just below a fingertip sphere: close enough for the finger, clear of the hand.
    voxel = fingertip - [0, 0, 0.012]

    assert not make_checker(robot, make_grid([voxel])).is_valid(HOME)
    assert make_checker(robot, make_grid([voxel], finger_blocked_points=[])).is_valid(HOME)


@pytest.mark.sim
def test_attached_object_is_checked_in_the_finger_field(robot):
    position, rotation = robot.tcp_pose(HOME)
    below = position + 0.15 * rotation[:, 2]
    attached = (np.array([[0.0, 0.0, 0.15]]), np.array([0.03]))

    for grid, expected in [
        (make_grid([below]), False),
        (make_grid([below], finger_blocked_points=[]), True),
    ]:
        assert make_checker(robot, grid).is_valid(HOME)  # the arm alone is clear
        assert make_checker(robot, grid, attached_spheres=attached).is_valid(HOME) == expected
