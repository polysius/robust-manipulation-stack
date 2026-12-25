import numpy as np
import pytest

from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.straight_line import WAYPOINT_SPACING, straight_line_path

pytestmark = pytest.mark.sim

TOP_DOWN = np.diag([1.0, -1.0, -1.0])
SEED = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


def off_line(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """The largest distance of any point from the line through start and end."""
    direction = (end - start) / np.linalg.norm(end - start)
    offsets = points - start
    return float(np.linalg.norm(offsets - np.outer(offsets @ direction, direction), axis=1).max())


def test_the_tcp_stays_on_the_line_between_the_waypoints_too(robot):
    start, end = np.array([0.55, -0.25, 0.20]), np.array([0.55, -0.25, 0.05])
    q_from = robot.solve_ik(start, TOP_DOWN, SEED)

    path = np.vstack([q_from, straight_line_path(robot, q_from, end, TOP_DOWN)])

    between = [a + (b - a) * s for a, b in zip(path[:-1], path[1:]) for s in np.linspace(0, 1, 9)]
    points = np.array([robot.tcp_pose(q)[0] for q in between])
    assert off_line(points, start, end) < 0.003
    assert np.linalg.norm(points[-1] - end) < 0.003
    assert len(path) - 1 >= np.linalg.norm(end - start) / WAYPOINT_SPACING


def test_an_unreachable_end_gives_no_path(robot):
    q_from = robot.solve_ik(np.array([0.5, 0.0, 0.3]), TOP_DOWN, SEED)

    assert straight_line_path(robot, q_from, np.array([1.5, 0.0, 0.3]), TOP_DOWN) is None
