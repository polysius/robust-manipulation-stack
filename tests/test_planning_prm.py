import numpy as np
import pytest

from robust_manipulation.config import PlannerConfig
from robust_manipulation.planning.prm import LazyPRM
from robust_manipulation.planning.samplers import UniformSampler

LIMITS = np.array([[0.0, 1.0], [0.0, 1.0]])
START = np.array([0.1, 0.5])
GOAL = np.array([0.9, 0.5])


class BoxChecker:
    """A 2-D joint space with rectangular obstacles, each (x_min, y_min, x_max, y_max)."""

    def __init__(self, boxes, key="boxes"):
        self.boxes = boxes
        self.cache_key = (key,)
        self.num_checks = 0

    def is_valid(self, q):
        self.num_checks += 1
        return not any(
            x0 <= q[0] <= x1 and y0 <= q[1] <= y1 for x0, y0, x1, y1 in self.boxes
        )

    def is_edge_valid(self, q_from, q_to):
        steps = max(int(np.ceil(np.abs(q_to - q_from).max() / 0.01)), 1)
        return all(self.is_valid(q_from + (q_to - q_from) * i / steps) for i in range(steps + 1))


EMPTY = []
WALL = [(0.45, 0.0, 0.55, 0.8)]  # leaves a gap at the top
THIN_WALL = [(0.49, 0.0, 0.51, 0.8)]  # thinner than the node spacing, so edges cross it
CLOSED_WALL = [(0.45, 0.0, 0.55, 1.0)]


def make_prm(**overrides):
    config = PlannerConfig(num_samples=300, k_neighbors=8, **overrides)
    prm = LazyPRM(LIMITS, UniformSampler(LIMITS, np.random.default_rng(0)), config)
    prm.build(BoxChecker(EMPTY, key="empty"))  # edges cross the walls added later
    return prm


def assert_path_is_valid(path, boxes):
    np.testing.assert_array_equal(path[0], START)
    np.testing.assert_array_equal(path[-1], GOAL)
    checker = BoxChecker(boxes)
    for q_from, q_to in zip(path, path[1:]):
        assert checker.is_edge_valid(q_from, q_to)


def test_plans_around_an_obstacle():
    result = make_prm().query(START, GOAL, BoxChecker(WALL))

    assert result.solved
    assert_path_is_valid(result.path, WALL)
    assert result.path[:, 1].max() > 0.8
    assert result.stats["reason"] is None
    assert result.stats["edges_checked"] > 0
    assert result.stats["search_iterations"] > 1


def test_straight_line_is_returned_when_nothing_is_in_the_way():
    result = make_prm().query(START, GOAL, BoxChecker(EMPTY))
    np.testing.assert_array_equal(result.path, [START, GOAL])


def test_reports_no_path_and_blocked_ends():
    prm = make_prm()

    result = prm.query(START, GOAL, BoxChecker(CLOSED_WALL))
    assert not result.solved
    assert result.stats["reason"] == "no_path"

    result = prm.query(np.array([0.5, 0.5]), GOAL, BoxChecker(WALL))
    assert result.stats["reason"] == "start_invalid"


def test_never_returns_a_path_through_an_invalid_edge():
    result = make_prm().query(START, GOAL, BoxChecker(THIN_WALL))

    assert result.solved
    assert_path_is_valid(result.path, THIN_WALL)


def test_each_cache_key_has_its_own_edge_results():
    prm = make_prm()
    prm.query(START, GOAL, BoxChecker(THIN_WALL, key="wall"))
    assert False in prm.edge_cache[("wall",)].values()

    open_result = prm.query(START, GOAL, BoxChecker(EMPTY, key="open"))
    np.testing.assert_array_equal(open_result.path, [START, GOAL])
    assert False not in prm.edge_cache[("open",)].values()

    # The first setup's answers are reused and still apply.
    again = prm.query(START, GOAL, BoxChecker(THIN_WALL, key="wall"))
    assert_path_is_valid(again.path, THIN_WALL)


def test_stops_at_the_collision_check_budget():
    checker = BoxChecker(WALL)
    prm = make_prm(max_collision_checks=300)

    result = prm.query(START, GOAL, checker)

    assert not result.solved
    assert result.stats["reason"] == "budget"
    # The budget is tested between edges, so one edge can run past it.
    assert 300 <= result.stats["collision_checks"] < 300 + 150
    assert checker.num_checks == result.stats["collision_checks"]


def test_query_requires_a_built_roadmap():
    prm = LazyPRM(LIMITS, UniformSampler(LIMITS, np.random.default_rng(0)), PlannerConfig())
    with pytest.raises(RuntimeError):
        prm.query(START, GOAL, BoxChecker(EMPTY))
