import numpy as np

from robust_manipulation.data import GraspCandidate
from robust_manipulation.grasping.filtering import reachable_grasps


class FakeRobot:
    """Encodes the target x in the first joint; x = 1 is out of reach."""

    def solve_ik(self, position, rotation, q_seed):
        if position[0] == 1.0:
            return None
        return np.array([position[0], position[2], q_seed[0], 0, 0, 0, 0])


class FakeChecker:
    def __init__(self, rejected_x):
        self.rejected_x = rejected_x

    def is_valid(self, q):
        return q[0] != self.rejected_x


def _candidate(x):
    rotation = np.diag([1.0, -1.0, -1.0])  # approach straight down
    return GraspCandidate(position=np.array([x, 0.0, 0.05]), rotation=rotation, width=0.05)


def test_keeps_rank_order_and_drops_unreachable_or_colliding():
    candidates = [_candidate(x) for x in (0.6, 1.0, 0.3, 0.4, 0.5)]

    found = reachable_grasps(
        candidates, FakeRobot(), FakeChecker(rejected_x=0.3), FakeChecker(rejected_x=0.4), np.zeros(7)
    )

    assert [c.position[0] for c, _, _ in found] == [0.6, 0.5]
    _, q_pregrasp, q_grasp = found[0]
    assert q_pregrasp[1] > q_grasp[1]  # the pre-grasp is backed off upward
    assert q_grasp[2] == q_pregrasp[0]  # grasp IK is seeded from the pre-grasp


def test_limit_stops_early():
    candidates = [_candidate(x) for x in (0.6, 0.5, 0.4)]
    checker = FakeChecker(rejected_x=None)

    found = reachable_grasps(candidates, FakeRobot(), checker, checker, np.zeros(7), limit=2)

    assert [c.position[0] for c, _, _ in found] == [0.6, 0.5]
