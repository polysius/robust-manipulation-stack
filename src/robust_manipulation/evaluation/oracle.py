"""Collision checks against the simulator's true geometry, for metrics.

D4 defines a plan as false-blocked when the stack finds no path but the same
planner, checking against ground truth with ten times the budget, does. The
adapter below gives the planner that ground-truth view.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.sim.ground_truth import GroundTruth, interpolate_joints


class GroundTruthChecker:
    """ConfigurationChecker backed by MuJoCo's collision pass on the true scene."""

    def __init__(
        self,
        ground_truth: GroundTruth,
        robot: PandaModel,
        edge_step: float,
        setup_name: str,
        allowed_body_ids: Iterable[int] = (),
    ) -> None:
        self.ground_truth = ground_truth
        self.robot = robot
        self.edge_step = edge_step
        self.allowed_body_ids = tuple(allowed_body_ids)
        self.cache_key = ("ground_truth", setup_name, self.allowed_body_ids)
        self.num_checks = 0

    def is_valid(self, q: np.ndarray) -> bool:
        self.num_checks += 1
        # Ground truth ignores self-collision, so the robot model adds it.
        if self.robot.self_collides(q):
            return False
        return not self.ground_truth.config_collides(q, self.allowed_body_ids)

    def is_edge_valid(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        return all(self.is_valid(q) for q in interpolate_joints(q_from, q_to, self.edge_step))


def path_collides(
    ground_truth: GroundTruth, path: np.ndarray, step: float, allowed_body_ids: Iterable[int] = ()
) -> bool:
    """Whether any segment of a joint path collides in the true scene."""
    allowed = tuple(allowed_body_ids)
    path = np.atleast_2d(path)
    return any(
        ground_truth.edge_collides(path[i], path[i + 1], step, allowed) for i in range(len(path) - 1)
    )
