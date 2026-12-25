"""Keep the grasps the arm can reach without collision (reframe term 5)."""

from __future__ import annotations

import numpy as np

from robust_manipulation.data import ConfigurationChecker, GraspCandidate, RobotModel


def reachable_grasps(
    candidates: list[GraspCandidate],
    robot: RobotModel,
    pregrasp_checker: ConfigurationChecker,
    grasp_checker: ConfigurationChecker,
    q_seed: np.ndarray,
    limit: int | None = None,
) -> list[tuple[GraspCandidate, np.ndarray, np.ndarray]]:
    """(candidate, q_pregrasp, q_grasp) for each usable candidate, in the given order.

    `grasp_checker` is the one that applies D2's finger exception. The straight
    motion from pre-grasp to grasp is not checked here. Stops after `limit` hits.
    """
    reachable = []
    for candidate in candidates:
        if limit is not None and len(reachable) >= limit:
            break
        q_pregrasp = robot.solve_ik(candidate.pregrasp_position, candidate.rotation, q_seed)
        if q_pregrasp is None or not pregrasp_checker.is_valid(q_pregrasp):
            continue
        # Seeding from the pre-grasp keeps the arm in the same posture for the approach.
        q_grasp = robot.solve_ik(candidate.position, candidate.rotation, q_pregrasp)
        if q_grasp is None or not grasp_checker.is_valid(q_grasp):
            continue
        reachable.append((candidate, q_pregrasp, q_grasp))
    return reachable
