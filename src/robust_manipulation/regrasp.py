"""Notice a failed grasp from the gripper alone, get clear, and avoid repeating it.

A real robot has no ground truth. What it can read is how far apart its fingers
are: closed on an object they stop at its width, closed on air they meet. Read
after closing and again after the lift, that separates a miss from a slip.
"""

from __future__ import annotations

import numpy as np

from robust_manipulation.config import RegraspConfig
from robust_manipulation.data import ConfigurationChecker, GraspCandidate
from robust_manipulation.planning.prm import LazyPRM
from robust_manipulation.sim.execution import ExecutionResult, Executor


def detect_failed_grasp(closed_width: float, lifted_width: float, empty_width: float) -> str | None:
    """"empty", "slipped" or None, from the finger opening after closing and after the lift."""
    if closed_width <= empty_width:
        return "empty"
    # The fingers only stopped short because of the object, so meeting now means it left.
    if lifted_width <= empty_width:
        return "slipped"
    return None


def skip_near_failed(
    candidates: list[GraspCandidate], failed: list[GraspCandidate], config: RegraspConfig
) -> list[GraspCandidate]:
    """The candidates, in their order, without those close to a failed one."""
    return [c for c in candidates if not any(_is_near(c, f, config) for f in failed)]


def _is_near(candidate: GraspCandidate, failed: GraspCandidate, config: RegraspConfig) -> bool:
    if np.linalg.norm(candidate.position - failed.position) > config.skip_distance:
        return False
    min_cosine = np.cos(np.radians(config.skip_angle_degrees))
    closing_cosine = candidate.rotation[:, 1] @ failed.rotation[:, 1]
    # Swapping the two fingers is the same grasp, so only the closing line counts.
    return bool(candidate.approach @ failed.approach >= min_cosine and abs(closing_cosine) >= min_cosine)


def return_to_start(
    executor: Executor,
    planner: LazyPRM,
    checker: ConfigurationChecker,
    q_start: np.ndarray,
) -> tuple[list[ExecutionResult], np.ndarray] | None:
    """Open the gripper and bring the arm back to where it can see the table again.

    Returns the motions and the planned path home. The hand has already backed
    out of the object, because it has been lifted. The way home is planned on the
    map from here. None, after opening the gripper, if the planner finds no way:
    retracing the way the arm came would take the open hand back down beside an
    object it may just have knocked over.
    """
    opened = executor.open_gripper()
    home = planner.query(opened.final_arm_qpos, q_start, checker)
    if not home.solved:
        return None
    return [opened, executor.follow(home.path)], home.path
