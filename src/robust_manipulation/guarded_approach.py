"""The final approach, stopping when a finger touches something too early.

The camera's calibration error moves everything it sees by about 1 cm, while an
open finger has less than 1 cm to spare beside a wide object. No ranking of grasps
can see that error. The arm can feel it, though: a finger that lands on the object
on the way down says which way the object really sits. So the hand backs out,
moves a little toward that finger, and comes down again.

A real Panda detects the touch from its joint torque sensors; here the simulator's
contact forces stand in for that estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robust_manipulation.data import ConfigurationChecker, GraspCandidate, RobotModel
from robust_manipulation.planning.straight_line import is_path_valid, straight_line_path
from robust_manipulation.sim.execution import ExecutionResult, Executor

# Newtons on a finger that count as a touch, well above the noise of a torque estimate.
TOUCH_FORCE = 2.0
# Meters the hand shifts per correction. It is under twice the room beside the widest
# object the hand takes (68 mm in an 80 mm opening), so a shift cannot jump past it.
CORRECTION_STEP = 0.01
MAX_CORRECTIONS = 3
# Meters short of the goal below which the hand is where it wanted to be.
ARRIVED = 0.003
# Which way along the closing axis, the TCP's y, each finger sits. A finger that
# touches has the object reaching past it, so the hand moves further that way.
FINGER_SIDES = {"left_finger": 1.0, "right_finger": -1.0}


@dataclass
class ApproachResult:
    motions: list[ExecutionResult]  # every motion it took, in order
    corrections: int  # how many times the hand backed out and shifted


def guarded_approach(
    executor: Executor,
    robot: RobotModel,
    checker: ConfigurationChecker,
    candidate: GraspCandidate,
    approach_path: np.ndarray,
) -> ApproachResult:
    """Follow `approach_path` from the pre-grasp to the grasp, shifting away from early touches.

    A shifted approach is only taken if `checker` finds it free on the map, so a
    touch never leads the hand into unknown space. Otherwise, and after
    MAX_CORRECTIONS, the hand goes on to where it was heading.
    """
    goal = candidate.position
    path = approach_path
    motions = []
    for corrections in range(MAX_CORRECTIONS + 1):
        guard = TOUCH_FORCE if corrections < MAX_CORRECTIONS else None
        motion = executor.follow(path, finger_force_limit=guard)
        motions.append(motion)
        position, _ = robot.tcp_pose(motion.final_arm_qpos)
        if not motion.stopped_by or np.linalg.norm(goal - position) < ARRIVED:
            break

        retry = None
        # With both fingers touching there is no side to move to.
        if len(motion.stopped_by) == 1:
            (finger,) = motion.stopped_by
            shifted_goal = goal + CORRECTION_STEP * FINGER_SIDES[finger] * candidate.rotation[:, 1]
            retry = _retry_paths(robot, checker, candidate, motion.final_arm_qpos, shifted_goal)
        if retry is None:
            motions.append(executor.follow(path[-1:]))
            break
        goal, (retreat, path) = shifted_goal, retry
        # Unguarded: the finger is still touching as the hand starts to back out.
        motions.append(executor.follow(retreat))
    return ApproachResult(motions, corrections)


def _retry_paths(
    robot: RobotModel,
    checker: ConfigurationChecker,
    candidate: GraspCandidate,
    q_stopped: np.ndarray,
    goal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The way out of a touch and the next way down, onto `goal`.

    The retreat backs out to the pre-grasp height before it moves across above
    `goal`, so the hand does not drag the object. None if the map or IK rule
    either of them out.
    """
    position, _ = robot.tcp_pose(q_stopped)
    behind = candidate.pregrasp_position
    backed_out = position - (position - behind) @ candidate.approach * candidate.approach
    above = goal - candidate.pregrasp_distance * candidate.approach

    q = q_stopped
    legs = []
    for waypoint in (backed_out, above, goal):
        leg = straight_line_path(robot, q, waypoint, candidate.rotation)
        if leg is None:
            return None
        legs.append(leg)
        q = leg[-1]
    path = np.vstack([q_stopped, *legs])
    if not is_path_valid(checker, path):
        return None
    descent_length = len(legs[-1])
    return path[1:-descent_length], path[-descent_length:]
