"""The final approach, stopping when a finger touches something too early.

The camera's calibration error moves everything it sees by about 1 cm, while an
open finger has less than 1 cm to spare beside a wide object. No ranking of grasps
can see that error. The arm can feel it, though: a finger that lands on the object
on the way down says which way the object really sits. So the hand backs out,
moves a little toward that finger, and comes down again.

A shift does not always help: an object wider than the open hand is touched again
and again. The hand then goes on slowly, pushing with whatever force the arm needs.
With `give_up_when_pressing` it stops at PRESS_LIMIT instead, backs out and reports
that it gave the grasp up.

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
# Newtons on a finger at which the hand gives up on a grasp. The Franka Hand's manual
# rates it for 70 N of continuous grasp force (140 N at most). This is half of 70 N, so
# it stays within the rating whether that figure counts one finger or both.
PRESS_LIMIT = 35.0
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
    # The way up after closing, ending at the planned lift where the transfer starts.
    # None if the hand gave up, since there is then nothing to close on or lift.
    lift_path: np.ndarray | None
    gave_up: bool = False  # the hand pressed too hard short of the grasp and backed out


def guarded_approach(
    executor: Executor,
    robot: RobotModel,
    checker: ConfigurationChecker,
    candidate: GraspCandidate,
    approach_path: np.ndarray,
    q_lift: np.ndarray,
    give_up_when_pressing: bool = False,
) -> ApproachResult:
    """Follow `approach_path` from the pre-grasp to the grasp, shifting away from early touches.

    `q_lift` is the planned lift above the grasp. A shift is only taken if `checker`
    finds the way back out, the way down and the lift from the new grasp all free
    on the map, so a touch leads the hand nowhere the approach itself could not go:
    under D2, never into unknown space, and with `fingers_enter_unknown` the
    fingers alone may enter it. Otherwise, and after MAX_CORRECTIONS, the hand
    goes on slowly along the line it was on.

    With `give_up_when_pressing`, a finger that presses with more than PRESS_LIMIT
    on that last way down stops the hand, which then backs out along the line.
    """
    goal = candidate.position
    path = approach_path
    way_down = path  # from the pre-grasp height to the goal, for backing out again
    lift_path = q_lift[None]
    motions = []
    for corrections in range(MAX_CORRECTIONS + 1):
        if corrections < MAX_CORRECTIONS:
            motion = executor.follow(path, finger_force_limit=TOUCH_FORCE)
        else:
            motion = _go_on(executor, path, give_up_when_pressing)
        motions.append(motion)
        # The last way down is not a touch to correct, however it ended.
        if corrections == MAX_CORRECTIONS or not _stopped_short(robot, motion, goal):
            break

        retry = None
        # With both fingers touching there is no side to move to.
        if len(motion.stopped_by) == 1:
            (finger,) = motion.stopped_by
            shifted_goal = goal + CORRECTION_STEP * FINGER_SIDES[finger] * candidate.rotation[:, 1]
            retry = _retry_paths(robot, checker, candidate, motion.final_arm_qpos, shifted_goal, q_lift)
        if retry is None:
            # Slowly, since the finger is pressing on whatever stopped it, and only
            # along the waypoints still ahead, which the map already found free.
            ahead = _waypoints_ahead(robot, path, motion.final_arm_qpos, candidate.approach)
            motions.append(_go_on(executor, ahead, give_up_when_pressing))
            break
        goal, (retreat, path, lift_path) = shifted_goal, retry
        # Unguarded: the finger is still touching as the hand starts to back out.
        motions.append(executor.follow(retreat))
        way_down = np.vstack([retreat[-1], path])

    # A touch that stops the hand short has been shifted away from or gone on past
    # by now, so only PRESS_LIMIT can have left it there.
    if give_up_when_pressing and _stopped_short(robot, motions[-1], goal):
        back_out = _waypoints_behind(robot, way_down, motions[-1].final_arm_qpos, candidate.approach)
        motions.append(executor.follow(back_out))
        return ApproachResult(motions, corrections, lift_path=None, gave_up=True)
    return ApproachResult(motions, corrections, lift_path)


def _go_on(executor: Executor, path: np.ndarray, give_up_when_pressing: bool) -> ExecutionResult:
    """Carry on slowly past a touch, to the end of `path` or until pressing too hard."""
    if not give_up_when_pressing:
        return executor.follow(path, slow=True)
    # A blocked hand also presses while the arm settles short of its goal.
    return executor.follow(path, finger_force_limit=PRESS_LIMIT, limit_while_settling=True)


def _stopped_short(robot: RobotModel, motion: ExecutionResult, goal: np.ndarray) -> bool:
    """A finger's force ended `motion` before the hand was where it wanted to be."""
    position, _ = robot.tcp_pose(motion.final_arm_qpos)
    return bool(motion.stopped_by) and bool(np.linalg.norm(goal - position) >= ARRIVED)


def _waypoints_ahead(
    robot: RobotModel, path: np.ndarray, q_stopped: np.ndarray, approach: np.ndarray
) -> np.ndarray:
    """The waypoints of `path` the hand has not yet passed along the approach axis."""
    position, _ = robot.tcp_pose(q_stopped)
    ahead = [q for q in path if (robot.tcp_pose(q)[0] - position) @ approach > 0]
    return np.array(ahead) if ahead else path[-1:]


def _waypoints_behind(
    robot: RobotModel, path: np.ndarray, q_stopped: np.ndarray, approach: np.ndarray
) -> np.ndarray:
    """The waypoints of `path` the hand has passed, nearest first: the way back out."""
    position, _ = robot.tcp_pose(q_stopped)
    behind = [q for q in path if (robot.tcp_pose(q)[0] - position) @ approach < 0]
    return np.array(behind[::-1]) if behind else path[:1]


def _retry_paths(
    robot: RobotModel,
    checker: ConfigurationChecker,
    candidate: GraspCandidate,
    q_stopped: np.ndarray,
    goal: np.ndarray,
    q_lift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The way out of a touch, the next way down onto `goal`, and the lift from there.

    The retreat backs out to the pre-grasp height before it moves across above
    `goal`, so the hand does not drag the object. The lift rises from `goal` as
    high as the planned one, then moves across to `q_lift`, where the planned
    transfer starts. None if the map or IK rule any of them out.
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

    lift_rise = robot.tcp_pose(q_lift)[0] - candidate.position
    q_up = robot.solve_ik(goal + lift_rise, candidate.rotation, q)
    if q_up is None or not is_path_valid(checker, np.array([q, q_up, q_lift])):
        return None
    descent_length = len(legs[-1])
    return path[1:-descent_length], path[-descent_length:], np.array([q_up, q_lift])
