import mujoco
import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.data import GraspCandidate
from robust_manipulation.guarded_approach import PRESS_LIMIT, TOUCH_FORCE, guarded_approach
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.straight_line import straight_line_path
from robust_manipulation.sim.execution import ExecutionResult, Executor
from robust_manipulation.sim.scene import (
    FINGER_BODY_NAMES,
    ObjectPlacement,
    SceneSpec,
    build_scene,
)

# TCP z down, fingers closing along world y: the left finger is on the -y side.
TOP_DOWN = np.diag([1.0, -1.0, -1.0])
CAN = "005_tomato_soup_can"
SEED = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
LIFT = 0.2


class Checker:
    """A map that calls every motion free, or every motion blocked."""

    def __init__(self, free: bool) -> None:
        self.free = free

    def is_edge_valid(self, q_from, q_to) -> bool:
        return self.free


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


@pytest.fixture(scope="module")
def scene():
    spec = SceneSpec([ObjectPlacement(CAN, "ycb", (0.50, 0.05))], target=CAN)
    return build_scene(spec, StackConfig())


@pytest.fixture
def fresh_scene(scene):
    scene.reset()


def aim_beside_the_can(scene, robot, offset_y):
    """A top grasp `offset_y` off the can and its planned lift, the arm already at its pre-grasp."""
    center = scene.data.xipos[scene.target_body_id][:2]
    candidate = GraspCandidate(np.array([center[0], center[1] + offset_y, 0.07]), TOP_DOWN, width=0.066)
    candidate.pregrasp_distance = 0.12
    q_pregrasp = robot.solve_ik(candidate.pregrasp_position, TOP_DOWN, SEED)
    path = straight_line_path(robot, q_pregrasp, candidate.position, TOP_DOWN)
    q_lift = robot.solve_ik(candidate.position + [0.0, 0.0, LIFT], TOP_DOWN, path[-1])
    executor = Executor(scene)
    executor.open_gripper()
    executor.follow(q_pregrasp[None])
    return executor, candidate, np.vstack([q_pregrasp, path]), q_lift


@pytest.mark.sim
@pytest.mark.usefixtures("fresh_scene")
def test_a_finger_landing_on_the_object_stops_the_arm_and_is_named(scene, robot):
    # 16 mm toward -y puts the can's +y side under the right finger.
    executor, candidate, path, _ = aim_beside_the_can(scene, robot, offset_y=-0.016)

    result = executor.follow(path, finger_force_limit=TOUCH_FORCE)

    assert result.stopped_by == {"right_finger"}
    assert not result.reached
    assert robot.tcp_pose(result.final_arm_qpos)[0][2] > candidate.position[2] + 0.01


@pytest.mark.sim
@pytest.mark.usefixtures("fresh_scene")
@pytest.mark.parametrize("offset_y", [-0.016, 0.016])
def test_the_hand_shifts_toward_the_touching_finger_and_picks_the_object(scene, robot, offset_y):
    executor, candidate, path, q_lift = aim_beside_the_can(scene, robot, offset_y)

    approach = guarded_approach(executor, robot, Checker(free=True), candidate, path, q_lift)
    reached = robot.tcp_pose(approach.motions[-1].final_arm_qpos)[0]
    executor.close_gripper()
    executor.follow(approach.lift_path)

    assert approach.corrections >= 1
    # The lift rises straight above where the hand closed, then rejoins the plan.
    lifted = robot.tcp_pose(approach.lift_path[0])[0]
    assert np.allclose(lifted[:2], reached[:2], atol=0.005)
    assert np.allclose(approach.lift_path[-1], q_lift)
    assert not approach.motions[-1].stopped_by
    assert abs(reached[1] - candidate.position[1]) > 0.005
    assert np.sign(reached[1] - candidate.position[1]) == -np.sign(offset_y)
    assert executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)


@pytest.mark.sim
@pytest.mark.usefixtures("fresh_scene")
def test_a_shift_the_map_rules_out_is_not_taken(scene, robot):
    executor, candidate, path, q_lift = aim_beside_the_can(scene, robot, offset_y=-0.016)

    approach = guarded_approach(executor, robot, Checker(free=False), candidate, path, q_lift)

    reached = robot.tcp_pose(approach.motions[-1].final_arm_qpos)[0]
    assert approach.corrections == 0
    assert abs(reached[1] - candidate.position[1]) < 0.01
    assert np.array_equal(approach.lift_path, q_lift[None])


class StraightDownRobot:
    """A stand-in arm whose TCP sits at the first three joint values, pointing down."""

    def tcp_pose(self, q):
        return np.asarray(q[:3], dtype=float), TOP_DOWN


class TouchedByBothFingers:
    """Records each follow; the first guarded one stops halfway with both fingers touching."""

    def __init__(self) -> None:
        self.calls = []

    def follow(self, path, finger_force_limit=None, slow=False):
        path = np.atleast_2d(path)
        self.calls.append((path, finger_force_limit, slow))
        stops = finger_force_limit is not None and len(self.calls) == 1
        final = path[len(path) // 2] if stops else path[-1]
        stopped_by = frozenset({"left_finger", "right_finger"}) if stops else frozenset()
        return ExecutionResult(False, stops, reached=not stops, final_arm_qpos=final, stopped_by=stopped_by)


def test_with_both_fingers_touching_the_hand_goes_on_slowly_along_the_checked_line():
    heights = np.arange(0.20, 0.06, -0.02)
    path = np.array([[0.5, 0.0, z, 0.0, 0.0, 0.0, 0.0] for z in heights])
    candidate = GraspCandidate(path[-1, :3].copy(), TOP_DOWN, width=0.05)
    executor = TouchedByBothFingers()

    approach = guarded_approach(executor, StraightDownRobot(), Checker(free=True), candidate, path, path[0])

    (_, first_limit, _), (rest, rest_limit, rest_slow) = executor.calls
    stopped_at = len(path) // 2
    assert first_limit == TOUCH_FORCE
    assert rest_limit is None and rest_slow
    # Every waypoint still below the hand, not one jump to the goal.
    assert np.array_equal(rest, path[stopped_at + 1:])
    assert approach.corrections == 0


class PressesOnTheWayDown:
    """Both fingers touch a third of the way down. Going on from there, a finger comes
    to press past PRESS_LIMIT at the waypoint `jams_at`, or never if it is None."""

    def __init__(self, path: np.ndarray, jams_at: int | None) -> None:
        self.path = path
        self.jams_at = jams_at
        self.calls = []

    def follow(self, path, finger_force_limit=None, slow=False, limit_while_settling=False):
        path = np.atleast_2d(path)
        self.calls.append((path, finger_force_limit, slow))
        stop_at = {TOUCH_FORCE: len(self.path) // 3, PRESS_LIMIT: self.jams_at}.get(finger_force_limit)
        stopped_by = frozenset() if stop_at is None else frozenset({"left_finger", "right_finger"})
        final = path[-1] if stop_at is None else self.path[stop_at]
        return ExecutionResult(False, True, final_arm_qpos=final, stopped_by=stopped_by)


def approach_that_presses(jams_at: int | None, give_up_when_pressing: bool):
    heights = np.arange(0.20, 0.06, -0.01)
    path = np.array([[0.5, 0.0, z, 0.0, 0.0, 0.0, 0.0] for z in heights])
    candidate = GraspCandidate(path[-1, :3].copy(), TOP_DOWN, width=0.05)
    executor = PressesOnTheWayDown(path, jams_at)
    approach = guarded_approach(
        executor, StraightDownRobot(), Checker(free=True), candidate, path, path[0], give_up_when_pressing
    )
    return approach, executor.calls, path


def test_pressing_too_hard_short_of_the_grasp_backs_out_along_the_line():
    approach, calls, path = approach_that_presses(jams_at=9, give_up_when_pressing=True)

    assert approach.gave_up and approach.lift_path is None
    _, (_, going_on_limit, _), (back_out, back_out_limit, _) = calls
    assert going_on_limit == PRESS_LIMIT
    # Every waypoint the hand passed, nearest first, ending at the pre-grasp.
    assert back_out_limit is None
    assert np.array_equal(back_out, path[:9][::-1])


@pytest.mark.parametrize("jams_at", [None, -1])
def test_a_hand_that_gets_down_does_not_give_up(jams_at):
    # Never pressing too hard, and pressing only once the hand is where it wanted to be.
    approach, calls, path = approach_that_presses(jams_at, give_up_when_pressing=True)

    assert not approach.gave_up
    assert len(calls) == 2
    assert np.array_equal(approach.lift_path, path[:1])


def test_without_the_flag_the_hand_goes_on_whatever_it_presses_with():
    approach, calls, _ = approach_that_presses(jams_at=9, give_up_when_pressing=False)

    assert not approach.gave_up
    (_, rest_limit, rest_slow) = calls[-1]
    assert len(calls) == 2 and rest_limit is None and rest_slow


SUGAR_BOX = "004_sugar_box"
SUGAR_BOX_SPEC = SceneSpec([ObjectPlacement(SUGAR_BOX, "ycb", (0.50, 0.05))], target=SUGAR_BOX)
# The Franka Hand's rated continuous grasp force, newtons.
RATED_FORCE = 70.0


def press_on_the_fingers(executor) -> list[float]:
    """Record, at every step, the hardest any one finger is pressed."""
    scene = executor.scene
    fingers = {scene.model.body(name).id for name in FINGER_BODY_NAMES}
    presses, wrench, step = [], np.zeros(6), executor._step

    def measured_step(contacts):
        step(contacts)
        forces = dict.fromkeys(fingers, 0.0)
        for index, contact in enumerate(scene.data.contact):
            touching = fingers & {int(scene.model.geom_bodyid[g]) for g in contact.geom}
            if len(touching) == 1:
                mujoco.mj_contactForce(scene.model, scene.data, index, wrench)
                forces[touching.pop()] += wrench[0]
        presses.append(max(forces.values()))

    executor._step = measured_step
    return presses


@pytest.mark.sim
def test_a_grasp_wider_than_the_hand_backs_out_before_the_rated_force(robot):
    scene = build_scene(SUGAR_BOX_SPEC, StackConfig())
    # A top grasp across the box's 91 mm side, 25 mm below its 176 mm top. The box
    # stands turned 2 degrees from the world's axes.
    closing = np.array([np.sin(np.radians(2)), np.cos(np.radians(2)), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    rotation = np.column_stack([np.cross(closing, down), closing, down])
    candidate = GraspCandidate(np.array([0.496, 0.052, 0.151]), rotation, width=0.079)
    q_pregrasp = robot.solve_ik(candidate.pregrasp_position, rotation, SEED)
    path = np.vstack([q_pregrasp, straight_line_path(robot, q_pregrasp, candidate.position, rotation)])
    q_lift = robot.solve_ik(candidate.position + [0.0, 0.0, LIFT], rotation, path[-1])
    executor = Executor(scene)
    executor.open_gripper()
    executor.follow(q_pregrasp[None])
    presses = press_on_the_fingers(executor)

    approach = guarded_approach(
        executor, robot, Checker(free=True), candidate, path, q_lift, give_up_when_pressing=True
    )

    assert approach.gave_up
    # It reached the limit, and the arm's last step past it stayed far inside the rating.
    assert PRESS_LIMIT < max(presses) < RATED_FORCE
    assert presses[-1] == 0.0
    backed_out = robot.tcp_pose(approach.motions[-1].final_arm_qpos)[0]
    assert backed_out[2] == pytest.approx(candidate.pregrasp_position[2], abs=0.01)
