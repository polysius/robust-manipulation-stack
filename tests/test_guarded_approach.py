import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.data import GraspCandidate
from robust_manipulation.guarded_approach import TOUCH_FORCE, guarded_approach
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.straight_line import straight_line_path
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

pytestmark = pytest.mark.sim

# TCP z down, fingers closing along world y: the left finger is on the -y side.
TOP_DOWN = np.diag([1.0, -1.0, -1.0])
CAN = "005_tomato_soup_can"
SEED = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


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


@pytest.fixture(autouse=True)
def fresh_scene(scene):
    scene.reset()


def aim_beside_the_can(scene, robot, offset_y):
    """A top grasp `offset_y` off the can, the arm already at its pre-grasp."""
    center = scene.data.xipos[scene.target_body_id][:2]
    candidate = GraspCandidate(np.array([center[0], center[1] + offset_y, 0.07]), TOP_DOWN, width=0.066)
    candidate.pregrasp_distance = 0.12
    q_pregrasp = robot.solve_ik(candidate.pregrasp_position, TOP_DOWN, SEED)
    path = straight_line_path(robot, q_pregrasp, candidate.position, TOP_DOWN)
    executor = Executor(scene)
    executor.open_gripper()
    executor.follow(q_pregrasp[None])
    return executor, candidate, np.vstack([q_pregrasp, path])


def test_a_finger_landing_on_the_object_stops_the_arm_and_is_named(scene, robot):
    # 16 mm toward -y puts the can's +y side under the right finger.
    executor, candidate, path = aim_beside_the_can(scene, robot, offset_y=-0.016)

    result = executor.follow(path, finger_force_limit=TOUCH_FORCE)

    assert result.stopped_by == {"right_finger"}
    assert not result.reached
    assert robot.tcp_pose(result.final_arm_qpos)[0][2] > candidate.position[2] + 0.01


@pytest.mark.parametrize("offset_y", [-0.016, 0.016])
def test_the_hand_shifts_toward_the_touching_finger_and_picks_the_object(scene, robot, offset_y):
    executor, candidate, path = aim_beside_the_can(scene, robot, offset_y)

    approach = guarded_approach(executor, robot, Checker(free=True), candidate, path)
    reached = robot.tcp_pose(approach.motions[-1].final_arm_qpos)[0]
    executor.close_gripper()
    q_lift = robot.solve_ik(reached + [0.0, 0.0, 0.2], TOP_DOWN, approach.motions[-1].final_arm_qpos)
    executor.follow(q_lift[None])

    assert approach.corrections >= 1
    assert not approach.motions[-1].stopped_by
    assert abs(reached[1] - candidate.position[1]) > 0.005
    assert np.sign(reached[1] - candidate.position[1]) == -np.sign(offset_y)
    assert executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)


def test_a_shift_the_map_rules_out_is_not_taken(scene, robot):
    executor, candidate, path = aim_beside_the_can(scene, robot, offset_y=-0.016)

    approach = guarded_approach(executor, robot, Checker(free=False), candidate, path)

    reached = robot.tcp_pose(approach.motions[-1].final_arm_qpos)[0]
    assert approach.corrections == 0
    assert abs(reached[1] - candidate.position[1]) < 0.01
