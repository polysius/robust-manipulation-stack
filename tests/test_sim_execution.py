import mujoco
import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.scene import (
    TCP_SITE_NAME,
    ObjectPlacement,
    SceneSpec,
    build_scene,
)

pytestmark = pytest.mark.sim

TOP_DOWN = np.diag([1.0, -1.0, -1.0])  # TCP z down, fingers closing along world y
CAN = "005_tomato_soup_can"
# Menagerie's home pose, hand over the table: a seed from which the unconstrained
# IK below stays inside the joint limits.
IK_SEED = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


@pytest.fixture(scope="module")
def scene():
    spec = SceneSpec(
        placements=[
            ObjectPlacement(CAN, "ycb", (0.50, 0.05)),
            ObjectPlacement("box_0", "box", (0.50, -0.25), size=(0.06, 0.06, 0.1)),
        ],
        target=CAN,
    )
    return build_scene(spec, StackConfig())


@pytest.fixture(autouse=True)
def fresh_scene(scene):
    scene.reset()


def solve_ik(scene, position, rotation, q_seed):
    """Damped least squares on the TCP site, good enough for a scripted grasp."""
    model, data = scene.model, mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    site = model.site(TCP_SITE_NAME).id
    addresses = scene.arm_qpos_addresses
    q = np.array(q_seed, dtype=float)
    jac_position, jac_rotation = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(200):
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        current = data.site_xmat[site].reshape(3, 3)
        turn = 0.5 * sum(np.cross(current[:, i], rotation[:, i]) for i in range(3))
        error = np.concatenate([position - data.site_xpos[site], turn])
        if np.linalg.norm(error) < 1e-4:
            return q
        mujoco.mj_jacSite(model, data, jac_position, jac_rotation, site)
        jacobian = np.vstack([jac_position, jac_rotation])[:, :7]  # the arm's dofs come first
        q += jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), error)
    raise AssertionError("IK did not converge")


def top_down_path(scene, xy, heights, q_seed):
    """Joint waypoints that put the TCP at each height above xy."""
    path = []
    for height in heights:
        q_seed = solve_ik(scene, np.array([*xy, height]), TOP_DOWN, q_seed)
        path.append(q_seed)
    return np.array(path)


def grasp_the_can(scene, executor):
    xy = scene.data.xipos[scene.target_body_id][:2].copy()
    above = top_down_path(scene, xy, [0.25], IK_SEED)
    # The hand's palm sits 4 cm above the TCP, so grasp high enough to clear the 10 cm can.
    down = top_down_path(scene, xy, np.linspace(0.22, 0.07, 9), above[-1])
    approach = executor.follow(np.vstack([above, down]))
    closing = executor.close_gripper()
    lift = executor.follow(top_down_path(scene, xy, np.linspace(0.09, 0.27, 10), down[-1]))
    return approach, closing, lift


def test_free_path_finishes_without_contact(scene):
    goal = scene.arm_qpos + np.array([0.4, -0.1, 0.0, 0.1, 0.0, 0.0, 0.3])

    result = Executor(scene).follow(np.array([scene.arm_qpos, goal]))

    assert result.reached and not result.collided and not result.touched_target
    np.testing.assert_allclose(result.final_arm_qpos, goal, atol=0.01)


def test_driving_into_the_table_is_reported(scene):
    path = top_down_path(scene, (0.45, 0.3), [0.2, 0.03, -0.02], IK_SEED)

    result = Executor(scene).follow(path)

    assert result.collided
    assert "world" in {c.other_body for c in result.contacts}


def test_top_down_grasp_lifts_the_can_by_friction(scene):
    executor = Executor(scene)

    approach, closing, lift = grasp_the_can(scene, executor)

    assert not approach.collided and not approach.touched_target
    assert not closing.collided and closing.touched_target
    assert not lift.collided
    assert 0.05 < closing.finger_opening < 0.08
    assert executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)


def test_weld_attach_holds_the_target_until_the_gripper_opens(scene):
    executor = Executor(scene, weld_attach=True)
    grasp_the_can(scene, executor)
    assert executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)

    executor.open_gripper()

    assert not executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)
    assert scene.data.xipos[scene.target_body_id][2] < 0.1


def test_missed_grasp_is_not_a_success(scene):
    executor = Executor(scene)

    executor.close_gripper()

    assert not executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)
