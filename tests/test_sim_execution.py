import mujoco
import numpy as np
import pytest

from robust_manipulation.config import GripperConfig, PhysicsConfig, StackConfig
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


def can_scene(config):
    spec = SceneSpec(
        placements=[
            ObjectPlacement(CAN, "ycb", (0.50, 0.05)),
            ObjectPlacement("box_0", "box", (0.50, -0.25), size=(0.06, 0.06, 0.1)),
        ],
        target=CAN,
    )
    return build_scene(spec, config)


@pytest.fixture(scope="module")
def scene():
    return can_scene(StackConfig())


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


def finger_forces(scene):
    """Contact force normal to the target on each finger, newtons."""
    forces, wrench = {}, np.zeros(6)
    for index, contact in enumerate(scene.data.contact):
        bodies = {int(scene.model.geom_bodyid[g]) for g in contact.geom}
        if scene.target_body_id not in bodies:
            continue
        (other,) = bodies - {scene.target_body_id}
        mujoco.mj_contactForce(scene.model, scene.data, index, wrench)
        name = scene.model.body(other).name
        forces[name] = forces.get(name, 0.0) + wrench[0]
    return {name: force for name, force in forces.items() if name.endswith("finger")}


@pytest.fixture
def forceful_scene():
    """A scene of its own, because the grip force changes the compiled model."""
    return can_scene(StackConfig(gripper=GripperConfig(grip_force=35.0)))


def test_a_set_grip_force_presses_each_finger_that_hard(forceful_scene):
    grasp_the_can(forceful_scene, Executor(forceful_scene))

    forces = finger_forces(forceful_scene)
    assert forces.keys() == {"left_finger", "right_finger"}
    np.testing.assert_allclose(list(forces.values()), 35.0, rtol=0.1)


def test_the_close_with_a_set_grip_force_reports_both_phases(forceful_scene):
    _, closing, lift = grasp_the_can(forceful_scene, Executor(forceful_scene))

    # The fingers meet the can during the gentle first phase, before the force is set.
    gentle_phase = 1.0  # _GRIPPER_RAMP and _GRIPPER_HOLD
    assert closing.duration == pytest.approx(2 * gentle_phase, abs=0.01)
    assert closing.touched_target
    close_start = forceful_scene.data.time - lift.duration - closing.duration
    first_touch = min(c.time for c in closing.contacts)
    assert first_touch < close_start + gentle_phase


def test_a_grip_force_must_be_positive_and_finite():
    for force in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            GripperConfig(grip_force=force)


def test_opening_the_gripper_releases_the_set_grip_force(forceful_scene):
    executor = Executor(forceful_scene)
    executor.close_gripper()

    opened = executor.open_gripper()

    assert opened.finger_opening == pytest.approx(0.08, abs=0.002)


def test_closing_on_air_with_a_set_grip_force_still_reads_empty(forceful_scene):
    closed = Executor(forceful_scene).close_gripper()

    assert closed.finger_opening == pytest.approx(0.0, abs=0.002)


ORANGE = "017_orange"


def grasp_the_orange_high_and_hold(noslip_iterations: int) -> bool:
    """Lift an orange by pads 21 mm above its middle, then hold the arm still."""
    config = StackConfig(
        gripper=GripperConfig(grip_force=15.0),
        physics=PhysicsConfig(noslip_iterations=noslip_iterations),
    )
    scene = build_scene(SceneSpec([ObjectPlacement(ORANGE, "ycb", (0.50, 0.05))], ORANGE), config)
    executor = Executor(scene)
    center = scene.data.xipos[scene.target_body_id].copy()
    height = center[2] + 0.021
    above = top_down_path(scene, center[:2], [0.25], IK_SEED)
    down = top_down_path(scene, center[:2], np.linspace(0.20, height, 9), above[-1])
    executor.follow(np.vstack([above, down]))
    executor.close_gripper()
    lift = top_down_path(scene, center[:2], np.linspace(height + 0.02, height + 0.20, 10), down[-1])
    executor.follow(lift)
    assert executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)

    for _ in range(int(15.0 / scene.model.opt.timestep)):
        executor._step({})
    return executor.grasp_succeeded(scene.target_body_id, min_lift=0.1)


# The grip is well inside the friction cone: the pads touch the fruit about 35 degrees
# above its middle, and the friction angle is atan(1.5), 56 degrees.
def test_soft_friction_lets_a_still_grip_creep_off_a_curved_side():
    assert not grasp_the_orange_high_and_hold(noslip_iterations=0)


def test_the_noslip_solver_holds_the_same_still_grip():
    assert grasp_the_orange_high_and_hold(noslip_iterations=10)
