import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robust_manipulation import assets
from robust_manipulation.planning.robot_model import (
    CHAIN_INDEX,
    SPHERES_PER_BODY,
    MAX_TRIANGLE_EDGE,
    PandaModel,
    collision_triangles,
    subdivide_triangles,
)

pytestmark = pytest.mark.sim

HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
FOLDED = np.array([0.0, -0.3, 0.0, -3.0, 0.0, 0.3, 0.0])  # the hand runs into the lower arm


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


@pytest.fixture(scope="module")
def mesh_model():
    """The unmodified Menagerie model, as an independent reference."""
    return mujoco.MjModel.from_xml_path(str(assets.panda_xml()))


def sample_surface(triangles, count, rng):
    """Points spread over the triangles in proportion to their area."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    chosen = rng.choice(len(triangles), size=count, p=areas / areas.sum())
    u, v = rng.random((2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[chosen] + u[:, None] * (b - a)[chosen] + v[:, None] * (c - a)[chosen]


def test_spheres_cover_the_collision_geometry(robot, mesh_model):
    rng = np.random.default_rng(0)
    data = mujoco.MjData(mesh_model)
    lower, upper = robot.joint_limits.T
    for q in rng.uniform(lower, upper, size=(3, 7)):
        data.qpos[:7] = q
        data.qpos[7:] = 0.04
        mujoco.mj_kinematics(mesh_model, data)
        centers, radii = robot.collision_spheres(q)
        for name in CHAIN_INDEX:
            body = mesh_model.body(name).id
            local = sample_surface(collision_triangles(mesh_model, body), 1000, rng)
            points = data.xpos[body] + local @ data.xmat[body].reshape(3, 3).T
            outside = np.linalg.norm(points[:, None] - centers, axis=2) - radii
            assert outside.min(axis=1).max() < 1e-4, name


def test_sphere_counts_and_finger_mask(robot):
    centers, radii = robot.collision_spheres(HOME)
    assert 50 <= len(radii) <= 85
    assert centers.shape == (len(radii), 3)
    fingers = SPHERES_PER_BODY["left_finger"] + SPHERES_PER_BODY["right_finger"]
    assert robot.finger_sphere_mask.sum() == fingers


def test_palm_clearance_leaves_room_for_deep_grasps(robot):
    assert robot.palm_clearance >= 0.03


def test_hand_spheres_cover_the_hand_mesh_without_bulging_sideways(robot, mesh_model):
    data = mujoco.MjData(mesh_model)
    data.qpos[:7] = HOME
    mujoco.mj_kinematics(mesh_model, data)
    hand = data.body("hand")
    triangles = collision_triangles(mesh_model, mesh_model.body("hand").id)
    vertices = subdivide_triangles(triangles, MAX_TRIANGLE_EDGE).reshape(-1, 3)

    # The hand's spheres, brought back into the hand frame.
    centers, radii = robot.collision_spheres(HOME)
    is_hand = robot._spheres.body_names == "hand"
    centers = (centers[is_hand] - hand.xpos) @ hand.xmat.reshape(3, 3)
    radii = radii[is_hand]

    outside = np.linalg.norm(vertices[:, None] - centers, axis=2) - radii
    assert outside.min(axis=1).max() <= 1e-9
    sideways = slice(0, 2)  # x and y
    protrusion_above = (centers + radii[:, None]).max(axis=0) - vertices.max(axis=0)
    protrusion_below = vertices.min(axis=0) - (centers - radii[:, None]).min(axis=0)
    assert protrusion_above[sideways].max() <= 0.02
    assert protrusion_below[sideways].max() <= 0.02


def test_self_collision_at_home_and_folded(robot):
    assert not robot.self_collides(HOME)
    assert robot.self_collides(FOLDED)


def test_tcp_sits_between_the_fingers_with_y_closing_and_z_approaching(robot, mesh_model):
    data = mujoco.MjData(mesh_model)
    data.qpos[:7] = HOME
    mujoco.mj_kinematics(mesh_model, data)
    mujoco.mj_comPos(mesh_model, data)
    position, rotation = robot.tcp_pose(HOME)

    hand = data.body("hand")
    np.testing.assert_allclose(position, hand.xpos + 0.1034 * rotation[:, 2], atol=1e-9)
    # At home the hand points down, and both fingers slide along the TCP's y axis.
    np.testing.assert_allclose(rotation[:, 2], [0, 0, -1], atol=1e-3)
    for joint in ("finger_joint1", "finger_joint2"):
        axis = data.xaxis[mesh_model.joint(joint).id]
        assert abs(axis @ rotation[:, 1]) == pytest.approx(1.0)


def test_ik_reaches_a_pose_in_front_of_the_robot(robot):
    position = np.array([0.5, 0.2, 0.2])
    rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    q = robot.solve_ik(position, rotation, HOME)

    assert q is not None
    lower, upper = robot.joint_limits.T
    assert np.all((q >= lower) & (q <= upper))
    reached_position, reached_rotation = robot.tcp_pose(q)
    assert np.linalg.norm(reached_position - position) < 0.002
    angle = Rotation.from_matrix(rotation @ reached_rotation.T).magnitude()
    assert angle < np.radians(1.0)


def test_ik_gives_up_on_a_pose_out_of_reach(robot):
    assert robot.solve_ik(np.array([2.0, 0.0, 0.5]), np.eye(3), HOME) is None
