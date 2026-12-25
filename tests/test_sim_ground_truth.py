import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.sim.ground_truth import GroundTruth, interpolate_joints
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

pytestmark = pytest.mark.sim

# Elbow bent so the hand points down and reaches below the table top.
HAND_IN_TABLE = np.array([0.0, 0.75, 0.0, -2.2, 0.0, 2.95, 0.785])


@pytest.fixture(scope="module")
def scene():
    spec = SceneSpec(
        placements=[
            ObjectPlacement("004_sugar_box", "ycb", (0.55, 0.2)),
            ObjectPlacement("box_0", "box", (0.45, -0.2), size=(0.06, 0.06, 0.12)),
            ObjectPlacement("cylinder_0", "cylinder", (0.65, -0.1), size=(0.03, 0.1)),
        ],
        target="004_sugar_box",
    )
    return build_scene(spec, StackConfig())


def test_home_is_free_and_reaching_into_the_table_collides(scene):
    truth = GroundTruth(scene)
    before = scene.data.qpos.copy()

    assert not truth.config_collides(scene.arm_qpos)
    assert truth.config_collides(HAND_IN_TABLE)
    assert truth.edge_collides(scene.arm_qpos, HAND_IN_TABLE, step=0.05)
    assert not truth.edge_collides(scene.arm_qpos, scene.arm_qpos + 0.1, step=0.05)
    # The table is the world body, so allowing it silences that collision.
    assert not truth.config_collides(HAND_IN_TABLE, allowed_body_ids=[0])
    np.testing.assert_array_equal(scene.data.qpos, before)


def test_points_occupied(scene):
    truth = GroundTruth(scene)
    centers = [scene.data.xipos[i] for i in scene.body_ids.values()]
    in_table = [0.3, 0.4, -0.01]
    free_air = [[0.5, 0.0, 0.3], [0.55, 0.2, 0.25], [0.45, -0.2, 0.14]]

    assert truth.points_occupied(np.array(centers + [in_table])).all()
    assert not truth.points_occupied(np.array(free_air)).any()


def test_interpolation_bounds_the_step():
    path = interpolate_joints(np.zeros(7), np.full(7, 0.25), step=0.1)

    assert len(path) == 4
    assert np.abs(np.diff(path, axis=0)).max() <= 0.1
    np.testing.assert_allclose(path[-1], 0.25)
