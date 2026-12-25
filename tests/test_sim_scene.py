import mujoco
import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.sim.camera import DepthCamera
from robust_manipulation.sim.scene import (
    COLLISION_GROUP,
    ObjectPlacement,
    SceneSpec,
    build_scene,
    footprint_radius,
    sample_scene_spec,
    visible_share,
    world_vertices,
)

pytestmark = pytest.mark.sim


def test_objects_rest_on_the_table_and_stay_put():
    spec = SceneSpec(
        placements=[
            ObjectPlacement("005_tomato_soup_can", "ycb", (0.45, -0.2), yaw=1.0),
            ObjectPlacement("025_mug", "ycb", (0.55, 0.15), yaw=0.5),
            ObjectPlacement("box_0", "box", (0.40, 0.2), size=(0.05, 0.05, 0.1)),
            ObjectPlacement("cylinder_0", "cylinder", (0.65, -0.1), size=(0.03, 0.1)),
        ],
        target="005_tomato_soup_can",
    )
    scene = build_scene(spec, StackConfig())
    settled = scene.data.xipos.copy()

    for _ in range(500):
        mujoco.mj_step(scene.model, scene.data)

    assert np.abs(scene.data.xipos - settled).max() < 1e-3
    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(0))
    for placement in spec.placements:
        points = frame.points[frame.point_body_ids == scene.body_ids[placement.name]]
        assert len(points) > 100
        assert points[:, 2].min() > -0.01
        center_of_mass = scene.data.xipos[scene.body_ids[placement.name]]
        np.testing.assert_allclose(center_of_mass[:2], placement.xy, atol=0.02)


def test_every_obstacle_geom_is_in_the_collision_group():
    spec = sample_scene_spec(np.random.default_rng(1), StackConfig())
    model = build_scene(spec, StackConfig()).model
    colliding = model.geom_contype != 0

    assert np.all(model.geom_group[colliding] == COLLISION_GROUP)
    assert not np.any(model.geom_group[~colliding] == COLLISION_GROUP)


@pytest.mark.parametrize("seed", range(4))
def test_sampled_scenes_hide_an_object_but_not_the_target(seed):
    config = StackConfig()
    spec = sample_scene_spec(np.random.default_rng(seed), config)
    occluder, hidden = spec.placements[:2]

    assert spec.target not in (occluder.name, hidden.name)
    assert visible_share(hidden, [occluder], config.camera) == 0.0
    target = next(p for p in spec.placements if p.name == spec.target)
    others = [p for p in spec.placements if p is not target]
    assert visible_share(target, others, config.camera) >= 0.5
    for placement in spec.placements:
        low = world_vertices(placement)[:, :2].min(axis=0)
        assert low[0] > config.workspace.table_center[0] - config.workspace.table_half_size[0]


@pytest.mark.parametrize("seed", range(4))
def test_beside_scenes_stand_the_target_next_to_the_hidden_object(seed):
    config = StackConfig()
    spec = sample_scene_spec(np.random.default_rng(seed), config, target_beside_hidden=True)
    occluder, hidden = spec.placements[:2]
    target = next(p for p in spec.placements if p.name == spec.target)

    assert visible_share(hidden, [occluder], config.camera) == 0.0
    others = [p for p in spec.placements if p is not target]
    assert visible_share(target, others, config.camera) >= 0.5
    gap = np.linalg.norm(np.subtract(target.xy, hidden.xy)) - footprint_radius(target) - footprint_radius(hidden)
    assert 0.02 <= gap <= 0.04 + 1e-9


def test_beside_scenes_need_a_hidden_object():
    with pytest.raises(ValueError):
        sample_scene_spec(np.random.default_rng(0), StackConfig(), hidden_obstacle=False, target_beside_hidden=True)


@pytest.mark.parametrize("seed", range(4))
def test_narrow_reach_scenes_wall_the_target_into_a_slot(seed):
    config = StackConfig()
    spec = sample_scene_spec(
        np.random.default_rng(seed), config, hidden_obstacle=False, narrow_reach=True
    )
    target, *walls = spec.placements

    assert target.name == spec.target and len(walls) == 2
    assert visible_share(target, walls, config.camera) >= 0.5
    across = np.array([-np.sin(walls[0].yaw), np.cos(walls[0].yaw)])
    offsets = [np.dot(np.subtract(wall.xy, target.xy), across) for wall in walls]
    assert offsets[0] == pytest.approx(-offsets[1])
    gap = abs(offsets[1] - offsets[0]) - walls[0].size[1]
    assert 0.14 <= gap <= 0.17
    target_top = world_vertices(target)[:, 2].max()
    assert all(wall.size[2] > 1.5 * target_top for wall in walls)


def test_a_narrow_reach_has_no_hidden_obstacle():
    with pytest.raises(ValueError):
        sample_scene_spec(np.random.default_rng(0), StackConfig(), narrow_reach=True)


@pytest.mark.parametrize("seed", range(4))
def test_post_scenes_stand_a_tall_post_on_the_drop_off_side_of_the_target(seed):
    config = StackConfig()
    spec = sample_scene_spec(
        np.random.default_rng(seed), config, hidden_obstacle=False, blocking_post=True
    )
    target, post = spec.placements

    assert target.name == spec.target and post.name == "post"
    assert visible_share(target, [post], config.camera) >= 0.5
    # The drop-off is on the robot's right, so the post's bearing is the smaller one.
    assert np.arctan2(post.xy[1], post.xy[0]) < np.arctan2(target.xy[1], target.xy[0])
    assert post.size[1] > 2 * world_vertices(target)[:, 2].max()
    vertices = world_vertices(post)
    assert np.all(vertices >= np.array(config.workspace.box_min))
    assert np.all(vertices <= np.array(config.workspace.box_max))
    table_low = np.subtract(config.workspace.table_center, config.workspace.table_half_size)
    table_high = np.add(config.workspace.table_center, config.workspace.table_half_size)
    assert np.all(vertices[:, :2] >= table_low[:2])
    assert np.all(vertices[:, :2] <= table_high[:2])


@pytest.mark.parametrize(
    "flags",
    [{}, {"hidden_obstacle": False, "narrow_reach": True}],  # the default hides an obstacle
)
def test_a_blocking_post_rejects_other_scene_types(flags):
    with pytest.raises(ValueError):
        sample_scene_spec(np.random.default_rng(0), StackConfig(), blocking_post=True, **flags)
