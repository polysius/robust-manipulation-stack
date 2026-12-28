"""The confirmation target set, kept for one final run: these tests only check that its
objects load and rest and that scenes draw them, never how well the stack grasps them."""

import mujoco
import numpy as np
import pytest

from robust_manipulation import assets
from robust_manipulation.config import StackConfig
from robust_manipulation.sim.scene import (
    TARGET_SETS,
    YCB_MASSES,
    ObjectPlacement,
    SceneSpec,
    build_scene,
    sample_scene_spec,
)

SCENE_TYPES = [
    {"hidden_obstacle": False},
    {},
    {"target_beside_hidden": True},
    {"hidden_obstacle": False, "blocking_post": True},
]


def _sample(seed, **options):
    return sample_scene_spec(np.random.default_rng(seed), StackConfig(), **options)


@pytest.mark.sim
@pytest.mark.parametrize("scene_type", range(len(SCENE_TYPES)))
def test_the_confirmation_set_yields_only_confirmation_targets(scene_type):
    for seed in range(6):
        spec = _sample(seed, object_set="confirmation", **SCENE_TYPES[scene_type])

        assert spec.target in assets.CONFIRMATION_YCB_OBJECTS
        others = {p.name for p in spec.placements} - {spec.target}
        assert not others & set(assets.CONFIRMATION_YCB_OBJECTS)


@pytest.mark.parametrize("seen", ["development", "held-out"])
def test_the_confirmation_set_shares_no_object_with_a_set_already_seen(seen):
    confirmation = set(TARGET_SETS["confirmation"])

    assert not confirmation & set(TARGET_SETS[seen])
    assert not confirmation & set(assets.YCB_OBJECTS)  # the distractors


def test_every_confirmation_object_has_a_positive_mass():
    for name in assets.CONFIRMATION_YCB_OBJECTS:
        assert YCB_MASSES[name] > 0, name


def test_a_narrow_reach_takes_no_confirmation_target():
    with pytest.raises(ValueError):
        _sample(0, hidden_obstacle=False, narrow_reach=True, object_set="confirmation")


@pytest.mark.sim
@pytest.mark.parametrize("name", assets.CONFIRMATION_YCB_OBJECTS)
def test_each_confirmation_object_rests_on_the_table_with_its_mass(name):
    spec = SceneSpec([ObjectPlacement(name, "ycb", (0.55, 0.0), yaw=1.0)], target=name)

    scene = build_scene(spec, StackConfig())

    body = scene.target_body_id
    assert scene.model.body_mass[body] == pytest.approx(YCB_MASSES[name])
    # The screwdriver's center of mass sits in its handle, far from the middle of its footprint.
    np.testing.assert_allclose(scene.data.xipos[body][:2], (0.55, 0.0), atol=0.06)
    assert 0.0 < scene.data.xipos[body][2] < 0.05

    settled = scene.data.xipos[body].copy()
    for _ in range(int(10.0 / scene.model.opt.timestep)):
        mujoco.mj_step(scene.model, scene.data)
    assert np.linalg.norm(scene.data.xipos[body] - settled) < 0.001
