"""The target sets: the development one draws the scenes it always did, the held-out
one changes only which objects are targets."""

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

# Recorded from the sampler before object sets existed: scene type index, seed, placement
# names, then the target's xy and yaw.
GOLDEN_SCENES = [
    (0, 0, "010_potted_meat_can 003_cracker_box 006_mustard_bottle 021_bleach_cleanser "
           "061_foam_brick 025_mug box_0", (0.3652, -0.3094, -1.4465)),
    (1, 200, "003_cracker_box 061_foam_brick 005_tomato_soup_can 021_bleach_cleanser "
             "004_sugar_box 025_mug cylinder_0", (0.5869, -0.1661, -1.3783)),
    (2, 0, "003_cracker_box 061_foam_brick 005_tomato_soup_can 010_potted_meat_can",
     (0.4998, -0.1679, 2.8563)),
    (3, 200, "004_sugar_box post", (0.5496, 0.0851, -2.0242)),
]
GOLDEN_TARGETS = ["010_potted_meat_can", "005_tomato_soup_can", "005_tomato_soup_can", "004_sugar_box"]


def _sample(seed, **options):
    return sample_scene_spec(np.random.default_rng(seed), StackConfig(), **options)


def _target(spec):
    return next(p for p in spec.placements if p.name == spec.target)


@pytest.mark.sim
@pytest.mark.parametrize("golden, target_name", list(zip(GOLDEN_SCENES, GOLDEN_TARGETS)))
def test_the_default_object_set_draws_the_same_scenes_as_before(golden, target_name):
    scene_type, seed, names, pose = golden

    spec = _sample(seed, **SCENE_TYPES[scene_type])

    assert spec == _sample(seed, object_set="development", **SCENE_TYPES[scene_type])
    assert spec.target == target_name
    assert [p.name for p in spec.placements] == names.split()
    np.testing.assert_allclose([*_target(spec).xy, _target(spec).yaw], pose, atol=1e-4)


@pytest.mark.sim
@pytest.mark.parametrize("scene_type", range(len(SCENE_TYPES)))
def test_the_held_out_set_yields_only_held_out_targets(scene_type):
    for seed in range(6):
        spec = _sample(seed, object_set="held-out", **SCENE_TYPES[scene_type])

        assert spec.target in assets.HELD_OUT_YCB_OBJECTS
        others = {p.name for p in spec.placements} - {spec.target}
        assert not others & set(assets.HELD_OUT_YCB_OBJECTS)


def test_the_two_sets_share_no_target():
    assert not set(TARGET_SETS["development"]) & set(TARGET_SETS["held-out"])


def test_every_object_in_use_has_a_positive_mass():
    for name in assets.YCB_OBJECTS + assets.HELD_OUT_YCB_OBJECTS:
        assert YCB_MASSES[name] > 0, name


def test_a_narrow_reach_takes_no_held_out_target():
    with pytest.raises(ValueError):
        _sample(0, hidden_obstacle=False, narrow_reach=True, object_set="held-out")


@pytest.mark.sim
@pytest.mark.parametrize("name", assets.HELD_OUT_YCB_OBJECTS)
def test_each_held_out_object_rests_on_the_table_with_its_mass(name):
    spec = SceneSpec([ObjectPlacement(name, "ycb", (0.55, 0.0), yaw=1.0)], target=name)

    scene = build_scene(spec, StackConfig())

    body = scene.target_body_id
    assert scene.model.body_mass[body] == pytest.approx(YCB_MASSES[name])
    # The banana's center of mass sits about 2 cm from the middle of its footprint.
    np.testing.assert_allclose(scene.data.xipos[body][:2], (0.55, 0.0), atol=0.03)
    assert 0.0 < scene.data.xipos[body][2] < 0.05
