import numpy as np
import pytest

from robust_manipulation import pipeline
from robust_manipulation.config import StackConfig
from robust_manipulation.evaluation.run import VARIANTS, format_summary, summarize
from robust_manipulation.pipeline import run_trial, sense
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene


@pytest.mark.sim
def test_a_trial_picks_the_foam_brick_beside_the_cracker_box():
    """The integration scene: the target sits beside a box that shadows half the table."""
    spec = SceneSpec(
        [
            ObjectPlacement("003_cracker_box", "ycb", (0.60, 0.0)),
            ObjectPlacement("005_tomato_soup_can", "ycb", (0.44, 0.0)),
            ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.25)),
        ],
        target="061_foam_brick",
    )
    result = run_trial(spec, StackConfig(), PandaModel(), np.random.default_rng(7), run_oracle=True)

    assert result.outcome == "success"
    assert not result.collided and not result.false_free
    assert result.reachable > 0
    queries = {stats["query"] for stats in result.plan_stats}
    assert queries == {"transit", "transfer"}
    assert 0 < result.clamp_min_share < 1 and 0 <= result.clamp_max_share < 1
    assert result.freed_voxels["table_column"] > 0 and result.freed_voxels["out_of_frustum"] > 0
    assert result.needed_grasp_exception is not None
    assert result.blocked_by_unknown is None
    assert result.touched_target_before_close is not None


def test_the_no_rules_variant_switches_off_both_rules_and_the_exception():
    config = VARIANTS["unknown-occupied-no-rules"](StackConfig())

    assert config.map.unknown_policy == "occupied"
    assert not (config.map.robot_filter or config.map.cell_model or config.map.grasp_exception)
    assert config.planner == StackConfig().planner


def test_one_camera_by_default_and_a_second_one_in_the_two_views_variant():
    default = StackConfig().camera
    two_views = VARIANTS["two-views"](StackConfig()).camera

    assert default.extra_views == () and default.views() == [default]
    primary, second = two_views.views()
    assert primary == default
    assert (second.position, second.target) == two_views.extra_views[0]
    assert second.extra_views == ()


@pytest.mark.sim
def test_a_second_view_leaves_the_primary_cameras_images_and_the_trial_stream_alone():
    spec = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")

    def sensed(variant):
        config = VARIANTS[variant](StackConfig())
        rng = np.random.default_rng(3)
        perception = sense(build_scene(spec, config), config, rng)
        return config.camera.frames, perception, rng.random()

    frames, one, next_draw_one = sensed("default")
    _, two, next_draw_two = sensed("two-views")

    assert next_draw_one == next_draw_two
    assert len(two.frames) == 2 * frames
    for alone, paired in zip(one.frames, two.frames[:frames]):
        np.testing.assert_array_equal(alone.depth, paired.depth)
    assert len(two.camera_positions) == 2
    assert len(two.view_target_points[1]) > 0


@pytest.mark.sim
def test_only_extra_cameras_are_registered(monkeypatch):
    spec = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")
    registered = []

    def record(moving, reference, workspace):
        registered.append((moving, reference))
        return moving

    monkeypatch.setattr(pipeline, "register_frames", record)
    for variant, expected_calls in (("default", 0), ("two-views", 1)):
        config = VARIANTS[variant](StackConfig())
        perception = sense(build_scene(spec, config), config, np.random.default_rng(3))
        assert len(registered) == expected_calls
    moving, reference = registered[0]
    assert reference == perception.frames[: config.camera.frames]
    assert moving == perception.frames[config.camera.frames :]


def test_summary_counts_outcomes_and_oracle_runs():
    records = [
        {"variant": "default", "scene_type": "hidden", "seed": 0, "outcome": "success", "seconds": 10.0},
        {"variant": "default", "scene_type": "hidden", "seed": 1, "outcome": "no_plan",
         "false_blocked": True, "seconds": 14.0},
        {"variant": "default", "scene_type": "hidden", "seed": 2, "outcome": "collision",
         "collided": True, "false_free": True, "seconds": 12.0},
    ]
    (row,) = summarize(records)

    assert row["trials"] == 3 and row["success"] == 1
    assert row["collisions"] == 1 and row["false_free"] == 1
    assert (row["false_blocked"], row["oracle_runs"]) == (1, 1)
    assert row["outcomes"] == {"success": 1, "no_plan": 1, "collision": 1}
    assert row["median_seconds"] == 12.0
    assert "1 of 1" in format_summary([row])


def test_summary_of_the_map_measurements_skips_trials_without_them():
    base = {"variant": "default", "scene_type": "hidden", "seconds": 1.0}
    records = [
        base | {"outcome": "success", "clamp_min_share": 0.9, "clamp_max_share": 0.02,
                "blocked_by_unknown": None, "touched_target_before_close": True},
        base | {"outcome": "no_grasp", "clamp_min_share": 0.7, "clamp_max_share": 0.04,
                "blocked_by_unknown": True, "touched_target_before_close": None},
        base | {"outcome": "error"},
    ]
    (row,) = summarize(records)

    assert row["median_clamp_min_share"] == pytest.approx(0.8)
    assert row["median_clamp_max_share"] == pytest.approx(0.03)
    assert (row["blocked_by_unknown"], row["unknown_checks"]) == (1, 1)
    assert (row["early_touches"], row["executed"]) == (1, 1)
    assert "80%" in format_summary([row])
