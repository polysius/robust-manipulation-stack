from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from robust_manipulation import pipeline
from robust_manipulation.config import StackConfig
from robust_manipulation.data import CameraIntrinsics, VoxelState
from robust_manipulation.evaluation.run import VARIANTS, format_summary, summarize
from robust_manipulation.mapping import CameraFrustum, FrustumUnion, OccupancyMap
from robust_manipulation.pipeline import DROP_OFF, Perception, build_grids, run_trial, sense
from robust_manipulation.planning.collision import GridChecker
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.sim.imperfections import imperfection_stream
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene
from robust_manipulation.sim.target_hint import target_hint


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


@pytest.mark.sim
def test_a_second_look_keeps_the_calibration_error_and_draws_new_noise():
    spec = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")
    config = StackConfig()
    scene = build_scene(spec, config)
    first_stream = np.random.default_rng(3)
    replay = np.random.default_rng(3)

    first = sense(scene, config, first_stream)
    second = sense(scene, config, replay, noise_rng=np.random.default_rng(4))

    for before, again in zip(first.frames, second.frames):
        np.testing.assert_array_equal(before.camera_position, again.camera_position)
        np.testing.assert_array_equal(before.camera_rotation, again.camera_rotation)
        assert not np.array_equal(before.depth, again.depth)


@pytest.mark.sim
def test_geometric_segmentation_finds_a_lone_brick_and_scores_itself(monkeypatch):
    spec = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")
    hints = []

    def record(*args):
        hints.append(target_hint(*args))
        return hints[-1]

    monkeypatch.setattr(pipeline, "target_hint", record)

    def sensed(variant):
        config = VARIANTS[variant](StackConfig())
        rng = np.random.default_rng(3)
        return sense(build_scene(spec, config), config, rng), rng.random()

    labeled, next_draw_labeled = sensed("default")
    assert hints == [] and labeled.segment_score is None

    geometric, next_draw_geometric = sensed("geometric-segmentation")
    assert len(hints) == 1 and next_draw_geometric == next_draw_labeled
    score = geometric.segment_score
    assert score.precision > 0.9 and score.recall > 0.7 and not score.merged
    assert len(geometric.target_points) > 0


@pytest.mark.sim
def test_the_fitted_plane_keeps_a_table_that_is_higher_than_believed_out_of_the_segment():
    spec = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")

    def sensed(variant):
        config = VARIANTS[variant](StackConfig())
        # Far more than the clearance, so the believed height cannot remove the table.
        config = replace(config, imperfections=replace(config.imperfections, table_height_error=(0.02, 0.02)))
        rng = np.random.default_rng(2)
        scene = build_scene(spec, config, imperfection_stream(rng))
        assert scene.imperfections.table_height > 0  # this seed raises the table
        return sense(scene, config, rng).segment_score

    assert sensed("geometric-segmentation").precision < 0.5
    fitted = sensed("geometric-segmentation-plane")
    assert fitted.precision > 0.9 and fitted.recall > 0.7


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


def _perception_unknown_below(height: float, config: StackConfig) -> Perception:
    """A map that is free above `height` and unknown below it, all in the camera's view."""
    voxels = OccupancyMap(config.map, config.workspace).to_voxel_grid()
    heights = voxels.origin[2] + (np.arange(voxels.shape[2]) + 0.5) * voxels.resolution
    voxels.states[:] = np.where(heights < height, VoxelState.UNKNOWN, VoxelState.FREE)

    # Looks straight down, wide enough to see the whole table.
    intrinsics = CameraIntrinsics(width=640, height=640, fx=320.0, fy=320.0, cx=320.0, cy=320.0)
    camera = CameraFrustum(intrinsics, np.array([0.5, 0.0, 1.5]), np.eye(3), max_range=5.0)
    # A target far from the grasp under test, so that its shadow plays no part.
    target = np.array([[0.4, 0.4, 0.02]])
    return Perception([], voxels, 0, target, target, FrustumUnion((camera,)), [target])


@pytest.mark.sim
def test_fingers_in_unknown_loosens_only_the_fingers_and_only_for_the_approach():
    robot = PandaModel()
    loosened = VARIANTS["fingers-in-unknown"](StackConfig())
    default = StackConfig()
    grasp_position = np.array([0.55, 0.0, 0.10])
    top_down = np.diag([1.0, -1.0, -1.0])
    q_grasp = robot.solve_ik(grasp_position, top_down, DROP_OFF)

    def grids(unknown_below, config):
        return build_grids(_perception_unknown_below(unknown_below, config), config, robot, DROP_OFF)

    def valid(grid):
        checker = GridChecker(robot, grid, default.map.link_padding, edge_step=0.03, setup_name="test")
        return checker.is_valid(q_grasp)

    # Unknown space around the fingers that stays short of the palm.
    around_fingers = grasp_position[2]
    on = grids(around_fingers, loosened)
    assert valid(on.approach)
    np.testing.assert_array_equal(on.approach.blocked, on.grasp.blocked)  # hand and arm
    assert not valid(on.transit)
    assert not valid(on.grasp)  # transfer keeps D2's rule

    # Unknown space that reaches past the palm: the hand is still kept out of it.
    around_palm = grasp_position[2] + robot.palm_clearance + 0.02
    assert not valid(grids(around_palm, loosened).approach)

    off = grids(around_fingers, default)
    assert off.approach is off.grasp
    assert not valid(off.approach)
    np.testing.assert_array_equal(on.transit.finger_blocked, off.transit.finger_blocked)
    np.testing.assert_array_equal(on.grasp.finger_blocked, off.grasp.finger_blocked)


@pytest.mark.sim
def test_the_table_floor_is_set_only_for_the_approach_and_only_with_its_flag():
    config = StackConfig()
    low = replace(config, map=replace(config.map, fingers_to_table_plane=True))
    robot = PandaModel()
    perception = _perception_unknown_below(0.3, config)
    # A frame without points: the floor then falls back on the believed table.
    perception.frames = [SimpleNamespace(points=np.zeros((0, 3)))]

    plain = build_grids(perception, config, robot, DROP_OFF)
    grids = build_grids(perception, low, robot, DROP_OFF)

    assert plain.approach is plain.grasp and plain.approach.finger_floor is None
    assert grids.transit.finger_floor is None and grids.grasp.finger_floor is None
    assert grids.approach.finger_floor is not None



def test_the_no_labels_variant_finds_the_robot_the_table_and_the_target_itself():
    config = VARIANTS["no-labels-realistic"](StackConfig())
    held = VARIANTS["no-labels-grip-force-35-realistic"](StackConfig())

    assert config.camera.joint_state_filter and config.camera.table_from_geometry
    assert config.camera.self_calibrate and config.camera.self_calibration_prior
    assert config.segmentation.geometric and config.segmentation.fit_table_plane
    assert config.imperfections == VARIANTS["default-realistic"](StackConfig()).imperfections
    assert held == replace(config, gripper=replace(config.gripper, grip_force=35.0))
