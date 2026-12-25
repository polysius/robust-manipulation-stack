from dataclasses import replace

import numpy as np
import pytest

from robust_manipulation.config import ImperfectionConfig, StackConfig
from robust_manipulation.evaluation.run import REALISTIC
from robust_manipulation.mapping.self_calibration import robot_surface
from robust_manipulation.sim.camera import DepthCamera
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.ground_truth import GroundTruth
from robust_manipulation.sim.imperfections import draw_imperfections, imperfection_stream
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

SPEC = SceneSpec([ObjectPlacement("block", "box", (0.5, 0.0), size=(0.05, 0.05, 0.1))], "block")


def _scene(**imperfections):
    config = replace(StackConfig(), imperfections=ImperfectionConfig(**imperfections))
    return build_scene(SPEC, config, np.random.default_rng(0))


def _model_surface(scene):
    return robot_surface(
        scene.model, scene.robot_body_ids, scene.reported_arm_qpos, np.full(2, 0.04), scene.imperfections
    )


def test_the_stream_leaves_the_trials_draws_and_later_children_alone():
    untouched, used = np.random.default_rng(7), np.random.default_rng(7)

    imperfection_stream(used).spawn(4)

    assert untouched.spawn(1)[0].random() == used.spawn(1)[0].random()
    assert untouched.random() == used.random()


def test_each_imperfection_draws_the_same_whatever_else_is_on():
    alone = ImperfectionConfig(depth_scale_error=(0.002, 0.005))
    together = ImperfectionConfig(**REALISTIC)

    draws = [draw_imperfections(np.random.default_rng(0), c, num_views=1) for c in (alone, together)]

    assert draws[0].depth_scales == draws[1].depth_scales


@pytest.mark.sim
def test_with_everything_off_the_scene_and_the_images_are_unchanged():
    perfect = build_scene(SPEC, StackConfig())
    scene = _scene()

    assert np.array_equal(scene.initial_qpos, perfect.initial_qpos)
    assert np.array_equal(scene.reported_arm_qpos, perfect.arm_qpos)
    frames = []
    for each in (perfect, scene):
        with DepthCamera(each) as camera:
            frames.append(camera.capture(np.random.default_rng(1)))
    assert np.array_equal(frames[0].points, frames[1].points)
    assert np.array_equal(_model_surface(scene).points, _model_surface(perfect).points)


@pytest.mark.sim
def test_encoders_report_the_joints_off_by_the_drawn_offset():
    scene = _scene(encoder_offset=(0.0005, 0.001))
    offset = scene.imperfections.encoder_offset

    assert np.all((np.abs(offset) >= 0.0005) & (np.abs(offset) <= 0.001))
    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(1))
    assert np.allclose(frame.arm_qpos - scene.arm_qpos, offset)


@pytest.mark.sim
def test_a_command_takes_the_joints_off_from_it_by_the_encoder_error():
    scene = _scene(encoder_offset=(0.01, 0.01))  # large, to stand out from the servo error
    command = scene.reported_arm_qpos + 0.1

    result = Executor(scene).follow(command)

    offset = scene.imperfections.encoder_offset
    assert np.abs(result.final_arm_qpos - command).max() < 0.01
    assert np.abs(scene.arm_qpos - (command - offset)).max() < 0.01


@pytest.mark.sim
def test_ground_truth_checks_a_command_where_it_puts_the_joints():
    scene = _scene()
    upright = scene.reported_arm_qpos
    assert not GroundTruth(scene).config_collides(upright)

    # A shoulder reading far off puts the same command down into the table.
    offset = np.array([0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    scene.imperfections = replace(scene.imperfections, encoder_offset=offset)

    assert GroundTruth(scene).config_collides(upright)


@pytest.mark.sim
def test_the_matched_robot_model_differs_from_the_rendered_one():
    scene = _scene(hull_scale_error=(0.01, 0.02), hull_offset=(0.001, 0.002))
    perfect = _scene()

    with DepthCamera(scene) as camera, DepthCamera(perfect) as true_camera:
        assert np.array_equal(camera.render()[0], true_camera.render()[0])
    model, truth = _model_surface(scene), _model_surface(perfect)
    shift = np.abs(model.points.min(axis=0) - truth.points.min(axis=0))
    assert not np.array_equal(model.points, truth.points)
    assert 0.0002 < shift.max() < 0.01
    # The same model at every look.
    assert np.array_equal(_model_surface(scene).points, model.points)


@pytest.mark.sim
def test_the_table_and_what_stands_on_it_are_off_the_believed_height():
    scene = _scene(table_height_error=(0.003, 0.003))
    perfect = _scene()
    height = scene.imperfections.table_height

    assert abs(height) == pytest.approx(0.003)
    top = scene.model.geom("table").pos[2] + scene.model.geom("table").size[2]
    assert top == pytest.approx(height)
    block = scene.target_body_id
    assert scene.data.xpos[block][2] - perfect.data.xpos[block][2] == pytest.approx(height, abs=2e-4)


@pytest.mark.sim
def test_a_tilted_table_is_what_the_camera_sees():
    scene = _scene(table_tilt_degrees=0.5)
    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(1))
    table = frame.points[frame.point_body_ids == 0]
    table = table[(table[:, 0] > 0.2) & (table[:, 0] < 0.9) & (np.abs(table[:, 1]) < 0.55)]

    design = np.column_stack([table[:, :2], np.ones(len(table))])
    slope_x, slope_y, _ = np.linalg.lstsq(design, table[:, 2], rcond=None)[0]

    assert np.degrees(np.arctan(np.hypot(slope_x, slope_y))) == pytest.approx(0.5, abs=0.05)


@pytest.mark.sim
def test_depth_is_long_or_short_by_the_drawn_scale():
    scene = _scene(depth_scale_error=(0.005, 0.005))
    noiseless = replace(
        scene.config.camera, noise_base=0.0, noise_quadratic=0.0, quantization=0.0,
        dropout_fraction=0.0, edge_artifact_fraction=0.0,
    )

    with DepthCamera(scene, noiseless) as camera:
        true_depth = camera.render()[0]
        depth = camera.capture(np.random.default_rng(1)).depth

    seen = depth > 0
    scale = scene.imperfections.depth_scale(0)
    assert abs(scale - 1.0) == pytest.approx(0.005)
    assert np.allclose(depth[seen] / true_depth[seen], scale, rtol=1e-6)
