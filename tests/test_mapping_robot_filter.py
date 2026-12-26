from dataclasses import replace

import numpy as np
import pytest
import trimesh

from robust_manipulation.config import ImperfectionConfig, StackConfig
from robust_manipulation.mapping.robot_filter import joint_state_robot_filter
from robust_manipulation.mapping.self_calibration import (
    TABLE_BODY_ID,
    robot_points,
    robot_surface,
    within_hulls,
)
from robust_manipulation.sim.camera import DepthCamera, back_project
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

SPEC = SceneSpec([ObjectPlacement("block", "box", (0.5, 0.0), size=(0.05, 0.05, 0.1))], "block")


def _scene(**imperfections):
    config = replace(StackConfig(), imperfections=ImperfectionConfig(**imperfections))
    return build_scene(SPEC, config, np.random.default_rng(0))


def _true_surface(scene):
    return robot_surface(scene.model, scene.robot_body_ids, scene.arm_qpos, np.full(2, 0.04))


@pytest.mark.parametrize("beyond_face, covered", [(0.049, True), (0.051, False)])
def test_the_margin_reaches_that_far_beyond_a_face(beyond_face, covered):
    cube = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    point = np.array([[0.1 + beyond_face, 0.0, 0.0]])

    assert within_hulls(point, [cube], margin=0.05)[0] == covered
    assert not within_hulls(point, [cube])[0]


@pytest.mark.sim
def test_points_around_the_posed_robot_are_told_apart_by_their_distance():
    scene = _scene()
    surface = _true_surface(scene)
    on_robot = joint_state_robot_filter(scene, margin=0.02)

    assert on_robot(surface.points + 0.01 * surface.normals).all()
    # Far from every link: the middle of the table, and high above it.
    assert not on_robot(np.array([[0.55, 0.0, 0.0], [0.6, 0.3, 1.0]])).any()


@pytest.mark.sim
def test_encoder_error_moves_the_model_the_filter_holds():
    scene = _scene(encoder_offset=(0.2, 0.2))  # far larger than a real one, to stand out
    surface = _true_surface(scene)
    just_outside = surface.points + 0.002 * surface.normals

    covered = joint_state_robot_filter(scene, margin=0.005)(just_outside)
    covered_without_error = joint_state_robot_filter(_scene(), margin=0.005)(just_outside)

    assert covered_without_error.all()
    assert covered.mean() < 0.8


@pytest.mark.sim
def test_a_frame_filtered_from_the_joints_drops_the_robot_and_keeps_its_rays():
    scene = _scene()
    on_robot = joint_state_robot_filter(scene, margin=0.02)

    with DepthCamera(scene) as camera:
        segmented = camera.capture(np.random.default_rng(1))
        filtered = camera.capture(np.random.default_rng(1), robot_filter=on_robot)

    # With the camera's pose exact, the margin covers the depth noise.
    assert np.isin(filtered.body_ids, list(scene.robot_body_ids)).any()
    assert not np.isin(filtered.point_body_ids, list(scene.robot_body_ids)).any()
    np.testing.assert_array_equal(filtered.points, segmented.points)
    np.testing.assert_array_equal(filtered.free_ray_endpoints, segmented.free_ray_endpoints)


@pytest.mark.sim
def test_a_point_the_filter_removes_still_clears_the_ray_up_to_it():
    scene = _scene()

    def lowest_points(points):
        return points[:, 2] < 0.001  # stands in for a filter that takes some of the table

    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(1), robot_filter=lowest_points)

    seen = back_project(
        frame.depth, frame.intrinsics, frame.camera_position, frame.camera_rotation, frame.depth > 0
    )
    removed = seen[lowest_points(seen)]
    assert len(removed) and not lowest_points(frame.points).any()
    np.testing.assert_array_equal(frame.free_ray_endpoints[: len(removed)], removed)


@pytest.mark.sim
def test_with_the_segmentation_filter_the_robot_pixels_are_the_labelled_ones():
    scene = _scene()

    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(1))

    labelled = (frame.depth > 0) & np.isin(frame.body_ids, list(scene.robot_body_ids))
    assert labelled.any()
    np.testing.assert_array_equal(frame.robot_mask, labelled)
    np.testing.assert_array_equal(
        robot_points([frame]),
        back_project(frame.depth, frame.intrinsics, frame.camera_position, frame.camera_rotation, labelled),
    )


@pytest.mark.sim
def test_with_a_joint_state_filter_the_robot_points_are_the_ones_it_removed():
    scene = _scene()
    # The table starts 15 cm in front of the base, so this margin takes some of it.
    on_robot = joint_state_robot_filter(scene, margin=0.2)

    with DepthCamera(scene) as camera:
        frame = camera.capture(np.random.default_rng(1), robot_filter=on_robot)

    seen = back_project(
        frame.depth, frame.intrinsics, frame.camera_position, frame.camera_rotation, frame.depth > 0
    )
    np.testing.assert_array_equal(robot_points([frame]), seen[on_robot(seen)])
    # The margin reaches past the robot: the table around the base counts as robot too.
    labels = frame.body_ids[frame.robot_mask]
    assert np.isin(labels, list(scene.robot_body_ids)).any()
    assert (labels == TABLE_BODY_ID).any()
