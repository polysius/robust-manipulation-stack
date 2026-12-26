"""Shape completion on synthetic boxes seen by a synthetic pinhole depth camera."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_grasping_clouds import CAMERA

from robust_manipulation.config import GraspConfig, StackConfig
from robust_manipulation.data import CameraIntrinsics, SensorFrame
from robust_manipulation.evaluation.run import VARIANTS
from robust_manipulation.grasping.cloud import robust_bounds
from robust_manipulation.grasping.proposal import propose_grasps
from robust_manipulation.grasping.shape_completion import (
    SymmetryPlane,
    best_symmetry_plane,
    complete_by_symmetry,
    contradiction_share,
    halves_meet,
)

VOXEL = GraspConfig().downsample_voxel
INTRINSICS = CameraIntrinsics(width=640, height=480, fx=433.0, fy=433.0, cx=319.5, cy=239.5)


def look_at(position, target):
    """World-from-camera rotation of an OpenGL camera at `position` facing `target`."""
    backward = position - target
    backward = backward / np.linalg.norm(backward)
    right = np.cross([0.0, 0.0, 1.0], backward)
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(backward, right), backward])


def render_box(center_xy, size, yaw_degrees=0.0, camera=CAMERA):
    """A noise-free depth frame of a box on the table, and the points it shows on the box."""
    rotation = look_at(camera, np.array([0.5, 0.0, 0.0]))
    columns, rows = np.meshgrid(np.arange(INTRINSICS.width), np.arange(INTRINSICS.height))
    rays = np.stack(
        [
            (columns - INTRINSICS.cx) / INTRINSICS.fx,
            -(rows - INTRINSICS.cy) / INTRINSICS.fy,
            -np.ones_like(columns, dtype=float),
        ],
        axis=-1,
    ) @ rotation.T  # one unit of depth along the optical axis per unit of t

    table = np.where(rays[..., 2] < 0, -camera[2] / np.minimum(rays[..., 2], -1e-9), 0.0)

    yaw = np.radians(yaw_degrees)
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    origin = (camera - [*center_xy, size[2] / 2]) @ turn
    directions = rays @ turn
    half = np.array(size) / 2
    with np.errstate(divide="ignore"):
        first = (-half - origin) / directions
        second = (half - origin) / directions
    enter = np.minimum(first, second).max(axis=-1)
    leave = np.maximum(first, second).min(axis=-1)
    on_box = (enter <= leave) & (enter > 0)

    depth = np.where(on_box, enter, table).astype(np.float32)
    points = camera + rays[on_box] * enter[on_box, None]
    frame = SensorFrame(
        depth=depth,
        body_ids=np.zeros(depth.shape, dtype=np.int32),
        intrinsics=INTRINSICS,
        camera_position=camera,
        camera_rotation=rotation,
        robot_mask=np.zeros(depth.shape, dtype=bool),
        points=points,
        point_body_ids=np.zeros(len(points), dtype=np.int32),
        arm_qpos=np.zeros(7),
    )
    return frame, points


def footprint_center(points):
    low, high = robust_bounds(points[:, :2])
    return (low + high) / 2


@pytest.mark.parametrize(
    "size, yaw",
    [
        ((0.06, 0.09, 0.19), 0),  # tall, like the mustard bottle, seen on its wide face
        ((0.095, 0.058, 0.17), 30),  # and turned
        ((0.095, 0.058, 0.17), 70),  # seen nearly end on
        ((0.10, 0.06, 0.05), 20),
    ],
)
def test_completion_leaves_the_center_of_a_box_near_its_true_center(size, yaw):
    # From above, the top face already shows a box's footprint: completion must not spoil it.
    center = (0.55, 0.1)
    frame, points = render_box(center, size, yaw)

    completed = complete_by_symmetry(points, [frame], CAMERA, VOXEL)

    assert np.linalg.norm(footprint_center(completed) - center) < 0.008


@pytest.mark.parametrize("size", [(0.095, 0.058, 0.20), (0.06, 0.09, 0.20)])
def test_completion_moves_the_center_of_a_box_with_a_hidden_top_to_the_truth(size):
    # The camera is level with the box's top, so two side faces show and nothing behind them.
    camera = np.array([1.45, 0.0, 0.2])
    center = (0.55, 0.0)
    frame, points = render_box(center, size, 30, camera=camera)

    completed = complete_by_symmetry(points, [frame], camera, VOXEL)

    assert np.linalg.norm(footprint_center(points) - center) > 0.012
    assert np.linalg.norm(footprint_center(completed) - center) < 0.008


def test_completion_cannot_guess_the_depth_behind_a_single_flat_face():
    # One face alone mirrors onto itself, which is the smallest completion that fits.
    camera = np.array([1.45, 0.0, 0.2])
    frame, points = render_box((0.55, 0.0), (0.06, 0.09, 0.20), camera=camera)

    completed = complete_by_symmetry(points, [frame], camera, VOXEL)

    np.testing.assert_allclose(footprint_center(completed), footprint_center(points), atol=0.003)


def test_a_plane_that_puts_points_where_the_camera_saw_past_them_loses():
    frame, points = render_box((0.55, 0.0), (0.06, 0.09, 0.10))
    away = np.array([-1.0, 0.0, 0.0])  # the camera looks toward -x
    # Through the box's middle, and far behind it, where the copy stands in open air.
    middle = SymmetryPlane(away, -0.55)
    far_behind = SymmetryPlane(away, -0.40)

    assert contradiction_share(middle.mirror(points), [frame]) < 0.02
    assert contradiction_share(far_behind.mirror(points), [frame]) > 0.5

    best = best_symmetry_plane(points[::20], [frame], CAMERA)
    assert best.offset == pytest.approx(middle.offset, abs=0.015)


def test_a_copy_that_stands_apart_from_the_seen_points_does_not_meet_them():
    _, points = render_box((0.55, 0.0), (0.06, 0.09, 0.10))
    tree = cKDTree(points)
    away = np.array([-1.0, 0.0, 0.0])

    assert halves_meet(tree, SymmetryPlane(away, -0.55).mirror(points))  # the box's middle
    assert not halves_meet(tree, SymmetryPlane(away, -0.45).mirror(points))  # 10 cm behind it


def test_mirroring_keeps_heights_and_is_its_own_inverse():
    plane = SymmetryPlane(np.array([0.6, 0.8, 0.0]), 0.3)
    points = np.random.default_rng(0).random((20, 3))

    np.testing.assert_allclose(plane.mirror(plane.mirror(points)), points)
    np.testing.assert_allclose(plane.mirror(points)[:, 2], points[:, 2])


def test_the_completion_flag_is_off_by_default_and_the_variants_set_it():
    assert not StackConfig().grasp.symmetry_completion
    assert VARIANTS["symmetry-completion"](StackConfig()).grasp == GraspConfig(symmetry_completion=True)
    forced = VARIANTS["symmetry-completion-grip-force-35"](StackConfig())
    assert forced.grasp.symmetry_completion and forced.gripper.grip_force == 35.0


def test_completed_clouds_give_grasps_centered_on_the_box():
    center, size = (0.55, 0.0), (0.06, 0.05, 0.12)
    frame, points = render_box(center, size)
    config = GraspConfig(symmetry_completion=True)

    best = propose_grasps(points, config, CAMERA, np.random.default_rng(0), [frame])[0]

    assert np.linalg.norm(best.position[:2] - center) < 0.015
