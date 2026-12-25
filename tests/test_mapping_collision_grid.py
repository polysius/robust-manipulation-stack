from dataclasses import replace

import numpy as np
import pytest

from robust_manipulation.config import MapConfig, WorkspaceConfig
from robust_manipulation.data import CameraIntrinsics, VoxelGrid, VoxelState
from robust_manipulation.mapping import (
    CameraFrustum,
    FrustumUnion,
    build_collision_grid,
    count_freed_voxels,
    target_shadow_mask,
    transfer_free_mask,
)

# A 40 cm box from z = -0.05, so that its lowest 5 layers are below the table top.
ORIGIN = np.array([0.0, 0.0, -0.05])
SHAPE = (40, 40, 40)
WORKSPACE = WorkspaceConfig()
IN_VIEW = (20, 20, 20)
OUT_OF_VIEW = (20, 2, 20)
BELOW_TABLE = (20, 20, 2)


def make_voxels(fill=VoxelState.FREE):
    states = np.full(SHAPE, fill, dtype=np.uint8)
    return VoxelGrid(ORIGIN, 0.01, states, np.full(SHAPE, np.nan, np.float32))


def make_frustum(max_range=5.0):
    """A camera at x = 1.4 looking along world -x with a narrow field of view."""
    intrinsics = CameraIntrinsics(width=100, height=100, fx=600.0, fy=600.0, cx=50.0, cy=50.0)
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return CameraFrustum(intrinsics, np.array([1.4, 0.2, 0.15]), rotation, max_range)


def make_side_frustum():
    """A second camera at y = 1.4 looking along world -y, across the first one's view."""
    intrinsics = CameraIntrinsics(width=100, height=100, fx=600.0, fy=600.0, cx=50.0, cy=50.0)
    rotation = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    return CameraFrustum(intrinsics, np.array([0.2, 1.4, 0.15]), rotation, max_range=5.0)


def build(voxels, config=MapConfig(), **kwargs):
    return build_collision_grid(voxels, config, WORKSPACE, make_frustum(), **kwargs)


def sphere_at(voxels, index, radius=0.03):
    return voxels.centers_of(np.array([index])), np.array([radius])


def test_frustum_contains_only_what_projects_into_the_image_within_range():
    points = np.array(
        [
            [0.2, 0.2, 0.15],  # on the optical axis
            [1.6, 0.2, 0.15],  # behind the camera
            [0.2, 0.5, 0.15],  # beside the image
            [0.2, 0.2, 0.45],  # above the image
        ]
    )
    assert make_frustum().contains(points).tolist() == [True, False, False, False]
    assert not make_frustum(max_range=1.0).contains(points).any()


def test_frustum_union_contains_what_only_the_second_camera_sees():
    beside_first_view = np.array([[0.2, 0.5, 0.15]])
    nobody_sees = np.array([[0.6, 0.5, 0.45]])
    union = FrustumUnion((make_frustum(), make_side_frustum()))

    assert not make_frustum().contains(beside_first_view)[0]
    assert union.contains(beside_first_view)[0]
    assert not union.contains(nobody_sees)[0]


def test_the_out_of_view_rule_frees_nothing_that_either_camera_sees():
    voxels = make_voxels(VoxelState.UNKNOWN)
    cameras = (make_frustum(), make_side_frustum())

    def grid_with(frustum):
        return build_collision_grid(voxels, MapConfig(), WORKSPACE, frustum)

    blocked = grid_with(FrustumUnion(cameras)).blocked

    for camera in cameras:
        assert np.all(blocked[grid_with(camera).blocked])
    # The second view does add something: space the first camera alone would free.
    assert np.any(blocked & ~grid_with(cameras[0]).blocked)


def test_occupied_voxels_block():
    voxels = make_voxels()
    voxels.states[IN_VIEW] = VoxelState.OCCUPIED
    grid = build(voxels, revision=3)
    assert grid.blocked[IN_VIEW] and grid.finger_blocked[IN_VIEW]
    assert not grid.blocked[10, 20, 20]
    assert grid.revision == 3


def test_unknown_policy():
    voxels = make_voxels(VoxelState.UNKNOWN)
    assert build(voxels).blocked[IN_VIEW]
    assert not build(voxels, MapConfig(unknown_policy="free")).blocked[IN_VIEW]
    with pytest.raises(ValueError):
        build(voxels, MapConfig(unknown_policy="ocupied"))


def test_cell_model_frees_unseen_space_and_blocks_below_the_table():
    voxels = make_voxels(VoxelState.UNKNOWN)

    grid = build(voxels)
    assert not grid.blocked[OUT_OF_VIEW]
    assert grid.blocked[:, :, :5].all()

    without = build(voxels, MapConfig(cell_model=False))
    assert without.blocked[OUT_OF_VIEW]
    free_policy = MapConfig(cell_model=False, unknown_policy="free")
    assert not build(voxels, free_policy).blocked[BELOW_TABLE]


def test_cell_model_frees_unknown_space_beside_the_table():
    """Clutter only sits on the table, so space the robot's base hides is not an obstacle."""
    voxels = make_voxels(VoxelState.UNKNOWN)
    beside_table = (5, 20, 20)  # x = 0.055: in view, short of the table's edge at x = 0.15
    assert make_frustum().contains(voxels.centers_of(np.array([beside_table])))[0]

    assert not build(voxels).blocked[beside_table]
    assert build(voxels).blocked[IN_VIEW]
    assert build(voxels, MapConfig(cell_model=False)).blocked[beside_table]


def test_robot_filter_frees_the_spheres_but_not_the_cell():
    voxels = make_voxels(VoxelState.UNKNOWN)
    voxels.states[IN_VIEW] = VoxelState.OCCUPIED
    spheres = sphere_at(voxels, IN_VIEW)

    grid = build(voxels, robot_free_spheres=spheres)
    assert not grid.blocked[IN_VIEW]
    assert grid.distance_at(spheres[0])[0] > spheres[1][0]
    assert grid.blocked[30, 20, 20]

    ignored = build(voxels, MapConfig(robot_filter=False), robot_free_spheres=spheres)
    assert ignored.blocked[IN_VIEW]

    low = build(voxels, robot_free_spheres=sphere_at(voxels, (20, 20, 5)))
    assert low.blocked[20, 20, 4] and not low.blocked[20, 20, 5]


def count_freed(voxels, config=MapConfig(), **kwargs):
    return count_freed_voxels(voxels, config, WORKSPACE, make_frustum(), **kwargs)


def test_rule_counts_match_what_each_rule_frees_in_the_grid():
    voxels = make_voxels(VoxelState.UNKNOWN)
    spheres = sphere_at(voxels, IN_VIEW)
    counts = count_freed(voxels, robot_free_spheres=spheres)

    no_rules = build(voxels, MapConfig(cell_model=False, robot_filter=False))
    with_rules = build(voxels, robot_free_spheres=spheres)
    above_table = np.s_[:, :, 5:]
    freed = no_rules.blocked[above_table] & ~with_rules.blocked[above_table]
    assert sum(counts.values()) == freed.sum()
    assert all(count > 0 for count in counts.values())


def test_rule_counts_skip_what_the_cell_blocks_and_rules_that_are_off():
    voxels = make_voxels()
    voxels.states[BELOW_TABLE] = VoxelState.OCCUPIED
    low = count_freed(voxels, robot_free_spheres=sphere_at(voxels, BELOW_TABLE, radius=0.005))
    assert low == {"table_column": 0, "out_of_frustum": 0, "robot_filter": 0}

    unknown = make_voxels(VoxelState.UNKNOWN)
    free_policy = count_freed(unknown, MapConfig(unknown_policy="free"))
    assert set(free_policy.values()) == {0}
    switched_off = MapConfig(cell_model=False, robot_filter=False)
    assert set(count_freed(unknown, switched_off, robot_free_spheres=sphere_at(unknown, IN_VIEW)).values()) == {0}


def test_grasp_exception_applies_to_fingers_only_and_never_to_the_cell():
    voxels = make_voxels(VoxelState.UNKNOWN)
    free_mask = np.zeros(SHAPE, bool)
    free_mask[IN_VIEW] = free_mask[BELOW_TABLE] = True

    grid = build(voxels, finger_free_mask=free_mask)
    assert grid.blocked[IN_VIEW] and not grid.finger_blocked[IN_VIEW]
    assert grid.finger_blocked[BELOW_TABLE]
    assert grid.finger_distance[IN_VIEW] > 0 == grid.distance[IN_VIEW]

    off = build(voxels, MapConfig(grasp_exception=False), finger_free_mask=free_mask)
    assert np.array_equal(off.finger_blocked, off.blocked)


def test_distance_fields_match_brute_force():
    voxels = make_voxels()
    rng = np.random.default_rng(0)
    for index in rng.integers(0, 40, size=(20, 3)):
        voxels.states[tuple(index)] = VoxelState.OCCUPIED
    grid = build(voxels)
    blocked_centers = voxels.centers_of(np.argwhere(grid.blocked))

    assert np.all(grid.distance[grid.blocked] == 0)
    for index in rng.integers(0, 40, size=(10, 3)):
        offsets = blocked_centers - voxels.centers_of(index)
        expected = np.linalg.norm(offsets, axis=1).min()
        assert grid.distance[tuple(index)] == pytest.approx(expected, abs=1e-6)


def test_distance_is_infinite_when_nothing_blocks():
    config = replace(MapConfig(), cell_model=False)
    assert np.isinf(build(make_voxels(), config).distance).all()


def shadow_scene():
    """A target face at x = 0.205, seen from the camera, with unknown space behind it."""
    voxels = make_voxels(VoxelState.FREE)
    voxels.states[:21] = VoxelState.UNKNOWN
    y, z = np.meshgrid(np.arange(0.1825, 0.22, 0.0025), np.arange(0.1325, 0.17, 0.0025))
    points = np.stack([np.full(y.size, 0.205), y.ravel(), z.ravel()], axis=1)
    voxels.states[tuple(voxels.indices_of(points).T)] = VoxelState.OCCUPIED
    return voxels, points


def test_target_shadow_is_only_the_unknown_space_behind_the_target():
    voxels, points = shadow_scene()
    voxels.states[17, 20, 20] = VoxelState.FREE  # observed by some other ray

    shadow = target_shadow_mask(voxels, points, make_frustum().position, max_opening=0.08)

    assert shadow[19, 20, 20] and shadow[13, 20, 20]  # 1 cm and 7 cm behind
    assert not shadow[10, 20, 20]  # 10 cm behind, past the gripper's opening
    assert not shadow[25, 20, 20]  # in front of the target
    assert not shadow[17, 30, 20] and not shadow[17, 20, 30]  # beside and above
    assert not shadow[17, 20, 20]  # not unknown
    assert np.all(voxels.states[shadow] == VoxelState.UNKNOWN)


def test_transfer_mask_adds_the_targets_old_voxels_to_the_shadow():
    voxels, points = shadow_scene()
    shadow = target_shadow_mask(voxels, points, make_frustum().position, max_opening=0.08)
    mask = transfer_free_mask(voxels, points, shadow)
    old_target = tuple(voxels.indices_of(points[:1]).T)
    assert mask[old_target].all() and not shadow[old_target].any()
    assert np.all(mask[shadow])


def test_with_two_cameras_the_shadow_keeps_only_what_the_target_hides_from_both():
    from types import SimpleNamespace

    from robust_manipulation.config import StackConfig
    from robust_manipulation.pipeline import _target_shadow

    voxels, points = shadow_scene()
    behind_for_first_camera = (17, 20, 20)
    out_of_reach = replace(make_side_frustum(), max_range=1.0)

    def shadow_with(second_camera):
        # The second camera does not see the target, so whatever it cannot see
        # behind the target, something else hides from it.
        perception = SimpleNamespace(
            voxels=voxels,
            frustum=FrustumUnion((make_frustum(), second_camera)),
            view_target_points=[points, np.zeros((0, 3))],
        )
        return _target_shadow(perception, StackConfig())

    assert shadow_with(out_of_reach)[behind_for_first_camera]
    assert not shadow_with(make_side_frustum())[behind_for_first_camera]
