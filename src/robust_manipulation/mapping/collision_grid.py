"""Turn the voxel map into what the planner collides against (D1 and D2).

Unknown voxels block, two rules narrow what counts as unknown or blocked (the
robot filter and the static cell model), and one exception lets the fingers
reach into the target's occlusion shadow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from robust_manipulation.config import MapConfig, WorkspaceConfig
from robust_manipulation.data import (
    CameraIntrinsics,
    CollisionGrid,
    TableFloor,
    VoxelGrid,
    VoxelState,
)


@dataclass(frozen=True)
class CameraFrustum:
    """The part of the world the depth camera can see, ignoring occlusion."""

    intrinsics: CameraIntrinsics
    position: np.ndarray  # (3,) sensor origin in the world frame
    rotation: np.ndarray  # (3, 3) world-from-camera, camera looks along its -z (OpenGL)
    max_range: float  # meters along the ray

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Boolean mask (N,) of world points that project into the image within range."""
        offsets = np.asarray(points) - self.position
        # Row vectors times the rotation apply its inverse: world to camera frame.
        x, y, z = (offsets @ self.rotation).T
        depth = -z
        in_front = depth > 0

        # Multiply through by depth instead of dividing, so points at depth 0 need no care.
        # Image columns grow with camera x, image rows grow against camera y.
        k = self.intrinsics
        u_times_depth = k.fx * x + k.cx * depth
        v_times_depth = -k.fy * y + k.cy * depth
        in_columns = (u_times_depth >= 0) & (u_times_depth <= k.width * depth)
        in_rows = (v_times_depth >= 0) & (v_times_depth <= k.height * depth)

        in_range = np.linalg.norm(offsets, axis=1) <= self.max_range
        return in_front & in_columns & in_rows & in_range


@dataclass(frozen=True)
class FrustumUnion:
    """What several fixed cameras can see between them, ignoring occlusion.

    D2's out-of-view rule must free only space that no camera can see.
    """

    frustums: tuple[CameraFrustum, ...]

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Boolean mask (N,) of world points inside at least one camera's frustum."""
        return np.any([frustum.contains(points) for frustum in self.frustums], axis=0)


def build_collision_grid(
    voxels: VoxelGrid,
    map_config: MapConfig,
    workspace_config: WorkspaceConfig,
    camera_frustum: CameraFrustum | FrustumUnion,
    robot_free_spheres: tuple[np.ndarray, np.ndarray] | None = None,
    finger_free_mask: np.ndarray | None = None,
    revision: int = 0,
    finger_floor: TableFloor | None = None,
) -> CollisionGrid:
    """Apply D2's policy, rules and exception, then compute the distance fields.

    `robot_free_spheres` is (centers (S, 3), radii (S,)) of the padded robot at
    the start state. `finger_free_mask` is a voxel mask that only the finger
    links may enter: the target's region from `transfer_free_mask`, plus all
    unknown voxels with `fingers_enter_unknown`. With `finger_floor`, the table's
    voxels leave the finger field too, the cell model's among them, and the
    checker tests the fingers' true shape against the floor instead.
    """
    blocked = voxels.states == VoxelState.OCCUPIED
    blocked |= _blocking_unknown(voxels, map_config, workspace_config, camera_frustum)

    if map_config.robot_filter and robot_free_spheres is not None:
        blocked &= ~_sphere_mask(voxels, *robot_free_spheres)

    # The cell model is applied after every exception so that it wins over all of them.
    cell = np.zeros(voxels.shape, dtype=bool)
    if map_config.cell_model:
        cell = _cell_model_mask(voxels, workspace_config)
    blocked |= cell

    finger_blocked = blocked.copy()
    if map_config.grasp_exception and finger_free_mask is not None:
        finger_blocked &= ~finger_free_mask
        finger_blocked |= cell
    if finger_floor is not None:
        finger_blocked &= ~_table_surface_mask(voxels, workspace_config, finger_floor)

    distance = _distance_to_blocked(blocked, voxels.resolution)
    if np.array_equal(blocked, finger_blocked):
        finger_distance = distance.copy()
    else:
        finger_distance = _distance_to_blocked(finger_blocked, voxels.resolution)

    return CollisionGrid(
        origin=voxels.origin.copy(),
        resolution=voxels.resolution,
        blocked=blocked,
        distance=distance,
        finger_blocked=finger_blocked,
        finger_distance=finger_distance,
        revision=revision,
        finger_floor=finger_floor,
    )


def target_shadow_mask(
    voxels: VoxelGrid,
    target_points: np.ndarray,
    camera_position: np.ndarray,
    max_opening: float,
) -> np.ndarray:
    """D2's grasp exception region: the unknown voxels hidden behind the target.

    Follows each camera ray on past its target point for `max_opening` meters.
    Half-voxel steps keep the samples from skipping over voxels along a ray.
    """
    target_points = np.asarray(target_points, dtype=np.float64)
    rays = target_points - camera_position
    directions = rays / np.linalg.norm(rays, axis=1, keepdims=True)

    num_samples = int(np.ceil(max_opening / (voxels.resolution / 2))) + 1
    depths = np.linspace(0.0, max_opening, num_samples)
    samples = target_points[:, None, :] + depths[None, :, None] * directions[:, None, :]

    behind_target = _voxels_containing(voxels, samples.reshape(-1, 3))
    return behind_target & (voxels.states == VoxelState.UNKNOWN)


def transfer_free_mask(
    voxels: VoxelGrid, target_points: np.ndarray, shadow_mask: np.ndarray
) -> np.ndarray:
    """The voxels the fingers and the attached target ignore until the next scan (D2).

    Those are the target's old voxels and its shadow. Pass the target's points
    from every inserted frame, or voxels hit only by another frame's noise remain.
    """
    return _voxels_containing(voxels, target_points) | shadow_mask


def count_freed_voxels(
    voxels: VoxelGrid,
    map_config: MapConfig,
    workspace_config: WorkspaceConfig,
    camera_frustum: CameraFrustum | FrustumUnion,
    robot_free_spheres: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, int]:
    """How many voxels each of D2's rules frees in `build_collision_grid`.

    A voxel counts once: the cell model's two rules come first, so the robot
    filter counts only what would still block without it. Voxels below the table
    top never count, because the cell model blocks them whatever else applies.
    """
    beside_table, out_of_view = _unknown_freed_by_cell_model(
        voxels, map_config, workspace_config, camera_frustum
    )
    cell = np.zeros(voxels.shape, dtype=bool)
    if map_config.cell_model:
        cell = _cell_model_mask(voxels, workspace_config)

    filtered = np.zeros(voxels.shape, dtype=bool)
    if map_config.robot_filter and robot_free_spheres is not None:
        blocked = voxels.states == VoxelState.OCCUPIED
        blocked |= _blocking_unknown(voxels, map_config, workspace_config, camera_frustum)
        filtered = blocked & _sphere_mask(voxels, *robot_free_spheres)

    freed = {"table_column": beside_table, "out_of_frustum": out_of_view, "robot_filter": filtered}
    return {rule: int(np.count_nonzero(mask & ~cell)) for rule, mask in freed.items()}


def _blocking_unknown(
    voxels: VoxelGrid,
    map_config: MapConfig,
    workspace_config: WorkspaceConfig,
    camera_frustum: CameraFrustum | FrustumUnion,
) -> np.ndarray:
    """The unknown voxels that block under the configured policy."""
    if map_config.unknown_policy == "free":
        return np.zeros(voxels.shape, dtype=bool)
    if map_config.unknown_policy != "occupied":
        raise ValueError(f"unknown_policy must be 'occupied' or 'free': {map_config.unknown_policy}")

    beside_table, out_of_view = _unknown_freed_by_cell_model(
        voxels, map_config, workspace_config, camera_frustum
    )
    return (voxels.states == VoxelState.UNKNOWN) & ~beside_table & ~out_of_view


def _unknown_freed_by_cell_model(
    voxels: VoxelGrid,
    map_config: MapConfig,
    workspace_config: WorkspaceConfig,
    camera_frustum: CameraFrustum | FrustumUnion,
) -> tuple[np.ndarray, np.ndarray]:
    """The unknown voxels the cell model frees: beside the table's column, and
    inside the column but out of every camera's view.

    The cell model assumes clutter only sits on the table, so unknown space can
    hide an obstacle only above the table. Elsewhere the model is trusted: out of
    view, and in the shadow the robot's base casts behind itself.
    """
    nothing = np.zeros(voxels.shape, dtype=bool)
    # Treating unknown space as free leaves these rules nothing to do.
    if not map_config.cell_model or map_config.unknown_policy == "free":
        return nothing, nothing.copy()

    unknown = voxels.states == VoxelState.UNKNOWN
    column = _table_column_mask(voxels, workspace_config)
    indices = np.argwhere(unknown & column)
    unseen = indices[~camera_frustum.contains(voxels.centers_of(indices))]
    out_of_view = nothing.copy()
    out_of_view[tuple(unseen.T)] = True
    return unknown & ~column, out_of_view


def _table_column_mask(voxels: VoxelGrid, workspace: WorkspaceConfig) -> np.ndarray:
    """The voxels above the table's footprint, at any height."""
    center = np.array(workspace.table_center[:2])
    half = np.array(workspace.table_half_size[:2])
    xs = voxels.origin[0] + (np.arange(voxels.shape[0]) + 0.5) * voxels.resolution
    ys = voxels.origin[1] + (np.arange(voxels.shape[1]) + 0.5) * voxels.resolution
    in_x = np.abs(xs - center[0]) <= half[0]
    in_y = np.abs(ys - center[1]) <= half[1]
    footprint = in_x[:, None] & in_y[None, :]
    return np.broadcast_to(footprint[:, :, None], voxels.shape).copy()


def _table_surface_mask(
    voxels: VoxelGrid, workspace: WorkspaceConfig, floor: TableFloor
) -> np.ndarray:
    """The table itself: the voxels over its footprint whose center is less than one
    voxel above the floor. The sensor's noise puts the surface in that first layer.
    """
    column = _table_column_mask(voxels, workspace)
    indices = np.argwhere(column)
    low = indices[floor.height_above(voxels.centers_of(indices)) < voxels.resolution]
    mask = np.zeros(voxels.shape, dtype=bool)
    mask[tuple(low.T)] = True
    return mask


def _cell_model_mask(voxels: VoxelGrid, workspace: WorkspaceConfig) -> np.ndarray:
    """The static cell: everything below the table top, which includes the table box."""
    table_top = workspace.table_center[2] + workspace.table_half_size[2]
    layer_heights = voxels.origin[2] + (np.arange(voxels.shape[2]) + 0.5) * voxels.resolution
    return np.broadcast_to(layer_heights < table_top, voxels.shape).copy()


def _sphere_mask(voxels: VoxelGrid, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """The voxels touched by any of the spheres.

    Each radius is widened by half a voxel diagonal. `distance_at` measures from
    the center of the voxel holding a point, so without the margin a blocked
    voxel could still read closer than the radius and reject the start state.
    """
    margin = voxels.resolution * np.sqrt(3) / 2
    mask = np.zeros(voxels.shape, dtype=bool)
    for center, radius in zip(np.asarray(centers), np.asarray(radii)):
        reach = radius + margin
        # Only test the voxels in the sphere's bounding box, not the whole grid.
        low = np.maximum(voxels.indices_of(center - reach), 0)
        high = np.minimum(voxels.indices_of(center + reach) + 1, voxels.shape)
        if np.any(high <= low):
            continue
        box = tuple(slice(start, stop) for start, stop in zip(low, high))
        offsets = np.stack(np.mgrid[box], axis=-1)
        distances = np.linalg.norm(voxels.centers_of(offsets) - center, axis=-1)
        mask[box] |= distances <= reach
    return mask


def _voxels_containing(voxels: VoxelGrid, points: np.ndarray) -> np.ndarray:
    """A voxel mask of the grid's voxels that hold at least one of the points."""
    indices = voxels.indices_of(points)
    mask = np.zeros(voxels.shape, dtype=bool)
    mask[tuple(indices[voxels.contains(indices)].T)] = True
    return mask


def _distance_to_blocked(blocked: np.ndarray, resolution: float) -> np.ndarray:
    """Meters from each voxel to the nearest blocked voxel, 0 inside one."""
    # SciPy's result is meaningless when there is nothing to measure the distance to.
    if not blocked.any():
        return np.full(blocked.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~blocked, sampling=resolution).astype(np.float32)
