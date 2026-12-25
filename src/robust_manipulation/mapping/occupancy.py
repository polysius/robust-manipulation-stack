"""The probabilistic occupancy map (D1): an OctoMap octree and its dense view.

The map never thresholds for the planner's sake. It hands out each voxel's
probability and an unknown flag; `states` applies D1's v1 threshold on top, and
D2's rules live in collision_grid.py.
"""

from __future__ import annotations

import numpy as np
import octomap

from robust_manipulation.config import CameraConfig, MapConfig, WorkspaceConfig
from robust_manipulation.data import SensorFrame, VoxelGrid, VoxelState


class OccupancyMap:
    """OctoMap over the whole world, read out as a dense grid over the workspace box."""

    def __init__(self, map_config: MapConfig, workspace_config: WorkspaceConfig):
        self.resolution = map_config.resolution
        self.occupancy_threshold = map_config.occupancy_threshold
        self.revision = 0

        self._tree = octomap.OcTree(map_config.resolution)
        self._tree.setProbHit(map_config.prob_hit)
        self._tree.setProbMiss(map_config.prob_miss)
        self._tree.setClampingThresMin(map_config.clamp_min)
        self._tree.setClampingThresMax(map_config.clamp_max)
        self._tree.setOccupancyThres(map_config.occupancy_threshold)

        self._origin, self._shape = _grid_over_box(workspace_config, map_config.resolution)

    def insert(self, frame: SensorFrame, max_range: float = CameraConfig.max_range) -> None:
        """Integrate one depth image; each ray clears free space up to its hit point.

        OctoMap updates each voxel at most once per call, and a hit wins over a
        miss, so evidence accumulates per frame and not per ray. Pixels without
        a depth return carry no points and therefore clear nothing.
        """
        self._tree.insertPointCloud(
            np.asarray(frame.points, dtype=np.float64),
            np.asarray(frame.camera_position, dtype=np.float64),
            maxrange=max_range,
        )
        self.revision += 1

    def to_voxel_grid(self) -> VoxelGrid:
        """The state and probability of every voxel in the workspace box."""
        probabilities = np.full(self._shape, np.nan, dtype=np.float32)
        self._write_leaf_probabilities(probabilities)

        states = np.full(self._shape, VoxelState.UNKNOWN, dtype=np.uint8)
        known = ~np.isnan(probabilities)
        states[known] = VoxelState.FREE
        states[probabilities >= self.occupancy_threshold] = VoxelState.OCCUPIED
        return VoxelGrid(self._origin.copy(), self.resolution, states, probabilities)

    def _write_leaf_probabilities(self, probabilities: np.ndarray) -> None:
        """Copy every octree leaf into the dense array.

        Walking the leaves costs one step per stored node, while searching the
        tree for each of the box's millions of voxels would take far longer.
        """
        lower, upper, values = self._leaf_boxes()
        for (x0, y0, z0), (x1, y1, z1), value in zip(lower, upper, values):
            probabilities[x0:x1, y0:y1, z0:z1] = value

    def _leaf_boxes(self) -> tuple[list, list, list]:
        """Voxel index ranges and probability of each leaf that overlaps the grid."""
        centers, sizes, values = [], [], []
        for leaf in self._tree.begin_leafs():
            centers.append(leaf.getCoordinate())
            sizes.append(leaf.getSize())
            values.append(leaf.getOccupancy())
        if not values:
            return [], [], []

        # A pruned leaf is larger than one voxel and stands for the whole cube it covers.
        sizes = np.array(sizes)[:, None]
        corners = np.array(centers) - sizes / 2
        lower = np.rint((corners - self._origin) / self.resolution).astype(np.int64)
        upper = lower + np.rint(sizes / self.resolution).astype(np.int64)

        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, self._shape)
        overlaps = np.all(upper > lower, axis=1)
        return (
            lower[overlaps].tolist(),
            upper[overlaps].tolist(),
            np.array(values)[overlaps].tolist(),
        )


def _grid_over_box(
    workspace: WorkspaceConfig, resolution: float
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Origin and shape of the smallest grid that covers the box.

    The corners snap to multiples of the resolution, because that is where
    OctoMap puts its voxel boundaries. The tolerance absorbs division error such
    as -0.3 / 0.01 == -29.999999999999996.
    """
    tolerance = 1e-6
    first = np.floor(np.array(workspace.box_min) / resolution + tolerance).astype(np.int64)
    last = np.ceil(np.array(workspace.box_max) / resolution - tolerance).astype(np.int64)
    return first * resolution, tuple((last - first).tolist())
