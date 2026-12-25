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
        self._box_max = self._origin + np.array(self._shape) * self.resolution
        self._origin_key = np.rint(self._origin / self.resolution).astype(np.int64)

    def insert(self, frame: SensorFrame, max_range: float = CameraConfig.max_range) -> None:
        """Integrate one depth image.

        Follows OctoMap's own insertPointCloud rules: each voxel gets at most
        one update per frame, a hit wins over a miss, and a ray longer than
        max_range only clears up to max_range. Evidence therefore accumulates
        per frame, not per ray, which is what D1's numbers assume.

        The rays are traced here instead of in insertPointCloud because some
        rays must clear space without marking a hit (frame.free_ray_endpoints:
        the robot, a held object, pixels with no return), and OctoMap has no
        call for that.
        """
        origin = np.asarray(frame.camera_position, dtype=np.float64)
        points = _one_point_per_voxel(np.asarray(frame.points, dtype=np.float64), self.resolution)
        ranges = np.linalg.norm(points - origin, axis=1)
        hits = points[ranges <= max_range]

        free_rays = np.vstack(
            [np.asarray(frame.free_ray_endpoints, dtype=np.float64).reshape(-1, 3), points[ranges > max_range]]
        )
        # The map is only read inside the box, so a clear ray is cut where it leaves
        # the box. Rays fan out from the camera, so thinning them to one per voxel at
        # that far end drops only rays whose voxels another ray already clears.
        free_rays = self._cut_to_box(origin, _shorten(origin, free_rays, max_range))
        free_rays = _one_point_per_voxel(free_rays, self.resolution)

        # Mark the voxels the rays pass on a dense grid over the box: a scatter
        # per sample, where collecting and deduplicating keys would need a sort.
        passed = np.zeros(self._shape, dtype=bool)
        self._mark_along_rays(passed, origin, hits, stop_short=0.0)
        # Stop one voxel short, so the surface that ended the ray is not cleared.
        self._mark_along_rays(passed, origin, free_rays, stop_short=self.resolution)

        hit_keys = _voxel_keys(hits, self.resolution)
        hit_index = hit_keys - self._origin_key
        in_box = np.all((hit_index >= 0) & (hit_index < self._shape), axis=1)
        passed[tuple(hit_index[in_box].T)] = False  # a hit wins over a miss
        free_keys = np.argwhere(passed) + self._origin_key

        self._tree.updateNodes(self._key_centers(free_keys), False, True)
        self._tree.updateNodes(self._key_centers(hit_keys), True, True)
        self._tree.updateInnerOccupancy()
        self.revision += 1

    def _box_span(self, origin: np.ndarray, endpoints: np.ndarray) -> tuple[np.ndarray, ...]:
        """Unit directions of the rays and the distances where each enters and leaves the box.

        The slab method: a ray is inside the box where it is inside all three
        pairs of parallel planes. A ray that misses the box gets enter >= leave.
        """
        vectors = endpoints - origin
        lengths = np.maximum(np.linalg.norm(vectors, axis=1), 1e-12)
        directions = vectors / lengths[:, None]
        # A tiny stand-in for a zero component keeps the division finite; the ray
        # then reads as inside that slab everywhere or nowhere, as it should.
        safe = np.where(directions == 0, 1e-12, directions)
        to_lower = (self._origin - origin) / safe
        to_upper = (self._box_max - origin) / safe
        enter = np.maximum(np.minimum(to_lower, to_upper).max(axis=1), 0.0)
        leave = np.minimum(np.maximum(to_lower, to_upper).min(axis=1), lengths)
        return directions, enter, leave

    def _cut_to_box(self, origin: np.ndarray, endpoints: np.ndarray) -> np.ndarray:
        """Each ray ended where it leaves the box; rays that miss the box are dropped."""
        if len(endpoints) == 0:
            return endpoints.reshape(0, 3)
        directions, enter, leave = self._box_span(origin, endpoints)
        crosses = leave > enter
        return origin + directions[crosses] * leave[crosses, None]

    def _mark_along_rays(
        self, passed: np.ndarray, origin: np.ndarray, endpoints: np.ndarray, stop_short: float
    ) -> None:
        """Set passed[i, j, k] for each box voxel a ray from origin passes before its end.

        Samples every half voxel, which can skip a voxel the ray only grazes at
        a corner; such a voxel stays unknown, which errs toward blocking.
        """
        step = self.resolution / 2
        for chunk in np.array_split(endpoints, max(1, len(endpoints) // 2000)):
            if len(chunk) == 0:
                continue
            directions, starts, leaves = self._box_span(origin, chunk)
            # The hit voxel itself is unmarked later; stopping half a step early keeps
            # rounding from sampling past the endpoint.
            stops = leaves - stop_short - step / 2
            if not np.any(stops > starts):
                continue
            distances = np.arange(starts.min(), stops.max() + step, step)
            samples = origin + directions[:, None, :] * distances[None, :, None]
            inside = (distances[None, :] >= starts[:, None]) & (distances[None, :] < stops[:, None])
            index = _voxel_keys(samples[inside], self.resolution) - self._origin_key
            # Samples on the box faces can round one voxel outside it.
            index = np.clip(index, 0, np.array(self._shape) - 1)
            passed[tuple(index.T)] = True

    def _key_centers(self, keys: np.ndarray) -> np.ndarray:
        return (keys + 0.5) * self.resolution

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


def _shorten(origin: np.ndarray, endpoints: np.ndarray, max_range: float) -> np.ndarray:
    """Rays longer than max_range cut back to it, as OctoMap does for its rays."""
    vectors = endpoints - origin
    lengths = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return origin + vectors * np.minimum(1.0, max_range / lengths)


def _voxel_keys(points: np.ndarray, resolution: float) -> np.ndarray:
    """Integer voxel coordinates; OctoMap's voxel boundaries sit at multiples of the resolution."""
    return np.floor(np.asarray(points).reshape(-1, 3) / resolution).astype(np.int64)


def _one_point_per_voxel(points: np.ndarray, resolution: float) -> np.ndarray:
    """Keep one point per voxel. A voxel takes one update per frame anyway, so
    the extra points only cost ray tracing time."""
    if len(points) == 0:
        return points.reshape(0, 3)
    _, first = np.unique(_pack(_voxel_keys(points, resolution)), return_index=True)
    return points[np.sort(first)]


# Voxel keys are packed into one int64 (21 bits per axis) so that np.unique
# runs on plain integers instead of rows, which is much faster.
_KEY_BITS = 21
_KEY_OFFSET = 1 << (_KEY_BITS - 1)  # keys from about -1e6 to 1e6 voxels: 10 km at 1 cm


def _pack(keys: np.ndarray) -> np.ndarray:
    shifted = keys + _KEY_OFFSET
    return (shifted[:, 0] << (2 * _KEY_BITS)) | (shifted[:, 1] << _KEY_BITS) | shifted[:, 2]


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
