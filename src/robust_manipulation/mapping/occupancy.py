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

# Batch sizes chosen for speed only; the map does not depend on them.
_RAYS_PER_CHUNK = 4000
_VOXELS_PER_BATCH = 2000

# A ray through a voxel corner crosses two or three faces at once, and rounding
# must not decide which side of them it is on. So the traversal reads each
# position this far (in voxels) further along the ray.
_CORNER_NUDGE = 1e-6
# Rays end this much (in voxels) before their stopping point.
_END_MARGIN = 1e-4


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
        points = np.asarray(frame.points, dtype=np.float64).reshape(-1, 3)
        ranges = np.linalg.norm(points - origin, axis=1)
        hits = points[ranges <= max_range]

        free_rays = np.vstack(
            [np.asarray(frame.free_ray_endpoints, dtype=np.float64).reshape(-1, 3), points[ranges > max_range]]
        )
        free_rays = _shorten(origin, free_rays, max_range)

        # Mark the voxels the rays pass on a dense grid over the box, where
        # collecting and deduplicating their keys would need a sort. Every ray is
        # traced: rays that end in the same voxel can still pass on either side of
        # a voxel nearer the camera, so dropping one would leave holes in the map.
        # The extra layer of voxels around the box catches points that rounding
        # puts just past a face, which is cheaper than clipping every point.
        padded = np.zeros(np.add(self._shape, 2), dtype=bool)
        self._mark_along_rays(padded, origin, hits, stop_short=0.0)
        # Stop one voxel short, so the surface that ended the ray is not cleared.
        self._mark_along_rays(padded, origin, free_rays, stop_short=self.resolution)
        passed = padded[1:-1, 1:-1, 1:-1]

        hit_keys = _unique_rows(_voxel_keys(hits, self.resolution))
        hit_index = hit_keys - self._origin_key
        in_box = np.all((hit_index >= 0) & (hit_index < self._shape), axis=1)
        passed[tuple(hit_index[in_box].T)] = False  # a hit wins over a miss
        free_keys = np.argwhere(passed) + self._origin_key

        self._update_voxels(free_keys, occupied=False)
        self._update_voxels(hit_keys, occupied=True)
        self._tree.updateInnerOccupancy()
        self.revision += 1

    def _box_span(self, origin: np.ndarray, endpoints: np.ndarray) -> tuple[np.ndarray, ...]:
        """Unit directions and lengths of the rays, and the distances where each
        enters and leaves the box (or ends, if that comes first).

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
        return directions, lengths, enter, leave

    def _mark_along_rays(
        self, padded: np.ndarray, origin: np.ndarray, endpoints: np.ndarray, stop_short: float
    ) -> None:
        """Mark each box voxel a ray from origin passes through before its end.

        A ray stops stop_short before its own end, but runs on to the box's face
        when it leaves the box first: nothing ended it there. padded is the box's
        grid with one more layer of voxels on every side.
        """
        # Chunks keep the per-crossing arrays small enough to stay in the CPU cache.
        for chunk in np.array_split(endpoints, max(1, len(endpoints) // _RAYS_PER_CHUNK)):
            directions, lengths, enter, leave = self._box_span(origin, chunk)
            # The margin keeps rounding from carrying a ray over a face that lies
            # exactly where it should stop.
            stop = np.minimum(leave, lengths - stop_short) - _END_MARGIN * self.resolution
            crosses = stop > enter
            start_points = origin + directions[crosses] * enter[crosses, None]
            end_points = origin + directions[crosses] * stop[crosses, None]
            _mark_segments(
                padded,
                (start_points - self._origin) / self.resolution + 1,  # +1 for the padding
                (end_points - self._origin) / self.resolution + 1,
            )

    def _update_voxels(self, keys: np.ndarray, occupied: bool) -> None:
        """Give each voxel one hit or one miss. Call updateInnerOccupancy afterwards."""
        # updateNodes reads the points one coordinate at a time. That is about twice
        # as fast from tuples as from array rows, as long as the batches stay small.
        for first in range(0, len(keys), _VOXELS_PER_BATCH):
            centers = self._key_centers(keys[first : first + _VOXELS_PER_BATCH])
            self._tree.updateNodes(list(zip(*centers.T.tolist())), occupied, True)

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
        # Nearly every leaf is a single voxel, and those are written all at once.
        single = np.all(upper - lower == 1, axis=1)
        probabilities[tuple(lower[single].T)] = values[single]
        for (x0, y0, z0), (x1, y1, z1), value in zip(lower[~single], upper[~single], values[~single]):
            probabilities[x0:x1, y0:y1, z0:z1] = value

    def _leaf_boxes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Voxel index ranges and probability of each leaf that overlaps the grid."""
        x, y, z, sizes, values = [], [], [], [], []
        # There are about a million leaves. getX, getY and getZ cost about half
        # as much as getCoordinate, which builds an array for each leaf.
        for leaf in self._tree.begin_leafs():
            x.append(leaf.getX())
            y.append(leaf.getY())
            z.append(leaf.getZ())
            sizes.append(leaf.getSize())
            values.append(leaf.getOccupancy())

        # A pruned leaf is larger than one voxel and stands for the whole cube it covers.
        sizes = np.array(sizes)[:, None]
        corners = np.column_stack([x, y, z]) - sizes / 2
        lower = np.rint((corners - self._origin) / self.resolution).astype(np.int64)
        upper = lower + np.rint(sizes / self.resolution).astype(np.int64)

        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, self._shape)
        overlaps = np.all(upper > lower, axis=1)
        return lower[overlaps], upper[overlaps], np.array(values)[overlaps]


def clamp_shares(probabilities: np.ndarray, map_config: MapConfig) -> tuple[float | None, float | None]:
    """D1: the shares of observed voxels sitting at the clamping minimum and maximum.

    `probabilities` is a VoxelGrid's, NaN where unknown. Both shares are None
    when nothing was observed.
    """
    observed = probabilities[~np.isnan(probabilities)]
    if observed.size == 0:
        return None, None
    # The tree stores log-odds as float32, so the limits come back rounded. The
    # tolerance stays far below the 0.004 between the maximum and four hits.
    tolerance = 1e-4
    at_min = np.mean(observed <= map_config.clamp_min + tolerance)
    at_max = np.mean(observed >= map_config.clamp_max - tolerance)
    return float(at_min), float(at_max)


def _mark_segments(passed: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> None:
    """Set each voxel of passed that a segment from starts[n] to ends[n] goes through.

    Coordinates are in voxel units, so voxel faces sit at the integers. A segment
    goes through the voxel it starts in and then enters one more voxel at each
    face it crosses (the Amanatides-Woo traversal). Only the set of voxels
    matters here, so the crossings are computed for all segments at once, one
    axis at a time, instead of walking each segment voxel by voxel.
    """
    deltas = ends - starts
    lengths = np.maximum(np.linalg.norm(deltas, axis=1, keepdims=True), 1e-12)
    nudged_starts = starts + deltas / lengths * _CORNER_NUDGE
    passed[tuple(nudged_starts.astype(np.int32).T)] = True
    for axis in range(3):
        _mark_past_faces(passed, starts, nudged_starts, deltas, axis)


def _mark_past_faces(
    passed: np.ndarray, starts: np.ndarray, nudged_starts: np.ndarray, deltas: np.ndarray, axis: int
) -> None:
    """Set the voxels that the segments enter through a face normal to axis."""
    first_voxel = starts[:, axis].astype(np.int32)
    last_voxel = (starts[:, axis] + deltas[:, axis]).astype(np.int32)
    crossing = first_voxel != last_voxel
    starts, nudged_starts, deltas = starts[crossing], nudged_starts[crossing], deltas[crossing]
    first_voxel, last_voxel = first_voxel[crossing], last_voxel[crossing]

    # Each segment crosses the faces at consecutive integers, from just above its
    # lower end. All crossings go in one flat array, segment after segment, and
    # step numbers the crossings of each segment 0, 1, 2 and so on.
    counts = np.abs(last_voxel - first_voxel)
    lowest_face = np.minimum(first_voxel, last_voxel) + 1
    offsets = np.cumsum(counts) - counts
    step = np.arange(counts.sum(), dtype=np.int32) - np.repeat(offsets.astype(np.int32), counts)

    # The voxels are addressed by their position in the flattened grid.
    strides = (passed.shape[1] * passed.shape[2], passed.shape[2], 1)
    # Going up enters the voxel that starts at the face, going down the voxel
    # that ends there.
    first_entered = lowest_face - (deltas[:, axis] < 0)
    flat_index = step * strides[axis]
    flat_index += np.repeat(first_entered * strides[axis], counts)
    for other in (a for a in range(3) if a != axis):
        slope = deltas[:, other] / deltas[:, axis]
        at_lowest_face = nudged_starts[:, other] + (lowest_face - starts[:, axis]) * slope
        coordinate = step * np.repeat(slope, counts)
        coordinate += np.repeat(at_lowest_face, counts)
        flat_index += coordinate.astype(np.int32) * strides[other]
    passed.ravel()[flat_index] = True


def _shorten(origin: np.ndarray, endpoints: np.ndarray, max_range: float) -> np.ndarray:
    """Rays longer than max_range cut back to it, as OctoMap does for its rays."""
    vectors = endpoints - origin
    lengths = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return origin + vectors * np.minimum(1.0, max_range / lengths)


def _voxel_keys(points: np.ndarray, resolution: float) -> np.ndarray:
    """Integer voxel coordinates; OctoMap's voxel boundaries sit at multiples of the resolution."""
    return np.floor(np.asarray(points).reshape(-1, 3) / resolution).astype(np.int64)


# Voxel keys are packed into one int64 (21 bits per axis) so that np.unique
# runs on plain integers instead of rows, which is much faster.
_KEY_BITS = 21
_KEY_OFFSET = 1 << (_KEY_BITS - 1)  # keys from about -1e6 to 1e6 voxels: 10 km at 1 cm


def _unique_rows(keys: np.ndarray) -> np.ndarray:
    """Each voxel key once, because a voxel takes one update per frame."""
    shifted = keys + _KEY_OFFSET
    packed = (shifted[:, 0] << (2 * _KEY_BITS)) | (shifted[:, 1] << _KEY_BITS) | shifted[:, 2]
    _, first = np.unique(packed, return_index=True)
    return keys[first]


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
