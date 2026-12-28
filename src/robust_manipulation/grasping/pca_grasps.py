"""Grasp candidates around the target's principal axes.

PCA is a heuristic generator (reframe term 3): it proposes many poses, and
scoring and filtering decide which ones are any good.

Single-view handling: the camera sees only the near side of the object, so the
extent along the viewing direction can be underestimated. Before measuring any
extent, the cloud is thickened away from the camera by HIDDEN_DEPTH_PADDING.
Widths measured along the view direction come out larger, which makes the
generator prefer closing across extents it has seen. With symmetry completion
the cloud already has a far side, so it is not padded.

The open fingers need WIDTH_MARGIN beyond the object's width. On a wide object the
padding and that margin together can exceed the stroke although what the camera
saw fits with room to spare. GraspConfig.padding_may_use_margin then keeps the
grasp, as long as the padded width still fits between the open fingers.

With several cameras, the padding follows the average of their viewing
directions. It shrinks as the views spread apart, because one camera then sees
the sides another cannot, and vanishes for two cameras facing each other.

The hand is shallow (about 2 cm from the fingertips' grip point to the palm), so
every base orientation is also tried as deep as the palm allows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.config import CameraConfig, GraspConfig
from robust_manipulation.data import GraspCandidate

from .cloud import robust_bounds, voxel_downsample

HIDDEN_DEPTH_PADDING = 0.01
# Room the open fingers need beyond the object's width.
WIDTH_MARGIN = 0.005
# Room left between the palm and the object at the deepest insertion. The finger
# depth already allows for the collision check's padding, so little more is needed.
PALM_CLEARANCE = 0.001
# Half the size of the Panda hand's palm face: along the closing axis and across it.
PALM_HALF_SPAN = 0.10
PALM_HALF_THICKNESS = 0.032
SHALLOWEST_INSERTION = 0.01
# The fingertip pads reach about this far below the TCP in a top-down grasp.
MIN_TCP_HEIGHT = 0.008
# The hand is thick, so a horizontal approach needs the TCP higher above the table.
MIN_SIDE_TCP_HEIGHT = 0.03
# Tall objects get a second side grasp at this share of their height.
HIGH_SIDE_GRASP = 0.65
SIDE_HEIGHT_STEP = 0.02

# 180 degrees swaps the fingers, which gives IK a second wrist solution.
ROLL_DEGREES = (0, 180, 15, -15, 195, 165, 30, -30)
TOP_TILT_DEGREES = (0, 15, -15, 30, -30)
# Side grasps only tilt downward, so the hand stays away from the table.
SIDE_TILT_DEGREES = (0, 15, 30, 45, 60)

DOWN = np.array([0.0, 0.0, -1.0])


@dataclass(frozen=True)
class PrincipalFrame:
    """PCA of an object's points."""

    centroid: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3) right-handed, columns sorted by decreasing variance
    extents: np.ndarray  # (3,) full length of the object along each axis


def principal_frame(points: np.ndarray, downsample_voxel: float) -> PrincipalFrame:
    """Principal axes and extents of the points, after evening out their density."""
    even = voxel_downsample(points, downsample_voxel)
    centroid = even.mean(axis=0)
    centered = even - centroid
    _, eigenvectors = np.linalg.eigh(centered.T @ centered / len(even))
    axes = eigenvectors[:, ::-1].copy()  # eigh sorts by increasing variance
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return PrincipalFrame(centroid, axes, np.ptp(centered @ axes, axis=0))


def generate_candidates(
    points: np.ndarray, config: GraspConfig, camera_positions: np.ndarray | None = None
) -> list[GraspCandidate]:
    """Unscored top-down and side grasps on the object, which rests on the table at z = 0.

    `camera_positions` is where the points were seen from: (3,) for one camera,
    (V, 3) for several.
    """
    if len(points) < 3:
        return []
    if camera_positions is None:
        camera_positions = CameraConfig().position
    seen = cloud = voxel_downsample(points, config.downsample_voxel)
    if not config.symmetry_completion:
        cloud = _thicken_hidden_side(seen, np.atleast_2d(camera_positions))
    _, top = robust_bounds(cloud[:, 2])

    candidates = []
    for axis_u, axis_v in _horizontal_axis_pairs(cloud, config):
        center = _box_center(cloud, axis_u, axis_v, top)

        narrower = min((axis_u, axis_v), key=lambda axis: _extent(cloud, axis)[1])
        candidates += _candidates_around(
            cloud,
            seen,
            base=_tcp_rotation(approach=DOWN, closing=narrower),
            anchor=center,
            tilts=TOP_TILT_DEGREES[: config.num_approach_tilts],
            config=config,
        )

        for side_height in _side_heights(top):
            side_anchor = np.array([center[0], center[1], side_height])
            for approach in (axis_u, -axis_u, axis_v, -axis_v):
                # Close horizontally only: a vertical grasp needs a finger under the object.
                # This closing sign makes a positive tilt point the approach downward.
                candidates += _candidates_around(
                    cloud,
                    seen,
                    base=_tcp_rotation(approach=approach, closing=np.cross(approach, DOWN)),
                    anchor=side_anchor,
                    tilts=SIDE_TILT_DEGREES[: config.num_approach_tilts],
                    config=config,
                )
    return candidates


def spends_width_margin(candidate: GraspCandidate, config: GraspConfig) -> bool:
    """Whether the open fingers have less than WIDTH_MARGIN beyond the candidate's width."""
    return candidate.width + WIDTH_MARGIN > config.max_opening


def centroid_grasps(points: np.ndarray, config: GraspConfig) -> list[GraspCandidate]:
    """The naive baseline: one top-down grasp at the centroid of the seen points.

    This is the centroid grasp as published systems use it: hand over the middle
    of the segmented cloud, pointing down, fingers aligned by PCA of the points
    projected onto the table (for example arXiv 2207.10106 and 1710.01439). It
    closes across the narrower principal axis, or the other one if only that
    fits the hand. It has none of the generator's help: no hidden-side padding,
    no re-centering on the closing extent and no other poses.

    The TCP goes to the centroid, or as close to it as the palm and the table
    allow. The list holds that grasp twice, with the fingers swapped, because a
    parallel gripper cannot tell the two apart and IK may reach only one. It is
    empty when the object is wider than the hand along both axes.
    """
    if len(points) < 3:
        return []
    cloud = voxel_downsample(points, config.downsample_voxel)
    centroid = cloud.mean(axis=0)
    major = principal_frame(cloud * [1.0, 1.0, 0.0], config.downsample_voxel).axes[:, 0]
    axes = _axis_pair(np.arctan2(major[1], major[0]))

    for closing in sorted(axes, key=lambda axis: _extent(cloud, axis)[1]):
        width = _extent(cloud, closing)[1]
        if width + WIDTH_MARGIN <= config.max_opening:
            break
    else:
        return []

    candidates = []
    for direction in (closing, -closing):
        rotation = _tcp_rotation(approach=DOWN, closing=direction)
        positions = _insertion_positions(cloud, centroid, rotation, config)
        if positions:
            candidates.append(
                GraspCandidate(
                    position=positions[-1],  # the deepest: nearest the centroid
                    rotation=rotation,
                    width=float(width),
                    pregrasp_distance=config.pregrasp_distance,
                )
            )
    return candidates


def _side_heights(top: float) -> list[float]:
    """TCP heights for side grasps: mid-height, and higher up on tall objects.

    A low horizontal hand runs into the table or a short neighbor, so tall objects
    get a second, higher try. A flat object gets none.
    """
    heights = [max(MIN_SIDE_TCP_HEIGHT, top / 2)]
    if top * HIGH_SIDE_GRASP > heights[0] + SIDE_HEIGHT_STEP:
        heights.append(top * HIGH_SIDE_GRASP)
    return [height for height in heights if height <= top - SHALLOWEST_INSERTION]


def _thicken_hidden_side(cloud: np.ndarray, camera_positions: np.ndarray) -> np.ndarray:
    """Add a copy of the cloud shifted horizontally away from the cameras (V, 3)."""
    away = cloud.mean(axis=0) - camera_positions  # one row per camera
    away[:, 2] = 0.0
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    return np.vstack([cloud, cloud + HIDDEN_DEPTH_PADDING * away.mean(axis=0)])


def _horizontal_axis_pairs(
    cloud: np.ndarray, config: GraspConfig
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs of perpendicular table-plane axes to build grasps around.

    The object rests on the table, so PCA runs on the footprint. Full 3D axes
    tilt when one view samples only the top and front faces. A square or round
    footprint leaves PCA's axes arbitrary (a square box could be measured across
    its diagonal), so the tightest bounding rectangle is offered as well.
    """
    footprint = cloud * [1.0, 1.0, 0.0]
    major = principal_frame(footprint, config.downsample_voxel).axes[:, 0]
    pca_yaw = np.arctan2(major[1], major[0])

    yaws = np.radians(np.arange(0, 90))
    areas = [
        np.prod([_extent(cloud, axis)[1] for axis in _axis_pair(yaw)]) for yaw in yaws
    ]
    box_yaw = yaws[np.argmin(areas)]

    pairs = [_axis_pair(box_yaw)]
    difference = np.degrees(pca_yaw - box_yaw) % 90
    if min(difference, 90 - difference) > 10:
        pairs.append(_axis_pair(pca_yaw))
    return pairs


def _axis_pair(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([np.cos(yaw), np.sin(yaw), 0.0]),
        np.array([-np.sin(yaw), np.cos(yaw), 0.0]),
    )


def _extent(cloud: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    """Middle and length of the cloud's span along a unit axis."""
    low, high = robust_bounds(cloud @ axis)
    return (low + high) / 2, high - low


def _box_center(cloud, axis_u, axis_v, top: float) -> np.ndarray:
    center = _extent(cloud, axis_u)[0] * axis_u + _extent(cloud, axis_v)[0] * axis_v
    center[2] = top / 2
    return center


def _tcp_rotation(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """World-from-TCP rotation: y closes the fingers, z approaches."""
    return np.column_stack([np.cross(closing, approach), closing, approach])


def _fits_hand(width: float, seen_width: float, config: GraspConfig) -> bool:
    """Whether the open fingers fit around an object `width` wide, `seen_width` of it seen."""
    if width + WIDTH_MARGIN <= config.max_opening:
        return True
    return (
        config.padding_may_use_margin
        and seen_width + WIDTH_MARGIN <= config.max_opening
        and width <= config.max_opening
    )


def _candidates_around(
    cloud: np.ndarray,
    seen: np.ndarray,
    base: np.ndarray,
    anchor: np.ndarray,
    tilts: tuple[int, ...],
    config: GraspConfig,
) -> list[GraspCandidate]:
    """Vary tilt, roll and depth around one base orientation.

    `cloud` is `seen` with the padding for the unseen side, if it got any.
    `anchor` is the middle of the object at the height the approach line aims through.
    """
    candidates = []
    for tilt in tilts:
        for roll in ROLL_DEGREES[: config.num_rolls]:
            # Tilt about the closing axis (fingers stay on the same faces), then roll.
            offset = Rotation.from_euler("y", tilt, degrees=True) * Rotation.from_euler(
                "z", roll, degrees=True
            )
            rotation = base @ offset.as_matrix()
            closing = rotation[:, 1]

            middle, width = _extent(cloud, closing)
            if not _fits_hand(width, _extent(seen, closing)[1], config):
                continue
            centered = anchor + (middle - anchor @ closing) * closing

            for position in _insertion_positions(cloud, centered, rotation, config):
                candidates.append(
                    GraspCandidate(
                        position=position,
                        rotation=rotation,
                        width=float(width),
                        pregrasp_distance=config.pregrasp_distance,
                    )
                )
    return candidates


def _insertion_positions(
    cloud: np.ndarray, middle: np.ndarray, rotation: np.ndarray, config: GraspConfig
) -> list[np.ndarray]:
    """TCP positions along the approach line through `middle`, shallowest first.

    The deepest one brings the TCP to the middle of the object, unless the palm
    meets the object first. Only points under the palm count: with a tilted
    approach, a rim far to the side would otherwise stop the fingers short.
    """
    local = (cloud - middle) @ rotation  # coordinates relative to the approach line
    under_palm = (np.abs(local[:, 0]) <= PALM_HALF_THICKNESS) & (
        np.abs(local[:, 1]) <= PALM_HALF_SPAN
    )
    if not under_palm.any():
        return []
    # Distances along the approach, measured from `middle`.
    first_surface, _ = robust_bounds(local[under_palm, 2])
    shallowest = first_surface + SHALLOWEST_INSERTION
    deepest = min(first_surface + config.finger_depth - PALM_CLEARANCE, max(0.0, shallowest))

    approach = rotation[:, 2]
    if approach[2] < 0:  # moving down: stop before the fingertips reach the table
        deepest = min(deepest, (middle[2] - MIN_TCP_HEIGHT) / -approach[2])

    depths = np.linspace(min(shallowest, deepest), deepest, config.num_depths)
    positions = [middle + depth * approach for depth in np.unique(depths)]
    # The tolerance keeps the deepest top-down grasp despite rounding.
    return [position for position in positions if position[2] >= MIN_TCP_HEIGHT - 1e-6]
