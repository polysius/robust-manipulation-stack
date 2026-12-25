"""Grasp candidates around the target's principal axes.

PCA is a heuristic generator (reframe term 3): it proposes many poses, and
scoring and filtering decide which ones are any good.

Single-view handling: the camera sees only the near side of the object, so the
extent along the viewing direction can be underestimated. Before measuring any
extent, the cloud is thickened away from the camera by HIDDEN_DEPTH_PADDING.
Widths measured along the view direction come out larger, which makes the
generator prefer closing across extents it has seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.config import CameraConfig, GraspConfig
from robust_manipulation.data import GraspCandidate

from .cloud import voxel_downsample

HIDDEN_DEPTH_PADDING = 0.01
# Room the open fingers need beyond the object's width.
WIDTH_MARGIN = 0.005
# Room left between the palm and the object at the deepest insertion.
PALM_CLEARANCE = 0.005
SHALLOWEST_INSERTION = 0.01
# The fingertip pads reach about this far below the TCP in a top-down grasp.
MIN_TCP_HEIGHT = 0.008
# The hand is thick, so a horizontal approach needs the TCP higher above the table.
MIN_SIDE_TCP_HEIGHT = 0.03
# Extents ignore this share of points at each end, to shrug off stray depth pixels.
OUTLIER_PERCENT = 0.5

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
    points: np.ndarray, config: GraspConfig, camera_position: np.ndarray | None = None
) -> list[GraspCandidate]:
    """Unscored top-down and side grasps on the object, which rests on the table at z = 0."""
    if len(points) < 3:
        return []
    if camera_position is None:
        camera_position = CameraConfig().position
    cloud = _thicken_hidden_side(
        voxel_downsample(points, config.downsample_voxel), np.asarray(camera_position)
    )
    top = np.percentile(cloud[:, 2], 100 - OUTLIER_PERCENT)

    candidates = []
    for axis_u, axis_v in _horizontal_axis_pairs(cloud, config):
        center = _box_center(cloud, axis_u, axis_v, top)

        narrower = min((axis_u, axis_v), key=lambda axis: _extent(cloud, axis)[1])
        candidates += _candidates_around(
            cloud,
            base=_tcp_rotation(approach=DOWN, closing=narrower),
            anchor=center,
            tilts=TOP_TILT_DEGREES[: config.num_approach_tilts],
            deepest=min(config.finger_depth - PALM_CLEARANCE, top - MIN_TCP_HEIGHT),
            config=config,
        )

        side_height = max(MIN_SIDE_TCP_HEIGHT, top / 2)
        if side_height > top - PALM_CLEARANCE:
            continue  # too flat: a horizontal hand would hit the table
        side_anchor = np.array([center[0], center[1], side_height])
        for approach in (axis_u, -axis_u, axis_v, -axis_v):
            # Close horizontally only: a vertical grasp needs a finger under the object.
            # This closing sign makes a positive tilt point the approach downward.
            candidates += _candidates_around(
                cloud,
                base=_tcp_rotation(approach=approach, closing=np.cross(approach, DOWN)),
                anchor=side_anchor,
                tilts=SIDE_TILT_DEGREES[: config.num_approach_tilts],
                deepest=config.finger_depth - PALM_CLEARANCE,
                config=config,
            )
    return candidates


def _thicken_hidden_side(cloud: np.ndarray, camera_position: np.ndarray) -> np.ndarray:
    """Add a copy of the cloud shifted horizontally away from the camera."""
    away = cloud.mean(axis=0) - camera_position
    away[2] = 0.0
    away /= max(np.linalg.norm(away), 1e-9)
    return np.vstack([cloud, cloud + HIDDEN_DEPTH_PADDING * away])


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
    low, high = np.percentile(cloud @ axis, [OUTLIER_PERCENT, 100 - OUTLIER_PERCENT])
    return (low + high) / 2, high - low


def _box_center(cloud, axis_u, axis_v, top: float) -> np.ndarray:
    center = _extent(cloud, axis_u)[0] * axis_u + _extent(cloud, axis_v)[0] * axis_v
    center[2] = top / 2
    return center


def _tcp_rotation(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """World-from-TCP rotation: y closes the fingers, z approaches."""
    return np.column_stack([np.cross(closing, approach), closing, approach])


def _candidates_around(
    cloud: np.ndarray,
    base: np.ndarray,
    anchor: np.ndarray,
    tilts: tuple[int, ...],
    deepest: float,
    config: GraspConfig,
) -> list[GraspCandidate]:
    """Vary tilt, roll and depth around one base orientation.

    `anchor` is the point the approach line aims through.
    """
    deepest = max(deepest, 0.0)
    depths = np.linspace(min(SHALLOWEST_INSERTION, deepest), deepest, config.num_depths)

    candidates = []
    for tilt in tilts:
        for roll in ROLL_DEGREES[: config.num_rolls]:
            # Tilt about the closing axis (fingers stay on the same faces), then roll.
            offset = Rotation.from_euler("y", tilt, degrees=True) * Rotation.from_euler(
                "z", roll, degrees=True
            )
            rotation = base @ offset.as_matrix()
            closing, approach = rotation[:, 1], rotation[:, 2]

            middle, width = _extent(cloud, closing)
            if width + WIDTH_MARGIN > config.max_opening:
                continue
            centered = anchor + (middle - anchor @ closing) * closing
            first_surface = np.percentile(cloud @ approach, OUTLIER_PERCENT)

            for depth in depths:
                position = centered + (first_surface + depth - centered @ approach) * approach
                # The tolerance keeps the deepest top-down grasp despite rounding.
                if position[2] < MIN_TCP_HEIGHT - 1e-6:
                    continue
                candidates.append(
                    GraspCandidate(
                        position=position,
                        rotation=rotation,
                        width=float(width),
                        pregrasp_distance=config.pregrasp_distance,
                    )
                )
    return candidates
