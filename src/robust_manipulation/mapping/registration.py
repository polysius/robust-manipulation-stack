"""Register an extra camera to the primary one, to take out their relative calibration error.

Each camera's extrinsic calibration is off by its own few millimeters and
fraction of a degree, so two cameras see one surface in two places. The doubled
surface thickens the target's cloud past what the gripper closes around. Cells
with several cameras fix this from the overlap of the clouds, which needs no
ground truth: rigid ICP moves the extra camera onto the primary one. The primary
camera's own error stays, since nothing here can see it.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robust_manipulation.config import WorkspaceConfig
from robust_manipulation.data import SensorFrame
from robust_manipulation.grasping.cloud import voxel_downsample
from robust_manipulation.mapping.rigid import moved, normals_toward, point_to_plane_step

# Thinning evens out the two cameras' densities and averages depth noise over frames.
_CLOUD_VOXEL = 0.005
# How far apart two points may be and still count as the same surface. The first
# value covers the largest expected calibration offset; the later ones tighten
# the match as the clouds close in.
_MATCH_DISTANCES = (0.03, 0.02, 0.01, 0.006)
_ITERATIONS_PER_DISTANCE = 10
# Matched points must face the same way, or the two sides of a thin part would pair up.
_MIN_NORMAL_COSINE = 0.8
_MIN_MATCHES = 100
# A larger correction than calibration error explains means the match went wrong.
_MAX_SHIFT = 0.05  # meters, of the moving cloud's centroid
_MAX_TURN_DEGREES = 5.0


def register_clouds(
    moving: np.ndarray,
    moving_viewpoint: np.ndarray,
    reference: np.ndarray,
    reference_viewpoint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The rigid motion (rotation, translation) that lays `moving` onto `reference`.

    Point-to-plane ICP: a point may slide along the surface it matches, so the
    table does not hold the clouds back where their samples differ. Returns the
    identity when the clouds overlap too little or the answer is implausible.
    """
    identity = np.eye(3), np.zeros(3)
    reference = voxel_downsample(reference, _CLOUD_VOXEL)
    moving = voxel_downsample(moving, _CLOUD_VOXEL)
    if min(len(reference), len(moving)) < _MIN_MATCHES:
        return identity

    normals = normals_toward(reference, reference_viewpoint)
    moving_normals = normals_toward(moving, moving_viewpoint)
    tree = cKDTree(reference)
    center = moving.mean(axis=0)

    rotation, translation = identity
    for max_distance in _MATCH_DISTANCES:
        for _ in range(_ITERATIONS_PER_DISTANCE):
            placed = moving @ rotation.T + translation
            distance, nearest = tree.query(placed)
            facing = np.sum((moving_normals @ rotation.T) * normals[nearest], axis=1)
            matched = (distance <= max_distance) & (facing >= _MIN_NORMAL_COSINE)
            if np.count_nonzero(matched) < _MIN_MATCHES:
                return identity
            step_rotation, step_translation = point_to_plane_step(
                placed[matched], reference[nearest[matched]], normals[nearest[matched]]
            )
            rotation = step_rotation @ rotation
            translation = step_rotation @ translation + step_translation

    shift = np.linalg.norm(center @ rotation.T + translation - center)
    turn = np.degrees(Rotation.from_matrix(rotation).magnitude())
    if shift > _MAX_SHIFT or turn > _MAX_TURN_DEGREES:
        return identity
    return rotation, translation


def register_frames(
    moving: list[SensorFrame], reference: list[SensorFrame], workspace: WorkspaceConfig
) -> list[SensorFrame]:
    """`moving`, one camera's frames, with its believed pose corrected to match `reference`."""
    rotation, translation = register_clouds(
        _cloud_in_box(moving, workspace),
        moving[0].camera_position,
        _cloud_in_box(reference, workspace),
        reference[0].camera_position,
    )
    return [moved(frame, rotation, translation) for frame in moving]


def _cloud_in_box(frames: list[SensorFrame], workspace: WorkspaceConfig) -> np.ndarray:
    points = np.vstack([frame.points for frame in frames])
    inside = np.all((points >= workspace.box_min) & (points <= workspace.box_max), axis=1)
    return points[inside]
