"""Rigid-motion steps shared by the two camera pose corrections.

`registration` lays one camera's cloud onto another's, and `self_calibration`
lays a camera's cloud onto geometry the cell already knows.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.data import SensorFrame
from robust_manipulation.grasping.scoring import estimate_normals

# Enough neighbors that depth noise does not tilt the normals.
_NORMAL_NEIGHBORS = 20


def moved(frame: SensorFrame, rotation: np.ndarray, translation: np.ndarray) -> SensorFrame:
    """The frame as seen from a camera pose moved by the rigid motion."""
    return replace(
        frame,
        camera_position=rotation @ frame.camera_position + translation,
        camera_rotation=rotation @ frame.camera_rotation,
        points=frame.points @ rotation.T + translation,
        free_ray_endpoints=frame.free_ray_endpoints @ rotation.T + translation,
    )


def normals_toward(points: np.ndarray, viewpoint: np.ndarray) -> np.ndarray:
    """Unit normals turned to face the camera that saw the points."""
    normals = estimate_normals(points, _NORMAL_NEIGHBORS)
    away = np.sum(normals * (viewpoint - points), axis=1) < 0
    normals[away] *= -1
    return normals


def point_to_plane_step(
    points: np.ndarray, matches: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The small rigid motion that best moves each point onto its match's tangent plane.

    Least squares with the rotation linearized, about the points' centroid so that
    turning and shifting stay separate. A direction no surface constrains, such
    as sliding along a lone plane, gets no motion (the minimum-norm solution).
    """
    center = points.mean(axis=0)
    jacobian = np.hstack([np.cross(points - center, normals), normals])
    residual = np.sum((matches - points) * normals, axis=1)
    solution = np.linalg.lstsq(jacobian, residual, rcond=1e-3)[0]
    rotation = Rotation.from_rotvec(solution[:3]).as_matrix()
    return rotation, solution[3:] + center - rotation @ center
