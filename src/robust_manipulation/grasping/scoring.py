"""Robust grasp quality (reframe term 4) from contacts on the point cloud.

A finger's contact is where it first meets the cloud as the hand closes. With one
camera view a side of the object may be missing, so each test has three outcomes:
pass, fail, or unknown when a contact surface was never seen. Unknown is never
counted as a pass.
"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate

from .cloud import voxel_downsample

NORMAL_NEIGHBORS = 12
# Half the width of the finger pad, across the closing direction.
FINGER_HALF_WIDTH = 0.01
# The pad reaches this far past the TCP; behind the TCP it reaches back to the palm.
FINGERTIP_OVERHANG = 0.01
# Points this close to the outermost one are touched together.
CONTACT_DEPTH = 0.003
# Contacts closer than this are the same surface, so only one side was seen.
MIN_CONTACT_SEPARATION = 0.005
# A surface turned this far from the closing axis is the rim of another face
# (such as the top face's edge), so the face the finger would press on is unseen.
RIM_ANGLE_DEGREES = 70


class Contact(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


def estimate_normals(points: np.ndarray, neighbors: int = NORMAL_NEIGHBORS) -> np.ndarray:
    """Unit surface normals (N, 3) by local PCA. Their sign is arbitrary."""
    neighbors = min(neighbors, len(points))
    _, index = cKDTree(points).query(points, k=neighbors)
    local = points[index.reshape(len(points), neighbors)]
    local = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local)
    _, eigenvectors = np.linalg.eigh(covariance)
    return eigenvectors[:, :, 0]  # direction of least spread


def antipodal_score(
    candidate: GraspCandidate,
    points: np.ndarray,
    normals: np.ndarray,
    friction: float = 0.5,
    config: GraspConfig | None = None,
) -> float:
    """1.0 if both contacts were seen and the line between them lies in both friction cones."""
    verdict = _test_contacts(
        candidate.position, candidate.rotation, points, normals, friction, config or GraspConfig()
    )
    return float(verdict is Contact.PASS)


def robust_score(
    candidate: GraspCandidate,
    points: np.ndarray,
    normals: np.ndarray,
    rng: np.random.Generator,
    samples: int = 30,
    position_sigma: float = 0.005,
    rotation_sigma_degrees: float = 3,
    friction_range: tuple[float, float] = (0.4, 0.6),
    config: GraspConfig | None = None,
) -> float:
    """Share of perturbed poses and frictions under which the antipodal test passes."""
    verdicts = _sample_verdicts(
        candidate, points, normals, rng, samples,
        position_sigma, rotation_sigma_degrees, friction_range, config or GraspConfig(),
    )
    return verdicts.count(Contact.PASS) / samples


def rank_candidates(
    candidates: list[GraspCandidate],
    points: np.ndarray,
    rng: np.random.Generator,
    samples: int = 30,
    position_sigma: float = 0.005,
    rotation_sigma_degrees: float = 3,
    friction_range: tuple[float, float] = (0.4, 0.6),
    config: GraspConfig | None = None,
) -> list[GraspCandidate]:
    """Copies of the candidates with `score` set to the robust score, best first.

    One view often hides a contact face, leaving many grasps at score 0. Ties go
    to the grasp the cloud speaks against least often, then to the one that
    approaches most from above, which reaches into the least unseen space.
    """
    config = config or GraspConfig()
    if not candidates:
        return []
    cloud = voxel_downsample(points, config.downsample_voxel)
    normals = estimate_normals(cloud)

    ranked = []
    for candidate in candidates:
        verdicts = _sample_verdicts(
            candidate, cloud, normals, rng, samples,
            position_sigma, rotation_sigma_degrees, friction_range, config,
        )
        score = verdicts.count(Contact.PASS) / samples
        not_failed = 1 - verdicts.count(Contact.FAIL) / samples
        key = (score, not_failed, -candidate.approach[2])
        ranked.append((key, replace(candidate, score=score)))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    return [candidate for _, candidate in ranked]


def _sample_verdicts(
    candidate, points, normals, rng, samples,
    position_sigma, rotation_sigma_degrees, friction_range, config,
) -> list[Contact]:
    verdicts = []
    for _ in range(samples):
        position = candidate.position + rng.normal(0.0, position_sigma, 3)
        turn = rng.normal(0.0, np.radians(rotation_sigma_degrees), 3)
        rotation = candidate.rotation @ Rotation.from_rotvec(turn).as_matrix()
        friction = rng.uniform(*friction_range)
        verdicts.append(_test_contacts(position, rotation, points, normals, friction, config))
    return verdicts


def _test_contacts(position, rotation, points, normals, friction, config) -> Contact:
    """Close both fingers on the cloud and test the two contacts."""
    local = (points - position) @ rotation  # coordinates in the TCP frame
    footprint = (
        (np.abs(local[:, 0]) <= FINGER_HALF_WIDTH)
        & (local[:, 2] >= -config.finger_depth)
        & (local[:, 2] <= FINGERTIP_OVERHANG)
    )
    if not footprint.any():
        return Contact.FAIL  # the fingers close on air
    closing_offset = local[footprint, 1]
    if np.abs(closing_offset).max() > config.max_opening / 2:
        return Contact.FAIL  # an open finger would hit the object

    touched = local[footprint]
    touched_normals = normals[footprint] @ rotation
    far_side = closing_offset >= closing_offset.max() - CONTACT_DEPTH
    near_side = closing_offset <= closing_offset.min() + CONTACT_DEPTH
    contacts = [
        (touched[side].mean(axis=0), _outward_normal(touched_normals[side], outward))
        for side, outward in ((far_side, 1.0), (near_side, -1.0))
    ]

    line = contacts[0][0] - contacts[1][0]
    if line[1] < MIN_CONTACT_SEPARATION:
        return Contact.UNKNOWN
    line /= np.linalg.norm(line)

    cone_cosine = np.cos(np.arctan(friction))
    rim_cosine = np.cos(np.radians(RIM_ANGLE_DEGREES))
    verdict = Contact.PASS
    for (_, normal), outward in zip(contacts, (1.0, -1.0)):
        if abs(normal[1]) < rim_cosine:
            verdict = Contact.UNKNOWN
        elif outward * (normal @ line) < cone_cosine:
            return Contact.FAIL
    return verdict


def _outward_normal(patch_normals: np.ndarray, outward: float) -> np.ndarray:
    """Mean normal of a contact patch, turned to face the finger (+y or -y)."""
    signs = np.where(patch_normals[:, 1] * outward >= 0, 1.0, -1.0)
    mean = (patch_normals * signs[:, None]).mean(axis=0)
    return mean / max(np.linalg.norm(mean), 1e-9)
