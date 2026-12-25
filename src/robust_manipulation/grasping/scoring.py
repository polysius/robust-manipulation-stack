"""Robust grasp quality (reframe term 4) from contacts on the point cloud.

A finger's contact is where it first meets the cloud as the hand closes. With one
camera view a side of the object may be missing, so each test has three outcomes:
pass, fail, or unknown when a contact surface was never seen. Unknown is never
counted as a pass.

That leaves most grasps without a single pass, so ranking also weighs what one
view does show: how far the grasp sits from the object's middle, how much of the
object's footprint is left at their height and above, and how far below the
object's top they reach.
"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate

from .cloud import robust_bounds, voxel_downsample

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

# Weights of the ranking score. Fitted loosely to simulated lifts of YCB objects;
# the ranking changes little when any of them is halved or doubled.
PASS_WEIGHT = 1.0
FAIL_WEIGHT = 0.5
FOOTPRINT_WEIGHT = 1.5
OFF_CENTER_WEIGHT = 20.0  # per meter
DEPTH_WEIGHT = 40.0  # per meter
# Below this depth the pads are clear of a lip or rim, so deeper earns nothing more.
USEFUL_DEPTH = 0.02
# Points this far below the TCP still belong to the part of the object being held.
HELD_PART_MARGIN = 0.01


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
    """Copies of the candidates with `score` set to the ranking score, best first.

    The score adds the shares of perturbed poses that pass and fail the antipodal
    test to the three shape terms. It can be negative.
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
        score = (
            PASS_WEIGHT * verdicts.count(Contact.PASS) / samples
            - FAIL_WEIGHT * verdicts.count(Contact.FAIL) / samples
            + FOOTPRINT_WEIGHT * footprint_fill(candidate, cloud)
            - OFF_CENTER_WEIGHT * off_center_distance(candidate, cloud)
            + DEPTH_WEIGHT * depth_below_top(candidate, cloud)
        )
        ranked.append(replace(candidate, score=score))
    ranked.sort(key=lambda candidate: candidate.score, reverse=True)
    return ranked


def off_center_distance(candidate: GraspCandidate, points: np.ndarray) -> float:
    """Horizontal distance from the TCP to the middle of the object's bounding box.

    A grasp off to the side leaves gravity a lever to turn the object in the
    fingers. A side grasp that stops short of the middle closes on the narrow
    front of a round object.
    """
    low, high = robust_bounds(points)
    return float(np.linalg.norm(((low + high) / 2 - candidate.position)[:2]))


def footprint_fill(candidate: GraspCandidate, points: np.ndarray) -> float:
    """How much of the object's footprint is left from the TCP height up, 0 to 1.

    It is small on a bottle's cap or neck, where the fingers slip off, although
    the hand could not tell from the bottle's overall width. Everything above the
    TCP counts, not one slice: below the top face, one view sees only a thin
    strip of a box.
    """
    closing = candidate.rotation[:, 1] * [1.0, 1.0, 0.0]
    closing /= max(np.linalg.norm(closing), 1e-9)
    across = np.array([-closing[1], closing[0], 0.0])

    held = points[points[:, 2] >= candidate.position[2] - HELD_PART_MARGIN]
    if len(held) == 0:
        return 0.0
    fill = 1.0
    for axis in (closing, across):
        fill *= _span(held @ axis) / max(_span(points @ axis), 1e-9)
    return float(min(fill, 1.0))


def depth_below_top(candidate: GraspCandidate, points: np.ndarray) -> float:
    """How far the TCP sits below the object's top, up to USEFUL_DEPTH.

    A shallow grasp pinches the rim of a can or the lip of a tin and slips off.
    """
    _, top = robust_bounds(points[:, 2])
    return float(np.clip(top - candidate.position[2], 0.0, USEFUL_DEPTH))


def _span(values: np.ndarray) -> float:
    low, high = robust_bounds(values)
    return high - low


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
