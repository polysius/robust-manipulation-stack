"""Data passed between the modules.

Each subpackage owns its own logic. These types are the contract between them:
sim produces a SensorFrame, mapping turns frames into a VoxelGrid and then a
CollisionGrid, grasping turns a frame into GraspCandidates, and planning plans
joint-space paths through a CollisionGrid.

Conventions used everywhere:
- World frame: robot base at the origin, z up, table top at z = 0, the table in +x.
- Joint vectors are the Panda's 7 arm joints in radians, shape (7,).
- Arrays of points are (N, 3) float64 in the world frame, in meters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np


class VoxelState(IntEnum):
    """The three states D1 gives every voxel."""

    FREE = 0
    OCCUPIED = 1
    UNKNOWN = 2


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics of the depth camera, in pixels."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class SensorFrame:
    """One depth image after the robot filter (D2), ready for the map.

    `points` holds only pixels with a valid depth return that the robot filter
    did not take for the robot's. Filtering from the joint state can leave robot
    points in and take others out. `robot_mask` marks the pixels it took for the
    robot's, so that later steps see the robot as the filter did. `point_body_ids` comes from the simulator's
    segmentation image and stands in for perfect perception; code that should
    work on a real robot must not depend on it (use it for ground truth and for
    the sim-only segmenter).
    """

    depth: np.ndarray  # (H, W) float32 meters, 0 where the pixel has no return
    body_ids: np.ndarray  # (H, W) int32 MuJoCo body id per pixel, -1 for background
    intrinsics: CameraIntrinsics
    camera_position: np.ndarray  # (3,) sensor origin in the world frame
    camera_rotation: np.ndarray  # (3, 3) world-from-camera, camera looks along its -z (OpenGL)
    # (H, W) bool: pixels with a return that the robot filter took for the robot.
    # With the segmentation filter, the robot's own pixels; with the joint-state filter,
    # every pixel within its margin of the posed robot, whatever it shows.
    # Self-calibration fits the robot model to them.
    robot_mask: np.ndarray
    points: np.ndarray  # (N, 3) world-frame points, robot removed
    point_body_ids: np.ndarray  # (N,) int32 body id of each point
    arm_qpos: np.ndarray  # (7,) arm joint state when the image was taken
    # Endpoints of rays that clear space but mark no hit. The robot filter drops
    # the points on the robot and on a held object, yet the space in front of
    # them was still seen. Pixels with no return go here too, placed at the
    # camera's max range, which is right in simulation; a real camera decides
    # for itself whether a missing return means empty space.
    free_ray_endpoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


@dataclass
class VoxelGrid:
    """A dense view of the occupancy map over the workspace box.

    Index (i, j, k) covers the cube whose minimum corner is
    origin + resolution * (i, j, k).
    """

    origin: np.ndarray  # (3,) world position of the minimum corner of voxel (0, 0, 0)
    resolution: float  # voxel edge length in meters
    states: np.ndarray  # (nx, ny, nz) uint8 VoxelState values
    probabilities: np.ndarray  # (nx, ny, nz) float32 occupancy probability, NaN where unknown

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.states.shape)

    def indices_of(self, points: np.ndarray) -> np.ndarray:
        """Voxel indices (N, 3) int64 of world points. May fall outside the grid."""
        return np.floor((np.asarray(points) - self.origin) / self.resolution).astype(np.int64)

    def centers_of(self, indices: np.ndarray) -> np.ndarray:
        """World positions (N, 3) of the centers of the given voxel indices."""
        return self.origin + (np.asarray(indices) + 0.5) * self.resolution

    def contains(self, indices: np.ndarray) -> np.ndarray:
        """Boolean mask (N,) of indices that lie inside the grid."""
        indices = np.asarray(indices)
        upper = np.array(self.shape)
        return np.all((indices >= 0) & (indices < upper), axis=-1)


@dataclass(frozen=True)
class TableFloor:
    """The table's surface as a bound on how low the fingers may go.

    It is held twice, as the level surface the stack believes in and as the plane
    fitted to the cloud. A height counts from whichever is higher at that spot, so
    neither a wrong belief nor a low fit alone lets a finger down further.
    """

    believed_top: float
    normal: np.ndarray  # (3,) upward unit normal of the fitted plane
    offset: float  # the fitted plane is the points p with normal . p = offset
    clearance: float  # meters the fingers keep above it

    def height_above(self, points: np.ndarray) -> np.ndarray:
        """(N,) height of each point (N, 3) above the higher of the two surfaces."""
        return np.minimum(points[:, 2] - self.believed_top, points @ self.normal - self.offset)


@dataclass
class CollisionGrid:
    """What the planner collides against, after D1's threshold and D2's rules.

    Two distance fields are kept because D2's grasp exception applies to the
    finger links only: `distance` is for every link, `finger_distance` for the
    finger links, where the target's occlusion shadow is allowed.
    Distances are in meters from a point to the nearest blocked voxel; inside a
    blocked voxel they are 0. Points outside the workspace box count as blocked.
    """

    origin: np.ndarray  # (3,)
    resolution: float
    blocked: np.ndarray  # (nx, ny, nz) bool, blocked for every link
    distance: np.ndarray  # (nx, ny, nz) float32 meters to the nearest blocked voxel
    finger_blocked: np.ndarray  # (nx, ny, nz) bool, blocked for the finger links
    finger_distance: np.ndarray  # (nx, ny, nz) float32
    revision: int = 0  # bumped on every map update, for lazy edge caches
    # Set when the table's voxels are left out of the finger field. The fingers'
    # true shape must then stay above this floor, which takes their place.
    finger_floor: TableFloor | None = None

    def distance_at(self, points: np.ndarray, fingers: bool = False) -> np.ndarray:
        """Distance (N,) from each point to the nearest blocked voxel.

        Uses the value of the voxel that contains the point, which errs by at
        most one voxel; link padding (D1) covers that error.
        """
        field_ = self.finger_distance if fingers else self.distance
        indices = np.floor((np.asarray(points) - self.origin) / self.resolution).astype(np.int64)
        inside = np.all((indices >= 0) & (indices < np.array(field_.shape)), axis=-1)
        result = np.zeros(len(indices), dtype=np.float32)
        i, j, k = indices[inside].T
        result[inside] = field_[i, j, k]
        return result


@dataclass
class GraspCandidate:
    """A parallel-jaw grasp, expressed as the pose of the tool center point (TCP).

    The TCP sits midway between the fingertips. Its rotation's columns are the
    TCP axes in the world frame: column 1 (y) is the direction the fingers close
    along, column 2 (z) is the approach direction, pointing from the hand into
    the object.
    """

    position: np.ndarray  # (3,) TCP position at the grasp
    rotation: np.ndarray  # (3, 3) world-from-TCP
    width: float  # object width between the fingers, meters
    pregrasp_distance: float = 0.10  # back-off along -approach for the pre-grasp pose
    score: float = 0.0  # higher is better

    @property
    def approach(self) -> np.ndarray:
        return self.rotation[:, 2]

    @property
    def pregrasp_position(self) -> np.ndarray:
        return self.position - self.pregrasp_distance * self.approach


@dataclass
class PlanResult:
    """The outcome of one planning query."""

    path: np.ndarray | None  # (K, 7) joint waypoints from start to goal, None if no path
    stats: dict = field(default_factory=dict)  # timings, nodes, collision checks, ...

    @property
    def solved(self) -> bool:
        return self.path is not None


class RobotModel(Protocol):
    """Kinematics and collision geometry of the arm, as the planner needs them."""

    joint_limits: np.ndarray  # (7, 2) lower and upper limit per joint
    finger_sphere_mask: np.ndarray  # (S,) True for spheres on the finger links
    fixed_sphere_mask: np.ndarray  # (S,) True for spheres on the base link, which never moves
    # Meters from the TCP back along the approach to the nearest sphere of the hand
    # itself (the fingers excluded): how deep a grasp can reach before the palm hits.
    palm_clearance: float

    def self_collides(self, q: np.ndarray) -> bool:
        """Whether links that are not neighbors in the chain touch at q."""
        ...

    def collision_spheres(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centers (S, 3) and radii (S,) of the spheres covering the arm at q."""
        ...

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (3,) and world-from-TCP rotation (3, 3) at q."""
        ...

    def solve_ik(
        self, position: np.ndarray, rotation: np.ndarray, q_seed: np.ndarray
    ) -> np.ndarray | None:
        """A joint vector reaching the TCP pose within tolerance, or None."""
        ...


class ConfigurationChecker(Protocol):
    """Collision checks in joint space, as the PRM consumes them.

    One checker answers for one collision setup: the map revision, which D2
    phase applies (the grasp exception during approach, an attached object
    during transfer) and which grasp. `cache_key` names that setup, so a lazy
    edge cache keyed by it never reuses an answer from another setup.
    """

    cache_key: tuple  # changes whenever the answers may change
    num_checks: int  # configurations checked so far; planning budgets count these

    def is_valid(self, q: np.ndarray) -> bool:
        ...

    def is_edge_valid(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        ...
