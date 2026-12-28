"""Correct a camera's believed pose against geometry the cell already knows.

Each camera's extrinsic calibration is off by a few millimeters and a fraction of
a degree. Registering cameras to each other leaves the error they share against
the robot, which is what makes the fingers miss. A real cell knows two things
without ground truth: its table top is flat at a known height, and its robot has
a known shape (the URDF) at the joint angles the encoders report. Which pixels
show the robot is the robot filter's call (D2), right or wrong. Rigid ICP
moves the camera so that what it sees of both lies on what is known. The table
fixes height, roll and pitch; the robot fixes the rest.

Plain ICP trusts the robot model completely. The camera sees only the links by
the base, which are close to surfaces of revolution about the first joint, so
yaw barely changes how well they fit, and the table says nothing about it. A
model that is off by a millimeter or two then turns the camera by a degree,
which is a centimeter at the objects. With a `CalibrationPrior` the fit is a
maximum a posteriori one instead: it also weighs how large calibration error is,
and takes a yaw the cell cannot measure from there.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robust_manipulation.config import CameraConfig, WorkspaceConfig
from robust_manipulation.data import SensorFrame
from robust_manipulation.grasping.cloud import voxel_downsample
from robust_manipulation.grasping.segmentation import TABLE_CLEARANCE
from robust_manipulation.grasping.table_plane import fit_table_plane
from robust_manipulation.mapping.rigid import moved, normals_toward, point_to_plane_step
from robust_manipulation.planning.robot_model import geom_surface
from robust_manipulation.sim import hulls
from robust_manipulation.sim.camera import back_project
from robust_manipulation.sim.imperfections import HullError, Imperfections
from robust_manipulation.sim.scene import FINGER_JOINT_NAMES, Scene, robot_hull_geoms

TABLE_BODY_ID = 0  # the table is a geom of the world body

# Thinning averages depth noise over frames. A plane needs far fewer points.
_ROBOT_VOXEL = 0.005
_TABLE_VOXEL = 0.01
_SURFACE_SAMPLES_PER_M2 = 100_000  # about 3 mm between samples
_SAMPLING_SEED = 0  # the same model every time, so trials repeat
# The first value covers the largest expected calibration offset at the far end
# of the table; the later ones tighten the match as the cloud closes in.
_MATCH_DISTANCES = (0.05, 0.03, 0.02, 0.01, 0.006)
_ITERATIONS_PER_DISTANCE = 10
# Matched points must face the same way, which keeps the table's side faces off its top.
_MIN_NORMAL_COSINE = 0.8
# Fewer matches than this and a part (table or robot) does not take part.
_MIN_MATCHES = 100


@dataclass(frozen=True)
class Surface:
    """Sample points on a surface, with its outward normals, in the world frame."""

    points: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3)


@dataclass(frozen=True)
class CorrectionLimits:
    """The largest correction the fit may make.

    A larger one than calibration error explains means the match went wrong, and
    the camera's pose is then left as it was.
    """

    max_shift: float  # meters, of the cloud's centroid
    max_turn_degrees: float


DEFAULT_LIMITS = CorrectionLimits(max_shift=0.05, max_turn_degrees=3.0)
# For a cell that drifts further than the stack believes, where the default drops
# corrections that are right (CameraConfig.self_calibration_wide_limits). A 6 degree
# turn about the camera moves points 1 m from it by 10 cm, so the shift limit has
# to be above that.
WIDE_LIMITS = CorrectionLimits(max_shift=0.15, max_turn_degrees=6.0)


@dataclass(frozen=True)
class CalibrationPrior:
    """What the fit assumes before it looks at anything.

    The first two are the calibration error to expect, per axis, with the
    camera turning about its own center. `surface_sigma` is how far the table
    and the robot model may be from the real ones.
    """

    position_sigma: float  # meters
    rotation_sigma_degrees: float
    surface_sigma: float  # meters

    @classmethod
    def from_config(cls, camera: CameraConfig) -> CalibrationPrior:
        return cls(
            camera.extrinsic_position_sigma,
            camera.extrinsic_rotation_sigma_degrees,
            camera.self_calibration_surface_sigma,
        )


def calibrate_frames(
    frames: list[SensorFrame], scene: Scene, workspace: WorkspaceConfig
) -> list[SensorFrame]:
    """`frames`, one camera's, with its believed pose corrected against the table and robot."""
    finger_qpos = np.array([scene.data.joint(name).qpos[0] for name in FINGER_JOINT_NAMES])
    robot = robot_surface(
        scene.model, scene.robot_body_ids, frames[0].arm_qpos, finger_qpos, scene.imperfections
    )
    camera = scene.config.camera
    prior = CalibrationPrior.from_config(camera) if camera.self_calibration_prior else None
    rotation, translation = solve_correction(
        table_points(frames, workspace, camera.table_from_geometry),
        robot_points(frames),
        robot,
        frames[0].camera_position,
        prior,
        WIDE_LIMITS if camera.self_calibration_wide_limits else DEFAULT_LIMITS,
    )
    return [moved(frame, rotation, translation) for frame in frames]


def table_points(
    frames: list[SensorFrame], workspace: WorkspaceConfig, from_geometry: bool = False
) -> np.ndarray:
    """The points seen on the table, by the believed pose.

    With `from_geometry` they are found in the cloud, as a real cell must.
    Otherwise the simulator's labels stand in for perception.
    """
    if from_geometry:
        points = np.vstack([f.points for f in frames])
        return points[table_mask_from_geometry(points, workspace)]
    points = np.vstack([f.points[f.point_body_ids == TABLE_BODY_ID] for f in frames])
    return points[over_table_footprint(points, workspace)]


def table_mask_from_geometry(points: np.ndarray, workspace: WorkspaceConfig) -> np.ndarray:
    """Mask (N,) of the points on the table's plane, fitted near the believed height.

    `points` are what the robot filter left. The calibration error that is about
    to be corrected shifts and tilts the table they show, so the plane is searched
    for rather than assumed (`fit_table_plane`, whose search band and tilt limit
    cover that error). Only points over the table's footprint take part, which
    keeps the floor and the surroundings out of the fit.

    The bottom few millimeters of each object are inliers too. They are few next
    to the table, and most face sideways, which the match rejects. A flat surface
    near table height that showed more points than the table would be taken for
    it. With no plane in view the believed level one is used.
    """
    over_table = over_table_footprint(points, workspace)
    table = fit_table_plane(points[over_table], workspace.table_top, TABLE_CLEARANCE)
    return over_table & (np.abs(table.height_above(points)) <= TABLE_CLEARANCE)


def over_table_footprint(points: np.ndarray, workspace: WorkspaceConfig) -> np.ndarray:
    """Mask (N,) of the points within the table's footprint, at any height."""
    center = np.array(workspace.table_center[:2])
    half_size = np.array(workspace.table_half_size[:2])
    return np.all(np.abs(points[:, :2] - center) <= half_size, axis=1)


def robot_points(frames: list[SensorFrame]) -> np.ndarray:
    """The points the robot filter took for the robot's, which `points` leave out (D2).

    A filter from the joint state also takes whatever else lies within its margin,
    and may miss parts of the robot.
    """
    return np.vstack(
        [
            back_project(f.depth, f.intrinsics, f.camera_position, f.camera_rotation, f.robot_mask)
            for f in frames
        ]
    )


def robot_surface(
    model: mujoco.MjModel,
    robot_body_ids: Iterable[int],
    arm_qpos: np.ndarray,
    finger_qpos: np.ndarray,
    imperfections: Imperfections = Imperfections(),
) -> Surface:
    """The robot's outer surface at the joint state, from the model and forward kinematics.

    The camera sees the convex hulls of the collision geoms (D4), so these are
    what gets sampled. Samples buried inside a neighboring hull are dropped.
    Only joint values go in: no object or camera pose is read.

    For evaluation, `imperfections` can make this model differ from the robot
    that is rendered.
    """
    hull_meshes = posed_robot_hulls(model, robot_body_ids, arm_qpos, finger_qpos, imperfections)

    rng = np.random.default_rng(_SAMPLING_SEED)
    points, normals = [], []
    for index, mesh in enumerate(hull_meshes):
        count = max(int(mesh.area * _SURFACE_SAMPLES_PER_M2), 1)
        samples, faces = trimesh.sample.sample_surface(mesh, count, seed=rng)
        exposed = ~within_hulls(samples, hull_meshes[:index] + hull_meshes[index + 1 :])
        points.append(samples[exposed])
        normals.append(mesh.face_normals[faces[exposed]])
    return Surface(np.vstack(points), np.vstack(normals))


def posed_robot_hulls(
    model: mujoco.MjModel,
    robot_body_ids: Iterable[int],
    arm_qpos: np.ndarray,
    finger_qpos: np.ndarray,
    imperfections: Imperfections = Imperfections(),
) -> list[trimesh.Trimesh]:
    """The hull of every robot collision geom, placed by forward kinematics."""
    data = mujoco.MjData(model)
    # The arm's joints come first in the model, then the two fingers.
    robot_qpos = np.concatenate([arm_qpos, finger_qpos])
    data.qpos[: len(robot_qpos)] = robot_qpos
    mujoco.mj_kinematics(model, data)

    geom_ids = robot_hull_geoms(model, frozenset(robot_body_ids))
    return [_world_hull(model, data, g, imperfections.hull_error(g)) for g in geom_ids]


def _world_hull(
    model: mujoco.MjModel, data: mujoco.MjData, geom_id: int, error: HullError | None
) -> trimesh.Trimesh:
    vertices, _ = geom_surface(model, geom_id)
    if error is not None:
        vertices = error.apply(vertices)
    world = data.geom_xpos[geom_id] + vertices @ data.geom_xmat[geom_id].reshape(3, 3).T
    return trimesh.Trimesh(world).convex_hull


def within_hulls(
    points: np.ndarray, meshes: list[trimesh.Trimesh], margin: float = 0.0
) -> np.ndarray:
    """Mask of the points inside any of the hulls, each face moved out by `margin` meters."""
    within = np.zeros(len(points), dtype=bool)
    for mesh in meshes:
        # Only points in the hull's bounding box can be inside, which skips most pairs.
        low, high = mesh.bounds
        near = np.flatnonzero(np.all((points >= low - margin) & (points <= high + margin), axis=1))
        if len(near):
            planes = hulls.halfspaces(mesh.vertices)
            planes[:, 3] -= margin
            within[near] |= hulls.points_inside(points[near], planes)
    return within


def solve_correction(
    table: np.ndarray,
    robot: np.ndarray,
    surface: Surface,
    viewpoint: np.ndarray,
    prior: CalibrationPrior | None = None,
    limits: CorrectionLimits = DEFAULT_LIMITS,
) -> tuple[np.ndarray, np.ndarray]:
    """The rigid motion (rotation, translation) that lays what was seen onto what is known.

    `table` and `robot` are world points by the believed pose, seen from
    `viewpoint`. Point-to-plane ICP against the plane z = 0 and `surface`, taking
    both at their word unless there is a `prior`.
    Returns the identity when too little of either is in view or the answer is
    beyond `limits`.
    """
    identity = np.eye(3), np.zeros(3)
    table = voxel_downsample(table, _TABLE_VOXEL)
    robot = voxel_downsample(robot, _ROBOT_VOXEL)
    if max(len(table), len(robot)) < _MIN_MATCHES:
        return identity

    cloud = np.vstack([table, robot])
    is_table = np.arange(len(cloud)) < len(table)
    cloud_normals = np.vstack([_cloud_normals(table, viewpoint), _cloud_normals(robot, viewpoint)])
    # Only surface that faces the camera can have been seen.
    facing = np.sum(surface.normals * (viewpoint - surface.points), axis=1) > 0
    model_points, model_normals = surface.points[facing], surface.normals[facing]
    tree = cKDTree(model_points)
    center = cloud.mean(axis=0)

    rotation, translation = identity
    for max_distance in _MATCH_DISTANCES:
        for _ in range(_ITERATIONS_PER_DISTANCE):
            placed = cloud @ rotation.T + translation
            turned_normals = cloud_normals @ rotation.T

            matches = placed * [1.0, 1.0, 0.0]  # each table point's foot on the plane z = 0
            normals = np.tile([0.0, 0.0, 1.0], (len(cloud), 1))
            distance = np.abs(placed[:, 2])
            robot_distance, nearest = tree.query(placed[~is_table])
            matches[~is_table] = model_points[nearest]
            normals[~is_table] = model_normals[nearest]
            distance[~is_table] = robot_distance

            alike = np.sum(turned_normals * normals, axis=1) >= _MIN_NORMAL_COSINE
            matched = (distance <= max_distance) & alike
            for part in (is_table, ~is_table):
                if np.count_nonzero(matched & part) < _MIN_MATCHES:
                    matched &= ~part
            if not matched.any():
                return identity

            if prior is None:
                step_rotation, step_translation = point_to_plane_step(
                    placed[matched], matches[matched], normals[matched]
                )
            else:
                step_rotation, step_translation = _step_with_prior(
                    placed,
                    matches,
                    normals,
                    parts=(matched & is_table, matched & ~is_table),
                    viewpoint=viewpoint,
                    so_far=(rotation, translation),
                    prior=prior,
                )
            rotation = step_rotation @ rotation
            translation = step_rotation @ translation + step_translation

    shift = np.linalg.norm(center @ rotation.T + translation - center)
    turn = np.degrees(Rotation.from_matrix(rotation).magnitude())
    if shift > limits.max_shift or turn > limits.max_turn_degrees:
        return identity
    return rotation, translation


def _step_with_prior(
    points: np.ndarray,
    matches: np.ndarray,
    normals: np.ndarray,
    parts: tuple[np.ndarray, ...],
    viewpoint: np.ndarray,
    so_far: tuple[np.ndarray, np.ndarray],
    prior: CalibrationPrior,
) -> tuple[np.ndarray, np.ndarray]:
    """One Gauss-Newton step of the maximum a posteriori fit, as (rotation, translation).

    The unknowns are a turn about the camera center and a shift of it, which is
    how calibration error is made up. The prior pulls the correction `so_far`
    back toward zero.

    Each of `parts` (masks: table, robot) counts as one measurement of accuracy
    `surface_sigma`, its mean over the points. A wrong model puts the same error
    into thousands of neighboring points, so they are not thousands of
    independent measurements.
    """
    turn_sigma = np.radians(prior.rotation_sigma_degrees)
    sigmas = np.array([turn_sigma] * 3 + [prior.position_sigma] * 3)
    precision = np.diag(np.maximum(sigmas, 1e-9) ** -2)  # zero means no correction
    rotation_so_far, translation_so_far = so_far
    camera = rotation_so_far @ viewpoint + translation_so_far  # its center, corrected
    turned = Rotation.from_matrix(rotation_so_far).as_rotvec()
    correction = np.concatenate([turned, camera - viewpoint])

    information = precision.copy()
    pull = -precision @ correction
    surface_sigma = max(prior.surface_sigma, 1e-9)  # zero means exact surfaces: the prior has no say
    for part in parts:
        if not part.any():
            continue
        jacobian = np.hstack([np.cross(points[part] - camera, normals[part]), normals[part]])
        residual = np.sum((matches[part] - points[part]) * normals[part], axis=1)
        weight = 1.0 / (len(residual) * surface_sigma**2)
        information += weight * jacobian.T @ jacobian
        pull += weight * jacobian.T @ residual

    step = np.linalg.solve(information, pull)
    rotation = Rotation.from_rotvec(step[:3]).as_matrix()
    return rotation, step[3:] + camera - rotation @ camera


def _cloud_normals(points: np.ndarray, viewpoint: np.ndarray) -> np.ndarray:
    if len(points) < _MIN_MATCHES:
        return np.zeros((len(points), 3))  # matches nothing
    return normals_toward(points, viewpoint)
