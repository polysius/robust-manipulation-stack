"""The Panda as the planner sees it: kinematics, IK and a sphere cover of its links.

The TCP is a site on the hand, 0.1034 m along the hand's z axis, with the hand's
orientation. Its y axis is the finger closing direction (both finger joints slide
along it) and its z axis is the approach direction, as GraspCandidate expects.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.transform import Rotation

from robust_manipulation import assets

NUM_ARM_JOINTS = 7
FINGER_OPEN = 0.04  # meters per finger; the hand is held open for planning
TCP_OFFSET = (0.0, 0.0, 0.1034)  # from the hand body frame
COLLISION_GEOM_GROUP = 3  # Menagerie's `collision` default class

FINGER_BODIES = ("left_finger", "right_finger")

# Spheres per body. The fingers get many small ones, because grasps bring them
# within a couple of centimeters of the table and the target. The hand's count
# includes its palm spheres (see fit_hand_spheres).
SPHERES_PER_BODY = {
    "link0": 5,
    "link1": 6,
    "link2": 6,
    "link3": 6,
    "link4": 6,
    "link5": 10,
    "link6": 6,
    "link7": 5,
    "hand": 15,
    "left_finger": 8,
    "right_finger": 8,
}

# Position of each body along the kinematic chain, to find neighbors for self-collision.
CHAIN_INDEX = {f"link{i}": i for i in range(8)} | {"hand": 8, "left_finger": 9, "right_finger": 9}
# link7, the hand and the fingers never move against each other in a way that could collide.
FIRST_WRIST_INDEX = CHAIN_INDEX["link7"]

# Body pairs whose spheres overlap although MuJoCo's mesh collision never reports the
# links touching, over uniformly random configurations within the joint limits.
NEVER_COLLIDING_BODIES = frozenset(
    frozenset(pair)
    for pair in [("link2", "link4"), ("link3", "link5"), ("link5", "link7"), ("link6", "hand")]
)

# Large mesh triangles are split before clustering, so no single one inflates a sphere.
MAX_TRIANGLE_EDGE = 0.03
MAX_FINGER_TRIANGLE_EDGE = 0.008
MAX_HAND_TRIANGLE_EDGE = 0.008
SPHERE_FIT_STARTS = 3
SPHERE_REFINEMENTS = 8
ENCLOSING_BALL_STEPS = 30

# The palm is the hand's flat face towards the TCP, long in y and narrow in x. Grasps
# can only reach as deep as the spheres in front of it allow, so it is covered by
# two rows of equal spheres set back to bulge only slightly past it.
PALM_SPHERE_RADIUS = 0.038
PALM_SPHERE_BULGE = 0.006  # how far the spheres reach past the palm
PALM_ROW_OFFSET = 0.008  # x of each row, either side of the hand's midplane
PALM_SPHERES_PER_ROW = 6
PALM_END_INSET = 0.024  # y from each end of the hand to the outermost sphere centers

IK_POSITION_TOLERANCE = 0.002  # meters
IK_ROTATION_TOLERANCE = np.radians(1.0)
IK_DAMPING = 0.05
IK_MAX_STEP = 0.3  # radians per iteration, keeps the linearization honest
IK_ITERATIONS = 100
IK_RESTARTS = 20
IK_SEED = 0

# A box's corners (bit k of the index picks the sign along axis k) and its 12 triangles.
BOX_CORNERS = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)]) * 2.0 - 1.0
BOX_FACES = np.array(
    [
        [0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5],
    ]
)  # fmt: skip


def collision_triangles(model: mujoco.MjModel, body_id: int) -> np.ndarray:
    """Surface triangles (T, 3, 3) of a body's collision geoms, in the body frame."""
    triangles = []
    for geom_id in np.flatnonzero(model.geom_bodyid == body_id):
        if model.geom_group[geom_id] != COLLISION_GEOM_GROUP:
            continue
        vertices, faces = geom_surface(model, geom_id)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
        vertices = model.geom_pos[geom_id] + vertices @ rotation.reshape(3, 3).T
        triangles.append(vertices[faces])
    return np.concatenate(triangles)


def geom_surface(model: mujoco.MjModel, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangle indices of a mesh or box geom, in the geom frame."""
    geom_type = model.geom_type[geom_id]
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        return BOX_CORNERS * model.geom_size[geom_id], BOX_FACES
    if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        vertex_start = model.mesh_vertadr[mesh_id]
        face_start = model.mesh_faceadr[mesh_id]
        vertices = model.mesh_vert[vertex_start : vertex_start + model.mesh_vertnum[mesh_id]]
        faces = model.mesh_face[face_start : face_start + model.mesh_facenum[mesh_id]]
        return vertices.astype(float), faces
    raise ValueError(f"unsupported collision geom type {geom_type}")


def subdivide_triangles(triangles: np.ndarray, max_edge: float) -> np.ndarray:
    """Split triangles at the midpoint of their longest edge until all edges are short."""
    finished = []
    while len(triangles):
        edges = np.roll(triangles, -1, axis=1) - triangles
        lengths = np.linalg.norm(edges, axis=2)
        is_long = lengths.max(axis=1) > max_edge
        finished.append(triangles[~is_long])
        triangles, lengths = triangles[is_long], lengths[is_long]

        # Rotate each triangle so its longest edge runs from corner a to corner b.
        first = lengths.argmax(axis=1)
        order = (first[:, None] + np.arange(3)) % 3
        a, b, c = np.moveaxis(np.take_along_axis(triangles, order[:, :, None], axis=1), 1, 0)
        middle = (a + b) / 2
        triangles = np.concatenate(
            [np.stack([a, middle, c], axis=1), np.stack([middle, b, c], axis=1)]
        )
    return np.concatenate(finished)


def fit_spheres(triangles: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Cover a triangle surface with at most `count` spheres, keeping the largest one small.

    Every triangle belongs to one sphere that encloses all three of its corners. A
    sphere is convex, so it then encloses the whole triangle and the surface has
    no gaps. Plain k-means leaves radii about 20% larger, which the planner would
    feel as lost clearance, so its centers are only the starting point. The best
    of a few starts wins.
    """
    covers = [_fit_from_kmeans(triangles, count, seed) for seed in range(SPHERE_FIT_STARTS)]
    return min(covers, key=lambda cover: cover[1].max())


def fit_hand_spheres(triangles: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Cover the hand with `count` spheres that stay close behind its palm.

    fit_spheres only keeps spheres small, and they bulge a few centimeters past a
    flat face. Here the palm spheres are placed first, and whatever they leave
    uncovered, at the back of the hand, is fitted as usual.
    """
    palm_centers = _palm_sphere_centers(triangles)
    corner_distances = np.linalg.norm(triangles[:, None] - palm_centers[None, :, None], axis=3)
    covered = (corner_distances.max(axis=2) <= PALM_SPHERE_RADIUS).any(axis=1)
    back_centers, back_radii = fit_spheres(triangles[~covered], count - len(palm_centers))

    palm_radii = np.full(len(palm_centers), PALM_SPHERE_RADIUS)
    return np.concatenate([palm_centers, back_centers]), np.concatenate([palm_radii, back_radii])


def _palm_sphere_centers(triangles: np.ndarray) -> np.ndarray:
    """Two rows of sphere centers along y, behind the face with the largest z."""
    lowest = triangles.min(axis=(0, 1))
    highest = triangles.max(axis=(0, 1))
    y = np.linspace(lowest[1] + PALM_END_INSET, highest[1] - PALM_END_INSET, PALM_SPHERES_PER_ROW)
    z = highest[2] + PALM_SPHERE_BULGE - PALM_SPHERE_RADIUS
    return np.array([(x, y_k, z) for x in (-PALM_ROW_OFFSET, PALM_ROW_OFFSET) for y_k in y])


def _fit_from_kmeans(
    triangles: np.ndarray, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate between assigning triangles to spheres and re-centering the spheres."""
    centers, _ = kmeans2(triangles.mean(axis=1), count, minit="++", iter=50, seed=seed)
    for _ in range(SPHERE_REFINEMENTS):
        labels = _nearest_enclosing_center(triangles, centers)
        for label in np.unique(labels):
            centers[label] = _enclosing_center(triangles[labels == label].reshape(-1, 3))

    labels = _nearest_enclosing_center(triangles, centers)
    used = np.unique(labels)
    radii = [
        np.linalg.norm(triangles[labels == label] - centers[label], axis=2).max() for label in used
    ]
    return centers[used], np.array(radii)


def _nearest_enclosing_center(triangles: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """For each triangle, the center that needs the smallest radius to enclose it."""
    corner_distances = np.linalg.norm(triangles[:, None] - centers[None, :, None], axis=3)
    return corner_distances.max(axis=2).argmin(axis=1)


def _enclosing_center(points: np.ndarray) -> np.ndarray:
    """Approximate center of the smallest ball around the points (Badoiu and Clarkson)."""
    center = points.mean(axis=0)
    for step in range(1, ENCLOSING_BALL_STEPS):
        offsets = points - center
        farthest = points[np.einsum("ij,ij->i", offsets, offsets).argmax()]
        center += (farthest - center) / (step + 1)
    return center


@dataclass
class _Spheres:
    """The sphere cover of the whole robot, each sphere fixed to one body."""

    body_ids: np.ndarray  # (S,)
    body_names: np.ndarray  # (S,)
    local_centers: np.ndarray  # (S, 3) in the body frame
    radii: np.ndarray  # (S,)


def _load_model(xml_path: Path) -> mujoco.MjModel:
    """The Menagerie Panda with a `tcp` site added to the hand."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.body("hand").add_site(name="tcp", pos=TCP_OFFSET)
    return spec.compile()


@lru_cache
def _fit_robot_spheres(xml_path: Path) -> _Spheres:
    """Fit the sphere cover once per process; it takes a couple of seconds."""
    model = _load_model(xml_path)
    body_ids, body_names, centers, radii = [], [], [], []
    for name, count in SPHERES_PER_BODY.items():
        body_id = model.body(name).id
        triangles = collision_triangles(model, body_id)
        if name == "hand":
            triangles = subdivide_triangles(triangles, MAX_HAND_TRIANGLE_EDGE)
            body_centers, body_radii = fit_hand_spheres(triangles, count)
        else:
            max_edge = MAX_FINGER_TRIANGLE_EDGE if name in FINGER_BODIES else MAX_TRIANGLE_EDGE
            body_centers, body_radii = fit_spheres(subdivide_triangles(triangles, max_edge), count)
        body_ids += [body_id] * len(body_radii)
        body_names += [name] * len(body_radii)
        centers.append(body_centers)
        radii.append(body_radii)
    return _Spheres(
        np.array(body_ids),
        np.array(body_names),
        np.concatenate(centers),
        np.concatenate(radii),
    )


class PandaModel:
    """Implements the RobotModel protocol for the Menagerie Panda."""

    def __init__(self, xml_path: Path | None = None) -> None:
        path = Path(xml_path or assets.panda_xml())
        self._model = _load_model(path)
        self._data = mujoco.MjData(self._model)
        self._data.qpos[NUM_ARM_JOINTS:] = FINGER_OPEN
        self._tcp_site = self._model.site("tcp").id
        self.joint_limits = self._model.jnt_range[:NUM_ARM_JOINTS].copy()

        self._spheres = _fit_robot_spheres(path)
        self.finger_sphere_mask = np.isin(self._spheres.body_names, FINGER_BODIES)
        # The base is bolted down, so no configuration can move it out of a collision.
        self.fixed_sphere_mask = self._spheres.body_names == "link0"
        # The TCP sits on the hand's z axis, so the approach is the hand frame's +z.
        hand = self._spheres.body_names == "hand"
        hand_front = self._spheres.local_centers[hand, 2] + self._spheres.radii[hand]
        self.palm_clearance = float(TCP_OFFSET[2] - hand_front.max())
        self._self_pairs = self._self_collision_pairs()
        self._finger_vertices = {
            self._model.body(name).id: np.unique(
                collision_triangles(self._model, self._model.body(name).id).reshape(-1, 3), axis=0
            )
            for name in FINGER_BODIES
        }

    def collision_spheres(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centers (S, 3) and radii (S,) of the spheres covering the arm at q."""
        self._forward(q)
        body_ids = self._spheres.body_ids
        rotations = self._data.xmat[body_ids].reshape(-1, 3, 3)
        offsets = np.einsum("sij,sj->si", rotations, self._spheres.local_centers)
        return self._data.xpos[body_ids] + offsets, self._spheres.radii.copy()

    def finger_vertices(self, q: np.ndarray) -> np.ndarray:
        """Corners (V, 3) of the open fingers' collision shapes at q.

        The shapes are flat-faced, so the lowest point over a plane is one of these:
        unlike the spheres, they reach no further than the fingers do.
        """
        self._forward(q)
        return np.concatenate(
            [
                self._data.xpos[body] + vertices @ self._data.xmat[body].reshape(3, 3).T
                for body, vertices in self._finger_vertices.items()
            ]
        )

    def self_collides(self, q: np.ndarray) -> bool:
        """Whether spheres of two links that are not neighbors overlap."""
        centers, radii = self.collision_spheres(q)
        return self.spheres_self_collide(centers, radii)

    def spheres_self_collide(self, centers: np.ndarray, radii: np.ndarray) -> bool:
        """self_collides for spheres already placed, to spare a second kinematics pass."""
        first, second = self._self_pairs
        offsets = centers[first] - centers[second]
        squared_distances = np.einsum("pi,pi->p", offsets, offsets)
        return bool(np.any(squared_distances < (radii[first] + radii[second]) ** 2))

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (3,) and world-from-TCP rotation (3, 3) at q."""
        self._forward(q)
        position = self._data.site_xpos[self._tcp_site].copy()
        rotation = self._data.site_xmat[self._tcp_site].reshape(3, 3).copy()
        return position, rotation

    def solve_ik(
        self, position: np.ndarray, rotation: np.ndarray, q_seed: np.ndarray
    ) -> np.ndarray | None:
        """A joint vector reaching the TCP pose within tolerance, or None.

        Tries the seed first, then random configurations. The random restarts are
        the same on every call, so a query is reproducible. Collisions are not checked.
        """
        lower, upper = self.joint_limits.T
        rng = np.random.default_rng(IK_SEED)
        start = np.clip(q_seed, lower, upper)
        for _ in range(1 + IK_RESTARTS):
            solution = self._descend(position, rotation, start)
            if solution is not None:
                return solution
            start = rng.uniform(lower, upper)
        return None

    def _descend(
        self, position: np.ndarray, rotation: np.ndarray, q_start: np.ndarray
    ) -> np.ndarray | None:
        """Damped least squares from one starting configuration."""
        lower, upper = self.joint_limits.T
        q = q_start.copy()
        position_jacobian = np.zeros((3, self._model.nv))
        rotation_jacobian = np.zeros((3, self._model.nv))
        for _ in range(IK_ITERATIONS):
            current_position, current_rotation = self.tcp_pose(q)
            position_error = position - current_position
            rotation_error = Rotation.from_matrix(rotation @ current_rotation.T).as_rotvec()
            if (
                np.linalg.norm(position_error) < IK_POSITION_TOLERANCE
                and np.linalg.norm(rotation_error) < IK_ROTATION_TOLERANCE
            ):
                return q

            mujoco.mj_comPos(self._model, self._data)  # mj_jacSite needs it
            mujoco.mj_jacSite(
                self._model, self._data, position_jacobian, rotation_jacobian, self._tcp_site
            )
            jacobian = np.vstack([position_jacobian, rotation_jacobian])[:, :NUM_ARM_JOINTS]
            error = np.concatenate([position_error, rotation_error])
            damped = jacobian @ jacobian.T + IK_DAMPING**2 * np.eye(6)
            step = jacobian.T @ np.linalg.solve(damped, error)
            step *= min(1.0, IK_MAX_STEP / max(np.abs(step).max(), 1e-12))
            q = np.clip(q + step, lower, upper)
        return None

    def _forward(self, q: np.ndarray) -> None:
        self._data.qpos[:NUM_ARM_JOINTS] = q
        mujoco.mj_kinematics(self._model, self._data)

    def _self_collision_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Index arrays of the sphere pairs that self_collides compares."""
        names = self._spheres.body_names
        chain = np.array([CHAIN_INDEX[name] for name in names])
        first, second = np.triu_indices(len(names), k=1)
        apart = np.abs(chain[first] - chain[second]) >= 2
        both_on_wrist = (chain[first] >= FIRST_WRIST_INDEX) & (chain[second] >= FIRST_WRIST_INDEX)
        can_touch = np.array(
            [
                frozenset((a, b)) not in NEVER_COLLIDING_BODIES
                for a, b in zip(names[first], names[second])
            ]
        )
        keep = apart & ~both_on_wrist & can_touch
        return first[keep], second[keep]
