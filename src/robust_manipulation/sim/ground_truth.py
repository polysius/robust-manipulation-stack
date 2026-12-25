"""What is really in the scene, for scoring plans and maps (D1's false-free and false-blocked).

Object poses are read from the live simulation on every call, so answers follow
the objects when they move.
"""

from __future__ import annotations

from collections.abc import Iterable

import mujoco
import numpy as np

from robust_manipulation.sim import hulls
from robust_manipulation.sim.scene import Scene


def interpolate_joints(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
    """Joint vectors from q_from to q_to, both included, no joint moving more than `step`."""
    q_from, q_to = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    count = max(int(np.ceil(np.abs(q_to - q_from).max() / step)), 1)
    return q_from + np.linspace(0.0, 1.0, count + 1)[:, None] * (q_to - q_from)


class GroundTruth:
    def __init__(self, scene: Scene):
        self.scene = scene
        # A private MjData: collision queries move the arm without disturbing the simulation.
        self._data = mujoco.MjData(scene.model)
        self._arm_addresses = scene.arm_qpos_addresses
        self._robot_geoms = np.isin(scene.model.geom_bodyid, list(scene.robot_body_ids))
        self._obstacle_geoms = [
            geom
            for geom in range(scene.model.ngeom)
            if not self._robot_geoms[geom] and scene.model.geom_contype[geom]
        ]
        self._hull_planes = {
            geom: hulls.halfspaces(self._mesh_vertices(geom))
            for geom in self._obstacle_geoms
            if scene.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        }

    def config_collides(self, q_arm: np.ndarray, allowed_body_ids: Iterable[int] = ()) -> bool:
        """Whether the arm at q_arm penetrates anything that is neither robot nor allowed.

        Fingers keep their current opening. Robot self-collision is not counted.
        `q_arm` is a command as the planner writes it, in the angles the encoders
        read, so the joints are checked where that command puts them.
        """
        model, data = self.scene.model, self._data
        data.qpos[:] = self.scene.data.qpos
        data.qpos[self._arm_addresses] = q_arm - self.scene.imperfections.encoder_offset
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)

        allowed = set(int(i) for i in allowed_body_ids)
        for contact in data.contact:
            first, second = contact.geom
            if contact.dist > 0 or self._robot_geoms[first] == self._robot_geoms[second]:
                continue
            other = second if self._robot_geoms[first] else first
            if int(model.geom_bodyid[other]) not in allowed:
                return True
        return False

    def edge_collides(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        step: float,
        allowed_body_ids: Iterable[int] = (),
    ) -> bool:
        """Whether any configuration on the straight joint-space edge collides."""
        allowed = tuple(allowed_body_ids)
        return any(
            self.config_collides(q, allowed) for q in interpolate_joints(q_from, q_to, step)
        )

    def points_occupied(self, points: np.ndarray) -> np.ndarray:
        """Mask (N,) of world points inside the table or any object's collision geometry."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        model, data = self.scene.model, self._data
        data.qpos[:] = self.scene.data.qpos
        mujoco.mj_kinematics(model, data)

        occupied = np.zeros(len(points), dtype=bool)
        for geom in self._obstacle_geoms:
            offsets = points - data.geom_xpos[geom]
            near = np.einsum("ij,ij->i", offsets, offsets) <= model.geom_rbound[geom] ** 2
            candidates = np.nonzero(near & ~occupied)[0]
            if len(candidates) == 0:
                continue
            local = offsets[candidates] @ data.geom_xmat[geom].reshape(3, 3)
            occupied[candidates] = self._inside_geom(geom, local)
        return occupied

    def _mesh_vertices(self, geom: int) -> np.ndarray:
        model = self.scene.model
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        return model.mesh_vert[start : start + model.mesh_vertnum[mesh]]

    def _inside_geom(self, geom: int, local: np.ndarray) -> np.ndarray:
        """Test points given in the geom's own frame."""
        model = self.scene.model
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            return hulls.points_inside(local, self._hull_planes[geom])
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return np.all(np.abs(local) <= size, axis=1)
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return (np.hypot(local[:, 0], local[:, 1]) <= size[0]) & (np.abs(local[:, 2]) <= size[1])
        raise ValueError(f"no occupancy test for geom type {kind}")
