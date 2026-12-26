"""Collision checks of the arm against one CollisionGrid (D1, D2)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

import numpy as np

from robust_manipulation.data import CollisionGrid
from robust_manipulation.planning.robot_model import PandaModel


def coarse_to_fine(count: int) -> Iterator[int]:
    """The indices 0..count: both ends first, then ever finer midpoints.

    An edge through an obstacle is usually rejected after a few checks this way,
    much sooner than by walking it from one end.
    """
    yield 0
    if count == 0:
        return
    yield count
    intervals = deque([(0, count)])
    while intervals:
        low, high = intervals.popleft()
        if high - low > 1:
            middle = (low + high) // 2
            yield middle
            intervals.append((low, middle))
            intervals.append((middle, high))


class GridChecker:
    """Implements ConfigurationChecker for one collision setup.

    `attached_spheres` is the grasped object (D2), as sphere centers (M, 3) in the
    TCP frame and radii (M,). It is checked in the finger field, where the
    target's old voxels and shadow do not block. It is not checked against the arm.
    """

    def __init__(
        self,
        robot: PandaModel,
        grid: CollisionGrid,
        padding: float,
        edge_step: float,
        setup_name: str,
        grasp_id: int | str | None = None,
        attached_spheres: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.robot = robot
        self.grid = grid
        self.padding = padding
        self.edge_step = edge_step
        self.attached_spheres = attached_spheres
        self.cache_key = (grid.revision, setup_name, grasp_id)
        self.num_checks = 0

        # Spheres that never move (the base) are part of the cell's mounting. No
        # configuration could resolve their collisions, so the grid is not asked.
        finger = robot.finger_sphere_mask
        moving = ~robot.fixed_sphere_mask
        self._link_spheres = moving & ~finger
        self._finger_spheres = moving & finger

    def is_valid(self, q: np.ndarray) -> bool:
        self.num_checks += 1
        lower, upper = self.robot.joint_limits.T
        if np.any(q < lower) or np.any(q > upper):
            return False

        centers, radii = self.robot.collision_spheres(q)
        for spheres, fingers in ((self._link_spheres, False), (self._finger_spheres, True)):
            if not self._spheres_clear(centers[spheres], radii[spheres], fingers):
                return False

        if self.grid.finger_floor is not None and not self._fingers_above_floor(q):
            return False
        if self.attached_spheres is not None and not self._attached_object_clear(q):
            return False
        return not self.robot.self_collides(q)

    def colliding_finger_spheres(self, q: np.ndarray) -> np.ndarray:
        """Which finger spheres the grid blocks at q, one bool per moving finger sphere.

        For measurements, so it does not count toward the planner's budget.
        """
        centers, radii = self.robot.collision_spheres(q)
        distances = self.grid.distance_at(centers[self._finger_spheres], fingers=True)
        return distances <= radii[self._finger_spheres] + self.padding

    def is_edge_valid(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        """Checks the whole segment, both ends included."""
        steps = int(np.ceil(np.abs(q_to - q_from).max() / self.edge_step))
        return all(
            self.is_valid(q_from + (q_to - q_from) * (index / max(steps, 1)))
            for index in coarse_to_fine(steps)
        )

    def _spheres_clear(self, centers: np.ndarray, radii: np.ndarray, fingers: bool) -> bool:
        distances = self.grid.distance_at(centers, fingers=fingers)
        return bool(np.all(distances > radii + self.padding))

    def _fingers_above_floor(self, q: np.ndarray) -> bool:
        floor = self.grid.finger_floor
        return bool(np.all(floor.height_above(self.robot.finger_vertices(q)) >= floor.clearance))

    def _attached_object_clear(self, q: np.ndarray) -> bool:
        centers_in_tcp, radii = self.attached_spheres
        position, rotation = self.robot.tcp_pose(q)
        centers = position + centers_in_tcp @ rotation.T
        return self._spheres_clear(centers, radii, fingers=True)
