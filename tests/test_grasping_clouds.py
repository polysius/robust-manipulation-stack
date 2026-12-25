"""Synthetic single-view clouds shared by the grasping tests (no tests in here)."""

import numpy as np

CAMERA = np.array([1.45, 0.0, 0.8])
SPACING = 0.0025


def _grid(low, high):
    return np.linspace(low, high, int(np.ceil((high - low) / SPACING)) + 1)


def box_cloud(center_xy, size, camera=CAMERA):
    """Points on the faces of a box on the table that face `camera` (None: every side face and the top)."""
    low = np.array([center_xy[0] - size[0] / 2, center_xy[1] - size[1] / 2, 0.0])
    high = low + size
    faces = []
    for axis in range(3):
        for side, outward in ((low, -1.0), (high, 1.0)):
            if axis == 2 and outward < 0:
                continue  # the bottom rests on the table
            u, v = [a for a in range(3) if a != axis]
            uu, vv = np.meshgrid(_grid(low[u], high[u]), _grid(low[v], high[v]))
            face = np.empty((uu.size, 3))
            face[:, axis], face[:, u], face[:, v] = side[axis], uu.ravel(), vv.ravel()
            if camera is None or outward * (camera[axis] - side[axis]) > 0:
                faces.append(face)
    return np.vstack(faces)


def cylinder_cloud(center_xy, radius, height):
    angles = np.linspace(0, 2 * np.pi, int(2 * np.pi * radius / SPACING), endpoint=False)
    angle, z = np.meshgrid(angles, _grid(0.0, height))
    normal = np.column_stack([np.cos(angle.ravel()), np.sin(angle.ravel()), np.zeros(angle.size)])
    side = [*center_xy, 0.0] + radius * normal
    side[:, 2] = z.ravel()
    side = side[np.sum((CAMERA - side) * normal, axis=1) > 0]

    xx, yy = np.meshgrid(_grid(-radius, radius), _grid(-radius, radius))
    disk = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, height)])
    disk = disk[np.hypot(disk[:, 0], disk[:, 1]) <= radius] + [*center_xy, 0.0]
    return np.vstack([side, disk])
